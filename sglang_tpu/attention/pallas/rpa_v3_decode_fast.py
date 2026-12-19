# SPDX-License-Identifier: Apache-2.0
"""Dedicated Ghostfish Pallas fast path for RPA v3 single-token decode (RPAd).

Ghostfish LLO-optimized architecture (Wave 1-4):
1. Whole-batch VMEM ``BlockSpec`` for ``queries`` ``[B, 16, 128]``, ``new_kv``
   ``[B_pad32, 1, 4, 128]``, and ``out`` ``[B, 16, 128]`` + ``N``-slot static
   whole-page async DMA ring + epilogue-waited non-blocking 1-row KV-cache writes
   (``46.86 us`` non-compute at ``B=128`` vs ``121.62 us`` stock, ``83%`` of the
   ``38.7 us`` physical HBM floor).
2. VMEM boundary page sanitization + streaming ``VLD -> VPACK -> MATPREP`` MXU
   engines (``0`` elementwise K/V ``jnp.where`` barriers, ``0x7F`` FP8-NaN safe on
   free, tail, AND evicted SWA prefix slots):
   - ``stream0b`` (Default): Zero-branch 2-page VMEM sanitizer + monolithic ``[16, W]``
     ``QK`` -> 1-shot ``exp2`` softmax -> ``PV`` (only 2 MXU matmuls/request, 0
     ``@pl.when`` basic-block splits inside the sequence loop).
   - ``stream1p`` / ``stream2ld``: Conditional-tail-sanitize variants for A/B comparison.
   - ``clean1p`` / ``clean2k``: Chunked ``256``-key K + ``128``-key V fallback
     (used for multi-block ``> 16K`` Full Attention).
"""

import functools
import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.util import (
    align_to,
    cdiv,
    get_tpu_version,
)

_LOG2_E = math.log2(math.e)
_MASK_LOGIT = -1.0e30
_ENABLE_RG_SKIP0_V4 = True
_ENABLE_RG_PG1_REPACK = True
_ENABLE_RG_PG1_FAST_W118 = True
_ENABLE_SH_C16K_W119 = True
_ENABLE_PG1_LEAN_W120 = True
_ENABLE_SWA_LEAN_W121 = True
_ENABLE_W122_LEAN_CORE = True
_ENABLE_W123_DMA_BD4_LEAN = True
_ENABLE_W124_PG1_TAIL_PIPE = True
_ENABLE_W125_PG1_QUAD_SH_LEAN = True
_ENABLE_W126_DF_FOLD_SWA_LEAN = True
_ENABLE_W127_PK2_T64_SWA_G8 = True
_ENABLE_W128_PK2_RSQRT_B256_S4 = True
_ENABLE_W129_EXP2_DF_TP8_PK2_T64 = True
_ENABLE_W130_4QT_B128_TAIL_DF = True
_ENABLE_W131_D2_8QT_BD4_SH256 = True
_ENABLE_W132_H1_DFMAX = True
_ENABLE_W133_D2M_CASTBF16 = True
_ENABLE_W134_8QT_DFMAX = True
_ENABLE_W135_PG1_DFMAX_64K = True
_ENABLE_W136_B64_PG1_LC = True
_ENABLE_W137_D2_PG1 = True
_ENABLE_W138_BD4_PG1 = True
_ENABLE_W139_BD4_WIN = True
_ENABLE_W140_BD4_B64_RG_QK_ST4 = True
_ENABLE_W143_D2_SEQ_PIPE = True
_ENABLE_W148_KN_META_HOIST = True
_ENABLE_W165_D2_SH32_M512 = True
_ENABLE_W166_LC10_PG1_PT16 = True


@dataclass(frozen=True)
class DecodeFastConfig:
    num_slots: int
    chunk_sz: int
    loop_kind: str  # "stream0b" | "streamdyn" | "ring4k" | "stream2h" | "stream1p" | "stream2ld" | "clean1p" | "clean2k" | "swafast2" | "shared16" | "shared32" | "shared64" | "shared128" | "shared256"
    max_ring_pages: int
    coalesce_dma: bool = False
    in_vmem_pack2: bool = False
    lazy_slot_zero: bool = False
    pv_bf16: bool = False
    page_reduce: bool = False
    fp8_dots: bool = False
    hoist_new_kv: bool = False
    fine_gears: bool = False
    shared_group_size: int = 0
    shared_q_tile: int = 256
    shared_split_dense2: bool = False
    shared_fp8_qkpv: bool = False
    shared_fp8_pv_only: bool = False
    batch_full: bool = False
    dyn2k_unroll: bool = False
    u4_flat: bool = False
    gear_4k: bool = False
    fold_128: bool = False
    fold_col: bool = False
    no_mask0: bool = False
    swabatch_group_size: int = 1
    dense2_group: bool = False
    ring_group_size: int = 1
    priv_group_size: int = 1
    priv_blk_pages: int = 0
    sh_sub_chunk: int = 0
    no_tail_san: bool = False
    shared_qsc: bool = False
    duo_sink_tokens: int = 0
    duo_window: int = 0
    quest_top_k: int = 0
    quest_subpage: bool = False


_ENABLE_W150_FLAT_PRIV_PIPE = True


def _uses_swabatch_group(
    cfg: DecodeFastConfig,
    *,
    one_block_per_seq: bool,
    decode_query_size: int,
    kv_pack_dense2: bool,
    probe: str | None,
    b_tokens: int,
    max_num_seqs: int,
) -> bool:
    return (
        cfg.swabatch_group_size > 1
        and cfg.loop_kind == "swabatch"
        and one_block_per_seq
        and decode_query_size == 1
        and (not kv_pack_dense2 or cfg.dense2_group)
        and not cfg.fp8_dots
        and probe is None
        and b_tokens >= 8
        and b_tokens % cfg.swabatch_group_size == 0
        and max_num_seqs == b_tokens
    )


def can_use_swabatch_group_runtime(
    cfg: DecodeFastConfig,
    *,
    one_block_per_seq: bool,
    decode_query_size: int,
    kv_pack_dense2: bool,
    probe: str | None,
    b_tokens: int,
    max_num_seqs: int,
    bkv_slot_pages: int,
    has_init_sv: bool,
) -> bool:
    """Single source of truth for group-vectorized ``swabatch`` across pre-DMA and compute."""
    return (
        _uses_swabatch_group(
            cfg,
            one_block_per_seq=one_block_per_seq,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            probe=probe,
            b_tokens=b_tokens,
            max_num_seqs=max_num_seqs,
        )
        and bkv_slot_pages >= cfg.swabatch_group_size * cfg.max_ring_pages
        and has_init_sv
    )


def _resolve_swabatch_group_flag(
    use_grp_vec: bool | None,
    *,
    cfg: DecodeFastConfig,
    one_block_per_seq: bool,
    decode_query_size: int,
    kv_pack_dense2: bool,
    probe: str | None,
    b_tokens: int,
    max_num_seqs: int,
    bkv_slot_pages: int,
    has_init_sv: bool,
) -> bool:
    """Validates explicit ``use_grp_vec`` against runtime invariants or computes it."""
    can_grp_runtime = can_use_swabatch_group_runtime(
        cfg,
        one_block_per_seq=one_block_per_seq,
        decode_query_size=decode_query_size,
        kv_pack_dense2=kv_pack_dense2,
        probe=probe,
        b_tokens=b_tokens,
        max_num_seqs=max_num_seqs,
        bkv_slot_pages=bkv_slot_pages,
        has_init_sv=has_init_sv,
    )
    if use_grp_vec is None:
        return can_grp_runtime
    if bool(use_grp_vec) and not can_grp_runtime:
        raise ValueError(
            "use_grp_vec=True requires sized bkv, init_sv, and valid swabatch_group_size"
        )
    return bool(use_grp_vec)


def _uses_ring4k_group(
    cfg: DecodeFastConfig,
    *,
    decode_query_size: int,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    probe: str | None,
    b_tokens: int,
    max_num_seqs: int,
) -> bool:
    return (
        cfg.ring_group_size > 1
        and cfg.loop_kind == "ring4k"
        and decode_query_size == 1
        and (kv_pack_bd4 or kv_pack_dense2)
        and probe is None
        and b_tokens >= 8
        and b_tokens % cfg.ring_group_size == 0
        and max_num_seqs == b_tokens
    )


def can_use_ring4k_group_runtime(
    cfg: DecodeFastConfig,
    *,
    decode_query_size: int,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    probe: str | None,
    b_tokens: int,
    max_num_seqs: int,
    bkv_slot_pages: int,
    has_init_sv: bool,
) -> bool:
    """Single source of truth for group-vectorized ``ring4k`` across Step (b) and Step (c)."""
    return (
        _uses_ring4k_group(
            cfg,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            probe=probe,
            b_tokens=b_tokens,
            max_num_seqs=max_num_seqs,
        )
        and bkv_slot_pages >= cfg.ring_group_size * cfg.max_ring_pages
        and has_init_sv
    )


def _priv_group_plan(
    cfg: DecodeFastConfig,
    *,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    bkv_slot_pages: int | None = None,
) -> tuple[int, int]:
    """Return ``(priv_group_size, priv_blk_pages)`` for vectorized ``shared*`` private tail."""
    if (
        cfg.priv_group_size <= 1
        or cfg.priv_blk_pages <= 0
        or cfg.shared_group_size < 8
        or cfg.shared_group_size % cfg.priv_group_size != 0
        or not (kv_pack_bd4 or kv_pack_dense2)
    ):
        return 1, cfg.max_ring_pages
    if bkv_slot_pages is not None and bkv_slot_pages < cfg.priv_group_size * cfg.priv_blk_pages:
        return 1, cfg.max_ring_pages
    return cfg.priv_group_size, cfg.priv_blk_pages


def get_shared_group_size(mode_str: str) -> int:
    raw = mode_str.strip().lower() if mode_str else ""
    if not raw:
        return 0
    if raw == "shared16_host":
        return 16
    toks = set(raw.replace(",", "_").replace("-", "_").split("_"))
    if "shared256" in toks:
        return 256
    if "shared128" in toks:
        return 128
    if "shared64" in toks:
        return 64
    if "shared32" in toks:
        return 32
    if "shared16" in toks or "shared" in toks:
        return 16
    if "shared8" in toks:
        return 8
    return 0


def _parse_duo_tokens(toks: set[str]) -> tuple[int, int]:
    """Parses opt-in DuoAttention tokens (``duo2k``, ``duo1k``, ``duos<N>``, ``duow<N>``)."""
    sink = 0
    win = 0
    if "duo2k" in toks:
        sink, win = 512, 2048
    elif "duo1k" in toks:
        sink, win = 512, 1024
    for tok in toks:
        if tok.startswith("duos") and tok[4:].isdigit():
            sink = int(tok[4:])
        elif tok.startswith("duow") and tok[4:].isdigit():
            win = int(tok[4:])
    if sink > 0 and win <= 0:
        win = 2048
    return sink, win


def _is_shared32_pg1_enabled() -> bool:
    from sglang_tpu.envs import envs

    env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1", None)
    return bool(env is not None and env.get())


def _is_w8_enabled(mode_str: str) -> bool:
    from sglang_tpu.envs import envs

    w8_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_W8", None)
    if w8_env is not None and w8_env.get():
        return True
    raw = mode_str.strip().lower() if mode_str else ""
    toks = set(raw.replace(",", "_").replace("-", "_").split("_"))
    return bool(toks & {"w8", "swafast2", "w7auto2", "hoistkv", "g512"}) or (
        _parse_duo_tokens(toks)[0] > 0
    )


def _is_w7_enabled(mode_str: str) -> bool:
    from sglang_tpu.envs import envs

    if _is_w8_enabled(mode_str):
        return True
    w7_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_W7", None)
    if w7_env is not None and w7_env.get():
        return True
    raw = mode_str.strip().lower() if mode_str else ""
    toks = set(raw.replace(",", "_").replace("-", "_").split("_"))
    return bool(
        toks
        & {
            "w7",
            "w7auto",
            "swabatch",
            "swafast",
            "noz",
            "ring4k",
            "ring8k",
            "pps256",
            "pbf16",
            "pbf16swa",
            "pgred",
            "fp8dp",
            "c4096",
            "c5120",
            "c8192",
            "adapt",
            "verify",
        }
    )


def _is_v2_enabled(mode_str: str) -> bool:
    from sglang_tpu.envs import envs

    if _is_w7_enabled(mode_str):
        return True
    v2_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_V2", None)
    if v2_env is not None and v2_env.get():
        return True
    raw = mode_str.strip().lower() if mode_str else ""
    if raw in ("v2", "2", "streamdyn"):
        return True
    toks = set(raw.replace(",", "_").replace("-", "_").split("_"))
    return bool(toks & {"v2", "streamdyn", "stream2h", "coal", "ivpack2", "dyn2ku"})


def can_use_decode_fast(
    *,
    mode_str: str,
    q: jax.Array,
    kv_cache_fused: jax.Array,
    out_dtype,
    decode_query_size: int,
    custom_mask,
    attention_sink,
    soft_cap,
    xai_temperature_len,
    q_scale,
    actual_num_q_heads: int,
    actual_num_kv_heads: int,
    actual_head_dim: int,
    sliding_window: int | None = None,
    pages_per_seq: int = 0,
    pure_unpacked_decode: bool = False,
    kv_pack_dense2: bool = False,
    need_fused_post: bool = False,
    kv_pack_bd4: bool = False,
) -> bool:
    from sglang_tpu.envs import envs

    raw = mode_str.strip().lower() if mode_str else ""
    if not raw or raw in ("0", "false", "off", "none"):
        return False
    use_v2 = _is_v2_enabled(raw)
    use_w7 = _is_w7_enabled(raw)
    raw_toks = set(raw.replace(",", "_").replace("-", "_").split("_"))
    explicit_streamdyn = "streamdyn" in raw_toks
    explicit_dyn = "dyn2k" in raw_toks or "dyn4k" in raw_toks
    explicit_ring4k = "ring4k" in raw_toks or "ring8k" in raw_toks
    explicit_multiq = "multiq" in raw_toks
    explicit_verify = "verify" in raw_toks
    shared_grp = get_shared_group_size(raw)
    has_duo = _parse_duo_tokens(raw_toks)[0] > 0
    verify_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY", None)
    use_verify_fast = (
        explicit_verify
        or need_fused_post
        or bool(verify_env is not None and verify_env.get())
    )
    max_full_pps = (
        4096
        if (explicit_ring4k or use_w7 or shared_grp > 0 or has_duo)
        else (160 if explicit_dyn else (144 if explicit_streamdyn else 128))
    )
    if (
        (
            raw in ("1", "true", "auto", "on", "v2", "2")
            or explicit_streamdyn
            or explicit_ring4k
            or use_w7
            or shared_grp > 0
        )
        and sliding_window is None
        and pages_per_seq > max_full_pps
    ):
        return False
    native_head = (actual_num_q_heads, actual_head_dim) == (8, 64) or (
        kv_pack_bd4 and (actual_num_q_heads, actual_head_dim) == (8, 128)
    )
    has_tp16_tok = "tp16" in raw_toks
    if (raw == "tp16" or has_tp16_tok or raw == "shared16_host" or kv_pack_bd4) and native_head:
        allow_tp16_full = (raw == "shared16_host") or (raw != "tp16") or kv_pack_bd4
        if (not pure_unpacked_decode and not kv_pack_bd4) or not (
            sliding_window in (2048, 2049)
            or (allow_tp16_full and sliding_window is None)
        ):
            return False
        head_geometry = (actual_num_q_heads, actual_head_dim)
    else:
        head_geometry = (16, 128)
    phys_page_rows = kv_cache_fused.shape[1]
    expected_phys_rows = (
        (32, 64, 128)
        if kv_pack_bd4
        else ((64, 128, 256) if kv_pack_dense2 else (128, 256, 512))
    )
    # Keep dq > 1 routed to VERIFY_RPA_FAST=1 unless multiq, verify, DECODE_FAST_VERIFY=1,
    # or fused post-RPA norm/gate (which requires RPAd_fast across dq in 2..8).
    dq_ok = decode_query_size == 1 or (
        (
            (explicit_multiq and decode_query_size in (2, 4))
            or (use_verify_fast and 2 <= decode_query_size <= 8)
        )
        and (
            head_geometry == (16, 128)
            or ((head_geometry == (8, 64) or kv_pack_bd4) and use_verify_fast)
        )
        and raw != "shared16_host"
    )
    return (
        dq_ok
        and custom_mask is None
        and attention_sink is None
        and soft_cap is None
        and xai_temperature_len is None
        and q_scale is None
        and q.dtype == jnp.bfloat16
        and kv_cache_fused.dtype == jnp.float8_e4m3fn
        and out_dtype == jnp.bfloat16
        and actual_num_kv_heads == 1
        and (actual_num_q_heads, actual_head_dim) == head_geometry
        and kv_cache_fused.shape[2] == 1
        and kv_cache_fused.shape[3] == 4
        and kv_cache_fused.shape[4] == 128
        and phys_page_rows in expected_phys_rows
    )


def parse_decode_fast_config(
    mode_str: str,
    *,
    sliding_window: int | None,
    pages_per_seq: int,
    page_size: int = 128,
    decode_query_size: int = 1,
    shared_group: int = 0,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    b_tokens: int | None = None,
) -> DecodeFastConfig:
    if kv_pack_bd4:
        kv_pack_dense2 = False
    from sglang_tpu.envs import envs

    raw = mode_str.strip().lower()
    if raw == "shared16_host" and sliding_window is None and shared_group > 0:
        # Two 2048-token DMA buffers independent of serving context capacity.
        return DecodeFastConfig(
            2,
            2048,
            "shared16",
            max(1, 2048 // page_size),
            shared_group_size=shared_group,
        )
    use_v2 = _is_v2_enabled(raw)
    use_w7 = _is_w7_enabled(raw)
    use_w8 = _is_w8_enabled(raw)
    toks_cfg = set(raw.replace(",", "_").replace("-", "_").split("_"))
    duo_sink_tokens, duo_window = _parse_duo_tokens(toks_cfg)
    eff_duo = (
        duo_sink_tokens > 0
        and decode_query_size == 1
        and (sliding_window is None or duo_window < sliding_window)
    )
    eff_duo_sw = (
        (duo_window if sliding_window is None else min(sliding_window, duo_window))
        if eff_duo
        else 0
    )
    if eff_duo:
        # DuoAttention retains only [0..duo_sink_tokens) + local tail in swabatch,
        # bypassing shared-prefix streaming on Full layers.
        shared_group = 0
    explicit_streamdyn = "streamdyn" in toks_cfg
    explicit_ring8k = "ring8k" in toks_cfg
    explicit_ring4k = "ring4k" in toks_cfg or explicit_ring8k
    has_shared_tok = bool(
        toks_cfg
        & {
            "shared",
            "shared8",
            "shared16",
            "shared32",
            "shared64",
            "shared128",
            "shared256",
        }
    )
    explicit_ring_c4k = (
        ("c4k" in toks_cfg)
        or ("ringc4096" in toks_cfg)
        or (("c4096" in toks_cfg) and (explicit_ring4k or not has_shared_tok))
    )
    explicit_multiq = "multiq" in toks_cfg
    explicit_dyn_chunk = (
        (2048 if "dyn2k" in toks_cfg else (4096 if "dyn4k" in toks_cfg else 0))
        if decode_query_size == 1
        else 0
    )
    max_full_pps = (
        4096
        if (explicit_ring4k or use_w7 or shared_group > 0 or eff_duo)
        else (160 if explicit_dyn_chunk else (144 if explicit_streamdyn else 128))
    )
    coalesce_dma = False
    in_vmem_pack2 = use_v2
    lazy_slot_zero = (use_w7 or ("noz" in toks_cfg)) and ("nonoz" not in toks_cfg)
    pv_bf16 = ("pbf16" in toks_cfg) or (
        sliding_window is not None and "pbf16swa" in toks_cfg
    )
    page_reduce = "pgred" in toks_cfg
    fp8_dots = "fp8dp" in toks_cfg
    hoist_new_kv = decode_query_size == 1 and sliding_window is None and ("hoistkv" in toks_cfg)
    shared_q_tile = (
        128
        if "q128" in toks_cfg
        else (1024 if "q1024" in toks_cfg else (512 if "q512" in toks_cfg else 256))
    )
    shared_split_dense2 = "shsplit" in toks_cfg
    shared_fp8_qkpv = "shfp8" in toks_cfg
    shared_fp8_pv_only = "shfp8pv" in toks_cfg
    batch_full = "batchfull" in toks_cfg
    dyn2k_unroll = "dyn2ku" in toks_cfg
    u4_flat = "u4flat" in toks_cfg
    gear_4k = "g4k" in toks_cfg
    no_fold = "nofold" in toks_cfg
    fold_col = ("foldcol" in toks_cfg or gear_4k) and not no_fold
    fold_128 = ("fold128" in toks_cfg or fold_col) and not no_fold
    no_mask0 = "nomask0" in toks_cfg or gear_4k
    auto_swa_grp = (
        b_tokens is not None
        and (
            b_tokens >= 32
            or (b_tokens in (8, 16) and (kv_pack_bd4 or kv_pack_dense2))
        )
        and not u4_flat
        and not fp8_dots
        and (
            kv_pack_bd4
            or kv_pack_dense2
            or (
                (sliding_window is not None or eff_duo)
                and (b_tokens >= 64 or "noadapt" in toks_cfg or "tp16" in toks_cfg)
            )
        )
        and (batch_full or use_w7)
        and decode_query_size == 1
        and "batch2" not in toks_cfg
        and "b2" not in toks_cfg
        and "batch4" not in toks_cfg
        and "b4" not in toks_cfg
        and "batch8" not in toks_cfg
        and "b8" not in toks_cfg
        and "batch16" not in toks_cfg
        and "b16" not in toks_cfg
    )
    auto_swa_b2b4 = (
        b_tokens is not None
        and b_tokens >= 64
        and not u4_flat
        and (kv_pack_bd4 or kv_pack_dense2)
        and decode_query_size == 1
        and ("batch4" in toks_cfg or "b4" in toks_cfg)
        and ("batch2" in toks_cfg or "b2" in toks_cfg)
        and "batch8" not in toks_cfg
        and "b8" not in toks_cfg
        and "batch16" not in toks_cfg
        and "b16" not in toks_cfg
        and "nobatch8" not in toks_cfg
    )
    swabatch_group_size = (
        1
        if ("nobatch4" in toks_cfg or "b1" in toks_cfg)
        else (
            16
            if (
                "batch16" in toks_cfg
                or "b16" in toks_cfg
                or (
                    (auto_swa_grp or auto_swa_b2b4)
                    and "nobatch8" not in toks_cfg
                    and b_tokens >= 64
                    and kv_pack_bd4
                )
            )
            else (
                8
                if (
                    "batch8" in toks_cfg
                    or "b8" in toks_cfg
                    or (
                        (auto_swa_grp or auto_swa_b2b4)
                        and "nobatch8" not in toks_cfg
                        and b_tokens >= 32
                        and (
                            kv_pack_bd4
                            or (
                                kv_pack_dense2
                                and b_tokens < 512
                                and not (sliding_window is None and not eff_duo and 5 < pages_per_seq <= 8)
                            )
                        )
                    )
                )
                else (
                    4
                    if ("batch4" in toks_cfg or "b4" in toks_cfg or auto_swa_grp)
                    else (2 if ("batch2" in toks_cfg or "b2" in toks_cfg) else 1)
                )
            )
        )
    )
    fine_gears = (
        decode_query_size == 1
        and sliding_window is None
        and (("g512" in toks_cfg) or ("w7auto2" in toks_cfg))
    )
    # Keep chunk_sz an exact multiple of 2 * page_size (256) so [16*dq, chunk_sz] stays
    # spill-free (<= 24..32 VREGs) across dq in 1..8 (including DFlash dq=5/6).
    if decode_query_size <= 1:
        default_v2_chunk = 2048
    elif decode_query_size == 2:
        default_v2_chunk = 1024
    elif decode_query_size <= 4:
        default_v2_chunk = 512
    else:
        default_v2_chunk = 256
    kv_cap_tokens = pages_per_seq * page_size
    if eff_duo:
        duo_sink_pg = cdiv(duo_sink_tokens, page_size)
        win_pages = duo_sink_pg + cdiv(eff_duo_sw + page_size - 1, page_size)
        num_slots = (
            3
            if (
                (kv_pack_bd4 and swabatch_group_size >= 8)
                or (
                    (kv_pack_dense2 or (not kv_pack_bd4 and swabatch_group_size >= 4))
                    and b_tokens is not None
                    and b_tokens >= 128
                )
            )
            else 4
        )
        chunk_sz = max(default_v2_chunk if use_v2 else 256, page_size)
        loop_kind = "swabatch"
        if "noz" not in toks_cfg and "swanoz" not in toks_cfg:
            lazy_slot_zero = False
    elif sliding_window is not None:
        win_pages = cdiv(sliding_window + page_size - 1, page_size)
        num_slots = (
            3
            if (
                (kv_pack_bd4 and swabatch_group_size >= 8)
                or (
                    (kv_pack_bd4 or kv_pack_dense2)
                    and b_tokens == 16
                    and swabatch_group_size >= 4
                )
                or (
                    kv_pack_dense2
                    and b_tokens is not None
                    and swabatch_group_size >= 4
                    and (
                        (b_tokens > 256 and swabatch_group_size >= 8)
                        or (
                            decode_query_size == 1
                            and b_tokens == 64
                            and kv_cap_tokens >= 8192
                        )
                    )
                )
                or (
                    not kv_pack_bd4
                    and not kv_pack_dense2
                    and swabatch_group_size >= 4
                    and b_tokens is not None
                    and b_tokens >= 128
                )
            )
            else 4
        )
        chunk_sz = max(default_v2_chunk if use_v2 else 256, page_size)
        if win_pages * page_size <= 4096:
            if decode_query_size > 1:
                loop_kind = (
                    "stream0b"
                    if (explicit_multiq and decode_query_size in (2, 4) and not use_w7)
                    else "streamdyn"
                )
            else:
                loop_kind = "swabatch" if (use_w7 or use_w8) else "stream0b"
        else:
            loop_kind = "streamdyn" if decode_query_size > 1 else "clean2k"
        if (
            loop_kind in ("stream0b", "swabatch")
            and "noz" not in toks_cfg
            and "swanoz" not in toks_cfg
        ):
            lazy_slot_zero = False
    else:
        win_pages = pages_per_seq
        num_slots = 4 if kv_cap_tokens <= 10752 else 3
        chunk_sz = max(default_v2_chunk if use_v2 else 256, page_size)
        if batch_full and shared_group == 0 and decode_query_size == 1 and kv_cap_tokens <= 4096:
            loop_kind = "swabatch"
            if (kv_pack_bd4 and swabatch_group_size >= 8) or (
                kv_pack_dense2
                and b_tokens is not None
                and (
                    (b_tokens > 256 and swabatch_group_size >= 8)
                    or (b_tokens >= 512 and pages_per_seq > 5)
                )
            ):
                num_slots = 3
        elif shared_group > 0 and decode_query_size == 1:
            loop_kind = f"shared{shared_group}"
            use_sh_16k = (
                kv_pack_bd4
                and page_size >= 512
                and batch_full
                and (
                    (
                        shared_group >= 64
                        and 32768 <= kv_cap_tokens <= 163840
                        and (shared_fp8_qkpv or shared_fp8_pv_only)
                    )
                    or (
                        shared_group == 16
                        and kv_cap_tokens >= 262144
                        and (shared_fp8_qkpv or shared_fp8_pv_only)
                        and "s4" not in toks_cfg
                        and "s3" not in toks_cfg
                    )
                )
                and "c2048" not in toks_cfg
                and "c8192" not in toks_cfg
                and "shc4096" not in toks_cfg
            )
            use_sh_8k = (
                (not use_sh_16k)
                and (
                    shared_group == 8
                    or (shared_group == 16 and page_size >= 512 and (kv_pack_bd4 or kv_pack_dense2))
                    or (shared_group == 32 and page_size >= 512)
                    or (shared_group >= 64 and page_size >= 512 and batch_full and (kv_pack_bd4 or kv_pack_dense2))
                )
                and kv_cap_tokens > 16384
                and "c2048" not in toks_cfg
                and "shc4096" not in toks_cfg
            )
            use_sh_4k_512b = (
                (not use_sh_16k)
                and (not use_sh_8k)
                and (not (kv_pack_bd4 or kv_pack_dense2))
                and shared_group == 16
                and page_size >= 512
                and kv_cap_tokens > 16384
                and "c2048" not in toks_cfg
            )
            chunk_sz = (
                16384
                if use_sh_16k
                else (
                    8192
                    if use_sh_8k
                    else (4096 if ("shc4096" in toks_cfg or use_sh_4k_512b) else 2048)
                )
            )
            use_d2_sh64_s4 = (
                kv_pack_dense2
                and shared_group == 64
                and b_tokens is not None
                and 128 <= b_tokens <= 384
            )
            num_slots = (
                2
                if use_sh_16k
                else (
                    (4 if (shared_group == 16 or use_d2_sh64_s4) else 3)
                    if use_sh_8k
                    else 4
                )
            )
            coalesce_dma = True
        elif (
            explicit_ring4k
            or (raw == "shared16_host" and kv_cap_tokens > 16384)
            or (use_w7 and kv_cap_tokens > 20480 and decode_query_size == 1)
            or (
                b_tokens is not None
                and b_tokens >= 8
                and (kv_pack_bd4 or kv_pack_dense2)
                and 4096 < kv_cap_tokens <= 20480
                and decode_query_size == 1
                and "b1" not in toks_cfg
                and "nobatch4" not in toks_cfg
                and "noringgrp" not in toks_cfg
                and "dyn2k" not in toks_cfg
                and not explicit_streamdyn
                and (
                    (use_w7 and b_tokens >= 32)
                    or batch_full
                    or "b4" in toks_cfg
                    or "batch4" in toks_cfg
                    or "b2" in toks_cfg
                    or "batch2" in toks_cfg
                )
            )
        ):
            loop_kind = "ring4k"
            use_bd4_16k = (
                kv_pack_bd4
                and not explicit_ring4k
                and b_tokens is not None
                and 8 <= b_tokens <= 64
                and kv_cap_tokens >= 65536
                and not explicit_ring_c4k
                and not (toks_cfg & {"c8192", "ring8k", "s3", "s4"})
            )
            use_bd4_8k = (
                kv_pack_bd4
                and (not use_bd4_16k)
                and not explicit_ring4k
                and b_tokens is not None
                and b_tokens >= 8
                and kv_cap_tokens > 4096
                and not explicit_ring_c4k
            )
            use_d2_lc_8k = (
                kv_pack_dense2
                and not explicit_ring4k
                and b_tokens in (8, 16)
                and batch_full
                and "g4k" not in toks_cfg
                and kv_cap_tokens > 20480
                and not explicit_ring_c4k
            )
            use_ring8k = explicit_ring8k or use_bd4_8k or use_d2_lc_8k
            num_slots = (
                2
                if use_bd4_16k
                else (
                    3
                    if (
                        use_ring8k
                        or (kv_pack_bd4 and b_tokens is not None and b_tokens > 64)
                        or (
                            kv_pack_dense2
                            and b_tokens is not None
                            and (
                                b_tokens >= 512
                                or (
                                    32 <= b_tokens <= 128
                                    and 32768 <= kv_cap_tokens <= 229376
                                    and not (toks_cfg & {"c2048", "c1024", "c512"})
                                )
                            )
                        )
                    )
                    else 4
                )
            )
            chunk_sz = 16384 if use_bd4_16k else (8192 if use_ring8k else 4096)
            coalesce_dma = (
                False
                if (b_tokens is not None and b_tokens >= 8 and (kv_pack_bd4 or kv_pack_dense2))
                else (use_w7 or explicit_ring4k or raw == "shared16_host")
            )
        elif explicit_dyn_chunk and decode_query_size == 1 and 4096 < kv_cap_tokens <= 20480:
            loop_kind = "streamdyn"
            chunk_sz = explicit_dyn_chunk
        elif use_w7 and decode_query_size == 1 and kv_cap_tokens <= 20480 and not explicit_streamdyn:
            loop_kind = "w7auto"
            chunk_sz = 5120 if kv_cap_tokens > 8192 else 4096
        elif (
            explicit_streamdyn
            or (use_w7 and kv_cap_tokens > 16384)
            or (decode_query_size > 1 and (kv_cap_tokens > 4096 or use_w7 or not explicit_multiq))
        ):
            loop_kind = "streamdyn"
            if use_w7 and kv_cap_tokens > 16384 and decode_query_size == 1:
                chunk_sz = 4096
        else:
            loop_kind = "stream0b" if pages_per_seq <= max_full_pps else "clean2k"

    if raw not in ("1", "true", "auto", "on", "v2", "2"):
        explicit_chunk_sz = None
        for tok in raw.replace(",", "_").replace("-", "_").split("_"):
            if not tok or tok in (
                "v2",
                "w7",
                "w8",
                "pps256",
                "adapt",
                "noadapt",
                "verify",
                "multiq",
                "shared",
                "shared16",
                "shared8",
                "shared32",
                "shared64",
                "shared128",
                "shared256",
                "shsplit",
                "shfp8",
                "shfp8pv",
                "q128",
                "dyn2k",
                "dyn4k",
                "batchfull",
                "dyn2ku",
                "u4flat",
                "ring8k",
                "batch16",
                "b16",
                "batch8",
                "b8",
                "batch4",
                "b4",
                "batch2",
                "b2",
                "nobatch4",
                "noringgrp",
                "noprivgrp",
                "nod2grp",
                "noshsub",
                "forceq256",
                "shc4096",
                "b1",
                "shsub1k",
                "shsub2k",
                "shsub4k",
                "shsub8k",
            ):
                continue
            if tok.startswith("s") and tok[1:].isdigit():
                num_slots = int(tok[1:])
            elif tok in ("c128", "c256", "c512", "c1024", "c2048", "c4096", "c5120", "c8192", "c16384"):
                parsed_c = int(tok[1:])
                # Keep w7auto/ring4k/ring8k/shared*/dyn* chunk sizes intact when paired with "w8,c1024".
                if (
                    (
                        loop_kind in ("w7auto", "ring4k")
                        or (loop_kind == "streamdyn" and explicit_dyn_chunk > 0)
                    )
                    and parsed_c == 1024
                    and ("w8" in toks_cfg or "w7" in toks_cfg)
                ) or (
                    loop_kind == "ring4k"
                    and parsed_c == 4096
                    and not explicit_ring_c4k
                ) or (
                    loop_kind.startswith("shared")
                    and (
                        (parsed_c == 1024 and ("w8" in toks_cfg or "w7" in toks_cfg or loop_kind == "shared16"))
                        or (
                            parsed_c == 4096
                            and kv_cap_tokens > 16384
                            and "shc4096" not in toks_cfg
                            and (
                                (
                                    (
                                        loop_kind == "shared8"
                                        or (loop_kind in ("shared16", "shared32") and page_size >= 512)
                                    )
                                    and loop_kind not in toks_cfg
                                )
                                or (
                                    loop_kind in ("shared64", "shared128", "shared256")
                                    and batch_full
                                    and page_size >= 512
                                    and (kv_pack_bd4 or kv_pack_dense2)
                                )
                            )
                        )
                    )
                ):
                    continue
                chunk_sz = parsed_c
                explicit_chunk_sz = chunk_sz
            elif tok == "shc1024" and loop_kind.startswith("shared"):
                chunk_sz = 1024
                explicit_chunk_sz = chunk_sz
            elif tok == "coal":
                coalesce_dma = True
            elif tok == "nocoal":
                coalesce_dma = False
            elif tok in ("noz", "swanoz"):
                lazy_slot_zero = True
            elif tok == "nonoz":
                lazy_slot_zero = False
            elif tok == "pbf16":
                pv_bf16 = True
            elif tok == "pf32":
                pv_bf16 = False
            elif tok == "pgred":
                page_reduce = True
            elif tok == "nopgred":
                page_reduce = False
            elif tok == "fp8dp":
                fp8_dots = True
            elif tok == "hoistkv":
                hoist_new_kv = decode_query_size == 1 and sliding_window is None
            elif tok == "nohoistkv":
                hoist_new_kv = False
            elif tok == "g512":
                fine_gears = decode_query_size == 1
            elif tok == "nog512":
                fine_gears = False
            elif tok == "ivpack2":
                in_vmem_pack2 = True
            elif tok == "noivpack2":
                in_vmem_pack2 = False
            elif tok in (
                "w7auto",
                "w7auto2",
                "swabatch",
                "swafast",
                "swafast2",
                "stream0b",
                "streamdyn",
                "ring4k",
                "stream2h",
                "stream1p",
                "stream2ld",
                "full1p",
                "clean1p",
                "clean2k",
            ):
                if not (
                    tok in ("w7auto", "w7auto2", "streamdyn", "ring4k")
                    and (sliding_window is not None or eff_duo)
                    and win_pages <= 32
                ):
                    if tok == "w7auto2":
                        loop_kind = "w7auto"
                        fine_gears = decode_query_size == 1
                    elif tok == "full1p":
                        loop_kind = "stream0b"
                    else:
                        loop_kind = tok
                    if loop_kind == "ring4k" and explicit_chunk_sz is None:
                        chunk_sz = 4096
                    elif loop_kind == "w7auto" and explicit_chunk_sz is None:
                        chunk_sz = 5120 if kv_cap_tokens > 8192 else 4096

    if sliding_window != 2049 and not eff_duo and loop_kind in ("clean1p", "stream2h"):
        loop_kind = "streamdyn" if use_v2 else ("stream0b" if win_pages * page_size <= 4096 else "clean2k")
    if sliding_window is None and not eff_duo and pages_per_seq > max_full_pps and loop_kind != "ring4k" and not loop_kind.startswith("shared"):
        num_slots = max(2, min(num_slots, 3))
        loop_kind = "clean2k"

    if loop_kind == "swabatch" and decode_query_size == 1 and "swanoz" not in toks_cfg:
        lazy_slot_zero = False

    num_slots = max(2, num_slots)
    if (
        loop_kind == "shared32"
        and not (kv_pack_bd4 or kv_pack_dense2)
        and chunk_sz >= 8192
        and (b_tokens is None or b_tokens >= 32)
        and num_slots > 3
    ):
        num_slots = 3
    d2_grp_env = getattr(envs, "SGLANG_TPU_RPA_V3_DENSE2_GROUP", None)
    dense2_group = (
        ("d2grp" in toks_cfg)
        or bool(d2_grp_env is not None and d2_grp_env.get())
        or (b_tokens is not None and b_tokens >= 8 and "nod2grp" not in toks_cfg)
    )
    sh_hkv_env = getattr(envs, "SGLANG_TPU_RPA_V3_SHARED_HOISTKV", None)
    eff_shared_group = (
        shared_group
        if (sliding_window is None and not eff_duo and loop_kind.startswith("shared"))
        else 0
    )
    shared_hoistkv = bool(sh_hkv_env is not None and sh_hkv_env.get()) or (
        (eff_shared_group >= 32 or (eff_shared_group >= 16 and (kv_pack_bd4 or kv_pack_dense2)))
        and batch_full
        and decode_query_size == 1
    )
    if eff_shared_group > 0 and decode_query_size == 1 and shared_hoistkv and "nohoistkv" not in toks_cfg:
        hoist_new_kv = True
    eff_swabatch_grp = (
        swabatch_group_size
        if (loop_kind == "swabatch" and decode_query_size == 1 and (not kv_pack_dense2 or dense2_group) and not fp8_dots)
        else 1
    )
    disable_rg_grp = "b1" in toks_cfg or "nobatch4" in toks_cfg or "noringgrp" in toks_cfg
    if (
        loop_kind == "ring4k"
        and decode_query_size == 1
        and (kv_pack_bd4 or kv_pack_dense2)
        and not disable_rg_grp
    ):
        eff_ring_grp = (
            4
            if ("batch4" in toks_cfg or "b4" in toks_cfg)
            else (
                2
                if ("batch2" in toks_cfg or "b2" in toks_cfg)
                else (4 if (batch_full or use_w7) else 1)
            )
        )
    else:
        eff_ring_grp = 1
    if not no_fold and (
        (loop_kind == "ring4k" and eff_ring_grp > 1)
        or (loop_kind == "swabatch" and eff_swabatch_grp > 1)
        or (eff_shared_group > 0 and page_size >= 512 and chunk_sz >= 4096)
    ):
        fold_col = True
        fold_128 = True
    if "noshsub" in toks_cfg:
        sh_sub_chunk = 0
    elif "shsub1k" in toks_cfg:
        sh_sub_chunk = 1024
    elif "shsub2k" in toks_cfg:
        sh_sub_chunk = 2048
    elif "shsub4k" in toks_cfg:
        sh_sub_chunk = 4096
    elif "shsub8k" in toks_cfg:
        sh_sub_chunk = 8192
    elif (eff_shared_group >= 16 or (eff_shared_group == 8 and kv_pack_bd4)) and page_size >= 512 and chunk_sz >= 4096:
        if eff_shared_group == 16 and not (kv_pack_bd4 or kv_pack_dense2):
            sh_sub_chunk = 0
        elif kv_pack_bd4 and eff_shared_group >= 64 and chunk_sz >= 16384:
            sh_sub_chunk = 8192
        elif (kv_pack_bd4 or (kv_pack_dense2 and eff_shared_group <= 16)) and (
            shared_fp8_qkpv or shared_fp8_pv_only
        ):
            sh_sub_chunk = 4096 if (chunk_sz >= 8192 and eff_shared_group > 16) else 0
        elif kv_pack_bd4:
            sh_sub_chunk = 1024
        elif (
            kv_pack_dense2
            and eff_shared_group == 32
            and chunk_sz >= 8192
            and (shared_fp8_qkpv or shared_fp8_pv_only)
            and "q1024" not in toks_cfg
        ):
            sh_sub_chunk = 4096
        else:
            sh_sub_chunk = 2048
    else:
        sh_sub_chunk = 0

    if (
        eff_shared_group > 0
        and page_size >= 512
        and chunk_sz >= 4096
        and shared_q_tile < 512
        and (eff_shared_group in (8, 32) or kv_pack_bd4 or kv_pack_dense2)
        and "q128" not in toks_cfg
        and "forceq256" not in toks_cfg
    ):
        shared_q_tile = 512
    if (
        loop_kind in ("shared64", "shared128", "shared256")
        and page_size >= 512
        and chunk_sz >= 4096
        and sh_sub_chunk == 2048
        and shared_q_tile < 1024
        and "q128" not in toks_cfg
        and "q512" not in toks_cfg
        and "forceq256" not in toks_cfg
    ):
        shared_q_tile = 1024
    if loop_kind == "shared32" and chunk_sz == 8192 and kv_pack_dense2 and shared_q_tile > 512:
        shared_q_tile = 512

    if sliding_window is not None or eff_duo:
        if loop_kind in ("stream0b", "swabatch", "swafast", "swafast2", "stream2h", "stream1p", "stream2ld", "clean1p"):
            max_ring_pages = win_pages
        elif loop_kind in ("streamdyn", "w7auto"):
            chunk_pages = max(1, chunk_sz // page_size)
            max_ring_pages = align_to(win_pages, chunk_pages)
        else:
            max_ring_pages = align_to(win_pages, 16)
    else:
        if batch_full and loop_kind == "swabatch":
            max_ring_pages = win_pages
        elif eff_shared_group > 0:
            max_ring_pages = max(1, chunk_sz // page_size)
        elif loop_kind == "ring4k":
            max_ring_pages = max(1, chunk_sz // page_size)
            lazy_slot_zero = True
        elif loop_kind in ("streamdyn", "w7auto"):
            if loop_kind == "streamdyn" and chunk_sz < page_size:
                chunk_sz = page_size
            chunk_pages = max(1, chunk_sz // page_size)
            eff_cap = max(max_full_pps, cdiv(18432, page_size)) if use_w7 else max_full_pps
            min_w7_pgs = (
                (max(1, 8192 // page_size) if kv_cap_tokens > 8192 else max(1, 1024 // page_size))
                if loop_kind == "w7auto"
                else 1
            )
            max_ring_pages = min(
                align_to(max(pages_per_seq, min_w7_pgs), chunk_pages),
                align_to(eff_cap, chunk_pages),
            )
        elif loop_kind in ("stream0b", "stream1p", "stream2ld"):
            max_ring_pages = min(align_to(max(pages_per_seq, 1), 2), max_full_pps)
        else:
            max_ring_pages = min(align_to(max(pages_per_seq, 1), 16), max_full_pps)

    use_priv_grp = (
        (
            eff_shared_group >= 32
            or (eff_shared_group >= 16 and kv_pack_dense2)
            or (eff_shared_group >= 8 and kv_pack_bd4 and kv_cap_tokens >= 32768)
        )
        and decode_query_size == 1
        and (kv_pack_bd4 or kv_pack_dense2)
        and not disable_rg_grp
        and "noprivgrp" not in toks_cfg
    )
    quest_top_k = 0
    quest_subpage = False
    if "noquest" not in toks_cfg:
        if "quest" in toks_cfg:
            quest_top_k = 64
        if "questsub" in toks_cfg or "qsub" in toks_cfg:
            quest_subpage = True
            if quest_top_k == 0:
                quest_top_k = 24
        for tok in toks_cfg:
            if tok.startswith("questsub") and tok[8:].isdigit():
                q_val = int(tok[8:])
                if q_val >= 8:
                    quest_top_k = q_val
                    quest_subpage = True
                break
            if tok.startswith("qsub") and tok[4:].isdigit():
                q_val = int(tok[4:])
                if q_val >= 8:
                    quest_top_k = q_val
                    quest_subpage = True
                break
            if tok.startswith("quest") and tok[5:].isdigit():
                q_val = int(tok[5:])
                if q_val >= 8:
                    quest_top_k = q_val
                break
    sh32_bf_pg1 = (
        _is_shared32_pg1_enabled()
        and use_priv_grp
        and (not kv_pack_bd4)
        and kv_pack_dense2
        and (eff_shared_group == 32)
        and (not (shared_fp8_qkpv or shared_fp8_pv_only))
        and (b_tokens is None or b_tokens <= 384)
        and not (toks_cfg & {"privg4", "pbp4"})
    )
    return DecodeFastConfig(
        num_slots=num_slots,
        chunk_sz=chunk_sz,
        loop_kind=loop_kind,
        max_ring_pages=max_ring_pages,
        coalesce_dma=coalesce_dma,
        in_vmem_pack2=in_vmem_pack2,
        lazy_slot_zero=lazy_slot_zero,
        pv_bf16=pv_bf16,
        page_reduce=page_reduce,
        fp8_dots=fp8_dots,
        hoist_new_kv=hoist_new_kv,
        fine_gears=fine_gears,
        shared_group_size=eff_shared_group,
        shared_q_tile=shared_q_tile,
        shared_split_dense2=shared_split_dense2,
        shared_fp8_qkpv=shared_fp8_qkpv,
        shared_fp8_pv_only=shared_fp8_pv_only,
        batch_full=batch_full,
        dyn2k_unroll=dyn2k_unroll,
        u4_flat=u4_flat,
        gear_4k=gear_4k,
        fold_128=fold_128,
        fold_col=fold_col,
        no_mask0=no_mask0,
        swabatch_group_size=eff_swabatch_grp,
        dense2_group=dense2_group,
        ring_group_size=eff_ring_grp,
        priv_group_size=(
            2
            if (
                sh32_bf_pg1
                or (use_priv_grp and kv_pack_bd4 and eff_shared_group == 64 and shared_fp8_qkpv)
            )
            else (4 if use_priv_grp else 1)
        ),
        priv_blk_pages=(
            16
            if sh32_bf_pg1
            else (
                min(8 if (kv_pack_bd4 and (eff_shared_group >= 64 or max_ring_pages >= 32)) else 4, max_ring_pages)
                if use_priv_grp
                else 0
            )
        ),
        sh_sub_chunk=sh_sub_chunk,
        no_tail_san=(
            ("noz" in toks_cfg or "swanoz" in toks_cfg) and ("nonoz" not in toks_cfg)
        ),
        shared_qsc=(
            (
                "shqsc" in toks_cfg
                or (
                    eff_shared_group > 0
                    and page_size >= 512
                    and pv_bf16
                    and fold_col
                    and fold_128
                    and not (shared_fp8_qkpv or shared_fp8_pv_only)
                    and (not kv_pack_bd4 or eff_shared_group < 64)
                )
            )
            and "noshqsc" not in toks_cfg
        ),
        duo_sink_tokens=(duo_sink_tokens if (eff_duo and loop_kind == "swabatch") else 0),
        duo_window=(eff_duo_sw if (eff_duo and loop_kind == "swabatch") else 0),
        quest_top_k=(quest_top_k if sliding_window is None else 0),
        quest_subpage=(quest_subpage if sliding_window is None else False),
    )


def _broadcast_minor_128(src: jax.Array) -> jax.Array:
    if src.shape[-1] == 128:
        return src
    return jnp.broadcast_to(src, (*src.shape[:-1], 128))


def _fold128_op(x: jax.Array, op) -> jax.Array:
    """Folds 2D ``[q_rows, k*128]`` down to ``[q_rows, 128]`` via pure-2D slicing."""
    cur = x
    while cur.shape[1] > 128:
        n_b = cur.shape[1] // 128
        half_b = n_b // 2
        hw = half_b * 128
        folded = op(cur[:, :hw], cur[:, hw : 2 * hw])
        if (n_b & 1) == 0:
            cur = folded
        else:
            cur = (
                op(folded[:, :128], cur[:, 2 * hw :])
                if half_b == 1
                else jnp.concatenate([folded, cur[:, 2 * hw :]], axis=1)
            )
    return cur


def _exp2_fold_col(
    scores: jax.Array,
    ref_m_128: jax.Array,
    exp2_sc,
    *,
    pre_scaled_q: bool = False,
    cast_bf16: bool = False,
    scale_fp8: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Computes ``exp2((scores - ref_m) * exp2_sc)`` & ``[q, 128]`` sum without wide concats."""
    n_cols = scores.shape[1] // 128
    if _ENABLE_W126_DF_FOLD_SWA_LEAN and (scale_fp8 is not None) and n_cols >= 2:
        sc_f = jnp.float32(scale_fp8)
        p_out: list[jax.Array | None] = [None] * n_cols

        def _leaf(lo: int) -> jax.Array:
            s_c = scores[:, lo * 128 : (lo + 1) * 128]
            p_c = (
                jnp.exp2(s_c - ref_m_128)
                if pre_scaled_q
                else jnp.exp2((s_c - ref_m_128) * exp2_sc)
            )
            p_out[lo] = (p_c * sc_f).astype(jnp.float8_e4m3fn)
            return p_c

        def _rec(lo: int, hi: int) -> jax.Array:
            n = hi - lo
            if n == 1:
                return _leaf(lo)
            mid = lo + (1 << ((n - 1).bit_length() - 1))
            return _rec(lo, mid) + _rec(mid, hi)

        l_tot = _rec(0, n_cols)
        return jnp.concatenate(p_out, axis=1), l_tot
    if pre_scaled_q:
        p_cols = [
            jnp.exp2(scores[:, j * 128 : (j + 1) * 128] - ref_m_128)
            for j in range(n_cols)
        ]
    else:
        p_cols = [
            jnp.exp2((scores[:, j * 128 : (j + 1) * 128] - ref_m_128) * exp2_sc)
            for j in range(n_cols)
        ]
    if scale_fp8 is not None:
        sc_f = jnp.float32(scale_fp8)
        p_fp8_cols = [(p * sc_f).astype(jnp.float8_e4m3fn) for p in p_cols]
        p_full = p_fp8_cols[0] if len(p_fp8_cols) == 1 else jnp.concatenate(p_fp8_cols, axis=1)
    elif cast_bf16:
        p_bf_cols = [p.astype(jnp.bfloat16) for p in p_cols]
        p_full = p_bf_cols[0] if len(p_bf_cols) == 1 else jnp.concatenate(p_bf_cols, axis=1)
    else:
        p_full = p_cols[0] if len(p_cols) == 1 else jnp.concatenate(p_cols, axis=1)
    while len(p_cols) > 1:
        nxt = [p_cols[i] + p_cols[i + 1] for i in range(0, len(p_cols) - 1, 2)]
        if len(p_cols) & 1:
            nxt.append(p_cols[-1])
        p_cols = nxt
    return p_full, p_cols[0]


def _fold128_max_df(x: jax.Array) -> jax.Array:
    """Depth-first power-of-2 128-col max fold minimizing live VREGs (0-ULP on finite inputs)."""
    n_b0 = x.shape[1] // 128
    if (n_b0 >= 4) and ((n_b0 & (n_b0 - 1)) == 0):
        def _rec_max(lo: int, hi: int) -> jax.Array:
            if hi - lo == 1:
                return x[:, lo * 128 : (lo + 1) * 128]
            mid = (lo + hi) // 2
            return jnp.maximum(_rec_max(lo, mid), _rec_max(mid, hi))

        return _rec_max(0, n_b0)
    return _fold128_op(x, jnp.maximum)


def _exp2_fold_col_bd4(
    s_e: jax.Array,
    s_o: jax.Array,
    ref_m_128: jax.Array,
    exp2_sc,
    n_sq: int,
    *,
    pre_scaled_q: bool = False,
    cast_bf16: bool = False,
    scale_fp8: float | None = None,
    depth_first: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Per-128-col F32 BD4 8-row interleave -> immediate FP8/BF16 cast (0 sublane repack, 0-ULP)."""
    n_cols = s_e.shape[1] // 128
    sc_f = jnp.float32(scale_fp8) if scale_fp8 is not None else None
    p_out: list[jax.Array | None] = [None] * n_cols
    use_df = depth_first and (n_cols >= 2) and ((n_cols & (n_cols - 1)) == 0)

    def _leaf(lo: int) -> tuple[jax.Array, jax.Array]:
        se_c = s_e[:, lo * 128 : (lo + 1) * 128]
        so_c = s_o[:, lo * 128 : (lo + 1) * 128]
        if pre_scaled_q:
            pe_c = jnp.exp2(se_c - ref_m_128)
            po_c = jnp.exp2(so_c - ref_m_128)
        else:
            pe_c = jnp.exp2((se_c - ref_m_128) * exp2_sc)
            po_c = jnp.exp2((so_c - ref_m_128) * exp2_sc)
        p_bd_c = jnp.concatenate(
            [pe_c.reshape(n_sq, 8, 128), po_c.reshape(n_sq, 8, 128)],
            axis=1,
        ).reshape(n_sq * 16, 128)
        if sc_f is not None:
            p_out[lo] = (p_bd_c * sc_f).astype(jnp.float8_e4m3fn)
        elif cast_bf16:
            p_out[lo] = p_bd_c.astype(jnp.bfloat16)
        else:
            p_out[lo] = p_bd_c
        return pe_c, po_c

    if use_df:
        def _rec(lo: int, hi: int) -> tuple[jax.Array, jax.Array]:
            if hi - lo == 1:
                return _leaf(lo)
            mid = (lo + hi) // 2
            le0, lo0 = _rec(lo, mid)
            le1, lo1 = _rec(mid, hi)
            return le0 + le1, lo0 + lo1

        le_tot, lo_tot = _rec(0, n_cols)
    else:
        pairs = [_leaf(j) for j in range(n_cols)]
        pe_l = [x[0] for x in pairs]
        po_l = [x[1] for x in pairs]
        while len(pe_l) > 1:
            ne = [pe_l[i] + pe_l[i + 1] for i in range(0, len(pe_l) - 1, 2)]
            no = [po_l[i] + po_l[i + 1] for i in range(0, len(po_l) - 1, 2)]
            if len(pe_l) & 1:
                ne.append(pe_l[-1])
                no.append(po_l[-1])
            pe_l, po_l = ne, no
        le_tot, lo_tot = pe_l[0], po_l[0]
    p_full = p_out[0] if n_cols == 1 else jnp.concatenate(p_out, axis=1)
    return p_full, le_tot + lo_tot


def _mask_swa_pg0_split(
    s_mat: jax.Array,
    col_mat: jax.Array,
    rf_v,
    re_v,
    p0_w: int,
    *,
    n_u32: int | None = None,
) -> jax.Array:
    """Page-0-only ``col >= rf`` SWA mask (0 <= rf < page_size guarantees pages >=1 satisfy col >= rf)."""
    if n_u32 is not None:
        return jnp.concatenate(
            [
                jnp.where(
                    (col_mat[:, :p0_w] >= rf_v) & (col_mat[:, :p0_w] < re_v),
                    s_mat[:, :p0_w],
                    _MASK_LOGIT,
                ),
                jnp.where(col_mat[:, p0_w:n_u32] < re_v, s_mat[:, p0_w:n_u32], _MASK_LOGIT),
                jnp.where(
                    (col_mat[:, n_u32 : n_u32 + p0_w] >= rf_v)
                    & (col_mat[:, n_u32 : n_u32 + p0_w] < re_v),
                    s_mat[:, n_u32 : n_u32 + p0_w],
                    _MASK_LOGIT,
                ),
                jnp.where(col_mat[:, n_u32 + p0_w :] < re_v, s_mat[:, n_u32 + p0_w :], _MASK_LOGIT),
            ],
            axis=1,
        )
    return jnp.concatenate(
        [
            jnp.where(
                (col_mat[:, :p0_w] >= rf_v) & (col_mat[:, :p0_w] < re_v),
                s_mat[:, :p0_w],
                _MASK_LOGIT,
            ),
            jnp.where(col_mat[:, p0_w:] < re_v, s_mat[:, p0_w:], _MASK_LOGIT),
        ],
        axis=1,
    )


def _broadcast_minor_128_any(src_128: jax.Array, width: int) -> jax.Array:
    if width < 128:
        return src_128[:, :width]
    if width == 128:
        return src_128
    parts = [src_128] * (width // 128)
    rem = width % 128
    if rem > 0:
        parts.append(src_128[:, :rem])
    return jnp.concatenate(parts, axis=1)


def _u8_to_fp8(u8: jax.Array, *, interpret_mode: bool) -> jax.Array:
    if interpret_mode:
        return lax.bitcast_convert_type(u8, jnp.float8_e4m3fn)
    return pltpu.bitcast(u8, jnp.float8_e4m3fn)


def _load_bkv_fp8_split(
    bkv_vmem_ref,
    slot,
    row_start: int,
    chunk_sz: int,
    *,
    kind: str,
    page_size: int = 128,
    interpret_mode: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(even_fp8, odd_fp8)`` ``[chunk_sz//2, 128]`` rows from a dense2 buffer."""
    phys_rows = page_size // 2
    half_sz = chunk_sz // 2
    if interpret_mode:
        pg_start = row_start // page_size
        n_pg = chunk_sz // page_size
        blk = bkv_vmem_ref[slot, pl.ds(pg_start, n_pg)].reshape(half_sz, 4, 128)
        e_idx, o_idx = (0, 2) if kind == "k" else (1, 3)
        return blk[:, e_idx, :], blk[:, o_idx, :]
    max_phys_rows = bkv_vmem_ref.shape[1] * phys_rows
    u32_ref = bkv_vmem_ref.bitcast(jnp.uint32).at[slot].reshape(max_phys_rows, 128)
    pair_u32 = u32_ref[
        pl.ds(
            pl.multiple_of(
                lax.shift_right_logical(jnp.int32(row_start), jnp.int32(1)),
                min(phys_rows, half_sz),
            ),
            half_sz,
        )
    ]
    if kind == "k":
        even_u8 = pair_u32.astype(jnp.uint8)
        odd_u8 = lax.shift_right_logical(pair_u32, jnp.uint32(16)).astype(jnp.uint8)
    else:
        even_u8 = lax.shift_right_logical(pair_u32, jnp.uint32(8)).astype(jnp.uint8)
        odd_u8 = lax.shift_right_logical(pair_u32, jnp.uint32(24)).astype(jnp.uint8)
    return (
        _u8_to_fp8(even_u8, interpret_mode=False),
        _u8_to_fp8(odd_u8, interpret_mode=False),
    )


def _load_bkv_fp8_split_half(
    bkv_vmem_ref,
    slot,
    row_start: int,
    chunk_sz: int,
    *,
    kind: str,
    odd: bool,
    page_size: int = 128,
    interpret_mode: bool = False,
) -> jax.Array:
    """Return even or odd ``[chunk_sz//2, 128]`` rows from a dense2 buffer."""
    phys_rows = page_size // 2
    half_sz = chunk_sz // 2
    idx = (0 if kind == "k" else 1) + (2 if odd else 0)
    if interpret_mode:
        pg_start = row_start // page_size
        n_pg = chunk_sz // page_size
        blk = bkv_vmem_ref[slot, pl.ds(pg_start, n_pg)].reshape(half_sz, 4, 128)
        return blk[:, idx, :]
    max_phys_rows = bkv_vmem_ref.shape[1] * phys_rows
    u32_ref = bkv_vmem_ref.bitcast(jnp.uint32).at[slot].reshape(max_phys_rows, 128)
    pair_u32 = u32_ref[
        pl.ds(
            pl.multiple_of(
                lax.shift_right_logical(jnp.int32(row_start), jnp.int32(1)),
                min(phys_rows, half_sz),
            ),
            half_sz,
        )
    ]
    shift = idx * 8
    raw_u8 = (
        pair_u32 if shift == 0 else lax.shift_right_logical(pair_u32, jnp.uint32(shift))
    ).astype(jnp.uint8)
    return _u8_to_fp8(raw_u8, interpret_mode=False)


def _load_bkv_bd4_pair_parts(
    bkv_vmem_ref,
    slot,
    row_start: int,
    width: int,
    *,
    kind: str,
    page_size: int = 128,
    interpret_mode: bool = False,
    valid_tokens: jax.Array | int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(pair01_fp8, pair23_fp8)`` ``[width//4, 128]`` rows from a bd4 buffer."""
    phys_rows = page_size // 4
    n_u32 = width // 4
    if interpret_mode:
        pg_start = row_start // page_size
        n_pg = width // page_size
        blk_u8 = lax.bitcast_convert_type(
            bkv_vmem_ref[slot, pl.ds(pg_start, n_pg)].reshape(n_u32, 4, 128),
            jnp.uint8,
        )
        i0, i1 = (0, 2) if kind == "k" else (1, 3)
        u8_0, u8_1 = blk_u8[:, i0, :], blk_u8[:, i1, :]
    else:
        max_phys_rows = bkv_vmem_ref.shape[1] * phys_rows
        u32_ref = bkv_vmem_ref.bitcast(jnp.uint32).at[slot].reshape(max_phys_rows, 128)
        phys_align = min(phys_rows, max(1, n_u32))
        pair_u32 = u32_ref[
            pl.ds(
                pl.multiple_of(
                    lax.shift_right_logical(jnp.int32(row_start), jnp.int32(2)),
                    min(phys_align, n_u32),
                ),
                n_u32,
            )
        ]
        if kind == "k":
            u8_0 = pair_u32.astype(jnp.uint8)
            u8_1 = lax.shift_right_logical(pair_u32, jnp.uint32(16)).astype(jnp.uint8)
        else:
            u8_0 = lax.shift_right_logical(pair_u32, jnp.uint32(8)).astype(jnp.uint8)
            u8_1 = lax.shift_right_logical(pair_u32, jnp.uint32(24)).astype(jnp.uint8)
    if valid_tokens is not None:
        r_id = (row_start // 4) + lax.broadcasted_iota(jnp.int32, (n_u32, 128), 0)
        lo_h = lax.broadcasted_iota(jnp.int32, (n_u32, 128), 1) < 64
        t0 = 4 * r_id + jnp.where(lo_h, 0, 1)
        t1 = 4 * r_id + jnp.where(lo_h, 2, 3)
        u8_0 = jnp.where(t0 < valid_tokens, u8_0, jnp.uint8(0))
        u8_1 = jnp.where(t1 < valid_tokens, u8_1, jnp.uint8(0))
    return (
        _u8_to_fp8(u8_0, interpret_mode=interpret_mode),
        _u8_to_fp8(u8_1, interpret_mode=interpret_mode),
    )


def _load_bkv_bd4_kv(
    bkv_vmem_ref,
    slot,
    row_start: int,
    width: int,
    *,
    kind: str,
    page_size: int = 128,
    interpret_mode: bool = False,
    valid_tokens: jax.Array | int | None = None,
) -> jax.Array:
    p01, p23 = _load_bkv_bd4_pair_parts(
        bkv_vmem_ref,
        slot,
        row_start,
        width,
        kind=kind,
        page_size=page_size,
        interpret_mode=interpret_mode,
        valid_tokens=valid_tokens,
    )
    return jnp.concatenate([p01, p23], axis=0)


def _bd4_c_even_iota(
    row_start, half_w: int, rows: int, *, eff_hw: int | None = None
) -> jax.Array:
    n_u32 = half_w // 2
    col_w = half_w if eff_hw is None else eff_hw
    h_io = lax.broadcasted_iota(jnp.int32, (rows, col_w), 1)
    return row_start + jnp.where(h_io < n_u32, 4 * h_io, 4 * (h_io - n_u32) + 2)


def _load_bkv_fp8_chunk(
    bkv_vmem_ref,
    slot,
    row_start: int,
    chunk_sz: int,
    *,
    kind: str,
    page_size: int = 128,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    interpret_mode: bool = False,
    valid_tokens: jax.Array | int | None = None,
) -> jax.Array:
    """Load K or V FP8 rows from ``bkv_vmem_ref`` with 8-bit dense2 unpacking.

    Unpacking into ``uint8`` before concatenation keeps peak register footprint at
    ``[chunk_sz, 128]`` 8-bit (~32 VREGs at 1024 keys) instead of 32-bit (~128 VREGs).
    When ``valid_tokens`` is provided, rows at or beyond ``valid_tokens`` are
    zeroed in ``uint8`` before bitcasting to FP8 so poisoned ``0x7F`` NaNs cannot
    enter arithmetic.
    """
    if kv_pack_bd4:
        return _load_bkv_bd4_kv(
            bkv_vmem_ref,
            slot,
            row_start,
            chunk_sz,
            kind=kind,
            page_size=page_size,
            interpret_mode=interpret_mode,
            valid_tokens=valid_tokens,
        )
    if kv_pack_dense2:
        even_f8, odd_f8 = _load_bkv_fp8_split(
            bkv_vmem_ref,
            slot,
            row_start,
            chunk_sz,
            kind=kind,
            page_size=page_size,
            interpret_mode=interpret_mode,
        )
        if interpret_mode:
            if valid_tokens is None:
                return jnp.concatenate([even_f8, odd_f8], axis=0)
            even_u8 = lax.bitcast_convert_type(even_f8, jnp.uint8)
            odd_u8 = lax.bitcast_convert_type(odd_f8, jnp.uint8)
            raw_u8 = jnp.concatenate([even_u8, odd_u8], axis=0)
            pos_row = _bkv_col_iota(row_start, chunk_sz, 1, kv_pack_dense2=True).T
            raw_u8 = jnp.where(pos_row < valid_tokens, raw_u8, jnp.uint8(0))
            return _u8_to_fp8(raw_u8, interpret_mode=True)
        even_u8 = pltpu.bitcast(even_f8, jnp.uint8)
        odd_u8 = pltpu.bitcast(odd_f8, jnp.uint8)
        raw_u8 = jnp.concatenate([even_u8, odd_u8], axis=0)
        if valid_tokens is not None:
            pos_row = _bkv_col_iota(row_start, chunk_sz, 1, kv_pack_dense2=True).T
            raw_u8 = jnp.where(pos_row < valid_tokens, raw_u8, jnp.uint8(0))
        return _u8_to_fp8(raw_u8, interpret_mode=False)
    if interpret_mode:
        pg_start = row_start // page_size
        n_pg = chunk_sz // page_size
        blk = bkv_vmem_ref[slot, pl.ds(pg_start, n_pg)].reshape(chunk_sz, 4, 128)
        col = 0 if kind == "k" else 1
        if valid_tokens is None:
            return blk[:, col, :]
        raw_u8 = lax.bitcast_convert_type(blk[:, col, :], jnp.uint8)
        pos_row = _bkv_col_iota(row_start, chunk_sz, 1, kv_pack_dense2=False).T
        raw_u8 = jnp.where(pos_row < valid_tokens, raw_u8, jnp.uint8(0))
        return _u8_to_fp8(raw_u8, interpret_mode=True)
    max_rows = bkv_vmem_ref.shape[1] * page_size
    u32_ref = bkv_vmem_ref.bitcast(jnp.uint32).at[slot].reshape(max_rows, 128)
    u32 = u32_ref[pl.ds(pl.multiple_of(row_start, min(page_size, chunk_sz)), chunk_sz)]
    raw_u8 = (
        u32.astype(jnp.uint8)
        if kind == "k"
        else lax.shift_right_logical(u32, jnp.uint32(8)).astype(jnp.uint8)
    )
    if valid_tokens is not None:
        pos_row = _bkv_col_iota(row_start, chunk_sz, 1, kv_pack_dense2=False).T
        raw_u8 = jnp.where(pos_row < valid_tokens, raw_u8, jnp.uint8(0))
    return _u8_to_fp8(raw_u8, interpret_mode=interpret_mode)


def _bkv_col_iota(
    row_start,
    width: int,
    q_rows: int,
    *,
    kv_pack_dense2: bool = False,
) -> jax.Array:
    if not kv_pack_dense2:
        return row_start + lax.broadcasted_iota(jnp.int32, (q_rows, width), 1)
    hw = width // 2
    h_io = lax.broadcasted_iota(jnp.int32, (q_rows, hw), 1)
    return row_start + jnp.concatenate([2 * h_io, 2 * h_io + 1], axis=1)


def _load_new_kv_1row_u16(
    kv_merged_vmem_ref,
    q_row,
    *,
    interpret_mode: bool = False,
) -> jax.Array:
    aligned8 = (q_row // 8) * 8
    sub8 = q_row - aligned8
    if interpret_mode:
        blk = kv_merged_vmem_ref[pl.ds(aligned8, 8)].reshape(8, 4, 128)
        u8 = lax.bitcast_convert_type(blk, jnp.uint8)
        u32 = u8[:, 0, :].astype(jnp.uint32) | (u8[:, 1, :].astype(jnp.uint32) << 8)
    else:
        u32_ref = kv_merged_vmem_ref.bitcast(jnp.uint32).reshape(
            kv_merged_vmem_ref.shape[0], 128
        )
        u32 = u32_ref[pl.ds(pl.multiple_of(aligned8, 8), 8)]
    row_iota = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    u32_m = jnp.where(row_iota == sub8, u32 & jnp.uint32(0xFFFF), jnp.uint32(0))
    return jnp.sum(u32_m.astype(jnp.int32), axis=0, keepdims=True).astype(jnp.uint32)


def _load_new_kv_1row_f32(
    kv_merged_vmem_ref,
    q_row,
    *,
    interpret_mode: bool = False,
    mask_lo64: bool = False,
) -> tuple[jax.Array, jax.Array]:
    n_rows = kv_merged_vmem_ref.shape[0]
    step_r = min(32, n_rows)
    aligned_r = (q_row // step_r) * step_r
    sub_r = q_row - aligned_r
    if interpret_mode:
        blk = kv_merged_vmem_ref[pl.ds(aligned_r, step_r)].reshape(step_r, 4, 128)
        u8 = lax.bitcast_convert_type(blk, jnp.uint8)
        u32 = u8[:, 0, :].astype(jnp.uint32) | (u8[:, 1, :].astype(jnp.uint32) << 8)
    else:
        u32_ref = kv_merged_vmem_ref.bitcast(jnp.uint32).reshape(n_rows, 128)
        u32 = u32_ref[pl.ds(pl.multiple_of(aligned_r, step_r), step_r)]
    row_iota = lax.broadcasted_iota(jnp.int32, (step_r, 128), 0)
    row_mask = row_iota == sub_r
    if mask_lo64:
        # bd4 zero-pads d=64..127 in Q; scrub padded KV lanes before FP8->F32 to avoid 0.0*NaN.
        row_mask = row_mask & (lax.broadcasted_iota(jnp.int32, (step_r, 128), 1) < 64)
    u32_m = jnp.where(row_mask, u32, jnp.uint32(0))
    k_f8 = _u8_to_fp8(u32_m.astype(jnp.uint8), interpret_mode=interpret_mode)
    v_f8 = _u8_to_fp8((u32_m >> 8).astype(jnp.uint8), interpret_mode=interpret_mode)
    return (
        jnp.sum(k_f8.astype(jnp.float32), axis=0, keepdims=True),
        jnp.sum(v_f8.astype(jnp.float32), axis=0, keepdims=True),
    )


def _roll_lanes_fast(x: jax.Array, shift: int, *, interpret_mode: bool) -> jax.Array:
    if interpret_mode:
        return jnp.roll(x, shift=shift, axis=1)
    return pltpu.roll(x, shift=shift, axis=1)


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _pow2_div(x, denom: int):
    if _is_pow2(denom) and not isinstance(x, int):
        return lax.shift_right_logical(jnp.maximum(x, 0), denom.bit_length() - 1)
    return x // denom


def _pow2_cdiv(x, denom: int):
    if _is_pow2(denom) and not isinstance(x, int):
        return _pow2_div(jnp.maximum(x, 0) + (denom - 1), denom)
    return cdiv(x, denom)


def _pow2_mod(x, denom: int):
    if _is_pow2(denom) and not isinstance(x, int):
        return x & jnp.int32(denom - 1)
    return x % denom


def _run_ring_slots(n_iters, num_slots: int, ahead: int, step_fn) -> None:
    """Dispatches ring-slot iteration with bitmask on power-of-2 slots or branchless carry otherwise."""
    if _is_pow2(num_slots):
        mask = num_slots - 1

        @pl.loop(0, n_iters)
        def _pow2_loop(st_i):
            step_fn(st_i, st_i & mask, (st_i + ahead) & mask)

        return

    def _carry_loop(st_i, sl_pair):
        slot, fut_slot = sl_pair
        step_fn(st_i, slot, fut_slot)
        return (
            jnp.where(slot == num_slots - 1, jnp.int32(0), slot + 1),
            jnp.where(fut_slot == num_slots - 1, jnp.int32(0), fut_slot + 1),
        )

    lax.fori_loop(
        0,
        n_iters,
        _carry_loop,
        (jnp.int32(0), jnp.int32(ahead % num_slots)),
    )


def _rpad_seq_info(
    seq,
    *,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    num_page_indices: int,
    page_size: int,
    sliding_window: int | None,
    dq: int,
    probe: str | None = None,
    swa_compact_w_pg: int | None = None,
):
    q_start = cu_q_lens_ref[seq]
    q_end = cu_q_lens_ref[seq + 1]
    q_len = q_end - q_start
    kv_len = kv_lens_ref[seq]
    active = (q_len > 0) & (kv_len > 0) if dq == 1 else ((q_len == dq) & (kv_len >= dq))
    cache_kv = jnp.maximum(kv_len - dq, 0)
    if sliding_window is not None:
        first_key = jnp.maximum(cache_kv - (sliding_window - 1), 0)
        base_pg = _pow2_div(first_key, page_size)
        base = (
            first_key & jnp.int32(~(page_size - 1))
            if _is_pow2(page_size)
            else base_pg * page_size
        )
    else:
        first_key = jnp.int32(0)
        base_pg = jnp.int32(0)
        base = jnp.int32(0)
    rel_first = first_key - base
    rel_end = jnp.where(active, jnp.maximum(cache_kv - base, 0), 0)
    n_pages = _pow2_cdiv(rel_end, page_size)
    if probe == "dense_kv":
        n_pages = _pow2_cdiv(n_pages, 2)
        rel_end = jnp.minimum(rel_end, n_pages * page_size)
        rel_first = jnp.minimum(rel_first, rel_end)
    seq_pg_base = (
        jnp.int32(seq) * jnp.int32(swa_compact_w_pg)
        if swa_compact_w_pg is not None
        else (_pow2_cdiv(cu_kv_lens_ref[seq], page_size) + base_pg)
    )
    return q_start, active, kv_len, rel_first, rel_end, n_pages, seq_pg_base


def _start_fetch_bkv_pages(
    seq_pg_base,
    n_pages,
    slot,
    *,
    kv_cache_hbm_ref,
    bkv_vmem_ref,
    bkv_sems,
    page_indices_ref,
    num_page_indices: int,
    cfg: DecodeFastConfig,
    interpret_mode: bool,
    probe: str | None = None,
    quest_smem_ref=None,
    quest_smem_base=0,
    use_quest_smem: bool | jax.Array = False,
    use_quest_sub: bool = False,
    allow_sh_u8_u16: bool = False,
):
    if probe == "nodma":
        return

    def _run_coal_dma():
        def _cond_dma(i):
            return i < n_pages

        def _body_dma(i):
            pg0 = page_indices_ref[jnp.minimum(seq_pg_base + i, num_page_indices - 1)]

            def _ext_cond(run):
                nxt_idx = jnp.minimum(seq_pg_base + i + run, num_page_indices - 1)
                return (i + run < n_pages) & (page_indices_ref[nxt_idx] == pg0 + run)

            run = lax.while_loop(_ext_cond, lambda r: r + jnp.int32(1), jnp.int32(1))
            pltpu.make_async_copy(
                kv_cache_hbm_ref.at[pl.ds(pg0, run)],
                bkv_vmem_ref.at[slot, pl.ds(i, run)],
                bkv_sems.at[slot],
            ).start()
            return i + run

        lax.while_loop(_cond_dma, _body_dma, jnp.int32(0))

    if use_quest_sub and quest_smem_ref is not None:
        sub_rows = kv_cache_hbm_ref.shape[1] // 4
        n_phys_kv = kv_cache_hbm_ref.shape[0]

        def _dma_sub_page(i, _):
            def _do_sub(_):
                q_base = jnp.where(
                    use_quest_smem, quest_smem_base + i * 4, (-seq_pg_base - 1) + i * 4
                )
                smem_lim = quest_smem_ref.shape[0] - 1

                def _cond_sub(s_i):
                    return s_i < 4

                def _body_sub(s_i):
                    packed_id = quest_smem_ref[jnp.clip(q_base + s_i, 0, smem_lim)]
                    src_pg = jnp.clip(
                        lax.shift_right_logical(packed_id, jnp.int32(2)),
                        0,
                        n_phys_kv - 1,
                    )
                    src_sub0 = packed_id & jnp.int32(3)

                    def _ext_sub(run):
                        nxt_s = s_i + run
                        nxt_q = jnp.clip(q_base + nxt_s, 0, smem_lim)
                        return (
                            (nxt_s < 4)
                            & ((src_sub0 + run) < 4)
                            & (quest_smem_ref[nxt_q] == packed_id + run)
                        )

                    run = lax.while_loop(_ext_sub, lambda r: r + jnp.int32(1), jnp.int32(1))
                    pltpu.make_async_copy(
                        kv_cache_hbm_ref.at[src_pg, pl.ds(src_sub0 * sub_rows, run * sub_rows)],
                        bkv_vmem_ref.at[slot, i, pl.ds(s_i * sub_rows, run * sub_rows)],
                        bkv_sems.at[slot],
                    ).start()
                    return s_i + run

                lax.while_loop(_cond_sub, _body_sub, jnp.int32(0))

            def _do_full(_):
                pg_idx = jnp.clip(seq_pg_base + i, 0, num_page_indices - 1)
                pg = page_indices_ref[pg_idx]
                pltpu.make_async_copy(
                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                    bkv_vmem_ref.at[slot, pl.ds(i, 1)],
                    bkv_sems.at[slot],
                ).start()

            lax.cond(
                jnp.asarray(use_quest_smem, dtype=jnp.bool_) | (seq_pg_base < 0),
                _do_sub,
                _do_full,
                None,
            )

        lax.fori_loop(0, n_pages, _dma_sub_page, None)
        return

    def _dma_page(i, _):
        if quest_smem_ref is not None:
            q_idx = jnp.clip(
                jnp.where(use_quest_smem, quest_smem_base + i, (-seq_pg_base - 1) + i),
                0,
                quest_smem_ref.shape[0] - 1,
            )
            pi_idx = jnp.clip(seq_pg_base + i, 0, num_page_indices - 1)
            pg = jnp.where(
                use_quest_smem | (seq_pg_base < 0),
                quest_smem_ref[q_idx],
                page_indices_ref[pi_idx],
            )
        else:
            pg_idx = jnp.minimum(seq_pg_base + i, num_page_indices - 1)
            pg = page_indices_ref[pg_idx]
        pltpu.make_async_copy(
            kv_cache_hbm_ref.at[pl.ds(pg, 1)],
            bkv_vmem_ref.at[slot, pl.ds(i, 1)],
            bkv_sems.at[slot],
        ).start()

    if (
        cfg.loop_kind == "ring4k" or cfg.loop_kind.startswith("shared")
    ) and not interpret_mode:
        if (
            (
                (
                    bool(_ENABLE_SH_C16K_W119)
                    and cfg.loop_kind.startswith("shared")
                    and (cfg.chunk_sz == 16384)
                    and (cfg.max_ring_pages == 32)
                    and (
                        cfg.sh_sub_chunk == 2048
                        or (bool(_ENABLE_W125_PG1_QUAD_SH_LEAN) and cfg.sh_sub_chunk == 4096)
                    )
                )
                or allow_sh_u8_u16
            )
            and (quest_smem_ref is None)
        ):
            _mrp_d = cfg.max_ring_pages

            @pl.when(n_pages == _mrp_d)
            def _dma_sh_full():
                if num_page_indices >= _mrp_d:
                    _sb_c = jnp.clip(seq_pg_base, 0, num_page_indices - _mrp_d)
                    for _pf_i in range(_mrp_d):
                        pg = page_indices_ref[_sb_c + _pf_i]
                        pltpu.make_async_copy(
                            kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                            bkv_vmem_ref.at[slot, pl.ds(_pf_i, 1)],
                            bkv_sems.at[slot],
                        ).start()
                else:
                    for _pf_i in range(_mrp_d):
                        _dma_page(_pf_i, None)

            @pl.when(n_pages < _mrp_d)
            def _dma_sh_tail():
                _n4 = n_pages // 4

                @pl.loop(0, _n4)
                def _u4_t(g4):
                    bp = g4 * 4
                    for j4 in range(4):
                        _dma_page(bp + j4, None)

                @pl.loop(_n4 * 4, n_pages)
                def _ur_t(ir):
                    _dma_page(ir, None)
        else:
            lax.fori_loop(0, n_pages, _dma_page, None)
        return

    if (
        cfg.loop_kind in ("w7auto", "swafast", "swafast2")
        or (cfg.loop_kind == "swabatch" and cfg.coalesce_dma)
    ) and not interpret_mode:
        @pl.when(n_pages <= 8)
        def _short_coal():
            _run_coal_dma()

        @pl.when(n_pages > 8)
        def _long_direct():
            lax.fori_loop(0, n_pages, _dma_page, None)

        return

    if cfg.coalesce_dma and not interpret_mode:
        _run_coal_dma()
        return

    lax.fori_loop(0, n_pages, _dma_page, None)


def _zero_bkv_pages_u32(
    bkv_vmem_ref,
    slot,
    start_pg,
    end_pg,
    *,
    max_ring_pages: int,
    phys_page_rows: int,
    kv_pack_dense2: bool,
    interpret_mode: bool,
):
    if interpret_mode:
        z_f8 = jnp.zeros(bkv_vmem_ref.shape[2:], bkv_vmem_ref.dtype)

        def _z_interp(p_i, _):
            bkv_vmem_ref[slot, p_i] = z_f8

        lax.fori_loop(start_pg, end_pg, _z_interp, None)
        return
    if phys_page_rows <= 128:
        z_pg = jnp.zeros((phys_page_rows, 128), jnp.uint32)
        u32_ref = (
            bkv_vmem_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(max_ring_pages, phys_page_rows, 128)
        )
        lax.fori_loop(
            start_pg,
            end_pg,
            lambda p_i, _: u32_ref.__setitem__(p_i, z_pg),
            None,
        )
        return
    u32_flat = (
        bkv_vmem_ref.bitcast(jnp.uint32)
        .at[slot]
        .reshape(max_ring_pages * phys_page_rows, 128)
    )
    n_subs = phys_page_rows // 128
    z_128 = jnp.zeros((128, 128), jnp.uint32)
    lax.fori_loop(
        start_pg * n_subs,
        end_pg * n_subs,
        lambda s_i, _: u32_flat.__setitem__(
            pl.ds(pl.multiple_of(s_i * 128, 128), 128), z_128
        ),
        None,
    )


def _zero_all_bkv_slots_u32(
    bkv_vmem_ref,
    *,
    num_slots: int,
    max_ring_pages: int,
    phys_page_rows: int,
    interpret_mode: bool,
):
    """Zeroes ``bkv_vmem_ref`` once in 8-sublane ``uint32`` before any DMAs start."""
    if interpret_mode:
        z_f8 = jnp.zeros_like(bkv_vmem_ref[0, 0])
        for s_i in range(num_slots):
            for p_i in range(max_ring_pages):
                bkv_vmem_ref[s_i, p_i] = z_f8
        return
    if phys_page_rows <= 128:
        z_pg = jnp.zeros((phys_page_rows, 128), jnp.uint32)
        flat_u32 = bkv_vmem_ref.bitcast(jnp.uint32).reshape(
            num_slots * max_ring_pages, phys_page_rows, 128
        )
        lax.fori_loop(
            0,
            num_slots * max_ring_pages,
            lambda idx, _: flat_u32.__setitem__(idx, z_pg),
            None,
        )
        return
    n_subs = phys_page_rows // 128
    z_128 = jnp.zeros((128, 128), jnp.uint32)
    flat_u32 = bkv_vmem_ref.bitcast(jnp.uint32).reshape(
        num_slots * max_ring_pages * phys_page_rows, 128
    )
    lax.fori_loop(
        0,
        num_slots * max_ring_pages * n_subs,
        lambda s_i, _: flat_u32.__setitem__(
            pl.ds(pl.multiple_of(s_i * 128, 128), 128), z_128
        ),
        None,
    )


def _duo_seq_layout(
    kvl,
    rf_t,
    re_t,
    npg_t,
    act,
    *,
    w_pg: int,
    duo_sink_tokens: int,
    page_size: int,
):
    """Maps a seq into [0..duo_sink_tokens) U [tail] (split) or [0..cache_kv) (unsplit)."""
    duo_spg = cdiv(duo_sink_tokens, page_size)
    duo_s_cap = duo_spg * page_size
    cache_kv = jnp.maximum(kvl - 1, 0)
    tot_pg = _pow2_cdiv(cache_kv, page_size)
    use_split = act & (tot_pg > w_pg)
    sk_lim = jnp.where(use_split, jnp.int32(duo_sink_tokens), jnp.int32(0))
    rf_eff = jnp.where(act, jnp.where(use_split, duo_s_cap + rf_t, jnp.int32(0)), jnp.int32(0))
    re_eff = jnp.where(act, jnp.where(use_split, duo_s_cap + re_t, cache_kv), jnp.int32(0))
    npg = jnp.where(act, jnp.where(use_split, duo_spg + npg_t, tot_pg), jnp.int32(0))
    return sk_lim, rf_eff, re_eff, use_split, npg


def _duo_san_bounds(
    p_i: int,
    use_split,
    rf_eff,
    re_eff,
    *,
    duo_spg: int,
    duo_sink_tokens: int,
    page_size: int,
):
    """Returns per-slot-page ``(lo, hi)`` valid token bounds for DuoAttention sanitizing."""
    if p_i < duo_spg:
        sink_hi = min(duo_sink_tokens - p_i * page_size, page_size)
        return jnp.int32(0), jnp.where(
            use_split,
            jnp.int32(sink_hi),
            jnp.clip(re_eff - p_i * page_size, 0, page_size),
        )
    return (
        jnp.clip(rf_eff - p_i * page_size, 0, page_size),
        jnp.clip(re_eff - p_i * page_size, 0, page_size),
    )


def _default_swabatch_thresh(
    *,
    max_ring_pages: int,
    page_size: int,
    max_num_seqs: int,
    interpret_mode: bool,
    swabatch_thresh: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    """Drops the ``<=512``-token gear for ``B >= 32`` 512B ``>=4``-page swabatch windows."""
    if swabatch_thresh is not None:
        return swabatch_thresh
    if (
        (not interpret_mode)
        and (page_size >= 512)
        and (max_ring_pages >= 4)
        and (max_num_seqs >= 32)
    ):
        return (1024, 1536, 2048, 3072)
    return None


def _swabatch_gears(
    *,
    max_ring_pages: int,
    page_size: int,
    bypass_gears: bool = False,
    swabatch_thresh: tuple[int, ...] | None = None,
) -> list[tuple[int, int]]:
    """Returns deduplicated ``(thresh_tok, w_pg)`` gears below ``max_ring_pages``."""
    if bypass_gears:
        return []
    gears: list[tuple[int, int]] = []
    seen_pg: set[int] = set()
    thresh_list = (
        (256, 512, 1024, 1536, 2048, 3072) if swabatch_thresh is None else swabatch_thresh
    )
    for thresh in thresh_list:
        pg = cdiv(thresh, page_size)
        if pg >= max_ring_pages:
            break
        if gears and gears[-1][1] == pg:
            gears[-1] = (thresh, pg)
        elif pg not in seen_pg:
            gears.append((thresh, pg))
            seen_pg.add(pg)
    return gears


def _swa_seq_window_bounds(kv_len, *, page_size: int, eff_sw):
    """Computes ``(first_key, rel_first, rel_end)`` for a ``dq=1`` sequence."""
    cache_kv = jnp.maximum(kv_len - 1, 0)
    if eff_sw is not None:
        fk = jnp.maximum(cache_kv - (eff_sw - 1), 0)
        base = (
            fk & jnp.int32(~(page_size - 1))
            if _is_pow2(page_size)
            else _pow2_div(fk, page_size) * page_size
        )
        return fk, fk - base, cache_kv - base
    return jnp.int32(0), jnp.int32(0), cache_kv


def _scan_swa_max_re_early(
    n_active,
    *,
    max_thresh: int,
    kv_lens_ref,
    cu_q_lens_ref,
    page_size: int,
    eff_sw,
):
    """Scans active sequences for max relative window end, exiting once ``> max_thresh``."""
    def _cond(st):
        s_i, mx_re, _ = st
        return (s_i < n_active) & (mx_re <= max_thresh)

    def _body(st):
        s_i, mx_re, q_prev = st
        q_next = cu_q_lens_ref[s_i + 1]
        kvl = kv_lens_ref[s_i]
        act_i = ((q_next - q_prev) > 0) & (kvl > 0)
        _, _, re_i = _swa_seq_window_bounds(kvl, page_size=page_size, eff_sw=eff_sw)
        mx_re = jnp.where(act_i, jnp.maximum(mx_re, re_i), mx_re)
        return (s_i + 1, mx_re, q_next)

    _, max_re_b, _ = lax.while_loop(
        _cond,
        _body,
        (jnp.int32(0), jnp.int32(0), cu_q_lens_ref[0]),
    )
    return max_re_b


def _dispatch_swabatch_w_pg(
    max_re_b,
    *,
    max_ring_pages: int,
    page_size: int,
    run_fn,
    bypass_gears: bool = False,
    swabatch_thresh: tuple[int, ...] | None = None,
):
    """Dispatches active-window page count gears consistently across pre-DMA & compute."""
    gears = _swabatch_gears(
        max_ring_pages=max_ring_pages,
        page_size=page_size,
        bypass_gears=bypass_gears,
        swabatch_thresh=swabatch_thresh,
    )
    if not gears:
        run_fn(max_ring_pages)
        return
    prev = 0
    for idx, (thresh, pg) in enumerate(gears):
        cond = (
            (max_re_b <= thresh)
            if idx == 0
            else ((max_re_b > prev) & (max_re_b <= thresh))
        )

        @pl.when(cond)
        def _b_gear(p=pg):
            run_fn(p)

        prev = thresh

    @pl.when(max_re_b > prev)
    def _b_full():
        run_fn(max_ring_pages)


def _start_fetch_duo_pages(
    seq,
    slot,
    *,
    w_pg: int,
    duo_sink_tokens: int,
    page_size: int,
    sliding_window: int | None,
    kv_cache_hbm_ref,
    bkv_vmem_ref,
    bkv_sems,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    num_page_indices: int,
    probe: str | None = None,
):
    """Fetches [0..sink) + [local_tail) HBM pages into ``bkv_vmem_ref[slot]``."""
    if probe == "nodma":
        return jnp.int32(0)
    _, act, kvl, rf_t, re_t, npg_t, pb_t = _rpad_seq_info(
        seq,
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        num_page_indices=num_page_indices,
        page_size=page_size,
        sliding_window=sliding_window,
        dq=1,
        probe=probe,
    )
    _, _, _, use_split, npg = _duo_seq_layout(
        kvl,
        rf_t,
        re_t,
        npg_t,
        act,
        w_pg=w_pg,
        duo_sink_tokens=duo_sink_tokens,
        page_size=page_size,
    )
    pb_home = _pow2_cdiv(cu_kv_lens_ref[seq], page_size)
    duo_spg = cdiv(duo_sink_tokens, page_size)
    n_phys_pages = kv_cache_hbm_ref.shape[0]
    sem = bkv_sems.at[slot]
    for p_i in range(w_pg):
        @pl.when(p_i < npg)
        def _(pi=p_i):
            pg_raw = (
                (pb_home + pi)
                if pi < duo_spg
                else jnp.where(use_split, pb_t + (pi - duo_spg), pb_home + pi)
            )
            pg = jnp.clip(
                page_indices_ref[jnp.clip(pg_raw, 0, num_page_indices - 1)],
                0,
                n_phys_pages - 1,
            )
            pltpu.make_async_copy(
                kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                bkv_vmem_ref.at[slot, pl.ds(pi, 1)],
                sem,
            ).start()
    return npg


def _start_swabatch_group_dmas(
    g_idx,
    slot,
    w_pg: int,
    *,
    group_sz: int,
    n_active,
    kv_cache_hbm_ref,
    bkv_vmem_ref,
    bkv_sems,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    num_page_indices: int,
    page_size: int,
    sliding_window: int | None,
    duo_sink_tokens: int = 0,
    alt_source=None,
    pg_off_base: int | jax.Array = 0,
    pg_slot_off: int | jax.Array = 0,
    swa_compact_w_pg: int | None = None,
    swa_hoist_smem=None,
):
    """Starts fixed-byte (group_sz * w_pg) HBM->VMEM page DMAs for one swabatch group."""
    sem = bkv_sems.at[slot]
    if duo_sink_tokens > 0:
        if alt_source is not None:
            raise ValueError("alt_source does not support duo_sink_tokens > 0")
        n_phys_pages = kv_cache_hbm_ref.shape[0]
        duo_spg = cdiv(duo_sink_tokens, page_size)
        safe_pg = jnp.clip(page_indices_ref[num_page_indices - 1], 0, n_phys_pages - 1)
        sub_duo = []
        for sub in range(group_sz):
            seq = group_sz * g_idx + sub
            _, act, kvl, rf_t, re_t, npg_t, pb_t = _rpad_seq_info(
                seq,
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                num_page_indices=num_page_indices,
                page_size=page_size,
                sliding_window=sliding_window,
                dq=1,
            )
            act_seq = (seq < n_active) & act
            _, _, _, use_split, npg = _duo_seq_layout(
                kvl,
                rf_t,
                re_t,
                npg_t,
                act_seq,
                w_pg=w_pg,
                duo_sink_tokens=duo_sink_tokens,
                page_size=page_size,
            )
            seq_home = _pow2_cdiv(cu_kv_lens_ref[seq], page_size)
            pb_tail = jnp.where(use_split, pb_t, seq_home)
            pb_home = jnp.where(act_seq, jnp.clip(seq_home, 0, num_page_indices - 1), jnp.int32(0))
            pb_tail_s = jnp.where(act_seq, jnp.clip(pb_tail, 0, num_page_indices - 1), jnp.int32(0))
            pg0 = jnp.clip(page_indices_ref[pb_home], 0, n_phys_pages - 1)
            safe_pg = jnp.where(act_seq, pg0, safe_pg)
            sub_duo.append((act_seq, use_split, npg, pb_home, pb_tail_s, pg0))
        for sub, (act_seq, use_split, npg, pb_home, pb_tail_s, pg0) in enumerate(sub_duo):
            sub_fallback = jnp.where(act_seq, pg0, safe_pg)
            for p_i in range(w_pg):
                pg_idx_raw = (
                    (pb_home + p_i)
                    if p_i < duo_spg
                    else jnp.where(use_split, pb_tail_s + (p_i - duo_spg), pb_home + p_i)
                )
                pg_idx = jnp.clip(pg_idx_raw, 0, num_page_indices - 1)
                pg = jnp.where(
                    act_seq & (p_i < npg),
                    jnp.clip(page_indices_ref[pg_idx], 0, n_phys_pages - 1),
                    sub_fallback,
                )
                pltpu.make_async_copy(
                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                    bkv_vmem_ref.at[slot, pl.ds(sub * w_pg + p_i, 1)],
                    sem,
                ).start()
        return

    # 0cap: precompute sequence metadata once outside lax.cond; branch once per group on alt_source.
    seq_meta = []
    _use_swa_hoist_dma = bool(
        _ENABLE_W148_KN_META_HOIST
        and (swa_hoist_smem is not None)
        and (alt_source is None)
        and (sliding_window is not None)
        and (duo_sink_tokens == 0)
        and _swa_hoist_bounds_ok(sliding_window, page_size, kv_lens_ref.shape[0], 1)
    )
    if _use_swa_hoist_dma:
        base_seq = group_sz * g_idx
        max_s_idx = jnp.maximum(n_active - 1, 0)
        for sub in range(group_sz):
            seq = base_seq + sub
            seq_c = jnp.clip(seq, 0, max_s_idx)
            b_h = 2 + 3 * seq_c
            pb = swa_hoist_smem[b_h + 1]
            w2 = swa_hoist_smem[b_h + 2]
            act = (w2 & jnp.int32(1 << 12)) != 0
            npg = w2 & jnp.int32(0xFFF)
            seq_meta.append(((seq < n_active) & act, npg, pb))
    elif _ENABLE_SWA_LEAN_W121 and (kv_lens_ref.shape[0] >= 128):
        base_seq = group_sz * g_idx
        q_prev = cu_q_lens_ref[base_seq]
        for sub in range(group_sz):
            seq = base_seq + sub
            q_next = cu_q_lens_ref[seq + 1]
            kv_len = kv_lens_ref[seq]
            act = ((q_next - q_prev) > 0) & (kv_len > 0)
            q_prev = q_next
            fk, _, re_s = _swa_seq_window_bounds(
                kv_len, page_size=page_size, eff_sw=sliding_window
            )
            npg = _pow2_cdiv(re_s, page_size)
            if swa_compact_w_pg is not None:
                pb = jnp.int32(seq) * jnp.int32(swa_compact_w_pg)
            else:
                pb = _pow2_cdiv(cu_kv_lens_ref[seq], page_size) + (
                    _pow2_div(fk, page_size) if sliding_window is not None else jnp.int32(0)
                )
            seq_meta.append(((seq < n_active) & act, npg, pb))
    else:
        for sub in range(group_sz):
            seq = group_sz * g_idx + sub
            _, act, _, _, _, npg, pb = _rpad_seq_info(
                seq,
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                num_page_indices=num_page_indices,
                page_size=page_size,
                sliding_window=sliding_window,
                dq=1,
                swa_compact_w_pg=swa_compact_w_pg,
            )
            seq_meta.append(((seq < n_active) & act, npg, pb))

    def _issue_dmas(kv_hbm, pg_ref, max_pg_idx: int, off_base=0, slot_off=0) -> None:
        n_phys = kv_hbm.shape[0]
        _swa_compact_fast = bool(
            _ENABLE_SWA_LEAN_W121
            and (swa_compact_w_pg is not None)
            and (alt_source is None)
            and (w_pg <= swa_compact_w_pg)
            and isinstance(off_base, int)
            and (off_base == 0)
            and isinstance(slot_off, int)
            and (slot_off == 0)
            and (max_pg_idx >= w_pg - 1)
        )
        safe_pg = jnp.clip(pg_ref[slot_off + max_pg_idx], 0, n_phys - 1)
        sub_info = []
        pb_lim = (max_pg_idx - (w_pg - 1)) if _swa_compact_fast else max_pg_idx
        for act_seq, npg, pb in seq_meta:
            pb_safe = slot_off + jnp.where(
                act_seq, jnp.clip(pb - off_base, 0, pb_lim), jnp.int32(0)
            )
            pg0 = jnp.clip(pg_ref[pb_safe], 0, n_phys - 1)
            safe_pg = jnp.where(act_seq, pg0, safe_pg)
            sub_info.append((act_seq, npg, pb_safe, pg0))
        _swa_drop_clip = bool(_ENABLE_W123_DMA_BD4_LEAN and (alt_source is None))
        bkv_sl = bkv_vmem_ref.at[slot]
        for sub, (act_seq, npg, pb_safe, pg0) in enumerate(sub_info):
            sub_fallback = jnp.where(act_seq, pg0, safe_pg)
            for p_i in range(w_pg):
                if _ENABLE_SWA_LEAN_W121 and (p_i == 0):
                    pg = sub_fallback
                else:
                    pg_idx = (
                        (pb_safe + p_i)
                        if _swa_compact_fast
                        else jnp.clip(pb_safe + p_i, slot_off, slot_off + max_pg_idx)
                    )
                    raw_p = pg_ref[pg_idx]
                    pg = jnp.where(
                        act_seq & (p_i < npg),
                        raw_p if _swa_drop_clip else jnp.clip(raw_p, 0, n_phys - 1),
                        sub_fallback,
                    )
                pltpu.make_async_copy(
                    kv_hbm.at[pl.ds(pg, 1)],
                    bkv_sl.at[pl.ds(sub * w_pg + p_i, 1)],
                    sem,
                ).start()

    if alt_source is not None:
        dyn_is_full, alt_kv_ref, alt_pg_ref, _ = alt_source
        lax.cond(
            dyn_is_full,
            lambda _: _issue_dmas(alt_kv_ref, alt_pg_ref, int(alt_pg_ref.shape[0]) - 1, 0, 0),
            lambda _: _issue_dmas(kv_cache_hbm_ref, page_indices_ref, num_page_indices - 1, pg_off_base, pg_slot_off),
            None,
        )
    else:
        _issue_dmas(kv_cache_hbm_ref, page_indices_ref, num_page_indices - 1, pg_off_base, pg_slot_off)


def prepare_and_start_rpad_dmas(
    *,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    kv_cache_hbm_ref,
    bkv_vmem_ref,
    bkv_sems,
    sliding_window: int | None,
    cfg: DecodeFastConfig,
    one_block_per_seq: bool,
    decode_query_size: int = 1,
    kv_pack_dense2: bool = False,
    probe: str | None = None,
    interpret_mode: bool = False,
    b_tokens: int | None = None,
    init_sv_vmem_ref=None,
    use_grp_vec: bool | None = None,
    kv_pack_bd4: bool = False,
    alt_source=None,
    swabatch_thresh: tuple[int, ...] | None = None,
    swa_compact_w_pg: int | None = None,
    swa_hoist_smem=None,
    ful_hoist_smem=None,
) -> tuple[jax.Array, ...] | None:
    """Optionally pre-zeroes ``bkv_vmem_ref`` and fires initial RPAd page DMAs.

    Safe to call from a preceding fused VMEM stage (e.g. after ``b2`` weight DMAs
    drain and before ``w_qkv``/RoPE math) because it depends only on SMEM metadata,
    ``kv_cache_hbm_ref``, ``bkv_vmem_ref``, and ``bkv_sems``. Pass the returned
    state tuple directly as ``prestarted_bkv_state`` to ``_run_rpad_vmem_core``.
    Returns ``None`` when pre-starting is inapplicable (leaving ``_run_rpad_vmem_core``
    to run its normal startup path).
    """
    if (
        probe == "nocompute"
        or decode_query_size != 1
        or not one_block_per_seq
        or cfg.shared_group_size > 0
        or cfg.loop_kind == "shared16"
        or getattr(jax.typeof(page_indices_ref), "memory_space", None) == pltpu.HBM
    ):
        return None
    if cfg.loop_kind == "swabatch" and cfg.u4_flat:
        return None
    if _uses_ring4k_group(
        cfg,
        decode_query_size=decode_query_size,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        probe=probe,
        b_tokens=(kv_lens_ref.shape[0] if b_tokens is None else b_tokens),
        max_num_seqs=kv_lens_ref.shape[0],
    ):
        return None

    max_num_seqs = kv_lens_ref.shape[0]
    phys_page_rows = kv_cache_hbm_ref.shape[1]
    if kv_pack_bd4:
        kv_pack_dense2 = False
    page_size = (
        phys_page_rows * 4
        if kv_pack_bd4
        else (phys_page_rows * 2 if kv_pack_dense2 else phys_page_rows)
    )
    num_page_indices = page_indices_ref.shape[0]
    if alt_source is not None:
        _d_is_f, _, _, _alt_dist = alt_source
        n_active = jnp.clip(
            lax.cond(_d_is_f, lambda _: _alt_dist[0], lambda _: distribution_ref[0], None),
            0,
            max_num_seqs,
        )
    else:
        n_active = jnp.clip(distribution_ref[0], 0, max_num_seqs)
    duo_sink_tok = cfg.duo_sink_tokens
    eff_sw = (
        cfg.duo_window
        if (duo_sink_tok > 0 and (sliding_window is None or cfg.duo_window < sliding_window))
        else sliding_window
    )
    if alt_source is not None and eff_sw is not None:
        eff_sw = jnp.where(alt_source[0], jnp.int32(1 << 29), jnp.int32(eff_sw))

    _use_swa_hoist_pre = bool(
        _ENABLE_W148_KN_META_HOIST
        and (swa_hoist_smem is not None)
        and (alt_source is None)
        and (eff_sw is not None)
        and (duo_sink_tok == 0)
        and (probe is None)
        and _swa_hoist_bounds_ok(eff_sw, page_size, max_num_seqs, 1)
    )
    _use_ful_hoist_pre = bool(
        _ENABLE_W148_KN_META_HOIST
        and (ful_hoist_smem is not None)
        and (alt_source is None)
        and (eff_sw is None)
        and (duo_sink_tok == 0)
        and (probe is None)
        and (decode_query_size == 1)
    )
    if _use_ful_hoist_pre:
        @pl.when(ful_hoist_smem[0] == 0)
        def _lazy_pop_ful_pre():
            populate_ful_hoist_smem(
                kv_lens_ref=kv_lens_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=distribution_ref,
                ful_hoist_smem=ful_hoist_smem,
                page_size=page_size,
                dq=1,
            )

    def _seq_info(seq):
        if _use_swa_hoist_pre:
            return _unpack_swa_hoist_seq(swa_hoist_smem, seq, n_active)
        if _use_ful_hoist_pre:
            return _unpack_ful_hoist_seq(ful_hoist_smem, seq, n_active)
        return _rpad_seq_info(
            seq,
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            num_page_indices=num_page_indices,
            page_size=page_size,
            sliding_window=eff_sw,
            dq=1,
            probe=probe,
            swa_compact_w_pg=swa_compact_w_pg,
        )

    def _start_fetch(seq_pg_base, n_pages, slot):
        _start_fetch_bkv_pages(
            seq_pg_base,
            n_pages,
            slot,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            bkv_vmem_ref=bkv_vmem_ref,
            bkv_sems=bkv_sems,
            page_indices_ref=page_indices_ref,
            num_page_indices=num_page_indices,
            cfg=cfg,
            interpret_mode=interpret_mode,
            probe=probe,
        )

    if cfg.loop_kind == "swabatch":
        eff_b_tokens = max_num_seqs if b_tokens is None else int(b_tokens)
        can_grp_pre = _resolve_swabatch_group_flag(
            use_grp_vec,
            cfg=cfg,
            one_block_per_seq=one_block_per_seq,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            probe=probe,
            b_tokens=eff_b_tokens,
            max_num_seqs=max_num_seqs,
            bkv_slot_pages=bkv_vmem_ref.shape[1],
            has_init_sv=(
                True
                if (use_grp_vec is None and init_sv_vmem_ref is None)
                else (init_sv_vmem_ref is not None)
            ),
        )
        eff_swabatch_thresh = _default_swabatch_thresh(
            max_ring_pages=cfg.max_ring_pages,
            page_size=page_size,
            max_num_seqs=max_num_seqs,
            interpret_mode=interpret_mode,
            swabatch_thresh=swabatch_thresh,
        )
        _pre_early_scan = bool(
            _ENABLE_SWA_LEAN_W121
            and (max_num_seqs >= 128)
            and can_grp_pre
            and (use_grp_vec is True or init_sv_vmem_ref is not None)
            and (not cfg.u4_flat)
            and (duo_sink_tok == 0)
            and (probe != "dense_kv")
        )
        if _use_swa_hoist_pre:
            max_re_b = swa_hoist_smem[0]
            _swa_pk1 = swa_hoist_smem[1]
            min_pg_b = jnp.minimum(_swa_pk1 & jnp.int32(0xFFFF), jnp.int32(cfg.max_ring_pages))
            all_act_b = (_swa_pk1 & jnp.int32(1 << 16)) != 0
        elif _pre_early_scan:
            _pre_gears = _swabatch_gears(
                max_ring_pages=cfg.max_ring_pages,
                page_size=page_size,
                bypass_gears=False,
                swabatch_thresh=eff_swabatch_thresh,
            )
            if not _pre_gears:
                max_re_b = jnp.int32(cfg.max_ring_pages * page_size)
            else:
                max_re_b = _scan_swa_max_re_early(
                    n_active,
                    max_thresh=_pre_gears[-1][0],
                    kv_lens_ref=kv_lens_ref,
                    cu_q_lens_ref=cu_q_lens_ref,
                    page_size=page_size,
                    eff_sw=eff_sw,
                )
            min_pg_b, all_act_b = jnp.int32(0), jnp.bool_(False)
        else:
            def _scan_swa_b(s_i, acc):
                mx_re, mn_pg, all_a = acc
                _, act_i, kvl_i, rf_i, re_i, npg_i, _ = _seq_info(s_i)
                if duo_sink_tok > 0:
                    _, _, _, _, npg_i = _duo_seq_layout(
                        kvl_i,
                        rf_i,
                        re_i,
                        npg_i,
                        act_i,
                        w_pg=cfg.max_ring_pages,
                        duo_sink_tokens=duo_sink_tok,
                        page_size=page_size,
                    )
                return (
                    jnp.where(act_i, jnp.maximum(mx_re, re_i), mx_re),
                    jnp.where(act_i, jnp.minimum(mn_pg, npg_i), mn_pg),
                    all_a & act_i,
                )

            max_re_b, min_pg_b, all_act_b = lax.fori_loop(
                0,
                n_active,
                _scan_swa_b,
                (jnp.int32(0), jnp.int32(cfg.max_ring_pages), jnp.bool_(True)),
            )

        def _prep_swa(w_pg: int):
            grp_sz = cfg.swabatch_group_size

            def _prep_single():
                if not cfg.lazy_slot_zero:
                    @pl.when(min_pg_b < w_pg)
                    def _zero_prefix():
                        bkv_slot_pages = bkv_vmem_ref.shape[1]
                        for s_z in range(cfg.num_slots):
                            _zero_bkv_pages_u32(
                                bkv_vmem_ref,
                                s_z,
                                0,
                                w_pg,
                                max_ring_pages=bkv_slot_pages,
                                phys_page_rows=phys_page_rows,
                                kv_pack_dense2=kv_pack_dense2,
                                interpret_mode=interpret_mode,
                            )

                num_ahead_b = cfg.num_slots - 1
                for s_init in range(num_ahead_b):
                    @pl.when(s_init < n_active)
                    def _(si=s_init):
                        if duo_sink_tok > 0:
                            _start_fetch_duo_pages(
                                si,
                                si,
                                w_pg=w_pg,
                                duo_sink_tokens=duo_sink_tok,
                                page_size=page_size,
                                sliding_window=eff_sw,
                                kv_cache_hbm_ref=kv_cache_hbm_ref,
                                bkv_vmem_ref=bkv_vmem_ref,
                                bkv_sems=bkv_sems,
                                kv_lens_ref=kv_lens_ref,
                                page_indices_ref=page_indices_ref,
                                cu_q_lens_ref=cu_q_lens_ref,
                                cu_kv_lens_ref=cu_kv_lens_ref,
                                num_page_indices=num_page_indices,
                                probe=probe,
                            )
                        else:
                            _, _, _, _, _, n_pg, pg_base = _seq_info(si)
                            _start_fetch(pg_base, n_pg, si)

            if can_grp_pre:
                n_grp = (n_active + grp_sz - 1) // grp_sz

                def _start_pre_grp(gi):
                    _start_swabatch_group_dmas(
                        gi,
                        gi,
                        w_pg,
                        group_sz=grp_sz,
                        n_active=n_active,
                        kv_cache_hbm_ref=kv_cache_hbm_ref,
                        bkv_vmem_ref=bkv_vmem_ref,
                        bkv_sems=bkv_sems,
                        kv_lens_ref=kv_lens_ref,
                        page_indices_ref=page_indices_ref,
                        cu_q_lens_ref=cu_q_lens_ref,
                        cu_kv_lens_ref=cu_kv_lens_ref,
                        num_page_indices=num_page_indices,
                        page_size=page_size,
                        sliding_window=eff_sw,
                        duo_sink_tokens=duo_sink_tok,
                        alt_source=alt_source,
                        swa_compact_w_pg=swa_compact_w_pg,
                        swa_hoist_smem=swa_hoist_smem,
                    )

                if _ENABLE_SWA_LEAN_W121:
                    @pl.loop(0, jnp.minimum(n_grp, cfg.num_slots - 1))
                    def _pre_swa_init_lp(gi):
                        _start_pre_grp(gi)
                else:
                    for g_init in range(cfg.num_slots - 1):
                        @pl.when(g_init < n_grp)
                        def _(gi=g_init):
                            _start_pre_grp(gi)
            else:
                _prep_single()
        _dispatch_swabatch_w_pg(
            max_re_b,
            max_ring_pages=cfg.max_ring_pages,
            page_size=page_size,
            run_fn=_prep_swa,
            bypass_gears=(duo_sink_tok > 0),
            swabatch_thresh=eff_swabatch_thresh,
        )
        return (max_re_b, min_pg_b, all_act_b)

    use_branchless_sanitize = cfg.loop_kind in ("stream0b", "swabatch", "swafast")
    if use_branchless_sanitize and not cfg.lazy_slot_zero:
        _zero_all_bkv_slots_u32(
            bkv_vmem_ref,
            num_slots=cfg.num_slots,
            max_ring_pages=cfg.max_ring_pages,
            phys_page_rows=phys_page_rows,
            interpret_mode=interpret_mode,
        )

    num_ahead = cfg.num_slots - 1
    for s_init in range(num_ahead):
        @pl.when(s_init < n_active)
        def _(si=s_init):
            _, _, _, _, _, n_pg, pg_base = _seq_info(si)
            _start_fetch(pg_base, n_pg, si)
    return ()


def compact_swa_page_indices_smem(
    *,
    kv_lens_ref,
    page_indices_hbm_ref,
    cu_kv_lens_ref,
    distribution_ref,
    compact_smem_ref,
    pg_hbm_buf,
    pg_hbm_meta,
    pg_hbm_sem,
    w_pg: int,
    page_size: int,
    sliding_window: int,
    dq: int = 1,
) -> None:
    """Compact active ``[B, w_pg]`` SWA tail page IDs from HBM into SMEM once per step.

    Uses double-buffered ``pg_hbm_buf`` (``2 * pg_stride`` SMEM) with sequential-window
    prefetch over ``pg_hbm_sem.at[0]`` (at most one DMA in flight at a time).
    """
    max_num_seqs = kv_lens_ref.shape[0]
    num_page_indices = page_indices_hbm_ref.shape[0]
    pg_stride = pg_hbm_buf.shape[0] // 2
    if num_page_indices < pg_stride:
        raise ValueError(
            f"pg_hbm_buf stride {pg_stride} exceeds page_indices length {num_page_indices}"
        )
    if compact_smem_ref.shape[0] < max_num_seqs * w_pg:
        raise ValueError(
            f"compact_smem_ref size {compact_smem_ref.shape[0]} < {max_num_seqs * w_pg}"
        )
    n_active = jnp.clip(distribution_ref[0], 0, max_num_seqs)
    pg_hbm_meta[0] = 0
    pg_hbm_meta[1] = 0
    pg_hbm_meta[2] = -1
    pg_hbm_meta[3] = -1
    for p_z in range(w_pg):
        compact_smem_ref[p_z] = 0
    compact_smem_ref[max_num_seqs * w_pg - 1] = 0
    if compact_smem_ref.shape[0] > max_num_seqs * w_pg:
        compact_smem_ref[compact_smem_ref.shape[0] - 1] = 0

    def _wait_slot(sl_i):
        @pl.when(pg_hbm_meta[sl_i] != 0)
        def _w():
            dst_off = pl.multiple_of(sl_i * pg_stride, 128)
            dst = pg_hbm_buf.at[pl.ds(dst_off, pg_stride)]
            pltpu.make_async_copy(dst, dst, pg_hbm_sem.at[0]).wait()
            pg_hbm_meta[sl_i] = 0

    def _win_off(pb_s):
        max_off = jnp.maximum((num_page_indices - pg_stride) & jnp.int32(~127), 0)
        return pl.multiple_of(jnp.clip(pb_s & jnp.int32(~127), 0, max_off), 128)

    def _slot_hits(sl_i, pb_s, span_w):
        coff = pg_hbm_meta[2 + sl_i]
        return (
            (coff >= 0)
            & (pb_s >= coff)
            & (jnp.minimum(pb_s + span_w, num_page_indices) <= coff + pg_stride)
        )

    def _start_win(sl_i, off_al):
        dst_off = pl.multiple_of(sl_i * pg_stride, 128)
        pltpu.make_async_copy(
            page_indices_hbm_ref.at[pl.ds(off_al, pg_stride)],
            pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
            pg_hbm_sem.at[0],
        ).start()
        pg_hbm_meta[sl_i] = 1
        pg_hbm_meta[2 + sl_i] = off_al

    def _seq_pb(seq):
        cache_kv = jnp.maximum(kv_lens_ref[seq] - dq, 0)
        first_key = jnp.maximum(cache_kv - (sliding_window - 1), 0)
        return jnp.clip(
            _pow2_cdiv(cu_kv_lens_ref[seq], page_size) + _pow2_div(first_key, page_size),
            0,
            num_page_indices - 1,
        )

    @pl.when(n_active > 0)
    def _prime():
        o0 = _win_off(_seq_pb(jnp.int32(0)))
        _start_win(jnp.int32(0), o0)
        _wait_slot(jnp.int32(0))
        @pl.when(n_active > 1)
        def _pf_init():
            pb1 = _seq_pb(jnp.int32(1))

            @pl.when(~_slot_hits(jnp.int32(0), pb1, w_pg))
            def _do_pf1():
                _start_win(jnp.int32(1), _win_off(pb1))

    def _compact_seq(seq, cur_sl):
        pb = _seq_pb(seq)
        hit_cur = _slot_hits(cur_sl, pb, w_pg)
        alt_sl = 1 - cur_sl
        hit_alt = (~hit_cur) & _slot_hits(alt_sl, pb, w_pg)

        @pl.when(hit_alt)
        def _on_alt():
            _wait_slot(alt_sl)

        @pl.when(~(hit_cur | hit_alt))
        def _on_miss():
            _wait_slot(0)
            _wait_slot(1)
            _start_win(cur_sl, _win_off(pb))
            _wait_slot(cur_sl)

        next_sl = jnp.where(hit_alt, alt_sl, cur_sl)
        coff_use = pg_hbm_meta[2 + next_sl]
        slot_off = next_sl * pg_stride

        @pl.when(seq + 1 < n_active)
        def _pf_next():
            pb_n = _seq_pb(seq + 1)
            other_sl = 1 - next_sl
            already = _slot_hits(next_sl, pb_n, w_pg) | _slot_hits(other_sl, pb_n, w_pg)

            @pl.when(~already)
            def _do_pf():
                _wait_slot(other_sl)
                _start_win(other_sl, _win_off(pb_n))

        dst_base = seq * w_pg
        for p_i in range(w_pg):
            idx = jnp.clip(pb + p_i, 0, num_page_indices - 1)
            compact_smem_ref[dst_base + p_i] = pg_hbm_buf[
                slot_off + jnp.clip(idx - coff_use, 0, pg_stride - 1)
            ]
        return next_sl

    lax.fori_loop(0, n_active, _compact_seq, jnp.int32(0))
    _wait_slot(0)
    _wait_slot(1)


def _swa_hoist_bounds_ok(eff_sw: int | None, page_size: int, max_num_seqs: int, dq: int = 1) -> bool:
    """Return True when unpacked SWA hoist metadata fits cleanly in 3-word packed SMEM."""
    return (
        eff_sw is not None
        and eff_sw >= 0
        and (eff_sw + page_size) <= 65535
        and cdiv(eff_sw + page_size, page_size) <= 4095
        and (max_num_seqs * dq) <= 131071
    )


def _unpack_swa_hoist_seq(
    swa_hoist_smem,
    seq,
    n_active,
    *,
    kv_lens_ref=None,
    need_kvl: bool = False,
):
    """Unpack per-sequence SWA metadata cached in ``swa_hoist_smem``."""
    seq_c = jnp.clip(seq, 0, jnp.maximum(n_active - 1, 0))
    b = 2 + 3 * seq_c
    w0 = swa_hoist_smem[b + 0]
    w1 = swa_hoist_smem[b + 1]
    w2 = swa_hoist_smem[b + 2]
    act = (seq >= 0) & (seq < n_active) & ((w2 & jnp.int32(1 << 12)) != 0)
    q_r = w2 >> 13
    kvl = kv_lens_ref[seq_c] if (need_kvl and (kv_lens_ref is not None)) else jnp.int32(0)
    rf = jnp.where(act, w0 & jnp.int32(0xFFFF), jnp.int32(0))
    re = jnp.where(act, (w0 >> 16) & jnp.int32(0xFFFF), jnp.int32(0))
    npg = jnp.where(act, w2 & jnp.int32(0xFFF), jnp.int32(0))
    return q_r, act, kvl, rf, re, npg, w1


def _unpack_ful_hoist_seq(ful_hoist_smem, seq, n_active):
    """Unpack per-sequence FULL metadata cached in ``ful_hoist_smem``."""
    seq_c = jnp.clip(seq, 0, jnp.maximum(n_active - 1, 0))
    b = 2 + 4 * seq_c
    w0 = ful_hoist_smem[b + 0]
    w1 = ful_hoist_smem[b + 1]
    w2 = ful_hoist_smem[b + 2]
    w3 = ful_hoist_smem[b + 3]
    act = (seq >= 0) & (seq < n_active) & ((w3 & jnp.int32(1)) != 0)
    q_r = w3 >> 1
    rel_end = jnp.where(act, jnp.maximum(w1 - 1, 0), jnp.int32(0))
    tpg = jnp.where(act, w2, jnp.int32(0))
    return q_r, act, w1, jnp.int32(0), rel_end, tpg, w0


def populate_swa_hoist_smem(
    *,
    kv_lens_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    swa_hoist_smem,
    page_size: int,
    sliding_window: int,
    swa_compact_w_pg: int | None = None,
    dq: int = 1,
) -> None:
    """Populate hoisted SWA batch header + per-sequence metadata once before K-layer loop."""
    max_num_seqs = kv_lens_ref.shape[0]
    if swa_hoist_smem.shape[0] < 2 + 3 * max_num_seqs:
        raise ValueError(
            f"swa_hoist_smem len {swa_hoist_smem.shape[0]} < {2 + 3 * max_num_seqs}"
        )
    if not _swa_hoist_bounds_ok(sliding_window, page_size, max_num_seqs, dq):
        raise ValueError(
            f"SWA hoist bounds exceeded: sw={sliding_window}, ps={page_size}, B={max_num_seqs}, dq={dq}"
        )
    n_active = jnp.clip(distribution_ref[0], 0, max_num_seqs)

    def _scan_and_pack(s_i, acc):
        mx_re, mn_pg, all_a = acc
        q_r, act, _, rf, re, npg, pb = _rpad_seq_info(
            s_i,
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=None,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            num_page_indices=0,
            page_size=page_size,
            sliding_window=sliding_window,
            dq=dq,
            probe=None,
            swa_compact_w_pg=swa_compact_w_pg,
        )
        b = 2 + 3 * s_i
        swa_hoist_smem[b + 0] = (rf & jnp.int32(0xFFFF)) | ((re & jnp.int32(0xFFFF)) << 16)
        swa_hoist_smem[b + 1] = pb
        swa_hoist_smem[b + 2] = (
            (npg & jnp.int32(0xFFF))
            | jnp.where(act, jnp.int32(1 << 12), jnp.int32(0))
            | (q_r << 13)
        )
        return (
            jnp.where(act, jnp.maximum(mx_re, re), mx_re),
            jnp.where(act, jnp.minimum(mn_pg, npg), mn_pg),
            all_a & act,
        )

    max_re_b, min_pg_b, all_act_b = lax.fori_loop(
        0, n_active, _scan_and_pack, (jnp.int32(0), jnp.int32(0x7FFF), jnp.bool_(True))
    )
    swa_hoist_smem[0] = max_re_b
    swa_hoist_smem[1] = (min_pg_b & jnp.int32(0xFFFF)) | jnp.where(
        all_act_b, jnp.int32(1 << 16), jnp.int32(0)
    )


def populate_ful_hoist_smem(
    *,
    kv_lens_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    ful_hoist_smem,
    page_size: int,
    dq: int = 1,
) -> None:
    """Populate hoisted FULL per-sequence metadata once before K-layer loop."""
    max_num_seqs = kv_lens_ref.shape[0]
    if ful_hoist_smem.shape[0] < 2 + 4 * max_num_seqs:
        raise ValueError(
            f"ful_hoist_smem len {ful_hoist_smem.shape[0]} < {2 + 4 * max_num_seqs}"
        )
    n_active = jnp.clip(distribution_ref[0], 0, max_num_seqs)
    ful_hoist_smem[0] = jnp.int32(1)
    ful_hoist_smem[1] = jnp.int32(0)

    @pl.loop(0, n_active)
    def _pack_ful(s_i):
        q_r, act, kvl, _, _, total_pgs, pb = _rpad_seq_info(
            s_i,
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=None,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            num_page_indices=0,
            page_size=page_size,
            sliding_window=None,
            dq=dq,
            probe=None,
            swa_compact_w_pg=None,
        )
        b = 2 + 4 * s_i
        ful_hoist_smem[b + 0] = pb
        ful_hoist_smem[b + 1] = kvl
        ful_hoist_smem[b + 2] = total_pgs
        ful_hoist_smem[b + 3] = (q_r << 1) | jnp.where(act, jnp.int32(1), jnp.int32(0))


def _run_rpad_vmem_core(
    *,
    # Scalar prefetches
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    # Inputs / Outputs (VMEM & HBM refs).
    # For native TP=16 q8, pass q_vmem_ref shaped (B, 8, 128) (e.g. ref.at[:, pl.ds(0, 8), :]).
    q_vmem_ref,
    kv_merged_vmem_ref,
    gate_vmem_ref,
    kv_cache_hbm_ref,
    o_out_vmem_ref,
    updated_kv_cache_hbm_ref,
    # Scratches
    bkv_vmem_ref,
    state_vmem_ref,
    o_vmem_ref,
    kv_write_vmem_ref,
    init_sv_vmem_ref,
    written_cnt_smem_ref,
    bkv_sems,
    cache_write_sem,
    # Kernel parameters
    sm_scale: float,
    sliding_window: int | None,
    k_scale: float | None,
    v_scale: float | None,
    cfg: DecodeFastConfig,
    one_block_per_seq: bool,
    decode_query_size: int = 1,
    in_kernel_pack2: bool = False,
    has_gate: bool = False,
    out_norm_eps: float | None = None,
    kv_pack_dense2: bool = False,
    probe: str | None = None,
    interpret_mode: bool = False,
    prestarted_bkv_state: tuple[jax.Array, ...] | None = None,
    use_grp_vec: bool | None = None,
    skip_kv_write: bool = False,
    kv_pack_bd4: bool = False,
    k_summary_hbm_ref=None,
    quest_kmm_vmem_ref=None,
    quest_sc_vmem_ref=None,
    quest_words_vmem_ref=None,
    quest_dma_sem=None,
    quest_smem_base: int = 0,
    alt_source=None,
    swabatch_thresh: tuple[int, ...] | None = None,
    pg_hbm_buf=None,
    pg_hbm_meta=None,
    pg_hbm_sem=None,
    swa_compact_w_pg: int | None = None,
    swa_hoist_smem=None,
    ful_hoist_smem=None,
    reset_pg_hbm_meta: bool = True,
    cache_ful_sched: bool = False,
    ful_sched_meta_off: int | None = None,
):
    """Executes VMEM-resident decode RPA core (reusable in fused superkernels)."""
    max_num_tokens = q_vmem_ref.shape[0]
    max_num_seqs = kv_lens_ref.shape[0]
    phys_page_rows = kv_cache_hbm_ref.shape[1]
    if kv_pack_bd4:
        kv_pack_dense2 = False
    page_size = (
        phys_page_rows * 4
        if kv_pack_bd4
        else (phys_page_rows * 2 if kv_pack_dense2 else phys_page_rows)
    )
    num_page_indices = page_indices_ref.shape[0]
    num_slots = cfg.num_slots
    max_ring_pages = cfg.max_ring_pages
    bkv_slot_pages = bkv_vmem_ref.shape[1]
    max_ring_rows = max_ring_pages * page_size
    cast_pv_bf16 = bool(
        cfg.pv_bf16
        and (
            interpret_mode
            or cfg.fp8_dots
            or not (kv_pack_bd4 or kv_pack_dense2)
            or kv_cache_hbm_ref.dtype != jnp.float8_e4m3fn
        )
    )
    use_branchless_sanitize = cfg.loop_kind in ("stream0b", "swabatch", "swafast")
    can_grp_vec = _resolve_swabatch_group_flag(
        use_grp_vec if cfg.loop_kind == "swabatch" else None,
        cfg=cfg,
        one_block_per_seq=one_block_per_seq,
        decode_query_size=decode_query_size,
        kv_pack_dense2=kv_pack_dense2,
        probe=probe,
        b_tokens=max_num_tokens,
        max_num_seqs=max_num_seqs,
        bkv_slot_pages=bkv_slot_pages,
        has_init_sv=(init_sv_vmem_ref is not None),
    )
    can_rg_runtime = can_use_ring4k_group_runtime(
        cfg,
        decode_query_size=decode_query_size,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        probe=probe,
        b_tokens=max_num_tokens,
        max_num_seqs=max_num_seqs,
        bkv_slot_pages=bkv_slot_pages,
        has_init_sv=(init_sv_vmem_ref is not None),
    )
    if cfg.loop_kind == "ring4k" and use_grp_vec is not None:
        if bool(use_grp_vec) and not can_rg_runtime:
            raise ValueError(
                "use_grp_vec=True on ring4k requires sized bkv, init_sv, state_vmem, and valid ring_group_size"
            )
        can_rg_grp = bool(use_grp_vec)
    else:
        can_rg_grp = can_rg_runtime
    use_hoist_kv = (
        (cfg.hoist_new_kv or can_grp_vec or can_rg_grp)
        and decode_query_size == 1
        and init_sv_vmem_ref is not None
    )

    s_scale = float(sm_scale * (k_scale if k_scale is not None else 1.0))
    exp2_scale = float(s_scale * _LOG2_E)
    v_scale_val = float(v_scale) if v_scale is not None else 1.0

    dq = decode_query_size
    q_head_rows = q_vmem_ref.shape[1]
    q_out_head_rows = o_vmem_ref.shape[1]
    if can_rg_grp and state_vmem_ref.shape[1] < q_out_head_rows * cfg.ring_group_size:
        raise ValueError(
            f"ring4k group size {cfg.ring_group_size} requires state_vmem rows >= {q_out_head_rows * cfg.ring_group_size}, got {state_vmem_ref.shape[1]}"
        )
    q_rows = q_head_rows * dq
    q_out_rows = q_out_head_rows * dq
    if alt_source is not None:
        _d_is_f, _, _, _alt_dist = alt_source
        n_active = jnp.clip(
            lax.cond(_d_is_f, lambda _: _alt_dist[0], lambda _: distribution_ref[0], None),
            0,
            max_num_seqs,
        )
    else:
        n_active = jnp.clip(distribution_ref[0], 0, max_num_seqs)
    has_quest = (
        k_summary_hbm_ref is not None
        and quest_kmm_vmem_ref is not None
        and quest_sc_vmem_ref is not None
        and quest_words_vmem_ref is not None
        and quest_dma_sem is not None
        and cfg.quest_top_k > 0
        and sliding_window is None
        and probe is None
    )
    use_quest_sub = (
        has_quest
        and cfg.quest_subpage
        and (k_summary_hbm_ref.shape[1] == 4)
        and (kv_pack_bd4 or kv_pack_dense2)
        and (quest_kmm_vmem_ref.shape[1] * 4 <= 4096)
        and (quest_sc_vmem_ref.shape[1] >= quest_kmm_vmem_ref.shape[1] * 4)
    )
    q_sub_mult = 4 if use_quest_sub else 1
    duo_sink_tok = cfg.duo_sink_tokens
    eff_sw = (
        cfg.duo_window
        if (duo_sink_tok > 0 and (sliding_window is None or cfg.duo_window < sliding_window))
        else sliding_window
    )
    if alt_source is not None and eff_sw is not None:
        eff_sw = jnp.where(alt_source[0], jnp.int32(1 << 29), jnp.int32(eff_sw))

    if swa_compact_w_pg is not None:
        if eff_sw is None or duo_sink_tok > 0 or pg_hbm_buf is not None or alt_source is not None:
            raise ValueError(
                "swa_compact_w_pg requires sliding_window, duo_sink_tokens=0, pg_hbm_buf=None, and alt_source=None"
            )
        if num_page_indices < max_num_seqs * swa_compact_w_pg:
            raise ValueError(
                f"compacted page_indices_ref len {num_page_indices} < {max_num_seqs * swa_compact_w_pg}"
            )

    _use_swa_hoist = bool(
        _ENABLE_W148_KN_META_HOIST
        and (swa_hoist_smem is not None)
        and (alt_source is None)
        and (eff_sw is not None)
        and (duo_sink_tok == 0)
        and (probe is None)
        and (not has_quest)
        and (dq == 1)
        and _swa_hoist_bounds_ok(eff_sw, page_size, max_num_seqs, dq)
    )
    _use_ful_hoist = bool(
        _ENABLE_W148_KN_META_HOIST
        and (ful_hoist_smem is not None)
        and (alt_source is None)
        and (eff_sw is None)
        and (duo_sink_tok == 0)
        and (probe is None)
        and (not has_quest)
        and (dq == 1)
    )
    _can_cache_ful_sched = bool(
        _ENABLE_W148_KN_META_HOIST
        and _use_ful_hoist
        and cache_ful_sched
        and (max_num_tokens <= 512)
    )
    _eff_ful_meta_base = (
        max(2 + num_slots, int(ful_sched_meta_off))
        if (_can_cache_ful_sched and ful_sched_meta_off is not None)
        else (2 + num_slots)
    )
    if _use_ful_hoist:
        @pl.when(ful_hoist_smem[0] == 0)
        def _lazy_pop_ful_core():
            populate_ful_hoist_smem(
                kv_lens_ref=kv_lens_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=distribution_ref,
                ful_hoist_smem=ful_hoist_smem,
                page_size=page_size,
                dq=dq,
            )

    _swa_need_kvl = bool((not skip_kv_write) and (probe != "nokvwrite"))

    def seq_info(seq):
        if _use_swa_hoist:
            return _unpack_swa_hoist_seq(
                swa_hoist_smem,
                seq,
                n_active,
                kv_lens_ref=kv_lens_ref,
                need_kvl=_swa_need_kvl,
            )
        if _use_ful_hoist:
            return _unpack_ful_hoist_seq(ful_hoist_smem, seq, n_active)
        return _rpad_seq_info(
            seq,
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            num_page_indices=num_page_indices,
            page_size=page_size,
            sliding_window=eff_sw,
            dq=dq,
            probe=probe,
            swa_compact_w_pg=swa_compact_w_pg,
        )

    if pg_hbm_buf is not None:
        if reset_pg_hbm_meta:
            pg_hbm_meta[0] = 0
            pg_hbm_meta[1] = 0
            pg_hbm_meta[2] = -1
            pg_hbm_meta[3] = -1
        pg_stride = pg_hbm_buf.shape[0] // 2
        if num_page_indices < pg_stride:
            raise ValueError(
                f"pg_hbm_buf stride {pg_stride} exceeds page_indices length {num_page_indices}"
            )

        def _wait_pg_slot(slot_idx):
            @pl.when(pg_hbm_meta[slot_idx] != 0)
            def _wait_s():
                dst_off = pl.multiple_of(slot_idx * pg_stride, 128)
                dst = pg_hbm_buf.at[pl.ds(dst_off, pg_stride)]
                pltpu.make_async_copy(dst, dst, pg_hbm_sem.at[0]).wait()
                pg_hbm_meta[slot_idx] = 0

        def _drain_pg_sem():
            _wait_pg_slot(0)
            _wait_pg_slot(1)

        def _pg_slot_hits(slot_idx, pb_start, span_words):
            need_span = pg_stride if span_words is None else span_words
            cached_off = pg_hbm_meta[2 + slot_idx]
            return (
                (cached_off >= 0)
                & (pb_start >= cached_off)
                & (jnp.minimum(pb_start + need_span, num_page_indices) <= cached_off + pg_stride)
            )

        def _pg_win_off(pb_start):
            max_off = jnp.maximum((num_page_indices - pg_stride) & jnp.int32(~127), 0)
            return pl.multiple_of(jnp.clip(pb_start & jnp.int32(~127), 0, max_off), 128)

        def _prefetch_pg_window(slot_idx, pb_start, span_words=None, *, check_alt: bool = True):
            any_hit = _pg_slot_hits(slot_idx, pb_start, span_words)
            if check_alt:
                any_hit = any_hit | _pg_slot_hits(1 - slot_idx, pb_start, span_words)

            @pl.when(~any_hit)
            def _pf_pg_win():
                _drain_pg_sem()
                off_al = _pg_win_off(pb_start)
                dst_off = pl.multiple_of(slot_idx * pg_stride, 128)
                pltpu.make_async_copy(
                    page_indices_ref.at[pl.ds(off_al, pg_stride)],
                    pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
                    pg_hbm_sem.at[0],
                ).start()
                pg_hbm_meta[slot_idx] = 1
                pg_hbm_meta[2 + slot_idx] = off_al

        def _ensure_pg_window(slot_idx, key_id, pb_start, span_words=None, *, allow_alt: bool = True):
            hit_cur = _pg_slot_hits(slot_idx, pb_start, span_words)
            if allow_alt:
                alt_slot = 1 - slot_idx
                hit_alt = (~hit_cur) & _pg_slot_hits(alt_slot, pb_start, span_words)

                @pl.when(hit_cur)
                def _w_cur():
                    _wait_pg_slot(slot_idx)

                @pl.when(hit_alt)
                def _w_alt():
                    _wait_pg_slot(alt_slot)

                @pl.when(~(hit_cur | hit_alt))
                def _load_pg_win():
                    _drain_pg_sem()
                    off_al = _pg_win_off(pb_start)
                    dst_off = pl.multiple_of(slot_idx * pg_stride, 128)
                    pltpu.make_async_copy(
                        page_indices_ref.at[pl.ds(off_al, pg_stride)],
                        pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
                        pg_hbm_sem.at[0],
                    ).start()
                    pltpu.make_async_copy(
                        page_indices_ref.at[pl.ds(off_al, pg_stride)],
                        pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
                        pg_hbm_sem.at[0],
                    ).wait()
                    pg_hbm_meta[2 + slot_idx] = off_al

                use_slot = jnp.where(hit_alt, alt_slot, slot_idx)
                return use_slot * pg_stride, pg_hbm_meta[2 + use_slot]

            dst_off = pl.multiple_of(slot_idx * pg_stride, 128)
            _wait_pg_slot(slot_idx)

            @pl.when(~hit_cur)
            def _load_pg_win_cur():
                _drain_pg_sem()
                off_al = _pg_win_off(pb_start)
                pltpu.make_async_copy(
                    page_indices_ref.at[pl.ds(off_al, pg_stride)],
                    pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
                    pg_hbm_sem.at[0],
                ).start()
                pltpu.make_async_copy(
                    page_indices_ref.at[pl.ds(off_al, pg_stride)],
                    pg_hbm_buf.at[pl.ds(dst_off, pg_stride)],
                    pg_hbm_sem.at[0],
                ).wait()
                pg_hbm_meta[2 + slot_idx] = off_al

            return dst_off, pg_hbm_meta[2 + slot_idx]

    # Wave-160 (dec-rpa-w160, STRICT 0-ULP): On BD4 SH32 HBM pg_ful, allow_alt/check_alt
    # eliminates redundant 2x HBM->SMEM page-table DMAs in shared/private start_fetch_pages.
    _use_pg_hbm_alt_w160 = bool(kv_pack_bd4 and (cfg.shared_group_size == 32))

    def prefetch_fetch_pages(seq_pg_base, n_pages, *, use_quest_smem: bool | jax.Array = False, pg_slot=0):
        if pg_hbm_buf is None:
            return
        is_raw_pg = (~jnp.asarray(use_quest_smem, dtype=jnp.bool_)) & (seq_pg_base >= 0)

        @pl.when(is_raw_pg)
        def _pf_pg_win():
            _prefetch_pg_window(pg_slot, seq_pg_base, n_pages, check_alt=_use_pg_hbm_alt_w160)

    # Wave-160 (STRICT 0-ULP): Extend _w120_sh_u8_u16 to TP=8 D2 B=512 shared* (-4.74% 72K,
    # -2.76% 32K, -7.34% 128K SH32 15/15; preserves BD4 B=512 SH32).
    _w120_sh_u8_u16 = (
        bool(_ENABLE_PG1_LEAN_W120)
        and cfg.loop_kind.startswith("shared")
        and (
            (max_num_tokens <= 384)
            or (kv_pack_dense2 and (not kv_pack_bd4) and max_num_tokens == 512)
        )
        and (
            (cfg.max_ring_pages == 8)
            or (cfg.max_ring_pages == 16 and max_num_tokens >= 128)
        )
    )

    def start_fetch_pages(seq_pg_base, n_pages, slot, *, use_quest_smem: bool | jax.Array = False, quest_off: int = 0, pg_slot=0):
        pg_ref_use = page_indices_ref
        n_pg_use = num_page_indices
        pg_base_use = seq_pg_base
        if pg_hbm_buf is not None:
            is_raw_pg = (~jnp.asarray(use_quest_smem, dtype=jnp.bool_)) & (seq_pg_base >= 0)
            if _use_pg_hbm_alt_w160:
                dst_off, pg_off_al = lax.cond(
                    is_raw_pg,
                    lambda _: _ensure_pg_window(pg_slot, None, seq_pg_base, n_pages, allow_alt=True),
                    lambda _: (jnp.int32(0), jnp.int32(0)),
                    None,
                )
                pg_ref_use = pg_hbm_buf
                n_pg_use = 2 * pg_stride
                pg_base_use = jnp.where(is_raw_pg, dst_off + (seq_pg_base - pg_off_al), seq_pg_base)
            else:
                @pl.when(is_raw_pg)
                def _load_pg_win():
                    _ensure_pg_window(pg_slot, None, seq_pg_base, n_pages, allow_alt=False)

                pg_ref_use = pg_hbm_buf.at[pl.ds(pl.multiple_of(pg_slot * pg_stride, 128), pg_stride)]
                n_pg_use = pg_stride
                pg_base_use = jnp.where(is_raw_pg, seq_pg_base - pg_hbm_meta[2 + pg_slot], seq_pg_base)

        _start_fetch_bkv_pages(
            pg_base_use,
            n_pages,
            slot,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            bkv_vmem_ref=bkv_vmem_ref,
            bkv_sems=bkv_sems,
            page_indices_ref=pg_ref_use,
            num_page_indices=n_pg_use,
            cfg=cfg,
            interpret_mode=interpret_mode,
            probe=probe,
            quest_smem_ref=(written_cnt_smem_ref if has_quest else None),
            quest_smem_base=(quest_smem_base + quest_off * q_sub_mult if has_quest else 0),
            use_quest_smem=use_quest_smem,
            use_quest_sub=use_quest_sub,
            allow_sh_u8_u16=_w120_sh_u8_u16,
        )

    def wait_fetch_pages(n_pages, slot):
        if probe == "nodma":
            return

        @pl.when(n_pages > 0)
        def _():
            dst = bkv_vmem_ref.at[slot, pl.ds(0, n_pages)]
            pltpu.make_async_copy(dst, dst, bkv_sems.at[slot]).wait()

    def _pg_at(idx, *, pg_smem_ref=None, pg_smem_off=0, pg_slot_off=0):
        if pg_smem_ref is not None:
            slot_lim = (pg_stride - 1) if pg_stride > 0 else (pg_smem_ref.shape[0] - 1)
            return pg_smem_ref[pg_slot_off + jnp.clip(idx - pg_smem_off, 0, slot_lim)]
        return page_indices_ref[idx]

    def _quest_start_kmm_dma(slot, seq_pg_base, valid_pgs, *, pg_smem_ref=None, pg_smem_off=0, pg_slot_off=0):
        """Starts async HBM->VMEM DMA of k_summary for valid_pgs into quest_kmm_vmem_ref[slot]."""
        if not has_quest:
            return
        n_phys_kmm = k_summary_hbm_ref.shape[0]
        if interpret_mode:
            @pl.loop(0, valid_pgs)
            def _kmm_start(pi):
                pg = jnp.clip(
                    _pg_at(
                        jnp.clip(seq_pg_base + pi, 0, num_page_indices - 1),
                        pg_smem_ref=pg_smem_ref,
                        pg_smem_off=pg_smem_off,
                        pg_slot_off=pg_slot_off,
                    ),
                    0,
                    n_phys_kmm - 1,
                )
                pltpu.make_async_copy(
                    k_summary_hbm_ref.at[pl.ds(pg, 1)],
                    quest_kmm_vmem_ref.at[slot, pl.ds(pi, 1)],
                    quest_dma_sem.at[slot],
                ).start()
        else:
            def _cond_kmm(i):
                return i < valid_pgs

            def _body_kmm(i):
                pg0 = jnp.clip(
                    _pg_at(
                        jnp.clip(seq_pg_base + i, 0, num_page_indices - 1),
                        pg_smem_ref=pg_smem_ref,
                        pg_smem_off=pg_smem_off,
                        pg_slot_off=pg_slot_off,
                    ),
                    0,
                    n_phys_kmm - 1,
                )

                base_i = jnp.minimum(seq_pg_base + i, num_page_indices - 1)
                max_run = jnp.minimum(
                    jnp.minimum(valid_pgs - i, n_phys_kmm - pg0),
                    num_page_indices - base_i,
                )

                def _ext_kmm(r):
                    nxt_idx = jnp.minimum(base_i + r, num_page_indices - 1)
                    return (r < max_run) & (
                        _pg_at(nxt_idx, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off, pg_slot_off=pg_slot_off) == pg0 + r
                    )

                def _step_kmm(r):
                    def _eq(off_r, idx_r):
                        return (
                            _pg_at(idx_r, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off, pg_slot_off=pg_slot_off)
                            == pg0 + off_r
                        )

                    can_32 = lax.cond(
                        r + 32 <= max_run,
                        lambda r_: lax.cond(
                            _eq(r_ + 31, base_i + r_ + 31),
                            lambda r__: (
                                _eq(r__ + 1, base_i + r__ + 1)
                                & _eq(r__ + 2, base_i + r__ + 2)
                                & _eq(r__ + 3, base_i + r__ + 3)
                                & _eq(r__ + 4, base_i + r__ + 4)
                                & _eq(r__ + 5, base_i + r__ + 5)
                                & _eq(r__ + 6, base_i + r__ + 6)
                                & _eq(r__ + 7, base_i + r__ + 7)
                                & _eq(r__ + 8, base_i + r__ + 8)
                                & _eq(r__ + 9, base_i + r__ + 9)
                                & _eq(r__ + 10, base_i + r__ + 10)
                                & _eq(r__ + 11, base_i + r__ + 11)
                                & _eq(r__ + 12, base_i + r__ + 12)
                                & _eq(r__ + 13, base_i + r__ + 13)
                                & _eq(r__ + 14, base_i + r__ + 14)
                                & _eq(r__ + 15, base_i + r__ + 15)
                                & _eq(r__ + 16, base_i + r__ + 16)
                                & _eq(r__ + 17, base_i + r__ + 17)
                                & _eq(r__ + 18, base_i + r__ + 18)
                                & _eq(r__ + 19, base_i + r__ + 19)
                                & _eq(r__ + 20, base_i + r__ + 20)
                                & _eq(r__ + 21, base_i + r__ + 21)
                                & _eq(r__ + 22, base_i + r__ + 22)
                                & _eq(r__ + 23, base_i + r__ + 23)
                                & _eq(r__ + 24, base_i + r__ + 24)
                                & _eq(r__ + 25, base_i + r__ + 25)
                                & _eq(r__ + 26, base_i + r__ + 26)
                                & _eq(r__ + 27, base_i + r__ + 27)
                                & _eq(r__ + 28, base_i + r__ + 28)
                                & _eq(r__ + 29, base_i + r__ + 29)
                                & _eq(r__ + 30, base_i + r__ + 30)
                            ),
                            lambda r__: jnp.bool_(False),
                            r_,
                        ),
                        lambda r_: jnp.bool_(False),
                        r,
                    )
                    return jnp.where(can_32, r + jnp.int32(32), r + jnp.int32(1))

                run = lax.while_loop(_ext_kmm, _step_kmm, jnp.int32(1))
                pltpu.make_async_copy(
                    k_summary_hbm_ref.at[pl.ds(pg0, run)],
                    quest_kmm_vmem_ref.at[slot, pl.ds(i, run)],
                    quest_dma_sem.at[slot],
                ).start()
                return i + run

            lax.while_loop(_cond_kmm, _body_kmm, jnp.int32(0))

    def _quest_score_kmm_slot(
        slot, valid_pgs, q_row_start, n_seqs_q, max_n_seqs_q: int, sublane_idx: int,
        *, write_vmem: bool = True,
    ):
        """Waits on quest_dma_sem[slot], scores Q_pn @ K_mm.T with std_norm, and optionally writes sublane_idx."""
        if not has_quest:
            return None
        q_buf_pg = quest_kmm_vmem_ref.shape[1]
        n_sub_q = quest_kmm_vmem_ref.shape[2]
        q_buf_items = q_buf_pg * q_sub_mult

        dst_kmm = quest_kmm_vmem_ref.at[slot, pl.ds(0, valid_pgs)]
        pltpu.make_async_copy(dst_kmm, dst_kmm, quest_dma_sem.at[slot]).wait()

        # For n_sub_q > 1, unwritten sub-pages on partial tail page valid_pgs - 1 hold
        # +/-448.0 sentinels (or stale evicted sub-pages) that would collapse std_norm.
        # Page valid_pgs - 1 is always forced into the tail and excluded from valid_mid.
        stat_pgs = jnp.maximum(valid_pgs - 1, jnp.int32(1)) if n_sub_q > 1 else valid_pgs
        inv_v = jnp.float32(1.0) / jnp.maximum(
            (stat_pgs * q_sub_mult).astype(jnp.float32), jnp.float32(1.0)
        )
        # In BD4 mode, q_vmem_ref duplicates [q8, 0] in rows 0..7 and [0, q8] in rows 8..15;
        # scoring only rows 0..7 halves BD4 Quest MXU work and works with both mirrored and
        # unmirrored BD4 k_summary.
        q_sub_rows = 8 if kv_pack_bd4 else q_head_rows
        sh_grp_q = cfg.shared_group_size or (16 if cfg.loop_kind == "shared16" else 0)
        bkv_bytes_q = (
            num_slots
            * bkv_slot_pages
            * phys_page_rows
            * 4
            * 128
            * jnp.dtype(bkv_vmem_ref.dtype).itemsize
        )
        bkv_n_tiles = bkv_bytes_q // (128 * 128 * 4)
        n_sc_tiles = q_buf_items // 128
        # B=256 BD4 K=60 runs outer_b2_nobar=True near 63.94M VMEM; cap m_rows=64 there, 128 elsewhere.
        max_m_rows = 64 if (kv_pack_bd4 and max_num_seqs == 256) else 128
        cand_chunk_seqs = max(1, min(max_n_seqs_q, max_m_rows // q_sub_rows))
        use_bkv_staged = (
            (not interpret_mode)
            and kv_pack_bd4
            and sh_grp_q > 0
            and max_n_seqs_q >= 8
            and (cand_chunk_seqs > 1)
            and (max_n_seqs_q % cand_chunk_seqs == 0)
            and (max_m_rows % q_sub_rows == 0)
            and (q_buf_items % 128 == 0)
            and (bkv_bytes_q % (128 * 128 * 4) == 0)
            and (n_sc_tiles <= bkv_n_tiles)
        )
        # Non-staged SH64 fallback keeps chunk_seqs=1 so K=60 avoids 42M+ HLO register spills.
        chunk_seqs = cand_chunk_seqs if use_bkv_staged else 1
        n_q_chunks = (
            1
            if max_n_seqs_q <= 1
            else (cdiv(max_n_seqs_q, chunk_seqs) if use_bkv_staged else max_n_seqs_q)
        )
        row_acc = jnp.full((1, q_buf_items), jnp.float32(-1e9), dtype=jnp.float32)
        contig_kmm = kv_pack_bd4 or use_quest_sub
        k_flat_n = (
            (
                quest_kmm_vmem_ref[slot].reshape(q_buf_pg * n_sub_q, 256)
                if contig_kmm
                else jnp.concatenate(
                    [quest_kmm_vmem_ref[slot, :, si, :] for si in range(n_sub_q)],
                    axis=0,
                )
            )
            if (n_sub_q > 1 and not use_bkv_staged)
            else None
        )

        def _score_q_chunk(s_off, n_valid_s, acc_in):
            if kv_pack_bd4:
                q_blk = (
                    q_vmem_ref[q_row_start + s_off, pl.ds(0, 8), :]
                    if chunk_seqs == 1
                    else q_vmem_ref[pl.ds(q_row_start + s_off, chunk_seqs), pl.ds(0, 8), :].reshape(chunk_seqs * 8, 128)
                )
            else:
                q_blk = (
                    q_vmem_ref[q_row_start + s_off]
                    if chunk_seqs == 1
                    else q_vmem_ref[pl.ds(q_row_start + s_off, chunk_seqs), :, :].reshape(chunk_seqs * q_head_rows, 128)
                )
            q_pn = jnp.concatenate([jnp.maximum(q_blk, 0.0), jnp.minimum(q_blk, 0.0)], axis=1)
            if use_bkv_staged:
                bkv_sc_tiles = bkv_vmem_ref.bitcast(jnp.float32).reshape(-1, 128, 128)
                m_rows = chunk_seqs * q_sub_rows
                stat_items = stat_pgs * q_sub_mult

                def _pass1_tile(ti, r_sum):
                    c0 = ti * 128
                    if n_sub_q == 1:
                        k_st = quest_kmm_vmem_ref[slot, pl.ds(c0, 128), 0, :]
                        sc_t = jnp.matmul(q_pn, k_st.T, preferred_element_type=jnp.float32)
                    elif use_quest_sub:
                        p0 = ti * 32
                        k_st = quest_kmm_vmem_ref[slot, pl.ds(p0, 32), :, :].reshape(128, 256)
                        sc_t = jnp.matmul(q_pn, k_st.T, preferred_element_type=jnp.float32)
                    else:
                        k_st = (
                            quest_kmm_vmem_ref[slot, pl.ds(c0, 128), :, :].reshape(128 * n_sub_q, 256)
                            if contig_kmm
                            else jnp.concatenate(
                                [quest_kmm_vmem_ref[slot, pl.ds(c0, 128), si, :] for si in range(n_sub_q)],
                                axis=0,
                            )
                        )
                        sc_f = jnp.matmul(q_pn, k_st.T, preferred_element_type=jnp.float32)
                        sc_t = (
                            jnp.max(sc_f.reshape(m_rows, 128, n_sub_q), axis=2)
                            if contig_kmm
                            else jnp.max(sc_f.reshape(m_rows, n_sub_q, 128), axis=1)
                        )
                    p_col_t = (c0 + lax.broadcasted_iota(jnp.int32, (m_rows, 128), 1)) < stat_items
                    sc_m_t = jnp.where(p_col_t, sc_t, jnp.float32(0.0))
                    bkv_sc_tiles[ti, pl.ds(0, m_rows), :] = sc_m_t
                    return r_sum + jnp.sum(sc_m_t, axis=1, keepdims=True)

                row_sum = lax.fori_loop(
                    0, n_sc_tiles, _pass1_tile, jnp.zeros((m_rows, 1), dtype=jnp.float32)
                )
                row_mean = row_sum * inv_v

                def _pass2_tile(ti, r_var):
                    p_col_t = (
                        ti * 128 + lax.broadcasted_iota(jnp.int32, (m_rows, 128), 1)
                    ) < stat_items
                    rel_t = jnp.where(
                        p_col_t, bkv_sc_tiles[ti, pl.ds(0, m_rows), :] - row_mean, jnp.float32(0.0)
                    )
                    bkv_sc_tiles[ti, pl.ds(0, m_rows), :] = rel_t
                    return r_var + jnp.sum(rel_t * rel_t, axis=1, keepdims=True)

                row_var = lax.fori_loop(
                    0, n_sc_tiles, _pass2_tile, jnp.zeros((m_rows, 1), dtype=jnp.float32)
                )
                inv_std = lax.rsqrt(row_var * inv_v + jnp.float32(1e-6))

                @pl.loop(0, n_sc_tiles)
                def _pass3_tile(ti):
                    p_col_t = (
                        ti * 128 + lax.broadcasted_iota(jnp.int32, (m_rows, 128), 1)
                    ) < stat_items
                    row_act_t = lax.broadcasted_iota(jnp.int32, (m_rows, 128), 0) < (
                        n_valid_s * q_sub_rows
                    )
                    norm_t = jnp.where(
                        row_act_t & p_col_t,
                        bkv_sc_tiles[ti, pl.ds(0, m_rows), :] * inv_std,
                        jnp.float32(-1e9),
                    )
                    col_mx = jnp.broadcast_to(jnp.max(norm_t, axis=0, keepdims=True), (8, 128))
                    cur_t = quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)]
                    nxt_t = jnp.maximum(cur_t, col_mx)
                    if write_vmem:
                        r_mask_8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0) == sublane_idx
                        quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)] = jnp.where(r_mask_8, nxt_t, cur_t)
                    else:
                        quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)] = nxt_t

                return acc_in

            if n_sub_q == 1:
                k_c = quest_kmm_vmem_ref[slot, :, 0, :]
                sc = jnp.matmul(q_pn, k_c.T, preferred_element_type=jnp.float32)
            else:
                sc_flat = jnp.matmul(q_pn, k_flat_n.T, preferred_element_type=jnp.float32)
                if use_quest_sub:
                    sc = sc_flat
                elif contig_kmm:
                    sc = jnp.max(
                        sc_flat.reshape(sc_flat.shape[0], q_buf_pg, n_sub_q), axis=2
                    )
                else:
                    sc = jnp.max(
                        sc_flat.reshape(sc_flat.shape[0], n_sub_q, q_buf_pg), axis=1
                    )
            p_col = lax.broadcasted_iota(jnp.int32, sc.shape, 1) < (stat_pgs * q_sub_mult)
            sc_m = jnp.where(p_col, sc, jnp.float32(0.0))
            row_mean = jnp.sum(sc_m, axis=1, keepdims=True) * inv_v
            rel = jnp.where(p_col, sc_m - row_mean, jnp.float32(0.0))
            row_var = jnp.sum(rel * rel, axis=1, keepdims=True) * inv_v
            if chunk_seqs > 1:
                row_act = lax.broadcasted_iota(jnp.int32, sc.shape, 0) < (n_valid_s * q_sub_rows)
                rel = jnp.where(row_act & p_col, rel * lax.rsqrt(row_var + jnp.float32(1e-6)), jnp.float32(-1e9))
            else:
                rel = jnp.where(p_col, rel * lax.rsqrt(row_var + jnp.float32(1e-6)), jnp.float32(-1e9))
            return jnp.maximum(acc_in, jnp.max(rel, axis=0, keepdims=True))

        if use_bkv_staged:
            z_tile = jnp.full((8, 128), jnp.float32(-1e9), dtype=jnp.float32)

            @pl.loop(0, n_sc_tiles)
            def _init_sc_t(ti):
                if write_vmem:
                    r_init_m = lax.broadcasted_iota(jnp.int32, (8, 128), 0) == sublane_idx
                    cur_i = quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)]
                    quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)] = jnp.where(
                        r_init_m, z_tile, cur_i
                    )
                else:
                    quest_sc_vmem_ref[:, pl.ds(ti * 128, 128)] = z_tile

            @pl.loop(0, n_q_chunks)
            def _q_lp_st(ci):
                s0 = ci * chunk_seqs
                n_vs = jnp.maximum(jnp.minimum(n_seqs_q - s0, chunk_seqs), 0)

                @pl.when(n_vs > 0)
                def _run_st():
                    _score_q_chunk(s0, n_vs, row_acc)

            if not write_vmem:
                row_acc = quest_sc_vmem_ref[:, pl.ds(0, q_buf_items)][0:1]
            return row_acc

        if n_q_chunks == 1:
            row_acc = _score_q_chunk(0, n_seqs_q, row_acc)
        else:
            def _q_chk_body(ci, acc_in):
                s0 = ci * chunk_seqs
                n_vs = jnp.maximum(jnp.minimum(n_seqs_q - s0, chunk_seqs), 0)
                return lax.cond(
                    n_vs > 0,
                    lambda a: _score_q_chunk(s0, n_vs, a),
                    lambda a: a,
                    acc_in,
                )
            row_acc = lax.fori_loop(0, n_q_chunks, _q_chk_body, row_acc)

        if write_vmem:
            r_mask = lax.broadcasted_iota(jnp.int32, (8, q_buf_items), 0) == sublane_idx
            quest_sc_vmem_ref[:, pl.ds(0, q_buf_items)] = jnp.where(
                r_mask, jnp.broadcast_to(row_acc, (8, q_buf_items)), quest_sc_vmem_ref[:, pl.ds(0, q_buf_items)]
            )
        return row_acc

    def _quest_score_to_row(
        seq_pg_base, valid_pgs, q_row_start, n_seqs_q, max_n_seqs_q: int, sublane_idx: int,
        *, write_vmem: bool = True, pg_smem_ref=None, pg_smem_off=0,
    ):
        """DMAs k_summary for valid_pgs, scores Q_pn @ K_mm.T with std_norm, and writes row max into sublane_idx."""
        if not has_quest:
            return None
        _quest_start_kmm_dma(0, seq_pg_base, valid_pgs, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off)
        return _quest_score_kmm_slot(
            0, valid_pgs, q_row_start, n_seqs_q, max_n_seqs_q, sublane_idx, write_vmem=write_vmem
        )

    def _quest_pack_mask_stride32(mask_8):
        """Packs (8, q_buf_items) bool mask into (8, 128) using 1 roll per 128-item tile.

        Tile t_i (0..n_128_tiles-1, <=32) places its 4 32-bit words at lanes:
          32+t_i (items +0..31), 64+t_i (+32..63), 96+t_i (+64..95), t_i (+96..127).
        """
        q_buf_items = mask_8.shape[1]
        lanes = lax.broadcasted_iota(jnp.int32, (8, q_buf_items), 1)
        w = jnp.left_shift(mask_8.astype(jnp.int32), lanes & jnp.int32(31))
        for sh in (16, 8, 4, 2, 1):
            w = w | _roll_lanes_fast(w, sh, interpret_mode=interpret_mode)
        w_m = jnp.where((lanes & jnp.int32(31)) == 31, w, jnp.int32(0))
        acc128 = jnp.zeros((8, 128), dtype=jnp.int32)
        n_128_tiles = q_buf_items // 128
        for t_i in range(n_128_tiles):
            tile = w_m[:, pl.ds(t_i * 128, 128)]
            acc128 = acc128 | _roll_lanes_fast(tile, (t_i + 1) % 128, interpret_mode=interpret_mode)
        return acc128

    def _quest_words_t_ref():
        """Returns (128, 128) int32 VMEM ref for roll-free dynamic row reads."""
        return quest_words_vmem_ref

    def _quest_pack_mask_to_words(mask_8):
        """Packs an (8, q_buf_items) boolean mask into 32-bit words in quest_words_vmem_ref."""
        q_buf_items = mask_8.shape[1]
        lanes = lax.broadcasted_iota(jnp.int32, (8, q_buf_items), 1)
        w = jnp.left_shift(mask_8.astype(jnp.int32), lanes & jnp.int32(31))
        for sh in (16, 8, 4, 2, 1):
            w = w | _roll_lanes_fast(w, sh, interpret_mode=interpret_mode)
        w_m = jnp.where((lanes & jnp.int32(31)) == 31, w, jnp.int32(0))
        acc128 = jnp.zeros((8, 128), dtype=jnp.int32)
        c_lanes = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
        n_128_tiles = q_buf_items // 128
        for t_i in range(n_128_tiles):
            tile = w_m[:, pl.ds(t_i * 128, 128)]
            for j_w, src_c in enumerate((31, 63, 95, 127)):
                dst_c = t_i * 4 + j_w
                sh_c = (dst_c - src_c) % 128
                one_w = jnp.where(c_lanes == src_c, tile, jnp.int32(0))
                if sh_c != 0:
                    one_w = _roll_lanes_fast(one_w, sh_c, interpret_mode=interpret_mode)
                acc128 = acc128 | one_w
        quest_words_vmem_ref[:, :] = acc128

    def _quest_bisect_and_pack(valid_pgs_8, raw_sc=None, *, two_pass: bool = False):
        """Runs parallel VPU bisection across 8 sublanes and packs 32-bit selection masks."""
        if not has_quest:
            return None
        q_buf_pg = quest_kmm_vmem_ref.shape[1]
        q_buf_items = q_buf_pg * q_sub_mult
        top_k = cfg.quest_top_k
        n_sink_pg = min(1 if use_quest_sub else 2, top_k)
        n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
        target_k = (top_k - n_sink_pg - n_tail_pg) * q_sub_mult

        lanes = lax.broadcasted_iota(jnp.int32, (8, q_buf_items), 1)
        vpg_b = valid_pgs_8[:, :1] if valid_pgs_8.shape[1] != q_buf_items else valid_pgs_8
        if use_quest_sub:
            p_in_buf = lax.shift_right_logical(lanes, jnp.int32(2))
            valid_mid = (p_in_buf >= n_sink_pg) & (p_in_buf < (vpg_b - n_tail_pg))
        else:
            valid_mid = (lanes >= n_sink_pg) & (lanes < (vpg_b - n_tail_pg))
        if raw_sc is None:
            raw_sc = quest_sc_vmem_ref[:, pl.ds(0, q_buf_items)]
        mid_sc = jnp.where(valid_mid, raw_sc, jnp.float32(-1e9))
        hi0 = jnp.max(mid_sc, axis=1, keepdims=True)
        lo0 = jnp.min(jnp.where(valid_mid, raw_sc, jnp.float32(1e9)), axis=1, keepdims=True)

        def _bis(_, st):
            lo, hi = st
            mid = jnp.float32(0.5) * (lo + hi)
            cnt = jnp.sum((mid_sc >= mid).astype(jnp.int32), axis=1, keepdims=True)
            return (jnp.where(cnt >= target_k, mid, lo), jnp.where(cnt >= target_k, hi, mid))

        n_bis = 12 if two_pass else 10
        lo_fin, hi_fin = lax.fori_loop(0, n_bis, _bis, (lo0, hi0))
        if quest_words_vmem_ref.shape[0] >= 128:
            if two_pass:
                # Pack both strict (> hi_fin) and tie ([lo_fin, hi_fin]) masks into a single
                # (128, 128) transposed VMEM table (cols 0..7 = strict, cols 8..15 = tie) so
                # extraction reads dynamic rows with 0 VMEM rolls and 0 VMEM->SALU RAW stalls.
                strict_acc = _quest_pack_mask_stride32(mid_sc > hi_fin)
                tie_acc = _quest_pack_mask_stride32((mid_sc >= lo_fin) & (mid_sc <= hi_fin))
                both_t = jnp.concatenate([strict_acc, tie_acc], axis=0).T  # (128, 16)
                _quest_words_t_ref()[:, :] = jnp.pad(both_t, ((0, 0), (0, 112)))
                return True
            strict_acc = _quest_pack_mask_stride32(mid_sc >= lo_fin)
            _quest_words_t_ref()[:, :] = jnp.pad(strict_acc.T, ((0, 0), (0, 120)))
            return "single_t"
        if two_pass:
            _quest_pack_mask_to_words(mid_sc > hi_fin)
            return (mid_sc >= lo_fin) & (mid_sc <= hi_fin)
        _quest_pack_mask_to_words(mid_sc >= lo_fin)
        return None

    def _quest_init_sink_cursor(seq_pg_base, out_smem_off, *, pg_smem_ref=None, pg_smem_off=0, pg_slot_off=0):
        """Writes sink page (or sub-page) IDs and initializes the middle cursor in tail slot [top_k_items - 1]."""
        top_k = cfg.quest_top_k
        n_sink_pg = min(1 if use_quest_sub else 2, top_k)
        n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
        top_k_items = top_k * q_sub_mult
        n_sink_items = n_sink_pg * q_sub_mult
        target_k = (top_k - n_sink_pg - n_tail_pg) * q_sub_mult
        smem_dst = quest_smem_base + out_smem_off
        for si_k in range(n_sink_pg):
            pg_id = _pg_at(
                jnp.clip(seq_pg_base + si_k, 0, num_page_indices - 1),
                pg_smem_ref=pg_smem_ref,
                pg_smem_off=pg_smem_off,
                pg_slot_off=pg_slot_off,
            )
            if use_quest_sub:
                for ss in range(4):
                    written_cnt_smem_ref[smem_dst + si_k * 4 + ss] = (pg_id << 2) | jnp.int32(ss)
            else:
                written_cnt_smem_ref[smem_dst + si_k] = pg_id
        if target_k > 0:
            # Reuse tail slot [top_k_items - 1] as temp position cursor before writing tail pages.
            written_cnt_smem_ref[smem_dst + top_k_items - 1] = n_sink_items

    def _quest_scan_word(wv, base_p, seq_pg_base, out_smem_off, *, pg_smem_ref=None, pg_smem_off=0, pg_slot_off=0):
        """Extracts set bits from a 32-item word into SMEM up to target_k middle items."""
        top_k = cfg.quest_top_k
        n_sink_pg = min(1 if use_quest_sub else 2, top_k)
        n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
        top_k_items = top_k * q_sub_mult
        n_sink_items = n_sink_pg * q_sub_mult
        target_k = (top_k - n_sink_pg - n_tail_pg) * q_sub_mult
        if target_k <= 0:
            return
        smem_dst = quest_smem_base + out_smem_off
        pos_slot = smem_dst + top_k_items - 1

        def _cond(st):
            return (st[0] != 0) & (st[1] < (n_sink_items + target_k))

        def _body(st):
            m, pos = st
            bit = m & (-m)
            tz = jnp.int32(31) - lax.clz(bit)
            rel_pg = base_p + (lax.shift_right_logical(tz, jnp.int32(2)) if use_quest_sub else tz)
            pg_id = _pg_at(
                jnp.clip(seq_pg_base + rel_pg, 0, num_page_indices - 1),
                pg_smem_ref=pg_smem_ref,
                pg_smem_off=pg_smem_off,
                pg_slot_off=pg_slot_off,
            )
            written_cnt_smem_ref[smem_dst + pos] = (
                ((pg_id << 2) | (tz & jnp.int32(3))) if use_quest_sub else pg_id
            )
            return (m ^ bit, pos + 1)

        _, np_pos = lax.while_loop(_cond, _body, (wv, written_cnt_smem_ref[pos_slot]))
        written_cnt_smem_ref[pos_slot] = np_pos

    def _quest_write_tail(seq_pg_base, valid_pgs, out_smem_off, *, pg_smem_ref=None, pg_smem_off=0, pg_slot_off=0):
        """Writes tail page (or sub-page) IDs into the final Quest SMEM slots."""
        top_k = cfg.quest_top_k
        n_sink_pg = min(1 if use_quest_sub else 2, top_k)
        n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
        top_k_items = top_k * q_sub_mult
        n_tail_items = n_tail_pg * q_sub_mult
        smem_dst = quest_smem_base + out_smem_off
        for ti_k in range(n_tail_pg):
            pg_id = _pg_at(
                jnp.clip(seq_pg_base + valid_pgs - n_tail_pg + ti_k, 0, num_page_indices - 1),
                pg_smem_ref=pg_smem_ref,
                pg_smem_off=pg_smem_off,
                pg_slot_off=pg_slot_off,
            )
            if use_quest_sub:
                for ss in range(4):
                    written_cnt_smem_ref[smem_dst + top_k_items - n_tail_items + ti_k * 4 + ss] = (
                        (pg_id << 2) | jnp.int32(ss)
                    )
            else:
                written_cnt_smem_ref[smem_dst + top_k - n_tail_pg + ti_k] = pg_id

    def _quest_extract_row(
        sublane_idx: int, seq_pg_base, valid_pgs, out_smem_off,
        *, tie_mask=None, pg_smem_ref=None, pg_smem_off=0,
    ):
        """Extracts sink + bisect-packed middle + tail physical page/sub-page IDs for sublane_idx into SMEM."""
        if not has_quest:
            return
        q_buf_pg = quest_kmm_vmem_ref.shape[1]
        n_words = (q_buf_pg * q_sub_mult) // 32
        n_128_tiles = (q_buf_pg * q_sub_mult) // 128
        top_k = cfg.quest_top_k
        n_sink_pg = min(1 if use_quest_sub else 2, top_k)
        n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
        top_k_items = top_k * q_sub_mult
        n_sink_items = n_sink_pg * q_sub_mult
        target_k = (top_k - n_sink_pg - n_tail_pg) * q_sub_mult
        _quest_init_sink_cursor(seq_pg_base, out_smem_off, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off)

        def _scan_t_pass(col_idx: int):
            wt = _quest_words_t_ref()

            @pl.loop(0, n_128_tiles)
            def _tile_lp(t_i):
                w0 = wt[32 + t_i, col_idx]
                w1 = wt[64 + t_i, col_idx]
                w2 = wt[96 + t_i, col_idx]
                w3 = wt[t_i, col_idx]

                @pl.when((w0 | w1 | w2 | w3) != 0)
                def _scan_4():
                    tile_p0 = t_i * (32 if use_quest_sub else 128)
                    for wk, off_p in ((w0, 0), (w1, 32), (w2, 64), (w3, 96)):
                        word_p = (off_p >> 2) if use_quest_sub else off_p

                        @pl.when(wk != 0)
                        def _sw(_wk=wk, _wp=word_p):
                            _quest_scan_word(
                                _wk, tile_p0 + _wp, seq_pg_base, out_smem_off,
                                pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off,
                            )

        def _scan_packed_words():
            @pl.loop(0, n_words)
            def _word_lp(wi):
                # Static lane 0 avoids Mosaic dynamic minor-axis tpu.vector_load errors.
                wv = quest_words_vmem_ref[sublane_idx, 0]
                base_p = wi * (8 if use_quest_sub else 32)

                @pl.when(wv != 0)
                def _scan_w():
                    _quest_scan_word(
                        wv, base_p, seq_pg_base, out_smem_off,
                        pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off,
                    )

                quest_words_vmem_ref[:, :] = _roll_lanes_fast(
                    quest_words_vmem_ref[:, :], 127, interpret_mode=interpret_mode
                )

        if target_k > 0:
            if (tie_mask is True) or (isinstance(tie_mask, str) and tie_mask == "single_t"):
                _scan_t_pass(sublane_idx)
                if tie_mask is True:
                    pos_slot = quest_smem_base + out_smem_off + top_k_items - 1

                    @pl.when(written_cnt_smem_ref[pos_slot] < (n_sink_items + target_k))
                    def _run_tie_pass():
                        _scan_t_pass(8 + sublane_idx)
            else:
                _scan_packed_words()
                if tie_mask is not None:
                    _quest_pack_mask_to_words(tie_mask)
                    _scan_packed_words()

        _quest_write_tail(seq_pg_base, valid_pgs, out_smem_off, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off)

    def _quest_select_pages(
        seq_pg_base, valid_pgs, q_row_start, n_seqs_q, max_n_seqs_q: int, out_smem_off,
        *, pg_smem_ref=None, pg_smem_off=0,
    ):
        """Selects top-K physical pages (or 4*top-K 128-tok sub-pages) via bisection + bit-pack."""
        if not has_quest:
            return
        if pg_smem_ref is None and pg_hbm_buf is not None:
            _, pg_smem_off = _ensure_pg_window(0, None, seq_pg_base, valid_pgs, allow_alt=False)
            pg_smem_ref = pg_hbm_buf.at[pl.ds(0, pg_stride)]
        q_buf_items = quest_kmm_vmem_ref.shape[1] * q_sub_mult
        row_0 = _quest_score_to_row(
            seq_pg_base, valid_pgs, q_row_start, n_seqs_q, max_n_seqs_q, 0,
            write_vmem=False, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off,
        )
        tie_m = _quest_bisect_and_pack(
            jnp.broadcast_to(valid_pgs, (8, q_buf_items)),
            raw_sc=jnp.broadcast_to(row_0, (8, q_buf_items)),
            two_pass=use_quest_sub,
        )
        _quest_extract_row(
            0, seq_pg_base, valid_pgs, out_smem_off,
            tie_mask=tie_m, pg_smem_ref=pg_smem_ref, pg_smem_off=pg_smem_off,
        )

    def _store_kv_write_pair(w_idx, dst_pg, pair_r, packed_1x128):
        if interpret_mode:
            b0 = packed_1x128.astype(jnp.uint8)
            b1 = (packed_1x128 >> 8).astype(jnp.uint8)
            b2 = (packed_1x128 >> 16).astype(jnp.uint8)
            b3 = (packed_1x128 >> 24).astype(jnp.uint8)
            row_f8 = lax.bitcast_convert_type(
                jnp.stack([b0, b1, b2, b3], axis=1)[:, None, :, :],
                jnp.float8_e4m3fn,
            )
            kv_write_vmem_ref[w_idx] = jnp.broadcast_to(row_f8, (8, 1, 4, 128))
        else:
            w_u32_ref = kv_write_vmem_ref.bitcast(jnp.uint32).reshape(-1, 8, 128)
            w_u32_ref[w_idx] = jnp.broadcast_to(packed_1x128, (8, 128))
        pltpu.make_async_copy(
            kv_write_vmem_ref.at[w_idx, pl.ds(0, 1)],
            updated_kv_cache_hbm_ref.at[dst_pg, pl.ds(pair_r, 1)],
            cache_write_sem.at[0],
        ).start()

    def _read_bkv_row_u32(slot, slot_pg, row_idx):
        if probe == "nodma":
            return jnp.zeros((1, 128), jnp.uint32)
        if interpret_mode:
            pg_u32 = _get_page_u32(slot, slot_pg)
            r_io = lax.broadcasted_iota(jnp.int32, (phys_page_rows, 128), 0)
            return jnp.sum(
                jnp.where(
                    r_io == row_idx,
                    pg_u32.astype(jnp.int32),
                    jnp.int32(0),
                ),
                axis=0,
                keepdims=True,
            ).astype(jnp.uint32)
        sub_base = (row_idx // 8) * 8
        sub_off = row_idx & 7
        u32_ref = (
            bkv_vmem_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(bkv_slot_pages, phys_page_rows, 128)
        )
        sub_u32 = u32_ref[slot_pg, pl.ds(pl.multiple_of(sub_base, 8), 8)]
        r_sub = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        return jnp.sum(
            jnp.where(
                r_sub == sub_off,
                sub_u32.astype(jnp.int32),
                jnp.int32(0),
            ),
            axis=0,
            keepdims=True,
        ).astype(jnp.uint32)

    def enqueue_kv_write(
        seq,
        q_row,
        active,
        kv_len,
        slot=jnp.int32(0),
        prev_loc_tok=jnp.int32(0),
        slot_pg_off=jnp.int32(0),
        slot_pg_cap: int | None = None,
    ):
        if skip_kv_write or probe == "nokvwrite":
            return
        eff_pg_cap = max_ring_pages if slot_pg_cap is None else slot_pg_cap

        @pl.when(active)
        def _():
            if swa_compact_w_pg is not None:
                fk_wr = jnp.maximum(jnp.maximum(kv_len - dq, 0) - (eff_sw - 1), 0)
                seq_base = jnp.int32(seq) * jnp.int32(swa_compact_w_pg) - _pow2_div(fk_wr, page_size)
            else:
                seq_base = _pow2_cdiv(cu_kv_lens_ref[seq], page_size)

            def _kv_wr_pg(pg_off):
                if pg_hbm_buf is not None:
                    dst_w, off_w = _ensure_pg_window(0, None, pg_off, 1)
                    return pg_hbm_buf[dst_w + jnp.clip(pg_off - off_w, 0, pg_stride - 1)]
                return page_indices_ref[jnp.minimum(pg_off, num_page_indices - 1)]

            if kv_pack_bd4:
                lane_lt_64 = lax.broadcasted_iota(jnp.int32, (1, 128), 1) < 64
                u16_ev = [
                    jnp.where(
                        lane_lt_64,
                        _load_new_kv_1row_u16(
                            kv_merged_vmem_ref, q_row + j, interpret_mode=interpret_mode
                        ),
                        jnp.uint32(0),
                    )
                    for j in range(dq)
                ]
                u16_od = [
                    jnp.where(
                        lane_lt_64,
                        jnp.uint32(0),
                        _roll_lanes_fast(
                            u16_ev[j], 64, interpret_mode=interpret_mode
                        ),
                    )
                    for j in range(dq)
                ]
                if dq == 1:
                    pos = kv_len - 1
                    pg_off = seq_base + _pow2_div(pos, page_size)
                    dst_pg = _kv_wr_pg(pg_off)
                    phys_r = _pow2_div(_pow2_mod(pos, page_size), 4)
                    slot4 = pos & 3
                    w_cur = written_cnt_smem_ref[0]

                    @pl.when(slot4 == 0)
                    def _w_bd4_s0():
                        _store_kv_write_pair(w_cur, dst_pg, phys_r, u16_ev[0])

                    @pl.when(slot4 != 0)
                    def _w_bd4_rmw():
                        loc_clamped = jnp.maximum(prev_loc_tok, 0)
                        slot_pg = slot_pg_off + jnp.clip(
                            _pow2_div(loc_clamped, page_size), 0, eff_pg_cap - 1
                        )
                        old_u32 = _read_bkv_row_u32(slot, slot_pg, phys_r)
                        keep_lo = jnp.where(
                            (slot4 >= 2) | ((slot4 == 1) & lane_lt_64),
                            jnp.uint32(0x0000FFFF),
                            jnp.uint32(0),
                        )
                        keep_hi = jnp.where(
                            (slot4 == 3) & lane_lt_64,
                            jnp.uint32(0xFFFF0000),
                            jnp.uint32(0),
                        )
                        new_v = jnp.where(
                            (slot4 & 1) != 0, u16_od[0], u16_ev[0]
                        )
                        new_sh = jnp.where(
                            (slot4 & 2) != 0, new_v << jnp.uint32(16), new_v
                        )
                        _store_kv_write_pair(
                            w_cur, dst_pg, phys_r, (old_u32 & (keep_lo | keep_hi)) | new_sh
                        )

                    written_cnt_smem_ref[0] = w_cur + 1
                    return

                cache_kv = kv_len - dq
                s0 = cache_kv & 3
                loc_clamped = jnp.maximum(prev_loc_tok, 0)
                slot_pg = slot_pg_off + jnp.clip(
                    _pow2_div(loc_clamped, page_size), 0, eff_pg_cap - 1
                )
                phys_r0 = _pow2_div(_pow2_mod(jnp.maximum(cache_kv - 1, 0), page_size), 4)
                old_u32_0 = jnp.where(
                    s0 != 0,
                    _read_bkv_row_u32(slot, slot_pg, phys_r0),
                    jnp.uint32(0),
                )
                n_row_iters = (3 + dq + 3) // 4
                for r_i in range(n_row_iters):
                    row_tok_base = (cache_kv // 4 + r_i) * 4
                    row_act = row_tok_base < kv_len

                    @pl.when(row_act)
                    def _emit_bd4_row(r_i=r_i, row_tok_base=row_tok_base):
                        if r_i == 0:
                            k_lo = jnp.where(
                                (s0 >= 2) | ((s0 == 1) & lane_lt_64),
                                jnp.uint32(0x0000FFFF),
                                jnp.uint32(0),
                            )
                            k_hi = jnp.where(
                                (s0 == 3) & lane_lt_64,
                                jnp.uint32(0xFFFF0000),
                                jnp.uint32(0),
                            )
                            acc_u32 = old_u32_0 & (k_lo | k_hi)
                        else:
                            acc_u32 = jnp.zeros((1, 128), jnp.uint32)
                        for j in range(dq):
                            tok_j = cache_kv + j
                            acc_u32 = jnp.where(
                                tok_j == row_tok_base, acc_u32 | u16_ev[j], acc_u32
                            )
                            acc_u32 = jnp.where(
                                tok_j == row_tok_base + 1, acc_u32 | u16_od[j], acc_u32
                            )
                            acc_u32 = jnp.where(
                                tok_j == row_tok_base + 2,
                                acc_u32 | (u16_ev[j] << jnp.uint32(16)),
                                acc_u32,
                            )
                            acc_u32 = jnp.where(
                                tok_j == row_tok_base + 3,
                                acc_u32 | (u16_od[j] << jnp.uint32(16)),
                                acc_u32,
                            )
                        pg_off = seq_base + _pow2_div(row_tok_base, page_size)
                        dst_pg = _kv_wr_pg(pg_off)
                        phys_r = _pow2_div(_pow2_mod(row_tok_base, page_size), 4)
                        w_cur = written_cnt_smem_ref[0]
                        _store_kv_write_pair(w_cur, dst_pg, phys_r, acc_u32)
                        written_cnt_smem_ref[0] = w_cur + 1

                return

            if not kv_pack_dense2:
                for j in range(dq):
                    pos = kv_len - dq + j
                    pg_off = seq_base + _pow2_div(pos, page_size)
                    dst_pg = _kv_wr_pg(pg_off)
                    pltpu.make_async_copy(
                        kv_merged_vmem_ref.at[pl.ds(q_row + j, 1)],
                        updated_kv_cache_hbm_ref.at[dst_pg, pl.ds(_pow2_mod(pos, page_size), 1)],
                        cache_write_sem.at[0],
                    ).start()
                written_cnt_smem_ref[0] = written_cnt_smem_ref[0] + dq
                return

            cache_kv = kv_len - dq
            u16_list = [
                _load_new_kv_1row_u16(
                    kv_merged_vmem_ref, q_row + j, interpret_mode=interpret_mode
                )
                for j in range(dq)
            ]
            is_odd_start = (cache_kv & 1) == 1

            @pl.when(~is_odd_start)
            def _write_even_start():
                w_cur = written_cnt_smem_ref[0]
                n_pairs = (dq + 1) // 2
                for p_i in range(n_pairs):
                    j_e = 2 * p_i
                    pos_e = cache_kv + j_e
                    pg_off = seq_base + _pow2_div(pos_e, page_size)
                    dst_pg = _kv_wr_pg(pg_off)
                    pair_r = _pow2_div(_pow2_mod(pos_e, page_size), 2)
                    packed = (
                        u16_list[j_e] | (u16_list[j_e + 1] << jnp.uint32(16))
                        if (j_e + 1 < dq)
                        else u16_list[j_e]
                    )
                    _store_kv_write_pair(w_cur + p_i, dst_pg, pair_r, packed)
                written_cnt_smem_ref[0] = w_cur + n_pairs

            @pl.when(is_odd_start)
            def _write_odd_start():
                w_cur = written_cnt_smem_ref[0]
                pos_prev = cache_kv - 1
                pg_off0 = seq_base + _pow2_div(pos_prev, page_size)
                dst_pg0 = _kv_wr_pg(pg_off0)
                pair_r0 = _pow2_div(_pow2_mod(pos_prev, page_size), 2)
                if probe == "nodma":
                    prev_u16 = jnp.zeros((1, 128), jnp.uint32)
                elif interpret_mode:
                    loc_clamped = jnp.maximum(prev_loc_tok, 0)
                    slot_pg = slot_pg_off + jnp.clip(_pow2_div(loc_clamped, page_size), 0, eff_pg_cap - 1)
                    pg_u32 = _get_page_u32(slot, slot_pg)
                    r_io = lax.broadcasted_iota(jnp.int32, (phys_page_rows, 128), 0)
                    prev_u16 = jnp.sum(
                        jnp.where(
                            r_io == pair_r0,
                            (pg_u32 & jnp.uint32(0xFFFF)).astype(jnp.int32),
                            jnp.int32(0),
                        ),
                        axis=0,
                        keepdims=True,
                    ).astype(jnp.uint32)
                else:
                    loc_clamped = jnp.maximum(prev_loc_tok, 0)
                    slot_pg = slot_pg_off + jnp.clip(_pow2_div(loc_clamped, page_size), 0, eff_pg_cap - 1)
                    sub_base = pair_r0 & jnp.int32(~7)
                    sub_off = pair_r0 & 7
                    u32_ref = (
                        bkv_vmem_ref.bitcast(jnp.uint32)
                        .at[slot]
                        .reshape(bkv_slot_pages, phys_page_rows, 128)
                    )
                    sub_u32 = u32_ref[slot_pg, pl.ds(pl.multiple_of(sub_base, 8), 8)]
                    r_sub = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
                    prev_u16 = jnp.sum(
                        jnp.where(
                            r_sub == sub_off,
                            (sub_u32 & jnp.uint32(0xFFFF)).astype(jnp.int32),
                            jnp.int32(0),
                        ),
                        axis=0,
                        keepdims=True,
                    ).astype(jnp.uint32)
                _store_kv_write_pair(
                    w_cur, dst_pg0, pair_r0, prev_u16 | (u16_list[0] << jnp.uint32(16))
                )
                rem = dq - 1
                n_tail = (rem + 1) // 2
                for t_i in range(n_tail):
                    j_e = 1 + 2 * t_i
                    pos_e = cache_kv + j_e
                    pg_off = seq_base + _pow2_div(pos_e, page_size)
                    dst_pg = _kv_wr_pg(pg_off)
                    pair_r = _pow2_div(_pow2_mod(pos_e, page_size), 2)
                    packed = (
                        u16_list[j_e] | (u16_list[j_e + 1] << jnp.uint32(16))
                        if (j_e + 1 < dq)
                        else u16_list[j_e]
                    )
                    _store_kv_write_pair(w_cur + 1 + t_i, dst_pg, pair_r, packed)
                written_cnt_smem_ref[0] = w_cur + 1 + n_tail

    def precompute_hoisted_new_kv():
        """Vectorized whole-batch (s_new, acc0) precompute overlapped under initial page DMAs."""
        b_pad = kv_merged_vmem_ref.shape[0]
        step_b = min(32, b_pad)

        def _hoist_chunk(b0, cur_b: int, read_b: int):
            if interpret_mode:
                blk = kv_merged_vmem_ref[pl.ds(b0, read_b)].reshape(read_b, 4, 128)
                u8 = lax.bitcast_convert_type(blk, jnp.uint8)
                u32 = u8[:, 0, :].astype(jnp.uint32) | (
                    u8[:, 1, :].astype(jnp.uint32) << 8
                )
            else:
                u32_ref = kv_merged_vmem_ref.bitcast(jnp.uint32).reshape(b_pad, 128)
                u32 = u32_ref[pl.ds(b0, read_b)]
            if kv_pack_bd4:
                # Mask padded d=64..127 lanes before FP8->F32 so caller NaNs cannot yield 0.0*NaN.
                u32 = jnp.where(
                    lax.broadcasted_iota(jnp.int32, u32.shape, 1) < 64,
                    u32,
                    jnp.uint32(0),
                )
            k_f32 = _u8_to_fp8(
                u32.astype(jnp.uint8), interpret_mode=interpret_mode
            ).astype(jnp.float32)
            v_f32 = (
                _u8_to_fp8(
                    (u32 >> 8).astype(jnp.uint8), interpret_mode=interpret_mode
                ).astype(jnp.float32)
                * v_scale_val
            )
            q_blk = q_vmem_ref[pl.ds(b0, cur_b), :q_out_head_rows, :].astype(
                jnp.float32
            )
            s_blk = _broadcast_minor_128(
                jnp.sum(q_blk * k_f32[:cur_b, None, :], axis=2, keepdims=True)
            )
            v_blk = jnp.broadcast_to(
                v_f32[:cur_b, None, :], (cur_b, q_out_head_rows, 128)
            )
            init_sv_vmem_ref[0, pl.ds(b0, cur_b)] = s_blk
            init_sv_vmem_ref[1, pl.ds(b0, cur_b)] = v_blk

        if step_b > 0 and b_pad >= max_num_tokens and (max_num_tokens % step_b) == 0:
            @pl.loop(0, max_num_tokens // step_b)
            def _hoist_loop(c_i):
                _hoist_chunk(c_i * step_b, step_b, step_b)
            return

        for b0 in range(0, b_pad, step_b):
            cur_b = min(step_b, max_num_tokens - b0)
            read_b = min(step_b, b_pad - b0)
            if cur_b <= 0:
                break
            _hoist_chunk(b0, cur_b, read_b)

    def init_new_token_state(q_bf16, q_row):
        if dq == 1:
            if use_hoist_kv:
                return (
                    init_sv_vmem_ref[0, q_row],
                    jnp.full((q_out_rows, 128), 1.0 / 128.0, jnp.float32),
                    init_sv_vmem_ref[1, q_row],
                )
            k_new_f32, v_new_f32 = _load_new_kv_1row_f32(
                kv_merged_vmem_ref,
                q_row,
                interpret_mode=interpret_mode,
                mask_lo64=kv_pack_bd4,
            )
            q_f32 = q_bf16[:q_out_rows].astype(jnp.float32)
            s_new = _broadcast_minor_128(
                jnp.sum(
                    q_f32 * jnp.broadcast_to(k_new_f32, (q_out_rows, 128)),
                    axis=1,
                    keepdims=True,
                )
            )
            l_vec0 = jnp.full((q_out_rows, 128), 1.0 / 128.0, jnp.float32)
            acc0 = jnp.broadcast_to(v_new_f32, (q_out_rows, 128)) * v_scale_val
            return s_new, l_vec0, acc0

        kv_list = [
            _load_new_kv_1row_f32(
                kv_merged_vmem_ref,
                q_row + j,
                interpret_mode=interpret_mode,
                mask_lo64=kv_pack_bd4,
            )
            for j in range(dq)
        ]
        m_list, l_list, a_list = [], [], []
        for i in range(dq):
            q_i = q_bf16[
                i * q_head_rows : i * q_head_rows + q_out_head_rows
            ].astype(jnp.float32)
            s_js = []
            m_i = None
            for j in range(i + 1):
                kj, _ = kv_list[j]
                s_ij = _broadcast_minor_128(
                    jnp.sum(
                        q_i * jnp.broadcast_to(kj, (q_out_head_rows, 128)),
                        axis=1,
                        keepdims=True,
                    )
                )
                s_js.append(s_ij)
                m_i = s_ij if m_i is None else jnp.maximum(m_i, s_ij)
            p_sum_i = jnp.zeros((q_out_head_rows, 128), jnp.float32)
            acc_i = jnp.zeros((q_out_head_rows, 128), jnp.float32)
            for j in range(i + 1):
                _, vj = kv_list[j]
                p_ij = jnp.exp2((s_js[j] - m_i) * exp2_scale)
                p_sum_i = p_sum_i + p_ij
                acc_i = acc_i + p_ij * (
                    jnp.broadcast_to(vj, (q_out_head_rows, 128)) * v_scale_val
                )
            m_list.append(m_i)
            l_list.append(p_sum_i * jnp.float32(1.0 / 128.0))
            a_list.append(acc_i)
        return (
            jnp.concatenate(m_list, axis=0),
            jnp.concatenate(l_list, axis=0),
            jnp.concatenate(a_list, axis=0),
        )

    def finalize_out(l_vec: jax.Array, acc: jax.Array) -> jax.Array:
        l_sum = _broadcast_minor_128(jnp.sum(l_vec, axis=1, keepdims=True))
        if interpret_mode:
            return (acc / l_sum).astype(jnp.bfloat16)
        return (acc * pltpu.reciprocal(l_sum, approx=True)).astype(jnp.bfloat16)

    def _get_page_u32(slot, pg_idx):
        if interpret_mode:
            blk = bkv_vmem_ref[slot, pg_idx].reshape(phys_page_rows, 4, 128)
            u8 = lax.bitcast_convert_type(blk, jnp.uint8)
            if kv_pack_dense2 or kv_pack_bd4:
                return (
                    u8[:, 0, :].astype(jnp.uint32)
                    | (u8[:, 1, :].astype(jnp.uint32) << 8)
                    | (u8[:, 2, :].astype(jnp.uint32) << 16)
                    | (u8[:, 3, :].astype(jnp.uint32) << 24)
                )
            return u8[:, 0, :].astype(jnp.uint32) | (
                u8[:, 1, :].astype(jnp.uint32) << 8
            )
        u32_ref = (
            bkv_vmem_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(bkv_slot_pages, phys_page_rows, 128)
        )
        return u32_ref[pg_idx]

    def _set_page_u32(slot, pg_idx, val_u32):
        if interpret_mode:
            if kv_pack_dense2 or kv_pack_bd4:
                b0 = val_u32.astype(jnp.uint8)
                b1 = (val_u32 >> 8).astype(jnp.uint8)
                b2 = (val_u32 >> 16).astype(jnp.uint8)
                b3 = (val_u32 >> 24).astype(jnp.uint8)
                packed = jnp.stack([b0, b1, b2, b3], axis=1)[:, None, :, :]
            else:
                k_u8 = val_u32.astype(jnp.uint8)
                v_u8 = (val_u32 >> 8).astype(jnp.uint8)
                z_u8 = jnp.zeros((phys_page_rows, 128), jnp.uint8)
                packed = jnp.stack([k_u8, v_u8, z_u8, z_u8], axis=1)[:, None, :, :]
            bkv_vmem_ref[slot, pg_idx] = lax.bitcast_convert_type(
                packed, jnp.float8_e4m3fn
            )
            return
        u32_ref = (
            bkv_vmem_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(bkv_slot_pages, phys_page_rows, 128)
        )
        u32_ref[pg_idx] = val_u32

    def _mask_slice_u32(blk_u32, off_r: int, n_rows: int, lo, hi):
        r_pg = off_r + lax.broadcasted_iota(jnp.int32, (n_rows, 128), 0)
        if kv_pack_bd4:
            lo_h = lax.broadcasted_iota(jnp.int32, (n_rows, 128), 1) < 64
            t0 = 4 * r_pg + jnp.where(lo_h, 0, 1)
            t1 = 4 * r_pg + jnp.where(lo_h, 2, 3)
            m0 = jnp.where(
                (t0 >= lo) & (t0 < hi), jnp.uint32(0x0000FFFF), jnp.uint32(0)
            )
            m1 = jnp.where(
                (t1 >= lo) & (t1 < hi), jnp.uint32(0xFFFF0000), jnp.uint32(0)
            )
            return blk_u32 & (m0 | m1)
        if not kv_pack_dense2:
            return jnp.where(
                (r_pg >= lo) & (r_pg < hi),
                blk_u32,
                jnp.zeros((n_rows, 128), jnp.uint32),
            )
        e_idx = 2 * r_pg
        o_idx = e_idx + 1
        e_m = jnp.where(
            (e_idx >= lo) & (e_idx < hi), jnp.uint32(0x0000FFFF), jnp.uint32(0)
        )
        o_m = jnp.where(
            (o_idx >= lo) & (o_idx < hi), jnp.uint32(0xFFFF0000), jnp.uint32(0)
        )
        return blk_u32 & (e_m | o_m)

    def _sanitize_page_u32(slot, pg_idx, lo, hi):
        # Chunk >128-row physical pages (ps=256 nod2, ps=512 d2/nod2) into 128-row
        # VREG slices so iota/mask temporaries never blow register pressure.
        if interpret_mode or phys_page_rows <= 128:
            _set_page_u32(
                slot,
                pg_idx,
                _mask_slice_u32(_get_page_u32(slot, pg_idx), 0, phys_page_rows, lo, hi),
            )
            return
        u32_flat = (
            bkv_vmem_ref.bitcast(jnp.uint32)
            .at[slot]
            .reshape(bkv_slot_pages * phys_page_rows, 128)
        )
        base_r = pg_idx * phys_page_rows
        n_subs = phys_page_rows // 128
        iota_128 = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        if not kv_pack_dense2:
            z_128 = jnp.zeros((128, 128), jnp.uint32)
            for sub_i in range(n_subs):
                row_off = sub_i * 128
                src_off = pl.multiple_of(base_r + row_off, 128)
                blk = u32_flat[pl.ds(src_off, 128)]
                cond = (iota_128 >= (lo - row_off)) & (iota_128 < (hi - row_off))
                u32_flat[pl.ds(src_off, 128)] = jnp.where(cond, blk, z_128)
            return

        e_base = 2 * iota_128
        o_base = e_base + 1
        for sub_i in range(n_subs):
            row_off = sub_i * 128
            tok_off = 2 * row_off
            src_off = pl.multiple_of(base_r + row_off, 128)
            blk = u32_flat[pl.ds(src_off, 128)]
            lo_loc = lo - tok_off
            hi_loc = hi - tok_off
            e_m = jnp.where(
                (e_base >= lo_loc) & (e_base < hi_loc), jnp.uint32(0x0000FFFF), jnp.uint32(0)
            )
            o_m = jnp.where(
                (o_base >= lo_loc) & (o_base < hi_loc), jnp.uint32(0xFFFF0000), jnp.uint32(0)
            )
            u32_flat[pl.ds(src_off, 128)] = blk & (e_m | o_m)

    def _zero_pages_u32(slot, start_pg, end_pg):
        _zero_bkv_pages_u32(
            bkv_vmem_ref,
            slot,
            start_pg,
            end_pg,
            max_ring_pages=bkv_slot_pages,
            phys_page_rows=phys_page_rows,
            kv_pack_dense2=kv_pack_dense2,
            interpret_mode=interpret_mode,
        )

    def zero_all_slots_once():
        _zero_all_bkv_slots_u32(
            bkv_vmem_ref,
            num_slots=num_slots,
            max_ring_pages=bkv_slot_pages,
            phys_page_rows=phys_page_rows,
            interpret_mode=interpret_mode,
        )

    def sanitize_slot_boundaries_branchless(
        slot, rel_first, rel_end, active_pages: int
    ):
        """2-page VMEM sanitizer skipping Page 0 when ``rel_first == 0`` (all 1/1k SWA).

        With ``zero_all_slots_once()`` run before the loop, every slot starts finite
        (``0.0``), and every DMA'd sequence sanitizes Page 0 (only when ``rel_first > 0``
        and ``last_p > 0``) and Page ``last_p`` in place so no ``0x7F``/``0xFF`` FP8 NaN
        can ever enter or persist in ``slot``.
        """
        n_pg = (rel_end + page_size - 1) // page_size
        last_p = jnp.clip(n_pg - 1, 0, active_pages - 1)
        if sliding_window is not None and active_pages * page_size >= sliding_window:
            _sanitize_page_u32(slot, 0, rel_first, rel_end)
        if cfg.lazy_slot_zero:
            hwm_b0 = written_cnt_smem_ref[2 + slot]
            start_b0 = jnp.maximum(n_pg, hwm_b0)

            @pl.when(start_b0 < active_pages)
            def _lazy_init_b0():
                _zero_pages_u32(slot, start_b0, active_pages)

            written_cnt_smem_ref[2 + slot] = jnp.maximum(
                hwm_b0, jnp.maximum(n_pg, active_pages)
            )
        else:
            @pl.when(n_pg < active_pages)
            def _clean_tail_b0():
                _zero_pages_u32(slot, n_pg, active_pages)

        last_lo = jnp.where(last_p == 0, rel_first, 0)
        last_hi = jnp.clip(rel_end - last_p * page_size, 0, page_size)
        _sanitize_page_u32(slot, last_p, last_lo, last_hi)

    def sanitize_slot_boundaries(slot, rel_first, rel_end, active_pages: int):
        """Zeroes <=2 boundary pages + any unfetched tail pages in VMEM (0x7F NaN-safe)."""
        if use_branchless_sanitize:
            sanitize_slot_boundaries_branchless(slot, rel_first, rel_end, active_pages)
            return
        _sanitize_page_u32(slot, 0, rel_first, rel_end)
        n_pg = (rel_end + page_size - 1) // page_size
        rem_last = rel_end % page_size

        @pl.when((n_pg > 1) & (rem_last != 0))
        def _clean_last():
            last_p = jnp.minimum(n_pg - 1, active_pages - 1)
            _sanitize_page_u32(slot, last_p, 0, rem_last)

        start_zero_pg = jnp.maximum(n_pg, 1)

        @pl.when(start_zero_pg < active_pages)
        def _clean_tail_pages():
            _zero_pages_u32(slot, start_zero_pg, active_pages)

    def _bkv_fp8_chunk(
        slot,
        row_start: int,
        chunk_sz: int,
        *,
        kind: str,
        valid_tokens: jax.Array | int | None = None,
    ) -> jax.Array:
        return _load_bkv_fp8_chunk(
            bkv_vmem_ref,
            slot,
            row_start,
            chunk_sz,
            kind=kind,
            page_size=page_size,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            interpret_mode=interpret_mode,
            valid_tokens=valid_tokens,
        )

    def _to_bd4_q(q_raw):
        if (not kv_pack_bd4) or (q_raw.shape[0] % 16 == 0 and q_head_rows == 16):
            return q_raw
        # Step (c) fused caller may pass (8*dq, 128); tile into [q8, 0; 0, q8].
        lane_lt = lax.broadcasted_iota(jnp.int32, (8, 128), 1) < 64
        z8 = jnp.zeros((8, 128), q_raw.dtype)
        parts = []
        n_q = q_raw.shape[0] // 8
        for qi in range(n_q):
            q8 = q_raw[qi * 8 : (qi + 1) * 8]
            q_top = jnp.where(lane_lt, q8, z8)
            q_bot = jnp.where(
                lane_lt, z8, _roll_lanes_fast(q8, 64, interpret_mode=interpret_mode)
            )
            parts.append(q_top)
            parts.append(q_bot)
        return jnp.concatenate(parts, axis=0)

    def _bd4_logits_split(q_bd_dot, k_pair, n_seq: int, half_w: int):
        s_2 = jnp.matmul(q_bd_dot, k_pair.T, preferred_element_type=jnp.float32)
        if n_seq == 1:
            return s_2[:8, :], s_2[8:, :]
        s_4d = s_2.reshape(n_seq, 2, 8, half_w)
        return (
            s_4d[:, 0, :, :].reshape(n_seq * 8, half_w),
            s_4d[:, 1, :, :].reshape(n_seq * 8, half_w),
        )

    def _bd4_softmax_reduce(
        s_e,
        s_o,
        m_prev,
        eff_sc,
        half_w: int,
        rows: int,
        *,
        use_page_reduce: bool = True,
        pre_scaled_q: bool = False,
        cast_bf16: bool = False,
        df_max: bool = False,
    ):
        s_max = jnp.maximum(s_e, s_o)
        use_f128 = cfg.fold_128 and (half_w >= 128) and (half_w % 128 == 0)
        use_fcol = cfg.fold_col and use_f128
        if use_f128:
            m_new = jnp.maximum(
                m_prev,
                _broadcast_minor_128(
                    jnp.max(
                        _fold128_max_df(s_max) if df_max else _fold128_op(s_max, jnp.maximum),
                        axis=1,
                        keepdims=True,
                    )
                ),
            )
            alpha = (
                jnp.exp2(m_prev - m_new)
                if pre_scaled_q
                else jnp.exp2((m_prev - m_new) * eff_sc)
            )
            if use_fcol:
                p_e, l_e = _exp2_fold_col(
                    s_e, m_new, eff_sc, pre_scaled_q=pre_scaled_q, cast_bf16=cast_bf16
                )
                p_o, l_o = _exp2_fold_col(
                    s_o, m_new, eff_sc, pre_scaled_q=pre_scaled_q, cast_bf16=cast_bf16
                )
                l_add = l_e + l_o
            else:
                m_1 = m_new[:, :1]
                p_e = (
                    jnp.exp2(s_e - m_1)
                    if pre_scaled_q
                    else jnp.exp2((s_e - m_1) * eff_sc)
                )
                p_o = (
                    jnp.exp2(s_o - m_1)
                    if pre_scaled_q
                    else jnp.exp2((s_o - m_1) * eff_sc)
                )
                l_add = _fold128_op(p_e + p_o, jnp.add)
        elif use_page_reduce and (half_w >= 128) and (half_w % 128 == 0):
            n_hb = half_w // 128
            s_pgs = jnp.max(s_max.reshape(rows, n_hb, 128), axis=1)
            m_new = jnp.maximum(
                m_prev, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
            )
            alpha = (
                jnp.exp2(m_prev - m_new)
                if pre_scaled_q
                else jnp.exp2((m_prev - m_new) * eff_sc)
            )
            m_hw = _broadcast_minor_128_any(m_new, half_w)
            p_e = (
                jnp.exp2(s_e - m_hw)
                if pre_scaled_q
                else jnp.exp2((s_e - m_hw) * eff_sc)
            )
            p_o = (
                jnp.exp2(s_o - m_hw)
                if pre_scaled_q
                else jnp.exp2((s_o - m_hw) * eff_sc)
            )
            l_add = jnp.sum((p_e + p_o).reshape(rows, n_hb, 128), axis=1)
        else:
            m_new = jnp.maximum(
                m_prev, _broadcast_minor_128(jnp.max(s_max, axis=1, keepdims=True))
            )
            alpha = (
                jnp.exp2(m_prev - m_new)
                if pre_scaled_q
                else jnp.exp2((m_prev - m_new) * eff_sc)
            )
            m_hw = _broadcast_minor_128_any(m_new, half_w)
            p_e = (
                jnp.exp2(s_e - m_hw)
                if pre_scaled_q
                else jnp.exp2((s_e - m_hw) * eff_sc)
            )
            p_o = (
                jnp.exp2(s_o - m_hw)
                if pre_scaled_q
                else jnp.exp2((s_o - m_hw) * eff_sc)
            )
            l_add = (
                _broadcast_minor_128(jnp.sum(p_e + p_o, axis=1, keepdims=True))
                * jnp.float32(1.0 / 128.0)
            )
        return m_new, alpha, p_e, p_o, l_add

    def _bd4_pv_reduce(p_e, p_o, v_pair, *, n_seq: int = 1, p_bf16: bool = False):
        if n_seq == 1:
            p_bd = jnp.concatenate([p_e, p_o], axis=0)
            p_dot = (
                p_bd.astype(jnp.bfloat16)
                if (p_bf16 and p_bd.dtype != jnp.bfloat16)
                else p_bd
            )
            o_bd = jnp.matmul(p_dot, v_pair, preferred_element_type=jnp.float32)
            return o_bd[:8] + _roll_lanes_fast(
                o_bd[8:], 64, interpret_mode=interpret_mode
            )
        half_w = p_e.shape[1]
        p_bd = jnp.concatenate(
            [p_e.reshape(n_seq, 8, half_w), p_o.reshape(n_seq, 8, half_w)], axis=1
        ).reshape(n_seq * 16, half_w)
        p_dot = (
            p_bd.astype(jnp.bfloat16)
            if (p_bf16 and p_bd.dtype != jnp.bfloat16)
            else p_bd
        )
        o_bd = jnp.matmul(p_dot, v_pair, preferred_element_type=jnp.float32).reshape(
            n_seq, 2, 8, 128
        )
        o_odd = _roll_lanes_fast(
            o_bd[:, 1].reshape(n_seq * 8, 128), 64, interpret_mode=interpret_mode
        ).reshape(n_seq, 8, 128)
        return (o_bd[:, 0] + o_odd).reshape(n_seq * 8, 128)

    def _bd4_step_blk(
        slot,
        q_bd_dot,
        rf_rows,
        rel_end,
        r0,
        w_k: int,
        carry,
        *,
        eff_sc=None,
        mask_bounds: bool = True,
        allow_fp8_dots: bool = False,
        use_page_reduce: bool = True,
        use_pbf16: bool = False,
        duo_sk_lim=None,
    ):
        m_prev, l_prev, acc_prev = carry
        half_w = w_k // 2
        pad_rem = half_w % 128
        pad_rows = (128 - pad_rem) if pad_rem else 0
        eff_hw = half_w + pad_rows
        q_bd = _to_bd4_q(q_bd_dot)
        k_pair = _load_bkv_bd4_kv(
            bkv_vmem_ref,
            slot,
            r0,
            w_k,
            kind="k",
            page_size=page_size,
            interpret_mode=interpret_mode,
        )
        if pad_rows:
            k_pair = jnp.concatenate(
                [k_pair, jnp.zeros((pad_rows, 128), k_pair.dtype)], axis=0
            )
        s_e, s_o = _bd4_logits_split(q_bd, k_pair, dq, eff_hw)
        valid_pad = (
            lax.broadcasted_iota(jnp.int32, (q_out_rows, eff_hw), 1) < half_w
            if pad_rows
            else True
        )
        if mask_bounds:
            c_e = _bd4_c_even_iota(r0, half_w, q_out_rows, eff_hw=eff_hw)
            c_o = c_e + 1
            if duo_sk_lim is not None:
                cond_e = ((c_e < duo_sk_lim) | ((c_e >= rf_rows) & (c_e < rel_end))) & valid_pad
                cond_o = ((c_o < duo_sk_lim) | ((c_o >= rf_rows) & (c_o < rel_end))) & valid_pad
            elif sliding_window is not None:
                cond_e = (c_e >= rf_rows) & (c_e < rel_end) & valid_pad
                cond_o = (c_o >= rf_rows) & (c_o < rel_end) & valid_pad
            else:
                cond_e = (c_e < rel_end) & valid_pad
                cond_o = (c_o < rel_end) & valid_pad
            s_e = jnp.where(cond_e, s_e, _MASK_LOGIT)
            s_o = jnp.where(cond_o, s_o, _MASK_LOGIT)
        elif pad_rows:
            s_e = jnp.where(valid_pad, s_e, _MASK_LOGIT)
            s_o = jnp.where(valid_pad, s_o, _MASK_LOGIT)
        sc_val = exp2_scale if eff_sc is None else eff_sc
        m_new, alpha, p_e, p_o, l_add = _bd4_softmax_reduce(
            s_e, s_o, m_prev, sc_val, eff_hw, q_out_rows,
            use_page_reduce=use_page_reduce, cast_bf16=cast_pv_bf16,
        )
        v_pair = _load_bkv_bd4_kv(
            bkv_vmem_ref,
            slot,
            r0,
            w_k,
            kind="v",
            page_size=page_size,
            interpret_mode=interpret_mode,
        )
        if pad_rows:
            v_pair = jnp.concatenate(
                [v_pair, jnp.zeros((pad_rows, 128), v_pair.dtype)], axis=0
            )
        p_bf16 = use_pbf16 or cast_pv_bf16 or (allow_fp8_dots and cfg.fp8_dots)
        pv = _bd4_pv_reduce(p_e, p_o, v_pair, n_seq=dq, p_bf16=p_bf16)
        if v_scale is not None and v_scale_val != 1.0:
            pv = pv * v_scale_val
        return (m_new, l_prev * alpha + l_add, acc_prev * alpha + pv)

    def _bkv_fp8_split(
        slot, row_start: int, chunk_sz: int, *, kind: str
    ) -> tuple[jax.Array, jax.Array]:
        return _load_bkv_fp8_split(
            bkv_vmem_ref,
            slot,
            row_start,
            chunk_sz,
            kind=kind,
            page_size=page_size,
            interpret_mode=interpret_mode,
        )

    def _col_iota(row_start, width: int, rows: int) -> jax.Array:
        return _bkv_col_iota(
            row_start, width, rows, kv_pack_dense2=kv_pack_dense2
        )

    def _dense2_pv_half(
        slot,
        row_start: int,
        width: int,
        s_x: jax.Array,
        m_ref: jax.Array,
        eff_sc: jax.Array | float,
        odd: bool,
        *,
        use_page_reduce: bool = False,
        allow_fp8_dots: bool = False,
    ) -> tuple[jax.Array, jax.Array]:
        half_w = width // 2
        n_hb = half_w // 128
        if cfg.fold_col:
            p_x, l_x = _exp2_fold_col(s_x, m_ref, eff_sc)
        elif cfg.fold_128:
            p_x = jnp.exp2((s_x - m_ref[:, :1]) * eff_sc)
            l_x = _fold128_op(p_x, jnp.add)
        elif use_page_reduce:
            m_hw = _broadcast_minor_128_any(m_ref, half_w)
            p_x = jnp.exp2((s_x - m_hw) * eff_sc)
            l_x = jnp.sum(p_x.reshape(q_rows, n_hb, 128), axis=1)
        else:
            m_hw = _broadcast_minor_128_any(m_ref, half_w)
            p_x = jnp.exp2((s_x - m_hw) * eff_sc)
            l_x = jnp.sum(p_x, axis=1, keepdims=True)
        p_dot = p_x.astype(jnp.bfloat16) if (cast_pv_bf16 or (allow_fp8_dots and cfg.fp8_dots)) else p_x
        v_x = _load_bkv_fp8_split_half(
            bkv_vmem_ref,
            slot,
            row_start,
            width,
            kind="v",
            odd=odd,
            page_size=page_size,
            interpret_mode=interpret_mode,
        )
        return l_x, jnp.matmul(p_dot, v_x, preferred_element_type=jnp.float32)

    def compute_swa_clean1p_2176(slot, q_bf16, q_row, rel_first, rel_end):
        """Zero-spill 1-shot SWA softmax over 17x128 (or 8x256 + 1x128) K/V chunks."""
        s_new, l0, acc0 = init_new_token_state(q_bf16, q_row)
        if probe == "nocompute":
            return acc0.astype(jnp.bfloat16)

        sanitize_slot_boundaries(slot, rel_first, rel_end, 17)
        if kv_pack_bd4:
            if cfg.fp8_dots:
                q_f32_d = q_bf16.astype(jnp.float32)
                q_mx = jnp.maximum(jnp.max(jnp.abs(q_f32_d)), jnp.float32(1e-6))
                q_gain = jnp.float32(256.0) / q_mx
                q_dot = (q_f32_d * q_gain).astype(jnp.float8_e4m3fn)
                s_new_eff = s_new * q_gain
                exp2_sc_eff = jnp.float32(exp2_scale) / q_gain
            else:
                q_dot = q_bf16
                s_new_eff = s_new
                exp2_sc_eff = exp2_scale
            st = (s_new_eff, l0, acc0)
            for c_start, c_w in ((0, 1024), (1024, 1024), (2048, 128)):
                st = _bd4_step_blk(
                    slot,
                    q_dot,
                    rel_first,
                    rel_end,
                    c_start,
                    c_w,
                    st,
                    eff_sc=exp2_sc_eff,
                    allow_fp8_dots=True,
                    use_page_reduce=cfg.page_reduce,
                )
            return finalize_out(st[1], st[2])
        s_list = []
        chunk_specs = (
            [(pg_i * 128, 128) for pg_i in range(17)]
            if kv_pack_dense2
            else ([(c_i * 256, 256) for c_i in range(8)] + [(2048, 128)])
        )
        for c_start, c_w in chunk_specs:
            k_c = _bkv_fp8_chunk(slot, c_start, c_w, kind="k")
            s_c = jnp.matmul(q_bf16, k_c.T, preferred_element_type=jnp.float32)
            k_col = _col_iota(c_start, c_w, q_rows)
            valid_s = (
                (k_col >= rel_first) & (k_col < rel_end)
                if c_start == 0
                else (k_col < rel_end)
            )
            s_list.append(jnp.where(valid_s, s_c, _MASK_LOGIT))

        m = s_new
        for s_c in s_list:
            m = jnp.maximum(
                m, _broadcast_minor_128(jnp.max(s_c, axis=1, keepdims=True))
            )

        p_new = jnp.exp2((s_new - m) * exp2_scale)
        p_pages = []
        l_vec = jnp.zeros((q_rows, 128), jnp.float32)
        for s_c in s_list:
            m_b = m if s_c.shape[1] == 128 else jnp.concatenate([m, m], axis=1)
            p_c = jnp.exp2((s_c - m_b) * exp2_scale)
            if s_c.shape[1] == 256:
                p0, p1 = p_c[:, :128], p_c[:, 128:]
                l_vec = l_vec + p0 + p1
                p_pages.append(p0)
                p_pages.append(p1)
            else:
                l_vec = l_vec + p_c
                p_pages.append(p_c)

        acc = p_new * acc0
        for pg_i in range(17):
            v_p = _bkv_fp8_chunk(slot, pg_i * 128, 128, kind="v")
            pv = jnp.matmul(p_pages[pg_i], v_p, preferred_element_type=jnp.float32)
            if v_scale is not None and v_scale_val != 1.0:
                pv = pv * v_scale_val
            acc = acc + pv

        l_sum = _broadcast_minor_128(jnp.sum(l_vec, axis=1, keepdims=True)) + p_new
        if interpret_mode:
            return (acc / l_sum).astype(jnp.bfloat16)
        return (acc * pltpu.reciprocal(l_sum, approx=True)).astype(jnp.bfloat16)

    def compute_stream1p(
        slot,
        q_bf16,
        q_row,
        rel_first,
        rel_end,
        n_slot_pages: int,
        *,
        skip_sanitize: bool = False,
        duo_use_split=None,
        duo_sk_lim=None,
    ):
        """Boundary-sanitized monolithic streaming QK -> 1-shot softmax -> PV."""
        s_new, _, acc0 = init_new_token_state(q_bf16, q_row)
        if probe == "nocompute":
            return acc0.astype(jnp.bfloat16)

        w_tot = n_slot_pages * page_size
        if not skip_sanitize:
            if duo_sk_lim is not None and duo_sink_tok > 0:
                if not cfg.lazy_slot_zero:
                    duo_spg_c = cdiv(duo_sink_tok, page_size)
                    for p_i in range(n_slot_pages):
                        lo_p, hi_p = _duo_san_bounds(
                            p_i,
                            duo_use_split,
                            rel_first,
                            rel_end,
                            duo_spg=duo_spg_c,
                            duo_sink_tokens=duo_sink_tok,
                            page_size=page_size,
                        )
                        _sanitize_page_u32(slot, p_i, lo_p, hi_p)
            else:
                sanitize_slot_boundaries(slot, rel_first, rel_end, n_slot_pages)
        if cfg.fp8_dots:
            q_f32_d = q_bf16.astype(jnp.float32)
            q_mx = jnp.maximum(jnp.max(jnp.abs(q_f32_d)), jnp.float32(1e-6))
            q_gain = jnp.float32(256.0) / q_mx
            q_dot = (q_f32_d * q_gain).astype(jnp.float8_e4m3fn)
            s_new_eff = s_new * q_gain
            exp2_sc_eff = jnp.float32(exp2_scale) / q_gain
        else:
            q_dot = q_bf16
            s_new_eff = s_new
            exp2_sc_eff = exp2_scale

        if kv_pack_bd4:
            st_1p = _bd4_step_blk(
                slot,
                q_dot,
                rel_first,
                rel_end,
                0,
                w_tot,
                (
                    s_new_eff,
                    jnp.full((q_out_rows, 128), 1.0 / 128.0, jnp.float32),
                    acc0,
                ),
                eff_sc=exp2_sc_eff,
                allow_fp8_dots=True,
                use_page_reduce=cfg.page_reduce,
                duo_sk_lim=duo_sk_lim,
            )
            return finalize_out(st_1p[1], st_1p[2])

        if kv_pack_dense2 and w_tot >= 512 and (w_tot % 256 == 0):
            # Zero-concat dense2 path evaluated sequentially (even then odd) so only
            # one [q_rows, half_w] probability tensor and one V half live at once.
            half_w = w_tot // 2
            n_half_blocks = half_w // 128
            k_e, k_o = _bkv_fp8_split(slot, 0, w_tot, kind="k")
            s_e = jnp.matmul(q_dot, k_e.T, preferred_element_type=jnp.float32)
            s_o = jnp.matmul(q_dot, k_o.T, preferred_element_type=jnp.float32)
            h_io = lax.broadcasted_iota(jnp.int32, (q_rows, half_w), 1)
            c_e = 2 * h_io
            c_o = c_e + 1
            if duo_sk_lim is not None:
                s_e = jnp.where((c_e < duo_sk_lim) | ((c_e >= rel_first) & (c_e < rel_end)), s_e, _MASK_LOGIT)
                s_o = jnp.where((c_o < duo_sk_lim) | ((c_o >= rel_first) & (c_o < rel_end)), s_o, _MASK_LOGIT)
            elif sliding_window is not None:
                s_e = jnp.where((c_e >= rel_first) & (c_e < rel_end), s_e, _MASK_LOGIT)
                s_o = jnp.where((c_o >= rel_first) & (c_o < rel_end), s_o, _MASK_LOGIT)
            else:
                s_e = jnp.where(c_e < rel_end, s_e, _MASK_LOGIT)
                s_o = jnp.where(c_o < rel_end, s_o, _MASK_LOGIT)

            s_eo_max = jnp.maximum(s_e, s_o)
            if cfg.fold_128:
                m = jnp.maximum(
                    s_new_eff,
                    _broadcast_minor_128(
                        jnp.max(_fold128_op(s_eo_max, jnp.maximum), axis=1, keepdims=True)
                    ),
                )
            elif cfg.page_reduce:
                s_pgs = jnp.max(s_eo_max.reshape(q_rows, n_half_blocks, 128), axis=1)
                m = jnp.maximum(
                    s_new_eff, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
                )
            else:
                m = jnp.maximum(
                    s_new_eff, _broadcast_minor_128(jnp.max(s_eo_max, axis=1, keepdims=True))
                )
            l_e, pv_e = _dense2_pv_half(
                slot, 0, w_tot, s_e, m, exp2_sc_eff, False, use_page_reduce=cfg.page_reduce, allow_fp8_dots=True
            )
            l_o, pv_o = _dense2_pv_half(
                slot, 0, w_tot, s_o, m, exp2_sc_eff, True, use_page_reduce=cfg.page_reduce, allow_fp8_dots=True
            )
            p_new = jnp.exp2((s_new_eff - m) * exp2_sc_eff)
            l_sum = _broadcast_minor_128(jnp.sum(l_e + l_o, axis=1, keepdims=True)) + p_new
            pv = pv_e + pv_o
            if v_scale is not None and v_scale_val != 1.0:
                pv = pv * v_scale_val
            acc = pv + p_new * acc0
            if interpret_mode:
                return (acc / l_sum).astype(jnp.bfloat16)
            return (acc * pltpu.reciprocal(l_sum, approx=True)).astype(jnp.bfloat16)

        k_all = _bkv_fp8_chunk(slot, 0, w_tot, kind="k")
        if cfg.loop_kind not in (
            "stream2ld",
            "stream0b",
            "swafast",
            "swafast2",
            "swabatch",
        ):
            v_early = _bkv_fp8_chunk(slot, 0, w_tot, kind="v")
        else:
            v_early = None
        s_all = jnp.matmul(q_dot, k_all.T, preferred_element_type=jnp.float32)
        k_col = _col_iota(0, w_tot, q_rows)
        if duo_sk_lim is not None:
            valid_s = (k_col < duo_sk_lim) | ((k_col >= rel_first) & (k_col < rel_end))
        elif sliding_window is not None:
            valid_s = (k_col >= rel_first) & (k_col < rel_end)
        else:
            valid_s = k_col < rel_end
        s_all = jnp.where(valid_s, s_all, _MASK_LOGIT)

        if cfg.page_reduce:
            s_pgs = jnp.max(s_all.reshape(q_rows, n_slot_pages, page_size), axis=1)
            m = jnp.maximum(
                s_new_eff, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
            )
            p_all = jnp.exp2((s_all - _broadcast_minor_128_any(m, w_tot)) * exp2_sc_eff)
            p_new = jnp.exp2((s_new_eff - m) * exp2_sc_eff)
            p_pgs = jnp.sum(p_all.reshape(q_rows, n_slot_pages, page_size), axis=1)
            l_sum = _broadcast_minor_128(jnp.sum(p_pgs, axis=1, keepdims=True)) + p_new
        elif cfg.fold_128:
            m = jnp.maximum(
                s_new_eff,
                _broadcast_minor_128(
                    jnp.max(_fold128_op(s_all, jnp.maximum), axis=1, keepdims=True)
                ),
            )
            p_all = jnp.exp2((s_all - m[:, :1]) * exp2_sc_eff)
            p_new = jnp.exp2((s_new_eff - m) * exp2_sc_eff)
            l_sum = (
                _broadcast_minor_128(
                    jnp.sum(_fold128_op(p_all, jnp.add), axis=1, keepdims=True)
                )
                + p_new
            )
        else:
            m = jnp.maximum(
                s_new_eff, _broadcast_minor_128(jnp.max(s_all, axis=1, keepdims=True))
            )
            p_all = jnp.exp2((s_all - _broadcast_minor_128_any(m, w_tot)) * exp2_sc_eff)
            p_new = jnp.exp2((s_new_eff - m) * exp2_sc_eff)
            l_sum = _broadcast_minor_128(jnp.sum(p_all, axis=1, keepdims=True)) + p_new
        p_dot = p_all.astype(jnp.bfloat16) if (cast_pv_bf16 or cfg.fp8_dots) else p_all
        if v_early is None:
            v_all = _bkv_fp8_chunk(slot, 0, w_tot, kind="v")
        else:
            v_all = v_early
        pv = jnp.matmul(p_dot, v_all, preferred_element_type=jnp.float32)
        if v_scale is not None and v_scale_val != 1.0:
            pv = pv * v_scale_val
        acc = pv + p_new * acc0
        if interpret_mode:
            return (acc / l_sum).astype(jnp.bfloat16)
        return (acc * pltpu.reciprocal(l_sum, approx=True)).astype(jnp.bfloat16)

    def store_stream1p_multiq(slot, q_row, rel_first, rel_end, n_slot_pages: int):
        """Zero-spill branchless ``@pl.loop(0, dq)`` streaming SWA/Full for ``dq in {2, 4}``.

        Sanitizes ``slot`` once branchlessly, then loops ``q_i in [0, dq)`` with zero
        cross-iteration VREG carry, keeping peak VREG pressure ``<= 34`` VREGs (identical
        to ``dq == 1`` ``stream0b``, 0 spills, 1 HBM DMA/seq) and writing ``o_vmem_ref`` directly.
        """
        w_tot = n_slot_pages * page_size
        if probe != "nocompute":
            sanitize_slot_boundaries(slot, rel_first, rel_end, n_slot_pages)
        kv_list = [
            _load_new_kv_1row_f32(
                kv_merged_vmem_ref,
                q_row + j,
                interpret_mode=interpret_mode,
                mask_lo64=kv_pack_bd4,
            )
            for j in range(dq)
        ]

        @pl.loop(0, dq)
        def _q_step(q_i):
            q_sub_full = q_vmem_ref[q_row + q_i]
            q_sub = q_sub_full[:q_out_head_rows]
            q_f = q_sub.astype(jnp.float32)
            m_tok = None
            s_js = []
            for j in range(dq):
                kj, _ = kv_list[j]
                s_ij = _broadcast_minor_128(
                    jnp.sum(
                        q_f * jnp.broadcast_to(kj, (q_out_head_rows, 128)),
                        axis=1,
                        keepdims=True,
                    )
                )
                s_ij = jnp.where(jnp.int32(j) <= q_i, s_ij, _MASK_LOGIT)
                s_js.append(s_ij)
                m_tok = s_ij if m_tok is None else jnp.maximum(m_tok, s_ij)
            p_sum_tok = jnp.zeros((q_out_head_rows, 128), jnp.float32)
            a_tok = jnp.zeros((q_out_head_rows, 128), jnp.float32)
            for j in range(dq):
                _, vj = kv_list[j]
                p_ij = jnp.where(
                    jnp.int32(j) <= q_i,
                    jnp.exp2((s_js[j] - m_tok) * exp2_scale),
                    0.0,
                )
                p_sum_tok = p_sum_tok + p_ij
                a_tok = a_tok + p_ij * (
                    jnp.broadcast_to(vj, (q_out_head_rows, 128)) * v_scale_val
                )
            if probe == "nocompute":
                o_vmem_ref[q_row + q_i] = (a_tok / p_sum_tok).astype(jnp.bfloat16)
                return

            if kv_pack_bd4:
                half_w = w_tot // 2
                q_bd_i = _to_bd4_q(q_sub_full)
                k_pair = _bkv_fp8_chunk(slot, 0, w_tot, kind="k")
                s_e, s_o = _bd4_logits_split(q_bd_i, k_pair, 1, half_w)
                c_e = _bd4_c_even_iota(0, half_w, q_out_head_rows)
                c_o = c_e + 1
                if sliding_window is not None:
                    rf_i = jnp.maximum(rel_end + q_i - (sliding_window - 1), 0)
                    s_e = jnp.where((c_e >= rf_i) & (c_e < rel_end), s_e, _MASK_LOGIT)
                    s_o = jnp.where((c_o >= rf_i) & (c_o < rel_end), s_o, _MASK_LOGIT)
                else:
                    s_e = jnp.where(c_e < rel_end, s_e, _MASK_LOGIT)
                    s_o = jnp.where(c_o < rel_end, s_o, _MASK_LOGIT)
                m, alpha_tok, p_e, p_o, l_add_mq = _bd4_softmax_reduce(
                    s_e, s_o, m_tok, exp2_scale, half_w, q_out_head_rows,
                    use_page_reduce=False, cast_bf16=cast_pv_bf16,
                )
                l_sum = p_sum_tok * alpha_tok + l_add_mq
                v_pair = _bkv_fp8_chunk(slot, 0, w_tot, kind="v")
                pv = _bd4_pv_reduce(p_e, p_o, v_pair, n_seq=1, p_bf16=cast_pv_bf16)
                if v_scale is not None and v_scale_val != 1.0:
                    pv = pv * v_scale_val
                acc = pv + alpha_tok * a_tok
                o_vmem_ref[q_row + q_i] = (
                    (acc / l_sum).astype(jnp.bfloat16)
                    if interpret_mode
                    else (acc * pltpu.reciprocal(l_sum, approx=True)).astype(
                        jnp.bfloat16
                    )
                )
                return

            k_all = _bkv_fp8_chunk(slot, 0, w_tot, kind="k")
            s_all = jnp.matmul(q_sub, k_all.T, preferred_element_type=jnp.float32)
            k_col = _col_iota(0, w_tot, q_head_rows)
            if sliding_window is not None:
                rf_i = jnp.maximum(rel_end + q_i - (sliding_window - 1), 0)
                valid_s = (k_col >= rf_i) & (k_col < rel_end)
            else:
                valid_s = k_col < rel_end
            s_all = jnp.where(valid_s, s_all, _MASK_LOGIT)
            if cfg.fold_col:
                m = jnp.maximum(
                    m_tok,
                    _broadcast_minor_128(
                        jnp.max(_fold128_op(s_all, jnp.maximum), axis=1, keepdims=True)
                    ),
                )
                alpha_tok = jnp.exp2((m_tok - m) * exp2_scale)
                p_all, l_add_mq = _exp2_fold_col(s_all, m, exp2_scale)
                l_sum = (
                    p_sum_tok * alpha_tok
                    + _broadcast_minor_128(jnp.sum(l_add_mq, axis=1, keepdims=True))
                )
            elif cfg.fold_128:
                m = jnp.maximum(
                    m_tok,
                    _broadcast_minor_128(
                        jnp.max(_fold128_op(s_all, jnp.maximum), axis=1, keepdims=True)
                    ),
                )
                alpha_tok = jnp.exp2((m_tok - m) * exp2_scale)
                p_all = jnp.exp2((s_all - m[:, :1]) * exp2_scale)
                l_sum = (
                    p_sum_tok * alpha_tok
                    + _broadcast_minor_128(
                        jnp.sum(_fold128_op(p_all, jnp.add), axis=1, keepdims=True)
                    )
                )
            else:
                m = jnp.maximum(
                    m_tok, _broadcast_minor_128(jnp.max(s_all, axis=1, keepdims=True))
                )
                alpha_tok = jnp.exp2((m_tok - m) * exp2_scale)
                p_all = jnp.exp2((s_all - _broadcast_minor_128_any(m, w_tot)) * exp2_scale)
                l_sum = (
                    p_sum_tok * alpha_tok
                    + _broadcast_minor_128(jnp.sum(p_all, axis=1, keepdims=True))
                )
            p_dot = p_all.astype(jnp.bfloat16) if cast_pv_bf16 else p_all
            v_all = _bkv_fp8_chunk(slot, 0, w_tot, kind="v")
            pv = jnp.matmul(p_dot, v_all, preferred_element_type=jnp.float32)
            if v_scale is not None and v_scale_val != 1.0:
                pv = pv * v_scale_val
            acc = pv + alpha_tok * a_tok
            o_vmem_ref[q_row + q_i] = (
                (acc / l_sum).astype(jnp.bfloat16)
                if interpret_mode
                else (acc * pltpu.reciprocal(l_sum, approx=True)).astype(jnp.bfloat16)
            )

    def compute_subblock2k_loop(slot, q_bf16, rel_first, local_end):
        """Zero-vector-carry ``@pl.loop`` over active 2048-key blocks (>16K fallback)."""
        if probe == "nocompute":
            return
        n_sub2k = (local_end + 2047) // 2048

        @pl.loop(0, n_sub2k)
        def _sub2k_body(sb_idx):
            row0 = sb_idx * 2048
            m = state_vmem_ref[0]
            l_vec = state_vmem_ref[1]
            acc = state_vmem_ref[2]
            if kv_pack_bd4:
                m_new, l_new, acc_new = _bd4_step_blk(
                    slot, q_bf16, rel_first, local_end, row0, 2048, (m, l_vec, acc)
                )
                state_vmem_ref[0] = m_new
                state_vmem_ref[1] = l_new
                state_vmem_ref[2] = acc_new
                return

            s_sub_list = []
            for c_i in range(8):
                c_st = row0 + c_i * 256
                k_c = _bkv_fp8_chunk(slot, c_st, 256, kind="k")
                s_c = jnp.matmul(q_bf16, k_c.T, preferred_element_type=jnp.float32)
                k_col = _col_iota(c_st, 256, q_rows)
                s_c = jnp.where(
                    (k_col >= rel_first) & (k_col < local_end),
                    s_c,
                    _MASK_LOGIT,
                )
                s_sub_list.append(s_c)
            m_new = m
            for s_c in s_sub_list:
                m_new = jnp.maximum(
                    m_new,
                    _broadcast_minor_128(jnp.max(s_c, axis=1, keepdims=True)),
                )
            alpha = jnp.exp2((m - m_new) * exp2_scale)
            m_256 = jnp.concatenate([m_new, m_new], axis=1)
            p_sub_chunks = []
            l_add = jnp.zeros((q_rows, 128), jnp.float32)
            for s_c in s_sub_list:
                p_c = jnp.exp2((s_c - m_256) * exp2_scale)
                l_add = l_add + p_c[:, :128] + p_c[:, 128:]
                p_sub_chunks.append(p_c)
            l_new = l_vec * alpha + l_add
            acc_new = acc * alpha
            for c_i in range(8):
                v_p = _bkv_fp8_chunk(slot, row0 + c_i * 256, 256, kind="v")
                pv = jnp.matmul(
                    p_sub_chunks[c_i], v_p, preferred_element_type=jnp.float32
                )
                if v_scale is not None and v_scale_val != 1.0:
                    pv = pv * v_scale_val
                acc_new = acc_new + pv

            state_vmem_ref[0] = m_new
            state_vmem_ref[1] = l_new
            state_vmem_ref[2] = acc_new

    def sanitize_slot_v2(slot, rel_first, rel_end, n_pages, target_pages):
        """Zero-upfront-cost VMEM sanitizer for ``stream2h`` and ``streamdyn``.

        Zeroes only unfetched pages ``[n_pages, target_pages)`` (0 pages in the
        steady-state common case) plus the <=2 active boundary pages ``0`` and
        ``n_pages - 1``, eliminating ``zero_all_slots_once()`` while staying
        100% ``0x7F`` FP8-NaN safe on free, tail, evicted-SWA, and reused slots.
        """
        if cfg.lazy_slot_zero:
            hwm_v2 = written_cnt_smem_ref[2 + slot]
            start_v2 = jnp.maximum(n_pages, hwm_v2)

            @pl.when(start_v2 < target_pages)
            def _zero_unfetched_once():
                _zero_pages_u32(slot, start_v2, target_pages)

            written_cnt_smem_ref[2 + slot] = jnp.maximum(
                hwm_v2, jnp.maximum(n_pages, target_pages)
            )
        else:

            @pl.when(n_pages < target_pages)
            def _zero_unfetched():
                _zero_pages_u32(slot, n_pages, target_pages)

        @pl.when(target_pages > 0)
        def _clean_bounds():
            last_p = jnp.clip(n_pages - 1, 0, jnp.maximum(target_pages - 1, 0))
            if sliding_window is not None:
                @pl.when((rel_first > 0) & (last_p > 0))
                def _clean_pg0_v2():
                    _sanitize_page_u32(slot, 0, rel_first, rel_end)
            last_lo = jnp.where(last_p == 0, rel_first, 0)
            last_hi = jnp.clip(rel_end - last_p * page_size, 0, page_size)
            _sanitize_page_u32(slot, last_p, last_lo, last_hi)

    def compute_swa_stream2h(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Zero-spill 2-half (1152 + 1024 = 2176 keys) online-softmax SWA engine (dq in {1, 2})."""
        m_init, l_init, a_init = init_new_token_state(q_bf16, q_row)
        if probe == "nocompute":
            return finalize_out(l_init, a_init)

        sanitize_slot_v2(slot, rel_first, rel_end, n_pages, 17)
        if dq > 1:
            rf_rows = jnp.concatenate(
                [
                    jnp.full(
                        (q_out_head_rows, 1),
                        jnp.maximum(rel_end + i - (sliding_window - 1), 0),
                        jnp.int32,
                    )
                    for i in range(dq)
                ],
                axis=0,
            )
        else:
            rf_rows = rel_first
        w0, pg0_cnt = 1152, 9
        w1, pg1_cnt = 1024, 8
        if kv_pack_bd4:
            st = (m_init, l_init, a_init)
            st = _bd4_step_blk(slot, q_bf16, rf_rows, rel_end, 0, w0, st)
            st = _bd4_step_blk(slot, q_bf16, rf_rows, rel_end, w0, w1, st)
            return finalize_out(st[1], st[2])

        k0 = _bkv_fp8_chunk(slot, 0, w0, kind="k")
        s0 = jnp.matmul(q_bf16, k0.T, preferred_element_type=jnp.float32)
        c0 = _col_iota(0, w0, q_rows)
        s0 = jnp.where((c0 >= rf_rows) & (c0 < rel_end), s0, _MASK_LOGIT)
        m0_pages = jnp.max(s0.reshape(q_rows, pg0_cnt, 128), axis=1)
        m0 = jnp.maximum(
            m_init, _broadcast_minor_128(jnp.max(m0_pages, axis=1, keepdims=True))
        )
        alpha0 = jnp.exp2((m_init - m0) * exp2_scale)
        p0 = jnp.exp2((s0 - _broadcast_minor_128_any(m0, w0)) * exp2_scale)
        l0_vec = l_init * alpha0 + jnp.sum(p0.reshape(q_rows, pg0_cnt, 128), axis=1)
        v0 = _bkv_fp8_chunk(slot, 0, w0, kind="v")
        pv0 = jnp.matmul(p0, v0, preferred_element_type=jnp.float32)
        if v_scale is not None and v_scale_val != 1.0:
            pv0 = pv0 * v_scale_val
        acc0_h = a_init * alpha0 + pv0

        k1 = _bkv_fp8_chunk(slot, w0, w1, kind="k")
        s1 = jnp.matmul(q_bf16, k1.T, preferred_element_type=jnp.float32)
        c1 = _col_iota(w0, w1, q_rows)
        s1 = jnp.where((c1 >= rf_rows) & (c1 < rel_end), s1, _MASK_LOGIT)
        m1_pages = jnp.max(s1.reshape(q_rows, pg1_cnt, 128), axis=1)
        m = jnp.maximum(
            m0, _broadcast_minor_128(jnp.max(m1_pages, axis=1, keepdims=True))
        )
        alpha1 = jnp.exp2((m0 - m) * exp2_scale)
        p1 = jnp.exp2((s1 - _broadcast_minor_128_any(m, w1)) * exp2_scale)
        l1_vec = jnp.sum(p1.reshape(q_rows, pg1_cnt, 128), axis=1)
        v1 = _bkv_fp8_chunk(slot, w0, w1, kind="v")
        pv1 = jnp.matmul(p1, v1, preferred_element_type=jnp.float32)
        if v_scale is not None and v_scale_val != 1.0:
            pv1 = pv1 * v_scale_val

        l_tot = l0_vec * alpha1 + l1_vec
        acc_tot = acc0_h * alpha1 + pv1
        return finalize_out(l_tot, acc_tot)

    def compute_streamdyn(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Zero-spill VREG-carried dynamic-window online-softmax loop over ``cfg.chunk_sz`` keys."""
        m0, l0, a0 = init_new_token_state(q_bf16, q_row)
        if probe == "nocompute":
            return finalize_out(l0, a0)

        chunk_sz = cfg.chunk_sz
        chunk_pages = chunk_sz // page_size
        n_chunks = (rel_end + chunk_sz - 1) // chunk_sz
        target_pages = n_chunks * chunk_pages
        sanitize_slot_v2(slot, rel_first, rel_end, n_pages, target_pages)

        if sliding_window is not None and dq > 1:
            rf_rows = jnp.concatenate(
                [
                    jnp.full(
                        (q_out_head_rows, 1),
                        jnp.maximum(rel_end + i - (sliding_window - 1), 0),
                        jnp.int32,
                    )
                    for i in range(dq)
                ],
                axis=0,
            )
        else:
            rf_rows = rel_first

        if cfg.fp8_dots:
            q_f32_d = q_bf16.astype(jnp.float32)
            q_mx = jnp.maximum(jnp.max(jnp.abs(q_f32_d)), jnp.float32(1e-6))
            q_gain = jnp.float32(256.0) / q_mx
            q_dot_dyn = (q_f32_d * q_gain).astype(jnp.float8_e4m3fn)
            m0 = m0 * q_gain
            exp2_sc_dyn = jnp.float32(exp2_scale) / q_gain
        else:
            q_dot_dyn = q_bf16
            exp2_sc_dyn = exp2_scale

        def _dyn_chunk(c_idx, carry):
            m_prev, l_prev, acc_prev = carry
            row0 = c_idx * chunk_sz

            if kv_pack_bd4:
                return _bd4_step_blk(
                    slot,
                    q_dot_dyn,
                    rf_rows,
                    rel_end,
                    row0,
                    chunk_sz,
                    carry,
                    eff_sc=exp2_sc_dyn,
                    allow_fp8_dots=True,
                    use_page_reduce=True,
                )

            if kv_pack_dense2 and chunk_sz >= 512 and (chunk_sz % 256 == 0) and not cfg.fp8_dots:
                half_w = chunk_sz // 2
                n_hb = half_w // 128
                k_e, k_o = _bkv_fp8_split(slot, row0, chunk_sz, kind="k")
                s_e = jnp.matmul(q_dot_dyn, k_e.T, preferred_element_type=jnp.float32)
                s_o = jnp.matmul(q_dot_dyn, k_o.T, preferred_element_type=jnp.float32)
                h_io = lax.broadcasted_iota(jnp.int32, (q_rows, half_w), 1)
                c_e = row0 + 2 * h_io
                c_o = c_e + 1
                if sliding_window is not None:
                    s_e = jnp.where((c_e >= rf_rows) & (c_e < rel_end), s_e, _MASK_LOGIT)
                    s_o = jnp.where((c_o >= rf_rows) & (c_o < rel_end), s_o, _MASK_LOGIT)
                else:
                    s_e = jnp.where(c_e < rel_end, s_e, _MASK_LOGIT)
                    s_o = jnp.where(c_o < rel_end, s_o, _MASK_LOGIT)
                s_max = jnp.maximum(s_e, s_o)
                if cfg.fold_128:
                    m_new = jnp.maximum(
                        m_prev,
                        _broadcast_minor_128(
                            jnp.max(_fold128_op(s_max, jnp.maximum), axis=1, keepdims=True)
                        ),
                    )
                else:
                    s_pgs = jnp.max(s_max.reshape(q_rows, n_hb, 128), axis=1)
                    m_new = jnp.maximum(
                        m_prev, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
                    )
                alpha = jnp.exp2((m_prev - m_new) * exp2_sc_dyn)
                l_e, pv_e = _dense2_pv_half(
                    slot, row0, chunk_sz, s_e, m_new, exp2_sc_dyn, False, use_page_reduce=True
                )
                l_o, pv_o = _dense2_pv_half(
                    slot, row0, chunk_sz, s_o, m_new, exp2_sc_dyn, True, use_page_reduce=True
                )
                l_add = l_e + l_o
                pv = pv_e + pv_o
                if v_scale is not None and v_scale_val != 1.0:
                    pv = pv * v_scale_val
                return (
                    m_new,
                    l_prev * alpha + l_add,
                    acc_prev * alpha + pv,
                )

            k_c = _bkv_fp8_chunk(slot, row0, chunk_sz, kind="k")
            s_c = jnp.matmul(q_dot_dyn, k_c.T, preferred_element_type=jnp.float32)
            k_col = _col_iota(row0, chunk_sz, q_rows)
            if sliding_window is not None:
                valid_s = (k_col >= rf_rows) & (k_col < rel_end)
            else:
                valid_s = k_col < rel_end
            s_c = jnp.where(valid_s, s_c, _MASK_LOGIT)

            if cfg.fold_col:
                m_blk = _broadcast_minor_128(
                    jnp.max(_fold128_op(s_c, jnp.maximum), axis=1, keepdims=True)
                )
                m_new = jnp.maximum(m_prev, m_blk)
                alpha = jnp.exp2((m_prev - m_new) * exp2_sc_dyn)
                p_c, l_add = _exp2_fold_col(s_c, m_new, exp2_sc_dyn)
            elif cfg.fold_128:
                m_blk = _broadcast_minor_128(
                    jnp.max(_fold128_op(s_c, jnp.maximum), axis=1, keepdims=True)
                )
                m_new = jnp.maximum(m_prev, m_blk)
                alpha = jnp.exp2((m_prev - m_new) * exp2_sc_dyn)
                p_c = jnp.exp2((s_c - m_new[:, :1]) * exp2_sc_dyn)
                l_add = _fold128_op(p_c, jnp.add)
            else:
                s_pages = jnp.max(s_c.reshape(q_rows, chunk_sz // 128, 128), axis=1)
                m_new = jnp.maximum(
                    m_prev,
                    _broadcast_minor_128(jnp.max(s_pages, axis=1, keepdims=True)),
                )
                alpha = jnp.exp2((m_prev - m_new) * exp2_sc_dyn)
                p_c = jnp.exp2(
                    (s_c - _broadcast_minor_128_any(m_new, chunk_sz)) * exp2_sc_dyn
                )
                l_add = jnp.sum(p_c.reshape(q_rows, chunk_sz // 128, 128), axis=1)

            v_c = _bkv_fp8_chunk(slot, row0, chunk_sz, kind="v")
            p_dot = p_c.astype(jnp.bfloat16) if (cast_pv_bf16 or cfg.fp8_dots) else p_c
            pv = jnp.matmul(p_dot, v_c, preferred_element_type=jnp.float32)
            if v_scale is not None and v_scale_val != 1.0:
                pv = pv * v_scale_val

            return (
                m_new,
                l_prev * alpha + l_add,
                acc_prev * alpha + pv,
            )

        _, l_fin, acc_fin = lax.fori_loop(0, n_chunks, _dyn_chunk, (m0, l0, a0))
        return finalize_out(l_fin, acc_fin)

    def _step_2k_blk(
        slot,
        q_bf16,
        rel_first,
        rel_end,
        r0,
        w_k: int,
        carry,
        *,
        mask_bounds: bool = True,
    ):
        if kv_pack_bd4:
            return _bd4_step_blk(
                slot,
                q_bf16,
                rel_first,
                rel_end,
                r0,
                w_k,
                carry,
                mask_bounds=mask_bounds,
            )
        m_prev, l_prev, acc_prev = carry
        if kv_pack_dense2:
            half_w = w_k // 2
            n_hb = half_w // 128
            k_e, k_o = _bkv_fp8_split(slot, r0, w_k, kind="k")
            s_e = jnp.matmul(q_bf16, k_e.T, preferred_element_type=jnp.float32)
            s_o = jnp.matmul(q_bf16, k_o.T, preferred_element_type=jnp.float32)
            if mask_bounds:
                h_io = lax.broadcasted_iota(jnp.int32, (q_rows, half_w), 1)
                c_e = r0 + 2 * h_io
                c_o = c_e + 1
                if sliding_window is not None:
                    s_e = jnp.where((c_e >= rel_first) & (c_e < rel_end), s_e, _MASK_LOGIT)
                    s_o = jnp.where((c_o >= rel_first) & (c_o < rel_end), s_o, _MASK_LOGIT)
                else:
                    s_e = jnp.where(c_e < rel_end, s_e, _MASK_LOGIT)
                    s_o = jnp.where(c_o < rel_end, s_o, _MASK_LOGIT)
            s_max = jnp.maximum(s_e, s_o)
            if cfg.fold_128:
                m_new = jnp.maximum(
                    m_prev,
                    _broadcast_minor_128(
                        jnp.max(_fold128_op(s_max, jnp.maximum), axis=1, keepdims=True)
                    ),
                )
                alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
                if cfg.fold_col:
                    p_e, l_e = _exp2_fold_col(s_e, m_new, exp2_scale)
                    p_o, l_o = _exp2_fold_col(s_o, m_new, exp2_scale)
                    l_add = l_e + l_o
                else:
                    m_1 = m_new[:, :1]
                    p_e = jnp.exp2((s_e - m_1) * exp2_scale)
                    p_o = jnp.exp2((s_o - m_1) * exp2_scale)
                    l_add = _fold128_op(p_e + p_o, jnp.add)
            else:
                s_pgs = jnp.max(s_max.reshape(q_rows, n_hb, 128), axis=1)
                m_new = jnp.maximum(
                    m_prev, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
                )
                alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
                m_hw = _broadcast_minor_128_any(m_new, half_w)
                p_e = jnp.exp2((s_e - m_hw) * exp2_scale)
                p_o = jnp.exp2((s_o - m_hw) * exp2_scale)
                l_add = jnp.sum((p_e + p_o).reshape(q_rows, n_hb, 128), axis=1)
            v_e, v_o = _bkv_fp8_split(slot, r0, w_k, kind="v")
            pe_dot = p_e.astype(jnp.bfloat16) if cast_pv_bf16 else p_e
            po_dot = p_o.astype(jnp.bfloat16) if cast_pv_bf16 else p_o
            pv = jnp.matmul(pe_dot, v_e, preferred_element_type=jnp.float32) + jnp.matmul(
                po_dot, v_o, preferred_element_type=jnp.float32
            )
            if v_scale is not None and v_scale_val != 1.0:
                pv = pv * v_scale_val
            return (m_new, l_prev * alpha + l_add, acc_prev * alpha + pv)

        k_c = _bkv_fp8_chunk(slot, r0, w_k, kind="k")
        s_c = jnp.matmul(q_bf16, k_c.T, preferred_element_type=jnp.float32)
        if mask_bounds:
            k_col = _col_iota(r0, w_k, q_rows)
            valid_s = (
                ((k_col >= rel_first) & (k_col < rel_end))
                if sliding_window is not None
                else (k_col < rel_end)
            )
            s_c = jnp.where(valid_s, s_c, _MASK_LOGIT)
        if cfg.fold_col:
            m_blk = _broadcast_minor_128(
                jnp.max(_fold128_op(s_c, jnp.maximum), axis=1, keepdims=True)
            )
            m_new = jnp.maximum(m_prev, m_blk)
            alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
            p_c, l_add = _exp2_fold_col(s_c, m_new, exp2_scale)
        elif cfg.fold_128:
            m_blk = _broadcast_minor_128(
                jnp.max(_fold128_op(s_c, jnp.maximum), axis=1, keepdims=True)
            )
            m_new = jnp.maximum(m_prev, m_blk)
            alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
            p_c = jnp.exp2((s_c - m_new[:, :1]) * exp2_scale)
            l_add = _fold128_op(p_c, jnp.add)
        else:
            s_pgs = jnp.max(s_c.reshape(q_rows, w_k // 128, 128), axis=1)
            m_new = jnp.maximum(
                m_prev, _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True))
            )
            alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
            p_c = jnp.exp2((s_c - _broadcast_minor_128_any(m_new, w_k)) * exp2_scale)
            l_add = jnp.sum(p_c.reshape(q_rows, w_k // 128, 128), axis=1)
        v_c = _bkv_fp8_chunk(slot, r0, w_k, kind="v")
        p_dot = p_c.astype(jnp.bfloat16) if cast_pv_bf16 else p_c
        pv = jnp.matmul(p_dot, v_c, preferred_element_type=jnp.float32)
        if v_scale is not None and v_scale_val != 1.0:
            pv = pv * v_scale_val
        return (m_new, l_prev * alpha + l_add, acc_prev * alpha + pv)

    def compute_stream2k_unrolled(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Unrolled 0-fori_loop 2K-chunk streaming engine with zero-concat even/odd d2."""
        m0, l0, a0 = init_new_token_state(q_bf16, q_row)
        if probe == "nocompute":
            return finalize_out(l0, a0)

        c_sz = 2048
        c_pgs = c_sz // page_size
        n_chunks_d = (rel_end + c_sz - 1) // c_sz
        # Match target_pgs to the exact gear read width so 0x7F padding is sanitized without extra work.
        if max_ring_pages * page_size >= 8192:
            rem_w = max_ring_pages * page_size - 8192
            fb_pgs = (
                max_ring_pages
                if (rem_w >= 1024 and (rem_w <= 2048) and (rem_w % 1024 == 0))
                else jnp.minimum(n_chunks_d * c_pgs, max_ring_pages)
            )
            target_pgs = jnp.where(
                rel_end <= 4096,
                n_chunks_d * c_pgs,
                jnp.where(
                    rel_end <= 5120,
                    5120 // page_size,
                    jnp.where(rel_end <= 8192, n_chunks_d * c_pgs, fb_pgs),
                ),
            )
        else:
            target_pgs = n_chunks_d * c_pgs
        target_pgs = jnp.minimum(target_pgs, max_ring_pages)
        sanitize_slot_v2(slot, rel_first, rel_end, n_pages, target_pgs)

        def _step_blk(r0, w_k: int, carry):
            return _step_2k_blk(slot, q_bf16, rel_first, rel_end, r0, w_k, carry)

        def _step_2k(c_idx, carry):
            return _step_blk(c_idx * c_sz, c_sz, carry)

        def _run_k(k_n: int, tail_1k: bool = False):
            st = (m0, l0, a0)
            for ci in range(k_n):
                st = _step_2k(ci, st)
            if tail_1k:
                st = _step_blk(k_n * c_sz, 1024, st)
            return finalize_out(st[1], st[2])

        if max_ring_pages * page_size >= 8192:
            @pl.when(rel_end <= 2048)
            def _u1():
                o_vmem_ref[q_row] = _run_k(1)

            @pl.when((rel_end > 2048) & (rel_end <= 4096))
            def _u2():
                o_vmem_ref[q_row] = _run_k(2)

            @pl.when((rel_end > 4096) & (rel_end <= 5120))
            def _u2_1k():
                o_vmem_ref[q_row] = _run_k(2, tail_1k=True)

            @pl.when((rel_end > 5120) & (rel_end <= 6144))
            def _u3():
                o_vmem_ref[q_row] = _run_k(3)

            @pl.when((rel_end > 6144) & (rel_end <= 8192))
            def _u4():
                o_vmem_ref[q_row] = _run_k(4)

            @pl.when(rel_end > 8192)
            def _ufb():
                rem_w = max_ring_pages * page_size - 8192
                st = (m0, l0, a0)
                for ci in range(4):
                    st = _step_2k(ci, st)
                if rem_w >= 1024 and (rem_w <= 2048) and (rem_w % 1024 == 0):
                    st = _step_blk(8192, rem_w, st)
                else:
                    _, l_f, a_f = lax.fori_loop(4, n_chunks_d, _step_2k, st)
                    st = (st[0], l_f, a_f)
                o_vmem_ref[q_row] = finalize_out(st[1], st[2])

            return None
        sanitize_slot_v2(slot, rel_first, rel_end, n_pages, jnp.minimum(n_chunks_d * c_pgs, max_ring_pages))
        _, l_f, a_f = lax.fori_loop(0, n_chunks_d, _step_2k, (m0, l0, a0))
        return finalize_out(l_f, a_f)

    def _one_shot_attn(slot, q_bf16, q_row, rel_first, rel_end, n_pages, w_sz: int, use_pbf16: bool, is_swa: bool):
        w_pg = w_sz // page_size
        m0, l0, a0 = init_new_token_state(q_bf16, q_row)
        sanitize_slot_v2(slot, rel_first, rel_end, n_pages, w_pg)
        if cfg.fp8_dots:
            q_f32_d = q_bf16.astype(jnp.float32)
            q_mx = jnp.maximum(jnp.max(jnp.abs(q_f32_d)), jnp.float32(1e-6))
            q_gain = jnp.float32(256.0) / q_mx
            q_dot = (q_f32_d * q_gain).astype(jnp.float8_e4m3fn)
            m0_eff = m0 * q_gain
            exp2_sc = jnp.float32(exp2_scale) / q_gain
        else:
            q_dot = q_bf16
            m0_eff = m0
            exp2_sc = exp2_scale
        if kv_pack_bd4:
            if is_swa and dq > 1:
                rf_one = jnp.concatenate(
                    [
                        jnp.full(
                            (q_out_head_rows, 1),
                            jnp.maximum(rel_end + i - (sliding_window - 1), 0),
                            jnp.int32,
                        )
                        for i in range(dq)
                    ],
                    axis=0,
                )
            else:
                rf_one = rel_first
            st_os = _bd4_step_blk(
                slot,
                q_dot,
                rf_one,
                rel_end,
                0,
                w_sz,
                (m0_eff, l0, a0),
                eff_sc=exp2_sc,
                mask_bounds=True,
                allow_fp8_dots=True,
                use_pbf16=use_pbf16,
            )
            return finalize_out(st_os[1], st_os[2])
        k_c = _bkv_fp8_chunk(slot, 0, w_sz, kind="k")
        s_c = jnp.matmul(q_dot, k_c.T, preferred_element_type=jnp.float32)
        k_col = _col_iota(0, w_sz, q_rows)
        if is_swa and dq > 1:
            rf_one = jnp.concatenate(
                [
                    jnp.full(
                        (q_head_rows, 1),
                        jnp.maximum(rel_end + i - (sliding_window - 1), 0),
                        jnp.int32,
                    )
                    for i in range(dq)
                ],
                axis=0,
            )
            valid_s = (k_col >= rf_one) & (k_col < rel_end)
        else:
            valid_s = ((k_col >= rel_first) & (k_col < rel_end)) if is_swa else (k_col < rel_end)
        s_c = jnp.where(valid_s, s_c, _MASK_LOGIT)
        if ((w_sz // 128) % 4) == 0 or cfg.page_reduce:
            s_pages = jnp.max(s_c.reshape(q_rows, w_sz // 128, 128), axis=1)
            m_new = jnp.maximum(
                m0_eff, _broadcast_minor_128(jnp.max(s_pages, axis=1, keepdims=True))
            )
            alpha = jnp.exp2((m0_eff - m_new) * exp2_sc)
            p_c = jnp.exp2((s_c - _broadcast_minor_128_any(m_new, w_sz)) * exp2_sc)
            l_fin = l0 * alpha + jnp.sum(p_c.reshape(q_rows, w_sz // 128, 128), axis=1)
        else:
            m_new = jnp.maximum(
                m0_eff, _broadcast_minor_128(jnp.max(s_c, axis=1, keepdims=True))
            )
            alpha = jnp.exp2((m0_eff - m_new) * exp2_sc)
            p_c = jnp.exp2((s_c - _broadcast_minor_128_any(m_new, w_sz)) * exp2_sc)
            l_fin = l0 * alpha + _broadcast_minor_128(jnp.sum(p_c, axis=1, keepdims=True)) * jnp.float32(1.0 / 128.0)
        v_c = _bkv_fp8_chunk(slot, 0, w_sz, kind="v")
        p_dot = p_c.astype(jnp.bfloat16) if (use_pbf16 or cast_pv_bf16 or cfg.fp8_dots) else p_c
        pv = jnp.matmul(p_dot, v_c, preferred_element_type=jnp.float32)
        if v_scale is not None and v_scale_val != 1.0:
            pv = pv * v_scale_val
        return finalize_out(l_fin, a0 * alpha + pv)

    def store_w7auto(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Per-sequence 3/4-gear decode engine: [c512], c1024 (<=1K), c8192 (1K..8K), c5120 (>8K)."""
        if probe == "nocompute":
            _, l0, a0 = init_new_token_state(q_bf16, q_row)
            o_vmem_ref[q_row] = finalize_out(l0, a0)
            return

        if cfg.fine_gears:
            @pl.when(rel_end <= 512)
            def _short_512():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 512, cast_pv_bf16, False
                )

            @pl.when((rel_end > 512) & (rel_end <= 1024))
            def _short_1k_f():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 1024, cast_pv_bf16, False
                )
        else:
            @pl.when(rel_end <= 1024)
            def _short_1k():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 1024, cast_pv_bf16, False
                )

        if max_ring_pages >= 64:
            @pl.when((rel_end > 1024) & (rel_end <= 8192))
            def _mid_8k():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 8192, cast_pv_bf16, False
                )

            @pl.when(rel_end > 8192)
            def _long_gt8k():
                o_vmem_ref[q_row] = compute_streamdyn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )
        elif (cfg.dyn2k_unroll or cfg.gear_4k) and max_ring_pages * page_size >= 8192 and cfg.chunk_sz == 5120:
            @pl.when((rel_end > 1024) & (rel_end <= 5120))
            def _mid_5k_u():
                o_vmem_ref[q_row] = compute_streamdyn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )

            @pl.when((rel_end > 5120) & (rel_end <= 8192))
            def _mid_8k_2ku():
                if cfg.gear_4k:
                    o_vmem_ref[q_row] = _one_shot_attn(
                        slot, q_bf16, q_row, rel_first, rel_end, n_pages, 8192, cast_pv_bf16, False
                    )
                    return
                st = init_new_token_state(q_bf16, q_row)
                sanitize_slot_v2(slot, rel_first, rel_end, n_pages, 8192 // page_size)
                for ci in range(4):
                    st = _step_2k_blk(slot, q_bf16, rel_first, rel_end, ci * 2048, 2048, st)
                o_vmem_ref[q_row] = finalize_out(st[1], st[2])

            if cfg.gear_4k and max_ring_pages * page_size >= 9216:
                @pl.when((rel_end > 8192) & (rel_end <= 9216))
                def _mid_9k_g4k():
                    st = init_new_token_state(q_bf16, q_row)
                    sanitize_slot_v2(slot, rel_first, rel_end, n_pages, cdiv(9216, page_size))
                    for ci in range(2):
                        st = _step_2k_blk(
                            slot,
                            q_bf16,
                            rel_first,
                            rel_end,
                            ci * 4096,
                            4096,
                            st,
                            mask_bounds=(not cfg.no_mask0),
                        )
                    st = _step_2k_blk(
                        slot, q_bf16, rel_first, rel_end, 8192, 1024, st, mask_bounds=True
                    )
                    o_vmem_ref[q_row] = finalize_out(st[1], st[2])

            if cfg.gear_4k and max_ring_pages * page_size >= 10240:
                @pl.when((rel_end > 9216) & (rel_end <= 10240))
                def _mid_10k_g4k():
                    st = init_new_token_state(q_bf16, q_row)
                    sanitize_slot_v2(slot, rel_first, rel_end, n_pages, cdiv(10240, page_size))
                    for ci in range(2):
                        st = _step_2k_blk(
                            slot,
                            q_bf16,
                            rel_first,
                            rel_end,
                            ci * 4096,
                            4096,
                            st,
                            mask_bounds=(not cfg.no_mask0),
                        )
                    st = _step_2k_blk(
                        slot, q_bf16, rel_first, rel_end, 8192, 2048, st, mask_bounds=True
                    )
                    o_vmem_ref[q_row] = finalize_out(st[1], st[2])

            gt_thresh = (
                10240
                if (cfg.gear_4k and max_ring_pages * page_size >= 10240)
                else (9216 if (cfg.gear_4k and max_ring_pages * page_size >= 9216) else 8192)
            )

            @pl.when(rel_end > gt_thresh)
            def _long_gt8k_u():
                o_vmem_ref[q_row] = compute_streamdyn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )
        else:
            @pl.when(rel_end > 1024)
            def _long_small_cap():
                o_vmem_ref[q_row] = compute_streamdyn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )

    def store_swafast2(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Lazy-HWM SWA decode engine (0 upfront zeroing) with per-seq 512/1024/full gears."""
        if probe == "nocompute":
            _, l0, a0 = init_new_token_state(q_bf16, q_row)
            o_vmem_ref[q_row] = finalize_out(l0, a0)
            return

        if max_ring_pages > 8:
            @pl.when(rel_end <= 512)
            def _swa2_512():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 512, cast_pv_bf16, True
                )

            @pl.when((rel_end > 512) & (rel_end <= 1024))
            def _swa2_1024():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 1024, cast_pv_bf16, True
                )

            @pl.when(rel_end > 1024)
            def _swa2_full():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, max_ring_pages * page_size, cast_pv_bf16, True
                )
        elif max_ring_pages > 4:
            @pl.when(rel_end <= 512)
            def _swa2_s_512():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 512, cast_pv_bf16, True
                )

            @pl.when(rel_end > 512)
            def _swa2_s_rem():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, max_ring_pages * page_size, cast_pv_bf16, True
                )
        else:
            o_vmem_ref[q_row] = _one_shot_attn(
                slot, q_bf16, q_row, rel_first, rel_end, n_pages, max_ring_pages * page_size, cast_pv_bf16, True
            )

    def store_swafast(slot, q_bf16, q_row, rel_first, rel_end, n_pages):
        """Per-sequence 2-gear SWA decode engine: c1024 (<=8p, 1/1k) + stream1p (9..17p, 8k/1k)."""
        if probe == "nocompute":
            _, l0, a0 = init_new_token_state(q_bf16, q_row)
            o_vmem_ref[q_row] = finalize_out(l0, a0)
            return

        if max_ring_pages > 8:
            @pl.when(rel_end <= 1024)
            def _swa_short():
                o_vmem_ref[q_row] = _one_shot_attn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages, 1024, cast_pv_bf16, True
                )

            @pl.when(rel_end > 1024)
            def _swa_full_win():
                o_vmem_ref[q_row] = compute_stream1p(
                    slot, q_bf16, q_row, rel_first, rel_end, max_ring_pages
                )
        else:
            o_vmem_ref[q_row] = compute_stream1p(
                slot, q_bf16, q_row, rel_first, rel_end, max_ring_pages
            )

    def run_single_seq_compute(slot, q_row, active, rel_first, rel_end, n_pages):
        @pl.when(active)
        def _():
            if (
                dq > 1
                and cfg.loop_kind in ("stream0b", "stream1p", "stream2ld")
                and one_block_per_seq
            ):
                store_stream1p_multiq(
                    slot, q_row, rel_first, rel_end, max_ring_pages
                )
                return
            q_bf16 = (
                q_vmem_ref[q_row]
                if dq == 1
                else q_vmem_ref[pl.ds(q_row, dq)].reshape(q_rows, 128)
            )
            if dq == 1 and cfg.loop_kind == "w7auto" and one_block_per_seq:
                store_w7auto(slot, q_bf16, q_row, rel_first, rel_end, n_pages)
                return
            if dq == 1 and cfg.loop_kind == "swafast2" and one_block_per_seq:
                store_swafast2(slot, q_bf16, q_row, rel_first, rel_end, n_pages)
                return
            if dq == 1 and cfg.loop_kind == "swafast" and one_block_per_seq:
                store_swafast(slot, q_bf16, q_row, rel_first, rel_end, n_pages)
                return
            if dq in (1, 2) and cfg.loop_kind == "stream2h" and sliding_window == 2049:
                out = compute_swa_stream2h(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )
            elif (
                cfg.loop_kind == "streamdyn"
                and one_block_per_seq
                and cfg.dyn2k_unroll
                and max_ring_pages * page_size >= 8192
                and dq == 1
                and not cfg.fp8_dots
            ):
                compute_stream2k_unrolled(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )
                return
            elif cfg.loop_kind == "streamdyn" and one_block_per_seq:
                if (
                    probe != "nocompute"
                    and dq == 1
                    and sliding_window is None
                    and not cfg.fp8_dots
                    and cfg.chunk_sz >= 4096
                    and max_ring_pages * page_size >= 8192
                ):
                    @pl.when(rel_end <= 1024)
                    def _dyn_1k():
                        o_vmem_ref[q_row] = _one_shot_attn(
                            slot, q_bf16, q_row, rel_first, rel_end, n_pages, 1024, cast_pv_bf16, False
                        )

                    @pl.when((rel_end > 1024) & (rel_end <= 4096))
                    def _dyn_4k():
                        o_vmem_ref[q_row] = _one_shot_attn(
                            slot, q_bf16, q_row, rel_first, rel_end, n_pages, 4096, cast_pv_bf16, False
                        )

                    @pl.when((rel_end > 4096) & (rel_end <= 8192))
                    def _dyn_8k():
                        o_vmem_ref[q_row] = _one_shot_attn(
                            slot, q_bf16, q_row, rel_first, rel_end, n_pages, 8192, cast_pv_bf16, False
                        )

                    @pl.when(rel_end > 8192)
                    def _dyn_gt8k():
                        o_vmem_ref[q_row] = compute_streamdyn(
                            slot, q_bf16, q_row, rel_first, rel_end, n_pages
                        )
                    return
                out = compute_streamdyn(
                    slot, q_bf16, q_row, rel_first, rel_end, n_pages
                )
            elif dq == 1 and cfg.loop_kind == "clean1p" and sliding_window == 2049:
                out = compute_swa_clean1p_2176(slot, q_bf16, q_row, rel_first, rel_end)
            elif (
                dq == 1
                and cfg.loop_kind in ("stream0b", "stream1p", "stream2ld")
                and one_block_per_seq
            ):
                out = compute_stream1p(
                    slot,
                    q_bf16,
                    q_row,
                    rel_first,
                    rel_end,
                    max_ring_pages,
                )
            else:
                sanitize_slot_boundaries(slot, rel_first, rel_end, max_ring_pages)
                m0, l0, a0 = init_new_token_state(q_bf16, q_row)
                state_vmem_ref[0] = m0
                state_vmem_ref[1] = l0
                state_vmem_ref[2] = a0
                compute_subblock2k_loop(slot, q_bf16, rel_first, rel_end)
                out = finalize_out(state_vmem_ref[1], state_vmem_ref[2])
            if dq == 1:
                o_vmem_ref[q_row] = out
            else:
                o_vmem_ref[pl.ds(q_row, dq)] = out.reshape(dq, q_out_head_rows, 128)

        @pl.when(~active)
        def _():
            if dq == 1:
                o_vmem_ref[q_row] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)
            else:
                o_vmem_ref[pl.ds(q_row, dq)] = jnp.zeros(
                    (dq, q_out_head_rows, 128), jnp.bfloat16
                )

    if (
        prestarted_bkv_state is None
        and use_branchless_sanitize
        and cfg.loop_kind != "swabatch"
        and not cfg.lazy_slot_zero
        and probe != "nocompute"
    ):
        zero_all_slots_once()

    written_cnt_smem_ref[0] = 0
    if cfg.lazy_slot_zero:
        for s_z in range(num_slots):
            written_cnt_smem_ref[2 + s_z] = 0
    first_inactive_row = cu_q_lens_ref[n_active]

    @pl.when(first_inactive_row < max_num_tokens)
    def _zero_inactive_o():
        z = jnp.zeros((q_out_head_rows, 128), jnp.bfloat16)
        lax.fori_loop(
            first_inactive_row,
            max_num_tokens,
            lambda r, _: o_vmem_ref.__setitem__(r, z),
            None,
        )

    def _run_grouped_ring_attn(
        *,
        grp_sz: int,
        blk_pg: int,
        n_seqs,
        base_seq=0,
        base_q_row=0,
        shared_pgs=0,
        eff_shared_pgs=None,
        init_from_hoist: bool = False,
        meta_base_off: int = 0,
    ):
        """Grouped-sequence blocked ring attention for ``ring4k`` and ``shared*`` private tails."""
        # Wave-166 (dec-rpa-w166, STRICT 0-ULP): Lower _is_lc_32k threshold 32768 -> 10240
        # to eliminate the 11K..28K RG cliff (short_pg=2 disabled _skip0_en/_use_pg1_repack and
        # W102/W103 pipelines on 10K..31.5K):
        # - 20K..31.5K (_pps_rg >= 40): _use_pg1_always=True on BD4 (+ PT16 PV32||QK16: -8.81%
        #   24K UNIF / -11.92% MIX / -15.75% SKEW / -14.02% SHORT2K; B=384 -6.16%..-31.95%; 20K
        #   -2.88%..-16.24%) and D2 (-2.84%..-18.27% 24K, -10.23%..-21.75% 20K).
        # - 10K..19.5K (_pps_rg < 40): _use_pg1_repack=True with _use_pg1_always=False + runtime
        #   pad70 (16K blk_pg>=32) / act70 (11K & B=256 blk_pg<32) guard -> 0% UNIF/MIX guard +
        #   -11.10%..-20.38% SKEW/SHORT2K wins; exact +0.0KB isolation on >=32K & SH*.
        _is_lc_32k = (num_page_indices * page_size) >= (
            max_num_seqs * (10240 if bool(_ENABLE_W166_LC10_PG1_PT16) else 32768)
        )
        short_pg = (
            0
            if (
                (init_from_hoist and _is_lc_32k and (blk_pg >= 16 or (kv_pack_dense2 and blk_pg >= 8)))
                or (not init_from_hoist and blk_pg >= 8)
            )
            else (2 if (blk_pg > 2 and page_size == 512) else 0)
        )
        mid_pg = (
            0
            if (init_from_hoist and (kv_pack_bd4 or kv_pack_dense2))
            else (
                16
                if (short_pg > 0 and blk_pg == 32)
                else (8 if (short_pg > 0 and blk_pg == 16) else (4 if (short_pg > 0 and blk_pg == 8) else 0))
            )
        )
        ahead_rg = num_slots - 1
        q_grp_out_rows = q_out_head_rows * dq
        n_grp = cdiv(n_seqs, grp_sz)
        _can_cache_rg_sched = bool(
            _can_cache_ful_sched
            and (init_from_hoist or (max_num_seqs <= (cfg.shared_group_size or 16)))
        )
        if not _can_cache_rg_sched:
            written_cnt_smem_ref[1] = 0
        use_quest_rg = has_quest and init_from_hoist and shared_pgs == 0

        if use_quest_rg:
            use_kmm_dbl = quest_kmm_vmem_ref.shape[0] >= 2
            n_bi_q = cdiv(n_seqs, 8)

            @pl.loop(0, n_bi_q)
            def _quest_rg_prep8(bi):
                q_buf_pg = quest_kmm_vmem_ref.shape[1]
                q_buf_items = q_buf_pg * q_sub_mult
                if pg_hbm_buf is not None:
                    _, _, _, _, _, _, pb0_bi = seq_info(base_seq + bi * 8)
                    last_bi = jnp.minimum(base_seq + bi * 8 + 7, base_seq + n_seqs - 1)
                    _, _, _, _, _, tpg_l_bi, pb_l_bi = seq_info(last_bi)
                    span_bi = jnp.clip(pb_l_bi + tpg_l_bi - pb0_bi, 1, pg_stride)
                    q_dst_off, q_pg_off = _ensure_pg_window(bi & 1, -2 - bi, pb0_bi, span_bi)
                    q_pg_win = pg_hbm_buf
                    q_pf_slot = jnp.where(q_dst_off == 0, jnp.int32(1), jnp.int32(0))
                    nxt_bi = bi + 1

                    @pl.when(nxt_bi < n_bi_q)
                    def _pf_qprep():
                        _, _, _, _, _, _, pb0_nb = seq_info(base_seq + nxt_bi * 8)
                        last_nb = jnp.minimum(base_seq + nxt_bi * 8 + 7, base_seq + n_seqs - 1)
                        _, _, _, _, _, tpg_lnb, pb_lnb = seq_info(last_nb)
                        span_nb = jnp.clip(pb_lnb + tpg_lnb - pb0_nb, 1, pg_stride)
                        _prefetch_pg_window(q_pf_slot, pb0_nb, span_nb)
                else:
                    q_pg_win, q_pg_off, q_dst_off = None, 0, 0
                if use_kmm_dbl:
                    _, act0, _, _, _, tpg0, pb0 = seq_info(base_seq + bi * 8)
                    need0 = (bi * 8 < n_seqs) & act0 & (tpg0 > cfg.quest_top_k)

                    @pl.when(need0)
                    def _start_s0():
                        _quest_start_kmm_dma(0, pb0, tpg0, pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off)

                def _score_slot_sub(s_sub):
                    idx_s = bi * 8 + s_sub
                    seq = base_seq + idx_s
                    q_r, act_raw, _, _, _, tpg_raw, pb = seq_info(seq)
                    need_q = (idx_s < n_seqs) & act_raw & (tpg_raw > cfg.quest_top_k)
                    if use_kmm_dbl:
                        cur_slot = s_sub & 1

                        @pl.when(s_sub + 1 < 8)
                        def _prefetch_nxt():
                            nxt_idx = idx_s + 1
                            _, act_n, _, _, _, tpg_n, pb_n = seq_info(base_seq + nxt_idx)
                            need_n = (nxt_idx < n_seqs) & act_n & (tpg_n > cfg.quest_top_k)

                            @pl.when(need_n)
                            def _start_sn():
                                _quest_start_kmm_dma(
                                    cur_slot ^ 1, pb_n, tpg_n, pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off
                                )

                        def _run_score(_):
                            return _quest_score_kmm_slot(cur_slot, tpg_raw, q_r, 1, 1, s_sub, write_vmem=False)
                    else:
                        def _run_score(_):
                            _quest_start_kmm_dma(0, pb, tpg_raw, pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off)
                            return _quest_score_kmm_slot(0, tpg_raw, q_r, 1, 1, s_sub, write_vmem=False)

                    row_s = lax.cond(
                        need_q,
                        _run_score,
                        lambda _: jnp.full((1, q_buf_items), jnp.float32(-1e9), dtype=jnp.float32),
                        None,
                    )
                    return need_q, tpg_raw, row_s

                if use_quest_sub:
                    # Write scored rows into quest_sc_vmem_ref in 512-col chunks and carry only
                    # (8, 128) vpg_8 across the 8-seq loop to avoid 64-VREG spills at q_buf_items=2048.
                    def _score_sub_vmem(s_sub, vpg_acc):
                        need_q, tpg_raw, row_s = _score_slot_sub(s_sub)
                        for ch0 in range(0, q_buf_items, 512):
                            ch_w = min(512, q_buf_items - ch0)
                            r_m = lax.broadcasted_iota(jnp.int32, (8, ch_w), 0) == s_sub
                            quest_sc_vmem_ref[:, pl.ds(ch0, ch_w)] = jnp.where(
                                r_m,
                                jnp.broadcast_to(row_s[:, pl.ds(ch0, ch_w)], (8, ch_w)),
                                quest_sc_vmem_ref[:, pl.ds(ch0, ch_w)],
                            )
                        r_v = lax.broadcasted_iota(jnp.int32, (8, 128), 0) == s_sub
                        return jnp.where(r_v, jnp.where(need_q, tpg_raw, jnp.int32(0)), vpg_acc)

                    vpg_8 = lax.fori_loop(
                        0, 8, _score_sub_vmem, jnp.zeros((8, 128), dtype=jnp.int32)
                    )
                    tie_m = _quest_bisect_and_pack(vpg_8, raw_sc=None, two_pass=True)
                else:
                    def _score_sub_body(s_sub, st):
                        sc_acc, vpg_acc = st
                        need_q, tpg_raw, row_s = _score_slot_sub(s_sub)
                        r_iota_8 = lax.broadcasted_iota(jnp.int32, (8, q_buf_items), 0)
                        r_m = r_iota_8 == s_sub
                        return (
                            jnp.where(r_m, jnp.broadcast_to(row_s, (8, q_buf_items)), sc_acc),
                            jnp.where(r_m, jnp.where(need_q, tpg_raw, jnp.int32(0)), vpg_acc),
                        )

                    sc_8, vpg_8 = lax.fori_loop(
                        0,
                        8,
                        _score_sub_body,
                        (
                            jnp.full((8, q_buf_items), jnp.float32(-1e9), dtype=jnp.float32),
                            jnp.full((8, q_buf_items), jnp.int32(0), dtype=jnp.int32),
                        ),
                    )
                    tie_m = _quest_bisect_and_pack(vpg_8, raw_sc=sc_8, two_pass=False)

                n_words = (q_buf_pg * q_sub_mult) // 32
                n_128_tiles = (q_buf_pg * q_sub_mult) // 128
                top_k = cfg.quest_top_k
                n_sink_pg = min(1 if use_quest_sub else 2, top_k)
                n_tail_pg = min(2 if use_quest_sub else 4, max(top_k - n_sink_pg, 0))
                top_k_items = top_k * q_sub_mult
                n_sink_items = n_sink_pg * q_sub_mult
                target_k = (top_k - n_sink_pg - n_tail_pg) * q_sub_mult

                # Hoist seq_info for the 8 sub-sequences once instead of recomputing inside the word loop.
                sub_meta = []
                for s_sub in range(8):
                    idx_s = bi * 8 + s_sub
                    seq = base_seq + idx_s
                    _, act_raw, _, _, _, tpg_raw, pb = seq_info(seq)
                    active_q = (idx_s < n_seqs) & act_raw & (tpg_raw > top_k)
                    out_off = seq * top_k_items
                    sub_meta.append((s_sub, active_q, tpg_raw, pb, out_off))

                    @pl.when(active_q)
                    def _run_q_init(_pb=pb, _oo=out_off):
                        _quest_init_sink_cursor(_pb, _oo, pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off)

                def _scan_rg_t_pass(col_base: int):
                    wt = _quest_words_t_ref()
                    end_pos_k = jnp.int32(n_sink_items + target_k)

                    def _extract_word_reg(wk, base_p, seq_pg_base, smem_dst, pos):
                        def _cond_w(st):
                            return (st[0] != 0) & (st[1] < end_pos_k)

                        def _body_w(st):
                            m, p_cur = st
                            bit = m & (-m)
                            tz = jnp.int32(31) - lax.clz(bit)
                            rel_pg = base_p + (
                                lax.shift_right_logical(tz, jnp.int32(2))
                                if use_quest_sub
                                else tz
                            )
                            pg_id = _pg_at(
                                jnp.clip(seq_pg_base + rel_pg, 0, num_page_indices - 1),
                                pg_smem_ref=q_pg_win,
                                pg_smem_off=q_pg_off,
                                pg_slot_off=q_dst_off,
                            )
                            written_cnt_smem_ref[smem_dst + p_cur] = (
                                ((pg_id << 2) | (tz & jnp.int32(3)))
                                if use_quest_sub
                                else pg_id
                            )
                            return (m ^ bit, p_cur + 1)

                        _, p_out = lax.while_loop(_cond_w, _body_w, (wk, pos))
                        return p_out

                    for s_sub, active_q, _, pb, out_off in sub_meta:
                        c_i = col_base + s_sub
                        smem_dst = quest_smem_base + out_off
                        pos_slot = smem_dst + top_k_items - 1

                        @pl.when(active_q)
                        def _scan_seq(_ci=c_i, _pb=pb, _sd=smem_dst, _ps=pos_slot):
                            pos0 = written_cnt_smem_ref[_ps]

                            def _t_cond(st):
                                return (st[0] < n_128_tiles) & (st[1] < end_pos_k)

                            def _t_body(st):
                                t_i, pc = st
                                tile_p0 = t_i * (32 if use_quest_sub else 128)
                                w0 = wt[32 + t_i, _ci]
                                w1 = wt[64 + t_i, _ci]
                                w2 = wt[96 + t_i, _ci]
                                w3 = wt[t_i, _ci]

                                def _do_4(p_in):
                                    for wk, off_p in ((w0, 0), (w1, 32), (w2, 64), (w3, 96)):
                                        word_p = (off_p >> 2) if use_quest_sub else off_p
                                        p_in = lax.cond(
                                            (wk != 0) & (p_in < end_pos_k),
                                            lambda p_, _wk=wk, _wp=word_p: _extract_word_reg(
                                                _wk, tile_p0 + _wp, _pb, _sd, p_
                                            ),
                                            lambda p_: p_,
                                            p_in,
                                        )
                                    return p_in

                                pc = lax.cond((w0 | w1 | w2 | w3) != 0, _do_4, lambda p_: p_, pc)
                                return (t_i + 1, pc)

                            _, p_fin = lax.while_loop(_t_cond, _t_body, (jnp.int32(0), pos0))
                            written_cnt_smem_ref[_ps] = p_fin

                def _scan_rg_words():
                    @pl.loop(0, n_words)
                    def _word_lp(wi):
                        base_p = wi * (8 if use_quest_sub else 32)
                        for s_sub, active_q, _, pb, out_off in sub_meta:
                            wv = quest_words_vmem_ref[s_sub, 0]

                            @pl.when((wv != 0) & active_q)
                            def _scan_w(_wv=wv, _pb=pb, _oo=out_off):
                                _quest_scan_word(
                                    _wv, base_p, _pb, _oo,
                                    pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off,
                                )

                        quest_words_vmem_ref[:, :] = _roll_lanes_fast(
                            quest_words_vmem_ref[:, :], 127, interpret_mode=interpret_mode
                        )

                if target_k > 0:
                    if (tie_m is True) or (isinstance(tie_m, str) and tie_m == "single_t"):
                        _scan_rg_t_pass(0)
                        if tie_m is True:
                            need_tie = jnp.bool_(False)
                            for _, active_q, _, _, out_off in sub_meta:
                                ps = quest_smem_base + out_off + top_k_items - 1
                                need_tie = need_tie | (active_q & (written_cnt_smem_ref[ps] < (n_sink_items + target_k)))

                            @pl.when(need_tie)
                            def _run_rg_tie():
                                _scan_rg_t_pass(8)
                    else:
                        _scan_rg_words()
                        if tie_m is not None:
                            _quest_pack_mask_to_words(tie_m)
                            _scan_rg_words()

                for _, active_q, tpg_raw, pb, out_off in sub_meta:
                    @pl.when(active_q)
                    def _run_q_tail(_pb=pb, _tpg=tpg_raw, _oo=out_off):
                        _quest_write_tail(_pb, _tpg, _oo, pg_smem_ref=q_pg_win, pg_smem_off=q_pg_off, pg_slot_off=q_dst_off)

        def _rg_eff_pg_tok(tpg_raw, re_raw):
            if not init_from_hoist:
                return (
                    jnp.where(tpg_raw > shared_pgs, tpg_raw - shared_pgs, jnp.int32(0)),
                    jnp.maximum(re_raw - shared_pgs * page_size, 0),
                )
            if use_quest_rg:
                q_act = tpg_raw > cfg.quest_top_k
                return (
                    jnp.where(q_act, jnp.int32(cfg.quest_top_k), tpg_raw),
                    jnp.where(
                        q_act,
                        (cfg.quest_top_k - 1) * page_size + ((jnp.maximum(re_raw, 1) - 1) % page_size + 1),
                        re_raw,
                    ),
                )
            return tpg_raw, re_raw

        if not init_from_hoist:
            @pl.loop(0, n_seqs)
            def _handle_sh_trivial(i):
                seq = base_seq + i
                q_r, act, kvl, _, rel_end, total_pgs, _ = seq_info(seq)
                @pl.when(~act)
                def _():
                    o_vmem_ref[q_r] = jnp.zeros((q_out_head_rows, 128), jnp.bfloat16)
                @pl.when(act & (total_pgs <= shared_pgs))
                def _():
                    lanes = pl.ds(i * q_out_head_rows, q_out_head_rows)
                    o_vmem_ref[q_r] = finalize_out(
                        state_vmem_ref[1, lanes, :], state_vmem_ref[2, lanes, :]
                    )
                    sh_n_b = cdiv(shared_pgs if eff_shared_pgs is None else eff_shared_pgs, max_ring_pages)
                    sh_last_slot = jnp.maximum(sh_n_b - 1, 0) % num_slots
                    sh_last_loc = jnp.maximum(rel_end - 1, 0) % max_ring_rows
                    enqueue_kv_write(seq, q_r, act, kvl, sh_last_slot, sh_last_loc)

        # Wave-110 (dec-rpa-w110): Outer 1-bit _batch_has_dead dispatch (STRICT 0-ULP).
        # Uniform batches (~_batch_has_dead) take the untouched grouped ring pipeline with zero
        # per-block branching; heterogeneous batches (_batch_has_dead) take the skip-dead pipeline
        # which skips HBM->VMEM DMAs, semaphore waits, tail sanitization, and QK/softmax/PV compute
        # for already-finished sequences (cur_pg == 0) via compact @pl.loop(0, grp_sz).
        _skip0_en = (
            bool(_ENABLE_RG_SKIP0_V4)
            and (kv_pack_bd4 or kv_pack_dense2)
            and (not use_quest_rg)
            and (short_pg == 0)
            and (grp_sz >= 2)
            and (blk_pg >= 16 or (kv_pack_dense2 and blk_pg >= 8))
        )
        # Wave-117 (dec-rpa-w117): Repacked-slot 1-seq (pg=1, pbp=grp_sz*blk_pg) ring pipeline
        # (STRICT 0-ULP, 0 extra VMEM, B<=384 preserving B=512). Replaces w110's grouped _sd_mode
        # on heterogeneous batches (_batch_has_dead) across BOTH non-shared ring4k and shared*
        # private tails (100% full-slot DMA utilization, 0 cross-seq straggler waste, cached
        # per-seq pg_hbm_buf skipping shared_pgs, 4x-unrolled exact-pg DMA, reg_carry, and
        # 2x-pipelined blk_pg sub-chunks); on TP=8 D2 shared* B in {64, 256, 384} (pg=2, pbp=16),
        # takes the repacked pg=1 path unconditionally (-322KB IMEM, wins uniform 256K too!).
        # Wave-160 (dec-rpa-w160, STRICT 0-ULP): Unlock pg1_repack at B=512 on:
        # - TP=16 BD4 RG (all ctx: -4.75%..-5.31% 64K, -3.19% 96K, -6.44% 128K, -210..-259KB IMEM)
        # - TP=8 D2 RG HBM (stacks w/ B=512 RG spill rescue: -70.40% 64K, -486.5KB IMEM)
        # - Shared* HBM private tails (-4.64% BD4 128K SH64, -13.23% SH128, -13.76% SH256,
        #   -2.58% D2 128K SH64, -160..-166KB IMEM; preserves keep_pg_smem 68K SH64 & 48K/56K D2 RG).
        _pps_rg = num_page_indices // max(max_num_seqs, 1)
        _w160_b512_pg1 = bool(
            max_num_tokens == 512
            and (
                (init_from_hoist and kv_pack_bd4)
                or (
                    bool(_ENABLE_W166_LC10_PG1_PT16)
                    and init_from_hoist
                    and kv_pack_dense2
                    and (_pps_rg < 64)
                )
                or (pg_hbm_buf is not None)
            )
        )
        _use_pg1_repack = (
            bool(_ENABLE_RG_PG1_REPACK)
            and _skip0_en
            and ((max_num_tokens <= 384) or _w160_b512_pg1)
            and (grp_sz in (2, 4))
        )
        # Wave-118 (dec-rpa-w118): Fast unrolled full-block DMA (hoisted pg_hbm_buf offset) +
        # tight (1, 8, 16, 32)-page short-tail buckets in _run_repacked_pg1 + expanded unconditional
        # _use_pg1_always across shared* (pps>160 D2 & BD4 B in {64, 128, 256, 384}) and grp_sz==2
        # ring4k with num_slots>=3 (BD4 pps>160 B>=128; D2 blk_pg<=16 or B>=128; preserves
        # p128 uniform 64K, RG_BD4_B64, & B=512).
        _use_pg1_w118 = (
            bool(_ENABLE_RG_PG1_FAST_W118)
            and _use_pg1_repack
            and (
                (not init_from_hoist)
                or (not kv_pack_bd4)
                or (max_num_tokens >= 128)
                or (bool(_ENABLE_W136_B64_PG1_LC) and (max_num_tokens == 64))
            )
        )
        _use_sh32_bf_pg1 = bool(
            _is_shared32_pg1_enabled()
            and (not init_from_hoist)
            and (not kv_pack_bd4)
            and kv_pack_dense2
            and (not cfg.shared_fp8_qkpv)
            and (not cfg.shared_fp8_pv_only)
            and (cfg.shared_group_size == 32)
            and (grp_sz == 2)
            and (blk_pg == 16)
            and (max_num_tokens <= 384)
        )
        _use_pg1_always = (
            _use_pg1_repack
            and (
                (
                    (not init_from_hoist)
                    and (
                        (kv_pack_dense2 and (grp_sz == 2) and (blk_pg == 16) and (max_num_tokens in (256, 384, 512)))
                        or (
                            _use_pg1_w118
                            and (
                                (
                                    kv_pack_bd4
                                    and ((_pps_rg >= 64) if bool(_ENABLE_W138_BD4_PG1) else (_pps_rg > 160))
                                    and (grp_sz == 2)
                                    and (blk_pg == 32)
                                    and (max_num_tokens in (64, 128, 256, 384, 512))
                                )
                                or (
                                    _use_sh32_bf_pg1
                                )
                                or (
                                    kv_pack_dense2
                                    and (grp_sz == 2)
                                    and (blk_pg == 16)
                                    and (
                                        ((_pps_rg > 160) and (max_num_tokens == 64))
                                        or (
                                            (
                                                _pps_rg >= 64
                                                if bool(_ENABLE_W135_PG1_DFMAX_64K)
                                                else _pps_rg > 160
                                            )
                                            and (max_num_tokens == 128)
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
                or (
                    _use_pg1_w118
                    and init_from_hoist
                    and ((not bool(_ENABLE_W166_LC10_PG1_PT16)) or (_pps_rg >= 40))
                    and (
                        (grp_sz == 2)
                        or (
                            bool(_ENABLE_W138_BD4_PG1)
                            and kv_pack_bd4
                            and (grp_sz == 4)
                            and (blk_pg >= 32)
                            and (max_num_tokens >= 384)
                        )
                    )
                    and (num_slots >= 3)
                    and (
                        (
                            kv_pack_bd4
                            and (
                                (_pps_rg > 160)
                                or (
                                    bool(_ENABLE_W135_PG1_DFMAX_64K)
                                    and (blk_pg >= 32)
                                    and (max_num_tokens >= 128)
                                )
                                or (
                                    bool(_ENABLE_W136_B64_PG1_LC)
                                    and (blk_pg >= 32)
                                    and (max_num_tokens == 64)
                                )
                                or (
                                    bool(_ENABLE_W138_BD4_PG1)
                                    and (grp_sz == 4)
                                    and (blk_pg >= 32)
                                    and (max_num_tokens >= 384)
                                )
                            )
                        )
                        or (
                            kv_pack_dense2
                            and (
                                (blk_pg <= 16)
                                or (max_num_tokens >= 128)
                                or (bool(_ENABLE_W136_B64_PG1_LC) and (max_num_tokens == 64))
                                or (bool(_ENABLE_W137_D2_PG1) and (max_num_tokens == 32))
                            )
                        )
                    )
                )
            )
        )

        def _build_one_grp(g_i, dead_acc):
            mx_pg = jnp.int32(0)
            mn_pg = jnp.int32(0x7FFFFFFF)
            mn_tok = jnp.int32(0x7FFFFFFF)
            any_non_q = jnp.bool_(not use_quest_rg)
            for sub in range(grp_sz):
                idx_g = grp_sz * g_i + sub
                seq = base_seq + idx_g
                _, act_raw, _, _, re_raw, tpg_raw, _ = seq_info(seq)
                e_pg_s, e_tok_s = _rg_eff_pg_tok(tpg_raw, re_raw)
                eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                eff_tok = jnp.where((idx_g < n_seqs) & act_raw, e_tok_s, jnp.int32(0))
                if use_quest_rg:
                    any_non_q = any_non_q | (
                        (idx_g < n_seqs) & act_raw & (tpg_raw > 0) & (tpg_raw <= cfg.quest_top_k)
                    )
                mx_pg = jnp.maximum(mx_pg, eff_pg)
                mn_pg = jnp.minimum(mn_pg, eff_pg)
                mn_tok = jnp.minimum(mn_tok, eff_tok)

            @pl.when(mx_pg > 0)
            def _emit_grp_blk():
                n_b = cdiv(mx_pg, blk_pg)
                blk_tok_full = blk_pg * page_size
                fl_base = jnp.where(any_non_q, jnp.int32(1 << 4), jnp.int32(0))
                @pl.loop(0, n_b)
                def _push_gb(b_i):
                    cur_idx = written_cnt_smem_ref[1]
                    written_cnt_smem_ref[1] = cur_idx + 1
                    off_m = meta_base_off + 2 * cur_idx
                    fl = fl_base | jnp.where(b_i == 0, jnp.int32(1 << 0), jnp.int32(0))
                    fl = fl | jnp.where(mn_tok >= (b_i + 1) * blk_tok_full, jnp.int32(1 << 1), jnp.int32(0))
                    if short_pg > 0:
                        rem_pg = mx_pg - b_i * blk_pg
                        fl = fl | jnp.where(rem_pg <= short_pg, jnp.int32(1 << 2), jnp.int32(0))
                        if mid_pg > 0:
                            fl = fl | jnp.where((rem_pg > short_pg) & (rem_pg <= mid_pg), jnp.int32(1 << 3), jnp.int32(0))
                    written_cnt_smem_ref[off_m + 0] = (g_i << 16) | b_i
                    written_cnt_smem_ref[off_m + 1] = fl
            if _skip0_en:
                n_b_chk = cdiv(mx_pg, blk_pg)
                return dead_acc | ((mx_pg > 0) & (mn_pg <= (n_b_chk - 1) * blk_pg))
            return dead_acc

        # Wave-124 (dec-rpa-w124): When _use_pg1_repack is active with _use_pg1_always=False
        # (e.g. g=4 ring4k), scan only kv_lens/cu_q_lens to determine _batch_has_dead and defer
        # _build_one_grp SMEM emission into _pipe_uniform so heterogeneous batches skip wasted
        # group metadata writes and run _run_repacked_pg1 with _pg1_lean_sh=True (STRICT 0-ULP).
        _fast_dead_scan = bool(
            _ENABLE_W124_PG1_TAIL_PIPE and (not _use_pg1_always) and _use_pg1_repack
        )
        _w166_pad70_scan = bool(
            bool(_ENABLE_W166_LC10_PG1_PT16)
            and _fast_dead_scan
            and init_from_hoist
            and (blk_pg >= 32)
            and (_pps_rg < 40)
        )
        _w166_act70_scan = bool(
            bool(_ENABLE_W166_LC10_PG1_PT16)
            and _fast_dead_scan
            and init_from_hoist
            and (_pps_rg < 64)
            and (blk_pg < 32)
        )
        if _use_pg1_always:
            _batch_has_dead = jnp.bool_(True)
            total_grp_steps = jnp.int32(0)
        elif _w166_pad70_scan or _w166_act70_scan:
            _dead_meta_lean_w166 = (
                (eff_sw is None)
                and (duo_sink_tok == 0)
                and (probe != "dense_kv")
                and (not use_quest_rg)
                and (swa_compact_w_pg is None)
                and (dq == 1)
            )

            def _scan_dead_w166():
                def _step_w166(g_i, acc):
                    dead_acc, tot_act, tot_grp = acc
                    mx_pg = jnp.int32(0)
                    mn_pg = jnp.int32(0x7FFFFFFF)
                    sum_pg = jnp.int32(0)
                    for sub in range(grp_sz):
                        idx_g = grp_sz * g_i + sub
                        seq = base_seq + idx_g
                        if _dead_meta_lean_w166 and (not _use_ful_hoist):
                            seq_c = jnp.minimum(seq, base_seq + n_seqs - 1)
                            q_len = cu_q_lens_ref[seq_c + 1] - cu_q_lens_ref[seq_c]
                            kvl_r = kv_lens_ref[seq_c]
                            act_raw = (q_len > 0) & (kvl_r > 0)
                            e_pg_s = _pow2_cdiv(jnp.maximum(kvl_r - 1, 0), page_size)
                        else:
                            _, act_raw, _, _, re_raw, tpg_raw, _ = seq_info(seq)
                            e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                        eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                        mx_pg = jnp.maximum(mx_pg, eff_pg)
                        mn_pg = jnp.minimum(mn_pg, eff_pg)
                        sum_pg = sum_pg + eff_pg
                    n_b_chk = cdiv(mx_pg, blk_pg)
                    d_nxt = dead_acc | ((mx_pg > 0) & (mn_pg <= (n_b_chk - 1) * blk_pg))
                    grp_w = (n_b_chk * blk_pg * grp_sz) if _w166_pad70_scan else (mx_pg * grp_sz)
                    return d_nxt, tot_act + sum_pg, tot_grp + grp_w

                d_f, a_f, g_f = lax.fori_loop(
                    0, n_grp, _step_w166, (jnp.bool_(False), jnp.int32(0), jnp.int32(0))
                )
                if _w166_pad70_scan:
                    return (a_f * 10) < (g_f * 7)
                return d_f & ((a_f * 10) < (g_f * 7))

            if _can_cache_rg_sched:
                _batch_has_dead = lax.cond(
                    (ful_hoist_smem[1] & jnp.int32(1)) != 0,
                    lambda _: (ful_hoist_smem[1] & jnp.int32(2)) != 0,
                    lambda _: _scan_dead_w166(),
                    None,
                )
            else:
                _batch_has_dead = _scan_dead_w166()
            total_grp_steps = jnp.int32(0)
        elif _fast_dead_scan:
            _dead_meta_lean = (
                (eff_sw is None)
                and (duo_sink_tok == 0)
                and (probe != "dense_kv")
                and (not use_quest_rg)
                and (swa_compact_w_pg is None)
                and (dq == 1)
            )

            def _check_dead_only(g_i, dead_acc):
                mx_pg = jnp.int32(0)
                mn_pg = jnp.int32(0x7FFFFFFF)
                for sub in range(grp_sz):
                    idx_g = grp_sz * g_i + sub
                    seq = base_seq + idx_g
                    if _dead_meta_lean and (not _use_ful_hoist):
                        seq_c = jnp.minimum(seq, base_seq + n_seqs - 1)
                        q_len = cu_q_lens_ref[seq_c + 1] - cu_q_lens_ref[seq_c]
                        kvl_r = kv_lens_ref[seq_c]
                        act_raw = (q_len > 0) & (kvl_r > 0)
                        tpg_raw = _pow2_cdiv(jnp.maximum(kvl_r - 1, 0), page_size)
                        e_pg_s = (
                            tpg_raw
                            if init_from_hoist
                            else jnp.where(
                                tpg_raw > shared_pgs, tpg_raw - shared_pgs, jnp.int32(0)
                            )
                        )
                    else:
                        _, act_raw, _, _, re_raw, tpg_raw, _ = seq_info(seq)
                        e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                    eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                    mx_pg = jnp.maximum(mx_pg, eff_pg)
                    mn_pg = jnp.minimum(mn_pg, eff_pg)
                n_b_chk = cdiv(mx_pg, blk_pg)
                return dead_acc | ((mx_pg > 0) & (mn_pg <= (n_b_chk - 1) * blk_pg))

            if _can_cache_rg_sched:
                _batch_has_dead = lax.cond(
                    (ful_hoist_smem[1] & jnp.int32(1)) != 0,
                    lambda _: (ful_hoist_smem[1] & jnp.int32(2)) != 0,
                    lambda _: lax.fori_loop(0, n_grp, _check_dead_only, jnp.bool_(False)),
                    None,
                )
            else:
                _batch_has_dead = lax.fori_loop(0, n_grp, _check_dead_only, jnp.bool_(False))
            total_grp_steps = jnp.int32(0)
        else:
            if _can_cache_rg_sched:
                def _build_rg_init():
                    written_cnt_smem_ref[1] = 0
                    d_b = lax.fori_loop(0, n_grp, _build_one_grp, jnp.bool_(False))
                    if _use_pg1_repack:
                        @pl.when(~d_b)
                        def _cache_u_rg_init():
                            ful_hoist_smem[1] = jnp.int32(1)
                    else:
                        ful_hoist_smem[1] = jnp.int32(1) | jnp.where(
                            d_b, jnp.int32(2), jnp.int32(0)
                        )
                    return d_b

                _batch_has_dead = lax.cond(
                    (ful_hoist_smem[1] & jnp.int32(1)) != 0,
                    lambda _: (ful_hoist_smem[1] & jnp.int32(2)) != 0,
                    lambda _: _build_rg_init(),
                    None,
                )
            else:
                _batch_has_dead = lax.fori_loop(0, n_grp, _build_one_grp, jnp.bool_(False))
            total_grp_steps = written_cnt_smem_ref[1]

        _rg_meta_lean = (
            (eff_sw is None)
            and (duo_sink_tok == 0)
            and (probe != "dense_kv")
            and (not use_quest_rg)
            and (swa_compact_w_pg is None)
        )

        def _grp_window(g_v):
            if _ENABLE_W123_DMA_BD4_LEAN and _rg_meta_lean and (not _use_ful_hoist):
                pb0_g = _pow2_cdiv(cu_kv_lens_ref[base_seq + grp_sz * g_v], page_size)
                last_g = jnp.minimum(base_seq + grp_sz * g_v + grp_sz - 1, base_seq + n_seqs - 1)
                pb_lg = _pow2_cdiv(cu_kv_lens_ref[last_g], page_size)
                tpg_lg = _pow2_cdiv(jnp.maximum(kv_lens_ref[last_g] - dq, 0), page_size)
                return pb0_g, jnp.clip(pb_lg + tpg_lg - pb0_g, 1, pg_stride)
            _, _, _, _, _, _, pb0_g = seq_info(base_seq + grp_sz * g_v)
            last_g = jnp.minimum(base_seq + grp_sz * g_v + grp_sz - 1, base_seq + n_seqs - 1)
            _, _, _, _, _, tpg_lg, pb_lg = seq_info(last_g)
            return pb0_g, jnp.clip(pb_lg + tpg_lg - pb0_g, 1, pg_stride)

        def _start_grp_dmas(g_idx, b_idx, slot, fl_val, st_idx=None, *, _sd_mode: bool = False):
            sem = bkv_sems.at[slot]
            n_phys_pages = kv_cache_hbm_ref.shape[0]
            if pg_hbm_buf is not None:
                need_pg_grp = (fl_val & jnp.int32(1 << 4)) != 0
                if use_quest_rg:
                    dst_off, pg_off_al = lax.cond(
                        need_pg_grp,
                        lambda _: _ensure_pg_window(g_idx & 1, g_idx, *_grp_window(g_idx)),
                        lambda _: (jnp.int32(0), jnp.int32(0)),
                        None,
                    )

                    def _read_pg(idx_g):
                        if interpret_mode:
                            return lax.cond(
                                need_pg_grp,
                                lambda _: pg_hbm_buf[dst_off + jnp.clip(idx_g - pg_off_al, 0, pg_stride - 1)],
                                lambda _: jnp.int32(0),
                                None,
                            )
                        return jnp.where(
                            need_pg_grp,
                            pg_hbm_buf[dst_off + jnp.clip(idx_g - pg_off_al, 0, pg_stride - 1)],
                            jnp.int32(0),
                        )
                else:
                    pb0_g, span_g = _grp_window(g_idx)
                    dst_off, pg_off_al = _ensure_pg_window(g_idx & 1, g_idx, pb0_g, span_g)

                    def _read_pg(idx_g):
                        return pg_hbm_buf[dst_off + jnp.clip(idx_g - pg_off_al, 0, pg_stride - 1)]
            else:
                def _read_pg(idx_g):
                    return page_indices_ref[idx_g]

            def _issue_dmas(w_pg: int):
                if _sd_mode:
                    @pl.loop(0, grp_sz)
                    def _dma_sub_lp(sub):
                        idx_g = grp_sz * g_idx + sub
                        seq = base_seq + idx_g
                        _, act_raw, _, _, re_raw, tpg_raw, pb = seq_info(seq)
                        e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                        eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                        cur_pg = jnp.clip(eff_pg - b_idx * blk_pg, 0, w_pg)

                        @pl.when(cur_pg > 0)
                        def _do_sub_dma():
                            pb_blk = jnp.clip(
                                pb + shared_pgs + b_idx * blk_pg, 0, num_page_indices - 1
                            )
                            pg0 = jnp.clip(_read_pg(pb_blk), 0, n_phys_pages - 1)
                            for p_i in range(w_pg):
                                pg_idx = jnp.clip(pb_blk + p_i, 0, num_page_indices - 1)
                                pg = jnp.where(
                                    p_i < cur_pg,
                                    jnp.clip(_read_pg(pg_idx), 0, n_phys_pages - 1),
                                    pg0,
                                )
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_vmem_ref.at[slot, pl.ds(sub * w_pg + p_i, 1)],
                                    sem,
                                ).start()
                    return
                if (
                    _ENABLE_W123_DMA_BD4_LEAN
                    and _rg_meta_lean
                    and (_pps_rg > 32)
                    and (w_pg == blk_pg)
                    and (
                        (pg_hbm_buf is not None and pg_stride >= w_pg)
                        or (pg_hbm_buf is None and num_page_indices >= w_pg)
                    )
                ):
                    is_full_g = (fl_val & jnp.int32(1 << 1)) != 0
                    blk_off_g = b_idx * blk_pg
                    bkv_sl_g = bkv_vmem_ref.at[slot]

                    @pl.when(is_full_g)
                    def _grp_dma_full():
                        for sub in range(grp_sz):
                            seq_f = base_seq + grp_sz * g_idx + sub
                            pb_f = (
                                ful_hoist_smem[2 + 4 * jnp.clip(seq_f, 0, jnp.maximum(n_active - 1, 0))]
                                if _use_ful_hoist
                                else _pow2_cdiv(cu_kv_lens_ref[seq_f], page_size)
                            )
                            pb_blk_f = jnp.clip(
                                pb_f + shared_pgs + blk_off_g, 0, num_page_indices - 1
                            )
                            if pg_hbm_buf is not None:
                                rb_f = dst_off + jnp.clip(
                                    pb_blk_f - pg_off_al, 0, pg_stride - w_pg
                                )
                                for p_i in range(w_pg):
                                    pg = pg_hbm_buf[rb_f + p_i]
                                    pltpu.make_async_copy(
                                        kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                        bkv_sl_g.at[pl.ds(sub * w_pg + p_i, 1)],
                                        sem,
                                    ).start()
                            else:
                                pb_c_f = jnp.clip(pb_blk_f, 0, num_page_indices - w_pg)
                                for p_i in range(w_pg):
                                    pg = page_indices_ref[pb_c_f + p_i]
                                    pltpu.make_async_copy(
                                        kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                        bkv_sl_g.at[pl.ds(sub * w_pg + p_i, 1)],
                                        sem,
                                    ).start()

                    @pl.when(~is_full_g)
                    def _grp_dma_part_lp():
                        safe_pg_p = jnp.int32(0)
                        sub_info_p = []
                        for sub in range(grp_sz):
                            idx_g = grp_sz * g_idx + sub
                            seq = base_seq + idx_g
                            _, act_raw, _, _, re_raw, tpg_raw, pb = seq_info(seq)
                            e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                            eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                            cur_pg = jnp.clip(eff_pg - blk_off_g, 0, w_pg)
                            pb_blk = jnp.where(
                                cur_pg > 0,
                                jnp.clip(pb + shared_pgs + blk_off_g, 0, num_page_indices - 1),
                                jnp.int32(0),
                            )
                            pg0 = jnp.clip(_read_pg(pb_blk), 0, n_phys_pages - 1)
                            safe_pg_p = jnp.where(cur_pg > 0, pg0, safe_pg_p)
                            sub_info_p.append((cur_pg, pb_blk, pg0))
                        for sub, (cur_pg, pb_blk, pg0) in enumerate(sub_info_p):
                            sub_fallback = jnp.where(cur_pg > 0, pg0, safe_pg_p)

                            @pl.loop(0, w_pg)
                            def _gp_lp(p_i):
                                pg_idx = jnp.clip(pb_blk + p_i, 0, num_page_indices - 1)
                                pg = jnp.where(p_i < cur_pg, _read_pg(pg_idx), sub_fallback)
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_sl_g.at[pl.ds(sub * w_pg + p_i, 1)],
                                    sem,
                                ).start()

                    return
                safe_pg = jnp.int32(0)
                sub_info = []
                for sub in range(grp_sz):
                    idx_g = grp_sz * g_idx + sub
                    seq = base_seq + idx_g
                    _, act_raw, _, _, re_raw, tpg_raw, pb = seq_info(seq)
                    e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                    eff_pg = jnp.where((idx_g < n_seqs) & act_raw, e_pg_s, jnp.int32(0))
                    cur_pg = jnp.clip(eff_pg - b_idx * blk_pg, 0, w_pg)
                    pb_blk = jnp.where(
                        cur_pg > 0,
                        jnp.clip(pb + shared_pgs + b_idx * blk_pg, 0, num_page_indices - 1),
                        jnp.int32(0),
                    )
                    q_off_base = quest_smem_base + (seq * cfg.quest_top_k + b_idx * blk_pg) * q_sub_mult
                    if use_quest_rg:
                        q_raw0 = written_cnt_smem_ref[
                            jnp.clip(q_off_base, 0, written_cnt_smem_ref.shape[0] - 1)
                        ]
                        q_pg0 = (
                            lax.shift_right_logical(q_raw0, jnp.int32(2))
                            if use_quest_sub
                            else q_raw0
                        )
                        pg0 = jnp.clip(
                            jnp.where(
                                tpg_raw > cfg.quest_top_k,
                                q_pg0,
                                _read_pg(pb_blk),
                            ),
                            0,
                            n_phys_pages - 1,
                        )
                    else:
                        pg0 = jnp.clip(_read_pg(pb_blk), 0, n_phys_pages - 1)
                    safe_pg = jnp.where(cur_pg > 0, pg0, safe_pg)
                    sub_info.append((cur_pg, pb_blk, pg0, tpg_raw, q_off_base))
                if use_quest_rg and use_quest_sub:
                    sub_rows = kv_cache_hbm_ref.shape[1] // 4
                    for sub, (cur_pg, pb_blk, pg0, tpg_raw_s, q_off_base_s) in enumerate(sub_info):
                        sub_fallback = jnp.where(cur_pg > 0, pg0, safe_pg)

                        @pl.loop(0, w_pg)
                        def _dma_rg_qsub(p_i):
                            def _do_sub(_):
                                for s_i in range(4):
                                    packed_id = written_cnt_smem_ref[
                                        jnp.clip(
                                            q_off_base_s + p_i * 4 + s_i,
                                            0,
                                            written_cnt_smem_ref.shape[0] - 1,
                                        )
                                    ]
                                    src_pg = jnp.clip(
                                        lax.shift_right_logical(packed_id, jnp.int32(2)),
                                        0,
                                        n_phys_pages - 1,
                                    )
                                    src_sub = packed_id & jnp.int32(3)
                                    pltpu.make_async_copy(
                                        kv_cache_hbm_ref.at[src_pg, pl.ds(src_sub * sub_rows, sub_rows)],
                                        bkv_vmem_ref.at[slot, sub * w_pg + p_i, pl.ds(s_i * sub_rows, sub_rows)],
                                        sem,
                                    ).start()

                            def _do_full(_):
                                pg_idx = jnp.clip(pb_blk + p_i, 0, num_page_indices - 1)
                                pg = jnp.where(
                                    p_i < cur_pg,
                                    jnp.clip(_read_pg(pg_idx), 0, n_phys_pages - 1),
                                    sub_fallback,
                                )
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_vmem_ref.at[slot, pl.ds(sub * w_pg + p_i, 1)],
                                    sem,
                                ).start()

                            lax.cond((tpg_raw_s > cfg.quest_top_k) & (p_i < cur_pg), _do_sub, _do_full, None)
                else:
                    for sub, (cur_pg, pb_blk, pg0, tpg_raw_s, q_off_base_s) in enumerate(sub_info):
                        sub_fallback = jnp.where(cur_pg > 0, pg0, safe_pg)
                        for p_i in range(w_pg):
                            pg_idx = jnp.clip(pb_blk + p_i, 0, num_page_indices - 1)
                            if use_quest_rg:
                                raw_pg = jnp.where(
                                    tpg_raw_s > cfg.quest_top_k,
                                    written_cnt_smem_ref[jnp.clip(q_off_base_s + p_i, 0, written_cnt_smem_ref.shape[0] - 1)],
                                    _read_pg(pg_idx),
                                )
                            else:
                                raw_pg = _read_pg(pg_idx)
                            pg = jnp.where(
                                p_i < cur_pg,
                                (
                                    raw_pg
                                    if (_ENABLE_W123_DMA_BD4_LEAN and (not use_quest_rg))
                                    else jnp.clip(raw_pg, 0, n_phys_pages - 1)
                                ),
                                sub_fallback,
                            )
                            pltpu.make_async_copy(
                                kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                bkv_vmem_ref.at[slot, pl.ds(sub * w_pg + p_i, 1)],
                                sem,
                            ).start()

            if short_pg > 0 and mid_pg > 0:
                is_s = (fl_val & jnp.int32(1 << 2)) != 0
                is_m = (fl_val & jnp.int32(1 << 3)) != 0
                @pl.when(is_s)
                def _():
                    _issue_dmas(short_pg)
                @pl.when(is_m)
                def _():
                    _issue_dmas(mid_pg)
                @pl.when(~(is_s | is_m))
                def _():
                    _issue_dmas(blk_pg)
            elif short_pg > 0:
                is_s = (fl_val & jnp.int32(1 << 2)) != 0
                @pl.when(is_s)
                def _():
                    _issue_dmas(short_pg)
                @pl.when(~is_s)
                def _():
                    _issue_dmas(blk_pg)
            else:
                _issue_dmas(blk_pg)
            if pg_hbm_buf is not None and st_idx is not None:
                nxt_st = st_idx + 1

                _tot_g_pf = written_cnt_smem_ref[1] if _fast_dead_scan else total_grp_steps

                @pl.when(nxt_st < _tot_g_pf)
                def _pf_grp_pg():
                    g_nxt = written_cnt_smem_ref[meta_base_off + 2 * nxt_st] >> 16
                    fl_nxt = written_cnt_smem_ref[meta_base_off + 2 * nxt_st + 1]
                    need_pf_g = (g_nxt != g_idx) & (
                        ((fl_nxt & jnp.int32(1 << 4)) != 0) if use_quest_rg else jnp.bool_(True)
                    )

                    @pl.when(need_pf_g)
                    def _pf_nxt_g():
                        pb0_gn, span_gn = _grp_window(g_nxt)
                        _prefetch_pg_window(g_nxt & 1, pb0_gn, span_gn)

        if init_from_hoist:
            precompute_hoisted_new_kv()
            @pl.loop(0, n_seqs)
            def _handle_rg_trivial(seq):
                q_r, act, kvl, _, _, tpg_raw, _ = seq_info(seq)
                @pl.when(act & (tpg_raw <= 0))
                def _():
                    enqueue_kv_write(seq, q_r, act, kvl)
                    _, l0, a0 = init_new_token_state(q_vmem_ref[q_r], q_r)
                    o_vmem_ref[q_r] = finalize_out(l0, a0)
                @pl.when(~act)
                def _():
                    o_vmem_ref[q_r] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)
        l0_g = jnp.full((grp_sz * q_grp_out_rows, 128), 1.0 / 128.0, jnp.float32)
        _rg_qsc = bool(init_from_hoist and (kv_pack_dense2 or kv_pack_bd4))
        # Keep (m, l, a, q_g) in registers across contiguous blocks of group g_i when
        # init_from_hoist=True so state_vmem_ref[0..2] needs zero per-block VMEM RMW and
        # Q scaling / BD4 packing runs once per group instead of once per KV block.
        _use_reg_carry = bool(init_from_hoist)

        def _make_exec_grp_ring(_sd_mode: bool):
          def _exec_grp_ring(st_i, sl, fut_sl, carry=None):
            fut_st = st_i + ahead_rg
            _tot_g_ex = written_cnt_smem_ref[1] if _fast_dead_scan else total_grp_steps

            @pl.when(fut_st < _tot_g_ex)
            def _pf_grp():
                fom = meta_base_off + 2 * fut_st
                fgb = written_cnt_smem_ref[fom + 0]
                _start_grp_dmas(
                    fgb >> 16,
                    fgb & jnp.int32(0xFFFF),
                    fut_sl,
                    written_cnt_smem_ref[fom + 1],
                    st_idx=fut_st,
                    _sd_mode=_sd_mode,
                )

            om = meta_base_off + 2 * st_i
            gb = written_cnt_smem_ref[om + 0]
            g_i = gb >> 16
            b_i = gb & jnp.int32(0xFFFF)
            fl_val = written_cnt_smem_ref[om + 1]
            is_first = (fl_val & jnp.int32(1 << 0)) != 0

            def _prep_q_first(q_raw_f):
                q_sc = (
                    (q_raw_f.astype(jnp.float32) * jnp.float32(exp2_scale)).astype(jnp.bfloat16)
                    if _rg_qsc
                    else q_raw_f
                )
                if kv_pack_bd4:
                    return _to_bd4_q(q_sc.reshape(grp_sz * q_head_rows, 128)).reshape(grp_sz, 16, 128)
                return q_sc

            def _load_init_sv_first():
                s0_f = init_sv_vmem_ref[0, pl.ds(grp_sz * g_i, grp_sz)].reshape(grp_sz * q_grp_out_rows, 128)
                if _rg_qsc:
                    s0_f = s0_f * jnp.float32(exp2_scale)
                a0_f = init_sv_vmem_ref[1, pl.ds(grp_sz * g_i, grp_sz)].reshape(grp_sz * q_grp_out_rows, 128)
                return s0_f, a0_f

            if _use_reg_carry:
                def _on_first_rc(_):
                    q_f = _prep_q_first(q_vmem_ref[pl.ds(base_q_row + grp_sz * g_i, grp_sz)])
                    s0_f, a0_f = _load_init_sv_first()
                    return s0_f, l0_g, a0_f, q_f

                m_in_c, l_in_c, a_in_c, q_in_c = lax.cond(
                    is_first, _on_first_rc, lambda _: carry, None
                )

            def _run_blk(w_pg: int, *, mask_bounds: bool = True):
                blk_tok = w_pg * page_size
                half_w = blk_tok // 2
                if mask_bounds:
                    col_sub_e = (
                        _bd4_c_even_iota(0, half_w, q_grp_out_rows)
                        if kv_pack_bd4
                        else (2 * lax.broadcasted_iota(jnp.int32, (q_grp_out_rows, half_w), 1))
                    )
                    col_sub_o = col_sub_e + 1
                if _sd_mode and mask_bounds:
                    r_sub = q_grp_out_rows
                    st_base = (
                        jnp.int32(0)
                        if init_from_hoist
                        else jnp.int32(grp_sz * g_i * r_sub)
                    )
                    lanes_g = (
                        pl.ds(0, grp_sz * r_sub)
                        if init_from_hoist
                        else pl.ds(grp_sz * g_i * r_sub, grp_sz * r_sub)
                    )
                    if _use_reg_carry:
                        state_vmem_ref[0, lanes_g, :] = m_in_c
                        state_vmem_ref[1, lanes_g, :] = l_in_c
                        state_vmem_ref[2, lanes_g, :] = a_in_c
                    elif init_from_hoist:
                        @pl.when(is_first)
                        def _init_rg_sd():
                            s_new_g, acc0_g = _load_init_sv_first()
                            state_vmem_ref[0, lanes_g, :] = s_new_g
                            state_vmem_ref[1, lanes_g, :] = l0_g
                            state_vmem_ref[2, lanes_g, :] = acc0_g

                    @pl.loop(0, grp_sz)
                    def _wait_sd_lp(sub):
                        idx_g = grp_sz * g_i + sub
                        seq = base_seq + idx_g
                        _, act_raw, _, _, re_raw, tpg_raw, _ = seq_info(seq)
                        act = (
                            ((idx_g < n_seqs) & act_raw & (tpg_raw > 0))
                            if init_from_hoist
                            else ((idx_g < n_seqs) & act_raw & (tpg_raw > shared_pgs))
                        )
                        e_pg_s, _ = _rg_eff_pg_tok(tpg_raw, re_raw)
                        eff_pg = jnp.where(act, e_pg_s, jnp.int32(0))
                        cur_pg = jnp.clip(eff_pg - b_i * blk_pg, 0, w_pg)

                        @pl.when(cur_pg > 0)
                        def _wait_sub_sd():
                            dst_s = bkv_vmem_ref.at[sl, pl.ds(sub * w_pg, w_pg)]
                            pltpu.make_async_copy(dst_s, dst_s, bkv_sems.at[sl]).wait()

                    @pl.loop(0, grp_sz)
                    def _skip0_sub_lp(sub):
                        idx_g = grp_sz * g_i + sub
                        seq = base_seq + idx_g
                        q_r, act_raw, kvl, _, re_raw, tpg_raw, _ = seq_info(seq)
                        act = (
                            ((idx_g < n_seqs) & act_raw & (tpg_raw > 0))
                            if init_from_hoist
                            else ((idx_g < n_seqs) & act_raw & (tpg_raw > shared_pgs))
                        )
                        e_pg_s, e_re_s = _rg_eff_pg_tok(tpg_raw, re_raw)
                        eff_pg = jnp.where(act, e_pg_s, jnp.int32(0))
                        eff_re = jnp.where(act, e_re_s, jnp.int32(0))
                        loc_end = jnp.clip(eff_re - b_i * (blk_pg * page_size), 0, blk_tok)
                        cur_pg = jnp.clip(eff_pg - b_i * blk_pg, 0, w_pg)

                        @pl.when(cur_pg > 0)
                        def _do_active_sub():
                            if not cfg.no_tail_san:
                                @pl.when(loc_end < blk_tok)
                                def _san_tail_sd():
                                    pbs = sub * w_pg
                                    lp = cur_pg - 1
                                    _sanitize_page_u32(
                                        sl,
                                        pbs + lp,
                                        0,
                                        jnp.clip(loc_end - lp * page_size, 0, page_size),
                                    )
                                    @pl.when(cur_pg < w_pg)
                                    def _zp_sd():
                                        _zero_pages_u32(sl, pbs + cur_pg, pbs + w_pg)

                            q_raw_s = q_vmem_ref[base_q_row + idx_g]
                            q_sc_s = (
                                (q_raw_s.astype(jnp.float32) * jnp.float32(exp2_scale)).astype(
                                    jnp.bfloat16
                                )
                                if _rg_qsc
                                else q_raw_s
                            )
                            q_s = _to_bd4_q(q_sc_s) if kv_pack_bd4 else q_sc_s
                            st_sub = pl.ds(pl.multiple_of(st_base + sub * r_sub, 8), r_sub)
                            m_prev_s = state_vmem_ref[0, st_sub, :]
                            if kv_pack_bd4:
                                k0_s, k1_s = _load_bkv_bd4_pair_parts(
                                    bkv_vmem_ref,
                                    sl,
                                    sub * blk_tok,
                                    blk_tok,
                                    kind="k",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                se_s, so_s = _bd4_logits_split(
                                    q_s, jnp.concatenate([k0_s, k1_s], axis=0), 1, half_w
                                )
                                se_s = jnp.where(col_sub_e < loc_end, se_s, _MASK_LOGIT)
                                so_s = jnp.where(col_sub_o < loc_end, so_s, _MASK_LOGIT)
                                m_s, al_s, pe_s, po_s, l_s = _bd4_softmax_reduce(
                                    se_s,
                                    so_s,
                                    m_prev_s,
                                    exp2_scale,
                                    half_w,
                                    r_sub,
                                    use_page_reduce=True,
                                    pre_scaled_q=_rg_qsc,
                                    cast_bf16=cast_pv_bf16,
                                )
                                v0_s, v1_s = _load_bkv_bd4_pair_parts(
                                    bkv_vmem_ref,
                                    sl,
                                    sub * blk_tok,
                                    blk_tok,
                                    kind="v",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                p_bd_s = jnp.concatenate([pe_s, po_s], axis=0)
                                if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                                    p_bd_s = p_bd_s.astype(jnp.bfloat16)
                                o_bd_s = jnp.matmul(
                                    p_bd_s,
                                    jnp.concatenate([v0_s, v1_s], axis=0),
                                    preferred_element_type=jnp.float32,
                                )
                                pv_s = o_bd_s[:8] + _roll_lanes_fast(
                                    o_bd_s[8:], 64, interpret_mode=interpret_mode
                                )
                            else:
                                k_e_s, k_o_s = _load_bkv_fp8_split(
                                    bkv_vmem_ref,
                                    sl,
                                    sub * blk_tok,
                                    blk_tok,
                                    kind="k",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                se_s = jnp.matmul(q_s, k_e_s.T, preferred_element_type=jnp.float32)
                                so_s = jnp.matmul(q_s, k_o_s.T, preferred_element_type=jnp.float32)
                                se_s = jnp.where(col_sub_e < loc_end, se_s, _MASK_LOGIT)
                                so_s = jnp.where(col_sub_o < loc_end, so_s, _MASK_LOGIT)
                                m_s, al_s, pe_s, po_s, l_s = _bd4_softmax_reduce(
                                    se_s,
                                    so_s,
                                    m_prev_s,
                                    exp2_scale,
                                    half_w,
                                    r_sub,
                                    use_page_reduce=True,
                                    pre_scaled_q=_rg_qsc,
                                    cast_bf16=cast_pv_bf16,
                                )
                                v_e_s, v_o_s = _load_bkv_fp8_split(
                                    bkv_vmem_ref,
                                    sl,
                                    sub * blk_tok,
                                    blk_tok,
                                    kind="v",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                pe_d = (
                                    pe_s.astype(jnp.bfloat16)
                                    if (cast_pv_bf16 and pe_s.dtype != jnp.bfloat16)
                                    else pe_s
                                )
                                po_d = (
                                    po_s.astype(jnp.bfloat16)
                                    if (cast_pv_bf16 and po_s.dtype != jnp.bfloat16)
                                    else po_s
                                )
                                pv_s = jnp.matmul(
                                    pe_d, v_e_s, preferred_element_type=jnp.float32
                                ) + jnp.matmul(po_d, v_o_s, preferred_element_type=jnp.float32)
                            if v_scale is not None and v_scale_val != 1.0:
                                pv_s = pv_s * v_scale_val
                            l_new_s = state_vmem_ref[1, st_sub, :] * al_s + l_s
                            a_new_s = state_vmem_ref[2, st_sub, :] * al_s + pv_s
                            state_vmem_ref[0, st_sub, :] = m_s
                            state_vmem_ref[1, st_sub, :] = l_new_s
                            state_vmem_ref[2, st_sub, :] = a_new_s

                            sub_last = act & (b_i + 1 == cdiv(eff_pg, blk_pg))

                            @pl.when(sub_last)
                            def _fin_sd():
                                o_vmem_ref[q_r] = finalize_out(l_new_s, a_new_s)
                                enqueue_kv_write(
                                    seq,
                                    q_r,
                                    jnp.bool_(True),
                                    kvl,
                                    sl,
                                    loc_end - 1,
                                    slot_pg_off=sub * w_pg,
                                    slot_pg_cap=w_pg,
                                )

                    if _use_reg_carry:
                        return (
                            state_vmem_ref[0, lanes_g, :],
                            state_vmem_ref[1, lanes_g, :],
                            state_vmem_ref[2, lanes_g, :],
                        )
                    return None
                dst = bkv_vmem_ref.at[sl, pl.ds(0, grp_sz * w_pg)]
                pltpu.make_async_copy(dst, dst, bkv_sems.at[sl]).wait()

                le_list, qr_list, kvl_list, sq_list, sub_last_list = [], [], [], [], []
                for sub in range(grp_sz):
                    idx_g = grp_sz * g_i + sub
                    seq = base_seq + idx_g
                    q_r, act_raw, kvl, _, re_raw, tpg_raw, _ = seq_info(seq)
                    act = (
                        ((idx_g < n_seqs) & act_raw & (tpg_raw > 0))
                        if init_from_hoist
                        else ((idx_g < n_seqs) & act_raw & (tpg_raw > shared_pgs))
                    )
                    e_pg_s, e_re_s = _rg_eff_pg_tok(tpg_raw, re_raw)
                    eff_pg = jnp.where(act, e_pg_s, jnp.int32(0))
                    eff_re = jnp.where(act, e_re_s, jnp.int32(0))
                    loc_end = jnp.clip(eff_re - b_i * (blk_pg * page_size), 0, blk_tok)
                    cur_pg = jnp.clip(eff_pg - b_i * blk_pg, 0, w_pg)
                    sub_last_list.append(act & (b_i + 1 == cdiv(eff_pg, blk_pg)))
                    le_list.append(loc_end)
                    qr_list.append(q_r)
                    kvl_list.append(kvl)
                    sq_list.append(seq)

                    if mask_bounds and not cfg.no_tail_san:
                        @pl.when(loc_end < blk_tok)
                        def _san_tail_sub(le=loc_end, cp=cur_pg, sb=sub, wp=w_pg):
                            pbs = sb * wp
                            @pl.when(cp > 0)
                            def _sp():
                                lp = cp - 1
                                _sanitize_page_u32(sl, pbs + lp, 0, jnp.clip(le - lp * page_size, 0, page_size))
                            @pl.when(cp < wp)
                            def _zp():
                                _zero_pages_u32(sl, pbs + cp, pbs + wp)

                lanes_g = (
                    pl.ds(0, grp_sz * q_grp_out_rows)
                    if init_from_hoist
                    else pl.ds(grp_sz * g_i * q_grp_out_rows, grp_sz * q_grp_out_rows)
                )
                if _use_reg_carry:
                    q_g = q_in_c
                    m_prev_g = m_in_c
                else:
                    q_g = _prep_q_first(q_vmem_ref[pl.ds(base_q_row + grp_sz * g_i, grp_sz)])
                    if init_from_hoist:
                        @pl.when(is_first)
                        def _init_rg():
                            s_new_g, acc0_g = _load_init_sv_first()
                            state_vmem_ref[0, lanes_g, :] = s_new_g
                            state_vmem_ref[1, lanes_g, :] = l0_g
                            state_vmem_ref[2, lanes_g, :] = acc0_g
                    m_prev_g = state_vmem_ref[0, lanes_g, :]
                if (
                    kv_pack_bd4
                    and init_from_hoist
                    and _is_lc_32k
                    and (grp_sz >= 2)
                    and (blk_pg >= 32)
                ):
                    # Wave-103 (dec-rpa-w103): On TP=16 BD4 non-shared ring4k LC with blk_pg>=32
                    # (c16k, e.g. 256K B=256), pipeline 1 sequence at a time
                    # (K_s+QK_s || V_{s-1}+PV_{s-1} || SM_s) with a single _roll_lanes_fast to
                    # eliminate 2-half VREG spills (-0.710ms -1.01% 11/11, -14.5KB IMEM, 0-ULP;
                    # blk_pg<=16 c8k B=64/128K stays on w102 2-half path).
                    q_bd_g = q_g
                    r_sub = q_grp_out_rows
                    m_parts, al_parts, l_parts, oe_parts, oo_parts = [], [], [], [], []
                    k0_s, k1_s = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, 0, blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                    )
                    se_p, so_p = _bd4_logits_split(
                        q_bd_g[0], jnp.concatenate([k0_s, k1_s], axis=0), 1, half_w
                    )
                    if mask_bounds:
                        se_p = jnp.where(col_sub_e < le_list[0], se_p, _MASK_LOGIT)
                        so_p = jnp.where(col_sub_o < le_list[0], so_p, _MASK_LOGIT)
                    m_p, al_p, pe_p, po_p, l_p = _bd4_softmax_reduce(
                        se_p, so_p, m_prev_g[0:r_sub], exp2_scale, half_w, r_sub,
                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    m_parts.append(m_p)
                    al_parts.append(al_p)
                    l_parts.append(l_p)
                    for sub in range(1, grp_sz):
                        k0_c, k1_c = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref, sl, sub * blk_tok, blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                        )
                        se_c, so_c = _bd4_logits_split(
                            q_bd_g[sub], jnp.concatenate([k0_c, k1_c], axis=0), 1, half_w
                        )
                        if mask_bounds:
                            se_c = jnp.where(col_sub_e < le_list[sub], se_c, _MASK_LOGIT)
                            so_c = jnp.where(col_sub_o < le_list[sub], so_c, _MASK_LOGIT)
                        v0_p, v1_p = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref, sl, (sub - 1) * blk_tok, blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                        )
                        p_bd_p = jnp.concatenate([pe_p, po_p], axis=0)
                        if cast_pv_bf16 and p_bd_p.dtype != jnp.bfloat16:
                            p_bd_p = p_bd_p.astype(jnp.bfloat16)
                        o_bd_p = jnp.matmul(p_bd_p, jnp.concatenate([v0_p, v1_p], axis=0), preferred_element_type=jnp.float32)
                        oe_parts.append(o_bd_p[:8])
                        oo_parts.append(o_bd_p[8:])
                        m_p, al_p, pe_p, po_p, l_p = _bd4_softmax_reduce(
                            se_c, so_c, m_prev_g[sub * r_sub : (sub + 1) * r_sub], exp2_scale, half_w, r_sub,
                            use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                        )
                        m_parts.append(m_p)
                        al_parts.append(al_p)
                        l_parts.append(l_p)
                    v0_l, v1_l = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, (grp_sz - 1) * blk_tok, blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                    )
                    p_bd_l = jnp.concatenate([pe_p, po_p], axis=0)
                    if cast_pv_bf16 and p_bd_l.dtype != jnp.bfloat16:
                        p_bd_l = p_bd_l.astype(jnp.bfloat16)
                    o_bd_l = jnp.matmul(p_bd_l, jnp.concatenate([v0_l, v1_l], axis=0), preferred_element_type=jnp.float32)
                    oe_parts.append(o_bd_l[:8])
                    oo_parts.append(o_bd_l[8:])
                    m_new_g = jnp.concatenate(m_parts, axis=0)
                    alpha_g = jnp.concatenate(al_parts, axis=0)
                    l_add_g = jnp.concatenate(l_parts, axis=0)
                    pv_g = jnp.concatenate(oe_parts, axis=0) + _roll_lanes_fast(
                        jnp.concatenate(oo_parts, axis=0), 64, interpret_mode=interpret_mode
                    )
                elif (
                    kv_pack_bd4
                    and init_from_hoist
                    and _is_lc_32k
                    and (grp_sz >= 2)
                    and ((grp_sz % 2) == 0)
                ):
                    # Wave-100 (dec-rpa-w100): On TP=16 BD4 non-shared ring4k LC (>=32K),
                    # keep bulk K load + QK for all grp_sz, then split softmax + V load + PV
                    # into 2 halves (SM0 -> V0 -> PV0, SM1 -> V1 -> PV1) to overlap MXU PV0
                    # with VPU SM1 and halve live P/V VREG pressure (-0.36..-1.00ms, -2.5KB
                    # IMEM, 0-ULP; non-LC 8K/1K and shared private tails stay untouched).
                    n_u32 = blk_tok // 4
                    h_g = grp_sz // 2
                    h_r = h_g * q_grp_out_rows
                    q_bd_g = q_g
                    # Wave-102 (dec-rpa-w102): Split K load + QK into 2 halves so VPU SM0
                    # overlaps MXU K1+QK1 (-0.179..-0.453ms, -1.5..-2.5KB IMEM, 0-ULP).
                    k0_a, k1_a = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, 0, h_g * blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                    )
                    k0_a, k1_a = k0_a.reshape(h_g, n_u32, 128), k1_a.reshape(h_g, n_u32, 128)
                    se_0, so_0 = [], []
                    for sub in range(h_g):
                        se_s, so_s = _bd4_logits_split(
                            q_bd_g[sub], jnp.concatenate([k0_a[sub], k1_a[sub]], axis=0), 1, half_w
                        )
                        if mask_bounds:
                            se_s = jnp.where(col_sub_e < le_list[sub], se_s, _MASK_LOGIT)
                            so_s = jnp.where(col_sub_o < le_list[sub], so_s, _MASK_LOGIT)
                        se_0.append(se_s)
                        so_0.append(so_s)
                    m0_g, al0_g, pe0_f, po0_f, l0_a = _bd4_softmax_reduce(
                        jnp.concatenate(se_0, axis=0), jnp.concatenate(so_0, axis=0),
                        m_prev_g[:h_r], exp2_scale, half_w, h_r, use_page_reduce=True,
                        pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    k0_b, k1_b = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, h_g * blk_tok, h_g * blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                    )
                    k0_b, k1_b = k0_b.reshape(h_g, n_u32, 128), k1_b.reshape(h_g, n_u32, 128)
                    se_1, so_1 = [], []
                    for i_s in range(h_g):
                        sub = h_g + i_s
                        se_s, so_s = _bd4_logits_split(
                            q_bd_g[sub], jnp.concatenate([k0_b[i_s], k1_b[i_s]], axis=0), 1, half_w
                        )
                        if mask_bounds:
                            se_s = jnp.where(col_sub_e < le_list[sub], se_s, _MASK_LOGIT)
                            so_s = jnp.where(col_sub_o < le_list[sub], so_s, _MASK_LOGIT)
                        se_1.append(se_s)
                        so_1.append(so_s)
                    v0_0, v1_0 = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, 0, h_g * blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                    )
                    v0_0, v1_0 = v0_0.reshape(h_g, n_u32, 128), v1_0.reshape(h_g, n_u32, 128)
                    oe0, oo0 = [], []
                    for i_s in range(h_g):
                        p_bd_s = jnp.concatenate([pe0_f[i_s * 8 : (i_s + 1) * 8], po0_f[i_s * 8 : (i_s + 1) * 8]], axis=0)
                        if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                            p_bd_s = p_bd_s.astype(jnp.bfloat16)
                        o_bd_s = jnp.matmul(p_bd_s, jnp.concatenate([v0_0[i_s], v1_0[i_s]], axis=0), preferred_element_type=jnp.float32)
                        oe0.append(o_bd_s[:8])
                        oo0.append(o_bd_s[8:])
                    m1_g, al1_g, pe1_f, po1_f, l1_a = _bd4_softmax_reduce(
                        jnp.concatenate(se_1, axis=0), jnp.concatenate(so_1, axis=0),
                        m_prev_g[h_r:], exp2_scale, half_w, h_r, use_page_reduce=True,
                        pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    v0_1, v1_1 = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, h_g * blk_tok, h_g * blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                    )
                    v0_1, v1_1 = v0_1.reshape(h_g, n_u32, 128), v1_1.reshape(h_g, n_u32, 128)
                    oe1, oo1 = [], []
                    for i_s in range(h_g):
                        p_bd_s = jnp.concatenate([pe1_f[i_s * 8 : (i_s + 1) * 8], po1_f[i_s * 8 : (i_s + 1) * 8]], axis=0)
                        if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                            p_bd_s = p_bd_s.astype(jnp.bfloat16)
                        o_bd_s = jnp.matmul(p_bd_s, jnp.concatenate([v0_1[i_s], v1_1[i_s]], axis=0), preferred_element_type=jnp.float32)
                        oe1.append(o_bd_s[:8])
                        oo1.append(o_bd_s[8:])
                    m_new_g = jnp.concatenate([m0_g, m1_g], axis=0)
                    alpha_g = jnp.concatenate([al0_g, al1_g], axis=0)
                    l_add_g = jnp.concatenate([l0_a, l1_a], axis=0)
                    pv0 = jnp.concatenate(oe0, axis=0) + _roll_lanes_fast(jnp.concatenate(oo0, axis=0), 64, interpret_mode=interpret_mode)
                    pv1 = jnp.concatenate(oe1, axis=0) + _roll_lanes_fast(jnp.concatenate(oo1, axis=0), 64, interpret_mode=interpret_mode)
                    pv_g = jnp.concatenate([pv0, pv1], axis=0)
                elif kv_pack_bd4:
                    n_u32 = blk_tok // 4
                    k0_g, k1_g = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, 0, grp_sz * blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                    )
                    k0_g = k0_g.reshape(grp_sz, n_u32, 128)
                    k1_g = k1_g.reshape(grp_sz, n_u32, 128)
                    q_bd_g = q_g
                    se_list, so_list = [], []
                    for sub in range(grp_sz):
                        k_sub = jnp.concatenate([k0_g[sub], k1_g[sub]], axis=0)
                        se_s, so_s = _bd4_logits_split(q_bd_g[sub], k_sub, 1, half_w)
                        if mask_bounds:
                            se_s = jnp.where(col_sub_e < le_list[sub], se_s, _MASK_LOGIT)
                            so_s = jnp.where(col_sub_o < le_list[sub], so_s, _MASK_LOGIT)
                        se_list.append(se_s)
                        so_list.append(so_s)
                    m_new_g, alpha_g, pe_flat, po_flat, l_add_g = _bd4_softmax_reduce(
                        jnp.concatenate(se_list, axis=0), jnp.concatenate(so_list, axis=0),
                        m_prev_g, exp2_scale, half_w, grp_sz * q_grp_out_rows, use_page_reduce=True,
                        pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    v0_g, v1_g = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, 0, grp_sz * blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                    )
                    v0_g = v0_g.reshape(grp_sz, n_u32, 128)
                    v1_g = v1_g.reshape(grp_sz, n_u32, 128)
                    o_e_list, o_o_list = [], []
                    for sub in range(grp_sz):
                        p_bd_s = jnp.concatenate([pe_flat[sub * 8 : (sub + 1) * 8], po_flat[sub * 8 : (sub + 1) * 8]], axis=0)
                        if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                            p_bd_s = p_bd_s.astype(jnp.bfloat16)
                        o_bd_s = jnp.matmul(p_bd_s, jnp.concatenate([v0_g[sub], v1_g[sub]], axis=0), preferred_element_type=jnp.float32)
                        o_e_list.append(o_bd_s[:8])
                        o_o_list.append(o_bd_s[8:])
                    pv_g = jnp.concatenate(o_e_list, axis=0) + _roll_lanes_fast(jnp.concatenate(o_o_list, axis=0), 64, interpret_mode=interpret_mode)
                elif _ENABLE_W143_D2_SEQ_PIPE and kv_pack_dense2 and init_from_hoist and grp_sz >= 2:
                    # Wave-143 (dec-rpa-w143, STRICT 0-ULP): Per-seq K_s+QK_s || V_{s-1}+PV_{s-1}
                    # || SM_s pipeline for TP=8 D2 grouped ring4k (B=512, -2.0KB IMEM, up to -0.559ms).
                    r_sub = q_grp_out_rows
                    m_parts, al_parts, l_parts, pv_parts = [], [], [], []

                    def _qk_seq(seq_idx: int):
                        ke_s, ko_s = _load_bkv_fp8_split(
                            bkv_vmem_ref,
                            sl,
                            seq_idx * blk_tok,
                            blk_tok,
                            kind="k",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        se_s = jnp.matmul(q_g[seq_idx], ke_s.T, preferred_element_type=jnp.float32)
                        so_s = jnp.matmul(q_g[seq_idx], ko_s.T, preferred_element_type=jnp.float32)
                        if mask_bounds:
                            se_s = jnp.where(col_sub_e < le_list[seq_idx], se_s, _MASK_LOGIT)
                            so_s = jnp.where(col_sub_o < le_list[seq_idx], so_s, _MASK_LOGIT)
                        return se_s, so_s

                    def _sm_seq(se_s, so_s, seq_idx: int):
                        m_s, al_s, pe_s, po_s, l_s = _bd4_softmax_reduce(
                            se_s,
                            so_s,
                            m_prev_g[seq_idx * r_sub : (seq_idx + 1) * r_sub],
                            exp2_scale,
                            half_w,
                            r_sub,
                            use_page_reduce=True,
                            pre_scaled_q=_rg_qsc,
                            cast_bf16=cast_pv_bf16,
                        )
                        m_parts.append(m_s)
                        al_parts.append(al_s)
                        l_parts.append(l_s)
                        return pe_s, po_s

                    def _pv_seq(pe_s, po_s, seq_idx: int):
                        ve_s, vo_s = _load_bkv_fp8_split(
                            bkv_vmem_ref,
                            sl,
                            seq_idx * blk_tok,
                            blk_tok,
                            kind="v",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        pe_d = (
                            pe_s.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and pe_s.dtype != jnp.bfloat16)
                            else pe_s
                        )
                        po_d = (
                            po_s.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and po_s.dtype != jnp.bfloat16)
                            else po_s
                        )
                        pv_parts.append(
                            jnp.matmul(pe_d, ve_s, preferred_element_type=jnp.float32)
                            + jnp.matmul(po_d, vo_s, preferred_element_type=jnp.float32)
                        )

                    se_p, so_p = _qk_seq(0)
                    pe_p, po_p = _sm_seq(se_p, so_p, 0)
                    for sub in range(1, grp_sz):
                        se_c, so_c = _qk_seq(sub)
                        _pv_seq(pe_p, po_p, sub - 1)
                        pe_p, po_p = _sm_seq(se_c, so_c, sub)
                    _pv_seq(pe_p, po_p, grp_sz - 1)
                    m_new_g = jnp.concatenate(m_parts, axis=0)
                    alpha_g = jnp.concatenate(al_parts, axis=0)
                    l_add_g = jnp.concatenate(l_parts, axis=0)
                    pv_g = jnp.concatenate(pv_parts, axis=0)
                else:
                    k_e_g, k_o_g = _load_bkv_fp8_split(
                        bkv_vmem_ref, sl, 0, grp_sz * blk_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                    )
                    k_e_g = k_e_g.reshape(grp_sz, half_w, 128)
                    k_o_g = k_o_g.reshape(grp_sz, half_w, 128)
                    se_list, so_list = [], []
                    for sub in range(grp_sz):
                        se_s = jnp.matmul(q_g[sub], k_e_g[sub].T, preferred_element_type=jnp.float32)
                        so_s = jnp.matmul(q_g[sub], k_o_g[sub].T, preferred_element_type=jnp.float32)
                        if mask_bounds:
                            se_s = jnp.where(col_sub_e < le_list[sub], se_s, _MASK_LOGIT)
                            so_s = jnp.where(col_sub_o < le_list[sub], so_s, _MASK_LOGIT)
                        se_list.append(se_s)
                        so_list.append(so_s)
                    m_new_g, alpha_g, pe_flat, po_flat, l_add_g = _bd4_softmax_reduce(
                        jnp.concatenate(se_list, axis=0), jnp.concatenate(so_list, axis=0),
                        m_prev_g, exp2_scale, half_w, grp_sz * q_grp_out_rows, use_page_reduce=True,
                        pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    v_e_g, v_o_g = _load_bkv_fp8_split(
                        bkv_vmem_ref, sl, 0, grp_sz * blk_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                    )
                    v_e_g = v_e_g.reshape(grp_sz, half_w, 128)
                    v_o_g = v_o_g.reshape(grp_sz, half_w, 128)
                    pe_dot = (
                        pe_flat.astype(jnp.bfloat16)
                        if (cast_pv_bf16 and pe_flat.dtype != jnp.bfloat16)
                        else pe_flat
                    )
                    po_dot = (
                        po_flat.astype(jnp.bfloat16)
                        if (cast_pv_bf16 and po_flat.dtype != jnp.bfloat16)
                        else po_flat
                    )
                    pv_g = jnp.concatenate(
                        [
                            jnp.matmul(pe_dot[sub * q_grp_out_rows : (sub + 1) * q_grp_out_rows], v_e_g[sub], preferred_element_type=jnp.float32)
                            + jnp.matmul(po_dot[sub * q_grp_out_rows : (sub + 1) * q_grp_out_rows], v_o_g[sub], preferred_element_type=jnp.float32)
                            for sub in range(grp_sz)
                        ],
                        axis=0,
                    )
                if v_scale is not None and v_scale_val != 1.0:
                    pv_g = pv_g * v_scale_val
                l_new_g = (l_in_c if _use_reg_carry else state_vmem_ref[1, lanes_g, :]) * alpha_g + l_add_g
                a_new_g = (a_in_c if _use_reg_carry else state_vmem_ref[2, lanes_g, :]) * alpha_g + pv_g
                if not _use_reg_carry:
                    state_vmem_ref[0, lanes_g, :] = m_new_g
                    state_vmem_ref[1, lanes_g, :] = l_new_g
                    state_vmem_ref[2, lanes_g, :] = a_new_g

                any_sub_last = sub_last_list[0]
                for sub in range(1, grp_sz):
                    any_sub_last = any_sub_last | sub_last_list[sub]

                @pl.when(any_sub_last)
                def _fin_grp():
                    out_2d = finalize_out(l_new_g, a_new_g)
                    for sub in range(grp_sz):
                        @pl.when(sub_last_list[sub])
                        def _fin_s(sb=sub, wp=w_pg):
                            o_vmem_ref[qr_list[sb]] = out_2d[sb * q_grp_out_rows : (sb + 1) * q_grp_out_rows]
                            enqueue_kv_write(
                                sq_list[sb],
                                qr_list[sb],
                                jnp.bool_(True),
                                kvl_list[sb],
                                sl,
                                le_list[sb] - 1,
                                slot_pg_off=sb * wp,
                                slot_pg_cap=wp,
                            )
                return m_new_g, l_new_g, a_new_g

            def _run_full_blk():
                is_full_all = (fl_val & jnp.int32(1 << 1)) != 0
                if _use_reg_carry:
                    return lax.cond(
                        is_full_all,
                        lambda _: _run_blk(blk_pg, mask_bounds=False),
                        lambda _: _run_blk(blk_pg, mask_bounds=True),
                        None,
                    )
                @pl.when(is_full_all)
                def _():
                    _run_blk(blk_pg, mask_bounds=False)
                @pl.when(~is_full_all)
                def _():
                    _run_blk(blk_pg, mask_bounds=True)
                return None

            def _dispatch_rg_blk():
                if short_pg > 0 and mid_pg > 0:
                    is_s = (fl_val & jnp.int32(1 << 2)) != 0
                    is_m = (fl_val & jnp.int32(1 << 3)) != 0
                    if _use_reg_carry:
                        return lax.cond(
                            is_s,
                            lambda _: _run_blk(short_pg),
                            lambda _: lax.cond(is_m, lambda __: _run_blk(mid_pg), lambda __: _run_full_blk(), None),
                            None,
                        )
                    @pl.when(is_s)
                    def _():
                        _run_blk(short_pg)
                    @pl.when(is_m)
                    def _():
                        _run_blk(mid_pg)
                    @pl.when(~(is_s | is_m))
                    def _():
                        _run_full_blk()
                    return None
                if short_pg > 0:
                    is_s = (fl_val & jnp.int32(1 << 2)) != 0
                    if _use_reg_carry:
                        return lax.cond(is_s, lambda _: _run_blk(short_pg), lambda _: _run_full_blk(), None)
                    @pl.when(is_s)
                    def _():
                        _run_blk(short_pg)
                    @pl.when(~is_s)
                    def _():
                        _run_full_blk()
                    return None
                return _run_full_blk()

            res_mla = _dispatch_rg_blk()
            return (*res_mla, q_in_c) if _use_reg_carry else None
          return _exec_grp_ring

        def _run_ring_pipeline(_sd_mode: bool):
            _tot_g_run = written_cnt_smem_ref[1] if _fast_dead_scan else total_grp_steps
            if _sd_mode:
                @pl.loop(0, ahead_rg)
                def _init_sd_dma(si):
                    @pl.when(si < _tot_g_run)
                    def _():
                        om = meta_base_off + 2 * si
                        gb = written_cnt_smem_ref[om + 0]
                        _start_grp_dmas(
                            gb >> 16,
                            gb & jnp.int32(0xFFFF),
                            si,
                            written_cnt_smem_ref[om + 1],
                            st_idx=si,
                            _sd_mode=True,
                        )
            else:
                def _issue_rg_init(si):
                    om = meta_base_off + 2 * si
                    gb = written_cnt_smem_ref[om + 0]
                    _start_grp_dmas(
                        gb >> 16,
                        gb & jnp.int32(0xFFFF),
                        si,
                        written_cnt_smem_ref[om + 1],
                        st_idx=si,
                        _sd_mode=False,
                    )

                if _ENABLE_SWA_LEAN_W121:
                    @pl.loop(0, jnp.minimum(_tot_g_run, ahead_rg))
                    def _init_rg_lp(si):
                        _issue_rg_init(si)
                else:
                    for st_init in range(ahead_rg):
                        @pl.when(st_init < _tot_g_run)
                        def _(si=st_init):
                            _issue_rg_init(si)
            _exec_fn = _make_exec_grp_ring(_sd_mode)
            if _use_reg_carry:
                _q_zero_sh = (
                    jnp.zeros((grp_sz, 16, 128), jnp.bfloat16)
                    if kv_pack_bd4
                    else jnp.zeros((grp_sz, q_head_rows, 128), jnp.bfloat16)
                )
                _init_carry = (
                    jnp.zeros((grp_sz * q_grp_out_rows, 128), jnp.float32),
                    l0_g,
                    jnp.zeros((grp_sz * q_grp_out_rows, 128), jnp.float32),
                    _q_zero_sh,
                )
                if _is_pow2(num_slots):
                    _mask_rc = num_slots - 1
                    lax.fori_loop(
                        0,
                        _tot_g_run,
                        lambda st_i, c: _exec_fn(
                            st_i, st_i & _mask_rc, (st_i + ahead_rg) & _mask_rc, c
                        ),
                        _init_carry,
                    )
                else:
                    def _rc_np2(st_i, st_full):
                        sl, fut_sl, c = st_full
                        c_nxt = _exec_fn(st_i, sl, fut_sl, c)
                        return (
                            jnp.where(sl == num_slots - 1, jnp.int32(0), sl + 1),
                            jnp.where(fut_sl == num_slots - 1, jnp.int32(0), fut_sl + 1),
                            c_nxt,
                        )
                    lax.fori_loop(
                        0,
                        _tot_g_run,
                        _rc_np2,
                        (jnp.int32(0), jnp.int32(ahead_rg % num_slots), _init_carry),
                    )
            else:
                _run_ring_slots(_tot_g_run, num_slots, ahead_rg, _exec_fn)

        def _run_repacked_pg1(pg1_blk_pg: int, sub_pg: int):
            _pg1_lean_sh = bool(
                _ENABLE_PG1_LEAN_W120
                and ((not init_from_hoist) or _ENABLE_W122_LEAN_CORE)
                and (_use_pg1_always or _ENABLE_W124_PG1_TAIL_PIPE)
            )
            n_sub_1 = pg1_blk_pg // sub_pg
            sub_tok_1 = sub_pg * page_size
            sub_hw_1 = sub_tok_1 // 2
            blk_tok_1 = pg1_blk_pg * page_size
            col_e_1 = (
                _bd4_c_even_iota(0, sub_hw_1, q_grp_out_rows)
                if kv_pack_bd4
                else (2 * lax.broadcasted_iota(jnp.int32, (q_grp_out_rows, sub_hw_1), 1))
            )
            col_o_1 = col_e_1 + 1
            n_phys_1 = kv_cache_hbm_ref.shape[0]
            l0_1 = jnp.full((q_grp_out_rows, 128), 1.0 / 128.0, jnp.float32)

            _pg1_max_s = max_num_seqs if init_from_hoist else (cfg.shared_group_size or 16)
            _pg1_smem_cap = written_cnt_smem_ref.shape[0] - meta_base_off
            _pg1_safe_steps = _pg1_max_s + (num_page_indices // max(pg1_blk_pg, 1))
            _pg1_use_4w = bool(
                _ENABLE_W148_KN_META_HOIST
                and (not use_quest_rg)
                and (blk_tok_1 <= (1 << 22))
                and (_pg1_smem_cap >= 4 * _pg1_safe_steps)
            )
            _pg1_step_stride = 4 if _pg1_use_4w else 2

            def _build_p1_all():
                written_cnt_smem_ref[1] = 0

                @pl.loop(0, n_seqs)
                def _build_p1_seq(s_i):
                    seq = base_seq + s_i
                    _, act_r, _, _, re_r, tpg_r, pb_r = seq_info(seq)
                    e_pg_s, e_tok_s = _rg_eff_pg_tok(tpg_r, re_r)
                    eff_pg = jnp.where(act_r, e_pg_s, jnp.int32(0))
                    eff_tok = jnp.where(act_r, e_tok_s, jnp.int32(0))

                    @pl.when(eff_pg > 0)
                    def _emit_s1():
                        n_b1 = cdiv(eff_pg, pg1_blk_pg)

                        @pl.loop(0, n_b1)
                        def _push_s1(b_i):
                            ci = written_cnt_smem_ref[1]
                            written_cnt_smem_ref[1] = ci + 1
                            om = meta_base_off + _pg1_step_stride * ci
                            fl = jnp.where(b_i == 0, jnp.int32(1 << 0), jnp.int32(0))
                            fl = fl | jnp.where(
                                eff_tok >= (b_i + 1) * blk_tok_1, jnp.int32(1 << 1), jnp.int32(0)
                            )
                            if _pg1_lean_sh or _pg1_use_4w:
                                fl = fl | jnp.where(
                                    b_i + 1 == n_b1, jnp.int32(1 << 2), jnp.int32(0)
                                )
                            written_cnt_smem_ref[om + 0] = (s_i << 16) | b_i
                            if _pg1_use_4w:
                                cur_pg_b = jnp.clip(eff_pg - b_i * pg1_blk_pg, 0, pg1_blk_pg)
                                loc_end_b = jnp.clip(eff_tok - b_i * blk_tok_1, 0, blk_tok_1)
                                written_cnt_smem_ref[om + 1] = jnp.clip(
                                    pb_r + shared_pgs + b_i * pg1_blk_pg,
                                    0,
                                    num_page_indices - 1,
                                )
                                written_cnt_smem_ref[om + 2] = cur_pg_b
                                written_cnt_smem_ref[om + 3] = fl | (loc_end_b << 8)
                            else:
                                written_cnt_smem_ref[om + 1] = fl

            if _can_cache_rg_sched:
                @pl.when((ful_hoist_smem[1] & jnp.int32(1)) == 0)
                def _build_p1_cached():
                    _build_p1_all()
                    ful_hoist_smem[1] = jnp.int32(3)
            else:
                _build_p1_all()

            tot_steps_1 = written_cnt_smem_ref[1]

            _pg1_meta_lean = (
                _ENABLE_W122_LEAN_CORE
                and (eff_sw is None)
                and (duo_sink_tok == 0)
                and (probe != "dense_kv")
                and (not use_quest_rg)
                and (swa_compact_w_pg is None)
            )

            def _seq_pg_win(s_v):
                if _ENABLE_W123_DMA_BD4_LEAN and _pg1_meta_lean and (not _use_ful_hoist):
                    seq_v = base_seq + s_v
                    kvl_v = kv_lens_ref[seq_v]
                    tpg_v = _pow2_cdiv(jnp.maximum(kvl_v - dq, 0), page_size)
                    eff_v = (
                        tpg_v
                        if init_from_hoist
                        else jnp.where(tpg_v > shared_pgs, tpg_v - shared_pgs, jnp.int32(0))
                    )
                    pb_v = _pow2_cdiv(cu_kv_lens_ref[seq_v], page_size)
                    return (
                        jnp.clip(pb_v + shared_pgs, 0, num_page_indices - 1),
                        jnp.clip(eff_v, 1, pg_stride),
                    )
                _, act_s, _, _, re_s, tpg_s, pb_s = seq_info(base_seq + s_v)
                e_pg_s, _ = _rg_eff_pg_tok(tpg_s, re_s)
                eff_s = jnp.where(act_s, e_pg_s, jnp.int32(0))
                return (
                    jnp.clip(pb_s + shared_pgs, 0, num_page_indices - 1),
                    jnp.clip(eff_s, 1, pg_stride),
                )

            def _pg1_issue_fast(st_idx, sl):
                if probe == "nodma":
                    return
                om = meta_base_off + _pg1_step_stride * st_idx
                gb = written_cnt_smem_ref[om + 0]
                s_i = gb >> 16
                if _pg1_use_4w:
                    pb_blk = written_cnt_smem_ref[om + 1]
                    cur_pg = written_cnt_smem_ref[om + 2]
                else:
                    b_i = gb & jnp.int32(0xFFFF)
                    seq = base_seq + s_i
                    blk_off_pg = b_i * pg1_blk_pg
                    if _pg1_meta_lean:
                        kvl_i = kv_lens_ref[seq]
                        tpg_i = _pow2_cdiv(jnp.maximum(kvl_i - dq, 0), page_size)
                        eff_pg = (
                            tpg_i
                            if init_from_hoist
                            else jnp.where(tpg_i > shared_pgs, tpg_i - shared_pgs, jnp.int32(0))
                        )
                        pb = _pow2_cdiv(cu_kv_lens_ref[seq], page_size)
                    else:
                        _, act_r, _, _, re_r, tpg_r, pb = seq_info(seq)
                        e_pg_s, _ = _rg_eff_pg_tok(tpg_r, re_r)
                        eff_pg = jnp.where((s_i < n_seqs) & act_r, e_pg_s, jnp.int32(0))
                    cur_pg = jnp.clip(eff_pg - blk_off_pg, 0, pg1_blk_pg)
                    pb_blk = jnp.clip(pb + shared_pgs + blk_off_pg, 0, num_page_indices - 1)
                sem = bkv_sems.at[sl]
                bkv_sl = bkv_vmem_ref.at[sl]
                if pg_hbm_buf is not None:
                    if _ENABLE_W122_LEAN_CORE and (not _pg1_use_4w):
                        pb0_s = jnp.clip(pb + shared_pgs, 0, num_page_indices - 1)
                        span_s = jnp.clip(eff_pg, 1, pg_stride)
                    else:
                        pb0_s, span_s = _seq_pg_win(s_i)
                    dst_off, pg_off_al = _ensure_pg_window(s_i & 1, s_i, pb0_s, span_s)

                    def _rd(idx_g):
                        return pg_hbm_buf[dst_off + jnp.clip(idx_g - pg_off_al, 0, pg_stride - 1)]
                else:
                    def _rd(idx_g):
                        return page_indices_ref[idx_g]

                if _use_pg1_w118:
                    _can_hoist_pg = (pg_hbm_buf is not None) and (pg_stride >= pg1_blk_pg)
                    _can_hoist_smem = (pg_hbm_buf is None) and (num_page_indices >= pg1_blk_pg)
                    _drop_phys_clip = bool(_ENABLE_W123_DMA_BD4_LEAN and (not use_quest_rg))

                    @pl.when(cur_pg == pg1_blk_pg)
                    def _pg1_dma_full():
                        if _can_hoist_pg:
                            _rb = dst_off + jnp.clip(pb_blk - pg_off_al, 0, pg_stride - pg1_blk_pg)

                            def _rd_f(p_k):
                                return pg_hbm_buf[_rb + p_k]
                        elif _can_hoist_smem:
                            _pb_c = jnp.clip(pb_blk, 0, num_page_indices - pg1_blk_pg)

                            def _rd_f(p_k):
                                return page_indices_ref[_pb_c + p_k]
                        else:
                            def _rd_f(p_k):
                                return _rd(jnp.clip(pb_blk + p_k, 0, num_page_indices - 1))

                        if (not interpret_mode) and (pg1_blk_pg <= 128):
                            for p_k in range(pg1_blk_pg):
                                pg = _rd_f(p_k) if _drop_phys_clip else jnp.clip(_rd_f(p_k), 0, n_phys_1 - 1)
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_sl.at[pl.ds(p_k, 1)],
                                    sem,
                                ).start()
                        else:
                            @pl.loop(0, pg1_blk_pg)
                            def _full_lp1(p_k):
                                pg = _rd_f(p_k) if _drop_phys_clip else jnp.clip(_rd_f(p_k), 0, n_phys_1 - 1)
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_sl.at[pl.ds(p_k, 1)],
                                    sem,
                                ).start()

                    @pl.when(cur_pg < pg1_blk_pg)
                    def _pg1_dma_part():
                        if _drop_phys_clip and (_can_hoist_pg or _can_hoist_smem):
                            if _can_hoist_pg:
                                _rb_p = dst_off + jnp.clip(
                                    pb_blk - pg_off_al, 0, jnp.maximum(pg_stride - cur_pg, 0)
                                )

                                def _rd_p(p_k):
                                    return pg_hbm_buf[_rb_p + p_k]
                            else:
                                _pb_p = jnp.clip(pb_blk, 0, jnp.maximum(num_page_indices - cur_pg, 0))

                                def _rd_p(p_k):
                                    return page_indices_ref[_pb_p + p_k]
                        else:
                            def _rd_p(p_k):
                                raw_p = _rd(jnp.clip(pb_blk + p_k, 0, num_page_indices - 1))
                                return raw_p if _drop_phys_clip else jnp.clip(raw_p, 0, n_phys_1 - 1)
                        n8_d = cur_pg // 8

                        @pl.loop(0, n8_d)
                        def _u8_lp(g8):
                            base_p = g8 * 8
                            for j8 in range(8):
                                p_k = base_p + j8
                                pg = _rd_p(p_k)
                                pltpu.make_async_copy(
                                    kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                    bkv_sl.at[pl.ds(p_k, 1)],
                                    sem,
                                ).start()

                        @pl.loop(n8_d * 8, cur_pg)
                        def _ur_lp(p_k):
                            pg = _rd_p(p_k)
                            pltpu.make_async_copy(
                                kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                bkv_sl.at[pl.ds(p_k, 1)],
                                sem,
                            ).start()
                else:
                    n8_d = cur_pg // 8

                    @pl.loop(0, n8_d)
                    def _u8_lp(g8):
                        base_p = g8 * 8
                        for j8 in range(8):
                            p_k = base_p + j8
                            pg = jnp.clip(
                                _rd(jnp.clip(pb_blk + p_k, 0, num_page_indices - 1)),
                                0,
                                n_phys_1 - 1,
                            )
                            pltpu.make_async_copy(
                                kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                                bkv_vmem_ref.at[sl, pl.ds(p_k, 1)],
                                sem,
                            ).start()

                    @pl.loop(n8_d * 8, cur_pg)
                    def _ur_lp(p_k):
                        pg = jnp.clip(
                            _rd(jnp.clip(pb_blk + p_k, 0, num_page_indices - 1)),
                            0,
                            n_phys_1 - 1,
                        )
                        pltpu.make_async_copy(
                            kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                            bkv_vmem_ref.at[sl, pl.ds(p_k, 1)],
                            sem,
                        ).start()

                if pg_hbm_buf is not None:
                    nxt_st = st_idx + 1
                    if (_ENABLE_W123_DMA_BD4_LEAN and _pg1_lean_sh) or _pg1_use_4w:
                        is_last_i = (
                            written_cnt_smem_ref[om + (3 if _pg1_use_4w else 1)] & jnp.int32(1 << 2)
                        ) != 0

                        @pl.when(is_last_i & (nxt_st < tot_steps_1))
                        def _pf_p1_nxt_l():
                            s_nxt = written_cnt_smem_ref[meta_base_off + _pg1_step_stride * nxt_st] >> 16
                            pb0_n, span_n = _seq_pg_win(s_nxt)
                            _prefetch_pg_window(s_nxt & 1, pb0_n, span_n)
                    else:
                        @pl.when(nxt_st < tot_steps_1)
                        def _pf_p1_nxt():
                            s_nxt = written_cnt_smem_ref[meta_base_off + _pg1_step_stride * nxt_st] >> 16

                            @pl.when(s_nxt != s_i)
                            def _pf_s():
                                pb0_n, span_n = _seq_pg_win(s_nxt)
                                _prefetch_pg_window(s_nxt & 1, pb0_n, span_n)

            if _use_pg1_w118:
                @pl.loop(0, ahead_rg)
                def _init_p1_lp(_b):
                    @pl.when(_b < tot_steps_1)
                    def _():
                        _pg1_issue_fast(_b, _b)
            else:
                for _bi1 in range(ahead_rg):

                    @pl.when(_bi1 < tot_steps_1)
                    def _(_b=_bi1):
                        _pg1_issue_fast(jnp.int32(_b), jnp.int32(_b))

            _pg1_qk_st4 = bool(
                _ENABLE_W125_PG1_QUAD_SH_LEAN
                and ((sub_tok_1 % 4) == 0)
                and ((sub_tok_1 // 4) >= page_size)
                and (((sub_tok_1 // 4) % page_size) == 0)
                and (
                    (
                        (not init_from_hoist)
                        and (
                            kv_pack_bd4
                            or (cfg.shared_fp8_qkpv and (max_num_tokens != 256))
                            or (
                                bool(_ENABLE_W137_D2_PG1)
                                and kv_pack_dense2
                                and (not cfg.shared_fp8_qkpv)
                                and (max_num_tokens <= 384)
                            )
                        )
                    )
                    or ((n_sub_1 == 4) and kv_pack_dense2)
                    or (
                        bool(_ENABLE_W140_BD4_B64_RG_QK_ST4)
                        and init_from_hoist
                        and kv_pack_bd4
                        and (max_num_tokens == 64)
                    )
                )
            )

            def _pg1_qk(sl, q_s, tok_off, le_s, do_mask: bool):
                if kv_pack_bd4:
                    if _pg1_qk_st4:
                        # Wave-125 (dec-rpa-w125): 4-strip K unpack + QK along output column axis
                        # cuts peak K unpack VREG pressure by 4x on BD4 shared* private tails
                        # (STRICT 0-ULP, exact column order, -2.0KB IMEM, -0.39..-0.40ms 256K).
                        _qk_st = sub_tok_1 // 4
                        se0_l, so0_l, se1_l, so1_l = [], [], [], []
                        for ci in range(4):
                            kc0, kc1 = _load_bkv_bd4_pair_parts(
                                bkv_vmem_ref, sl, tok_off + ci * _qk_st, _qk_st, kind="k",
                                page_size=page_size, interpret_mode=interpret_mode,
                            )
                            s2_0 = jnp.matmul(q_s, kc0.T, preferred_element_type=jnp.float32)
                            s2_1 = jnp.matmul(q_s, kc1.T, preferred_element_type=jnp.float32)
                            se0_l.append(s2_0[:8, :])
                            so0_l.append(s2_0[8:, :])
                            se1_l.append(s2_1[:8, :])
                            so1_l.append(s2_1[8:, :])
                        se = jnp.concatenate(se0_l + se1_l, axis=1)
                        so = jnp.concatenate(so0_l + so1_l, axis=1)
                    else:
                        k0, k1 = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref, sl, tok_off, sub_tok_1, kind="k",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        se, so = _bd4_logits_split(q_s, jnp.concatenate([k0, k1], axis=0), 1, sub_hw_1)
                else:
                    if _pg1_qk_st4:
                        _qk_st = sub_tok_1 // 4
                        se_l, so_l = [], []
                        for ci in range(4):
                            ke_c, ko_c = _load_bkv_fp8_split(
                                bkv_vmem_ref, sl, tok_off + ci * _qk_st, _qk_st, kind="k",
                                page_size=page_size, interpret_mode=interpret_mode,
                            )
                            se_l.append(jnp.matmul(q_s, ke_c.T, preferred_element_type=jnp.float32))
                            so_l.append(jnp.matmul(q_s, ko_c.T, preferred_element_type=jnp.float32))
                        se = jnp.concatenate(se_l, axis=1)
                        so = jnp.concatenate(so_l, axis=1)
                    else:
                        ke, ko = _load_bkv_fp8_split(
                            bkv_vmem_ref, sl, tok_off, sub_tok_1, kind="k",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        se = jnp.matmul(q_s, ke.T, preferred_element_type=jnp.float32)
                        so = jnp.matmul(q_s, ko.T, preferred_element_type=jnp.float32)
                if do_mask:
                    se = jnp.where(col_e_1 < le_s, se, _MASK_LOGIT)
                    so = jnp.where(col_o_1 < le_s, so, _MASK_LOGIT)
                return se, so

            def _pg1_pv(sl, pe, po, tok_off):
                if kv_pack_bd4:
                    v0, v1 = _load_bkv_bd4_pair_parts(
                        bkv_vmem_ref, sl, tok_off, sub_tok_1, kind="v",
                        page_size=page_size, interpret_mode=interpret_mode,
                    )
                    p_bd = jnp.concatenate([pe, po], axis=0)
                    if cast_pv_bf16 and p_bd.dtype != jnp.bfloat16:
                        p_bd = p_bd.astype(jnp.bfloat16)
                    o_bd = jnp.matmul(
                        p_bd, jnp.concatenate([v0, v1], axis=0), preferred_element_type=jnp.float32
                    )
                    pv = o_bd[:8] + _roll_lanes_fast(o_bd[8:], 64, interpret_mode=interpret_mode)
                else:
                    ve, vo = _load_bkv_fp8_split(
                        bkv_vmem_ref, sl, tok_off, sub_tok_1, kind="v",
                        page_size=page_size, interpret_mode=interpret_mode,
                    )
                    pe_d = pe.astype(jnp.bfloat16) if (cast_pv_bf16 and pe.dtype != jnp.bfloat16) else pe
                    po_d = po.astype(jnp.bfloat16) if (cast_pv_bf16 and po.dtype != jnp.bfloat16) else po
                    pv = jnp.matmul(pe_d, ve, preferred_element_type=jnp.float32) + jnp.matmul(
                        po_d, vo, preferred_element_type=jnp.float32
                    )
                if v_scale is not None and v_scale_val != 1.0:
                    pv = pv * v_scale_val
                    # Prevent x86-64 LLVM FP_CONTRACT from folding pv_raw*v_scale across
                    # loop/cond boundaries differently under CPU Pallas Interpret (TPU untouched).
                    return lax.optimization_barrier(pv) if interpret_mode else pv
                return pv

            def _pg1_step(st_i, carry_all):
                m_c, l_c, a_c, q_c, sl, fut_sl = carry_all
                fut_st = st_i + ahead_rg

                @pl.when(fut_st < tot_steps_1)
                def _pf_step1():
                    _pg1_issue_fast(fut_st, fut_sl)

                om = meta_base_off + _pg1_step_stride * st_i
                gb = written_cnt_smem_ref[om + 0]
                s_i = gb >> 16
                b_i = gb & jnp.int32(0xFFFF)
                fl_val = written_cnt_smem_ref[om + (3 if _pg1_use_4w else 1)]
                loc_end_4w = (fl_val >> 8) if _pg1_use_4w else None
                is_first = (fl_val & jnp.int32(1 << 0)) != 0
                is_full = (fl_val & jnp.int32(1 << 1)) != 0
                is_last_f = (fl_val & jnp.int32(1 << 2)) != 0
                seq = base_seq + s_i
                if (not _pg1_lean_sh) and (not _pg1_use_4w):
                    q_r, act_r, kvl, _, re_r, tpg_r, _ = seq_info(seq)
                    e_pg_s, e_re_s = _rg_eff_pg_tok(tpg_r, re_r)
                    eff_pg = jnp.where((s_i < n_seqs) & act_r, e_pg_s, jnp.int32(0))
                    eff_re = jnp.where((s_i < n_seqs) & act_r, e_re_s, jnp.int32(0))
                    cur_pg = jnp.clip(eff_pg - b_i * pg1_blk_pg, 0, pg1_blk_pg)
                    loc_end = jnp.clip(eff_re - b_i * blk_tok_1, 0, blk_tok_1)
                else:
                    q_r = act_r = kvl = eff_pg = cur_pg = loc_end = None

                def _load_first(_):
                    qr = q_vmem_ref[base_q_row + s_i]
                    q_sc = (
                        (qr.astype(jnp.float32) * jnp.float32(exp2_scale)).astype(jnp.bfloat16)
                        if _rg_qsc
                        else qr
                    )
                    qf = _to_bd4_q(q_sc) if kv_pack_bd4 else q_sc
                    if init_from_hoist:
                        s0_f = init_sv_vmem_ref[0, s_i]
                        if _rg_qsc:
                            s0_f = s0_f * jnp.float32(exp2_scale)
                        return s0_f, l0_1, init_sv_vmem_ref[1, s_i], qf
                    lanes_1 = pl.ds(s_i * q_grp_out_rows, q_grp_out_rows)
                    return (
                        state_vmem_ref[0, lanes_1, :],
                        state_vmem_ref[1, lanes_1, :],
                        state_vmem_ref[2, lanes_1, :],
                        qf,
                    )

                m_c, l_c, a_c, q_c = lax.cond(
                    is_first, _load_first, lambda _: (m_c, l_c, a_c, q_c), None
                )

                _pg1_dfmax = bool(
                    _ENABLE_W135_PG1_DFMAX_64K
                    and (max_num_tokens >= 256)
                    and (sub_hw_1 >= 16384)
                )

                def _full_pair(pi_s, st_u):
                    cm, cl, ca = st_u
                    off0 = (2 * pi_s) * sub_tok_1
                    off1 = (2 * pi_s + 1) * sub_tok_1
                    se0, so0 = _pg1_qk(sl, q_c, off0, sub_tok_1, False)
                    m0, al0, pe0, po0, l0 = _bd4_softmax_reduce(
                        se0, so0, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                        df_max=_pg1_dfmax,
                    )
                    se1, so1 = _pg1_qk(sl, q_c, off1, sub_tok_1, False)
                    pv0 = _pg1_pv(sl, pe0, po0, off0)
                    m1, al1, pe1, po1, l1 = _bd4_softmax_reduce(
                        se1, so1, m0, exp2_scale, sub_hw_1, q_grp_out_rows,
                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                        df_max=_pg1_dfmax,
                    )
                    pv1 = _pg1_pv(sl, pe1, po1, off1)
                    cl0 = cl * al0 + l0
                    ca0 = ca * al0 + pv0
                    return m1, cl0 * al1 + l1, ca0 * al1 + pv1

                def _do_full(_):
                    if probe != "nodma":
                        dst_f = bkv_vmem_ref.at[sl, pl.ds(0, pg1_blk_pg)]
                        pltpu.make_async_copy(dst_f, dst_f, bkv_sems.at[sl]).wait()
                    if n_sub_1 == 2:
                        return _full_pair(0, (m_c, l_c, a_c))
                    if _ENABLE_W125_PG1_QUAD_SH_LEAN and (n_sub_1 == 4):
                        # Wave-125 (dec-rpa-w125): Unroll n_sub_1==4 full blocks into a continuous
                        # 4-stage pipeline (PV(k-1) || QK(k) across all 4 sub-chunks, eliminating
                        # mid-block loop drain & dynamic row_start; STRICT 0-ULP: -6.6ms TP16 /
                        # -8.2ms TP8 MIX544, -2.9ms TP16 / -3.6ms TP8 SKEW).
                        cm, cl, ca = m_c, l_c, a_c
                        se_p, so_p = _pg1_qk(sl, q_c, 0, sub_tok_1, False)
                        m_p, al_p, pe_p, po_p, l_p = _bd4_softmax_reduce(
                            se_p, so_p, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                            use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                        )
                        for si_q in range(1, 4):
                            se_n, so_n = _pg1_qk(sl, q_c, si_q * sub_tok_1, sub_tok_1, False)
                            pv_p = _pg1_pv(sl, pe_p, po_p, (si_q - 1) * sub_tok_1)
                            cl = cl * al_p + l_p
                            ca = ca * al_p + pv_p
                            m_p, al_p, pe_p, po_p, l_p = _bd4_softmax_reduce(
                                se_n, so_n, m_p, exp2_scale, sub_hw_1, q_grp_out_rows,
                                use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                            )
                        pv_l = _pg1_pv(sl, pe_p, po_p, 3 * sub_tok_1)
                        return m_p, cl * al_p + l_p, ca * al_p + pv_l
                    return lax.fori_loop(0, n_sub_1 // 2, _full_pair, (m_c, l_c, a_c))

                def _pg1_run_bucket(sl_w, q_w, tok_off_w, w_pg_w: int, le_w, st_w):
                    cm_w, cl_w, ca_w = st_w
                    w_tok_w = w_pg_w * page_size
                    w_hw_w = w_tok_w // 2
                    if kv_pack_bd4:
                        k0_w, k1_w = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref, sl_w, tok_off_w, w_tok_w, kind="k",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        se_w, so_w = _bd4_logits_split(
                            q_w, jnp.concatenate([k0_w, k1_w], axis=0), 1, w_hw_w
                        )
                        ce_w = _bd4_c_even_iota(0, w_hw_w, q_grp_out_rows)
                    else:
                        ke_w, ko_w = _load_bkv_fp8_split(
                            bkv_vmem_ref, sl_w, tok_off_w, w_tok_w, kind="k",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        se_w = jnp.matmul(q_w, ke_w.T, preferred_element_type=jnp.float32)
                        so_w = jnp.matmul(q_w, ko_w.T, preferred_element_type=jnp.float32)
                        ce_w = 2 * lax.broadcasted_iota(jnp.int32, (q_grp_out_rows, w_hw_w), 1)
                    se_w = jnp.where(ce_w < le_w, se_w, _MASK_LOGIT)
                    so_w = jnp.where((ce_w + 1) < le_w, so_w, _MASK_LOGIT)
                    m_w, al_w, pe_w, po_w, l_w = _bd4_softmax_reduce(
                        se_w, so_w, cm_w, exp2_scale, w_hw_w, q_grp_out_rows,
                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                    )
                    if kv_pack_bd4:
                        v0_w, v1_w = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref, sl_w, tok_off_w, w_tok_w, kind="v",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        p_bd_w = jnp.concatenate([pe_w, po_w], axis=0)
                        if cast_pv_bf16 and p_bd_w.dtype != jnp.bfloat16:
                            p_bd_w = p_bd_w.astype(jnp.bfloat16)
                        o_bd_w = jnp.matmul(
                            p_bd_w,
                            jnp.concatenate([v0_w, v1_w], axis=0),
                            preferred_element_type=jnp.float32,
                        )
                        pv_w = o_bd_w[:8] + _roll_lanes_fast(
                            o_bd_w[8:], 64, interpret_mode=interpret_mode
                        )
                    else:
                        ve_w, vo_w = _load_bkv_fp8_split(
                            bkv_vmem_ref, sl_w, tok_off_w, w_tok_w, kind="v",
                            page_size=page_size, interpret_mode=interpret_mode,
                        )
                        pe_dw = (
                            pe_w.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and pe_w.dtype != jnp.bfloat16)
                            else pe_w
                        )
                        po_dw = (
                            po_w.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and po_w.dtype != jnp.bfloat16)
                            else po_w
                        )
                        pv_w = jnp.matmul(
                            pe_dw, ve_w, preferred_element_type=jnp.float32
                        ) + jnp.matmul(po_dw, vo_w, preferred_element_type=jnp.float32)
                    if v_scale is not None and v_scale_val != 1.0:
                        pv_w = pv_w * v_scale_val
                    return m_w, cl_w * al_w + l_w, ca_w * al_w + pv_w

                def _do_tail(_):
                    if _pg1_use_4w:
                        cur_pg_u = written_cnt_smem_ref[om + 2]
                        loc_end_u = loc_end_4w
                    elif _pg1_lean_sh:
                        _, act_t, _, _, re_t, tpg_t, _ = seq_info(seq)
                        e_pg_t, e_re_t = _rg_eff_pg_tok(tpg_t, re_t)
                        eff_pg_t = jnp.where((s_i < n_seqs) & act_t, e_pg_t, jnp.int32(0))
                        eff_re_t = jnp.where((s_i < n_seqs) & act_t, e_re_t, jnp.int32(0))
                        cur_pg_u = jnp.clip(eff_pg_t - b_i * pg1_blk_pg, 0, pg1_blk_pg)
                        loc_end_u = jnp.clip(eff_re_t - b_i * blk_tok_1, 0, blk_tok_1)
                    else:
                        cur_pg_u = cur_pg
                        loc_end_u = loc_end
                    wait_fetch_pages(cur_pg_u, sl)
                    if _use_pg1_w118 and (sub_pg >= 16) and (page_size >= 512):
                        n_f_sub = loc_end_u // sub_tok_1
                        rem_tok = loc_end_u - n_f_sub * sub_tok_1
                        rem_pg = cur_pg_u - n_f_sub * sub_pg
                        if not cfg.no_tail_san:

                            @pl.when(cur_pg_u > 0)
                            def _san_lp1():
                                lp = cur_pg_u - 1
                                _sanitize_page_u32(
                                    sl, lp, 0, jnp.clip(loc_end_u - lp * page_size, 0, page_size)
                                )

                        def _full_sub_t(si_t, st_u):
                            cm, cl, ca = st_u
                            off_t = si_t * sub_tok_1
                            se_t, so_t = _pg1_qk(sl, q_c, off_t, sub_tok_1, False)
                            m_t, al_t, pe_t, po_t, l_t = _bd4_softmax_reduce(
                                se_t, so_t, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                                use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                            )
                            pv_t = _pg1_pv(sl, pe_t, po_t, off_t)
                            return m_t, cl * al_t + l_t, ca * al_t + pv_t

                        buckets = [b for b in (1, 8, 16, 32) if b < sub_pg] + [sub_pg]
                        # Wave-124 (dec-rpa-w124): Pipeline _do_tail in _run_repacked_pg1
                        # (STRICT 0-ULP, 0 extra VMEM):
                        # - Overlap odd full sub-chunk PV(0) with masked tail QK(1) when rem_pg
                        #   selects the top bucket (rem_pg > prev_b), plus _full_pair for n_f_sub>=2.
                        # - Unify fallback single-sub_pg compute (has_odd_f | rem_pg>prev_b) and
                        #   trim _run_small to buckets[:-1], halving IMEM overhead so LIVERG & SH
                        #   stay well below the IMEM cliff while preserving untouched D2 B<128 SH.
                        _pg1_tail_pipe = bool(
                            _ENABLE_W124_PG1_TAIL_PIPE
                            and (len(buckets) >= 2)
                            and (
                                init_from_hoist
                                or kv_pack_bd4
                                or (max_num_tokens >= 128)
                                or (bool(_ENABLE_W137_D2_PG1) and kv_pack_dense2 and (max_num_tokens == 64))
                                or _use_sh32_bf_pg1
                            )
                        )
                        if _pg1_tail_pipe:
                            prev_b = buckets[-2]
                            if n_sub_1 == 2:
                                base_s_t = 0
                                has_odd_f = n_f_sub > 0
                                st_p = (m_c, l_c, a_c)
                            else:
                                n_fp_t = n_f_sub // 2
                                base_s_t = 2 * n_fp_t
                                has_odd_f = (n_f_sub - base_s_t) > 0
                                if _ENABLE_W125_PG1_QUAD_SH_LEAN and (n_sub_1 == 4):
                                    st_p = lax.cond(
                                        n_f_sub >= 2,
                                        lambda st_u: _full_pair(0, st_u),
                                        lambda st_u: st_u,
                                        (m_c, l_c, a_c),
                                    )
                                else:
                                    st_p = lax.fori_loop(0, n_fp_t, _full_pair, (m_c, l_c, a_c))
                            is_pt = has_odd_f & (rem_pg > prev_b)

                            def _do_pt(st_in):
                                cm, cl, ca = st_in
                                off0 = base_s_t * sub_tok_1
                                off1 = (base_s_t + 1) * sub_tok_1
                                end_p_t = (base_s_t + 2) * sub_pg

                                @pl.when(cur_pg_u < end_p_t)
                                def _zp_pt():
                                    _zero_pages_u32(sl, cur_pg_u, end_p_t)

                                se0, so0 = _pg1_qk(sl, q_c, off0, sub_tok_1, False)
                                m0, al0, pe0, po0, l0 = _bd4_softmax_reduce(
                                    se0, so0, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                                    use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                )
                                se1, so1 = _pg1_qk(sl, q_c, off1, rem_tok, True)
                                pv0 = _pg1_pv(sl, pe0, po0, off0)
                                m1, al1, pe1, po1, l1 = _bd4_softmax_reduce(
                                    se1, so1, m0, exp2_scale, sub_hw_1, q_grp_out_rows,
                                    use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                )
                                pv1 = _pg1_pv(sl, pe1, po1, off1)
                                cl0 = cl * al0 + l0
                                ca0 = ca * al0 + pv0
                                return m1, cl0 * al1 + l1, ca0 * al1 + pv1

                            def _do_ot(st_in):
                                do_big0 = has_odd_f | (rem_pg > prev_b)
                                base_p_0 = base_s_t * sub_pg
                                off0 = base_s_t * sub_tok_1

                                def _run_big0(st_b):
                                    cm, cl, ca = st_b
                                    end_p_0 = base_p_0 + sub_pg

                                    @pl.when(cur_pg_u < end_p_0)
                                    def _zp_big0():
                                        _zero_pages_u32(sl, cur_pg_u, end_p_0)

                                    le0 = jnp.where(has_odd_f, jnp.int32(sub_tok_1), rem_tok)
                                    se_t, so_t = _pg1_qk(sl, q_c, off0, le0, True)
                                    m_t, al_t, pe_t, po_t, l_t = _bd4_softmax_reduce(
                                        se_t, so_t, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                    )
                                    pv_t = _pg1_pv(sl, pe_t, po_t, off0)
                                    return m_t, cl * al_t + l_t, ca * al_t + pv_t

                                st_t = lax.cond(do_big0, _run_big0, lambda s_: s_, st_in)
                                small_b = buckets[:-1]

                                def _run_small(st_r):
                                    off_r = n_f_sub * sub_tok_1
                                    base_p_r = n_f_sub * sub_pg

                                    def _do_sb(w_b: int, st_b):
                                        if w_b > 1:

                                            @pl.when(cur_pg_u < base_p_r + w_b)
                                            def _zp_sb():
                                                _zero_pages_u32(sl, cur_pg_u, base_p_r + w_b)

                                        return _pg1_run_bucket(sl, q_c, off_r, w_b, rem_tok, st_b)

                                    def _disp_sb(idx_b, st_b):
                                        w_b = small_b[idx_b]
                                        if idx_b == len(small_b) - 1:
                                            return _do_sb(w_b, st_b)
                                        return lax.cond(
                                            rem_pg <= w_b,
                                            lambda s_: _do_sb(w_b, s_),
                                            lambda s_: _disp_sb(idx_b + 1, s_),
                                            st_b,
                                        )

                                    return _disp_sb(0, st_r)

                                return lax.cond(
                                    (rem_tok > 0) & (rem_pg <= prev_b),
                                    _run_small,
                                    lambda s_: s_,
                                    st_t,
                                )

                            if (
                                bool(_ENABLE_W166_LC10_PG1_PT16)
                                and init_from_hoist
                                and kv_pack_bd4
                                and (sub_pg == 32)
                                and (prev_b == 16)
                                and (40 <= _pps_rg < 64)
                            ):
                                # Wave-166 (dec-rpa-w166, STRICT 0-ULP): Pipeline PV(0, 32) || QK(1, 16)
                                # for 32+(9..16) page tails (e.g. 24K = 48 pages) on TP=16 BD4 20K..31.5K
                                # (flips 24K UNIF +3.00% -> -8.81% [-2.984ms, 15/15], SKEW -15.75%,
                                # B=384 -6.16%..-31.95%; +0.0KB isolation on 16K, >=32K, SH*, D2).
                                is_pt16 = has_odd_f & (rem_pg > 8) & (rem_pg <= 16)

                                def _do_pt16(st_in):
                                    cm, cl, ca = st_in
                                    off0 = base_s_t * sub_tok_1
                                    off1 = (base_s_t + 1) * sub_tok_1
                                    end_p_16 = (base_s_t + 1) * sub_pg + 16

                                    @pl.when(cur_pg_u < end_p_16)
                                    def _zp_pt16():
                                        _zero_pages_u32(sl, cur_pg_u, end_p_16)

                                    se0, so0 = _pg1_qk(sl, q_c, off0, sub_tok_1, False)
                                    m0, al0, pe0, po0, l0 = _bd4_softmax_reduce(
                                        se0, so0, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                    )
                                    w_tok_16 = 16 * page_size
                                    w_hw_16 = w_tok_16 // 2
                                    k0_16, k1_16 = _load_bkv_bd4_pair_parts(
                                        bkv_vmem_ref, sl, off1, w_tok_16, kind="k",
                                        page_size=page_size, interpret_mode=interpret_mode,
                                    )
                                    se1, so1 = _bd4_logits_split(
                                        q_c, jnp.concatenate([k0_16, k1_16], axis=0), 1, w_hw_16
                                    )
                                    ce_16 = _bd4_c_even_iota(0, w_hw_16, q_grp_out_rows)
                                    se1 = jnp.where(ce_16 < rem_tok, se1, _MASK_LOGIT)
                                    so1 = jnp.where((ce_16 + 1) < rem_tok, so1, _MASK_LOGIT)
                                    pv0 = _pg1_pv(sl, pe0, po0, off0)
                                    m1, al1, pe1, po1, l1 = _bd4_softmax_reduce(
                                        se1, so1, m0, exp2_scale, w_hw_16, q_grp_out_rows,
                                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                    )
                                    v0_16, v1_16 = _load_bkv_bd4_pair_parts(
                                        bkv_vmem_ref, sl, off1, w_tok_16, kind="v",
                                        page_size=page_size, interpret_mode=interpret_mode,
                                    )
                                    p_bd_16 = jnp.concatenate([pe1, po1], axis=0)
                                    if cast_pv_bf16 and p_bd_16.dtype != jnp.bfloat16:
                                        p_bd_16 = p_bd_16.astype(jnp.bfloat16)
                                    o_bd_16 = jnp.matmul(
                                        p_bd_16,
                                        jnp.concatenate([v0_16, v1_16], axis=0),
                                        preferred_element_type=jnp.float32,
                                    )
                                    pv1 = o_bd_16[:8] + _roll_lanes_fast(
                                        o_bd_16[8:], 64, interpret_mode=interpret_mode
                                    )
                                    if v_scale is not None and v_scale_val != 1.0:
                                        pv1 = pv1 * v_scale_val
                                    cl0 = cl * al0 + l0
                                    ca0 = ca * al0 + pv0
                                    return m1, cl0 * al1 + l1, ca0 * al1 + pv1

                                return lax.cond(
                                    is_pt16,
                                    _do_pt16,
                                    lambda s_: lax.cond(is_pt, _do_pt, _do_ot, s_),
                                    st_p,
                                )
                            return lax.cond(is_pt, _do_pt, _do_ot, st_p)

                        st_t = lax.fori_loop(0, n_f_sub, _full_sub_t, (m_c, l_c, a_c))

                        def _run_rem_bucket(st_in):
                            off_r = n_f_sub * sub_tok_1
                            base_p_r = n_f_sub * sub_pg

                            def _do_b(w_b: int, st_b):
                                if w_b > 1:

                                    @pl.when(cur_pg_u < base_p_r + w_b)
                                    def _zp_b():
                                        _zero_pages_u32(sl, cur_pg_u, base_p_r + w_b)

                                if w_b == sub_pg:
                                    cm, cl, ca = st_b
                                    se_t, so_t = _pg1_qk(sl, q_c, off_r, rem_tok, True)
                                    m_t, al_t, pe_t, po_t, l_t = _bd4_softmax_reduce(
                                        se_t, so_t, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                                        use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                                    )
                                    pv_t = _pg1_pv(sl, pe_t, po_t, off_r)
                                    return m_t, cl * al_t + l_t, ca * al_t + pv_t
                                return _pg1_run_bucket(sl, q_c, off_r, w_b, rem_tok, st_b)

                            def _dispatch_b(idx_b, st_b):
                                w_b = buckets[idx_b]
                                if idx_b == len(buckets) - 1:
                                    return _do_b(w_b, st_b)
                                return lax.cond(
                                    rem_pg <= w_b,
                                    lambda s_: _do_b(w_b, s_),
                                    lambda s_: _dispatch_b(idx_b + 1, s_),
                                    st_b,
                                )

                            return _dispatch_b(0, st_in)

                        return lax.cond(rem_tok > 0, _run_rem_bucket, lambda s_: s_, st_t)

                    n_act_sub = cdiv(cur_pg_u, sub_pg)
                    end_pg = n_act_sub * sub_pg
                    if not cfg.no_tail_san:

                        @pl.when(cur_pg_u > 0)
                        def _san_lp1():
                            lp = cur_pg_u - 1
                            _sanitize_page_u32(
                                sl, lp, 0, jnp.clip(loc_end_u - lp * page_size, 0, page_size)
                            )

                    @pl.when(cur_pg_u < end_pg)
                    def _zp_p1():
                        _zero_pages_u32(sl, cur_pg_u, end_pg)

                    def _tail_sub(si_t, st_u):
                        cm, cl, ca = st_u
                        off_t = si_t * sub_tok_1
                        le_t = jnp.clip(loc_end_u - off_t, 0, sub_tok_1)
                        se_t, so_t = _pg1_qk(sl, q_c, off_t, le_t, True)
                        m_t, al_t, pe_t, po_t, l_t = _bd4_softmax_reduce(
                            se_t, so_t, cm, exp2_scale, sub_hw_1, q_grp_out_rows,
                            use_page_reduce=True, pre_scaled_q=_rg_qsc, cast_bf16=cast_pv_bf16,
                        )
                        pv_t = _pg1_pv(sl, pe_t, po_t, off_t)
                        return m_t, cl * al_t + l_t, ca * al_t + pv_t

                    return lax.fori_loop(0, n_act_sub, _tail_sub, (m_c, l_c, a_c))

                m_n, l_n, a_n = lax.cond(is_full, _do_full, _do_tail, None)
                if _pg1_use_4w:

                    @pl.when(is_last_f)
                    def _fin_p1():
                        q_rf, _, kvl_f, _, _, _, _ = seq_info(seq)
                        o_vmem_ref[q_rf] = finalize_out(l_n, a_n)
                        enqueue_kv_write(
                            seq, q_rf, jnp.bool_(True), kvl_f, sl, loc_end_4w - 1,
                            slot_pg_off=0, slot_pg_cap=pg1_blk_pg,
                        )
                elif _pg1_lean_sh:

                    @pl.when(is_last_f)
                    def _fin_p1():
                        q_rf, act_rf, kvl_f, _, re_rf, tpg_rf, _ = seq_info(seq)
                        _, e_re_f = _rg_eff_pg_tok(tpg_rf, re_rf)
                        eff_re_f = jnp.where((s_i < n_seqs) & act_rf, e_re_f, jnp.int32(0))
                        loc_end_f = jnp.clip(eff_re_f - b_i * blk_tok_1, 0, blk_tok_1)
                        o_vmem_ref[q_rf] = finalize_out(l_n, a_n)
                        enqueue_kv_write(
                            seq, q_rf, jnp.bool_(True), kvl_f, sl, loc_end_f - 1,
                            slot_pg_off=0, slot_pg_cap=pg1_blk_pg,
                        )
                else:
                    is_last = act_r & (b_i + 1 == cdiv(eff_pg, pg1_blk_pg))

                    @pl.when(is_last)
                    def _fin_p1():
                        o_vmem_ref[q_r] = finalize_out(l_n, a_n)
                        enqueue_kv_write(
                            seq, q_r, jnp.bool_(True), kvl, sl, loc_end - 1,
                            slot_pg_off=0, slot_pg_cap=pg1_blk_pg,
                        )

                if _is_pow2(num_slots):
                    nxt_sl = (sl + 1) & (num_slots - 1)
                    nxt_fsl = (fut_sl + 1) & (num_slots - 1)
                else:
                    nxt_sl = jnp.where(sl == num_slots - 1, jnp.int32(0), sl + 1)
                    nxt_fsl = jnp.where(fut_sl == num_slots - 1, jnp.int32(0), fut_sl + 1)
                return m_n, l_n, a_n, q_c, nxt_sl, nxt_fsl

            _q_z1 = jnp.zeros((16 if kv_pack_bd4 else q_head_rows, 128), jnp.bfloat16)
            _st_z1 = jnp.zeros((q_grp_out_rows, 128), jnp.float32)
            lax.fori_loop(
                0,
                tot_steps_1,
                _pg1_step,
                (_st_z1, _st_z1, _st_z1, _q_z1, jnp.int32(0), jnp.int32(ahead_rg % num_slots)),
            )

        if _use_pg1_always:
            _run_repacked_pg1(grp_sz * blk_pg, 8 if _use_sh32_bf_pg1 else blk_pg)
        elif _use_pg1_repack:
            @pl.when(~_batch_has_dead)
            def _pipe_uniform():
                if _can_cache_rg_sched:
                    @pl.when((ful_hoist_smem[1] & jnp.int32(1)) == 0)
                    def _build_u_cached():
                        if _fast_dead_scan:
                            written_cnt_smem_ref[1] = 0
                            lax.fori_loop(0, n_grp, _build_one_grp, jnp.bool_(False))
                        ful_hoist_smem[1] = jnp.int32(1)
                elif _fast_dead_scan:
                    written_cnt_smem_ref[1] = 0
                    lax.fori_loop(0, n_grp, _build_one_grp, jnp.bool_(False))
                _run_ring_pipeline(False)

            @pl.when(_batch_has_dead)
            def _pipe_mixed():
                _run_repacked_pg1(grp_sz * blk_pg, blk_pg)
        elif _skip0_en:
            @pl.when(~_batch_has_dead)
            def _pipe_uniform():
                _run_ring_pipeline(False)

            @pl.when(_batch_has_dead)
            def _pipe_mixed():
                _run_ring_pipeline(True)
        else:
            _run_ring_pipeline(False)

    if cfg.shared_group_size > 0 or cfg.loop_kind == "shared16":
        group = cfg.shared_group_size or 16
        ahead_sh = num_slots - 1
        meta_base_sh = _eff_ful_meta_base
        priv_smem_cap = written_cnt_smem_ref.shape[0] - meta_base_sh
        pps_in_kern = num_page_indices // max_num_seqs
        use_flat_priv = (
            probe != "nocompute"
            and priv_smem_cap >= 4 * group * cdiv(max(pps_in_kern, 1), max_ring_pages)
        )

        if use_hoist_kv:
            precompute_hoisted_new_kv()

        # Every row keeps independent FP32 online-softmax state. Only equal
        # complete physical pages can feed the group's QK and PV operations.
        # Unpack K before QK and V after exp2 in 8-bit VREGs (4x smaller than
        # uint32) and slice large shared Q batches (shared32/64) into 256-row
        # chunks without an inner K/state RMW loop.
        def _q_deq_only_fp8(q_bf16):
            q_amax = jnp.max(jnp.abs(q_bf16.astype(jnp.float32)), axis=1, keepdims=True)
            return _broadcast_minor_128(
                jnp.where(
                    q_amax == 0.0,
                    jnp.float32(1.0),
                    q_amax * jnp.float32(1.0 / 448.0),
                )
            )

        def _quant_q_tile_fp8(q_bf16):
            q_f32 = q_bf16.astype(jnp.float32)
            q_amax = jnp.max(jnp.abs(q_f32), axis=1, keepdims=True)
            q_gain = jnp.where(
                q_amax == 0.0,
                jnp.float32(1.0),
                jnp.float32(448.0) / jnp.maximum(q_amax, jnp.float32(1e-12)),
            )
            q_deq = jnp.where(
                q_amax == 0.0,
                jnp.float32(1.0),
                q_amax * jnp.float32(1.0 / 448.0),
            )
            q_gain_128 = _broadcast_minor_128(q_gain)
            q_deq_128 = _broadcast_minor_128(q_deq)
            q_in = (q_f32 * q_gain_128).astype(jnp.float8_e4m3fn)
            return q_in, q_gain_128, q_deq_128

        def _accum_shared_or_priv(
            q,
            head_offset,
            slot,
            mask_valid,
            valid,
            *,
            active_heads=None,
            q_exp2_sc=None,
            blk_width: int | None = None,
            vmem_sanitized: bool = False,
            q_vmem_row=None,
            q_heads: int | None = None,
            q_in_vmem_ref=None,
            q_deq_vmem_ref=None,
        ):
            eff_width = max_ring_rows if blk_width is None else blk_width
            heads = q.shape[0] if q_heads is None else q_heads
            use_fp8_pv = cfg.shared_fp8_qkpv or cfg.shared_fp8_pv_only
            if q_vmem_row is not None:
                q_tile = 512
            elif kv_pack_bd4 and heads >= 16:
                tgt_q_tile = cfg.shared_q_tile * 2
                q_tile = tgt_q_tile if heads > tgt_q_tile else heads
            else:
                q_tile = cfg.shared_q_tile if heads > cfg.shared_q_tile else heads
            valid_arg = valid if (mask_valid and not vmem_sanitized) else None
            # Direct non-split matmul/softmax beats 2-half shsplit across DENSE2 and BD4
            # shared blocks (-4% to -11% at B=8/16/64) by halving matmul/exp2/VMEM reads.
            use_split_bd4 = False
            use_split = False

            def _accum_q_tile(q0, *, q_tile_in=None, eff_sc_in=None):
                q_w = q_tile if (q_vmem_row is not None) else min(q_tile, heads - q0)
                if q_tile_in is not None:
                    q_s = q_tile_in
                elif q_w == heads:
                    q_s = q
                else:
                    q_s = q[q0 : q0 + q_w]
                if kv_pack_bd4:
                    q_s = _to_bd4_q(q_s)
                    n_seq_t = q_s.shape[0] // 16
                    out_w = n_seq_t * 8
                    out_off = q0 // 2 if q_head_rows == 16 else q0
                    lanes = pl.ds(head_offset + out_off, out_w)
                    eff_sc = (
                        eff_sc_in
                        if eff_sc_in is not None
                        else (
                            q_exp2_sc[out_off : out_off + out_w]
                            if q_exp2_sc is not None
                            else jnp.float32(exp2_scale)
                        )
                    )
                    if (
                        not use_split_bd4
                        and (not mask_valid or n_seq_t >= 32)
                        and cfg.sh_sub_chunk > 0
                        and (eff_width % cfg.sh_sub_chunk) == 0
                        and eff_width > cfg.sh_sub_chunk
                    ):
                        sub_w = cfg.sh_sub_chunk
                        width_s = sub_w // 2
                        cur_m = state_vmem_ref[0, lanes, :]
                        cur_l = state_vmem_ref[1, lanes, :]
                        cur_a = state_vmem_ref[2, lanes, :]
                        use_f128_sh = cfg.fold_128 and (width_s >= 128) and (width_s % 128 == 0)
                        use_fcol_sh = cfg.fold_col and use_f128_sh
                        eff_sc_w = (
                            _broadcast_minor_128_any(eff_sc, width_s)
                            if ((q_exp2_sc is not None or eff_sc_in is not None) and not use_fcol_sh)
                            else eff_sc
                        )
                        for sub_off in range(0, eff_width, sub_w):
                            k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w, kind="k", valid_tokens=valid_arg)
                            s_e, s_o = _bd4_logits_split(q_s, k_pair, n_seq_t, width_s)
                            if mask_valid:
                                c_e = _bd4_c_even_iota(sub_off, width_s, out_w)
                                c_o = c_e + 1
                                s_e = jnp.where(c_e < valid, s_e, _MASK_LOGIT)
                                s_o = jnp.where(c_o < valid, s_o, _MASK_LOGIT)
                            s_mx = jnp.maximum(s_e, s_o)
                            blk_max = jnp.max(
                                _fold128_op(s_mx, jnp.maximum) if use_f128_sh else s_mx,
                                axis=1,
                                keepdims=True,
                            )
                            blk_m_128 = _broadcast_minor_128(blk_max)
                            m_s = jnp.maximum(cur_m, blk_m_128)
                            alpha_s = jnp.exp2((cur_m - m_s) * eff_sc)
                            if use_fp8_pv:
                                ref_m_128 = blk_m_128
                                beta_s = jnp.exp2((blk_m_128 - m_s) * eff_sc)
                                l_scale = beta_s
                                pv_scale = beta_s * jnp.float32(v_scale_val / 448.0)
                            else:
                                ref_m_128 = m_s
                                l_scale = jnp.float32(1.0)
                                pv_scale = jnp.float32(v_scale_val)
                            if use_fcol_sh:
                                p_xe, l_xe = _exp2_fold_col(s_e, ref_m_128, eff_sc)
                                p_xo, l_xo = _exp2_fold_col(s_o, ref_m_128, eff_sc)
                                l_tot = l_xe + l_xo
                            elif use_f128_sh:
                                m_1 = ref_m_128[:, :1]
                                sc_1 = (
                                    eff_sc[:, :1]
                                    if (q_exp2_sc is not None or eff_sc_in is not None)
                                    else eff_sc
                                )
                                p_xe = jnp.exp2((s_e - m_1) * sc_1)
                                p_xo = jnp.exp2((s_o - m_1) * sc_1)
                                l_tot = _fold128_op(p_xe + p_xo, jnp.add)
                            else:
                                ref_m_w = _broadcast_minor_128_any(ref_m_128, width_s)
                                p_xe = jnp.exp2((s_e - ref_m_w) * eff_sc_w)
                                p_xo = jnp.exp2((s_o - ref_m_w) * eff_sc_w)
                                l_tot = jnp.sum(
                                    (p_xe + p_xo).reshape(out_w, width_s // 128, 128), axis=1
                                )
                            p_bd = jnp.concatenate(
                                [
                                    p_xe.reshape(n_seq_t, 8, width_s),
                                    p_xo.reshape(n_seq_t, 8, width_s),
                                ],
                                axis=1,
                            ).reshape(n_seq_t * 16, width_s)
                            if use_fp8_pv:
                                p_dot = (p_bd * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                            elif cast_pv_bf16:
                                p_dot = p_bd.astype(jnp.bfloat16)
                            else:
                                p_dot = p_bd
                            v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w, kind="v", valid_tokens=valid_arg)
                            o_bd = jnp.matmul(
                                p_dot, v_pair, preferred_element_type=jnp.float32
                            ).reshape(n_seq_t, 2, 8, 128)
                            o_odd = _roll_lanes_fast(
                                o_bd[:, 1].reshape(out_w, 128),
                                64,
                                interpret_mode=interpret_mode,
                            ).reshape(n_seq_t, 8, 128)
                            pv_s = (o_bd[:, 0] + o_odd).reshape(out_w, 128)
                            cur_m = m_s
                            cur_l = cur_l * alpha_s + l_tot * l_scale
                            cur_a = cur_a * alpha_s + pv_s * pv_scale
                        state_vmem_ref[0, lanes, :] = cur_m
                        state_vmem_ref[1, lanes, :] = cur_l
                        state_vmem_ref[2, lanes, :] = cur_a
                        return
                    if use_split_bd4:
                        width_s = max_ring_rows // 4
                        k01, k23 = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref,
                            slot,
                            0,
                            max_ring_rows,
                            kind="k",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        s_e0, s_o0 = _bd4_logits_split(q_s, k01, n_seq_t, width_s)
                        s_e1, s_o1 = _bd4_logits_split(q_s, k23, n_seq_t, width_s)
                        m01 = jnp.maximum(s_e0, s_o0)
                        m23 = jnp.maximum(s_e1, s_o1)
                        blk_max = jnp.maximum(
                            jnp.max(
                                _fold128_op(m01, jnp.maximum)
                                if (cfg.fold_128 and width_s >= 128 and width_s % 128 == 0)
                                else m01,
                                axis=1,
                                keepdims=True,
                            ),
                            jnp.max(
                                _fold128_op(m23, jnp.maximum)
                                if (cfg.fold_128 and width_s >= 128 and width_s % 128 == 0)
                                else m23,
                                axis=1,
                                keepdims=True,
                            ),
                        )
                    else:
                        width_s = eff_width // 2
                        k_pair = _bkv_fp8_chunk(
                            slot, 0, eff_width, kind="k", valid_tokens=valid_arg
                        )
                        s_e, s_o = _bd4_logits_split(q_s, k_pair, n_seq_t, width_s)
                        if mask_valid:
                            c_e = _bd4_c_even_iota(0, width_s, out_w)
                            c_o = c_e + 1
                            s_e = jnp.where(c_e < valid, s_e, _MASK_LOGIT)
                            s_o = jnp.where(c_o < valid, s_o, _MASK_LOGIT)
                        s_mx = jnp.maximum(s_e, s_o)
                        blk_max = jnp.max(
                            _fold128_op(s_mx, jnp.maximum)
                            if (cfg.fold_128 and width_s >= 128 and width_s % 128 == 0)
                            else s_mx,
                            axis=1,
                            keepdims=True,
                        )
                    blk_m_128 = _broadcast_minor_128(blk_max)
                    old_m = state_vmem_ref[0, lanes, :]
                    m = jnp.maximum(old_m, blk_m_128)
                    alpha = jnp.exp2((old_m - m) * eff_sc)
                    use_f128_sh = cfg.fold_128 and (width_s >= 128) and (width_s % 128 == 0)
                    use_fcol_sh = cfg.fold_col and use_f128_sh
                    eff_sc_w = (
                        _broadcast_minor_128_any(eff_sc, width_s)
                        if ((q_exp2_sc is not None or eff_sc_in is not None) and not use_fcol_sh)
                        else eff_sc
                    )
                    if use_fp8_pv:
                        ref_m_128 = blk_m_128
                        beta = jnp.exp2((blk_m_128 - m) * eff_sc)
                        l_scale = beta
                        pv_scale = beta * jnp.float32(v_scale_val / 448.0)
                    else:
                        ref_m_128 = m
                        l_scale = jnp.float32(1.0)
                        pv_scale = jnp.float32(v_scale_val)
                    ref_m_w = (
                        None
                        if use_fcol_sh
                        else _broadcast_minor_128_any(ref_m_128, width_s)
                    )

                    def _pv_bd4_half(s_xe, s_xo, v_blk):
                        if use_fcol_sh:
                            p_xe, l_xe = _exp2_fold_col(s_xe, ref_m_128, eff_sc)
                            p_xo, l_xo = _exp2_fold_col(s_xo, ref_m_128, eff_sc)
                            l_tot = l_xe + l_xo
                        elif use_f128_sh:
                            m_1 = ref_m_128[:, :1]
                            sc_1 = (
                                eff_sc[:, :1]
                                if (q_exp2_sc is not None or eff_sc_in is not None)
                                else eff_sc
                            )
                            p_xe = jnp.exp2((s_xe - m_1) * sc_1)
                            p_xo = jnp.exp2((s_xo - m_1) * sc_1)
                            l_tot = _fold128_op(p_xe + p_xo, jnp.add)
                        else:
                            p_xe = jnp.exp2((s_xe - ref_m_w) * eff_sc_w)
                            p_xo = jnp.exp2((s_xo - ref_m_w) * eff_sc_w)
                            if width_s >= 128 and width_s % 128 == 0:
                                l_tot = jnp.sum(
                                    (p_xe + p_xo).reshape(out_w, width_s // 128, 128),
                                    axis=1,
                                )
                            else:
                                l_tot = _broadcast_minor_128(
                                    jnp.sum(p_xe + p_xo, axis=1, keepdims=True)
                                ) * jnp.float32(1.0 / 128.0)
                        p_bd = jnp.concatenate(
                            [
                                p_xe.reshape(n_seq_t, 8, width_s),
                                p_xo.reshape(n_seq_t, 8, width_s),
                            ],
                            axis=1,
                        ).reshape(n_seq_t * 16, width_s)
                        if use_fp8_pv:
                            p_dot = (p_bd * jnp.float32(448.0)).astype(
                                jnp.float8_e4m3fn
                            )
                        elif cast_pv_bf16:
                            p_dot = p_bd.astype(jnp.bfloat16)
                        else:
                            p_dot = p_bd
                        o_bd = jnp.matmul(
                            p_dot, v_blk, preferred_element_type=jnp.float32
                        ).reshape(n_seq_t, 2, 8, 128)
                        o_odd = _roll_lanes_fast(
                            o_bd[:, 1].reshape(out_w, 128),
                            64,
                            interpret_mode=interpret_mode,
                        ).reshape(n_seq_t, 8, 128)
                        return l_tot, (o_bd[:, 0] + o_odd).reshape(out_w, 128)

                    if use_split_bd4:
                        v01, v23 = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref,
                            slot,
                            0,
                            max_ring_rows,
                            kind="v",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        l01, pv01 = _pv_bd4_half(s_e0, s_o0, v01)
                        l23, pv23 = _pv_bd4_half(s_e1, s_o1, v23)
                        l_add = (l01 + l23) * l_scale
                        pv = pv01 + pv23
                    else:
                        v_pair = _bkv_fp8_chunk(
                            slot, 0, eff_width, kind="v", valid_tokens=valid_arg
                        )
                        l_sum, pv = _pv_bd4_half(s_e, s_o, v_pair)
                        l_add = l_sum * l_scale
                    state_vmem_ref[0, lanes, :] = m
                    state_vmem_ref[1, lanes, :] = (
                        state_vmem_ref[1, lanes, :] * alpha + l_add
                    )
                    state_vmem_ref[2, lanes, :] = (
                        state_vmem_ref[2, lanes, :] * alpha + pv * pv_scale
                    )
                    return

                lanes = (
                    pl.ds(head_offset, q_w)
                    if q_w == heads
                    else (
                        pl.ds(pl.multiple_of(head_offset + q0, q_w), q_w)
                        if q_vmem_row is not None
                        else pl.ds(head_offset + q0, q_w)
                    )
                )
                eff_sc = (
                    eff_sc_in
                    if eff_sc_in is not None
                    else (
                        (q_exp2_sc if q_w == heads else q_exp2_sc[q0 : q0 + q_w])
                        if q_exp2_sc is not None
                        else jnp.float32(exp2_scale)
                    )
                )

                if (
                    not use_split
                    and (not mask_valid or q_w >= 256)
                    and cfg.sh_sub_chunk > 0
                    and (eff_width % cfg.sh_sub_chunk) == 0
                    and eff_width > cfg.sh_sub_chunk
                ):
                    sub_w = cfg.sh_sub_chunk
                    cur_m = state_vmem_ref[0, lanes, :]
                    cur_l = state_vmem_ref[1, lanes, :]
                    cur_a = state_vmem_ref[2, lanes, :]
                    def _sub_fp8_body(si, st_acc):
                        c_m, c_l, c_a = st_acc
                        sub_off = si * sub_w
                        k_sub = _bkv_fp8_chunk(slot, sub_off, sub_w, kind="k", valid_tokens=valid_arg)
                        s_sub = jnp.matmul(q_s, k_sub.T, preferred_element_type=jnp.float32)
                        if mask_valid:
                            valid_col = _col_iota(sub_off, sub_w, q_w) < valid
                            s_sub = jnp.where(valid_col, s_sub, _MASK_LOGIT)
                        blk_mx_s = jnp.max(
                            _fold128_op(s_sub, jnp.maximum) if cfg.fold_128 else s_sub,
                            axis=1,
                            keepdims=True,
                        )
                        blk_m_s = _broadcast_minor_128(blk_mx_s)
                        m_s = jnp.maximum(c_m, blk_m_s)
                        alpha_s = jnp.exp2((c_m - m_s) * eff_sc)
                        if use_fp8_pv:
                            ref_s = blk_m_s
                            beta_s = jnp.exp2((blk_m_s - m_s) * eff_sc)
                            l_sc_s = beta_s
                            pv_sc_s = beta_s * jnp.float32(v_scale_val / 448.0)
                        else:
                            ref_s = m_s
                            l_sc_s = jnp.float32(1.0)
                            pv_sc_s = jnp.float32(v_scale_val)
                        if cfg.fold_col:
                            p_s, l_s = _exp2_fold_col(s_sub, ref_s, eff_sc)
                        elif cfg.fold_128:
                            p_s = jnp.exp2((s_sub - ref_s[:, :1]) * eff_sc)
                            l_s = _fold128_op(p_s, jnp.add)
                        else:
                            ref_sw = _broadcast_minor_128_any(ref_s, sub_w)
                            sc_sw = (
                                _broadcast_minor_128_any(eff_sc, sub_w)
                                if (q_exp2_sc is not None or eff_sc_in is not None)
                                else eff_sc
                            )
                            p_s = jnp.exp2((s_sub - ref_sw) * sc_sw)
                            l_s = jnp.sum(p_s.reshape(q_w, sub_w // 128, 128), axis=1)
                        if use_fp8_pv:
                            p_d_s = (p_s * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                        elif cast_pv_bf16:
                            p_d_s = p_s.astype(jnp.bfloat16)
                        else:
                            p_d_s = p_s
                        v_sub = _bkv_fp8_chunk(slot, sub_off, sub_w, kind="v", valid_tokens=valid_arg)
                        pv_s = jnp.matmul(p_d_s, v_sub, preferred_element_type=jnp.float32)
                        return (
                            m_s,
                            c_l * alpha_s + l_s * l_sc_s,
                            c_a * alpha_s + pv_s * pv_sc_s,
                        )

                    cur_m, cur_l, cur_a = lax.fori_loop(
                        0, eff_width // sub_w, _sub_fp8_body, (cur_m, cur_l, cur_a)
                    )
                    state_vmem_ref[0, lanes, :] = cur_m
                    state_vmem_ref[1, lanes, :] = cur_l
                    state_vmem_ref[2, lanes, :] = cur_a
                    return

                if use_split:
                    width_s = max_ring_rows // 2
                    k_e = _load_bkv_fp8_split_half(
                        bkv_vmem_ref,
                        slot,
                        0,
                        max_ring_rows,
                        kind="k",
                        odd=False,
                        page_size=page_size,
                        interpret_mode=interpret_mode,
                    )
                    s_e = jnp.matmul(q_s, k_e.T, preferred_element_type=jnp.float32)
                    k_o = _load_bkv_fp8_split_half(
                        bkv_vmem_ref,
                        slot,
                        0,
                        max_ring_rows,
                        kind="k",
                        odd=True,
                        page_size=page_size,
                        interpret_mode=interpret_mode,
                    )
                    s_o = jnp.matmul(q_s, k_o.T, preferred_element_type=jnp.float32)
                    blk_max = jnp.maximum(
                        jnp.max(s_e, axis=1, keepdims=True),
                        jnp.max(s_o, axis=1, keepdims=True),
                    )
                else:
                    width_s = eff_width
                    k = _bkv_fp8_chunk(
                        slot, 0, eff_width, kind="k", valid_tokens=valid_arg
                    )
                    scores = jnp.matmul(q_s, k.T, preferred_element_type=jnp.float32)
                    if mask_valid:
                        valid_col = _col_iota(0, eff_width, q_w) < valid
                        scores = jnp.where(valid_col, scores, _MASK_LOGIT)
                    blk_max = jnp.max(
                        _fold128_op(scores, jnp.maximum) if cfg.fold_128 else scores,
                        axis=1,
                        keepdims=True,
                    )

                blk_m_128 = _broadcast_minor_128(blk_max)
                old_m = state_vmem_ref[0, lanes, :]
                m = jnp.maximum(old_m, blk_m_128)
                alpha = jnp.exp2((old_m - m) * eff_sc)
                eff_sc_w = (
                    _broadcast_minor_128_any(eff_sc, width_s)
                    if ((q_exp2_sc is not None or eff_sc_in is not None) and not cfg.fold_col)
                    else eff_sc
                )
                if use_fp8_pv:
                    # Rescale exp2 by local block peak so max(p_local) == 1.0, keeping
                    # (p_local * 448) across full E4M3 range with zero extra max reduction.
                    ref_m_128 = blk_m_128
                    beta = jnp.exp2((blk_m_128 - m) * eff_sc)
                    l_scale = beta
                    pv_scale = beta * jnp.float32(v_scale_val / 448.0)
                else:
                    ref_m_128 = m
                    l_scale = jnp.float32(1.0)
                    pv_scale = jnp.float32(v_scale_val)

                ref_m_w = None if cfg.fold_col else _broadcast_minor_128_any(ref_m_128, width_s)

                def _pv_half(s_x: jax.Array, v_x: jax.Array) -> tuple[jax.Array, jax.Array]:
                    if cfg.fold_col:
                        p_x, l_x = _exp2_fold_col(s_x, ref_m_128, eff_sc)
                    elif cfg.fold_128:
                        p_x = jnp.exp2((s_x - ref_m_128[:, :1]) * eff_sc)
                        l_x = _fold128_op(p_x, jnp.add)
                    else:
                        p_x = jnp.exp2((s_x - ref_m_w) * eff_sc_w)
                        l_x = jnp.sum(p_x.reshape(q_w, width_s // 128, 128), axis=1)
                    if use_fp8_pv:
                        p_dot = (p_x * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    elif cast_pv_bf16:
                        p_dot = p_x.astype(jnp.bfloat16)
                    else:
                        p_dot = p_x
                    return l_x, jnp.matmul(
                        p_dot, v_x, preferred_element_type=jnp.float32
                    )

                if use_split:
                    # Evaluate even then odd halves sequentially so only one [q_w, width_s]
                    # probability tensor and one V half are live at once (-50% VREG/VMEM peak).
                    l_e, pv_e = _pv_half(
                        s_e,
                        _load_bkv_fp8_split_half(
                            bkv_vmem_ref,
                            slot,
                            0,
                            max_ring_rows,
                            kind="v",
                            odd=False,
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        ),
                    )
                    l_o, pv_o = _pv_half(
                        s_o,
                        _load_bkv_fp8_split_half(
                            bkv_vmem_ref,
                            slot,
                            0,
                            max_ring_rows,
                            kind="v",
                            odd=True,
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        ),
                    )
                    l_add = (l_e + l_o) * l_scale
                    pv = pv_e + pv_o
                else:
                    v_full = _bkv_fp8_chunk(
                        slot, 0, eff_width, kind="v", valid_tokens=valid_arg
                    )
                    l_sum, pv = _pv_half(scores, v_full)
                    l_add = l_sum * l_scale
                state_vmem_ref[0, lanes, :] = m
                state_vmem_ref[1, lanes, :] = (
                    state_vmem_ref[1, lanes, :] * alpha + l_add
                )
                state_vmem_ref[2, lanes, :] = (
                    state_vmem_ref[2, lanes, :] * alpha + pv * pv_scale
                )

            if q_vmem_row is not None:
                seqs_per_qt = q_tile // q_head_rows
                st_qt = seqs_per_qt * q_out_head_rows

                @pl.loop(0, heads // q_tile)
                def _q_tile_lp(qi):
                    q0_v = qi * q_tile

                    def _run_qt():
                        if q_in_vmem_ref is not None and q_deq_vmem_ref is not None:
                            q_in_t = q_in_vmem_ref[
                                pl.ds(pl.multiple_of(q0_v, q_tile), q_tile), :
                            ]
                            q_deq_t = q_deq_vmem_ref[
                                pl.ds(pl.multiple_of(qi * st_qt, st_qt), st_qt), :
                            ]
                            _accum_q_tile(
                                q0_v,
                                q_tile_in=q_in_t,
                                eff_sc_in=(
                                    q_deq_t
                                    if _ENABLE_W122_LEAN_CORE
                                    else (q_deq_t * jnp.float32(exp2_scale))
                                ),
                            )
                        else:
                            q_raw_t = q_vmem_ref[
                                pl.ds(q_vmem_row + qi * seqs_per_qt, seqs_per_qt), :, :
                            ].reshape(q_tile, 128)
                            if cfg.shared_fp8_qkpv:
                                q_in_t, _, q_deq_t = _quant_q_tile_fp8(q_raw_t)
                                if kv_pack_bd4 and q_head_rows == 16:
                                    q_deq_t = q_deq_t.reshape(
                                        seqs_per_qt, 2, 8, 128
                                    )[:, 0].reshape(seqs_per_qt * 8, 128)
                                _accum_q_tile(
                                    q0_v,
                                    q_tile_in=q_in_t,
                                    eff_sc_in=q_deq_t * jnp.float32(exp2_scale),
                                )
                            else:
                                _accum_q_tile(q0_v, q_tile_in=q_raw_t)

                    if active_heads is not None:
                        @pl.when(active_heads > q0_v)
                        def _run_act_qt():
                            _run_qt()
                    else:
                        _run_qt()
            else:
                for q0 in range(0, heads, q_tile):
                    if active_heads is not None and q0 > 0:

                        @pl.when(active_heads > q0)
                        def _run_active_q_tile(q0=q0):
                            _accum_q_tile(q0)

                    else:
                        _accum_q_tile(q0)

        def _accum_tail_shared_or_priv(
            q,
            head_offset,
            slot,
            valid,
            *,
            active_heads=None,
            q_exp2_sc=None,
            tight_priv: bool = False,
            n_pages=None,
            q_vmem_row=None,
            q_heads: int | None = None,
            q_in_vmem_ref=None,
            q_deq_vmem_ref=None,
        ):
            cands = (2048,)
            tail_widths = [
                w
                for w in cands
                if w < max_ring_rows and (w % page_size == 0) and (w % 128 == 0)
            ] + [max_ring_rows]
            prev_w = 0
            for tw in tail_widths:
                if prev_w == 0:
                    cond = valid <= tw
                elif tw < max_ring_rows:
                    cond = (valid > prev_w) & (valid <= tw)
                else:
                    cond = valid > prev_w

                @pl.when(cond)
                def _run_tail_w(w=tw):
                    use_san = bool(tight_priv and n_pages is not None and probe != "nocompute")
                    if use_san:
                        sanitize_slot_v2(slot, 0, valid, n_pages, w // page_size)
                    _accum_shared_or_priv(
                        q,
                        head_offset,
                        slot,
                        True,
                        valid,
                        active_heads=active_heads,
                        q_exp2_sc=q_exp2_sc,
                        blk_width=w,
                        vmem_sanitized=use_san,
                        q_vmem_row=q_vmem_row,
                        q_heads=q_heads,
                        q_in_vmem_ref=q_in_vmem_ref,
                        q_deq_vmem_ref=q_deq_vmem_ref,
                    )

                prev_w = tw

        def consume(
            q,
            head_offset,
            table_base,
            first_page,
            end_token,
            *,
            active_heads=None,
            q_exp2_sc=None,
            use_quest_smem: bool | jax.Array = False,
            quest_off: int = 0,
            q_vmem_row=None,
            q_heads: int | None = None,
            q_in_vmem_ref=None,
            q_deq_vmem_ref=None,
        ):
            n_pages = cdiv(end_token, page_size) - first_page
            n_blocks = cdiv(n_pages, max_ring_pages)

            def issue(block):
                offset = block * max_ring_pages
                count = jnp.minimum(n_pages - offset, max_ring_pages)
                start_fetch_pages(
                    table_base + first_page + offset,
                    count,
                    block % num_slots,
                    use_quest_smem=use_quest_smem,
                    quest_off=quest_off + first_page + offset,
                    pg_slot=block & 1,
                )
                if pg_hbm_buf is not None:
                    nxt_b = block + 1

                    @pl.when(nxt_b < n_blocks)
                    def _pf_c():
                        nxt_off = nxt_b * max_ring_pages
                        nxt_cnt = jnp.minimum(n_pages - nxt_off, max_ring_pages)
                        prefetch_fetch_pages(
                            table_base + first_page + nxt_off,
                            nxt_cnt,
                            use_quest_smem=use_quest_smem,
                            pg_slot=nxt_b & 1,
                        )

            _w119_sh_c16k_c = (
                bool(_ENABLE_SH_C16K_W119)
                and cfg.loop_kind.startswith("shared")
                and (cfg.chunk_sz == 16384)
                and (cfg.max_ring_pages == 32)
                and (cfg.sh_sub_chunk == 4 * page_size)
            )
            _w125_sh_c16k_c4k = (
                bool(_ENABLE_W125_PG1_QUAD_SH_LEAN)
                and cfg.loop_kind.startswith("shared")
                and (cfg.chunk_sz == 16384)
                and (cfg.max_ring_pages == 32)
                and (cfg.sh_sub_chunk == 8 * page_size)
            )
            if _w119_sh_c16k_c or _w125_sh_c16k_c4k or _w120_sh_u8_u16:

                @pl.loop(0, ahead_sh)
                def _init_cons_lp(_bi):
                    @pl.when(_bi < n_blocks)
                    def _():
                        issue(_bi)

            else:
                for b_init in range(ahead_sh):

                    @pl.when(b_init < n_blocks)
                    def _(bi=b_init):
                        issue(jnp.int32(bi))

            _use_d2_shfp8_kvsplit = (
                (probe != "nocompute")
                and (not kv_pack_bd4)
                and kv_pack_dense2
                and cfg.shared_fp8_qkpv
                and cfg.fold_col
                and cfg.fold_128
                and (ahead_sh >= 1)
                and (q_out_head_rows == q_head_rows)
                and (q_vmem_row is not None)
                and (q_in_vmem_ref is not None)
                and (q_deq_vmem_ref is not None)
                and (
                    (q_heads == 1024)
                    or (
                        (max_num_tokens <= 512)
                        and (head_offset == 0)
                        and (q_heads is not None)
                        and (q_heads > 1024)
                        and (q_heads % 1024 == 0)
                    )
                )
                and (cfg.sh_sub_chunk > 0)
                and (max_ring_rows % cfg.sh_sub_chunk == 0)
                and (max_ring_rows > cfg.sh_sub_chunk)
            )
            _bd4_has_sub = (
                cfg.sh_sub_chunk > 0
                and (max_ring_rows % cfg.sh_sub_chunk == 0)
                and max_ring_rows > cfg.sh_sub_chunk
            )
            _bd4_sub_w = cfg.sh_sub_chunk if _bd4_has_sub else max_ring_rows
            _use_bd4_shfp8_2qt_b128 = (
                (probe != "nocompute")
                and kv_pack_bd4
                and cfg.shared_fp8_qkpv
                and cfg.fold_col
                and cfg.fold_128
                and (ahead_sh >= 1)
                and (
                    (max_num_tokens in (128, 256))
                    or (max_num_tokens == 64 and _bd4_sub_w <= 4096)
                    # Wave-162 (dec-rpa-w162, STRICT 0-ULP): Extend 2QT to TP=16 BD4 B=512 shfp8
                    # SH64 (6/6 silicon wins -0.11%..-0.78% + W195 E2E c128k +0.51% tot/c,
                    # +0.57% steady, -0.13ms ITL, -0.21ms TPOT; keeps SH32 & B=384 off).
                    or (max_num_tokens == 512 and cfg.shared_group_size == 64 and _bd4_sub_w <= 4096)
                )
                and (dq == 1)
                and (q is not None)
                and (q_vmem_row is None)
                and (q_out_head_rows == 8)
                and (q.shape[0] <= cfg.shared_q_tile * 2)
                and (q.shape[0] >= 32)
                and ((q.shape[0] // q_head_rows) >= 4)
                and ((q.shape[0] // q_head_rows) % 2 == 0)
                and (q_exp2_sc is not None)
                and ((_bd4_sub_w // 2) >= 128)
                and (((_bd4_sub_w // 2) % 128) == 0)
            )
            _use_bd4_shfp8_sh128_2x32 = (
                (probe != "nocompute")
                and kv_pack_bd4
                and cfg.shared_fp8_qkpv
                and cfg.fold_col
                and cfg.fold_128
                and (ahead_sh >= 1)
                and (max_num_tokens <= 512)
                and (dq == 1)
                and (q is None)
                and (q_vmem_row is not None)
                and (q_in_vmem_ref is not None)
                and (q_deq_vmem_ref is not None)
                and (q_out_head_rows == 8)
                and (q_head_rows in (8, 16))
                and (head_offset == 0)
                and (q_heads is not None)
                and ((q_heads // q_head_rows) in ((128, 256) if bool(_ENABLE_W131_D2_8QT_BD4_SH256) else (128,)))
                and ((_bd4_sub_w // 2) >= 128)
                and (((_bd4_sub_w // 2) % 128) == 0)
            )
            _use_d2_sh32_m512 = (
                bool(_ENABLE_W165_D2_SH32_M512)
                and (probe != "nocompute")
                and (not kv_pack_bd4)
                and kv_pack_dense2
                and cfg.shared_fp8_qkpv
                and cfg.fold_col
                and cfg.fold_128
                and (ahead_sh >= 1)
                and (dq == 1)
                and (cfg.shared_group_size == 32)
                and (q_out_head_rows == q_head_rows)
                and (q_vmem_row is not None)
                and (q_in_vmem_ref is not None)
                and (q_deq_vmem_ref is not None)
                and (q_heads == 512)
                and (head_offset == 0)
                and (cfg.sh_sub_chunk > 0)
                and (max_ring_rows == 2 * cfg.sh_sub_chunk)
                and (max_num_tokens in (64, 128, 256, 384, 512))
            )
            if _use_d2_sh32_m512:
                # Wave-165 (dec-rpa-w165, STRICT 0-ULP): Dedicated M=512 hoisted-Q + fused-fp8
                # pipeline for TP=8 D2 shfp8 shared32 (max_ring_rows == 2 * sh_sub_chunk):
                # - B in (256, 512): SM0||QK1 + PV0||SM1 with lazy cl/ca & early stores
                #   (-1.58%..-7.66% across W4A16 & W4A8, 15/15 silicon wins, 0-ULP).
                # - B in (64, 384): sequential 2x unroll with lazy cl/ca (-1.69%..-5.69%, 0-ULP).
                # - B == 128: rolled lax.fori_loop(0, 2) (-0.30%..-1.08%, -7.0KB IMEM, VMEM-safe).
                sub_w_32 = cfg.sh_sub_chunk
                q_in_all = q_in_vmem_ref[pl.ds(0, 512), :]
                sc_all = (
                    q_deq_vmem_ref[pl.ds(0, 512), :]
                    if _ENABLE_W122_LEAN_CORE
                    else q_deq_vmem_ref[pl.ds(0, 512), :] * jnp.float32(exp2_scale)
                )
                l_all = pl.ds(0, 512)
                pv_sc_32 = jnp.float32(v_scale_val / 448.0)
                n_full_b = jnp.maximum((end_token - first_page * page_size) // max_ring_rows, 0)

                def _sm_512(s_sub, cm):
                    blk_m_s = _broadcast_minor_128(
                        jnp.max(
                            _fold128_max_df(s_sub)
                            if _ENABLE_W126_DF_FOLD_SWA_LEAN
                            else _fold128_op(s_sub, jnp.maximum),
                            axis=1,
                            keepdims=True,
                        )
                    )
                    m_s = jnp.maximum(cm, blk_m_s)
                    al_s = jnp.exp2((cm - m_s) * sc_all)
                    be_s = jnp.exp2((blk_m_s - m_s) * sc_all)
                    if _ENABLE_W122_LEAN_CORE:
                        p_d, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_all, scale_fp8=448.0)
                    else:
                        p_s, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_all)
                        p_d = (p_s * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    return m_s, al_s, be_s, l_s, p_d

                @pl.loop(0, n_full_b)
                def _pl_512(block):
                    slot = block % num_slots

                    @pl.when(block + ahead_sh < n_blocks)
                    def _nxt_512p():
                        issue(block + ahead_sh)

                    wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                    if max_num_tokens in (256, 512):
                        cm = state_vmem_ref[0, l_all, :]
                        k0 = _bkv_fp8_chunk(slot, 0, sub_w_32, kind="k", valid_tokens=None)
                        s0 = jnp.matmul(q_in_all, k0.T, preferred_element_type=jnp.float32)
                        m0, al0, be0, l0, p0 = _sm_512(s0, cm)
                        cl0 = state_vmem_ref[1, l_all, :] * al0 + l0 * be0
                        k1 = _bkv_fp8_chunk(slot, sub_w_32, sub_w_32, kind="k", valid_tokens=None)
                        s1 = jnp.matmul(q_in_all, k1.T, preferred_element_type=jnp.float32)
                        v0 = _bkv_fp8_chunk(slot, 0, sub_w_32, kind="v", valid_tokens=None)
                        pv0 = jnp.matmul(p0, v0, preferred_element_type=jnp.float32)
                        ca0 = state_vmem_ref[2, l_all, :] * al0 + pv0 * (be0 * pv_sc_32)
                        m1, al1, be1, l1, p1 = _sm_512(s1, m0)
                        state_vmem_ref[0, l_all, :] = m1
                        state_vmem_ref[1, l_all, :] = cl0 * al1 + l1 * be1
                        v1 = _bkv_fp8_chunk(slot, sub_w_32, sub_w_32, kind="v", valid_tokens=None)
                        pv1 = jnp.matmul(p1, v1, preferred_element_type=jnp.float32)
                        state_vmem_ref[2, l_all, :] = ca0 * al1 + pv1 * (be1 * pv_sc_32)
                    elif max_num_tokens in (64, 384):
                        cm = state_vmem_ref[0, l_all, :]
                        k0 = _bkv_fp8_chunk(slot, 0, sub_w_32, kind="k", valid_tokens=None)
                        s0 = jnp.matmul(q_in_all, k0.T, preferred_element_type=jnp.float32)
                        m0, al0, be0, l0, p0 = _sm_512(s0, cm)
                        cl0 = state_vmem_ref[1, l_all, :] * al0 + l0 * be0
                        v0 = _bkv_fp8_chunk(slot, 0, sub_w_32, kind="v", valid_tokens=None)
                        pv0 = jnp.matmul(p0, v0, preferred_element_type=jnp.float32)
                        ca0 = state_vmem_ref[2, l_all, :] * al0 + pv0 * (be0 * pv_sc_32)
                        k1 = _bkv_fp8_chunk(slot, sub_w_32, sub_w_32, kind="k", valid_tokens=None)
                        s1 = jnp.matmul(q_in_all, k1.T, preferred_element_type=jnp.float32)
                        m1, al1, be1, l1, p1 = _sm_512(s1, m0)
                        state_vmem_ref[0, l_all, :] = m1
                        state_vmem_ref[1, l_all, :] = cl0 * al1 + l1 * be1
                        v1 = _bkv_fp8_chunk(slot, sub_w_32, sub_w_32, kind="v", valid_tokens=None)
                        pv1 = jnp.matmul(p1, v1, preferred_element_type=jnp.float32)
                        state_vmem_ref[2, l_all, :] = ca0 * al1 + pv1 * (be1 * pv_sc_32)
                    else:
                        def _sub_32_rolled(si, st_u):
                            cm_u, cl_u, ca_u = st_u
                            so_u = si * sub_w_32
                            k_u = _bkv_fp8_chunk(slot, so_u, sub_w_32, kind="k", valid_tokens=None)
                            s_u = jnp.matmul(q_in_all, k_u.T, preferred_element_type=jnp.float32)
                            m_u, al_u, be_u, l_u, p_u = _sm_512(s_u, cm_u)
                            v_u = _bkv_fp8_chunk(slot, so_u, sub_w_32, kind="v", valid_tokens=None)
                            pv_u = jnp.matmul(p_u, v_u, preferred_element_type=jnp.float32)
                            return (
                                m_u,
                                cl_u * al_u + l_u * be_u,
                                ca_u * al_u + pv_u * (be_u * pv_sc_32),
                            )

                        cm_f, cl_f, ca_f = lax.fori_loop(
                            0,
                            2,
                            _sub_32_rolled,
                            (
                                state_vmem_ref[0, l_all, :],
                                state_vmem_ref[1, l_all, :],
                                state_vmem_ref[2, l_all, :],
                            ),
                        )
                        state_vmem_ref[0, l_all, :] = cm_f
                        state_vmem_ref[1, l_all, :] = cl_f
                        state_vmem_ref[2, l_all, :] = ca_f

                @pl.when(n_full_b < n_blocks)
                def _tail_512():
                    slot_t = n_full_b % num_slots
                    off_t = n_full_b * max_ring_pages
                    cnt_t = jnp.minimum(n_pages - off_t, max_ring_pages)
                    wait_fetch_pages(cnt_t, slot_t)
                    val_t = end_token - (first_page + off_t) * page_size
                    _accum_tail_shared_or_priv(
                        q,
                        head_offset,
                        slot_t,
                        val_t,
                        active_heads=active_heads,
                        q_exp2_sc=q_exp2_sc,
                        tight_priv=False,
                        q_vmem_row=q_vmem_row,
                        q_heads=q_heads,
                        q_in_vmem_ref=q_in_vmem_ref,
                        q_deq_vmem_ref=q_deq_vmem_ref,
                    )
            elif _use_d2_shfp8_kvsplit and (q_heads > 1024):
                # Wave-115/116 (dec-rpa-w115/w116): TP=8 D2 shfp8 shared128/256 (q_heads in
                # {2048, 4096}, B<=384) 4-QT lazy-state K/V-split (1x K/V unpack per 128 seqs,
                # 4-stage MXU||VPU overlap, strict 0-ULP, 0 extra VMEM) with lazy-state
                # pair-first partial guard (-1.17..-3.89ms SH480P & -0.36..-2.37ms PART over w115).
                sub_w_f = cfg.sh_sub_chunk
                n_sub_f = max_ring_rows // sub_w_f
                n_pairs_f = q_heads // 1024
                pv_sc_f = jnp.float32(v_scale_val / 448.0)
                exp2_f_m = jnp.float32(exp2_scale)
                n_full_b = jnp.maximum((end_token - first_page * page_size) // max_ring_rows, 0)

                def _softmax_fm(s_sub, sc_t, cm):
                    blk_m_s = _broadcast_minor_128(
                        jnp.max(
                            _fold128_max_df(s_sub)
                            if _ENABLE_W126_DF_FOLD_SWA_LEAN
                            else _fold128_op(s_sub, jnp.maximum),
                            axis=1,
                            keepdims=True,
                        )
                    )
                    m_s = jnp.maximum(cm, blk_m_s)
                    al_s = jnp.exp2((cm - m_s) * sc_t)
                    be_s = jnp.exp2((blk_m_s - m_s) * sc_t)
                    if _ENABLE_W122_LEAN_CORE:
                        p_d, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_t, scale_fp8=448.0)
                    else:
                        p_s, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_t)
                        p_d = (p_s * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    return m_s, al_s, be_s, l_s, p_d

                if (q_heads % 2048) == 0:
                    n_quads_f = q_heads // 2048

                    def _step_q4_kv(slot, so, ls):
                        k_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="k", valid_tokens=None)
                        s0 = jnp.matmul(q_in_vmem_ref[ls[0], :], k_s.T, preferred_element_type=jnp.float32)
                        m0, al0, be0, l0, p0 = _softmax_fm(
                            s0, (q_deq_vmem_ref[ls[0], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[ls[0], :] * exp2_f_m), state_vmem_ref[0, ls[0], :]
                        )
                        s1 = jnp.matmul(q_in_vmem_ref[ls[1], :], k_s.T, preferred_element_type=jnp.float32)
                        v_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="v", valid_tokens=None)
                        pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, ls[0], :] = m0
                        state_vmem_ref[1, ls[0], :] = state_vmem_ref[1, ls[0], :] * al0 + l0 * be0
                        state_vmem_ref[2, ls[0], :] = state_vmem_ref[2, ls[0], :] * al0 + pv0 * (be0 * pv_sc_f)
                        m1, al1, be1, l1, p1 = _softmax_fm(
                            s1, (q_deq_vmem_ref[ls[1], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[ls[1], :] * exp2_f_m), state_vmem_ref[0, ls[1], :]
                        )
                        s2 = jnp.matmul(q_in_vmem_ref[ls[2], :], k_s.T, preferred_element_type=jnp.float32)
                        pv1 = jnp.matmul(p1, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, ls[1], :] = m1
                        state_vmem_ref[1, ls[1], :] = state_vmem_ref[1, ls[1], :] * al1 + l1 * be1
                        state_vmem_ref[2, ls[1], :] = state_vmem_ref[2, ls[1], :] * al1 + pv1 * (be1 * pv_sc_f)
                        m2, al2, be2, l2, p2 = _softmax_fm(
                            s2, (q_deq_vmem_ref[ls[2], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[ls[2], :] * exp2_f_m), state_vmem_ref[0, ls[2], :]
                        )
                        s3 = jnp.matmul(q_in_vmem_ref[ls[3], :], k_s.T, preferred_element_type=jnp.float32)
                        pv2 = jnp.matmul(p2, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, ls[2], :] = m2
                        state_vmem_ref[1, ls[2], :] = state_vmem_ref[1, ls[2], :] * al2 + l2 * be2
                        state_vmem_ref[2, ls[2], :] = state_vmem_ref[2, ls[2], :] * al2 + pv2 * (be2 * pv_sc_f)
                        m3, al3, be3, l3, p3 = _softmax_fm(
                            s3, (q_deq_vmem_ref[ls[3], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[ls[3], :] * exp2_f_m), state_vmem_ref[0, ls[3], :]
                        )
                        pv3 = jnp.matmul(p3, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, ls[3], :] = m3
                        state_vmem_ref[1, ls[3], :] = state_vmem_ref[1, ls[3], :] * al3 + l3 * be3
                        state_vmem_ref[2, ls[3], :] = state_vmem_ref[2, ls[3], :] * al3 + pv3 * (be3 * pv_sc_f)

                    def _step_q2_kv(slot, so, l0, l1):
                        k_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="k", valid_tokens=None)
                        s0 = jnp.matmul(q_in_vmem_ref[l0, :], k_s.T, preferred_element_type=jnp.float32)
                        m0, al0, be0, l0_v, p0 = _softmax_fm(
                            s0, (q_deq_vmem_ref[l0, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l0, :] * exp2_f_m), state_vmem_ref[0, l0, :]
                        )
                        s1 = jnp.matmul(q_in_vmem_ref[l1, :], k_s.T, preferred_element_type=jnp.float32)
                        v_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="v", valid_tokens=None)
                        pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, l0, :] = m0
                        state_vmem_ref[1, l0, :] = state_vmem_ref[1, l0, :] * al0 + l0_v * be0
                        state_vmem_ref[2, l0, :] = state_vmem_ref[2, l0, :] * al0 + pv0 * (be0 * pv_sc_f)
                        m1, al1, be1, l1_v, p1 = _softmax_fm(
                            s1, (q_deq_vmem_ref[l1, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l1, :] * exp2_f_m), state_vmem_ref[0, l1, :]
                        )
                        pv1 = jnp.matmul(p1, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, l1, :] = m1
                        state_vmem_ref[1, l1, :] = state_vmem_ref[1, l1, :] * al1 + l1_v * be1
                        state_vmem_ref[2, l1, :] = state_vmem_ref[2, l1, :] * al1 + pv1 * (be1 * pv_sc_f)

                    def _step_q1_kv(slot, so, l0):
                        k_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="k", valid_tokens=None)
                        s0 = jnp.matmul(q_in_vmem_ref[l0, :], k_s.T, preferred_element_type=jnp.float32)
                        m0, al0, be0, l0_v, p0 = _softmax_fm(
                            s0, (q_deq_vmem_ref[l0, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l0, :] * exp2_f_m), state_vmem_ref[0, l0, :]
                        )
                        v_s = _bkv_fp8_chunk(slot, so, sub_w_f, kind="v", valid_tokens=None)
                        pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                        state_vmem_ref[0, l0, :] = m0
                        state_vmem_ref[1, l0, :] = state_vmem_ref[1, l0, :] * al0 + l0_v * be0
                        state_vmem_ref[2, l0, :] = state_vmem_ref[2, l0, :] * al0 + pv0 * (be0 * pv_sc_f)

                    def _run_4qt_d2(slot, qi_f, n_sub_cnt):
                        ls = [pl.ds(pl.multiple_of((4 * qi_f + k) * 512, 512), 512) for k in range(4)]

                        @pl.loop(0, n_sub_cnt)
                        def _q4_u1(si):
                            _step_q4_kv(slot, si * sub_w_f, ls)

                    def _run_4qt_part(slot, qi_f, n_sub_cnt):
                        @pl.loop(0, 2)
                        def _pp_d2(pi_s):
                            qa = (4 * qi_f + 2 * pi_s) * 512
                            qb = qa + 512
                            la = pl.ds(pl.multiple_of(qa, 512), 512)
                            lb = pl.ds(pl.multiple_of(qb, 512), 512)

                            @pl.when(active_heads > qb)
                            def _p2_s():
                                @pl.loop(0, n_sub_cnt)
                                def _q2_lp(si):
                                    _step_q2_kv(slot, si * sub_w_f, la, lb)

                            @pl.when((active_heads > qa) & (active_heads <= qb))
                            def _p1_s():
                                @pl.loop(0, n_sub_cnt)
                                def _q1_lp(si):
                                    _step_q1_kv(slot, si * sub_w_f, la)

                    _ft_d2_sh4qt = bool(_w119_sh_c16k_c and (max_ring_rows > sub_w_f))

                    @pl.loop(0, n_blocks if _ft_d2_sh4qt else n_full_b)
                    def _blk_pl_4qt_m(block):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_4qt_m():
                            issue(block + ahead_sh)

                        if _ft_d2_sh4qt:
                            off_b = block * max_ring_pages
                            cnt_b = jnp.minimum(n_pages - off_b, max_ring_pages)
                            wait_fetch_pages(cnt_b, slot)
                            val_b = jnp.minimum(end_token - (first_page + off_b) * page_size, max_ring_rows)
                            n_sub_cur = val_b // sub_w_f
                        else:
                            wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                            n_sub_cur = jnp.int32(n_sub_f)

                        def _run_d2_quads():
                            @pl.loop(0, n_quads_f)
                            def _quad_d2_lp(qi_f):
                                b0 = (4 * qi_f) * 512
                                b3 = (4 * qi_f + 3) * 512
                                if active_heads is not None:

                                    @pl.when(active_heads > b3)
                                    def _do_f4():
                                        _run_4qt_d2(slot, qi_f, n_sub_cur)

                                    @pl.when((active_heads > b0) & (active_heads <= b3))
                                    def _do_p4():
                                        _run_4qt_part(slot, qi_f, n_sub_cur)

                                else:
                                    _run_4qt_d2(slot, qi_f, n_sub_cur)

                        if _ft_d2_sh4qt:

                            @pl.when(n_sub_cur > 0)
                            def _do_d2_quads():
                                _run_d2_quads()

                        else:
                            _run_d2_quads()
                else:
                  @pl.loop(0, n_full_b)
                  def _blk_pl_2qt_m(block):
                    slot = block % num_slots

                    @pl.when(block + ahead_sh < n_blocks)
                    def _nxt_2qt_m():
                        issue(block + ahead_sh)

                    wait_fetch_pages(jnp.int32(max_ring_pages), slot)

                    @pl.loop(0, n_pairs_f)
                    def _pair_d2_lp(pi):
                        q0_b = (2 * pi) * 512
                        q1_b = (2 * pi + 1) * 512
                        l0_p = pl.ds(pl.multiple_of(q0_b, 512), 512)
                        l1_p = pl.ds(pl.multiple_of(q1_b, 512), 512)

                        def _do_p2():
                            qi0 = q_in_vmem_ref[l0_p, :]
                            qi1 = q_in_vmem_ref[l1_p, :]
                            sc0_p = q_deq_vmem_ref[l0_p, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l0_p, :] * exp2_f_m
                            sc1_p = q_deq_vmem_ref[l1_p, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l1_p, :] * exp2_f_m
                            st = (
                                state_vmem_ref[0, l0_p, :],
                                state_vmem_ref[1, l0_p, :],
                                state_vmem_ref[2, l0_p, :],
                                state_vmem_ref[0, l1_p, :],
                                state_vmem_ref[1, l1_p, :],
                                state_vmem_ref[2, l1_p, :],
                            )

                            def _step_pm(sub_off, st_in):
                                cm0, cl0, ca0, cm1, cl1, ca1 = st_in
                                k_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="k", valid_tokens=None)
                                s0 = jnp.matmul(qi0, k_s.T, preferred_element_type=jnp.float32)
                                m0, al0, be0, l0, p0 = _softmax_fm(s0, sc0_p, cm0)
                                s1 = jnp.matmul(qi1, k_s.T, preferred_element_type=jnp.float32)
                                v_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="v", valid_tokens=None)
                                pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                                m1, al1, be1, l1, p1 = _softmax_fm(s1, sc1_p, cm1)
                                pv1 = jnp.matmul(p1, v_s, preferred_element_type=jnp.float32)
                                return (
                                    m0,
                                    cl0 * al0 + l0 * be0,
                                    ca0 * al0 + pv0 * (be0 * pv_sc_f),
                                    m1,
                                    cl1 * al1 + l1 * be1,
                                    ca1 * al1 + pv1 * (be1 * pv_sc_f),
                                )

                            if (n_sub_f % 2 == 0) and n_sub_f >= 2:
                                st = lax.fori_loop(
                                    0,
                                    n_sub_f // 2,
                                    lambda gi, s: _step_pm(
                                        (2 * gi + 1) * sub_w_f, _step_pm((2 * gi) * sub_w_f, s)
                                    ),
                                    st,
                                )
                            else:
                                st = lax.fori_loop(
                                    0, n_sub_f, lambda si, s: _step_pm(si * sub_w_f, s), st
                                )
                            (
                                state_vmem_ref[0, l0_p, :],
                                state_vmem_ref[1, l0_p, :],
                                state_vmem_ref[2, l0_p, :],
                                state_vmem_ref[0, l1_p, :],
                                state_vmem_ref[1, l1_p, :],
                                state_vmem_ref[2, l1_p, :],
                            ) = st

                        def _do_p1():
                            qi0 = q_in_vmem_ref[l0_p, :]
                            sc0_p = q_deq_vmem_ref[l0_p, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[l0_p, :] * exp2_f_m
                            st1 = (
                                state_vmem_ref[0, l0_p, :],
                                state_vmem_ref[1, l0_p, :],
                                state_vmem_ref[2, l0_p, :],
                            )

                            def _sub1_m(si, st_u):
                                cm0, cl0, ca0 = st_u
                                sub_off = si * sub_w_f
                                k_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="k", valid_tokens=None)
                                s0 = jnp.matmul(qi0, k_s.T, preferred_element_type=jnp.float32)
                                m0, al0, be0, l0, p0 = _softmax_fm(s0, sc0_p, cm0)
                                v_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="v", valid_tokens=None)
                                pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                                return (
                                    m0,
                                    cl0 * al0 + l0 * be0,
                                    ca0 * al0 + pv0 * (be0 * pv_sc_f),
                                )

                            cm0, cl0, ca0 = lax.fori_loop(0, n_sub_f, _sub1_m, st1)
                            state_vmem_ref[0, l0_p, :] = cm0
                            state_vmem_ref[1, l0_p, :] = cl0
                            state_vmem_ref[2, l0_p, :] = ca0

                        if active_heads is not None:

                            @pl.when(active_heads > q1_b)
                            def _run_mp2():
                                _do_p2()

                            @pl.when((active_heads > q0_b) & (active_heads <= q1_b))
                            def _run_mp1():
                                _do_p1()

                        else:
                            _do_p2()

                @pl.when(n_full_b < n_blocks)
                def _tail_d2_shfp8_m():
                    slot_t = n_full_b % num_slots
                    off_t = n_full_b * max_ring_pages
                    cnt_t = jnp.minimum(n_pages - off_t, max_ring_pages)
                    if _w119_sh_c16k_c and (max_ring_rows > sub_w_f) and ((q_heads % 2048) == 0):
                        val_t = end_token - (first_page + off_t) * page_size
                        n_f_sub_t = val_t // sub_w_f
                        rem_v_t = val_t - n_f_sub_t * sub_w_f

                        @pl.when(rem_v_t > 0)
                        def _trem_d2m():
                            ro_r = n_f_sub_t * sub_w_f

                            @pl.loop(0, q_heads // 512)
                            def _tr_lp(qi_r):
                                qh_r = qi_r * 512
                                lr = pl.ds(pl.multiple_of(qh_r, 512), 512)

                                @pl.when(jnp.bool_(True) if active_heads is None else (active_heads > qh_r))
                                def _tr_act():
                                    k_r = _bkv_fp8_chunk(slot_t, ro_r, sub_w_f, kind="k", valid_tokens=val_t)
                                    s_r = jnp.matmul(
                                        q_in_vmem_ref[lr, :], k_r.T, preferred_element_type=jnp.float32
                                    )
                                    col_r = _bkv_col_iota(ro_r, sub_w_f, 512, kv_pack_dense2=kv_pack_dense2)
                                    s_r = jnp.where(col_r < val_t, s_r, _MASK_LOGIT)
                                    m_r, al_r, be_r, l_r, p_r = _softmax_fm(
                                        s_r, (q_deq_vmem_ref[lr, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[lr, :] * exp2_f_m), state_vmem_ref[0, lr, :]
                                    )
                                    v_r = _bkv_fp8_chunk(slot_t, ro_r, sub_w_f, kind="v", valid_tokens=val_t)
                                    pv_r = jnp.matmul(p_r, v_r, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, lr, :] = m_r
                                    state_vmem_ref[1, lr, :] = state_vmem_ref[1, lr, :] * al_r + l_r * be_r
                                    state_vmem_ref[2, lr, :] = state_vmem_ref[2, lr, :] * al_r + pv_r * (
                                        be_r * pv_sc_f
                                    )

                    else:
                        wait_fetch_pages(cnt_t, slot_t)
                        val_t = end_token - (first_page + off_t) * page_size
                        _accum_tail_shared_or_priv(
                            q,
                            head_offset,
                            slot_t,
                            val_t,
                            active_heads=active_heads,
                            q_exp2_sc=q_exp2_sc,
                            tight_priv=False,
                            q_vmem_row=q_vmem_row,
                            q_heads=q_heads,
                            q_in_vmem_ref=q_in_vmem_ref,
                            q_deq_vmem_ref=q_deq_vmem_ref,
                        )
            elif _use_d2_shfp8_kvsplit:
                # Wave-97 (dec-rpa-w97): On TP=8 D2 shfp8 shared64 (q_heads==1024),
                # keep running (m, l, a) in registers across full KV ring blocks via
                # lax.fori_loop and interleave K-phase (Q0*K, Q1*K) with V-phase
                # (sm0 -> V -> PV0, sm1 -> PV1) in 2x-unrolled sub-chunks to overlap
                # MXU with VPU and reuse K/V tiles across both Q halves (0-ULP).
                # Guard active_heads <= 512 to a 1-qt fori_loop so partial groups
                # avoid computing the dead second Q half.
                sub_w_f = cfg.sh_sub_chunk
                n_sub_f = max_ring_rows // sub_w_f
                q_in_0 = q_in_vmem_ref[pl.ds(0, 512), :]
                q_in_1 = q_in_vmem_ref[pl.ds(512, 512), :]
                sc_0 = q_deq_vmem_ref[pl.ds(0, 512), :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[pl.ds(0, 512), :] * jnp.float32(exp2_scale)
                sc_1 = q_deq_vmem_ref[pl.ds(512, 512), :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[pl.ds(512, 512), :] * jnp.float32(exp2_scale)
                l0_sl = pl.ds(head_offset, 512)
                l1_sl = pl.ds(head_offset + 512, 512)
                pv_sc_f = jnp.float32(v_scale_val / 448.0)
                n_full_b = jnp.maximum((end_token - first_page * page_size) // max_ring_rows, 0)

                def _softmax_f(s_sub, sc_t, cm):
                    blk_m_s = _broadcast_minor_128(
                        jnp.max(
                            _fold128_max_df(s_sub)
                            if _ENABLE_W126_DF_FOLD_SWA_LEAN
                            else _fold128_op(s_sub, jnp.maximum),
                            axis=1,
                            keepdims=True,
                        )
                    )
                    m_s = jnp.maximum(cm, blk_m_s)
                    al_s = jnp.exp2((cm - m_s) * sc_t)
                    be_s = jnp.exp2((blk_m_s - m_s) * sc_t)
                    if _ENABLE_W122_LEAN_CORE:
                        p_d, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_t, scale_fp8=448.0)
                    else:
                        p_s, l_s = _exp2_fold_col(s_sub, blk_m_s, sc_t)
                        p_d = (p_s * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    return m_s, al_s, be_s, l_s, p_d

                def _step_pair_d2(slot_i, sub_off, st):
                    cm0, cl0, ca0, cm1, cl1, ca1 = st
                    k_s = _bkv_fp8_chunk(slot_i, sub_off, sub_w_f, kind="k", valid_tokens=None)
                    s0 = jnp.matmul(q_in_0, k_s.T, preferred_element_type=jnp.float32)
                    m0, al0, be0, l0, p0 = _softmax_f(s0, sc_0, cm0)
                    s1 = jnp.matmul(q_in_1, k_s.T, preferred_element_type=jnp.float32)
                    v_s = _bkv_fp8_chunk(slot_i, sub_off, sub_w_f, kind="v", valid_tokens=None)
                    pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                    m1, al1, be1, l1, p1 = _softmax_f(s1, sc_1, cm1)
                    pv1 = jnp.matmul(p1, v_s, preferred_element_type=jnp.float32)
                    return (
                        m0,
                        cl0 * al0 + l0 * be0,
                        ca0 * al0 + pv0 * (be0 * pv_sc_f),
                        m1,
                        cl1 * al1 + l1 * be1,
                        ca1 * al1 + pv1 * (be1 * pv_sc_f),
                    )

                def _run_2qt():
                    # Wave-101 (dec-rpa-w101): Full sub-chunk unroll inside @pl.loop(0, n_full_b)
                    # with SM0||QK1 schedule (0-ULP): -0.755..-1.006ms on B=64 (c8k) and
                    # stacked w/ c4k_s4: -0.855..-2.334ms (-133KB IMEM) on B=128/256!
                    @pl.loop(0, n_full_b)
                    def _blk_pl_2qt(block):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_2qt():
                            issue(block + ahead_sh)

                        wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                        st = (
                            state_vmem_ref[0, l0_sl, :],
                            state_vmem_ref[1, l0_sl, :],
                            state_vmem_ref[2, l0_sl, :],
                            state_vmem_ref[0, l1_sl, :],
                            state_vmem_ref[1, l1_sl, :],
                            state_vmem_ref[2, l1_sl, :],
                        )
                        for si in range(n_sub_f):
                            st = _step_pair_d2(slot, si * sub_w_f, st)
                        (
                            state_vmem_ref[0, l0_sl, :],
                            state_vmem_ref[1, l0_sl, :],
                            state_vmem_ref[2, l0_sl, :],
                            state_vmem_ref[0, l1_sl, :],
                            state_vmem_ref[1, l1_sl, :],
                            state_vmem_ref[2, l1_sl, :],
                        ) = st

                def _run_1qt():
                    init_1 = (
                        state_vmem_ref[0, l0_sl, :],
                        state_vmem_ref[1, l0_sl, :],
                        state_vmem_ref[2, l0_sl, :],
                    )

                    def _blk_fori_1qt(block, carry):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_1qt():
                            issue(block + ahead_sh)

                        wait_fetch_pages(jnp.int32(max_ring_pages), slot)

                        def _sub1(si, st):
                            cm0, cl0, ca0 = st
                            sub_off = si * sub_w_f
                            k_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="k", valid_tokens=None)
                            s0 = jnp.matmul(q_in_0, k_s.T, preferred_element_type=jnp.float32)
                            m0, al0, be0, l0, p0 = _softmax_f(s0, sc_0, cm0)
                            v_s = _bkv_fp8_chunk(slot, sub_off, sub_w_f, kind="v", valid_tokens=None)
                            pv0 = jnp.matmul(p0, v_s, preferred_element_type=jnp.float32)
                            return (
                                m0,
                                cl0 * al0 + l0 * be0,
                                ca0 * al0 + pv0 * (be0 * pv_sc_f),
                            )

                        if (n_sub_f % 2) == 0 and n_sub_f >= 2:
                            # Wave-102 (dec-rpa-w102): Pipeline pairs of sub-chunks in D2 SHFP8 1-QT
                            # partial-group path (SM0||K1+QK1 & PV0||SM1; -0.666..-0.715ms, 0-ULP).
                            def _sub1_pp(gi_u, st_u):
                                cm, cl, ca = st_u
                                off0, off1 = (2 * gi_u) * sub_w_f, (2 * gi_u + 1) * sub_w_f
                                k0 = _bkv_fp8_chunk(slot, off0, sub_w_f, kind="k", valid_tokens=None)
                                s0 = jnp.matmul(q_in_0, k0.T, preferred_element_type=jnp.float32)
                                m0, al0, be0, l0, p0 = _softmax_f(s0, sc_0, cm)
                                k1 = _bkv_fp8_chunk(slot, off1, sub_w_f, kind="k", valid_tokens=None)
                                s1 = jnp.matmul(q_in_0, k1.T, preferred_element_type=jnp.float32)
                                v0 = _bkv_fp8_chunk(slot, off0, sub_w_f, kind="v", valid_tokens=None)
                                pv0 = jnp.matmul(p0, v0, preferred_element_type=jnp.float32)
                                m1, al1, be1, l1, p1 = _softmax_f(s1, sc_0, m0)
                                v1 = _bkv_fp8_chunk(slot, off1, sub_w_f, kind="v", valid_tokens=None)
                                pv1 = jnp.matmul(p1, v1, preferred_element_type=jnp.float32)
                                cl0 = cl * al0 + l0 * be0
                                ca0 = ca * al0 + pv0 * (be0 * pv_sc_f)
                                return m1, cl0 * al1 + l1 * be1, ca0 * al1 + pv1 * (be1 * pv_sc_f)

                            if n_sub_f == 2:
                                return _sub1_pp(0, carry)
                            return lax.fori_loop(0, n_sub_f // 2, _sub1_pp, carry)
                        return lax.fori_loop(0, n_sub_f, _sub1, carry)

                    cm0, cl0, ca0 = lax.fori_loop(0, n_full_b, _blk_fori_1qt, init_1)
                    state_vmem_ref[0, l0_sl, :] = cm0
                    state_vmem_ref[1, l0_sl, :] = cl0
                    state_vmem_ref[2, l0_sl, :] = ca0

                if active_heads is not None:

                    @pl.when(active_heads > 512)
                    def _do_2qt():
                        _run_2qt()

                    @pl.when(active_heads <= 512)
                    def _do_1qt():
                        _run_1qt()

                else:
                    _run_2qt()

                @pl.when(n_full_b < n_blocks)
                def _tail_d2_shfp8():
                    slot_t = n_full_b % num_slots
                    off_t = n_full_b * max_ring_pages
                    cnt_t = jnp.minimum(n_pages - off_t, max_ring_pages)
                    wait_fetch_pages(cnt_t, slot_t)
                    val_t = end_token - (first_page + off_t) * page_size
                    _accum_tail_shared_or_priv(
                        q,
                        head_offset,
                        slot_t,
                        val_t,
                        active_heads=active_heads,
                        q_exp2_sc=q_exp2_sc,
                        tight_priv=False,
                        q_vmem_row=q_vmem_row,
                        q_heads=q_heads,
                        q_in_vmem_ref=q_in_vmem_ref,
                        q_deq_vmem_ref=q_deq_vmem_ref,
                    )
            elif _use_bd4_shfp8_2qt_b128:
                # Wave-99 (dec-rpa-w99): On TP=16 BD4 shfp8 shared64 B==128, split
                # Q into 2 halves and interleave K-phase (Q0*K, Q1*K) with V-phase
                # (sm0 -> V -> PV0, sm1 -> PV1) inside @pl.loop(0, n_full_b) while
                # guarding active_heads <= half to a 1-half fast path (0-ULP).
                q_s_b = _to_bd4_q(q)
                n_seq_b = q_s_b.shape[0] // 16
                out_w_b = n_seq_b * 8
                n_sq_h = n_seq_b // 2
                ow_h = out_w_b // 2
                q_s0, q_s1 = q_s_b[: n_sq_h * 16], q_s_b[n_sq_h * 16 :]
                sc_0, sc_1 = q_exp2_sc[:ow_h], q_exp2_sc[ow_h:]
                l0_b = pl.ds(head_offset, ow_h)
                l1_b = pl.ds(head_offset + ow_h, ow_h)
                pv_sc_b = jnp.float32(v_scale_val / 448.0)
                sub_w_b = _bd4_sub_w
                width_s_b = sub_w_b // 2
                n_full_b = jnp.maximum((end_token - first_page * page_size) // max_ring_rows, 0)
                _bd4_half_thr = n_sq_h * q_head_rows

                def _bd4_softmax(s_e, s_o, sc_t, cm):
                    blk_m = _broadcast_minor_128(
                        jnp.max(_fold128_op(jnp.maximum(s_e, s_o), jnp.maximum), axis=1, keepdims=True)
                    )
                    m_s = jnp.maximum(cm, blk_m)
                    al_s = jnp.exp2((cm - m_s) * sc_t)
                    be_s = jnp.exp2((blk_m - m_s) * sc_t)
                    if _ENABLE_W123_DMA_BD4_LEAN:
                        p_dot, l_tot = _exp2_fold_col_bd4(
                            s_e,
                            s_o,
                            blk_m,
                            sc_t,
                            n_sq_h,
                            scale_fp8=448.0,
                            depth_first=bool(_ENABLE_W129_EXP2_DF_TP8_PK2_T64),
                        )
                        return m_s, al_s, be_s, l_tot, p_dot
                    p_xe, l_xe = _exp2_fold_col(s_e, blk_m, sc_t)
                    p_xo, l_xo = _exp2_fold_col(s_o, blk_m, sc_t)
                    p_bd = jnp.concatenate(
                        [p_xe.reshape(n_sq_h, 8, width_s_b), p_xo.reshape(n_sq_h, 8, width_s_b)],
                        axis=1,
                    ).reshape(n_sq_h * 16, width_s_b)
                    p_dot = (p_bd * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    return m_s, al_s, be_s, (l_xe + l_xo), p_dot

                def _bd4_pv(p_dot, v_pair):
                    o_bd = jnp.matmul(p_dot, v_pair, preferred_element_type=jnp.float32).reshape(
                        n_sq_h, 2, 8, 128
                    )
                    o_odd = _roll_lanes_fast(
                        o_bd[:, 1].reshape(ow_h, 128), 64, interpret_mode=interpret_mode
                    ).reshape(n_sq_h, 8, 128)
                    return (o_bd[:, 0] + o_odd).reshape(ow_h, 128)

                def _run_bd4_2h():
                    @pl.loop(0, n_full_b)
                    def _blk_bd4_2h(block):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_bn():
                            issue(block + ahead_sh)

                        wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                        cm0 = state_vmem_ref[0, l0_b, :]
                        cl0 = state_vmem_ref[1, l0_b, :]
                        ca0 = state_vmem_ref[2, l0_b, :]
                        cm1 = state_vmem_ref[0, l1_b, :]
                        cl1 = state_vmem_ref[1, l1_b, :]
                        ca1 = state_vmem_ref[2, l1_b, :]
                        for sub_off in range(0, max_ring_rows, sub_w_b):
                            k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_b, kind="k", valid_tokens=None)
                            se0, so0 = _bd4_logits_split(q_s0, k_pair, n_sq_h, width_s_b)
                            se1, so1 = _bd4_logits_split(q_s1, k_pair, n_sq_h, width_s_b)
                            m0, al0, be0, l0, p0 = _bd4_softmax(se0, so0, sc_0, cm0)
                            v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_b, kind="v", valid_tokens=None)
                            pv0 = _bd4_pv(p0, v_pair)
                            m1, al1, be1, l1, p1 = _bd4_softmax(se1, so1, sc_1, cm1)
                            pv1 = _bd4_pv(p1, v_pair)
                            cm0, cl0, ca0 = m0, cl0 * al0 + l0 * be0, ca0 * al0 + pv0 * (be0 * pv_sc_b)
                            cm1, cl1, ca1 = m1, cl1 * al1 + l1 * be1, ca1 * al1 + pv1 * (be1 * pv_sc_b)
                        state_vmem_ref[0, l0_b, :] = cm0
                        state_vmem_ref[1, l0_b, :] = cl0
                        state_vmem_ref[2, l0_b, :] = ca0
                        state_vmem_ref[0, l1_b, :] = cm1
                        state_vmem_ref[1, l1_b, :] = cl1
                        state_vmem_ref[2, l1_b, :] = ca1

                def _run_bd4_1h():
                    @pl.loop(0, n_full_b)
                    def _blk_bd4_1h(block):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_bn1():
                            issue(block + ahead_sh)

                        wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                        cm0 = state_vmem_ref[0, l0_b, :]
                        cl0 = state_vmem_ref[1, l0_b, :]
                        ca0 = state_vmem_ref[2, l0_b, :]
                        _n_sub_b = max_ring_rows // sub_w_b
                        if (max_num_tokens == 256) and (_n_sub_b % 2) == 0 and _n_sub_b >= 2:
                            # Wave-102 (dec-rpa-w102): Pipeline pairs of sub-chunks in BD4 SHFP8
                            # B=256 1-half partial path (skip B=128 where 1h_pipe2 regresses +0.207ms).
                            for gi_b in range(_n_sub_b // 2):
                                off0, off1 = (2 * gi_b) * sub_w_b, (2 * gi_b + 1) * sub_w_b
                                k0 = _bkv_fp8_chunk(slot, off0, sub_w_b, kind="k", valid_tokens=None)
                                se0, so0 = _bd4_logits_split(q_s0, k0, n_sq_h, width_s_b)
                                m0, al0, be0, l0, p0 = _bd4_softmax(se0, so0, sc_0, cm0)
                                k1 = _bkv_fp8_chunk(slot, off1, sub_w_b, kind="k", valid_tokens=None)
                                se1, so1 = _bd4_logits_split(q_s0, k1, n_sq_h, width_s_b)
                                v0 = _bkv_fp8_chunk(slot, off0, sub_w_b, kind="v", valid_tokens=None)
                                pv0 = _bd4_pv(p0, v0)
                                m1, al1, be1, l1, p1 = _bd4_softmax(se1, so1, sc_0, m0)
                                v1 = _bkv_fp8_chunk(slot, off1, sub_w_b, kind="v", valid_tokens=None)
                                pv1 = _bd4_pv(p1, v1)
                                cl0_t = cl0 * al0 + l0 * be0
                                ca0_t = ca0 * al0 + pv0 * (be0 * pv_sc_b)
                                cm0, cl0, ca0 = m1, cl0_t * al1 + l1 * be1, ca0_t * al1 + pv1 * (be1 * pv_sc_b)
                        else:
                            for sub_off in range(0, max_ring_rows, sub_w_b):
                                k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_b, kind="k", valid_tokens=None)
                                se0, so0 = _bd4_logits_split(q_s0, k_pair, n_sq_h, width_s_b)
                                m0, al0, be0, l0, p0 = _bd4_softmax(se0, so0, sc_0, cm0)
                                v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_b, kind="v", valid_tokens=None)
                                pv0 = _bd4_pv(p0, v_pair)
                                cm0, cl0, ca0 = m0, cl0 * al0 + l0 * be0, ca0 * al0 + pv0 * (be0 * pv_sc_b)
                        state_vmem_ref[0, l0_b, :] = cm0
                        state_vmem_ref[1, l0_b, :] = cl0
                        state_vmem_ref[2, l0_b, :] = ca0

                if active_heads is not None:

                    @pl.when(active_heads > _bd4_half_thr)
                    def _do_bd4_2h():
                        _run_bd4_2h()

                    @pl.when(active_heads <= _bd4_half_thr)
                    def _do_bd4_1h():
                        _run_bd4_1h()

                else:
                    _run_bd4_2h()

                @pl.when(n_full_b < n_blocks)
                def _tail_bd4_shfp8():
                    slot_t = n_full_b % num_slots
                    off_t = n_full_b * max_ring_pages
                    cnt_t = jnp.minimum(n_pages - off_t, max_ring_pages)
                    wait_fetch_pages(cnt_t, slot_t)
                    val_t = end_token - (first_page + off_t) * page_size
                    _accum_tail_shared_or_priv(
                        q,
                        head_offset,
                        slot_t,
                        val_t,
                        active_heads=active_heads,
                        q_exp2_sc=q_exp2_sc,
                        tight_priv=False,
                        q_vmem_row=q_vmem_row,
                        q_heads=q_heads,
                        q_in_vmem_ref=q_in_vmem_ref,
                        q_deq_vmem_ref=q_deq_vmem_ref,
                    )
            elif _use_bd4_shfp8_sh128_2x32:
                # Wave-115 (dec-rpa-w115): On TP=16 BD4 shfp8 shared128 (B<=384),
                # pair two 32-seq Q tiles per K/V load inside @pl.loop(0, 2) with
                # SM0||QK1 + PV0||SM1 overlap and 1-tile partial guard (strict 0-ULP;
                # -0.56..-2.22ms / -2.4%..-4.3% SH480P; preserves shared256 & B=512).
                n_sq_q = 32
                q_step_q = n_sq_q * q_head_rows
                o_step_q = n_sq_q * 8
                pv_sc_sm = jnp.float32(v_scale_val / 448.0)
                exp2_sm = jnp.float32(exp2_scale)
                sub_w_sm = _bd4_sub_w
                width_s_sm = sub_w_sm // 2
                n_full_b = jnp.maximum((end_token - first_page * page_size) // max_ring_rows, 0)

                _n_quads_bd4 = (q_heads // q_head_rows) // 128

                def _bd4_sm_q(s_e, s_o, sc_t, cm):
                    s_mx_q = jnp.maximum(s_e, s_o)
                    blk_m = _broadcast_minor_128(
                        jnp.max(
                            _fold128_max_df(s_mx_q)
                            if (
                                bool(_ENABLE_W139_BD4_WIN)
                                and (_n_quads_bd4 == 2)
                                and (cfg.chunk_sz >= 8192)
                            )
                            else _fold128_op(s_mx_q, jnp.maximum),
                            axis=1,
                            keepdims=True,
                        )
                    )
                    m_s = jnp.maximum(cm, blk_m)
                    al_s = jnp.exp2((cm - m_s) * sc_t)
                    be_s = jnp.exp2((blk_m - m_s) * sc_t)
                    if _ENABLE_W123_DMA_BD4_LEAN:
                        p_dot, l_tot = _exp2_fold_col_bd4(
                            s_e,
                            s_o,
                            blk_m,
                            sc_t,
                            n_sq_q,
                            scale_fp8=448.0,
                            depth_first=bool(_ENABLE_W129_EXP2_DF_TP8_PK2_T64),
                        )
                        return m_s, al_s, be_s, l_tot, p_dot
                    p_xe, l_xe = _exp2_fold_col(s_e, blk_m, sc_t)
                    p_xo, l_xo = _exp2_fold_col(s_o, blk_m, sc_t)
                    p_bd = jnp.concatenate(
                        [p_xe.reshape(n_sq_q, 8, width_s_sm), p_xo.reshape(n_sq_q, 8, width_s_sm)],
                        axis=1,
                    ).reshape(n_sq_q * 16, width_s_sm)
                    p_dot = (p_bd * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                    return m_s, al_s, be_s, (l_xe + l_xo), p_dot

                def _bd4_pv_q(p_dot, v_pair):
                    o_bd = jnp.matmul(p_dot, v_pair, preferred_element_type=jnp.float32).reshape(
                        n_sq_q, 2, 8, 128
                    )
                    o_odd = _roll_lanes_fast(
                        o_bd[:, 1].reshape(o_step_q, 128), 64, interpret_mode=interpret_mode
                    ).reshape(n_sq_q, 8, 128)
                    return (o_bd[:, 0] + o_odd).reshape(o_step_q, 128)

                # Wave-161/162 (dec-rpa-w161/w162, STRICT 0-ULP): Extend 4Q lazy-state +
                # @pl.loop(0, n_sub_cur) to TP=16 BD4 B=512 shfp8 (c=8192 mrp=16 sub=4096):
                # - w161 SH256 (_n_quads_bd4 == 2) via @pl.loop(0, 2) (-473.0KB IMEM, 5/5 wins up to -1.61%).
                # - w162 SH128 (_n_quads_bd4 == 1) single-quad 4Q (6/7 wins up to -2.56% 256K LSH + W195 E2E c64k +0.26% steady).
                _w162_sh128_4q = bool(
                    _ENABLE_W125_PG1_QUAD_SH_LEAN
                    and (max_num_tokens == 512)
                    and (_n_quads_bd4 == 1)
                    and (cfg.chunk_sz == 8192)
                    and (cfg.max_ring_pages == 16)
                    and (sub_w_sm == 4096)
                    and (max_ring_rows > sub_w_sm)
                )
                _w161_sh256_4q = bool(
                    _ENABLE_W125_PG1_QUAD_SH_LEAN
                    and (max_num_tokens == 512)
                    and (_n_quads_bd4 == 2)
                    and (cfg.chunk_sz == 8192)
                    and (cfg.max_ring_pages == 16)
                    and (sub_w_sm == 4096)
                    and (max_ring_rows > sub_w_sm)
                )
                _ft_bd4_sh128_c16k = bool(
                    _w161_sh256_4q
                    or _w162_sh128_4q
                    or (
                        _ENABLE_W125_PG1_QUAD_SH_LEAN
                        and (max_num_tokens == 384)
                        and (cfg.chunk_sz == 16384)
                        and (cfg.max_ring_pages == 32)
                        and (sub_w_sm == 4096)
                        and (max_ring_rows > sub_w_sm)
                    )
                )
                if (
                    (max_num_tokens == 384 and (_n_quads_bd4 == 1 or not bool(_ENABLE_W139_BD4_WIN)))
                    or _w161_sh256_4q
                    or _w162_sh128_4q
                ):
                    # Wave-116 (dec-rpa-w116): On TP=16 BD4 shfp8 shared128 B=384, fuse all four
                    # 32-seq Q tiles per K/V unpack (4x32 lazy-state pipeline + compact fori_loop
                    # partial guard, strict 0-ULP: -0.57ms SH480P / -0.28ms SH256P over w115,
                    # preserving B=128/256, shared256, and B=512).
                    # Wave-125 (dec-rpa-w125): Pair with c=16384 mrp=32 sub=4096 (0 extra VMEM,
                    # -85KB IMEM, -0.15ms SH480P, strict 0-ULP) via @pl.loop(0, n_sub_cur).
                    def _step_4q_lazy(slot, sub_off, qs, os_l):
                            k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="k", valid_tokens=None)
                            se0, so0 = _bd4_logits_split(
                                _to_bd4_q(q_in_vmem_ref[qs[0], :]), k_pair, n_sq_q, width_s_sm
                            )
                            m0, al0, be0, l0, p0 = _bd4_sm_q(
                                se0, so0, (q_deq_vmem_ref[os_l[0], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_l[0], :] * exp2_sm), state_vmem_ref[0, os_l[0], :]
                            )
                            se1, so1 = _bd4_logits_split(
                                _to_bd4_q(q_in_vmem_ref[qs[1], :]), k_pair, n_sq_q, width_s_sm
                            )
                            v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="v", valid_tokens=None)
                            pv0 = _bd4_pv_q(p0, v_pair)
                            state_vmem_ref[0, os_l[0], :] = m0
                            state_vmem_ref[1, os_l[0], :] = state_vmem_ref[1, os_l[0], :] * al0 + l0 * be0
                            state_vmem_ref[2, os_l[0], :] = state_vmem_ref[2, os_l[0], :] * al0 + pv0 * (be0 * pv_sc_sm)
                            m1, al1, be1, l1, p1 = _bd4_sm_q(
                                se1, so1, (q_deq_vmem_ref[os_l[1], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_l[1], :] * exp2_sm), state_vmem_ref[0, os_l[1], :]
                            )
                            se2, so2 = _bd4_logits_split(
                                _to_bd4_q(q_in_vmem_ref[qs[2], :]), k_pair, n_sq_q, width_s_sm
                            )
                            pv1 = _bd4_pv_q(p1, v_pair)
                            state_vmem_ref[0, os_l[1], :] = m1
                            state_vmem_ref[1, os_l[1], :] = state_vmem_ref[1, os_l[1], :] * al1 + l1 * be1
                            state_vmem_ref[2, os_l[1], :] = state_vmem_ref[2, os_l[1], :] * al1 + pv1 * (be1 * pv_sc_sm)
                            m2, al2, be2, l2, p2 = _bd4_sm_q(
                                se2, so2, (q_deq_vmem_ref[os_l[2], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_l[2], :] * exp2_sm), state_vmem_ref[0, os_l[2], :]
                            )
                            se3, so3 = _bd4_logits_split(
                                _to_bd4_q(q_in_vmem_ref[qs[3], :]), k_pair, n_sq_q, width_s_sm
                            )
                            pv2 = _bd4_pv_q(p2, v_pair)
                            state_vmem_ref[0, os_l[2], :] = m2
                            state_vmem_ref[1, os_l[2], :] = state_vmem_ref[1, os_l[2], :] * al2 + l2 * be2
                            state_vmem_ref[2, os_l[2], :] = state_vmem_ref[2, os_l[2], :] * al2 + pv2 * (be2 * pv_sc_sm)
                            m3, al3, be3, l3, p3 = _bd4_sm_q(
                                se3, so3, (q_deq_vmem_ref[os_l[3], :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_l[3], :] * exp2_sm), state_vmem_ref[0, os_l[3], :]
                            )
                            pv3 = _bd4_pv_q(p3, v_pair)
                            state_vmem_ref[0, os_l[3], :] = m3
                            state_vmem_ref[1, os_l[3], :] = state_vmem_ref[1, os_l[3], :] * al3 + l3 * be3
                            state_vmem_ref[2, os_l[3], :] = state_vmem_ref[2, os_l[3], :] * al3 + pv3 * (be3 * pv_sc_sm)

                    def _run_4q_lazy(slot, n_sub_cur):
                        qs = [pl.ds(pl.multiple_of(k * q_step_q, q_step_q), q_step_q) for k in range(4)]
                        os_l = [pl.ds(pl.multiple_of(k * o_step_q, o_step_q), o_step_q) for k in range(4)]
                        if _ft_bd4_sh128_c16k:
                            @pl.loop(0, n_sub_cur)
                            def _sub_4q_lp(si):
                                _step_4q_lazy(slot, si * sub_w_sm, qs, os_l)
                        else:
                            for sub_off in range(0, max_ring_rows, sub_w_sm):
                                _step_4q_lazy(slot, sub_off, qs, os_l)

                    def _run_part_fori(slot, n_sub_cur):
                        def _pq_body(qi_l, _):
                            qh_i = qi_l * q_step_q
                            oh_i = qi_l * o_step_q

                            @pl.when(active_heads > qh_i)
                            def _pq_act():
                                qs_i = pl.ds(pl.multiple_of(qh_i, q_step_q), q_step_q)
                                os_i = pl.ds(pl.multiple_of(oh_i, o_step_q), o_step_q)

                                def _one_pq(sub_off):
                                    k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="k", valid_tokens=None)
                                    sei, soi = _bd4_logits_split(
                                        _to_bd4_q(q_in_vmem_ref[qs_i, :]), k_pair, n_sq_q, width_s_sm
                                    )
                                    mi, ali, bei, li, pi_d = _bd4_sm_q(
                                        sei, soi, (q_deq_vmem_ref[os_i, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_i, :] * exp2_sm), state_vmem_ref[0, os_i, :]
                                    )
                                    v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="v", valid_tokens=None)
                                    pvi = _bd4_pv_q(pi_d, v_pair)
                                    state_vmem_ref[0, os_i, :] = mi
                                    state_vmem_ref[1, os_i, :] = state_vmem_ref[1, os_i, :] * ali + li * bei
                                    state_vmem_ref[2, os_i, :] = state_vmem_ref[2, os_i, :] * ali + pvi * (bei * pv_sc_sm)

                                if _ft_bd4_sh128_c16k:
                                    @pl.loop(0, n_sub_cur)
                                    def _pq_sub_lp(si):
                                        _one_pq(si * sub_w_sm)
                                else:
                                    for sub_off in range(0, max_ring_rows, sub_w_sm):
                                        _one_pq(sub_off)
                            return None

                        lax.fori_loop(0, 4, _pq_body, None)

                    @pl.loop(0, n_blocks if _ft_bd4_sh128_c16k else n_full_b)
                    def _blk_bd4_sh128_4x(block):
                        slot = block % num_slots

                        @pl.when(block + ahead_sh < n_blocks)
                        def _nxt_bs128_4x():
                            issue(block + ahead_sh)

                        if _ft_bd4_sh128_c16k:
                            off_b = block * max_ring_pages
                            cnt_b = jnp.minimum(n_pages - off_b, max_ring_pages)
                            wait_fetch_pages(cnt_b, slot)
                            val_b = jnp.minimum(end_token - (first_page + off_b) * page_size, max_ring_rows)
                            n_sub_cur = val_b // sub_w_sm
                        else:
                            wait_fetch_pages(jnp.int32(max_ring_pages), slot)
                            n_sub_cur = jnp.int32(max_ring_rows // sub_w_sm)

                        def _do_4x_b():
                            if _w161_sh256_4q:
                                @pl.loop(0, 2)
                                def _q2_4q_lp(qbi):
                                    qb_q = qbi * (4 * q_step_q)
                                    qb_o = qbi * (4 * o_step_q)
                                    qs_b = [
                                        pl.ds(pl.multiple_of(qb_q + k * q_step_q, q_step_q), q_step_q)
                                        for k in range(4)
                                    ]
                                    os_b = [
                                        pl.ds(pl.multiple_of(qb_o + k * o_step_q, o_step_q), o_step_q)
                                        for k in range(4)
                                    ]
                                    thr3_b = qb_q + 3 * q_step_q

                                    def _run_4q_b():
                                        @pl.loop(0, n_sub_cur)
                                        def _sub_4qb_lp(si):
                                            _step_4q_lazy(slot, si * sub_w_sm, qs_b, os_b)

                                    def _run_part_b():
                                        def _pqb_body(qi_l, _):
                                            qh_i = qb_q + qi_l * q_step_q
                                            oh_i = qb_o + qi_l * o_step_q

                                            @pl.when(active_heads > qh_i)
                                            def _pqb_act():
                                                qs_i = pl.ds(pl.multiple_of(qh_i, q_step_q), q_step_q)
                                                os_i = pl.ds(pl.multiple_of(oh_i, o_step_q), o_step_q)

                                                @pl.loop(0, n_sub_cur)
                                                def _pqb_sub_lp(si):
                                                    sub_off = si * sub_w_sm
                                                    k_pair = _bkv_fp8_chunk(
                                                        slot, sub_off, sub_w_sm, kind="k", valid_tokens=None
                                                    )
                                                    sei, soi = _bd4_logits_split(
                                                        _to_bd4_q(q_in_vmem_ref[qs_i, :]),
                                                        k_pair,
                                                        n_sq_q,
                                                        width_s_sm,
                                                    )
                                                    mi, ali, bei, li, pi_d = _bd4_sm_q(
                                                        sei,
                                                        soi,
                                                        (
                                                            q_deq_vmem_ref[os_i, :]
                                                            if _ENABLE_W122_LEAN_CORE
                                                            else q_deq_vmem_ref[os_i, :] * exp2_sm
                                                        ),
                                                        state_vmem_ref[0, os_i, :],
                                                    )
                                                    v_pair = _bkv_fp8_chunk(
                                                        slot, sub_off, sub_w_sm, kind="v", valid_tokens=None
                                                    )
                                                    pvi = _bd4_pv_q(pi_d, v_pair)
                                                    state_vmem_ref[0, os_i, :] = mi
                                                    state_vmem_ref[1, os_i, :] = (
                                                        state_vmem_ref[1, os_i, :] * ali + li * bei
                                                    )
                                                    state_vmem_ref[2, os_i, :] = (
                                                        state_vmem_ref[2, os_i, :] * ali
                                                        + pvi * (bei * pv_sc_sm)
                                                    )

                                            return None

                                        lax.fori_loop(0, 4, _pqb_body, None)

                                    if active_heads is not None:

                                        @pl.when(active_heads > thr3_b)
                                        def _f4xb():
                                            _run_4q_b()

                                        @pl.when((active_heads > qb_q) & (active_heads <= thr3_b))
                                        def _p4xb():
                                            _run_part_b()

                                    else:
                                        _run_4q_b()
                            else:
                                thr3_q = 3 * q_step_q
                                if active_heads is not None:

                                    @pl.when(active_heads > thr3_q)
                                    def _f4x():
                                        _run_4q_lazy(slot, n_sub_cur)

                                    @pl.when((active_heads > 0) & (active_heads <= thr3_q))
                                    def _p4x():
                                        _run_part_fori(slot, n_sub_cur)

                                else:
                                    _run_4q_lazy(slot, n_sub_cur)

                        if _ft_bd4_sh128_c16k:
                            @pl.when(n_sub_cur > 0)
                            def _do_4x_act():
                                _do_4x_b()
                        else:
                            _do_4x_b()
                else:
                  @pl.loop(0, n_full_b)
                  def _blk_bd4_sh128(block):
                    slot = block % num_slots

                    @pl.when(block + ahead_sh < n_blocks)
                    def _nxt_bs128():
                        issue(block + ahead_sh)

                    wait_fetch_pages(jnp.int32(max_ring_pages), slot)

                    @pl.loop(0, (q_heads // q_head_rows) // 64)
                    def _t64_lp(ti):
                        q0_h = (2 * ti) * q_step_q
                        q1_h = (2 * ti + 1) * q_step_q
                        o0_h = (2 * ti) * o_step_q
                        o1_h = (2 * ti + 1) * o_step_q
                        qs0 = pl.ds(pl.multiple_of(q0_h, q_step_q), q_step_q)
                        qs1 = pl.ds(pl.multiple_of(q1_h, q_step_q), q_step_q)
                        os0 = pl.ds(pl.multiple_of(o0_h, o_step_q), o_step_q)
                        os1 = pl.ds(pl.multiple_of(o1_h, o_step_q), o_step_q)

                        def _do_2t():
                            q_s0 = _to_bd4_q(q_in_vmem_ref[qs0, :])
                            q_s1 = _to_bd4_q(q_in_vmem_ref[qs1, :])
                            sc0 = q_deq_vmem_ref[os0, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os0, :] * exp2_sm
                            sc1 = q_deq_vmem_ref[os1, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os1, :] * exp2_sm
                            cm0 = state_vmem_ref[0, os0, :]
                            cl0 = state_vmem_ref[1, os0, :]
                            ca0 = state_vmem_ref[2, os0, :]
                            cm1 = state_vmem_ref[0, os1, :]
                            cl1 = state_vmem_ref[1, os1, :]
                            ca1 = state_vmem_ref[2, os1, :]
                            for sub_off in range(0, max_ring_rows, sub_w_sm):
                                k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="k", valid_tokens=None)
                                se0, so0 = _bd4_logits_split(q_s0, k_pair, n_sq_q, width_s_sm)
                                m0, al0, be0, l0, p0 = _bd4_sm_q(se0, so0, sc0, cm0)
                                se1, so1 = _bd4_logits_split(q_s1, k_pair, n_sq_q, width_s_sm)
                                v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="v", valid_tokens=None)
                                pv0 = _bd4_pv_q(p0, v_pair)
                                m1, al1, be1, l1, p1 = _bd4_sm_q(se1, so1, sc1, cm1)
                                pv1 = _bd4_pv_q(p1, v_pair)
                                cm0, cl0, ca0 = m0, cl0 * al0 + l0 * be0, ca0 * al0 + pv0 * (be0 * pv_sc_sm)
                                cm1, cl1, ca1 = m1, cl1 * al1 + l1 * be1, ca1 * al1 + pv1 * (be1 * pv_sc_sm)
                            state_vmem_ref[0, os0, :] = cm0
                            state_vmem_ref[1, os0, :] = cl0
                            state_vmem_ref[2, os0, :] = ca0
                            state_vmem_ref[0, os1, :] = cm1
                            state_vmem_ref[1, os1, :] = cl1
                            state_vmem_ref[2, os1, :] = ca1

                        def _do_1t():
                            q_s0 = _to_bd4_q(q_in_vmem_ref[qs0, :])
                            sc0 = q_deq_vmem_ref[os0, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os0, :] * exp2_sm
                            cm0 = state_vmem_ref[0, os0, :]
                            cl0 = state_vmem_ref[1, os0, :]
                            ca0 = state_vmem_ref[2, os0, :]
                            for sub_off in range(0, max_ring_rows, sub_w_sm):
                                k_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="k", valid_tokens=None)
                                se0, so0 = _bd4_logits_split(q_s0, k_pair, n_sq_q, width_s_sm)
                                m0, al0, be0, l0, p0 = _bd4_sm_q(se0, so0, sc0, cm0)
                                v_pair = _bkv_fp8_chunk(slot, sub_off, sub_w_sm, kind="v", valid_tokens=None)
                                pv0 = _bd4_pv_q(p0, v_pair)
                                cm0, cl0, ca0 = m0, cl0 * al0 + l0 * be0, ca0 * al0 + pv0 * (be0 * pv_sc_sm)
                            state_vmem_ref[0, os0, :] = cm0
                            state_vmem_ref[1, os0, :] = cl0
                            state_vmem_ref[2, os0, :] = ca0

                        if active_heads is not None:

                            @pl.when(active_heads > q1_h)
                            def _r2t():
                                _do_2t()

                            @pl.when((active_heads > q0_h) & (active_heads <= q1_h))
                            def _r1t():
                                _do_1t()

                        else:
                            _do_2t()

                @pl.when(n_full_b < n_blocks)
                def _tail_bd4_sh128():
                    slot_t = n_full_b % num_slots
                    off_t = n_full_b * max_ring_pages
                    cnt_t = jnp.minimum(n_pages - off_t, max_ring_pages)
                    if _ft_bd4_sh128_c16k:
                        val_t = end_token - (first_page + off_t) * page_size
                        n_f_sub_t = val_t // sub_w_sm
                        rem_v_t = val_t - n_f_sub_t * sub_w_sm

                        @pl.when(rem_v_t > 0)
                        def _trem_bd4m():
                            ro_r = n_f_sub_t * sub_w_sm
                            ce_r = _bd4_c_even_iota(ro_r, width_s_sm, o_step_q)
                            co_r = ce_r + 1

                            @pl.loop(0, (q_heads // q_head_rows) // 32)
                            def _tr_bd4_lp(qi_r):
                                qh_r = qi_r * q_step_q
                                oh_r = qi_r * o_step_q
                                qs_r = pl.ds(pl.multiple_of(qh_r, q_step_q), q_step_q)
                                os_r = pl.ds(pl.multiple_of(oh_r, o_step_q), o_step_q)

                                @pl.when(jnp.bool_(True) if active_heads is None else (active_heads > qh_r))
                                def _tr_bd4_act():
                                    k_r = _bkv_fp8_chunk(slot_t, ro_r, sub_w_sm, kind="k", valid_tokens=val_t)
                                    se_r, so_r = _bd4_logits_split(
                                        _to_bd4_q(q_in_vmem_ref[qs_r, :]), k_r, n_sq_q, width_s_sm
                                    )
                                    se_r = jnp.where(ce_r < val_t, se_r, _MASK_LOGIT)
                                    so_r = jnp.where(co_r < val_t, so_r, _MASK_LOGIT)
                                    m_r, al_r, be_r, l_r, p_r = _bd4_sm_q(
                                        se_r,
                                        so_r,
                                        (q_deq_vmem_ref[os_r, :] if _ENABLE_W122_LEAN_CORE else q_deq_vmem_ref[os_r, :] * exp2_sm),
                                        state_vmem_ref[0, os_r, :],
                                    )
                                    v_r = _bkv_fp8_chunk(slot_t, ro_r, sub_w_sm, kind="v", valid_tokens=val_t)
                                    pv_r = _bd4_pv_q(p_r, v_r)
                                    state_vmem_ref[0, os_r, :] = m_r
                                    state_vmem_ref[1, os_r, :] = state_vmem_ref[1, os_r, :] * al_r + l_r * be_r
                                    state_vmem_ref[2, os_r, :] = state_vmem_ref[2, os_r, :] * al_r + pv_r * (
                                        be_r * pv_sc_sm
                                    )

                    else:
                        wait_fetch_pages(cnt_t, slot_t)
                        val_t = end_token - (first_page + off_t) * page_size
                        _accum_tail_shared_or_priv(
                            q,
                            head_offset,
                            slot_t,
                            val_t,
                            active_heads=active_heads,
                            q_exp2_sc=q_exp2_sc,
                            tight_priv=False,
                            q_vmem_row=q_vmem_row,
                            q_heads=q_heads,
                            q_in_vmem_ref=q_in_vmem_ref,
                            q_deq_vmem_ref=q_deq_vmem_ref,
                        )
            else:
                @pl.loop(0, n_blocks)
                def _block(block):
                    slot = block % num_slots
                    offset = block * max_ring_pages

                    @pl.when(block + ahead_sh < n_blocks)
                    def _next():
                        issue(block + ahead_sh)

                    count = jnp.minimum(n_pages - offset, max_ring_pages)
                    wait_fetch_pages(count, slot)
                    if probe == "nocompute":
                        return
                    valid = end_token - (first_page + offset) * page_size

                    @pl.when(valid >= max_ring_rows)
                    def _full_blk():
                        _accum_shared_or_priv(
                            q,
                            head_offset,
                            slot,
                            False,
                            valid,
                            active_heads=active_heads,
                            q_exp2_sc=q_exp2_sc,
                            q_vmem_row=q_vmem_row,
                            q_heads=q_heads,
                            q_in_vmem_ref=q_in_vmem_ref,
                            q_deq_vmem_ref=q_deq_vmem_ref,
                        )

                    @pl.when(valid < max_ring_rows)
                    def _tail_blk():
                        _accum_tail_shared_or_priv(
                            q,
                            head_offset,
                            slot,
                            valid,
                            active_heads=active_heads,
                            q_exp2_sc=q_exp2_sc,
                            tight_priv=False,
                            q_vmem_row=q_vmem_row,
                            q_heads=q_heads,
                            q_in_vmem_ref=q_in_vmem_ref,
                            q_deq_vmem_ref=q_deq_vmem_ref,
                        )

            last_slot = jnp.maximum(n_blocks - 1, 0) % num_slots
            last_loc = jnp.maximum(end_token - first_page * page_size - 1, 0) % max_ring_rows
            return last_slot, last_loc

        @pl.loop(0, cdiv(n_active, group))
        def _group(group_index):
            first = group * group_index
            size = jnp.minimum(group, n_active - first)
            first_row, _, _, _, _, _, first_base = seq_info(first)
            shared = distribution_ref[3 + group_index]
            use_quest_sh = (shared > cfg.quest_top_k) if has_quest else jnp.bool_(False)
            eff_shared = jnp.where(use_quest_sh, jnp.int32(cfg.quest_top_k), shared) if has_quest else shared

            # A partial group can still reuse its physical pages. Its batched
            # dot reads all group*16 rows; initialize the unused state lanes too.
            @pl.when((size < group) & (shared > 0))
            def _init_padding():
                state_vmem_ref[...] = jnp.zeros(state_vmem_ref.shape, jnp.float32)

            @pl.loop(0, size)
            def _init(i):
                row, active, *_ = seq_info(first + i)

                @pl.when(active)
                def _():
                    init = init_new_token_state(q_vmem_ref[row], row)
                    for j in range(3):
                        state_vmem_ref[j, pl.ds(i * q_out_head_rows, q_out_head_rows), :] = init[j]

            @pl.when(shared > 0)
            def _common():
                if has_quest:
                    @pl.when(use_quest_sh)
                    def _run_q_sh():
                        _quest_select_pages(first_base, shared, first_row, size, group, 0)
                _sw_cfg = cfg.sh_sub_chunk
                _sw = _sw_cfg if (_sw_cfg > 0 and (max_ring_rows % _sw_cfg) == 0) else max_ring_rows
                _eff_qt = (
                    min(512, group * q_head_rows)
                    if (group > 64 and kv_pack_bd4)
                    else min(cfg.shared_q_tile * 2 if kv_pack_bd4 else cfg.shared_q_tile, group * q_head_rows)
                )
                _seqs_per_qt = max(1, _eff_qt // q_head_rows)
                _tail_seqs = min(max(1, 256 // q_head_rows), group)
                _use_h1_sh = (
                    (probe != "nocompute")
                    and (not cfg.shared_fp8_qkpv)
                    and (not cfg.shared_fp8_pv_only)
                    and cfg.pv_bf16
                    and cfg.fold_col
                    and cfg.fold_128
                    and (max_ring_rows % page_size == 0)
                    and (page_size % 128 == 0)
                    and (not kv_pack_bd4 or ((page_size // 2) % 128 == 0 and (_sw // 2) % 128 == 0))
                    and (group % _seqs_per_qt == 0)
                    and (group % _tail_seqs == 0)
                )
                if _use_h1_sh:
                    _n_sub = max_ring_rows // _sw
                    _qt_h = _seqs_per_qt * q_head_rows
                    _qt_out = _seqs_per_qt * q_out_head_rows
                    _n_qt = group // _seqs_per_qt
                    _tail_h = _tail_seqs * q_head_rows
                    _tail_out = _tail_seqs * q_out_head_rows
                    _tail_n_qt = group // _tail_seqs
                    _pre_qsc = cfg.shared_qsc
                    _use_v_sc = v_scale is not None and v_scale_val != 1.0
                    _v_sc_f32 = jnp.float32(v_scale_val)
                    _exp2_f32 = jnp.float32(exp2_scale)
                    n_pages_sh = eff_shared
                    n_blocks_sh = cdiv(n_pages_sh, max_ring_pages)

                    def _issue_sh(blk):
                        off = blk * max_ring_pages
                        cnt = jnp.minimum(n_pages_sh - off, max_ring_pages)
                        start_fetch_pages(
                            first_base + off,
                            cnt,
                            blk % num_slots,
                            use_quest_smem=use_quest_sh,
                            quest_off=off,
                            pg_slot=blk & 1,
                        )
                        if pg_hbm_buf is not None:
                            nxt_b = blk + 1

                            @pl.when(nxt_b < n_blocks_sh)
                            def _pf_sh_pg():
                                nxt_off = nxt_b * max_ring_pages
                                nxt_cnt = jnp.minimum(n_pages_sh - nxt_off, max_ring_pages)
                                prefetch_fetch_pages(
                                    first_base + nxt_off,
                                    nxt_cnt,
                                    use_quest_smem=use_quest_sh,
                                    pg_slot=nxt_b & 1,
                                )

                    _w119_sh_c16k_h1 = (
                        bool(_ENABLE_SH_C16K_W119)
                        and cfg.loop_kind.startswith("shared")
                        and (cfg.chunk_sz == 16384)
                        and (cfg.max_ring_pages == 32)
                        and (cfg.sh_sub_chunk == 4 * page_size)
                    )
                    if _w119_sh_c16k_h1 or _w120_sh_u8_u16:

                        @pl.loop(0, ahead_sh)
                        def _init_h1_lp(_bi):
                            @pl.when(_bi < n_blocks_sh)
                            def _():
                                _issue_sh(_bi)

                    else:
                        for bi in range(ahead_sh):

                            @pl.when(bi < n_blocks_sh)
                            def _(_bi=bi):
                                _issue_sh(jnp.int32(_bi))

                    if _pre_qsc:
                        if group > 64 and _n_qt > 1:
                            @pl.loop(0, _n_qt)
                            def _scale_m0_lp(_qi0):
                                _l0 = pl.ds(pl.multiple_of(_qi0 * _qt_out, _qt_out), _qt_out)
                                state_vmem_ref[0, _l0, :] = state_vmem_ref[0, _l0, :] * _exp2_f32
                        else:
                            for _qi0 in range(_n_qt):
                                _l0 = pl.ds(_qi0 * _qt_out, _qt_out)
                                state_vmem_ref[0, _l0, :] = state_vmem_ref[0, _l0, :] * _exp2_f32

                    def _accum_blk(sl_sh, q_in, n_seqs_q, width_blk, cur_m, cur_l, cur_a, *, row_off: int, cast_tree_bf16: bool):
                        if kv_pack_bd4:
                            _ws = width_blk // 2
                            k_pair = _load_bkv_bd4_kv(
                                bkv_vmem_ref, sl_sh, row_off, width_blk, kind="k", page_size=page_size, interpret_mode=interpret_mode
                            )
                            se, so = _bd4_logits_split(q_in, k_pair, n_seqs_q, _ws)
                            s_mx = jnp.maximum(se, so)
                            blk_m = _broadcast_minor_128(jnp.max(_fold128_max_df(s_mx) if bool(_ENABLE_W132_H1_DFMAX) else _fold128_op(s_mx, jnp.maximum), axis=1, keepdims=True))
                            m_s = jnp.maximum(cur_m, blk_m)
                            al_s = jnp.exp2(cur_m - m_s) if _pre_qsc else jnp.exp2((cur_m - m_s) * _exp2_f32)
                            if bool(_ENABLE_W130_4QT_B128_TAIL_DF):
                                p_bd, l_s = _exp2_fold_col_bd4(
                                    se,
                                    so,
                                    m_s,
                                    _exp2_f32,
                                    n_seqs_q,
                                    pre_scaled_q=_pre_qsc,
                                    cast_bf16=True,
                                    depth_first=True,
                                )
                            else:
                                pe, le = _exp2_fold_col(se, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=cast_tree_bf16)
                                po, lo = _exp2_fold_col(so, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=cast_tree_bf16)
                                l_s = le + lo
                                p_bd = jnp.concatenate(
                                    [pe.reshape(n_seqs_q, 8, _ws), po.reshape(n_seqs_q, 8, _ws)],
                                    axis=1,
                                ).reshape(n_seqs_q * 16, _ws)
                                if not cast_tree_bf16:
                                    p_bd = p_bd.astype(jnp.bfloat16)
                            v_pair = _load_bkv_bd4_kv(
                                bkv_vmem_ref, sl_sh, row_off, width_blk, kind="v", page_size=page_size, interpret_mode=interpret_mode
                            )
                            o_bd = jnp.matmul(p_bd, v_pair, preferred_element_type=jnp.float32).reshape(n_seqs_q, 2, 8, 128)
                            out_rows_q = n_seqs_q * 8
                            o_odd = _roll_lanes_fast(
                                o_bd[:, 1].reshape(out_rows_q, 128), 64, interpret_mode=interpret_mode
                            ).reshape(n_seqs_q, 8, 128)
                            pv_s = (o_bd[:, 0] + o_odd).reshape(out_rows_q, 128)
                        else:
                            k_sub = _load_bkv_fp8_chunk(
                                bkv_vmem_ref, sl_sh, row_off, width_blk, kind="k", page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode
                            )
                            s_mat = jnp.matmul(q_in, k_sub.T, preferred_element_type=jnp.float32)
                            blk_m = _broadcast_minor_128(jnp.max(_fold128_max_df(s_mat) if bool(_ENABLE_W132_H1_DFMAX) else _fold128_op(s_mat, jnp.maximum), axis=1, keepdims=True))
                            m_s = jnp.maximum(cur_m, blk_m)
                            al_s = jnp.exp2(cur_m - m_s) if _pre_qsc else jnp.exp2((cur_m - m_s) * _exp2_f32)
                            p_s, l_s = _exp2_fold_col(s_mat, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=cast_tree_bf16)
                            p_d = p_s if cast_tree_bf16 else p_s.astype(jnp.bfloat16)
                            v_sub = _load_bkv_fp8_chunk(
                                bkv_vmem_ref, sl_sh, row_off, width_blk, kind="v", page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode
                            )
                            pv_s = jnp.matmul(p_d, v_sub, preferred_element_type=jnp.float32)
                        cur_l = cur_l * al_s + l_s
                        cur_a = cur_a * al_s + (pv_s * _v_sc_f32 if _use_v_sc else pv_s)
                        return m_s, cur_l, cur_a

                    _h1_fast_d2_multi = (
                        (not kv_pack_bd4)
                        and kv_pack_dense2
                        and (max_num_tokens <= 384)
                        and (_n_qt > 2)
                        and (_n_qt % 2 == 0)
                        and (dq == 1)
                        and (q_out_head_rows == q_head_rows)
                        and (ahead_sh >= 1)
                        and (_n_sub >= 2)
                    )
                    _h1_fast_d2_1qt = (
                        bool(_ENABLE_W150_FLAT_PRIV_PIPE)
                        and (not kv_pack_bd4)
                        and kv_pack_dense2
                        and (_n_qt == 1)
                        and (group == 32)
                        and (max_num_seqs >= 32)
                        and (dq == 1)
                        and (q_out_head_rows == q_head_rows)
                        and (ahead_sh >= 1)
                        and (_n_sub >= 2)
                    )
                    _h1_fast_d2 = (
                        (not kv_pack_bd4)
                        and kv_pack_dense2
                        and (_n_qt == 2)
                        and (group <= 64)
                        and (dq == 1)
                        and (q_out_head_rows == q_head_rows)
                        and (ahead_sh >= 1)
                        and (_n_sub >= 2)
                    ) or _h1_fast_d2_multi or _h1_fast_d2_1qt
                    _h1_fast_bd4_multi = (
                        kv_pack_bd4
                        and (max_num_tokens <= 384)
                        and (_n_qt >= 2)
                        and (_n_qt % 2 == 0)
                        and (dq == 1)
                        and (q_out_head_rows == 8)
                        and (_seqs_per_qt % 2 == 0)
                        and (_seqs_per_qt >= 4)
                        and (ahead_sh >= 1)
                        and (_n_sub >= 2)
                        and (_n_sub % 2 == 0)
                    )
                    _h1_fast_bd4 = (
                        kv_pack_bd4
                        and (_n_qt == 1)
                        and (group <= 64)
                        and (max_num_tokens in (64, 256))
                        and (dq == 1)
                        and (q_out_head_rows == 8)
                        and (_seqs_per_qt % 2 == 0)
                        and (_seqs_per_qt >= 4)
                        and (ahead_sh >= 1)
                        and (_n_sub >= 2)
                        and (_n_sub % 2 == 0)
                    ) or _h1_fast_bd4_multi
                    if _h1_fast_d2 or _h1_fast_bd4:
                        # Wave-98 (dec-rpa-w98): Zero-duplication BF16 _use_h1_sh 2-qt
                        # K/V-split full-block loop with 1-qt partial-batch guard (0-ULP):
                        # - TP=8 D2: hoist Q0/Q1, unroll _n_sub K/V-split steps (-0.98..-2.02ms).
                        # - TP=16 BD4 B=64: split Q tile into 2 halves, 2x-unrolled fori_loop
                        #   K/V-split (-0.55..-0.95ms and -355KB IMEM).
                        # Wave-115 (dec-rpa-w115): Extend pair-QT K/V-split (SM0||QK1 + PV0||SM1,
                        # strict 0-ULP, 0 extra VMEM) to shared128/256 (B<=384):
                        # - TP=8 D2 (_h1_fast_d2_multi): -60KB IMEM, -0.73..-2.22ms SH480P &
                        #   -1.32..-7.29ms partial batches, 0 regressions.
                        # - TP=16 BD4 (_h1_fast_bd4_multi): 2x-unrolled pair-QT K/V-split (-108KB
                        #   IMEM, -1.10ms SH480P on BF256 + BF128, 0 regressions).
                        n_full_sh = n_pages_sh // max_ring_pages
                        if _h1_fast_d2_multi:

                            def _sm_h1_d2m(s_mat, cm):
                                blk_m = _broadcast_minor_128(
                                    jnp.max(
                                        _fold128_max_df(s_mat)
                                        if (
                                            bool(_ENABLE_W132_H1_DFMAX)
                                            and (
                                                _n_qt == 4
                                                or (
                                                    bool(_ENABLE_W134_8QT_DFMAX)
                                                    and bool(_ENABLE_W131_D2_8QT_BD4_SH256)
                                                    and (_n_qt == 8)
                                                )
                                            )
                                        )
                                        else _fold128_op(s_mat, jnp.maximum),
                                        axis=1,
                                        keepdims=True,
                                    )
                                )
                                m_s = jnp.maximum(cm, blk_m)
                                al_s = (
                                    jnp.exp2(cm - m_s)
                                    if _pre_qsc
                                    else jnp.exp2((cm - m_s) * _exp2_f32)
                                )
                                _cb_d2m = bool(_ENABLE_W133_D2M_CASTBF16) and (_n_qt == 8)
                                p_s, l_s = _exp2_fold_col(
                                    s_mat,
                                    m_s,
                                    _exp2_f32,
                                    pre_scaled_q=_pre_qsc,
                                    cast_bf16=_cb_d2m,
                                )
                                return m_s, al_s, l_s, (p_s if _cb_d2m else p_s.astype(jnp.bfloat16))

                            if (
                                max_num_tokens
                                >= (128 if bool(_ENABLE_W130_4QT_B128_TAIL_DF) else 256)
                            ) and (
                                (_n_qt in (4, 8))
                                if bool(_ENABLE_W131_D2_8QT_BD4_SH256)
                                else (_n_qt == 4)
                            ):
                                # Wave-116 (dec-rpa-w116): On TP=8 D2 BF16 shared128 (_n_qt==4, B in {256, 384}),
                                # fuse all 4 Q-tiles per K/V unpack (4-QT lazy-state pipeline + lazy
                                # pair-first partial guard, strict 0-ULP: -1.46..-2.41ms SH480P over
                                # w115, preserving B=128, shared256 _n_qt==8 & shared64).
                                def _load_d2m_q(s_seq):
                                    qr = q_vmem_ref[
                                        pl.ds(first_row + s_seq, _seqs_per_qt), :, :
                                    ].reshape(_qt_h, 128)
                                    return (
                                        (qr.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                        if _pre_qsc
                                        else qr
                                    )

                                def _step_bf4_kv(sl_sh, ro, seqs, ls, q_hoist=None):
                                    k_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="k", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    s0 = jnp.matmul(
                                        _load_d2m_q(seqs[0]) if q_hoist is None else q_hoist[0],
                                        k_sub.T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    m0, al0, l0, p0 = _sm_h1_d2m(s0, state_vmem_ref[0, ls[0], :])
                                    s1 = jnp.matmul(
                                        _load_d2m_q(seqs[1]) if q_hoist is None else q_hoist[1],
                                        k_sub.T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    v_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="v", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    pv0 = jnp.matmul(p0, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, ls[0], :] = m0
                                    state_vmem_ref[1, ls[0], :] = state_vmem_ref[1, ls[0], :] * al0 + l0
                                    state_vmem_ref[2, ls[0], :] = state_vmem_ref[2, ls[0], :] * al0 + (
                                        pv0 * _v_sc_f32 if _use_v_sc else pv0
                                    )
                                    m1, al1, l1, p1 = _sm_h1_d2m(s1, state_vmem_ref[0, ls[1], :])
                                    s2 = jnp.matmul(
                                        _load_d2m_q(seqs[2]) if q_hoist is None else q_hoist[2],
                                        k_sub.T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    pv1 = jnp.matmul(p1, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, ls[1], :] = m1
                                    state_vmem_ref[1, ls[1], :] = state_vmem_ref[1, ls[1], :] * al1 + l1
                                    state_vmem_ref[2, ls[1], :] = state_vmem_ref[2, ls[1], :] * al1 + (
                                        pv1 * _v_sc_f32 if _use_v_sc else pv1
                                    )
                                    m2, al2, l2, p2 = _sm_h1_d2m(s2, state_vmem_ref[0, ls[2], :])
                                    s3 = jnp.matmul(
                                        _load_d2m_q(seqs[3]) if q_hoist is None else q_hoist[3],
                                        k_sub.T,
                                        preferred_element_type=jnp.float32,
                                    )
                                    pv2 = jnp.matmul(p2, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, ls[2], :] = m2
                                    state_vmem_ref[1, ls[2], :] = state_vmem_ref[1, ls[2], :] * al2 + l2
                                    state_vmem_ref[2, ls[2], :] = state_vmem_ref[2, ls[2], :] * al2 + (
                                        pv2 * _v_sc_f32 if _use_v_sc else pv2
                                    )
                                    m3, al3, l3, p3 = _sm_h1_d2m(s3, state_vmem_ref[0, ls[3], :])
                                    pv3 = jnp.matmul(p3, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, ls[3], :] = m3
                                    state_vmem_ref[1, ls[3], :] = state_vmem_ref[1, ls[3], :] * al3 + l3
                                    state_vmem_ref[2, ls[3], :] = state_vmem_ref[2, ls[3], :] * al3 + (
                                        pv3 * _v_sc_f32 if _use_v_sc else pv3
                                    )

                                def _step_bf2_kv(sl_sh, ro, q0_v, q1_v, l0, l1):
                                    k_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="k", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    s0 = jnp.matmul(q0_v, k_sub.T, preferred_element_type=jnp.float32)
                                    m0, al0, l0_v, p0 = _sm_h1_d2m(s0, state_vmem_ref[0, l0, :])
                                    s1 = jnp.matmul(q1_v, k_sub.T, preferred_element_type=jnp.float32)
                                    v_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="v", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    pv0 = jnp.matmul(p0, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, l0, :] = m0
                                    state_vmem_ref[1, l0, :] = state_vmem_ref[1, l0, :] * al0 + l0_v
                                    state_vmem_ref[2, l0, :] = state_vmem_ref[2, l0, :] * al0 + (
                                        pv0 * _v_sc_f32 if _use_v_sc else pv0
                                    )
                                    m1, al1, l1_v, p1 = _sm_h1_d2m(s1, state_vmem_ref[0, l1, :])
                                    pv1 = jnp.matmul(p1, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, l1, :] = m1
                                    state_vmem_ref[1, l1, :] = state_vmem_ref[1, l1, :] * al1 + l1_v
                                    state_vmem_ref[2, l1, :] = state_vmem_ref[2, l1, :] * al1 + (
                                        pv1 * _v_sc_f32 if _use_v_sc else pv1
                                    )

                                def _step_bf1_kv(sl_sh, ro, q0_v, l0):
                                    k_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="k", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    s0 = jnp.matmul(q0_v, k_sub.T, preferred_element_type=jnp.float32)
                                    m0, al0, l0_v, p0 = _sm_h1_d2m(s0, state_vmem_ref[0, l0, :])
                                    v_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="v", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    pv0 = jnp.matmul(p0, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, l0, :] = m0
                                    state_vmem_ref[1, l0, :] = state_vmem_ref[1, l0, :] * al0 + l0_v
                                    state_vmem_ref[2, l0, :] = state_vmem_ref[2, l0, :] * al0 + (
                                        pv0 * _v_sc_f32 if _use_v_sc else pv0
                                    )

                                def _step_bf8_kv(sl_sh, ro, seqs, ls):
                                    k_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="k", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    s0 = jnp.matmul(_load_d2m_q(seqs[0]), k_sub.T, preferred_element_type=jnp.float32)
                                    m_cur, al_cur, l_cur, p_cur = _sm_h1_d2m(s0, state_vmem_ref[0, ls[0], :])
                                    s_next = jnp.matmul(_load_d2m_q(seqs[1]), k_sub.T, preferred_element_type=jnp.float32)
                                    v_sub = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="v", page_size=page_size,
                                        kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                    )
                                    for k in range(7):
                                        pv_cur = jnp.matmul(p_cur, v_sub, preferred_element_type=jnp.float32)
                                        state_vmem_ref[0, ls[k], :] = m_cur
                                        state_vmem_ref[1, ls[k], :] = state_vmem_ref[1, ls[k], :] * al_cur + l_cur
                                        state_vmem_ref[2, ls[k], :] = state_vmem_ref[2, ls[k], :] * al_cur + (
                                            pv_cur * _v_sc_f32 if _use_v_sc else pv_cur
                                        )
                                        m_cur, al_cur, l_cur, p_cur = _sm_h1_d2m(s_next, state_vmem_ref[0, ls[k + 1], :])
                                        if k < 6:
                                            s_next = jnp.matmul(_load_d2m_q(seqs[k + 2]), k_sub.T, preferred_element_type=jnp.float32)
                                    pv_last = jnp.matmul(p_cur, v_sub, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, ls[7], :] = m_cur
                                    state_vmem_ref[1, ls[7], :] = state_vmem_ref[1, ls[7], :] * al_cur + l_cur
                                    state_vmem_ref[2, ls[7], :] = state_vmem_ref[2, ls[7], :] * al_cur + (
                                        pv_last * _v_sc_f32 if _use_v_sc else pv_last
                                    )

                                _ft_d2m4 = bool(_w119_sh_c16k_h1 and (_sw == 4 * page_size))

                                @pl.loop(0, n_blocks_sh if _ft_d2m4 else n_full_sh)
                                def _bp_d2_m4(blk):
                                    sl_sh = blk % num_slots

                                    @pl.when(blk + ahead_sh < n_blocks_sh)
                                    def _pf_d2m4():
                                        _issue_sh(blk + ahead_sh)

                                    if _ft_d2m4:
                                        cnt_c = jnp.minimum(n_pages_sh - blk * max_ring_pages, max_ring_pages)
                                        wait_fetch_pages(cnt_c, sl_sh)
                                        _ns_c = cnt_c // jnp.int32(4)
                                    else:
                                        wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                        _ns_c = jnp.int32(_n_sub)

                                    def _run_d2m4_body():
                                      if _n_qt == 4:
                                        s3_q = 3 * _seqs_per_qt
                                        seqs4 = [k * _seqs_per_qt for k in range(4)]
                                        ls4 = [pl.ds(pl.multiple_of(k * _qt_out, _qt_out), _qt_out) for k in range(4)]

                                        @pl.when(size > s3_q)
                                        def _f4_bf():
                                            # Wave-125 (dec-rpa-w125): Hoist pre-scaled BF16 Q tiles
                                            # outside @pl.loop(0, _ns_c) on TP=8 D2 BF16 shared128
                                            # B=384 (cuts 8x redundant F32 scaling per 16K block;
                                            # STRICT 0-ULP: -0.20ms SH480P, -0.11ms SH256P).
                                            _qh_d2 = (
                                                tuple(_load_d2m_q(s_) for s_ in seqs4)
                                                if (_ENABLE_W125_PG1_QUAD_SH_LEAN and _pre_qsc and (max_num_tokens == 384))
                                                else None
                                            )

                                            @pl.loop(0, _ns_c)
                                            def _sub_q4(si):
                                                _step_bf4_kv(sl_sh, si * _sw, seqs4, ls4, q_hoist=_qh_d2)

                                        @pl.when(size <= s3_q)
                                        def _p4_bf():
                                            @pl.loop(0, 2)
                                            def _pp4_bf(pi_s):
                                                s0_p = (2 * pi_s) * _seqs_per_qt
                                                s1_p = s0_p + _seqs_per_qt
                                                l0_p = pl.ds(pl.multiple_of((2 * pi_s) * _qt_out, _qt_out), _qt_out)
                                                l1_p = pl.ds(pl.multiple_of((2 * pi_s + 1) * _qt_out, _qt_out), _qt_out)

                                                @pl.when(size > s1_p)
                                                def _p2_b():
                                                    q0_v = _load_d2m_q(s0_p)
                                                    q1_v = _load_d2m_q(s1_p)

                                                    @pl.loop(0, _ns_c)
                                                    def _s2_lp(si):
                                                        _step_bf2_kv(sl_sh, si * _sw, q0_v, q1_v, l0_p, l1_p)

                                                @pl.when((size > s0_p) & (size <= s1_p))
                                                def _p1_b():
                                                    q0_v = _load_d2m_q(s0_p)

                                                    @pl.loop(0, _ns_c)
                                                    def _s1_lp(si):
                                                        _step_bf1_kv(sl_sh, si * _sw, q0_v, l0_p)
                                      else:
                                        s7_q = 7 * _seqs_per_qt
                                        seqs8 = [k * _seqs_per_qt for k in range(8)]
                                        ls8 = [pl.ds(pl.multiple_of(k * _qt_out, _qt_out), _qt_out) for k in range(8)]

                                        @pl.when(size > s7_q)
                                        def _f8_bf():
                                            @pl.loop(0, _ns_c)
                                            def _sub_q8(si):
                                                _step_bf8_kv(sl_sh, si * _sw, seqs8, ls8)

                                        @pl.when(size <= s7_q)
                                        def _p8_bf():
                                            def _p1_step(qi_s, _):
                                                s0_p = qi_s * _seqs_per_qt
                                                l0_p = pl.ds(pl.multiple_of(qi_s * _qt_out, _qt_out), _qt_out)

                                                @pl.when(size > s0_p)
                                                def _p1_b():
                                                    q0_v = _load_d2m_q(s0_p)

                                                    @pl.loop(0, _ns_c)
                                                    def _s1_lp(si):
                                                        _step_bf1_kv(sl_sh, si * _sw, q0_v, l0_p)

                                                return None

                                            lax.fori_loop(0, 8, _p1_step, None)

                                    if _ft_d2m4:

                                        @pl.when(_ns_c > 0)
                                        def _do_d2m4():
                                            _run_d2m4_body()

                                    else:
                                        _run_d2m4_body()
                            else:
                              @pl.loop(0, n_full_sh)
                              def _bp_d2_multi(blk):
                                sl_sh = blk % num_slots

                                @pl.when(blk + ahead_sh < n_blocks_sh)
                                def _pf_d2m():
                                    _issue_sh(blk + ahead_sh)

                                wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)

                                @pl.loop(0, _n_qt // 2)
                                def _d2_pair_lp(pi):
                                    s0_seq = (2 * pi) * _seqs_per_qt
                                    s1_seq = s0_seq + _seqs_per_qt
                                    l0_p = pl.ds(pl.multiple_of((2 * pi) * _qt_out, _qt_out), _qt_out)
                                    l1_p = pl.ds(pl.multiple_of((2 * pi + 1) * _qt_out, _qt_out), _qt_out)

                                    @pl.when(size > s1_seq)
                                    def _d2m_p2():
                                        qr0 = q_vmem_ref[
                                            pl.ds(first_row + s0_seq, _seqs_per_qt), :, :
                                        ].reshape(_qt_h, 128)
                                        qr1 = q_vmem_ref[
                                            pl.ds(first_row + s1_seq, _seqs_per_qt), :, :
                                        ].reshape(_qt_h, 128)
                                        qi0 = (
                                            (qr0.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                            if _pre_qsc
                                            else qr0
                                        )
                                        qi1 = (
                                            (qr1.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                            if _pre_qsc
                                            else qr1
                                        )
                                        st = (
                                            state_vmem_ref[0, l0_p, :],
                                            state_vmem_ref[1, l0_p, :],
                                            state_vmem_ref[2, l0_p, :],
                                            state_vmem_ref[0, l1_p, :],
                                            state_vmem_ref[1, l1_p, :],
                                            state_vmem_ref[2, l1_p, :],
                                        )

                                        def _step_d2m(si, st_in):
                                            cm0, cl0, ca0, cm1, cl1, ca1 = st_in
                                            ro = si * _sw
                                            k_sub = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="k",
                                                page_size=page_size,
                                                kv_pack_dense2=kv_pack_dense2,
                                                interpret_mode=interpret_mode,
                                            )
                                            s0 = jnp.matmul(
                                                qi0, k_sub.T, preferred_element_type=jnp.float32
                                            )
                                            m0, al0, l0, p0 = _sm_h1_d2m(s0, cm0)
                                            s1 = jnp.matmul(
                                                qi1, k_sub.T, preferred_element_type=jnp.float32
                                            )
                                            v_sub = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="v",
                                                page_size=page_size,
                                                kv_pack_dense2=kv_pack_dense2,
                                                interpret_mode=interpret_mode,
                                            )
                                            pv0 = jnp.matmul(
                                                p0, v_sub, preferred_element_type=jnp.float32
                                            )
                                            m1, al1, l1, p1 = _sm_h1_d2m(s1, cm1)
                                            pv1 = jnp.matmul(
                                                p1, v_sub, preferred_element_type=jnp.float32
                                            )
                                            return (
                                                m0,
                                                cl0 * al0 + l0,
                                                ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                                m1,
                                                cl1 * al1 + l1,
                                                ca1 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1),
                                            )

                                        st = lax.fori_loop(0, _n_sub, _step_d2m, st)
                                        (
                                            state_vmem_ref[0, l0_p, :],
                                            state_vmem_ref[1, l0_p, :],
                                            state_vmem_ref[2, l0_p, :],
                                            state_vmem_ref[0, l1_p, :],
                                            state_vmem_ref[1, l1_p, :],
                                            state_vmem_ref[2, l1_p, :],
                                        ) = st

                                    @pl.when((size > s0_seq) & (size <= s1_seq))
                                    def _d2m_p1():
                                        qr0 = q_vmem_ref[
                                            pl.ds(first_row + s0_seq, _seqs_per_qt), :, :
                                        ].reshape(_qt_h, 128)
                                        qi0 = (
                                            (qr0.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                            if _pre_qsc
                                            else qr0
                                        )
                                        st0 = (
                                            state_vmem_ref[0, l0_p, :],
                                            state_vmem_ref[1, l0_p, :],
                                            state_vmem_ref[2, l0_p, :],
                                        )

                                        def _s1m(si, st_u):
                                            cm0, cl0, ca0 = st_u
                                            ro = si * _sw
                                            k_sub = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="k",
                                                page_size=page_size,
                                                kv_pack_dense2=kv_pack_dense2,
                                                interpret_mode=interpret_mode,
                                            )
                                            s0 = jnp.matmul(
                                                qi0, k_sub.T, preferred_element_type=jnp.float32
                                            )
                                            m0, al0, l0, p0 = _sm_h1_d2m(s0, cm0)
                                            v_sub = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="v",
                                                page_size=page_size,
                                                kv_pack_dense2=kv_pack_dense2,
                                                interpret_mode=interpret_mode,
                                            )
                                            pv0 = jnp.matmul(
                                                p0, v_sub, preferred_element_type=jnp.float32
                                            )
                                            return (
                                                m0,
                                                cl0 * al0 + l0,
                                                ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                            )

                                        cm0, cl0, ca0 = lax.fori_loop(0, _n_sub, _s1m, st0)
                                        state_vmem_ref[0, l0_p, :] = cm0
                                        state_vmem_ref[1, l0_p, :] = cl0
                                        state_vmem_ref[2, l0_p, :] = ca0
                        elif _h1_fast_d2:
                            q_r0 = q_vmem_ref[pl.ds(first_row, _seqs_per_qt), :, :].reshape(_qt_h, 128)
                            q_i0 = (
                                (q_r0.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                if _pre_qsc
                                else q_r0
                            )
                            if not _h1_fast_d2_1qt:
                                q_r1 = q_vmem_ref[
                                    pl.ds(first_row + _seqs_per_qt, _seqs_per_qt), :, :
                                ].reshape(_qt_h, 128)
                                q_i1 = (
                                    (q_r1.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                    if _pre_qsc
                                    else q_r1
                                )
                            l0_h = pl.ds(0, _qt_out)
                            l1_h = pl.ds(_qt_out, _qt_out)

                            def _sm_h1_d2(s_mat, cm):
                                blk_m = _broadcast_minor_128(
                                    jnp.max(
                                        _fold128_max_df(s_mat)
                                        if bool(_ENABLE_W132_H1_DFMAX)
                                        else _fold128_op(s_mat, jnp.maximum),
                                        axis=1,
                                        keepdims=True,
                                    )
                                )
                                m_s = jnp.maximum(cm, blk_m)
                                al_s = (
                                    jnp.exp2(cm - m_s)
                                    if _pre_qsc
                                    else jnp.exp2((cm - m_s) * _exp2_f32)
                                )
                                p_s, l_s = _exp2_fold_col(
                                    s_mat, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=False
                                )
                                return m_s, al_s, l_s, p_s.astype(jnp.bfloat16)

                            def _step_h1_d2(sl_sh, ro, st):
                                cm0, cl0, ca0, cm1, cl1, ca1 = st
                                k_sub = _load_bkv_fp8_chunk(
                                    bkv_vmem_ref,
                                    sl_sh,
                                    ro,
                                    _sw,
                                    kind="k",
                                    page_size=page_size,
                                    kv_pack_dense2=kv_pack_dense2,
                                    interpret_mode=interpret_mode,
                                )
                                s0 = jnp.matmul(q_i0, k_sub.T, preferred_element_type=jnp.float32)
                                s1 = jnp.matmul(q_i1, k_sub.T, preferred_element_type=jnp.float32)
                                m0, al0, l0, p0 = _sm_h1_d2(s0, cm0)
                                v_sub = _load_bkv_fp8_chunk(
                                    bkv_vmem_ref,
                                    sl_sh,
                                    ro,
                                    _sw,
                                    kind="v",
                                    page_size=page_size,
                                    kv_pack_dense2=kv_pack_dense2,
                                    interpret_mode=interpret_mode,
                                )
                                pv0 = jnp.matmul(p0, v_sub, preferred_element_type=jnp.float32)
                                m1, al1, l1, p1 = _sm_h1_d2(s1, cm1)
                                pv1 = jnp.matmul(p1, v_sub, preferred_element_type=jnp.float32)
                                return (
                                    m0,
                                    cl0 * al0 + l0,
                                    ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                    m1,
                                    cl1 * al1 + l1,
                                    ca1 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1),
                                )

                            def _do_h1_d2_1qt():
                                init_h1 = (
                                    state_vmem_ref[0, l0_h, :],
                                    state_vmem_ref[1, l0_h, :],
                                    state_vmem_ref[2, l0_h, :],
                                )

                                def _bf_d2_1qt(blk, carry):
                                    sl_sh = blk % num_slots

                                    @pl.when(blk + ahead_sh < n_blocks_sh)
                                    def _pf_d2_1():
                                        _issue_sh(blk + ahead_sh)

                                    wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)

                                    def _s1(si, st):
                                        cm0, cl0, ca0 = st
                                        ro = si * _sw
                                        k_sub = _load_bkv_fp8_chunk(
                                            bkv_vmem_ref,
                                            sl_sh,
                                            ro,
                                            _sw,
                                            kind="k",
                                            page_size=page_size,
                                            kv_pack_dense2=kv_pack_dense2,
                                            interpret_mode=interpret_mode,
                                        )
                                        s0 = jnp.matmul(
                                            q_i0, k_sub.T, preferred_element_type=jnp.float32
                                        )
                                        m0, al0, l0, p0 = _sm_h1_d2(s0, cm0)
                                        v_sub = _load_bkv_fp8_chunk(
                                            bkv_vmem_ref,
                                            sl_sh,
                                            ro,
                                            _sw,
                                            kind="v",
                                            page_size=page_size,
                                            kv_pack_dense2=kv_pack_dense2,
                                            interpret_mode=interpret_mode,
                                        )
                                        pv0 = jnp.matmul(
                                            p0, v_sub, preferred_element_type=jnp.float32
                                        )
                                        return (
                                            m0,
                                            cl0 * al0 + l0,
                                            ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                        )

                                    # Skip _s1_pp on _h1_fast_d2_1qt: avoids +2.69 MiB VMEM spill on TP=8 B=256 W4
                                    # while cutting ~126 KB IMEM across BF32 shared32 common-prefix loops.
                                    if (_n_sub % 2) == 0 and _n_sub >= 2 and (not _h1_fast_d2_1qt):
                                        # Wave-102 (dec-rpa-w102): Pipeline pairs of sub-chunks in D2 BF16
                                        # 1-QT partial path (-2.105ms PART24_B64, -2.204ms PART96_B256, 0-ULP).
                                        def _s1_pp(gi_u, st_u):
                                            cm, cl, ca = st_u
                                            ro0, ro1 = (2 * gi_u) * _sw, (2 * gi_u + 1) * _sw
                                            k0 = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref, sl_sh, ro0, _sw, kind="k",
                                                page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                            )
                                            s0 = jnp.matmul(q_i0, k0.T, preferred_element_type=jnp.float32)
                                            m0, al0, l0, p0 = _sm_h1_d2(s0, cm)
                                            k1 = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref, sl_sh, ro1, _sw, kind="k",
                                                page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                            )
                                            s1 = jnp.matmul(q_i0, k1.T, preferred_element_type=jnp.float32)
                                            v0 = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref, sl_sh, ro0, _sw, kind="v",
                                                page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                            )
                                            pv0 = jnp.matmul(p0, v0, preferred_element_type=jnp.float32)
                                            m1, al1, l1, p1 = _sm_h1_d2(s1, m0)
                                            v1 = _load_bkv_fp8_chunk(
                                                bkv_vmem_ref, sl_sh, ro1, _sw, kind="v",
                                                page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode,
                                            )
                                            pv1 = jnp.matmul(p1, v1, preferred_element_type=jnp.float32)
                                            cl0 = cl * al0 + l0
                                            ca0 = ca * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0)
                                            return m1, cl0 * al1 + l1, ca0 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1)

                                        if _n_sub == 2:
                                            return _s1_pp(0, carry)
                                        return lax.fori_loop(0, _n_sub // 2, _s1_pp, carry)
                                    return lax.fori_loop(0, _n_sub, _s1, carry)

                                cm0, cl0, ca0 = lax.fori_loop(0, n_full_sh, _bf_d2_1qt, init_h1)
                                state_vmem_ref[0, l0_h, :] = cm0
                                state_vmem_ref[1, l0_h, :] = cl0
                                state_vmem_ref[2, l0_h, :] = ca0

                            if _h1_fast_d2_1qt:
                                _do_h1_d2_1qt()
                            else:
                                @pl.when(size > _seqs_per_qt)
                                def _do_h1_d2_2qt():
                                    @pl.loop(0, n_full_sh)
                                    def _bp_d2(blk):
                                        sl_sh = blk % num_slots

                                        @pl.when(blk + ahead_sh < n_blocks_sh)
                                        def _pf_d2():
                                            _issue_sh(blk + ahead_sh)

                                        wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                        st = (
                                            state_vmem_ref[0, l0_h, :],
                                            state_vmem_ref[1, l0_h, :],
                                            state_vmem_ref[2, l0_h, :],
                                            state_vmem_ref[0, l1_h, :],
                                            state_vmem_ref[1, l1_h, :],
                                            state_vmem_ref[2, l1_h, :],
                                        )
                                        for si in range(_n_sub):
                                            st = _step_h1_d2(sl_sh, si * _sw, st)
                                        cm0, cl0, ca0, cm1, cl1, ca1 = st
                                        state_vmem_ref[0, l0_h, :] = cm0
                                        state_vmem_ref[1, l0_h, :] = cl0
                                        state_vmem_ref[2, l0_h, :] = ca0
                                        state_vmem_ref[0, l1_h, :] = cm1
                                        state_vmem_ref[1, l1_h, :] = cl1
                                        state_vmem_ref[2, l1_h, :] = ca1

                                @pl.when(size <= _seqs_per_qt)
                                def _do_h1_d2_1qt_part():
                                    _do_h1_d2_1qt()
                        elif _h1_fast_bd4_multi:
                            _ws_h = _sw // 2

                            def _sm_h1_bd4m(se, so, cm):
                                if _ENABLE_W123_DMA_BD4_LEAN:
                                    blk_m = _broadcast_minor_128(
                                        jnp.max(
                                            _fold128_max_df(jnp.maximum(se, so)),
                                            axis=1,
                                            keepdims=True,
                                        )
                                    )
                                    m_s = jnp.maximum(cm, blk_m)
                                    al_s = (
                                        jnp.exp2(cm - m_s)
                                        if _pre_qsc
                                        else jnp.exp2((cm - m_s) * _exp2_f32)
                                    )
                                    p_bd, l_tot = _exp2_fold_col_bd4(
                                        se,
                                        so,
                                        m_s,
                                        _exp2_f32,
                                        _seqs_per_qt,
                                        pre_scaled_q=_pre_qsc,
                                        cast_bf16=True,
                                        depth_first=True,
                                    )
                                    return m_s, al_s, l_tot, p_bd
                                blk_m = _broadcast_minor_128(
                                    jnp.max(
                                        _fold128_op(jnp.maximum(se, so), jnp.maximum),
                                        axis=1,
                                        keepdims=True,
                                    )
                                )
                                m_s = jnp.maximum(cm, blk_m)
                                al_s = (
                                    jnp.exp2(cm - m_s)
                                    if _pre_qsc
                                    else jnp.exp2((cm - m_s) * _exp2_f32)
                                )
                                pe, le = _exp2_fold_col(
                                    se, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=False
                                )
                                po, lo = _exp2_fold_col(
                                    so, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=False
                                )
                                p_bd = (
                                    jnp.concatenate(
                                        [
                                            pe.reshape(_seqs_per_qt, 8, _ws_h),
                                            po.reshape(_seqs_per_qt, 8, _ws_h),
                                        ],
                                        axis=1,
                                    )
                                    .reshape(_seqs_per_qt * 16, _ws_h)
                                    .astype(jnp.bfloat16)
                                )
                                return m_s, al_s, (le + lo), p_bd

                            def _pv_h1_bd4m(p_bd, v_pair):
                                o_bd = jnp.matmul(
                                    p_bd, v_pair, preferred_element_type=jnp.float32
                                ).reshape(_seqs_per_qt, 2, 8, 128)
                                o_odd = _roll_lanes_fast(
                                    o_bd[:, 1].reshape(_qt_out, 128),
                                    64,
                                    interpret_mode=interpret_mode,
                                ).reshape(_seqs_per_qt, 8, 128)
                                return (o_bd[:, 0] + o_odd).reshape(_qt_out, 128)

                            def _load_bd4_qm(seq_off):
                                qr = q_vmem_ref[
                                    pl.ds(first_row + seq_off, _seqs_per_qt), :, :
                                ].reshape(_qt_h, 128)
                                qu = (
                                    (qr.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                    if _pre_qsc
                                    else qr
                                )
                                return _to_bd4_q(qu)

                            if (
                                (max_num_tokens in (256, 384))
                                or (
                                    bool(_ENABLE_W139_BD4_WIN)
                                    and (max_num_tokens == 128)
                                    and _w119_sh_c16k_h1
                                    and (_sw == 4 * page_size)
                                )
                            ) and ((_n_qt % 4) == 0):
                                # Wave-116 (dec-rpa-w116): On TP=16 BD4 BF16 shared128/256 B in
                                # (256, 384), fuse 4x32-seq Q tiles per K/V unpack via lazy-state
                                # lax.fori_loop + compact pair-first partial guard (strict 0-ULP,
                                # avoids B=256 sub=2048 VMEM spill: -1.72ms BF128 B=256, -0.58ms
                                # BF256 B=256, -2.38ms BF128 B=384 SH480P over w115; preserves B=128).
                                def _step_b4_q4(sl_sh, ro, seqs, ls4, q_hoist=None):
                                    kp = _load_bkv_bd4_kv(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="k",
                                        page_size=page_size, interpret_mode=interpret_mode,
                                    )
                                    se0, so0 = _bd4_logits_split(
                                        _load_bd4_qm(seqs[0]) if q_hoist is None else q_hoist[0], kp, _seqs_per_qt, _ws_h
                                    )
                                    m0, al0, l0, p0 = _sm_h1_bd4m(se0, so0, state_vmem_ref[0, ls4[0], :])
                                    se1, so1 = _bd4_logits_split(
                                        _load_bd4_qm(seqs[1]) if q_hoist is None else q_hoist[1], kp, _seqs_per_qt, _ws_h
                                    )
                                    vp = _load_bkv_bd4_kv(
                                        bkv_vmem_ref, sl_sh, ro, _sw, kind="v",
                                        page_size=page_size, interpret_mode=interpret_mode,
                                    )
                                    pv0 = _pv_h1_bd4m(p0, vp)
                                    state_vmem_ref[0, ls4[0], :] = m0
                                    state_vmem_ref[1, ls4[0], :] = state_vmem_ref[1, ls4[0], :] * al0 + l0
                                    state_vmem_ref[2, ls4[0], :] = state_vmem_ref[2, ls4[0], :] * al0 + (
                                        pv0 * _v_sc_f32 if _use_v_sc else pv0
                                    )
                                    m1, al1, l1, p1 = _sm_h1_bd4m(se1, so1, state_vmem_ref[0, ls4[1], :])
                                    se2, so2 = _bd4_logits_split(
                                        _load_bd4_qm(seqs[2]) if q_hoist is None else q_hoist[2], kp, _seqs_per_qt, _ws_h
                                    )
                                    pv1 = _pv_h1_bd4m(p1, vp)
                                    state_vmem_ref[0, ls4[1], :] = m1
                                    state_vmem_ref[1, ls4[1], :] = state_vmem_ref[1, ls4[1], :] * al1 + l1
                                    state_vmem_ref[2, ls4[1], :] = state_vmem_ref[2, ls4[1], :] * al1 + (
                                        pv1 * _v_sc_f32 if _use_v_sc else pv1
                                    )
                                    m2, al2, l2, p2 = _sm_h1_bd4m(se2, so2, state_vmem_ref[0, ls4[2], :])
                                    se3, so3 = _bd4_logits_split(
                                        _load_bd4_qm(seqs[3]) if q_hoist is None else q_hoist[3], kp, _seqs_per_qt, _ws_h
                                    )
                                    pv2 = _pv_h1_bd4m(p2, vp)
                                    state_vmem_ref[0, ls4[2], :] = m2
                                    state_vmem_ref[1, ls4[2], :] = state_vmem_ref[1, ls4[2], :] * al2 + l2
                                    state_vmem_ref[2, ls4[2], :] = state_vmem_ref[2, ls4[2], :] * al2 + (
                                        pv2 * _v_sc_f32 if _use_v_sc else pv2
                                    )
                                    m3, al3, l3, p3 = _sm_h1_bd4m(se3, so3, state_vmem_ref[0, ls4[3], :])
                                    pv3 = _pv_h1_bd4m(p3, vp)
                                    state_vmem_ref[0, ls4[3], :] = m3
                                    state_vmem_ref[1, ls4[3], :] = state_vmem_ref[1, ls4[3], :] * al3 + l3
                                    state_vmem_ref[2, ls4[3], :] = state_vmem_ref[2, ls4[3], :] * al3 + (
                                        pv3 * _v_sc_f32 if _use_v_sc else pv3
                                    )

                                _ft_b4m4 = bool(_w119_sh_c16k_h1 and (_sw == 4 * page_size))

                                @pl.loop(0, n_blocks_sh if _ft_b4m4 else n_full_sh)
                                def _bpb_bd4_m4(blk):
                                    sl_sh = blk % num_slots

                                    @pl.when(blk + ahead_sh < n_blocks_sh)
                                    def _pf_b4m4():
                                        _issue_sh(blk + ahead_sh)

                                    if _ft_b4m4:
                                        cnt_c = jnp.minimum(n_pages_sh - blk * max_ring_pages, max_ring_pages)
                                        wait_fetch_pages(cnt_c, sl_sh)
                                        _ns_b4 = cnt_c // jnp.int32(4)
                                    else:
                                        wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                        _ns_b4 = jnp.int32(_n_sub)

                                    def _run_b4m4_body():
                                        @pl.loop(0, _n_qt // 4)
                                        def _q4_b4_lp(qi_q):
                                            s0_q = (4 * qi_q) * _seqs_per_qt
                                            s3_q = (4 * qi_q + 3) * _seqs_per_qt
                                            seqs = [(4 * qi_q + k) * _seqs_per_qt for k in range(4)]
                                            ls4 = [
                                                pl.ds(pl.multiple_of((4 * qi_q + k) * _qt_out, _qt_out), _qt_out)
                                                for k in range(4)
                                            ]

                                            @pl.when(size > s3_q)
                                            def _f4_b4():
                                                _qh_bd4 = (
                                                    tuple(_load_bd4_qm(s_) for s_ in seqs)
                                                    if (
                                                        _ENABLE_W126_DF_FOLD_SWA_LEAN
                                                        and _pre_qsc
                                                        and (
                                                            (max_num_tokens == 256)
                                                            or (bool(_ENABLE_W139_BD4_WIN) and (max_num_tokens == 128))
                                                        )
                                                    )
                                                    else None
                                                )

                                                def _f4_s(si, _):
                                                    _step_b4_q4(sl_sh, si * _sw, seqs, ls4, q_hoist=_qh_bd4)
                                                    return None

                                                lax.fori_loop(0, _ns_b4, _f4_s, None)

                                            @pl.when((size > s0_q) & (size <= s3_q))
                                            def _p4_b4():
                                                @pl.loop(0, 2)
                                                def _pp_b4(pi_s):
                                                    s0_p = (4 * qi_q + 2 * pi_s) * _seqs_per_qt
                                                    s1_p = s0_p + _seqs_per_qt
                                                    l0_p = pl.ds(
                                                        pl.multiple_of((4 * qi_q + 2 * pi_s) * _qt_out, _qt_out),
                                                        _qt_out,
                                                    )
                                                    l1_p = pl.ds(
                                                        pl.multiple_of((4 * qi_q + 2 * pi_s + 1) * _qt_out, _qt_out),
                                                        _qt_out,
                                                    )

                                                    @pl.when(size > s1_p)
                                                    def _p2_b4():
                                                        qi0_p = _load_bd4_qm(s0_p)
                                                        qi1_p = _load_bd4_qm(s1_p)

                                                        def _s2_f(si, _):
                                                            ro = si * _sw
                                                            kp = _load_bkv_bd4_kv(
                                                                bkv_vmem_ref, sl_sh, ro, _sw, kind="k",
                                                                page_size=page_size, interpret_mode=interpret_mode,
                                                            )
                                                            se0, so0 = _bd4_logits_split(qi0_p, kp, _seqs_per_qt, _ws_h)
                                                            m0, al0, l0, p0 = _sm_h1_bd4m(
                                                                se0, so0, state_vmem_ref[0, l0_p, :]
                                                            )
                                                            se1, so1 = _bd4_logits_split(qi1_p, kp, _seqs_per_qt, _ws_h)
                                                            vp = _load_bkv_bd4_kv(
                                                                bkv_vmem_ref, sl_sh, ro, _sw, kind="v",
                                                                page_size=page_size, interpret_mode=interpret_mode,
                                                            )
                                                            pv0 = _pv_h1_bd4m(p0, vp)
                                                            state_vmem_ref[0, l0_p, :] = m0
                                                            state_vmem_ref[1, l0_p, :] = state_vmem_ref[1, l0_p, :] * al0 + l0
                                                            state_vmem_ref[2, l0_p, :] = state_vmem_ref[2, l0_p, :] * al0 + (
                                                                pv0 * _v_sc_f32 if _use_v_sc else pv0
                                                            )
                                                            m1, al1, l1, p1 = _sm_h1_bd4m(
                                                                se1, so1, state_vmem_ref[0, l1_p, :]
                                                            )
                                                            pv1 = _pv_h1_bd4m(p1, vp)
                                                            state_vmem_ref[0, l1_p, :] = m1
                                                            state_vmem_ref[1, l1_p, :] = state_vmem_ref[1, l1_p, :] * al1 + l1
                                                            state_vmem_ref[2, l1_p, :] = state_vmem_ref[2, l1_p, :] * al1 + (
                                                                pv1 * _v_sc_f32 if _use_v_sc else pv1
                                                            )
                                                            return None

                                                        lax.fori_loop(0, _ns_b4, _s2_f, None)

                                                    @pl.when((size > s0_p) & (size <= s1_p))
                                                    def _p1_b4():
                                                        qi0_p = _load_bd4_qm(s0_p)

                                                        def _s1_f(si, _):
                                                            ro = si * _sw
                                                            kp = _load_bkv_bd4_kv(
                                                                bkv_vmem_ref, sl_sh, ro, _sw, kind="k",
                                                                page_size=page_size, interpret_mode=interpret_mode,
                                                            )
                                                            se0, so0 = _bd4_logits_split(qi0_p, kp, _seqs_per_qt, _ws_h)
                                                            m0, al0, l0, p0 = _sm_h1_bd4m(
                                                                se0, so0, state_vmem_ref[0, l0_p, :]
                                                            )
                                                            vp = _load_bkv_bd4_kv(
                                                                bkv_vmem_ref, sl_sh, ro, _sw, kind="v",
                                                                page_size=page_size, interpret_mode=interpret_mode,
                                                            )
                                                            pv0 = _pv_h1_bd4m(p0, vp)
                                                            state_vmem_ref[0, l0_p, :] = m0
                                                            state_vmem_ref[1, l0_p, :] = state_vmem_ref[1, l0_p, :] * al0 + l0
                                                            state_vmem_ref[2, l0_p, :] = state_vmem_ref[2, l0_p, :] * al0 + (
                                                                pv0 * _v_sc_f32 if _use_v_sc else pv0
                                                            )
                                                            return None

                                                        lax.fori_loop(0, _ns_b4, _s1_f, None)

                                    if _ft_b4m4:

                                        @pl.when(_ns_b4 > 0)
                                        def _do_b4m4():
                                            _run_b4m4_body()

                                    else:
                                        _run_b4m4_body()
                            else:
                              @pl.loop(0, n_full_sh)
                              def _bpb_bd4_multi(blk):
                                sl_sh = blk % num_slots

                                @pl.when(blk + ahead_sh < n_blocks_sh)
                                def _pf_b4m():
                                    _issue_sh(blk + ahead_sh)

                                wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)

                                @pl.loop(0, _n_qt // 2)
                                def _b4m_pair_lp(pi):
                                    s0_q = (2 * pi) * _seqs_per_qt
                                    s1_q = s0_q + _seqs_per_qt
                                    l0_m = pl.ds(pl.multiple_of((2 * pi) * _qt_out, _qt_out), _qt_out)
                                    l1_m = pl.ds(pl.multiple_of((2 * pi + 1) * _qt_out, _qt_out), _qt_out)

                                    @pl.when(size > s1_q)
                                    def _b4m_p2():
                                        qi0 = _load_bd4_qm(s0_q)
                                        qi1 = _load_bd4_qm(s1_q)
                                        st0 = (
                                            state_vmem_ref[0, l0_m, :],
                                            state_vmem_ref[1, l0_m, :],
                                            state_vmem_ref[2, l0_m, :],
                                            state_vmem_ref[0, l1_m, :],
                                            state_vmem_ref[1, l1_m, :],
                                            state_vmem_ref[2, l1_m, :],
                                        )

                                        def _step_b4m(ro, st):
                                            cm0, cl0, ca0, cm1, cl1, ca1 = st
                                            kp = _load_bkv_bd4_kv(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="k",
                                                page_size=page_size,
                                                interpret_mode=interpret_mode,
                                            )
                                            se0, so0 = _bd4_logits_split(qi0, kp, _seqs_per_qt, _ws_h)
                                            m0, al0, l0, p0 = _sm_h1_bd4m(se0, so0, cm0)
                                            se1, so1 = _bd4_logits_split(qi1, kp, _seqs_per_qt, _ws_h)
                                            vp = _load_bkv_bd4_kv(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="v",
                                                page_size=page_size,
                                                interpret_mode=interpret_mode,
                                            )
                                            pv0 = _pv_h1_bd4m(p0, vp)
                                            m1, al1, l1, p1 = _sm_h1_bd4m(se1, so1, cm1)
                                            pv1 = _pv_h1_bd4m(p1, vp)
                                            return (
                                                m0,
                                                cl0 * al0 + l0,
                                                ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                                m1,
                                                cl1 * al1 + l1,
                                                ca1 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1),
                                            )

                                        if (_sw <= 1024) or (max_num_tokens <= 128):
                                            cm0, cl0, ca0, cm1, cl1, ca1 = lax.fori_loop(
                                                0,
                                                _n_sub // 2,
                                                lambda gi, st: _step_b4m(
                                                    (2 * gi + 1) * _sw, _step_b4m((2 * gi) * _sw, st)
                                                ),
                                                st0,
                                            )
                                        else:
                                            cm0, cl0, ca0, cm1, cl1, ca1 = lax.fori_loop(
                                                0,
                                                _n_sub,
                                                lambda si, st: _step_b4m(si * _sw, st),
                                                st0,
                                            )
                                        state_vmem_ref[0, l0_m, :] = cm0
                                        state_vmem_ref[1, l0_m, :] = cl0
                                        state_vmem_ref[2, l0_m, :] = ca0
                                        state_vmem_ref[0, l1_m, :] = cm1
                                        state_vmem_ref[1, l1_m, :] = cl1
                                        state_vmem_ref[2, l1_m, :] = ca1

                                    @pl.when((size > s0_q) & (size <= s1_q))
                                    def _b4m_p1():
                                        qi0 = _load_bd4_qm(s0_q)
                                        st0 = (
                                            state_vmem_ref[0, l0_m, :],
                                            state_vmem_ref[1, l0_m, :],
                                            state_vmem_ref[2, l0_m, :],
                                        )

                                        def _s1_b4m(si, st):
                                            cm0, cl0, ca0 = st
                                            ro = si * _sw
                                            kp = _load_bkv_bd4_kv(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="k",
                                                page_size=page_size,
                                                interpret_mode=interpret_mode,
                                            )
                                            se0, so0 = _bd4_logits_split(qi0, kp, _seqs_per_qt, _ws_h)
                                            m0, al0, l0, p0 = _sm_h1_bd4m(se0, so0, cm0)
                                            vp = _load_bkv_bd4_kv(
                                                bkv_vmem_ref,
                                                sl_sh,
                                                ro,
                                                _sw,
                                                kind="v",
                                                page_size=page_size,
                                                interpret_mode=interpret_mode,
                                            )
                                            pv0 = _pv_h1_bd4m(p0, vp)
                                            return (
                                                m0,
                                                cl0 * al0 + l0,
                                                ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                            )

                                        cm0, cl0, ca0 = lax.fori_loop(0, _n_sub, _s1_b4m, st0)
                                        state_vmem_ref[0, l0_m, :] = cm0
                                        state_vmem_ref[1, l0_m, :] = cl0
                                        state_vmem_ref[2, l0_m, :] = ca0
                        else:
                            _hs = _seqs_per_qt // 2
                            _hh = _hs * q_head_rows
                            _ho = _hs * q_out_head_rows
                            _ws_h = _sw // 2
                            q_r0 = q_vmem_ref[pl.ds(first_row, _hs), :, :].reshape(_hh, 128)
                            q_r1 = q_vmem_ref[pl.ds(first_row + _hs, _hs), :, :].reshape(_hh, 128)
                            q_u0 = (
                                (q_r0.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                if _pre_qsc
                                else q_r0
                            )
                            q_u1 = (
                                (q_r1.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                if _pre_qsc
                                else q_r1
                            )
                            q_i0 = _to_bd4_q(q_u0)
                            q_i1 = _to_bd4_q(q_u1)
                            l0_h = pl.ds(0, _ho)
                            l1_h = pl.ds(_ho, _ho)

                            def _sm_h1_bd4(se, so, cm):
                                blk_m = _broadcast_minor_128(
                                    jnp.max(
                                        _fold128_op(jnp.maximum(se, so), jnp.maximum),
                                        axis=1,
                                        keepdims=True,
                                    )
                                )
                                m_s = jnp.maximum(cm, blk_m)
                                al_s = (
                                    jnp.exp2(cm - m_s)
                                    if _pre_qsc
                                    else jnp.exp2((cm - m_s) * _exp2_f32)
                                )
                                pe, le = _exp2_fold_col(
                                    se, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=False
                                )
                                po, lo = _exp2_fold_col(
                                    so, m_s, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=False
                                )
                                p_bd = (
                                    jnp.concatenate(
                                        [pe.reshape(_hs, 8, _ws_h), po.reshape(_hs, 8, _ws_h)],
                                        axis=1,
                                    )
                                    .reshape(_hs * 16, _ws_h)
                                    .astype(jnp.bfloat16)
                                )
                                return m_s, al_s, (le + lo), p_bd

                            def _pv_h1_bd4(p_bd, v_pair):
                                o_bd = jnp.matmul(
                                    p_bd, v_pair, preferred_element_type=jnp.float32
                                ).reshape(_hs, 2, 8, 128)
                                o_odd = _roll_lanes_fast(
                                    o_bd[:, 1].reshape(_ho, 128), 64, interpret_mode=interpret_mode
                                ).reshape(_hs, 8, 128)
                                return (o_bd[:, 0] + o_odd).reshape(_ho, 128)

                            def _step_h1_bd4(sl_sh, ro, st):
                                cm0, cl0, ca0, cm1, cl1, ca1 = st
                                k_pair = _load_bkv_bd4_kv(
                                    bkv_vmem_ref,
                                    sl_sh,
                                    ro,
                                    _sw,
                                    kind="k",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                se0, so0 = _bd4_logits_split(q_i0, k_pair, _hs, _ws_h)
                                se1, so1 = _bd4_logits_split(q_i1, k_pair, _hs, _ws_h)
                                m0, al0, l0, p0 = _sm_h1_bd4(se0, so0, cm0)
                                v_pair = _load_bkv_bd4_kv(
                                    bkv_vmem_ref,
                                    sl_sh,
                                    ro,
                                    _sw,
                                    kind="v",
                                    page_size=page_size,
                                    interpret_mode=interpret_mode,
                                )
                                pv0 = _pv_h1_bd4(p0, v_pair)
                                m1, al1, l1, p1 = _sm_h1_bd4(se1, so1, cm1)
                                pv1 = _pv_h1_bd4(p1, v_pair)
                                return (
                                    m0,
                                    cl0 * al0 + l0,
                                    ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                    m1,
                                    cl1 * al1 + l1,
                                    ca1 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1),
                                )

                            @pl.when(size > _hs)
                            def _do_h1_bd4_2h():
                                if max_num_tokens != 64:
                                    q_raw_f = q_vmem_ref[pl.ds(first_row, _seqs_per_qt), :, :].reshape(_qt_h, 128)
                                    q_use_f = (q_raw_f.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16) if _pre_qsc else q_raw_f
                                    q_in_f = _to_bd4_q(q_use_f)
                                    lanes_f = pl.ds(0, _qt_out)

                                    @pl.loop(0, n_full_sh)
                                    def _bpb_fb(blk):
                                        sl_sh = blk % num_slots

                                        @pl.when(blk + ahead_sh < n_blocks_sh)
                                        def _pf_fb():
                                            _issue_sh(blk + ahead_sh)

                                        wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                        cm_f = state_vmem_ref[0, lanes_f, :]
                                        cl_f = state_vmem_ref[1, lanes_f, :]
                                        ca_f = state_vmem_ref[2, lanes_f, :]
                                        for si in range(_n_sub):
                                            cm_f, cl_f, ca_f = _accum_blk(
                                                sl_sh, q_in_f, _seqs_per_qt, _sw, cm_f, cl_f, ca_f,
                                                row_off=si * _sw, cast_tree_bf16=False,
                                            )
                                        state_vmem_ref[0, lanes_f, :] = cm_f
                                        state_vmem_ref[1, lanes_f, :] = cl_f
                                        state_vmem_ref[2, lanes_f, :] = ca_f
                                else:
                                    @pl.loop(0, n_full_sh)
                                    def _bpb_2h(blk):
                                        sl_sh = blk % num_slots

                                        @pl.when(blk + ahead_sh < n_blocks_sh)
                                        def _pf_b2():
                                            _issue_sh(blk + ahead_sh)

                                        wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                        st0 = (
                                            state_vmem_ref[0, l0_h, :],
                                            state_vmem_ref[1, l0_h, :],
                                            state_vmem_ref[2, l0_h, :],
                                            state_vmem_ref[0, l1_h, :],
                                            state_vmem_ref[1, l1_h, :],
                                            state_vmem_ref[2, l1_h, :],
                                        )

                                        def _s2_bd4(gi, st):
                                            st = _step_h1_bd4(sl_sh, (2 * gi) * _sw, st)
                                            return _step_h1_bd4(sl_sh, (2 * gi + 1) * _sw, st)

                                        cm0, cl0, ca0, cm1, cl1, ca1 = lax.fori_loop(
                                            0, _n_sub // 2, _s2_bd4, st0
                                        )
                                        state_vmem_ref[0, l0_h, :] = cm0
                                        state_vmem_ref[1, l0_h, :] = cl0
                                        state_vmem_ref[2, l0_h, :] = ca0
                                        state_vmem_ref[0, l1_h, :] = cm1
                                        state_vmem_ref[1, l1_h, :] = cl1
                                        state_vmem_ref[2, l1_h, :] = ca1

                            @pl.when(size <= _hs)
                            def _do_h1_bd4_1h():
                                @pl.loop(0, n_full_sh)
                                def _bpb_1h(blk):
                                    sl_sh = blk % num_slots

                                    @pl.when(blk + ahead_sh < n_blocks_sh)
                                    def _pf_b1():
                                        _issue_sh(blk + ahead_sh)

                                    wait_fetch_pages(jnp.int32(max_ring_pages), sl_sh)
                                    st0 = (
                                        state_vmem_ref[0, l0_h, :],
                                        state_vmem_ref[1, l0_h, :],
                                        state_vmem_ref[2, l0_h, :],
                                    )

                                    def _s1_bd4(si, st):
                                        cm0, cl0, ca0 = st
                                        ro = si * _sw
                                        k_pair = _load_bkv_bd4_kv(
                                            bkv_vmem_ref,
                                            sl_sh,
                                            ro,
                                            _sw,
                                            kind="k",
                                            page_size=page_size,
                                            interpret_mode=interpret_mode,
                                        )
                                        se0, so0 = _bd4_logits_split(q_i0, k_pair, _hs, _ws_h)
                                        m0, al0, l0, p0 = _sm_h1_bd4(se0, so0, cm0)
                                        v_pair = _load_bkv_bd4_kv(
                                            bkv_vmem_ref,
                                            sl_sh,
                                            ro,
                                            _sw,
                                            kind="v",
                                            page_size=page_size,
                                            interpret_mode=interpret_mode,
                                        )
                                        pv0 = _pv_h1_bd4(p0, v_pair)
                                        return (
                                            m0,
                                            cl0 * al0 + l0,
                                            ca0 * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0),
                                        )

                                    if (_n_sub % 2) == 0 and _n_sub >= 2:
                                        # Wave-102 (dec-rpa-w102): Pipeline pairs of sub-chunks in BD4 BF16
                                        # 1-half partial path (-1.016ms PART24_B64, -0.844ms PART96_B256, 0-ULP).
                                        def _s1_bd4_pp(gi_u, st_u):
                                            cm, cl, ca = st_u
                                            ro0, ro1 = (2 * gi_u) * _sw, (2 * gi_u + 1) * _sw
                                            k0 = _load_bkv_bd4_kv(bkv_vmem_ref, sl_sh, ro0, _sw, kind="k", page_size=page_size, interpret_mode=interpret_mode)
                                            se0, so0 = _bd4_logits_split(q_i0, k0, _hs, _ws_h)
                                            m0, al0, l0, p0 = _sm_h1_bd4(se0, so0, cm)
                                            k1 = _load_bkv_bd4_kv(bkv_vmem_ref, sl_sh, ro1, _sw, kind="k", page_size=page_size, interpret_mode=interpret_mode)
                                            se1, so1 = _bd4_logits_split(q_i0, k1, _hs, _ws_h)
                                            v0 = _load_bkv_bd4_kv(bkv_vmem_ref, sl_sh, ro0, _sw, kind="v", page_size=page_size, interpret_mode=interpret_mode)
                                            pv0 = _pv_h1_bd4(p0, v0)
                                            m1, al1, l1, p1 = _sm_h1_bd4(se1, so1, m0)
                                            v1 = _load_bkv_bd4_kv(bkv_vmem_ref, sl_sh, ro1, _sw, kind="v", page_size=page_size, interpret_mode=interpret_mode)
                                            pv1 = _pv_h1_bd4(p1, v1)
                                            cl0 = cl * al0 + l0
                                            ca0 = ca * al0 + (pv0 * _v_sc_f32 if _use_v_sc else pv0)
                                            return m1, cl0 * al1 + l1, ca0 * al1 + (pv1 * _v_sc_f32 if _use_v_sc else pv1)

                                        if _n_sub == 2:
                                            cm0, cl0, ca0 = _s1_bd4_pp(0, st0)
                                        else:
                                            cm0, cl0, ca0 = lax.fori_loop(0, _n_sub // 2, _s1_bd4_pp, st0)
                                    else:
                                        cm0, cl0, ca0 = lax.fori_loop(0, _n_sub, _s1_bd4, st0)
                                    state_vmem_ref[0, l0_h, :] = cm0
                                    state_vmem_ref[1, l0_h, :] = cl0
                                    state_vmem_ref[2, l0_h, :] = ca0

                    _ft_h1_multi = bool(
                        _w119_sh_c16k_h1
                        and (_sw == 4 * page_size)
                        and (
                            (_h1_fast_d2_multi and (max_num_tokens >= 256) and (_n_qt == 4))
                            or (
                                _h1_fast_bd4_multi
                                and (
                                    (max_num_tokens in (256, 384))
                                    or (bool(_ENABLE_W139_BD4_WIN) and (max_num_tokens == 128))
                                )
                                and ((_n_qt % 4) == 0)
                            )
                        )
                    )

                    @pl.loop(
                        n_pages_sh // max_ring_pages if (_h1_fast_d2 or _h1_fast_bd4) else 0,
                        n_blocks_sh,
                    )
                    def _blk_sh(blk):
                        sl_sh = blk % num_slots
                        off_sh = blk * max_ring_pages
                        if _ft_h1_multi:
                            cnt_sh = jnp.minimum(n_pages_sh - off_sh, max_ring_pages)
                        else:

                            @pl.when(blk + ahead_sh < n_blocks_sh)
                            def _pf_sh():
                                _issue_sh(blk + ahead_sh)

                            cnt_sh = jnp.minimum(n_pages_sh - off_sh, max_ring_pages)
                            wait_fetch_pages(cnt_sh, sl_sh)
                        is_full_blk = cnt_sh == max_ring_pages

                        if not (_h1_fast_d2 or _h1_fast_bd4):

                            @pl.when(is_full_blk)
                            def _full_path():
                                def _run_h1_qt(qi):
                                    s_seq = qi * _seqs_per_qt
                                    q_raw = q_vmem_ref[
                                        pl.ds(first_row + s_seq, _seqs_per_qt), :, :
                                    ].reshape(_qt_h, 128)
                                    q_use = (
                                        (q_raw.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                        if _pre_qsc
                                        else q_raw
                                    )
                                    q_in = _to_bd4_q(q_use) if kv_pack_bd4 else q_use
                                    lanes_q = pl.ds(pl.multiple_of(qi * _qt_out, _qt_out), _qt_out)
                                    cur_m = state_vmem_ref[0, lanes_q, :]
                                    cur_l = state_vmem_ref[1, lanes_q, :]
                                    cur_a = state_vmem_ref[2, lanes_q, :]
                                    for si in range(_n_sub):
                                        cur_m, cur_l, cur_a = _accum_blk(
                                            sl_sh,
                                            q_in,
                                            _seqs_per_qt,
                                            _sw,
                                            cur_m,
                                            cur_l,
                                            cur_a,
                                            row_off=si * _sw,
                                            cast_tree_bf16=False,
                                        )
                                    state_vmem_ref[0, lanes_q, :] = cur_m
                                    state_vmem_ref[1, lanes_q, :] = cur_l
                                    state_vmem_ref[2, lanes_q, :] = cur_a

                                if group > 64 and _n_qt > 1:

                                    @pl.loop(0, _n_qt)
                                    def _h1_qt_lp(qi):
                                        _run_h1_qt(qi)

                                else:
                                    for qi in range(_n_qt):
                                        _run_h1_qt(qi)

                        @pl.when(~is_full_blk)
                        def _tail_path_compact():
                            def _accum_tail_chunk(p_off, width_tok: int):
                                if kv_pack_bd4:
                                    k_pg = _load_bkv_bd4_kv(
                                        bkv_vmem_ref, sl_sh, p_off, width_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode
                                    )
                                    v_pg = _load_bkv_bd4_kv(
                                        bkv_vmem_ref, sl_sh, p_off, width_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode
                                    )
                                else:
                                    k_pg = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, p_off, width_tok, kind="k", page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode
                                    )
                                    v_pg = _load_bkv_fp8_chunk(
                                        bkv_vmem_ref, sl_sh, p_off, width_tok, kind="v", page_size=page_size, kv_pack_dense2=kv_pack_dense2, interpret_mode=interpret_mode
                                    )

                                @pl.loop(0, _tail_n_qt)
                                def _tqlp(tqi):
                                    t_seq = tqi * _tail_seqs
                                    qt_raw = q_vmem_ref[pl.ds(first_row + t_seq, _tail_seqs), :, :].reshape(_tail_h, 128)
                                    qt_use = (
                                        (qt_raw.astype(jnp.float32) * _exp2_f32).astype(jnp.bfloat16)
                                        if _pre_qsc
                                        else qt_raw
                                    )
                                    tl = pl.ds(pl.multiple_of(tqi * _tail_out, _tail_out), _tail_out)
                                    cm = state_vmem_ref[0, tl, :]
                                    if kv_pack_bd4:
                                        q_bd = _to_bd4_q(qt_use)
                                        _ws_p = width_tok // 2
                                        se, so = _bd4_logits_split(q_bd, k_pg, _tail_seqs, _ws_p)
                                        blk_m = _broadcast_minor_128(
                                            jnp.max(
                                                _fold128_max_df(jnp.maximum(se, so))
                                                if bool(_ENABLE_W132_H1_DFMAX)
                                                else _fold128_op(jnp.maximum(se, so), jnp.maximum),
                                                axis=1,
                                                keepdims=True,
                                            )
                                        )
                                        ms = jnp.maximum(cm, blk_m)
                                        al = jnp.exp2(cm - ms) if _pre_qsc else jnp.exp2((cm - ms) * _exp2_f32)
                                        if bool(_ENABLE_W130_4QT_B128_TAIL_DF):
                                            p_bd, ls = _exp2_fold_col_bd4(
                                                se,
                                                so,
                                                ms,
                                                _exp2_f32,
                                                _tail_seqs,
                                                pre_scaled_q=_pre_qsc,
                                                cast_bf16=True,
                                                depth_first=True,
                                            )
                                        else:
                                            pe, le = _exp2_fold_col(se, ms, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=True)
                                            po, lo = _exp2_fold_col(so, ms, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=True)
                                            ls = le + lo
                                            p_bd = jnp.concatenate(
                                                [pe.reshape(_tail_seqs, 8, _ws_p), po.reshape(_tail_seqs, 8, _ws_p)],
                                                axis=1,
                                            ).reshape(_tail_seqs * 16, _ws_p)
                                        o_bd = jnp.matmul(p_bd, v_pg, preferred_element_type=jnp.float32).reshape(_tail_seqs, 2, 8, 128)
                                        o_odd = _roll_lanes_fast(
                                            o_bd[:, 1].reshape(_tail_out, 128), 64, interpret_mode=interpret_mode
                                        ).reshape(_tail_seqs, 8, 128)
                                        pvs = (o_bd[:, 0] + o_odd).reshape(_tail_out, 128)
                                    else:
                                        sm = jnp.matmul(qt_use, k_pg.T, preferred_element_type=jnp.float32)
                                        blk_m = _broadcast_minor_128(jnp.max(_fold128_max_df(sm) if bool(_ENABLE_W132_H1_DFMAX) else _fold128_op(sm, jnp.maximum), axis=1, keepdims=True))
                                        ms = jnp.maximum(cm, blk_m)
                                        al = jnp.exp2(cm - ms) if _pre_qsc else jnp.exp2((cm - ms) * _exp2_f32)
                                        pd, ls = _exp2_fold_col(sm, ms, _exp2_f32, pre_scaled_q=_pre_qsc, cast_bf16=True)
                                        pvs = jnp.matmul(pd, v_pg, preferred_element_type=jnp.float32)
                                    state_vmem_ref[0, tl, :] = ms
                                    state_vmem_ref[1, tl, :] = state_vmem_ref[1, tl, :] * al + ls
                                    state_vmem_ref[2, tl, :] = state_vmem_ref[2, tl, :] * al + (
                                        pvs * _v_sc_f32 if _use_v_sc else pvs
                                    )

                            if _ft_h1_multi:
                                pg_pos = (cnt_sh // jnp.int32(4)) * jnp.int32(4)
                            else:
                                pg_pos = jnp.int32(0)
                                if (
                                    max_ring_pages > 4
                                    and ((4 * page_size) % 128 == 0)
                                    and (not kv_pack_bd4 or ((4 * page_size) // 2) % 128 == 0)
                                ):
                                    _c4_tok = 4 * page_size

                                    def _c4_body(p0):
                                        _accum_tail_chunk(pl.multiple_of(p0 * page_size, page_size), _c4_tok)
                                        return p0 + jnp.int32(4)

                                    pg_pos = lax.while_loop(
                                        lambda p0: p0 + jnp.int32(4) <= cnt_sh,
                                        _c4_body,
                                        jnp.int32(0),
                                    )

                            @pl.loop(pg_pos, cnt_sh)
                            def _pg_lp(pg_i):
                                _accum_tail_chunk(pl.multiple_of(pg_i * page_size, page_size), page_size)

                    if _pre_qsc:
                        _inv_exp2_f32 = jnp.float32(1.0 / exp2_scale)
                        if group > 64 and _n_qt > 1:
                            @pl.loop(0, _n_qt)
                            def _scale_m1_lp(_qi0):
                                _l0 = pl.ds(pl.multiple_of(_qi0 * _qt_out, _qt_out), _qt_out)
                                state_vmem_ref[0, _l0, :] = state_vmem_ref[0, _l0, :] * _inv_exp2_f32
                        else:
                            for _qi0 in range(_n_qt):
                                _l0 = pl.ds(_qi0 * _qt_out, _qt_out)
                                state_vmem_ref[0, _l0, :] = state_vmem_ref[0, _l0, :] * _inv_exp2_f32
                    return
                active_h = size * q_head_rows
                _stream_q_512 = (
                    (cfg.shared_fp8_qkpv or cfg.shared_fp8_pv_only)
                    and ((not kv_pack_bd4) or group > 64)
                    and (group * q_head_rows >= 512)
                    and (512 % q_head_rows == 0)
                    and ((group * q_head_rows) % 512 == 0)
                )
                if _stream_q_512 and cfg.shared_fp8_qkpv:
                    _n_qt_sh = (group * q_head_rows) // 512
                    _seqs_per_qt_sh = 512 // q_head_rows
                    _st_qt_sh = _seqs_per_qt_sh * q_out_head_rows

                    def _run_stream_q_fp8_hoisted(q_in_vm, q_deq_vm):
                        @pl.loop(0, _n_qt_sh)
                        def _scale_m_in(qi):
                            q_t = q_vmem_ref[
                                pl.ds(first_row + qi * _seqs_per_qt_sh, _seqs_per_qt_sh), :, :
                            ].reshape(512, 128)
                            q_in_t, q_gain_t, q_deq_t = _quant_q_tile_fp8(q_t)
                            if kv_pack_bd4 and q_head_rows == 16:
                                q_gain_t = q_gain_t.reshape(
                                    _seqs_per_qt_sh, 2, 8, 128
                                )[:, 0].reshape(_st_qt_sh, 128)
                                q_deq_t = q_deq_t.reshape(
                                    _seqs_per_qt_sh, 2, 8, 128
                                )[:, 0].reshape(_st_qt_sh, 128)
                            q_in_vm[pl.ds(pl.multiple_of(qi * 512, 512), 512), :] = q_in_t
                            lt = pl.ds(pl.multiple_of(qi * _st_qt_sh, _st_qt_sh), _st_qt_sh)
                            q_deq_vm[lt, :] = (
                                (q_deq_t * jnp.float32(exp2_scale))
                                if _ENABLE_W122_LEAN_CORE
                                else q_deq_t
                            )
                            state_vmem_ref[0, lt, :] = state_vmem_ref[0, lt, :] * q_gain_t

                        consume(
                            None,
                            0,
                            first_base,
                            0,
                            eff_shared * page_size,
                            active_heads=active_h,
                            use_quest_smem=use_quest_sh,
                            q_vmem_row=first_row,
                            q_heads=group * q_head_rows,
                            q_in_vmem_ref=q_in_vm,
                            q_deq_vmem_ref=q_deq_vm,
                        )

                        @pl.loop(0, _n_qt_sh)
                        def _scale_m_out(qi):
                            lt = pl.ds(pl.multiple_of(qi * _st_qt_sh, _st_qt_sh), _st_qt_sh)
                            if _ENABLE_W122_LEAN_CORE:
                                q_t_o = q_vmem_ref[
                                    pl.ds(first_row + qi * _seqs_per_qt_sh, _seqs_per_qt_sh), :, :
                                ].reshape(512, 128)
                                q_dq_o = _q_deq_only_fp8(q_t_o)
                                if kv_pack_bd4 and q_head_rows == 16:
                                    q_dq_o = q_dq_o.reshape(_seqs_per_qt_sh, 2, 8, 128)[:, 0].reshape(
                                        _st_qt_sh, 128
                                    )
                                state_vmem_ref[0, lt, :] = state_vmem_ref[0, lt, :] * q_dq_o
                            else:
                                state_vmem_ref[0, lt, :] = (
                                    state_vmem_ref[0, lt, :] * q_deq_vm[lt, :]
                                )

                    pl.run_scoped(
                        _run_stream_q_fp8_hoisted,
                        pltpu.VMEM((group * q_head_rows, 128), jnp.float8_e4m3fn),
                        pltpu.VMEM((group * q_out_head_rows, 128), jnp.float32),
                    )
                elif _stream_q_512:
                    consume(
                        None,
                        0,
                        first_base,
                        0,
                        eff_shared * page_size,
                        active_heads=active_h,
                        use_quest_smem=use_quest_sh,
                        q_vmem_row=first_row,
                        q_heads=group * q_head_rows,
                    )
                elif cfg.shared_fp8_qkpv:
                    q = q_vmem_ref[pl.ds(first_row, group), :, :].reshape(group * q_head_rows, 128)
                    q_in, q_gain_128, q_deq_128 = _quant_q_tile_fp8(q)
                    if kv_pack_bd4 and q_head_rows == 16:
                        q_gain_st = q_gain_128.reshape(group, 2, 8, 128)[:, 0].reshape(
                            group * 8, 128
                        )
                        q_deq_st = q_deq_128.reshape(group, 2, 8, 128)[:, 0].reshape(
                            group * 8, 128
                        )
                    else:
                        q_gain_st = q_gain_128
                        q_deq_st = q_deq_128
                    q_exp2_sc = q_deq_st * jnp.float32(exp2_scale)
                    state_vmem_ref[0] = state_vmem_ref[0] * q_gain_st
                    consume(
                        q_in,
                        0,
                        first_base,
                        0,
                        eff_shared * page_size,
                        active_heads=active_h,
                        q_exp2_sc=q_exp2_sc,
                        use_quest_smem=use_quest_sh,
                    )
                    state_vmem_ref[0] = state_vmem_ref[0] * q_deq_st
                else:
                    q = q_vmem_ref[pl.ds(first_row, group), :, :].reshape(group * q_head_rows, 128)
                    consume(
                        q,
                        0,
                        first_base,
                        0,
                        eff_shared * page_size,
                        active_heads=active_h,
                        use_quest_smem=use_quest_sh,
                    )

            priv_grp, priv_blk_pg = _priv_group_plan(
                cfg,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                bkv_slot_pages=bkv_slot_pages,
            )
            if use_flat_priv and priv_grp > 1:
                _run_grouped_ring_attn(
                    grp_sz=priv_grp,
                    blk_pg=priv_blk_pg,
                    n_seqs=size,
                    base_seq=first,
                    base_q_row=first_row,
                    shared_pgs=shared,
                    eff_shared_pgs=eff_shared,
                    init_from_hoist=False,
                    meta_base_off=meta_base_sh,
                )
            elif use_flat_priv:
                written_cnt_smem_ref[1] = 0

                @pl.loop(0, size)
                def _build_priv_steps(i):
                    seq = first + i
                    q_r, act, kvl, _, rel_end, total_pgs, seq_pg_base = seq_info(seq)

                    @pl.when(~act)
                    def _():
                        o_vmem_ref[q_r] = jnp.zeros((q_out_head_rows, 128), jnp.bfloat16)

                    @pl.when(act)
                    def _():
                        priv_pgs = jnp.maximum(total_pgs - shared, 0)
                        priv_end = jnp.maximum(rel_end - shared * page_size, 0)

                        @pl.when(priv_pgs <= 0)
                        def _only_shared():
                            lanes = pl.ds(i * q_out_head_rows, q_out_head_rows)
                            o_vmem_ref[q_r] = finalize_out(
                                state_vmem_ref[1, lanes, :], state_vmem_ref[2, lanes, :]
                            )
                            sh_n_b = cdiv(shared, max_ring_pages)
                            sh_last_slot = jnp.maximum(sh_n_b - 1, 0) % num_slots
                            sh_last_loc = jnp.maximum(rel_end - 1, 0) % max_ring_rows
                            enqueue_kv_write(seq, q_r, act, kvl, sh_last_slot, sh_last_loc)

                        @pl.when(priv_pgs > 0)
                        def _emit_priv():
                            n_b = cdiv(priv_pgs, max_ring_pages)

                            @pl.loop(0, n_b)
                            def _push_p(b_i):
                                cur_idx = written_cnt_smem_ref[1]
                                written_cnt_smem_ref[1] = cur_idx + 1
                                off_m = meta_base_sh + 4 * cur_idx
                                cur_pg = jnp.minimum(
                                    priv_pgs - b_i * max_ring_pages, max_ring_pages
                                )
                                loc_end = jnp.clip(
                                    priv_end - b_i * max_ring_rows, 0, max_ring_rows
                                )
                                fl = jnp.where(
                                    b_i == 0, jnp.int32(1 << 16), jnp.int32(0)
                                ) | jnp.where(
                                    b_i + 1 == n_b, jnp.int32(1 << 17), jnp.int32(0)
                                )
                                written_cnt_smem_ref[off_m + 0] = (seq << 16) | q_r
                                written_cnt_smem_ref[off_m + 1] = (
                                    seq_pg_base + shared + b_i * max_ring_pages
                                )
                                written_cnt_smem_ref[off_m + 2] = cur_pg
                                written_cnt_smem_ref[off_m + 3] = loc_end | fl

                total_priv_steps = written_cnt_smem_ref[1]
                _use_flat_priv_pipe = bool(
                    _ENABLE_W150_FLAT_PRIV_PIPE
                    and (not kv_pack_bd4)
                    and (q_head_rows == q_out_head_rows)
                    and (cfg.sh_sub_chunk > 0)
                    and ((max_ring_rows % cfg.sh_sub_chunk) == 0)
                    and (max_ring_rows > cfg.sh_sub_chunk)
                    and cfg.fold_col
                    and cfg.fold_128
                )

                def _issue_priv_step(st_idx, slot):
                    om = meta_base_sh + 4 * st_idx
                    _pg_sl_p = (written_cnt_smem_ref[om + 0] >> 16) & 1 if _use_flat_priv_pipe else (st_idx & 1)
                    start_fetch_pages(
                        written_cnt_smem_ref[om + 1],
                        written_cnt_smem_ref[om + 2],
                        slot,
                        pg_slot=_pg_sl_p,
                    )
                    if pg_hbm_buf is not None:
                        nxt_st = st_idx + 1
                        if _use_flat_priv_pipe:
                            is_last_i = (written_cnt_smem_ref[om + 3] & jnp.int32(1 << 17)) != 0

                            @pl.when(is_last_i & (nxt_st < total_priv_steps))
                            def _pf_priv_pg():
                                nom = meta_base_sh + 4 * nxt_st
                                nxt_seq = written_cnt_smem_ref[nom + 0] >> 16
                                prefetch_fetch_pages(
                                    written_cnt_smem_ref[nom + 1],
                                    written_cnt_smem_ref[nom + 2],
                                    pg_slot=nxt_seq & 1,
                                )
                        else:

                            @pl.when(nxt_st < total_priv_steps)
                            def _pf_priv_pg():
                                nom = meta_base_sh + 4 * nxt_st
                                prefetch_fetch_pages(
                                    written_cnt_smem_ref[nom + 1],
                                    written_cnt_smem_ref[nom + 2],
                                    pg_slot=nxt_st & 1,
                                )

                if _ENABLE_SWA_LEAN_W121:
                    @pl.loop(0, jnp.minimum(total_priv_steps, ahead_sh))
                    def _init_priv_lp(si):
                        _issue_priv_step(si, si)
                else:
                    for st_init in range(ahead_sh):

                        @pl.when(st_init < total_priv_steps)
                        def _(si=st_init):
                            _issue_priv_step(si, si)

                if _use_flat_priv_pipe:
                    _priv_sub_w = cfg.sh_sub_chunk
                    _priv_n_sub = max_ring_rows // _priv_sub_w
                    _priv_fp8_pv = cfg.shared_fp8_qkpv or cfg.shared_fp8_pv_only
                    _priv_eff_sc = jnp.float32(exp2_scale)

                    def _priv_sm(s_sub, cm):
                        blk_m_s = _broadcast_minor_128(
                            jnp.max(_fold128_op(s_sub, jnp.maximum), axis=1, keepdims=True)
                        )
                        m_s = jnp.maximum(cm, blk_m_s)
                        alpha_s = jnp.exp2((cm - m_s) * _priv_eff_sc)
                        if _priv_fp8_pv:
                            ref_s = blk_m_s
                            beta_s = jnp.exp2((blk_m_s - m_s) * _priv_eff_sc)
                            l_sc_s = beta_s
                            pv_sc_s = beta_s * jnp.float32(v_scale_val / 448.0)
                        else:
                            ref_s = m_s
                            l_sc_s = jnp.float32(1.0)
                            pv_sc_s = jnp.float32(v_scale_val)
                        p_s, l_s = _exp2_fold_col(s_sub, ref_s, _priv_eff_sc)
                        if _priv_fp8_pv:
                            p_d_s = (p_s * jnp.float32(448.0)).astype(jnp.float8_e4m3fn)
                        elif cast_pv_bf16:
                            p_d_s = p_s.astype(jnp.bfloat16)
                        else:
                            p_d_s = p_s
                        return m_s, alpha_s, l_s, l_sc_s, pv_sc_s, p_d_s

                    def _exec_priv_pipe(st_i, carry_all):
                        m_c, l_c, a_c, q_c, sl, fut_sl = carry_all
                        fut_st = st_i + ahead_sh

                        @pl.when(fut_st < total_priv_steps)
                        def _pf_priv():
                            _issue_priv_step(fut_st, fut_sl)

                        om = meta_base_sh + 4 * st_i
                        packed_qr = written_cnt_smem_ref[om + 0]
                        q_r = packed_qr & jnp.int32(0xFFFF)
                        seq_id = packed_qr >> 16
                        cur_pg = written_cnt_smem_ref[om + 2]
                        packed_le = written_cnt_smem_ref[om + 3]
                        loc_end = packed_le & jnp.int32(0xFFFF)
                        is_first = (packed_le & jnp.int32(1 << 16)) != 0
                        is_last = (packed_le & jnp.int32(1 << 17)) != 0
                        head_off = (seq_id - first) * q_out_head_rows
                        lanes = pl.ds(head_off, q_out_head_rows)

                        wait_fetch_pages(cur_pg, sl)

                        def _load_first_p(_):
                            return (
                                state_vmem_ref[0, lanes, :],
                                state_vmem_ref[1, lanes, :],
                                state_vmem_ref[2, lanes, :],
                                q_vmem_ref[q_r],
                            )

                        m_c, l_c, a_c, q_c = lax.cond(
                            is_first, _load_first_p, lambda _: (m_c, l_c, a_c, q_c), None
                        )

                        def _full_priv_pipe(_):
                            k_p = _bkv_fp8_chunk(sl, 0, _priv_sub_w, kind="k", valid_tokens=None)
                            s_p = jnp.matmul(q_c, k_p.T, preferred_element_type=jnp.float32)
                            m_p, al_p, l_p, lsc_p, pvsc_p, pd_p = _priv_sm(s_p, m_c)
                            cl, ca = l_c, a_c
                            for si_p in range(1, _priv_n_sub):
                                k_n = _bkv_fp8_chunk(
                                    sl, si_p * _priv_sub_w, _priv_sub_w, kind="k", valid_tokens=None
                                )
                                s_n = jnp.matmul(q_c, k_n.T, preferred_element_type=jnp.float32)
                                v_p = _bkv_fp8_chunk(
                                    sl, (si_p - 1) * _priv_sub_w, _priv_sub_w, kind="v", valid_tokens=None
                                )
                                pv_p = jnp.matmul(pd_p, v_p, preferred_element_type=jnp.float32)
                                cl = cl * al_p + l_p * lsc_p
                                ca = ca * al_p + pv_p * pvsc_p
                                m_p, al_p, l_p, lsc_p, pvsc_p, pd_p = _priv_sm(s_n, m_p)
                            v_last = _bkv_fp8_chunk(
                                sl, (_priv_n_sub - 1) * _priv_sub_w, _priv_sub_w, kind="v", valid_tokens=None
                            )
                            pv_last = jnp.matmul(pd_p, v_last, preferred_element_type=jnp.float32)
                            return m_p, cl * al_p + l_p * lsc_p, ca * al_p + pv_last * pvsc_p

                        def _tail_priv_pipe(_):
                            state_vmem_ref[0, lanes, :] = m_c
                            state_vmem_ref[1, lanes, :] = l_c
                            state_vmem_ref[2, lanes, :] = a_c
                            _accum_tail_shared_or_priv(
                                q_c, head_off, sl, loc_end, tight_priv=True, n_pages=cur_pg
                            )
                            return (
                                state_vmem_ref[0, lanes, :],
                                state_vmem_ref[1, lanes, :],
                                state_vmem_ref[2, lanes, :],
                            )

                        m_n, l_n, a_n = lax.cond(
                            loc_end >= max_ring_rows, _full_priv_pipe, _tail_priv_pipe, None
                        )

                        @pl.when(is_last)
                        def _fin_priv():
                            o_vmem_ref[q_r] = finalize_out(l_n, a_n)
                            enqueue_kv_write(
                                seq_id,
                                q_r,
                                jnp.bool_(True),
                                kv_lens_ref[seq_id],
                                sl,
                                loc_end - 1,
                            )

                        if _is_pow2(num_slots):
                            nxt_sl = (sl + 1) & (num_slots - 1)
                            nxt_fsl = (fut_sl + 1) & (num_slots - 1)
                        else:
                            nxt_sl = jnp.where(sl == num_slots - 1, jnp.int32(0), sl + 1)
                            nxt_fsl = jnp.where(fut_sl == num_slots - 1, jnp.int32(0), fut_sl + 1)
                        return m_n, l_n, a_n, q_c, nxt_sl, nxt_fsl

                    _st_zp = jnp.zeros((q_out_head_rows, 128), jnp.float32)
                    _q_zp = jnp.zeros((q_head_rows, 128), jnp.bfloat16)
                    lax.fori_loop(
                        0,
                        total_priv_steps,
                        _exec_priv_pipe,
                        (_st_zp, _st_zp, _st_zp, _q_zp, jnp.int32(0), jnp.int32(ahead_sh % num_slots)),
                    )
                else:

                    def _exec_priv(st_i, slot, fut_slot):
                        fut_st = st_i + ahead_sh

                        @pl.when(fut_st < total_priv_steps)
                        def _pf_priv():
                            _issue_priv_step(fut_st, fut_slot)

                        om = meta_base_sh + 4 * st_i
                        packed_qr = written_cnt_smem_ref[om + 0]
                        q_r = packed_qr & jnp.int32(0xFFFF)
                        seq_id = packed_qr >> 16
                        cur_pg = written_cnt_smem_ref[om + 2]
                        packed_le = written_cnt_smem_ref[om + 3]
                        loc_end = packed_le & jnp.int32(0xFFFF)
                        is_last = (packed_le & jnp.int32(1 << 17)) != 0
                        head_off = (seq_id - first) * q_out_head_rows
                        lanes = pl.ds(head_off, q_out_head_rows)

                        wait_fetch_pages(cur_pg, slot)
                        q_bf16 = q_vmem_ref[q_r]

                        @pl.when(loc_end >= max_ring_rows)
                        def _full_priv_blk():
                            _accum_shared_or_priv(q_bf16, head_off, slot, False, loc_end)

                        @pl.when(loc_end < max_ring_rows)
                        def _tail_priv_blk():
                            _accum_tail_shared_or_priv(
                                q_bf16, head_off, slot, loc_end, tight_priv=True, n_pages=cur_pg
                            )

                        @pl.when(is_last)
                        def _fin_priv():
                            o_vmem_ref[q_r] = finalize_out(
                                state_vmem_ref[1, lanes, :], state_vmem_ref[2, lanes, :]
                            )
                            enqueue_kv_write(
                                seq_id,
                                q_r,
                                jnp.bool_(True),
                                kv_lens_ref[seq_id],
                                slot,
                                loc_end - 1,
                            )

                    _run_ring_slots(total_priv_steps, num_slots, ahead_sh, _exec_priv)
            else:
                if kv_pack_bd4 or kv_pack_dense2:
                    sh_n_b = cdiv(eff_shared, max_ring_pages)
                    sh_last_slot = jnp.maximum(sh_n_b - 1, 0) % num_slots

                    @pl.loop(0, size)
                    def _only_shared_pass(i):
                        seq = first + i
                        row, active, kv_len, _, end, total_pgs, _ = seq_info(seq)

                        @pl.when(active & (total_pgs <= shared))
                        def _():
                            lanes = pl.ds(i * q_out_head_rows, q_out_head_rows)
                            o_vmem_ref[row] = finalize_out(
                                state_vmem_ref[1, lanes, :], state_vmem_ref[2, lanes, :]
                            )
                            sh_last_loc = jnp.maximum(end - 1, 0) % max_ring_rows
                            enqueue_kv_write(seq, row, active, kv_len, sh_last_slot, sh_last_loc)

                        @pl.when(~active)
                        def _():
                            o_vmem_ref[row] = jnp.zeros((q_out_head_rows, 128), jnp.bfloat16)

                @pl.loop(0, size)
                def _private(i):
                    seq = first + i
                    row, active, kv_len, _, end, total_pgs, base = seq_info(seq)
                    run_priv = (
                        active & (total_pgs > shared)
                        if (kv_pack_bd4 or kv_pack_dense2)
                        else active
                    )

                    @pl.when(run_priv)
                    def _():
                        lanes = pl.ds(i * q_out_head_rows, q_out_head_rows)
                        last_slot, last_loc = consume(
                            q_vmem_ref[row], i * q_out_head_rows, base, shared, end
                        )
                        o_vmem_ref[row] = finalize_out(
                            state_vmem_ref[1, lanes, :], state_vmem_ref[2, lanes, :]
                        )
                        enqueue_kv_write(seq, row, active, kv_len, last_slot, last_loc)

                    if not (kv_pack_bd4 or kv_pack_dense2):
                        @pl.when(~active)
                        def _():
                            o_vmem_ref[row] = jnp.zeros((q_out_head_rows, 128), jnp.bfloat16)
    elif cfg.loop_kind == "ring4k" and can_rg_grp:
        _run_grouped_ring_attn(
            grp_sz=cfg.ring_group_size,
            blk_pg=max_ring_pages,
            n_seqs=n_active,
            base_seq=0,
            base_q_row=0,
            shared_pgs=0,
            init_from_hoist=True,
            meta_base_off=_eff_ful_meta_base,
        )
    elif cfg.loop_kind == "ring4k":
        meta_base = _eff_ful_meta_base
        _can_cache_4k = bool(_can_cache_ful_sched and (not has_quest))

        def _handle_4k_trivial(seq, q_r, act, kvl, total_pgs):
            @pl.when(act & (total_pgs <= 0))
            def _only_new_tok():
                enqueue_kv_write(seq, q_r, act, kvl)
                _, l0, a0 = init_new_token_state(q_vmem_ref[q_r], q_r)
                o_vmem_ref[q_r] = finalize_out(l0, a0)

            @pl.when(~act)
            def _():
                o_vmem_ref[q_r] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)

        def _build_4k_step_fn(seq, has_triv):
            q_r, act, kvl, _, rel_end, total_pgs, seq_pg_base = seq_info(seq)
            _handle_4k_trivial(seq, q_r, act, kvl, total_pgs)

            @pl.when(act & (total_pgs > 0))
            def _emit_blks():
                if has_quest:
                    @pl.when(total_pgs > cfg.quest_top_k)
                    def _run_q_s():
                        _quest_select_pages(seq_pg_base, total_pgs, q_r, 1, 1, seq * cfg.quest_top_k * q_sub_mult)
                    q_act = total_pgs > cfg.quest_top_k
                    eff_pgs = jnp.where(q_act, jnp.int32(cfg.quest_top_k), total_pgs)
                    eff_rel_end = jnp.where(
                        q_act,
                        (cfg.quest_top_k - 1) * page_size + ((jnp.maximum(rel_end, 1) - 1) % page_size + 1),
                        rel_end,
                    )
                else:
                    q_act = jnp.bool_(False)
                    eff_pgs = total_pgs
                    eff_rel_end = rel_end
                n_b = cdiv(eff_pgs, max_ring_pages)

                @pl.loop(0, n_b)
                def _push_b(b_i):
                    cur_idx = written_cnt_smem_ref[1]
                    written_cnt_smem_ref[1] = cur_idx + 1
                    off_m = meta_base + 4 * cur_idx
                    cur_pg = jnp.minimum(
                        eff_pgs - b_i * max_ring_pages, max_ring_pages
                    )
                    loc_end = jnp.clip(
                        eff_rel_end - b_i * max_ring_rows, 0, max_ring_rows
                    )
                    fl = jnp.where(b_i == 0, jnp.int32(1 << 16), jnp.int32(0)) | jnp.where(
                        b_i + 1 == n_b, jnp.int32(1 << 17), jnp.int32(0)
                    )
                    written_cnt_smem_ref[off_m + 0] = (seq << 16) | q_r
                    written_cnt_smem_ref[off_m + 1] = (
                        jnp.where(
                            q_act,
                            -(1 + quest_smem_base + (seq * cfg.quest_top_k + b_i * max_ring_pages) * q_sub_mult),
                            seq_pg_base + b_i * max_ring_pages,
                        )
                        if has_quest
                        else (seq_pg_base + b_i * max_ring_pages)
                    )
                    written_cnt_smem_ref[off_m + 2] = cur_pg
                    written_cnt_smem_ref[off_m + 3] = loc_end | fl

            return has_triv | (~act) | (total_pgs <= 0)

        if _can_cache_4k:
            def _reuse_4k_triv(_):
                @pl.when((ful_hoist_smem[1] & jnp.int32(4)) != 0)
                def _run_4k_triv_only():
                    @pl.loop(0, n_active)
                    def _triv_lp(seq):
                        q_r, act, kvl, _, _, total_pgs, _ = seq_info(seq)
                        _handle_4k_trivial(seq, q_r, act, kvl, total_pgs)

            def _build_4k_first(_):
                written_cnt_smem_ref[1] = 0
                has_triv = lax.fori_loop(0, n_active, _build_4k_step_fn, jnp.bool_(False))
                ful_hoist_smem[1] = jnp.int32(1) | jnp.where(
                    has_triv, jnp.int32(4), jnp.int32(0)
                )

            lax.cond(
                (ful_hoist_smem[1] & jnp.int32(1)) != 0,
                _reuse_4k_triv,
                _build_4k_first,
                None,
            )
        else:
            written_cnt_smem_ref[1] = 0
            lax.fori_loop(0, n_active, _build_4k_step_fn, jnp.bool_(False))

        total_4k_steps = written_cnt_smem_ref[1]
        ahead_4k = num_slots - 1

        def _issue_4k_step(st_idx, slot):
            om = meta_base + 4 * st_idx
            start_fetch_pages(
                written_cnt_smem_ref[om + 1],
                written_cnt_smem_ref[om + 2],
                slot,
                pg_slot=st_idx & 1,
            )
            if pg_hbm_buf is not None:
                nxt_st = st_idx + 1

                @pl.when(nxt_st < total_4k_steps)
                def _pf_4k_pg():
                    nom = meta_base + 4 * nxt_st
                    prefetch_fetch_pages(
                        written_cnt_smem_ref[nom + 1],
                        written_cnt_smem_ref[nom + 2],
                        pg_slot=nxt_st & 1,
                    )

        for st_init in range(ahead_4k):

            @pl.when(st_init < total_4k_steps)
            def _(si=st_init):
                _issue_4k_step(si, si)
        if use_hoist_kv:
            precompute_hoisted_new_kv()

        def _exec_ring4k(st_i, slot, fut_slot):
            fut_st = st_i + ahead_4k

            @pl.when(fut_st < total_4k_steps)
            def _pf_4k():
                _issue_4k_step(fut_st, fut_slot)

            om = meta_base + 4 * st_i
            packed_qr = written_cnt_smem_ref[om + 0]
            q_r = packed_qr & jnp.int32(0xFFFF)
            seq_id = packed_qr >> 16
            cur_pg = written_cnt_smem_ref[om + 2]
            packed_le = written_cnt_smem_ref[om + 3]
            loc_end = packed_le & jnp.int32(0xFFFF)
            is_first = (packed_le & jnp.int32(1 << 16)) != 0
            is_last = (packed_le & jnp.int32(1 << 17)) != 0

            wait_fetch_pages(cur_pg, slot)
            q_bf16 = q_vmem_ref[q_r]

            @pl.when(is_first)
            def _init_st():
                m0, l0, a0 = init_new_token_state(q_bf16, q_r)
                state_vmem_ref[0] = m0
                state_vmem_ref[1] = l0
                state_vmem_ref[2] = a0

            if probe != "nocompute":
                def _exec_ring4k_blk(tw_k: int, *, mask_bounds: bool):
                    tw_pg = tw_k // page_size
                    if mask_bounds:
                        sanitize_slot_v2(slot, 0, loc_end, cur_pg, tw_pg)
                    else:
                        written_cnt_smem_ref[2 + slot] = max_ring_pages
                    if kv_pack_bd4:
                        m_new, l_new, acc_new = _bd4_step_blk(
                            slot,
                            q_bf16,
                            0,
                            loc_end,
                            0,
                            tw_k,
                            (state_vmem_ref[0], state_vmem_ref[1], state_vmem_ref[2]),
                            mask_bounds=mask_bounds,
                        )
                        state_vmem_ref[0] = m_new
                        state_vmem_ref[1] = l_new
                        state_vmem_ref[2] = acc_new
                        return
                    k_blk = _bkv_fp8_chunk(slot, 0, tw_k, kind="k")
                    s_blk = jnp.matmul(
                        q_bf16, k_blk.T, preferred_element_type=jnp.float32
                    )
                    if mask_bounds:
                        k_col = _col_iota(0, tw_k, q_rows)
                        s_blk = jnp.where(k_col < loc_end, s_blk, _MASK_LOGIT)
                    m_prev = state_vmem_ref[0]
                    if cfg.fold_col:
                        m_new = jnp.maximum(
                            m_prev,
                            _broadcast_minor_128(
                                jnp.max(
                                    _fold128_op(s_blk, jnp.maximum),
                                    axis=1,
                                    keepdims=True,
                                )
                            ),
                        )
                        alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
                        p_blk, l_add = _exp2_fold_col(s_blk, m_new, exp2_scale)
                    elif cfg.fold_128:
                        m_new = jnp.maximum(
                            m_prev,
                            _broadcast_minor_128(
                                jnp.max(
                                    _fold128_op(s_blk, jnp.maximum),
                                    axis=1,
                                    keepdims=True,
                                )
                            ),
                        )
                        alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
                        p_blk = jnp.exp2((s_blk - m_new[:, :1]) * exp2_scale)
                        l_add = _fold128_op(p_blk, jnp.add)
                    else:
                        s_pgs = jnp.max(
                            s_blk.reshape(q_rows, tw_k // 128, 128), axis=1
                        )
                        m_new = jnp.maximum(
                            m_prev,
                            _broadcast_minor_128(jnp.max(s_pgs, axis=1, keepdims=True)),
                        )
                        alpha = jnp.exp2((m_prev - m_new) * exp2_scale)
                        p_blk = jnp.exp2(
                            (s_blk - _broadcast_minor_128_any(m_new, tw_k))
                            * exp2_scale
                        )
                        l_add = jnp.sum(
                            p_blk.reshape(q_rows, tw_k // 128, 128), axis=1
                        )
                    v_blk = _bkv_fp8_chunk(slot, 0, tw_k, kind="v")
                    p_dot = p_blk.astype(jnp.bfloat16) if cast_pv_bf16 else p_blk
                    pv = jnp.matmul(
                        p_dot, v_blk, preferred_element_type=jnp.float32
                    )
                    if v_scale is not None and v_scale_val != 1.0:
                        pv = pv * v_scale_val
                    state_vmem_ref[0] = m_new
                    state_vmem_ref[1] = state_vmem_ref[1] * alpha + l_add
                    state_vmem_ref[2] = state_vmem_ref[2] * alpha + pv

                @pl.when(loc_end == max_ring_rows)
                def _full_4k():
                    _exec_ring4k_blk(max_ring_rows, mask_bounds=False)

                ring_tiers = [
                    w
                    for w in (512, 1024, 2048, 4096)
                    if w < max_ring_rows and w >= page_size and (w % page_size) == 0
                ]
                prev_w = 0
                for tw in ring_tiers:
                    cond_t = (
                        (loc_end > prev_w) & (loc_end <= tw)
                        if prev_w > 0
                        else (loc_end <= tw)
                    )

                    @pl.when(cond_t)
                    def _tail_tier(w_k=tw):
                        _exec_ring4k_blk(w_k, mask_bounds=True)

                    prev_w = tw

                rem_cond = (
                    ((loc_end > prev_w) & (loc_end < max_ring_rows))
                    if prev_w > 0
                    else (loc_end < max_ring_rows)
                )

                @pl.when(rem_cond)
                def _tail_rem():
                    _exec_ring4k_blk(max_ring_rows, mask_bounds=True)

            @pl.when(is_last)
            def _fin_4k():
                o_vmem_ref[q_r] = finalize_out(state_vmem_ref[1], state_vmem_ref[2])
                enqueue_kv_write(
                    seq_id, q_r, jnp.bool_(True), kv_lens_ref[seq_id], slot, loc_end - 1
                )

        _run_ring_slots(total_4k_steps, num_slots, ahead_4k, _exec_ring4k)
    elif cfg.loop_kind == "swabatch" and one_block_per_seq and dq == 1:
        def _scan_swa_b(s_i, acc):
            mx_re, mn_pg, all_a = acc
            _, act_i, kvl_i, rf_i, re_i, npg_i, _ = seq_info(s_i)
            if duo_sink_tok > 0:
                _, _, _, _, npg_i = _duo_seq_layout(
                    kvl_i,
                    rf_i,
                    re_i,
                    npg_i,
                    act_i,
                    w_pg=max_ring_pages,
                    duo_sink_tokens=duo_sink_tok,
                    page_size=page_size,
                )
            return (
                jnp.where(act_i, jnp.maximum(mx_re, re_i), mx_re),
                jnp.where(act_i, jnp.minimum(mn_pg, npg_i), mn_pg),
                all_a & act_i,
            )

        eff_swabatch_thresh = _default_swabatch_thresh(
            max_ring_pages=max_ring_pages,
            page_size=page_size,
            max_num_seqs=max_num_seqs,
            interpret_mode=interpret_mode,
            swabatch_thresh=swabatch_thresh,
        )
        if prestarted_bkv_state is not None:
            if len(prestarted_bkv_state) != 3:
                raise ValueError("prestarted_bkv_state must be a 3-tuple for swabatch")
            max_re_b, min_pg_b, all_act_b = prestarted_bkv_state
            bkv_prestarted = not cfg.u4_flat
        else:
            _core_early_scan = bool(
                _ENABLE_SWA_LEAN_W121
                and (max_num_seqs >= 128)
                and can_grp_vec
                and (not cfg.u4_flat)
                and (duo_sink_tok == 0)
                and (probe != "dense_kv")
            )
            if _use_swa_hoist:
                max_re_b = swa_hoist_smem[0]
                _swa_pk1 = swa_hoist_smem[1]
                min_pg_b = jnp.minimum(_swa_pk1 & jnp.int32(0xFFFF), jnp.int32(max_ring_pages))
                all_act_b = (_swa_pk1 & jnp.int32(1 << 16)) != 0
            elif _core_early_scan:
                _core_gears = _swabatch_gears(
                    max_ring_pages=max_ring_pages,
                    page_size=page_size,
                    bypass_gears=False,
                    swabatch_thresh=eff_swabatch_thresh,
                )
                if not _core_gears:
                    max_re_b = jnp.int32(max_ring_pages * page_size)
                else:
                    max_re_b = _scan_swa_max_re_early(
                        n_active,
                        max_thresh=_core_gears[-1][0],
                        kv_lens_ref=kv_lens_ref,
                        cu_q_lens_ref=cu_q_lens_ref,
                        page_size=page_size,
                        eff_sw=eff_sw,
                    )
                min_pg_b, all_act_b = jnp.int32(0), jnp.bool_(False)
            else:
                max_re_b, min_pg_b, all_act_b = lax.fori_loop(
                    0, n_active, _scan_swa_b, (jnp.int32(0), jnp.int32(max_ring_pages), jnp.bool_(True))
                )
            bkv_prestarted = False
        hoist_done_pre_wpg = bkv_prestarted and use_hoist_kv
        if hoist_done_pre_wpg:
            precompute_hoisted_new_kv()

        def _run_swa_fixed_pages(w_pg: int):
            if (
                cfg.u4_flat
                and w_pg in (1, 2, 3, 4)
                and page_size >= 512
                and num_slots >= 4
                and not kv_pack_dense2
                and not kv_pack_bd4
                and probe is None
                and not cfg.fp8_dots
            ):
                n_ring = 4
                n_phys_pages = kv_cache_hbm_ref.shape[0]

                def _start_s(pg_base, sl: int, *, pg_slot=0):
                    pg_ref_u = page_indices_ref
                    n_pg_u = num_page_indices
                    pg_b_u = pg_base
                    if pg_hbm_buf is not None:
                        dst_u, off_u = _ensure_pg_window(pg_slot, None, pg_base, w_pg)
                        pg_ref_u = pg_hbm_buf.at[pl.ds(dst_u, pg_stride)]
                        n_pg_u = pg_stride
                        pg_b_u = pg_base - off_u
                    for p_i in range(w_pg):
                        pg_idx = jnp.clip(pg_b_u + p_i, 0, n_pg_u - 1)
                        pg = jnp.clip(pg_ref_u[pg_idx], 0, n_phys_pages - 1)
                        pltpu.make_async_copy(
                            kv_cache_hbm_ref.at[pl.ds(pg, 1)],
                            bkv_vmem_ref.at[sl, pl.ds(p_i, 1)],
                            bkv_sems.at[sl],
                        ).start()

                def _pf_u4_seq(seq_idx):
                    if pg_hbm_buf is None:
                        return

                    @pl.when(seq_idx < n_active)
                    def _pf_u4_next():
                        _, _, _, _, _, _, pg_base_n = seq_info(seq_idx)
                        _prefetch_pg_window(seq_idx & 1, pg_base_n, w_pg)

                def _wait_s(sl: int):
                    dst = bkv_vmem_ref.at[sl, pl.ds(0, w_pg)]
                    pltpu.make_async_copy(dst, dst, bkv_sems.at[sl]).wait()

                def _run_u4_in():
                    for s_init in range(n_ring):
                        _, _, _, _, _, _, pg_base_i = seq_info(jnp.int32(s_init))
                        _start_s(pg_base_i, s_init, pg_slot=s_init & 1)
                        _pf_u4_seq(jnp.int32(s_init + 1))
                    if use_hoist_kv and not hoist_done_pre_wpg:
                        precompute_hoisted_new_kv()

                    def _one_u4(seq, sl: int):
                        q_r, _, kvl, rf, re, _, _ = seq_info(seq)
                        _wait_s(sl)
                        if not skip_kv_write and probe != "nokvwrite":
                            if swa_compact_w_pg is not None:
                                fk_u4 = jnp.maximum(jnp.maximum(kvl - 1, 0) - (eff_sw - 1), 0)
                                seq_base = jnp.int32(seq) * jnp.int32(swa_compact_w_pg) - _pow2_div(fk_u4, page_size)
                            else:
                                seq_base = _pow2_cdiv(cu_kv_lens_ref[seq], page_size)
                            pos = kvl - 1
                            pg_off_u4 = seq_base + _pow2_div(pos, page_size)
                            if pg_hbm_buf is not None:
                                dst_u4, off_u4 = _ensure_pg_window(0, None, pg_off_u4, 1)
                                dst_pg = pg_hbm_buf[dst_u4 + jnp.clip(pg_off_u4 - off_u4, 0, pg_stride - 1)]
                            else:
                                dst_pg = page_indices_ref[jnp.minimum(pg_off_u4, num_page_indices - 1)]
                            pltpu.make_async_copy(
                                kv_merged_vmem_ref.at[pl.ds(q_r, 1)],
                                updated_kv_cache_hbm_ref.at[dst_pg, pl.ds(_pow2_mod(pos, page_size), 1)],
                                cache_write_sem.at[0],
                            ).start()
                            written_cnt_smem_ref[0] = written_cnt_smem_ref[0] + 1
                        if sliding_window is not None and w_pg > 1:
                            _sanitize_page_u32(sl, 0, rf, re)
                        _sanitize_page_u32(
                            sl,
                            w_pg - 1,
                            0 if w_pg > 1 else rf,
                            jnp.clip(re - (w_pg - 1) * page_size, 0, page_size),
                        )
                        o_vmem_ref[q_r] = compute_stream1p(
                            sl, q_vmem_ref[q_r], q_r, rf, re, w_pg, skip_sanitize=True
                        )

                    n_full_pf = (n_active - n_ring) // 4

                    @pl.when(n_full_pf > 0)
                    def _grp_loop():
                        @pl.loop(0, n_full_pf)
                        def _grp(g):
                            base_seq = 4 * g
                            for k in range(4):
                                seq = base_seq + k
                                _one_u4(seq, k)
                                _, _, _, _, _, _, pg_base_f = seq_info(seq + n_ring)
                                _start_s(pg_base_f, k, pg_slot=(seq + n_ring) & 1)
                                _pf_u4_seq(seq + n_ring + 1)

                    @pl.loop(n_full_pf * 4, n_active)
                    def _tail_u4(seq):
                        sl = seq % n_ring
                        _one_u4(seq, sl)
                        fut_seq = seq + n_ring

                        @pl.when(fut_seq < n_active)
                        def _pf_t():
                            _, _, _, _, _, _, pg_base_f = seq_info(fut_seq)
                            _start_s(pg_base_f, sl, pg_slot=fut_seq & 1)
                            _pf_u4_seq(fut_seq + 1)

                use_fast_u4 = all_act_b & (min_pg_b >= w_pg) & (n_active >= 4)

                @pl.when(use_fast_u4)
                def _fast_u4():
                    _run_u4_in()

                @pl.when(~use_fast_u4)
                def _fb_u4():
                    if not cfg.lazy_slot_zero:
                        @pl.when(min_pg_b < w_pg)
                        def _zero_fb():
                            for s_z in range(num_slots):
                                _zero_pages_u32(s_z, 0, w_pg)
                    def _issue_fb_seq(seq_idx, sl_idx):
                        _, _, _, _, _, n_pg, pg_base = seq_info(seq_idx)
                        start_fetch_pages(pg_base, n_pg, sl_idx, pg_slot=seq_idx & 1)
                        if pg_hbm_buf is not None:
                            @pl.when(seq_idx + 1 < n_active)
                            def _pf_fb_pg():
                                _, _, _, _, _, n_pg_n, pg_base_n = seq_info(seq_idx + 1)
                                prefetch_fetch_pages(pg_base_n, n_pg_n, pg_slot=(seq_idx + 1) & 1)

                    num_ahead_fb = num_slots - 1
                    for s_init in range(num_ahead_fb):
                        @pl.when(s_init < n_active)
                        def _(si=s_init):
                            _issue_fb_seq(si, si)
                    if use_hoist_kv and not hoist_done_pre_wpg:
                        precompute_hoisted_new_kv()

                    def _seq_fb(seq, slot, fut_slot):
                        fut_seq = seq + num_ahead_fb

                        @pl.when(fut_seq < n_active)
                        def _():
                            _issue_fb_seq(fut_seq, fut_slot)

                        q_r, act, kvl, rf, re, n_pg, _ = seq_info(seq)
                        wait_fetch_pages(n_pg, slot)
                        enqueue_kv_write(seq, q_r, act, kvl, slot, re - 1)

                        @pl.when(act)
                        def _():
                            o_vmem_ref[q_r] = compute_stream1p(
                                slot, q_vmem_ref[q_r], q_r, rf, re, w_pg
                            )

                        @pl.when(~act)
                        def _():
                            o_vmem_ref[q_r] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)

                    _run_ring_slots(n_active, num_slots, num_ahead_fb, _seq_fb)

                return
            def _run_swa_single():
                if not bkv_prestarted:
                    if probe != "nocompute" and not cfg.lazy_slot_zero:
                        @pl.when(min_pg_b < w_pg)
                        def _zero_active_prefix():
                            for s_z in range(num_slots):
                                _zero_pages_u32(s_z, 0, w_pg)

                num_ahead_b = num_slots - 1
                if not bkv_prestarted:
                    for s_init in range(num_ahead_b):

                        @pl.when(s_init < n_active)
                        def _(si=s_init):
                            if duo_sink_tok > 0:
                                _start_fetch_duo_pages(
                                    si,
                                    si,
                                    w_pg=w_pg,
                                    duo_sink_tokens=duo_sink_tok,
                                    page_size=page_size,
                                    sliding_window=eff_sw,
                                    kv_cache_hbm_ref=kv_cache_hbm_ref,
                                    bkv_vmem_ref=bkv_vmem_ref,
                                    bkv_sems=bkv_sems,
                                    kv_lens_ref=kv_lens_ref,
                                    page_indices_ref=page_indices_ref,
                                    cu_q_lens_ref=cu_q_lens_ref,
                                    cu_kv_lens_ref=cu_kv_lens_ref,
                                    num_page_indices=num_page_indices,
                                    probe=probe,
                                )
                            else:
                                _, _, _, _, _, n_pg, pg_base = seq_info(si)
                                start_fetch_pages(pg_base, n_pg, si, pg_slot=si & 1)
                                if pg_hbm_buf is not None:
                                    @pl.when(si + 1 < n_active)
                                    def _pf_swa_s_init():
                                        _, _, _, _, _, n_pg_n, pg_base_n = seq_info(si + 1)
                                        prefetch_fetch_pages(pg_base_n, n_pg_n, pg_slot=(si + 1) & 1)
                if use_hoist_kv and not hoist_done_pre_wpg:
                    precompute_hoisted_new_kv()

                def _seq_step_b(seq, slot, fut_slot):
                    fut_seq = seq + num_ahead_b

                    @pl.when(fut_seq < n_active)
                    def _():
                        if duo_sink_tok > 0:
                            _start_fetch_duo_pages(
                                fut_seq,
                                fut_slot,
                                w_pg=w_pg,
                                duo_sink_tokens=duo_sink_tok,
                                page_size=page_size,
                                sliding_window=eff_sw,
                                kv_cache_hbm_ref=kv_cache_hbm_ref,
                                bkv_vmem_ref=bkv_vmem_ref,
                                bkv_sems=bkv_sems,
                                kv_lens_ref=kv_lens_ref,
                                page_indices_ref=page_indices_ref,
                                cu_q_lens_ref=cu_q_lens_ref,
                                cu_kv_lens_ref=cu_kv_lens_ref,
                                num_page_indices=num_page_indices,
                                probe=probe,
                            )
                        else:
                            _, _, _, _, _, n_pg_f, pg_base_f = seq_info(fut_seq)
                            start_fetch_pages(pg_base_f, n_pg_f, fut_slot, pg_slot=fut_seq & 1)
                            if pg_hbm_buf is not None:
                                @pl.when(fut_seq + 1 < n_active)
                                def _pf_swa_s():
                                    _, _, _, _, _, n_pg_n, pg_base_n = seq_info(fut_seq + 1)
                                    prefetch_fetch_pages(pg_base_n, n_pg_n, pg_slot=(fut_seq + 1) & 1)

                    q_r, act, kvl, rf, re, n_pg, _ = seq_info(seq)
                    if duo_sink_tok > 0:
                        sk_lim, rf, re, use_split, n_pg = _duo_seq_layout(
                            kvl,
                            rf,
                            re,
                            n_pg,
                            act,
                            w_pg=w_pg,
                            duo_sink_tokens=duo_sink_tok,
                            page_size=page_size,
                        )
                    else:
                        sk_lim, use_split = None, None
                    wait_fetch_pages(n_pg, slot)
                    enqueue_kv_write(seq, q_r, act, kvl, slot, re - 1)

                    @pl.when(act)
                    def _():
                        o_vmem_ref[q_r] = compute_stream1p(
                            slot,
                            q_vmem_ref[q_r],
                            q_r,
                            rf,
                            re,
                            w_pg,
                            duo_use_split=use_split,
                            duo_sk_lim=sk_lim,
                        )

                    @pl.when(~act)
                    def _():
                        o_vmem_ref[q_r] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)

                _run_ring_slots(n_active, num_slots, num_ahead_b, _seq_step_b)

            def _run_swa_grp_vec():
                grp_sz = cfg.swabatch_group_size
                n_grp = (n_active + grp_sz - 1) // grp_sz
                w_tok = w_pg * page_size
                ahead_g = num_slots - 1

                def _swa_grp_window(g_v):
                    _, _, _, _, _, _, pb0_s = seq_info(grp_sz * g_v)
                    mx_end_s = pb0_s + 1
                    for sub in range(grp_sz):
                        seq_sub = grp_sz * g_v + sub
                        _, act_sub, _, _, _, npg_sub, pb_sub = seq_info(seq_sub)
                        mx_end_s = jnp.maximum(
                            mx_end_s,
                            pb_sub + jnp.where((seq_sub < n_active) & act_sub, npg_sub, jnp.int32(0)),
                        )
                    return pb0_s, jnp.clip(mx_end_s - pb0_s, 1, pg_stride)

                def _issue_swa_grp(g_idx, sl):
                    pg_ref_swa = page_indices_ref
                    n_pg_swa = num_page_indices
                    pg_off_swa = 0
                    pg_slot_off_swa = 0
                    if pg_hbm_buf is not None:
                        pb0_s, span_s = _swa_grp_window(g_idx)
                        dst_s, pg_off_swa = _ensure_pg_window(g_idx & 1, g_idx, pb0_s, span_s)
                        pg_ref_swa = pg_hbm_buf
                        n_pg_swa = pg_stride
                        pg_slot_off_swa = dst_s
                    _start_swabatch_group_dmas(
                        g_idx,
                        sl,
                        w_pg,
                        group_sz=grp_sz,
                        n_active=n_active,
                        kv_cache_hbm_ref=kv_cache_hbm_ref,
                        bkv_vmem_ref=bkv_vmem_ref,
                        bkv_sems=bkv_sems,
                        kv_lens_ref=kv_lens_ref,
                        page_indices_ref=pg_ref_swa,
                        cu_q_lens_ref=cu_q_lens_ref,
                        cu_kv_lens_ref=cu_kv_lens_ref,
                        num_page_indices=n_pg_swa,
                        page_size=page_size,
                        sliding_window=eff_sw,
                        duo_sink_tokens=duo_sink_tok,
                        alt_source=alt_source,
                        pg_off_base=pg_off_swa,
                        pg_slot_off=pg_slot_off_swa,
                        swa_compact_w_pg=swa_compact_w_pg,
                        swa_hoist_smem=swa_hoist_smem,
                    )
                    if pg_hbm_buf is not None:
                        nxt_g = g_idx + 1

                        @pl.when(nxt_g < n_grp)
                        def _pf_swa_pg():
                            pb0_n, span_n = _swa_grp_window(nxt_g)
                            _prefetch_pg_window(nxt_g & 1, pb0_n, span_n)

                if not bkv_prestarted:
                    if _ENABLE_SWA_LEAN_W121:
                        @pl.loop(0, jnp.minimum(n_grp, ahead_g))
                        def _swa_init_lp(gi):
                            _issue_swa_grp(gi, gi)
                    else:
                        for g_init in range(ahead_g):
                            @pl.when(g_init < n_grp)
                            def _(gi=g_init):
                                _issue_swa_grp(gi, gi)
                if not hoist_done_pre_wpg:
                    precompute_hoisted_new_kv()

                col_sub = lax.broadcasted_iota(jnp.int32, (q_out_rows, w_tok), 1)
                _sw_col_e_bd4 = _bd4_c_even_iota(0, w_tok // 2, q_out_rows) if kv_pack_bd4 else None
                _sw_col_o_bd4 = (_sw_col_e_bd4 + 1) if kv_pack_bd4 else None
                z_out_grp = jnp.zeros((grp_sz * q_out_rows, 128), jnp.bfloat16)
                fast_u32_san = (not interpret_mode) and (phys_page_rows > 128)
                fast_bd4_san = (not interpret_mode) and kv_pack_bd4 and (phys_page_rows == 128)
                if fast_u32_san:
                    iota_128 = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
                    e_base_hoist = 2 * iota_128
                    o_base_hoist = e_base_hoist + 1
                    z_128 = jnp.zeros((128, 128), jnp.uint32)
                    flat_u32 = bkv_vmem_ref.bitcast(jnp.uint32).reshape(
                        num_slots * bkv_slot_pages * phys_page_rows, 128
                    )
                    n_san_subs = phys_page_rows // 128

                    def _san_grp_pg(sl, pg_idx_sl, lo, hi):
                        br = (sl * bkv_slot_pages + pg_idx_sl) * phys_page_rows
                        if kv_pack_dense2:
                            for si_sub in range(n_san_subs):
                                ro = si_sub * 128
                                tok_off = 2 * ro
                                so = pl.multiple_of(br + ro, 128)
                                blk = flat_u32[pl.ds(so, 128)]
                                lo_loc = lo - tok_off
                                hi_loc = hi - tok_off
                                e_m = jnp.where(
                                    (e_base_hoist >= lo_loc) & (e_base_hoist < hi_loc),
                                    jnp.uint32(0x0000FFFF),
                                    jnp.uint32(0),
                                )
                                o_m = jnp.where(
                                    (o_base_hoist >= lo_loc) & (o_base_hoist < hi_loc),
                                    jnp.uint32(0xFFFF0000),
                                    jnp.uint32(0),
                                )
                                flat_u32[pl.ds(so, 128)] = blk & (e_m | o_m)
                            return
                        for si_sub in range(n_san_subs):
                            ro = si_sub * 128
                            so = pl.multiple_of(br + ro, 128)
                            blk = flat_u32[pl.ds(so, 128)]
                            cond = (iota_128 >= (lo - ro)) & (iota_128 < (hi - ro))
                            flat_u32[pl.ds(so, 128)] = jnp.where(cond, blk, z_128)

                    def _zero_grp_pg(sl, pg_idx_sl):
                        br = (sl * bkv_slot_pages + pg_idx_sl) * phys_page_rows
                        for si_sub in range(n_san_subs):
                            flat_u32[pl.ds(pl.multiple_of(br + si_sub * 128, 128), 128)] = z_128
                elif fast_bd4_san:
                    _r_bd4_san = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
                    _loh_bd4_san = lax.broadcasted_iota(jnp.int32, (128, 128), 1) < 64
                    _t0_bd4_san = 4 * _r_bd4_san + jnp.where(_loh_bd4_san, 0, 1)
                    _t1_bd4_san = 4 * _r_bd4_san + jnp.where(_loh_bd4_san, 2, 3)
                    _u32_bd4_san_ref = bkv_vmem_ref.bitcast(jnp.uint32).reshape(
                        num_slots, bkv_slot_pages, 128, 128
                    )
                    _z_128_bd4 = jnp.zeros((128, 128), jnp.uint32)

                    def _san_grp_pg(sl, pg_idx_sl, lo, hi):
                        blk = _u32_bd4_san_ref[sl, pg_idx_sl]
                        m0 = jnp.where(
                            (_t0_bd4_san >= lo) & (_t0_bd4_san < hi),
                            jnp.uint32(0x0000FFFF),
                            jnp.uint32(0),
                        )
                        m1 = jnp.where(
                            (_t1_bd4_san >= lo) & (_t1_bd4_san < hi),
                            jnp.uint32(0xFFFF0000),
                            jnp.uint32(0),
                        )
                        _u32_bd4_san_ref[sl, pg_idx_sl] = blk & (m0 | m1)

                    def _zero_grp_pg(sl, pg_idx_sl):
                        _u32_bd4_san_ref[sl, pg_idx_sl] = _z_128_bd4
                else:
                    def _san_grp_pg(sl, pg_idx_sl, lo, hi):
                        _sanitize_page_u32(sl, pg_idx_sl, lo, hi)

                    def _zero_grp_pg(sl, pg_idx_sl):
                        _zero_pages_u32(sl, pg_idx_sl, pg_idx_sl + 1)

                def _grp_body_impl(g_i, wr_cnt, sl, fut_sl):
                    fut_g = g_i + ahead_g
                    @pl.when(fut_g < n_grp)
                    def _pf_grp():
                        _issue_swa_grp(fut_g, fut_sl)

                    dst = bkv_vmem_ref.at[sl, pl.ds(0, grp_sz * w_pg)]
                    pltpu.make_async_copy(dst, dst, bkv_sems.at[sl]).wait()

                    rf_list, re_list, sk_list, act_list = [], [], [], []
                    duo_spg_c = cdiv(duo_sink_tok, page_size) if duo_sink_tok > 0 else 0
                    _grp_lean_meta = bool(
                        _ENABLE_SWA_LEAN_W121
                        and (max_num_seqs >= 128)
                        and skip_kv_write
                        and cfg.lazy_slot_zero
                        and (duo_sink_tok == 0)
                        and (probe != "dense_kv")
                    )
                    if (
                        _use_swa_hoist
                        and skip_kv_write
                        and cfg.lazy_slot_zero
                        and (duo_sink_tok == 0)
                        and (probe != "dense_kv")
                    ):
                        _grp_lean_meta = True
                        base_seq_g = grp_sz * g_i
                        for sub in range(grp_sz):
                            seq = base_seq_g + sub
                            _, act, _, rf_raw, re_raw, _, _ = _unpack_swa_hoist_seq(
                                swa_hoist_smem, seq, n_active
                            )
                            rf_list.append(rf_raw)
                            re_list.append(re_raw)
                            act_list.append(act)
                    elif _grp_lean_meta:
                        base_seq_g = grp_sz * g_i
                        q_prev_g = cu_q_lens_ref[base_seq_g]
                        for sub in range(grp_sz):
                            seq = base_seq_g + sub
                            q_next_g = cu_q_lens_ref[seq + 1]
                            kvl = kv_lens_ref[seq]
                            act = (seq < n_active) & ((q_next_g - q_prev_g) > 0) & (kvl > 0)
                            q_prev_g = q_next_g
                            _, rf_raw, re_raw = _swa_seq_window_bounds(
                                kvl, page_size=page_size, eff_sw=eff_sw
                            )
                            rf_list.append(jnp.where(act, rf_raw, jnp.int32(0)))
                            re_list.append(jnp.where(act, re_raw, jnp.int32(0)))
                            act_list.append(act)
                    for sub in (() if _grp_lean_meta else range(grp_sz)):
                        seq = grp_sz * g_i + sub
                        q_r, act_raw, kvl, rf, re_raw, npg_raw, _ = seq_info(seq)
                        act = (seq < n_active) & act_raw
                        if duo_sink_tok > 0:
                            sk_lim, rf_seq, re, use_split, npg = _duo_seq_layout(
                                kvl,
                                rf,
                                re_raw,
                                npg_raw,
                                act,
                                w_pg=w_pg,
                                duo_sink_tokens=duo_sink_tok,
                                page_size=page_size,
                            )
                            sk_list.append(sk_lim)
                        else:
                            re = jnp.where(act, re_raw, jnp.int32(0))
                            npg = jnp.where(act, npg_raw, jnp.int32(0))
                            rf_seq = jnp.where(act, rf, jnp.int32(0))
                            use_split = None
                        rf_list.append(rf_seq)
                        re_list.append(re)
                        act_list.append(act)
                        pg_base_sl = sub * w_pg
                        if not skip_kv_write and probe != "nokvwrite":
                            if kv_pack_bd4 or kv_pack_dense2:
                                enqueue_kv_write(
                                    seq,
                                    q_r,
                                    act,
                                    kvl,
                                    sl,
                                    re - 1,
                                    slot_pg_off=pg_base_sl,
                                )
                            else:
                                wr_cnt = wr_cnt + jnp.where(act, jnp.int32(1), jnp.int32(0))

                                @pl.when(act)
                                def _(s=seq, qr=q_r, kv=kvl):
                                    if swa_compact_w_pg is not None:
                                        fk_sw = jnp.maximum(jnp.maximum(kv - 1, 0) - (eff_sw - 1), 0)
                                        sb = jnp.int32(s) * jnp.int32(swa_compact_w_pg) - _pow2_div(fk_sw, page_size)
                                    else:
                                        sb = _pow2_cdiv(cu_kv_lens_ref[s], page_size)
                                    pos = kv - 1
                                    pg_off_sw = sb + _pow2_div(pos, page_size)
                                    if pg_hbm_buf is not None:
                                        dst_sw, off_sw = _ensure_pg_window(0, None, pg_off_sw, 1)
                                        dp = pg_hbm_buf[dst_sw + jnp.clip(pg_off_sw - off_sw, 0, pg_stride - 1)]
                                    else:
                                        dp = page_indices_ref[jnp.minimum(pg_off_sw, num_page_indices - 1)]
                                    pltpu.make_async_copy(
                                        kv_merged_vmem_ref.at[pl.ds(qr, 1)],
                                        updated_kv_cache_hbm_ref.at[dp, pl.ds(_pow2_mod(pos, page_size), 1)],
                                        cache_write_sem.at[0],
                                    ).start()

                        if not cfg.lazy_slot_zero:
                            if duo_sink_tok > 0:
                                for p_i in range(w_pg):
                                    lo_p, hi_p = _duo_san_bounds(
                                        p_i,
                                        use_split,
                                        rf_seq,
                                        re,
                                        duo_spg=duo_spg_c,
                                        duo_sink_tokens=duo_sink_tok,
                                        page_size=page_size,
                                    )
                                    _san_grp_pg(sl, pg_base_sl + p_i, lo_p, hi_p)
                            elif (fast_u32_san and not kv_pack_dense2) or fast_bd4_san:
                                for p_i in range(w_pg):
                                    lo_p = rf_seq if p_i == 0 else jnp.int32(0)
                                    hi_p = jnp.clip(re - p_i * page_size, 0, page_size)
                                    _san_grp_pg(sl, pg_base_sl + p_i, lo_p, hi_p)
                            else:
                                @pl.when((rf_seq > 0) | (re < page_size))
                                def _sp0(rfs=rf_seq, re_v=re, pbs=pg_base_sl):
                                    _san_grp_pg(sl, pbs, rfs, re_v)

                                if w_pg == 2:
                                    @pl.when(re < w_tok)
                                    def _sp1(re_v=re, pbs=pg_base_sl):
                                        _san_grp_pg(sl, pbs + 1, 0, jnp.clip(re_v - page_size, 0, page_size))
                                elif w_pg > 2:
                                    @pl.when(re < w_tok)
                                    def _stail(np=npg, re_v=re, pbs=pg_base_sl):
                                        last_p = jnp.clip(np - 1, 0, w_pg - 1)
                                        @pl.when((last_p > 0) & (re_v < (last_p + 1) * page_size))
                                        def _slp():
                                            _san_grp_pg(
                                                sl, pbs + last_p, 0, jnp.clip(re_v - last_p * page_size, 0, page_size)
                                            )
                                        for p_i in range(1, w_pg):
                                            @pl.when(p_i >= np)
                                            def _zpi(pi_=p_i):
                                                _zero_grp_pg(sl, pbs + pi_)

                    q_g = q_vmem_ref[pl.ds(grp_sz * g_i, grp_sz)]
                    s_new_g = init_sv_vmem_ref[0, pl.ds(grp_sz * g_i, grp_sz)].reshape(grp_sz * q_out_rows, 128)
                    acc0_g = init_sv_vmem_ref[1, pl.ds(grp_sz * g_i, grp_sz)].reshape(grp_sz * q_out_rows, 128)
                    def _finish_grp_out(pv_g, l_flat, m_flat):
                        if v_scale is not None and v_scale_val != 1.0:
                            pv_g = pv_g * v_scale_val
                        p_new = jnp.exp2((s_new_g - m_flat) * exp2_scale)
                        acc_g = pv_g + p_new * acc0_g
                        lt_g = (
                            _broadcast_minor_128(jnp.sum(l_flat, axis=1, keepdims=True))
                            + p_new
                        )
                        out_2d = (
                            (acc_g / lt_g).astype(jnp.bfloat16)
                            if interpret_mode
                            else (acc_g * pltpu.reciprocal(lt_g, approx=True)).astype(
                                jnp.bfloat16
                            )
                        )
                        act_2d_g = jnp.concatenate(
                            [jnp.broadcast_to(a, (q_out_rows, 128)) for a in act_list],
                            axis=0,
                        )
                        o_vmem_ref[pl.ds(grp_sz * g_i, grp_sz)] = jnp.where(
                            act_2d_g,
                            out_2d,
                            z_out_grp,
                        ).reshape(grp_sz, q_out_rows, 128)

                    if kv_pack_bd4:
                        n_u32 = w_tok // 4
                        half_w = w_tok // 2
                        col_sub_e = _sw_col_e_bd4
                        col_sub_o = _sw_col_o_bd4

                        def _mask_bd4_sub(se_s, so_s, sub):
                            if duo_sink_tok > 0:
                                se_s = jnp.where(
                                    (col_sub_e < sk_list[sub]) | ((col_sub_e >= rf_list[sub]) & (col_sub_e < re_list[sub])),
                                    se_s,
                                    _MASK_LOGIT,
                                )
                                so_s = jnp.where(
                                    (col_sub_o < sk_list[sub]) | ((col_sub_o >= rf_list[sub]) & (col_sub_o < re_list[sub])),
                                    so_s,
                                    _MASK_LOGIT,
                                )
                            elif sliding_window is not None:
                                if _ENABLE_W122_LEAN_CORE and (w_pg >= 2):
                                    p0_w = page_size // 4
                                    rf_v, re_v = rf_list[sub], re_list[sub]
                                    se_s = _mask_swa_pg0_split(se_s, col_sub_e, rf_v, re_v, p0_w, n_u32=n_u32)
                                    so_s = _mask_swa_pg0_split(so_s, col_sub_o, rf_v, re_v, p0_w, n_u32=n_u32)
                                else:
                                    se_s = jnp.where(
                                        (col_sub_e >= rf_list[sub]) & (col_sub_e < re_list[sub]),
                                        se_s,
                                        _MASK_LOGIT,
                                    )
                                    so_s = jnp.where(
                                        (col_sub_o >= rf_list[sub]) & (col_sub_o < re_list[sub]),
                                        so_s,
                                        _MASK_LOGIT,
                                    )
                            else:
                                se_s = jnp.where(col_sub_e < re_list[sub], se_s, _MASK_LOGIT)
                                so_s = jnp.where(col_sub_o < re_list[sub], so_s, _MASK_LOGIT)
                            return se_s, so_s

                        if _ENABLE_W126_DF_FOLD_SWA_LEAN and (grp_sz >= 2) and ((grp_sz % 2) == 0):
                            h_g = grp_sz // 2
                            h_r = h_g * q_out_rows
                            k0_a, k1_a = _load_bkv_bd4_pair_parts(
                                bkv_vmem_ref, sl, 0, h_g * w_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode,
                            )
                            k0_a = k0_a.reshape(h_g, n_u32, 128)
                            k1_a = k1_a.reshape(h_g, n_u32, 128)
                            se_0, so_0 = [], []
                            for sub in range(h_g):
                                k_sub = jnp.concatenate([k0_a[sub], k1_a[sub]], axis=0)
                                se_s, so_s = _bd4_logits_split(_to_bd4_q(q_g[sub]), k_sub, 1, half_w)
                                se_s, so_s = _mask_bd4_sub(se_s, so_s, sub)
                                se_0.append(se_s)
                                so_0.append(so_s)
                            m0_g, _, pe0_f, po0_f, l0_a = _bd4_softmax_reduce(
                                jnp.concatenate(se_0, axis=0),
                                jnp.concatenate(so_0, axis=0),
                                s_new_g[:h_r],
                                exp2_scale,
                                half_w,
                                h_r,
                                use_page_reduce=True,
                                cast_bf16=cast_pv_bf16,
                            )
                            k0_b, k1_b = _load_bkv_bd4_pair_parts(
                                bkv_vmem_ref, sl, h_g * w_tok, h_g * w_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode,
                            )
                            k0_b = k0_b.reshape(h_g, n_u32, 128)
                            k1_b = k1_b.reshape(h_g, n_u32, 128)
                            se_1, so_1 = [], []
                            for i_s in range(h_g):
                                sub = h_g + i_s
                                k_sub = jnp.concatenate([k0_b[i_s], k1_b[i_s]], axis=0)
                                se_s, so_s = _bd4_logits_split(_to_bd4_q(q_g[sub]), k_sub, 1, half_w)
                                se_s, so_s = _mask_bd4_sub(se_s, so_s, sub)
                                se_1.append(se_s)
                                so_1.append(so_s)
                            o_e_list, o_o_list = [], []
                            for i_s in range(h_g):
                                v0_s, v1_s = _load_bkv_bd4_pair_parts(
                                    bkv_vmem_ref, sl, i_s * w_tok, w_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode,
                                )
                                p_bd_s = jnp.concatenate(
                                    [pe0_f[i_s * 8 : (i_s + 1) * 8], po0_f[i_s * 8 : (i_s + 1) * 8]],
                                    axis=0,
                                )
                                if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                                    p_bd_s = p_bd_s.astype(jnp.bfloat16)
                                o_bd_s = jnp.matmul(
                                    p_bd_s, jnp.concatenate([v0_s, v1_s], axis=0), preferred_element_type=jnp.float32,
                                )
                                o_e_list.append(o_bd_s[:8])
                                o_o_list.append(o_bd_s[8:])
                            m1_g, _, pe1_f, po1_f, l1_a = _bd4_softmax_reduce(
                                jnp.concatenate(se_1, axis=0),
                                jnp.concatenate(so_1, axis=0),
                                s_new_g[h_r:],
                                exp2_scale,
                                half_w,
                                h_r,
                                use_page_reduce=True,
                                cast_bf16=cast_pv_bf16,
                            )
                            for i_s in range(h_g):
                                sub = h_g + i_s
                                v0_s, v1_s = _load_bkv_bd4_pair_parts(
                                    bkv_vmem_ref, sl, sub * w_tok, w_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode,
                                )
                                p_bd_s = jnp.concatenate(
                                    [pe1_f[i_s * 8 : (i_s + 1) * 8], po1_f[i_s * 8 : (i_s + 1) * 8]],
                                    axis=0,
                                )
                                if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                                    p_bd_s = p_bd_s.astype(jnp.bfloat16)
                                o_bd_s = jnp.matmul(
                                    p_bd_s, jnp.concatenate([v0_s, v1_s], axis=0), preferred_element_type=jnp.float32,
                                )
                                o_e_list.append(o_bd_s[:8])
                                o_o_list.append(o_bd_s[8:])
                            m_flat = jnp.concatenate([m0_g, m1_g], axis=0)
                            l_flat = jnp.concatenate([l0_a, l1_a], axis=0)
                            pv_g = jnp.concatenate(o_e_list, axis=0) + _roll_lanes_fast(
                                jnp.concatenate(o_o_list, axis=0), 64, interpret_mode=interpret_mode,
                            )
                            _finish_grp_out(pv_g, l_flat, m_flat)
                            return wr_cnt
                        k0_g, k1_g = _load_bkv_bd4_pair_parts(
                            bkv_vmem_ref,
                            sl,
                            0,
                            grp_sz * w_tok,
                            kind="k",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        k0_g = k0_g.reshape(grp_sz, n_u32, 128)
                        k1_g = k1_g.reshape(grp_sz, n_u32, 128)
                        se_list, so_list = [], []
                        for sub in range(grp_sz):
                            k_sub = jnp.concatenate([k0_g[sub], k1_g[sub]], axis=0)
                            q_sub_bd = _to_bd4_q(q_g[sub])
                            se_s, so_s = _bd4_logits_split(q_sub_bd, k_sub, 1, half_w)
                            se_s, so_s = _mask_bd4_sub(se_s, so_s, sub)
                            se_list.append(se_s)
                            so_list.append(so_s)
                        se_flat = jnp.concatenate(se_list, axis=0)
                        so_flat = jnp.concatenate(so_list, axis=0)
                        m_flat, _, pe_flat, po_flat, l_flat = _bd4_softmax_reduce(
                            se_flat,
                            so_flat,
                            s_new_g,
                            exp2_scale,
                            half_w,
                            grp_sz * q_out_rows,
                            use_page_reduce=True,
                            cast_bf16=cast_pv_bf16,
                        )
                        o_e_list, o_o_list = [], []
                        for sub in range(grp_sz):
                            v0_s, v1_s = _load_bkv_bd4_pair_parts(
                                bkv_vmem_ref,
                                sl,
                                sub * w_tok,
                                w_tok,
                                kind="v",
                                page_size=page_size,
                                interpret_mode=interpret_mode,
                            )
                            p_bd_s = jnp.concatenate(
                                [pe_flat[sub * 8 : (sub + 1) * 8], po_flat[sub * 8 : (sub + 1) * 8]],
                                axis=0,
                            )
                            if cast_pv_bf16 and p_bd_s.dtype != jnp.bfloat16:
                                p_bd_s = p_bd_s.astype(jnp.bfloat16)
                            o_bd_s = jnp.matmul(
                                p_bd_s,
                                jnp.concatenate([v0_s, v1_s], axis=0),
                                preferred_element_type=jnp.float32,
                            )
                            o_e_list.append(o_bd_s[:8])
                            o_o_list.append(o_bd_s[8:])
                        pv_g = jnp.concatenate(o_e_list, axis=0) + _roll_lanes_fast(
                            jnp.concatenate(o_o_list, axis=0),
                            64,
                            interpret_mode=interpret_mode,
                        )
                        _finish_grp_out(pv_g, l_flat, m_flat)
                        return wr_cnt
                    if kv_pack_dense2:
                        half_w = w_tok // 2
                        col_sub_e = 2 * lax.broadcasted_iota(
                            jnp.int32, (q_out_rows, half_w), 1
                        )
                        col_sub_o = col_sub_e + 1

                        def _mask_d2_sub(se_s, so_s, sub):
                            if duo_sink_tok > 0:
                                se_s = jnp.where(
                                    (col_sub_e < sk_list[sub]) | ((col_sub_e >= rf_list[sub]) & (col_sub_e < re_list[sub])),
                                    se_s,
                                    _MASK_LOGIT,
                                )
                                so_s = jnp.where(
                                    (col_sub_o < sk_list[sub]) | ((col_sub_o >= rf_list[sub]) & (col_sub_o < re_list[sub])),
                                    so_s,
                                    _MASK_LOGIT,
                                )
                            elif sliding_window is not None:
                                if _ENABLE_W122_LEAN_CORE and (w_pg >= 2):
                                    p0_w = page_size // 2
                                    rf_v, re_v = rf_list[sub], re_list[sub]
                                    se_s = _mask_swa_pg0_split(se_s, col_sub_e, rf_v, re_v, p0_w)
                                    so_s = _mask_swa_pg0_split(so_s, col_sub_o, rf_v, re_v, p0_w)
                                else:
                                    se_s = jnp.where(
                                        (col_sub_e >= rf_list[sub]) & (col_sub_e < re_list[sub]),
                                        se_s,
                                        _MASK_LOGIT,
                                    )
                                    so_s = jnp.where(
                                        (col_sub_o >= rf_list[sub]) & (col_sub_o < re_list[sub]),
                                        so_s,
                                        _MASK_LOGIT,
                                    )
                            else:
                                se_s = jnp.where(col_sub_e < re_list[sub], se_s, _MASK_LOGIT)
                                so_s = jnp.where(col_sub_o < re_list[sub], so_s, _MASK_LOGIT)
                            return se_s, so_s

                        if _ENABLE_W126_DF_FOLD_SWA_LEAN and (grp_sz >= 2) and ((grp_sz % 2) == 0):
                            h_g = grp_sz // 2
                            h_r = h_g * q_out_rows
                            k_e_a, k_o_a = _load_bkv_fp8_split(
                                bkv_vmem_ref, sl, 0, h_g * w_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode,
                            )
                            k_e_a = k_e_a.reshape(h_g, half_w, 128)
                            k_o_a = k_o_a.reshape(h_g, half_w, 128)
                            se_0, so_0 = [], []
                            for sub in range(h_g):
                                se_s = jnp.matmul(q_g[sub], k_e_a[sub].T, preferred_element_type=jnp.float32)
                                so_s = jnp.matmul(q_g[sub], k_o_a[sub].T, preferred_element_type=jnp.float32)
                                se_s, so_s = _mask_d2_sub(se_s, so_s, sub)
                                se_0.append(se_s)
                                so_0.append(so_s)
                            m0_g, _, pe0_f, po0_f, l0_a = _bd4_softmax_reduce(
                                jnp.concatenate(se_0, axis=0),
                                jnp.concatenate(so_0, axis=0),
                                s_new_g[:h_r],
                                exp2_scale,
                                half_w,
                                h_r,
                                use_page_reduce=True,
                                cast_bf16=cast_pv_bf16,
                            )
                            k_e_b, k_o_b = _load_bkv_fp8_split(
                                bkv_vmem_ref, sl, h_g * w_tok, h_g * w_tok, kind="k", page_size=page_size, interpret_mode=interpret_mode,
                            )
                            k_e_b = k_e_b.reshape(h_g, half_w, 128)
                            k_o_b = k_o_b.reshape(h_g, half_w, 128)
                            se_1, so_1 = [], []
                            for i_s in range(h_g):
                                sub = h_g + i_s
                                se_s = jnp.matmul(q_g[sub], k_e_b[i_s].T, preferred_element_type=jnp.float32)
                                so_s = jnp.matmul(q_g[sub], k_o_b[i_s].T, preferred_element_type=jnp.float32)
                                se_s, so_s = _mask_d2_sub(se_s, so_s, sub)
                                se_1.append(se_s)
                                so_1.append(so_s)
                            pe0_d = pe0_f.astype(jnp.bfloat16) if (cast_pv_bf16 and pe0_f.dtype != jnp.bfloat16) else pe0_f
                            po0_d = po0_f.astype(jnp.bfloat16) if (cast_pv_bf16 and po0_f.dtype != jnp.bfloat16) else po0_f
                            pv_list = []
                            for i_s in range(h_g):
                                v_e_s, v_o_s = _load_bkv_fp8_split(
                                    bkv_vmem_ref, sl, i_s * w_tok, w_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode,
                                )
                                pv_list.append(
                                    jnp.matmul(pe0_d[i_s * q_out_rows : (i_s + 1) * q_out_rows], v_e_s, preferred_element_type=jnp.float32)
                                    + jnp.matmul(po0_d[i_s * q_out_rows : (i_s + 1) * q_out_rows], v_o_s, preferred_element_type=jnp.float32)
                                )
                            m1_g, _, pe1_f, po1_f, l1_a = _bd4_softmax_reduce(
                                jnp.concatenate(se_1, axis=0),
                                jnp.concatenate(so_1, axis=0),
                                s_new_g[h_r:],
                                exp2_scale,
                                half_w,
                                h_r,
                                use_page_reduce=True,
                                cast_bf16=cast_pv_bf16,
                            )
                            pe1_d = pe1_f.astype(jnp.bfloat16) if (cast_pv_bf16 and pe1_f.dtype != jnp.bfloat16) else pe1_f
                            po1_d = po1_f.astype(jnp.bfloat16) if (cast_pv_bf16 and po1_f.dtype != jnp.bfloat16) else po1_f
                            for i_s in range(h_g):
                                sub = h_g + i_s
                                v_e_s, v_o_s = _load_bkv_fp8_split(
                                    bkv_vmem_ref, sl, sub * w_tok, w_tok, kind="v", page_size=page_size, interpret_mode=interpret_mode,
                                )
                                pv_list.append(
                                    jnp.matmul(pe1_d[i_s * q_out_rows : (i_s + 1) * q_out_rows], v_e_s, preferred_element_type=jnp.float32)
                                    + jnp.matmul(po1_d[i_s * q_out_rows : (i_s + 1) * q_out_rows], v_o_s, preferred_element_type=jnp.float32)
                                )
                            m_flat = jnp.concatenate([m0_g, m1_g], axis=0)
                            l_flat = jnp.concatenate([l0_a, l1_a], axis=0)
                            pv_g = jnp.concatenate(pv_list, axis=0)
                            _finish_grp_out(pv_g, l_flat, m_flat)
                            return wr_cnt
                        k_e_g, k_o_g = _load_bkv_fp8_split(
                            bkv_vmem_ref,
                            sl,
                            0,
                            grp_sz * w_tok,
                            kind="k",
                            page_size=page_size,
                            interpret_mode=interpret_mode,
                        )
                        k_e_g = k_e_g.reshape(grp_sz, half_w, 128)
                        k_o_g = k_o_g.reshape(grp_sz, half_w, 128)
                        se_list, so_list = [], []
                        for sub in range(grp_sz):
                            se_s = jnp.matmul(
                                q_g[sub],
                                k_e_g[sub].T,
                                preferred_element_type=jnp.float32,
                            )
                            so_s = jnp.matmul(
                                q_g[sub],
                                k_o_g[sub].T,
                                preferred_element_type=jnp.float32,
                            )
                            se_s, so_s = _mask_d2_sub(se_s, so_s, sub)
                            se_list.append(se_s)
                            so_list.append(so_s)
                        m_flat, _, pe_flat, po_flat, l_flat = _bd4_softmax_reduce(
                            jnp.concatenate(se_list, axis=0),
                            jnp.concatenate(so_list, axis=0),
                            s_new_g,
                            exp2_scale,
                            half_w,
                            grp_sz * q_out_rows,
                            use_page_reduce=True,
                            cast_bf16=cast_pv_bf16,
                        )
                        pe_dot = (
                            pe_flat.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and pe_flat.dtype != jnp.bfloat16)
                            else pe_flat
                        )
                        po_dot = (
                            po_flat.astype(jnp.bfloat16)
                            if (cast_pv_bf16 and po_flat.dtype != jnp.bfloat16)
                            else po_flat
                        )
                        pv_list = []
                        for sub in range(grp_sz):
                            v_e_s, v_o_s = _load_bkv_fp8_split(
                                bkv_vmem_ref,
                                sl,
                                sub * w_tok,
                                w_tok,
                                kind="v",
                                page_size=page_size,
                                interpret_mode=interpret_mode,
                            )
                            pv_list.append(
                                jnp.matmul(
                                    pe_dot[sub * q_out_rows : (sub + 1) * q_out_rows],
                                    v_e_s,
                                    preferred_element_type=jnp.float32,
                                )
                                + jnp.matmul(
                                    po_dot[sub * q_out_rows : (sub + 1) * q_out_rows],
                                    v_o_s,
                                    preferred_element_type=jnp.float32,
                                )
                            )
                        pv_g = jnp.concatenate(pv_list, axis=0)
                        _finish_grp_out(pv_g, l_flat, m_flat)
                        return wr_cnt
                    k_all = _bkv_fp8_chunk(sl, 0, grp_sz * w_tok, kind="k")
                    s_list = []
                    for sub in range(grp_sz):
                        sc_s = jnp.matmul(
                            q_g[sub],
                            k_all[sub * w_tok : (sub + 1) * w_tok].T,
                            preferred_element_type=jnp.float32,
                        )
                        if duo_sink_tok > 0:
                            sc_s = jnp.where(
                                (col_sub < sk_list[sub]) | ((col_sub >= rf_list[sub]) & (col_sub < re_list[sub])),
                                sc_s,
                                _MASK_LOGIT,
                            )
                        elif sliding_window is not None:
                            sc_s = jnp.where(
                                (col_sub >= rf_list[sub]) & (col_sub < re_list[sub]),
                                sc_s,
                                _MASK_LOGIT,
                            )
                        else:
                            sc_s = jnp.where(col_sub < re_list[sub], sc_s, _MASK_LOGIT)
                        s_list.append(sc_s)
                    s_flat = jnp.concatenate(s_list, axis=0)
                    m_flat = jnp.maximum(
                        s_new_g,
                        _broadcast_minor_128(
                            jnp.max(_fold128_op(s_flat, jnp.maximum), axis=1, keepdims=True)
                        ),
                    )
                    if cfg.fold_col:
                        px_flat, l_flat = _exp2_fold_col(
                            s_flat, m_flat, exp2_scale, cast_bf16=cast_pv_bf16
                        )
                    elif cfg.fold_128:
                        px_flat = jnp.exp2((s_flat - m_flat[:, :1]) * exp2_scale)
                        l_flat = _fold128_op(px_flat, jnp.add)
                    else:
                        m_w = _broadcast_minor_128_any(m_flat, w_tok)
                        px_flat = jnp.exp2((s_flat - m_w) * exp2_scale)
                        l_flat = jnp.sum(
                            px_flat.reshape(grp_sz * q_rows, w_tok // 128, 128), axis=1
                        )
                    px_dot = (
                        px_flat.astype(jnp.bfloat16)
                        if (cast_pv_bf16 and px_flat.dtype != jnp.bfloat16)
                        else px_flat
                    )
                    v_all = _bkv_fp8_chunk(sl, 0, grp_sz * w_tok, kind="v")
                    pv_g = jnp.concatenate(
                        [
                            jnp.matmul(
                                px_dot[sub * q_rows : (sub + 1) * q_rows],
                                v_all[sub * w_tok : (sub + 1) * w_tok],
                                preferred_element_type=jnp.float32,
                            )
                            for sub in range(grp_sz)
                        ],
                        axis=0,
                    )
                    _finish_grp_out(pv_g, l_flat, m_flat)
                    return wr_cnt

                if not _is_pow2(num_slots):
                    def _grp_body(g_i, st):
                        wr_c, sl, fut_sl = st
                        wr_n = _grp_body_impl(g_i, wr_c, sl, fut_sl)
                        return (
                            wr_n,
                            jnp.where(sl == num_slots - 1, jnp.int32(0), sl + 1),
                            jnp.where(fut_sl == num_slots - 1, jnp.int32(0), fut_sl + 1),
                        )

                    wr_res, _, _ = lax.fori_loop(
                        0, n_grp, _grp_body, (jnp.int32(0), jnp.int32(0), jnp.int32(ahead_g % num_slots))
                    )
                else:
                    slot_mask_g = num_slots - 1

                    def _grp_body(g_i, wr_c):
                        return _grp_body_impl(g_i, wr_c, g_i & slot_mask_g, (g_i + ahead_g) & slot_mask_g)

                    wr_res = lax.fori_loop(0, n_grp, _grp_body, jnp.int32(0))
                if not (kv_pack_bd4 or kv_pack_dense2):
                    written_cnt_smem_ref[0] = wr_res

            if can_grp_vec:
                _run_swa_grp_vec()
            else:
                _run_swa_single()

        _dispatch_swabatch_w_pg(
            max_re_b,
            max_ring_pages=max_ring_pages,
            page_size=page_size,
            run_fn=_run_swa_fixed_pages,
            bypass_gears=(duo_sink_tok > 0),
            swabatch_thresh=eff_swabatch_thresh,
        )
    elif one_block_per_seq:
        num_ahead = num_slots - 1

        def _issue_ob_seq(seq_idx, sl_idx):
            _, _, _, _, _, n_pg, pg_base = seq_info(seq_idx)
            start_fetch_pages(pg_base, n_pg, sl_idx, pg_slot=seq_idx & 1)
            if pg_hbm_buf is not None:
                @pl.when(seq_idx + 1 < n_active)
                def _pf_ob_pg():
                    _, _, _, _, _, n_pg_n, pg_base_n = seq_info(seq_idx + 1)
                    prefetch_fetch_pages(pg_base_n, n_pg_n, pg_slot=(seq_idx + 1) & 1)

        if prestarted_bkv_state is None:
            for s_init in range(num_ahead):

                @pl.when(s_init < n_active)
                def _(si=s_init):
                    _issue_ob_seq(si, si)
        if use_hoist_kv:
            precompute_hoisted_new_kv()

        def _seq_step(seq, slot, fut_slot):
            fut_seq = seq + num_ahead

            @pl.when(fut_seq < n_active)
            def _():
                _issue_ob_seq(fut_seq, fut_slot)

            q_r, act, kvl, rf, re, n_pg, _ = seq_info(seq)
            wait_fetch_pages(n_pg, slot)
            enqueue_kv_write(seq, q_r, act, kvl, slot, re - 1)
            run_single_seq_compute(slot, q_r, act, rf, re, n_pg)

        _run_ring_slots(n_active, num_slots, num_ahead, _seq_step)
    else:
        # Multi-block Full Attention (>16K pool capacity) via state_vmem_ref
        if use_hoist_kv:
            precompute_hoisted_new_kv()

        @pl.loop(0, n_active)
        def _multi_block_seq(seq):
            q_r, act, kvl, _, rel_end, total_pgs, seq_pg_base = seq_info(seq)

            @pl.when(act)
            def _():
                q_bf16 = q_vmem_ref[q_r]
                m0, l0, a0 = init_new_token_state(q_bf16, q_r)
                state_vmem_ref[0] = m0
                state_vmem_ref[1] = l0
                state_vmem_ref[2] = a0
                n_blks = cdiv(total_pgs, max_ring_pages)

                @pl.when(n_blks > 0)
                def _prefetch_blk0():
                    pg0 = jnp.minimum(total_pgs, max_ring_pages)
                    start_fetch_pages(seq_pg_base, pg0, 0, pg_slot=0)
                    if pg_hbm_buf is not None:
                        @pl.when(n_blks > 1)
                        def _pf_mb0():
                            pg1 = jnp.minimum(total_pgs - max_ring_pages, max_ring_pages)
                            prefetch_fetch_pages(seq_pg_base + max_ring_pages, pg1, pg_slot=1)

                @pl.loop(0, n_blks)
                def _blk_body(b_i):
                    slot = b_i % 2
                    nxt_b = b_i + 1
                    nxt_slot = (b_i + 1) % 2

                    @pl.when(nxt_b < n_blks)
                    def _pf_next():
                        rem_pg = jnp.minimum(
                            total_pgs - nxt_b * max_ring_pages, max_ring_pages
                        )
                        start_fetch_pages(
                            seq_pg_base + nxt_b * max_ring_pages, rem_pg, nxt_slot, pg_slot=nxt_b & 1
                        )
                        if pg_hbm_buf is not None:
                            nxt2_b = nxt_b + 1

                            @pl.when(nxt2_b < n_blks)
                            def _pf_mb_pg():
                                rem_pg2 = jnp.minimum(
                                    total_pgs - nxt2_b * max_ring_pages, max_ring_pages
                                )
                                prefetch_fetch_pages(
                                    seq_pg_base + nxt2_b * max_ring_pages, rem_pg2, pg_slot=nxt2_b & 1
                                )

                    cur_pg = jnp.minimum(
                        total_pgs - b_i * max_ring_pages, max_ring_pages
                    )
                    wait_fetch_pages(cur_pg, slot)
                    local_end = jnp.clip(
                        rel_end - b_i * max_ring_rows, 0, max_ring_rows
                    )
                    sanitize_slot_boundaries(slot, 0, local_end, max_ring_pages)
                    compute_subblock2k_loop(slot, q_bf16, 0, local_end)

                last_slot = jnp.maximum(n_blks - 1, 0) % 2
                last_loc = jnp.maximum(rel_end - 1, 0) % max_ring_rows
                enqueue_kv_write(seq, q_r, act, kvl, last_slot, last_loc)
                o_vmem_ref[q_r] = finalize_out(state_vmem_ref[1], state_vmem_ref[2])

            @pl.when(~act)
            def _():
                o_vmem_ref[q_r] = jnp.zeros((q_out_rows, 128), jnp.bfloat16)

    if in_kernel_pack2:
        tile_r = max_num_tokens
        _cand_r_pk2 = (
            (64, 32, 16, 8)
            if (
                _ENABLE_W127_PK2_T64_SWA_G8
                and (
                    kv_pack_bd4
                    or (
                        _ENABLE_W129_EXP2_DF_TP8_PK2_T64
                        and max_num_tokens >= 384
                    )
                    or (
                        (not _ENABLE_W128_PK2_RSQRT_B256_S4)
                        and (
                            max_num_tokens >= 384
                            or (sliding_window is None and cfg.shared_group_size == 0)
                        )
                    )
                )
            )
            else (32, 16, 8)
        )
        for cand_r in _cand_r_pk2:
            if max_num_tokens >= cand_r and max_num_tokens % cand_r == 0:
                tile_r = cand_r
                break
        lane_lt_64 = lax.broadcasted_iota(jnp.int32, (tile_r, 128), 1) < 64

        def _finish_pair_tile(pair_bf16, row_sl, col_off: int):
            out_p = pair_bf16
            if out_norm_eps is not None:
                pf = out_p.astype(jnp.float32)
                sq = pf * pf
                sq_lo = jnp.sum(jnp.where(lane_lt_64, sq, 0.0), axis=1, keepdims=True)
                sq_hi = jnp.sum(jnp.where(lane_lt_64, 0.0, sq), axis=1, keepdims=True)
                if _ENABLE_W128_PK2_RSQRT_B256_S4:
                    sq_both = jnp.where(
                        lane_lt_64,
                        _broadcast_minor_128(sq_lo),
                        _broadcast_minor_128(sq_hi),
                    )
                    inv_both = lax.rsqrt(sq_both * (1.0 / 64.0) + float(out_norm_eps))
                    out_p = (pf * inv_both).astype(jnp.bfloat16)
                else:
                    inv_lo = _broadcast_minor_128(
                        lax.rsqrt(sq_lo * (1.0 / 64.0) + float(out_norm_eps))
                    )
                    inv_hi = _broadcast_minor_128(
                        lax.rsqrt(sq_hi * (1.0 / 64.0) + float(out_norm_eps))
                    )
                    out_p = (pf * jnp.where(lane_lt_64, inv_lo, inv_hi)).astype(
                        jnp.bfloat16
                    )
            if has_gate:
                g_p = (
                    gate_vmem_ref[:, pl.ds(col_off, 128)]
                    if row_sl is None
                    else gate_vmem_ref[row_sl, pl.ds(col_off, 128)]
                )
                sig_g = jax.nn.sigmoid(g_p.astype(jnp.float32)).astype(jnp.bfloat16)
                out_p = sig_g * out_p
            if row_sl is None:
                o_out_vmem_ref[:, pl.ds(col_off, 128)] = out_p
            else:
                o_out_vmem_ref[row_sl, pl.ds(col_off, 128)] = out_p

        pack2_pairs_hi = o_out_vmem_ref.shape[1] > 512
        if (
            (tile_r >= 8)
            and (max_num_tokens % tile_r == 0)
            and (o_vmem_ref.shape[1] >= (16 if pack2_pairs_hi else 8))
        ):
            @pl.loop(0, max_num_tokens // tile_r)
            def _pk2_loop(t_i):
                r_sl = pl.ds(t_i * tile_r, tile_r)
                o_lo = jnp.swapaxes(o_vmem_ref[r_sl, :8, :], 0, 1)
                for p in range(4):
                    pair_lo = jnp.where(
                        lane_lt_64,
                        o_lo[2 * p],
                        _roll_lanes_fast(
                            o_lo[2 * p + 1], 64, interpret_mode=interpret_mode
                        ),
                    )
                    _finish_pair_tile(pair_lo, r_sl, p * 128)
                if pack2_pairs_hi:
                    o_hi = jnp.swapaxes(o_vmem_ref[r_sl, 8:, :], 0, 1)
                    for p in range(4):
                        pair_hi = jnp.where(
                            lane_lt_64,
                            _roll_lanes_fast(
                                o_hi[2 * p], 64, interpret_mode=interpret_mode
                            ),
                            o_hi[2 * p + 1],
                        )
                        _finish_pair_tile(pair_hi, r_sl, 512 + p * 128)
        else:
            use_full_axis = tile_r == max_num_tokens
            for r0 in range(0, max_num_tokens, tile_r):
                r_sl = None if use_full_axis else pl.ds(r0, tile_r)
                for p in range(4):
                    if r_sl is None:
                        e_lo = o_vmem_ref[:, 2 * p, :]
                        d_lo = o_vmem_ref[:, 2 * p + 1, :]
                    else:
                        e_lo = o_vmem_ref[r_sl, 2 * p, :]
                        d_lo = o_vmem_ref[r_sl, 2 * p + 1, :]
                    pair_lo = jnp.where(
                        lane_lt_64,
                        e_lo,
                        _roll_lanes_fast(d_lo, 64, interpret_mode=interpret_mode),
                    )
                    _finish_pair_tile(pair_lo, r_sl, p * 128)
                    if pack2_pairs_hi:
                        if r_sl is None:
                            e_hi = o_vmem_ref[:, 8 + 2 * p, :]
                            d_hi = o_vmem_ref[:, 8 + 2 * p + 1, :]
                        else:
                            e_hi = o_vmem_ref[r_sl, 8 + 2 * p, :]
                            d_hi = o_vmem_ref[r_sl, 8 + 2 * p + 1, :]
                        pair_hi = jnp.where(
                            lane_lt_64,
                            _roll_lanes_fast(e_hi, 64, interpret_mode=interpret_mode),
                            d_hi,
                        )
                        _finish_pair_tile(pair_hi, r_sl, 512 + p * 128)

    if not skip_kv_write and probe != "nokvwrite":
        w_cnt = written_cnt_smem_ref[0]

        @pl.when(w_cnt > 0)
        def _wait_all_kv_writes():
            src = (
                kv_write_vmem_ref.reshape(-1, 1, 4, 128).at[pl.ds(0, w_cnt)]
                if (kv_pack_dense2 or kv_pack_bd4)
                else kv_merged_vmem_ref.at[pl.ds(0, w_cnt)]
            )
            pltpu.make_async_copy(src, src, cache_write_sem.at[0]).wait()

    if pg_hbm_buf is not None:
        _drain_pg_sem()


def _decode_fast_kernel(
    # Scalar prefetches (5)
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    # Inputs + Outputs + Scratches (*refs to support optional gate_vmem_ref & o_16_scratch)
    *body_refs,
    sm_scale: float,
    sliding_window: int | None,
    k_scale: float | None,
    v_scale: float | None,
    cfg: DecodeFastConfig,
    one_block_per_seq: bool,
    decode_query_size: int = 1,
    in_kernel_pack2: bool = False,
    has_gate: bool = False,
    out_norm_eps: float | None = None,
    kv_pack_dense2: bool = False,
    probe: str | None = None,
    interpret_mode: bool = False,
    kv_pack_bd4: bool = False,
    has_k_summary: bool = False,
    quest_smem_base: int = 0,
):
    idx_r = 0
    q_vmem_ref = body_refs[idx_r]
    kv_merged_vmem_ref = body_refs[idx_r + 1]
    idx_r += 2
    if has_gate:
        gate_vmem_ref = body_refs[idx_r]
        idx_r += 1
    else:
        gate_vmem_ref = None
    kv_cache_hbm_ref = body_refs[idx_r]
    idx_r += 1
    if has_k_summary:
        k_summary_hbm_ref = body_refs[idx_r]
        idx_r += 1
    else:
        k_summary_hbm_ref = None
    o_out_vmem_ref = body_refs[idx_r]
    updated_kv_cache_hbm_ref = body_refs[idx_r + 1]
    bkv_vmem_ref = body_refs[idx_r + 2]
    state_vmem_ref = body_refs[idx_r + 3]
    idx_r += 4
    if in_kernel_pack2:
        o_vmem_ref = body_refs[idx_r]
        idx_r += 1
    else:
        o_vmem_ref = o_out_vmem_ref
    if kv_pack_dense2 or kv_pack_bd4:
        kv_write_vmem_ref = body_refs[idx_r]
        idx_r += 1
    else:
        kv_write_vmem_ref = None
    use_hoist_kv = (
        cfg.hoist_new_kv
        or _uses_swabatch_group(
            cfg,
            one_block_per_seq=one_block_per_seq,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            probe=probe,
            b_tokens=q_vmem_ref.shape[0],
            max_num_seqs=kv_lens_ref.shape[0],
        )
        or _uses_ring4k_group(
            cfg,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            probe=probe,
            b_tokens=q_vmem_ref.shape[0],
            max_num_seqs=kv_lens_ref.shape[0],
        )
    ) and decode_query_size == 1
    if use_hoist_kv:
        init_sv_vmem_ref = body_refs[idx_r]
        idx_r += 1
    else:
        init_sv_vmem_ref = None
    written_cnt_smem_ref = body_refs[idx_r]
    bkv_sems = body_refs[idx_r + 1]
    cache_write_sem = body_refs[idx_r + 2]
    if has_k_summary:
        quest_kmm_vmem_ref = body_refs[idx_r + 3]
        quest_sc_vmem_ref = body_refs[idx_r + 4]
        quest_words_vmem_ref = body_refs[idx_r + 5]
        quest_dma_sem = body_refs[idx_r + 6]
    else:
        quest_kmm_vmem_ref = None
        quest_sc_vmem_ref = None
        quest_words_vmem_ref = None
        quest_dma_sem = None

    _run_rpad_vmem_core(
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        distribution_ref=distribution_ref,
        q_vmem_ref=q_vmem_ref,
        kv_merged_vmem_ref=kv_merged_vmem_ref,
        gate_vmem_ref=gate_vmem_ref,
        kv_cache_hbm_ref=kv_cache_hbm_ref,
        o_out_vmem_ref=o_out_vmem_ref,
        updated_kv_cache_hbm_ref=updated_kv_cache_hbm_ref,
        bkv_vmem_ref=bkv_vmem_ref,
        state_vmem_ref=state_vmem_ref,
        o_vmem_ref=o_vmem_ref,
        kv_write_vmem_ref=kv_write_vmem_ref,
        init_sv_vmem_ref=init_sv_vmem_ref,
        written_cnt_smem_ref=written_cnt_smem_ref,
        bkv_sems=bkv_sems,
        cache_write_sem=cache_write_sem,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        k_scale=k_scale,
        v_scale=v_scale,
        cfg=cfg,
        one_block_per_seq=one_block_per_seq,
        decode_query_size=decode_query_size,
        in_kernel_pack2=in_kernel_pack2,
        has_gate=has_gate,
        out_norm_eps=out_norm_eps,
        kv_pack_dense2=kv_pack_dense2,
        probe=probe,
        interpret_mode=interpret_mode,
        prestarted_bkv_state=None,
        kv_pack_bd4=kv_pack_bd4,
        k_summary_hbm_ref=k_summary_hbm_ref,
        quest_kmm_vmem_ref=quest_kmm_vmem_ref,
        quest_sc_vmem_ref=quest_sc_vmem_ref,
        quest_words_vmem_ref=quest_words_vmem_ref,
        quest_dma_sem=quest_dma_sem,
        quest_smem_base=quest_smem_base,
    )


def run_decode_fast_rpa(
    queries: jax.Array,
    keys: jax.Array,
    values: jax.Array | None,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    *,
    sm_scale: float,
    sliding_window: int | None,
    k_scale: float | None,
    v_scale: float | None,
    mode_str: str,
    decode_query_size: int = 1,
    fused_out_pack: int = 1,
    prepared_inputs: bool = False,
    gate: jax.Array | None = None,
    out_norm_eps: float | None = None,
    kv_pack_dense2: bool = False,
    vmem_limit_bytes: int | None = None,
    disable_semaphore_checks: bool = True,
    probe: str | None = None,
    interpret: bool = False,
    shared_pages=None,
    force_native_tp16: bool = False,
    kv_pack_bd4: bool = False,
    k_summary: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Executes the dedicated Ghostfish decode RPA kernel and formats outputs."""
    if kv_pack_bd4:
        kv_pack_dense2 = False
    raw_mode = mode_str.strip().lower() if mode_str else ""
    raw_toks = set(raw_mode.replace(",", "_").replace("-", "_").split("_"))
    has_gate = gate is not None
    native_tp16 = (
        force_native_tp16
        or kv_pack_bd4
        or "tp16" in raw_toks
        or (has_gate and gate.ndim == 2 and gate.shape[-1] == 512)
        or (
            raw_mode == "shared16_host"
            and not prepared_inputs
            and queries.shape[1:] == (8, 64)
        )
    )
    if prepared_inputs:
        q_3d = queries.reshape(queries.shape[1], -1, 128)
        kv_merged = keys
    else:
        q_3d = queries
        b_tok = keys.shape[0]
        kv_pair = jnp.concatenate([keys, values], axis=1)
        kv_merged = jnp.pad(
            kv_pair, ((0, 0), (0, 2), (0, 128 - keys.shape[-1]))
        ).reshape(b_tok, 1, 4, 128)

    b_tokens = q_3d.shape[0]
    b_pad32 = align_to(max(b_tokens, 1), 32)
    if kv_merged.shape[0] < b_pad32:
        kv_merged = jnp.pad(
            kv_merged, ((0, b_pad32 - kv_merged.shape[0]), (0, 0), (0, 0), (0, 0))
        )

    max_num_seqs = kv_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // max_num_seqs
    phys_page_rows = kv_cache_fused.shape[1]
    page_size = (
        phys_page_rows * 4
        if kv_pack_bd4
        else (phys_page_rows * 2 if kv_pack_dense2 else phys_page_rows)
    )

    use_w7 = _is_w7_enabled(mode_str)
    use_adaptive_c1024 = (
        decode_query_size == 1
        and pages_per_seq > (1024 // page_size)
        and (1024 % page_size == 0)
        and probe is None
        and shared_pages is None
        and raw_mode not in ("tp16", "shared16_host")
        and (sliding_window is None or sliding_window >= 1024)
        and ("noadapt" not in raw_toks)
        and ("adapt" in raw_toks or (use_w7 and "noadapt" not in raw_toks))
    )

    shared_grp = (
        (max_num_seqs // shared_pages.shape[0])
        if (shared_pages is not None and shared_pages.shape[0] > 0)
        else 0
    )
    cfg = parse_decode_fast_config(
        mode_str,
        sliding_window=sliding_window,
        pages_per_seq=pages_per_seq,
        page_size=page_size,
        decode_query_size=decode_query_size,
        shared_group=shared_grp,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=b_tokens,
    )
    if (
        kv_pack_bd4
        and decode_query_size == 1
        and sliding_window is None
        and shared_grp == 0
        and cfg.loop_kind == "ring4k"
        and cfg.ring_group_size == 4
        and 8 <= b_tokens <= 64
        and (pages_per_seq * page_size) >= 32768
        and not (
            raw_toks
            & {
                "c4096",
                "c8192",
                "ring4k",
                "ring8k",
                "s2",
                "s4",
                "b1",
                "nobatch4",
                "noringgrp",
            }
        )
    ):
        # Standalone RPAd has a full 32 MiB VMEM budget, unlike Step (c) fused VMEM caps.
        cfg = replace(
            cfg,
            num_slots=3,
            chunk_sz=16384,
            max_ring_pages=max(1, 16384 // page_size),
        )
    use_tp16_q8 = native_tp16 and ("noq8" not in raw_toks)
    if kv_pack_bd4:
        q8 = q_3d[:, :8, :64]
        z64 = jnp.zeros((b_tokens, 8, 64), dtype=q8.dtype)
        q_top = jnp.concatenate([q8, z64], axis=2)
        q_bot = jnp.concatenate([z64, q8], axis=2)
        q_3d = jnp.concatenate([q_top, q_bot], axis=1)
    elif prepared_inputs:
        if use_tp16_q8:
            q_3d = q_3d[:, :8, :]
    elif native_tp16:
        # Eight independent heads share one KV head. Only the low 64 lanes
        # carry data in the existing 128-wide cache and MXU inputs.
        q_row_pad = 0 if use_tp16_q8 else 8
        q_3d = jnp.pad(q_3d, ((0, 0), (0, q_row_pad), (0, 64)))
    one_block_per_seq = (
        False
        if cfg.loop_kind == "ring4k"
        else (
            True
            if (sliding_window is not None or cfg.duo_sink_tokens > 0)
            else (pages_per_seq <= cfg.max_ring_pages)
        )
    )

    def _run_cfg(run_cfg: DecodeFastConfig, run_one_block: bool) -> tuple[jax.Array, jax.Array]:
        in_kernel_pack2 = (
            fused_out_pack == 2
            and (run_cfg.in_vmem_pack2 or has_gate or out_norm_eps is not None)
        )
        if (has_gate or out_norm_eps is not None) and not in_kernel_pack2:
            raise ValueError(
                "Fused post-RPA norm/gate requires fused_out_pack == 2"
            )
        pack2_cols = 512 if native_tp16 else 1024

        scope_name = (
            f"RPAd_fast-s{run_cfg.num_slots}-c{run_cfg.chunk_sz}-{run_cfg.loop_kind}"
            f"-mp{run_cfg.max_ring_pages}"
        )
        if decode_query_size > 1:
            scope_name += f"-dq{decode_query_size}"
        if run_cfg.coalesce_dma:
            scope_name += "-coal"
        if run_cfg.lazy_slot_zero:
            scope_name += "-noz"
        if run_cfg.no_tail_san:
            scope_name += "-nosan"
        if run_cfg.pv_bf16:
            scope_name += "-pbf16"
        if run_cfg.page_reduce:
            scope_name += "-pgred"
        if run_cfg.fp8_dots:
            scope_name += "-fp8dp"
        if run_cfg.shared_group_size > 0 and run_cfg.shared_q_tile != 256:
            scope_name += f"-q{run_cfg.shared_q_tile}"
        if run_cfg.shared_split_dense2:
            scope_name += "-shsplit"
        if run_cfg.shared_fp8_qkpv:
            scope_name += "-shfp8"
        elif run_cfg.shared_fp8_pv_only:
            scope_name += "-shfp8pv"
        if run_cfg.shared_qsc:
            scope_name += "-shqsc"
        if run_cfg.batch_full:
            scope_name += "-batchfull"
        use_grp_bkv = _uses_swabatch_group(
            run_cfg,
            one_block_per_seq=run_one_block,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            probe=probe,
            b_tokens=b_tokens,
            max_num_seqs=max_num_seqs,
        )
        use_rg_bkv = _uses_ring4k_group(
            run_cfg,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            probe=probe,
            b_tokens=b_tokens,
            max_num_seqs=max_num_seqs,
        )
        priv_grp, priv_blk_pg = _priv_group_plan(
            run_cfg,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
        )
        if use_grp_bkv:
            scope_name += f"-b{run_cfg.swabatch_group_size}"
        elif use_rg_bkv:
            scope_name += f"-b{run_cfg.ring_group_size}"
        if priv_grp > 1:
            scope_name += f"-pb{priv_grp}"
        if run_cfg.hoist_new_kv and decode_query_size == 1:
            scope_name += "-hkv"
        if run_cfg.fine_gears and decode_query_size == 1:
            scope_name += "-g512"
        if kv_pack_bd4:
            scope_name += "-bd4"
        elif kv_pack_dense2:
            scope_name += "-d2"
        if in_kernel_pack2:
            scope_name += "-pk2"
        if out_norm_eps is not None:
            scope_name += "-onorm"
        if has_gate:
            scope_name += "-gate"
        if sliding_window is not None:
            scope_name += f"-sw_{sliding_window}"
        if run_cfg.duo_sink_tokens > 0:
            scope_name += f"-duos{run_cfg.duo_sink_tokens}-duow{run_cfg.duo_window}"
        if native_tp16:
            scope_name += "-tp16"
        if use_tp16_q8:
            scope_name += "-q8"
        if run_cfg.gear_4k:
            scope_name += "-g4k"
        if run_cfg.fold_col:
            scope_name += "-foldcol"
        elif run_cfg.fold_128:
            scope_name += "-fold128"
        if probe:
            scope_name += f"-probe_{probe}"

        dist_arg = distribution
        if run_cfg.shared_group_size > 0 or run_cfg.loop_kind == "shared16":
            grp = run_cfg.shared_group_size or 16
            if max_num_seqs % grp or b_tokens < max_num_seqs:
                raise ValueError(f"shared{grp} requires fully padded {grp}-row query groups")
            if shared_pages is None or shared_pages.shape != (max_num_seqs // grp,):
                raise ValueError(
                    f"shared{grp} requires the current forward's per-group page counts"
                )
            dist_arg = jnp.concatenate((dist_arg, shared_pages))

        scalar_prefetches = (
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            dist_arg,
        )
        in_specs = [
            pl.BlockSpec(q_3d.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
            pl.BlockSpec(kv_merged.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
        ]
        if has_gate:
            gate_2d = gate.reshape(b_tokens, pack2_cols)
            in_specs.append(
                pl.BlockSpec(gate_2d.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM)
            )
        else:
            gate_2d = None
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        k_sum_in = (
            k_summary[:, None, :]
            if (k_summary is not None and k_summary.ndim == 2)
            else k_summary
        )
        sh_grp = run_cfg.shared_group_size or (16 if run_cfg.loop_kind == "shared16" else 0)
        has_k_summary = (
            k_sum_in is not None
            and k_sum_in.ndim == 3
            and k_sum_in.shape[-1] == 256
            and run_cfg.quest_top_k > 0
            and sliding_window is None
            and probe is None
            and pages_per_seq > run_cfg.quest_top_k
            and pages_per_seq <= 1024
            and (run_cfg.loop_kind == "ring4k" or sh_grp > 0)
        )

        o_head_rows = 8 if kv_pack_bd4 else q_3d.shape[1]
        o_vmem_shape = (b_tokens, o_head_rows, 128)
        o_out_shape = (b_tokens, pack2_cols) if in_kernel_pack2 else o_vmem_shape
        out_specs = [
            (
                pl.BlockSpec(o_out_shape, lambda *_: (0, 0), memory_space=pltpu.VMEM)
                if in_kernel_pack2
                else pl.BlockSpec(
                    o_vmem_shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM
                )
            ),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ]
        bkv_slot_pg = (
            run_cfg.swabatch_group_size * run_cfg.max_ring_pages
            if use_grp_bkv
            else (
                run_cfg.ring_group_size * run_cfg.max_ring_pages
                if use_rg_bkv
                else (
                    max(run_cfg.max_ring_pages, priv_grp * priv_blk_pg)
                    if priv_grp > 1
                    else run_cfg.max_ring_pages
                )
            )
        )
        state_rows = (
            (o_head_rows * (run_cfg.shared_group_size or 16))
            if (run_cfg.shared_group_size > 0 or run_cfg.loop_kind == "shared16")
            else (
                o_head_rows
                * (run_cfg.ring_group_size if use_rg_bkv else decode_query_size)
            )
        )
        scratch_shapes = [
            pltpu.VMEM(
                (
                    run_cfg.num_slots,
                    bkv_slot_pg,
                    phys_page_rows,
                    1,
                    4,
                    128,
                ),
                kv_cache_fused.dtype,
            ),
            pltpu.VMEM(
                (3, state_rows, 128),
                jnp.float32,
            ),
        ]
        if in_kernel_pack2:
            scratch_shapes.append(pltpu.VMEM(o_vmem_shape, q_3d.dtype))
        if kv_pack_dense2 or kv_pack_bd4:
            max_pair_writes = max(
                max_num_seqs * max(1, (decode_query_size + 4) // 2), 8
            )
            scratch_shapes.append(
                pltpu.VMEM((max_pair_writes, 8, 1, 4, 128), kv_cache_fused.dtype)
            )
        if (run_cfg.hoist_new_kv or use_grp_bkv or use_rg_bkv) and decode_query_size == 1:
            scratch_shapes.append(
                pltpu.VMEM((2, b_pad32, o_head_rows, 128), jnp.float32)
            )
        max_blks_4k = (
            cdiv(max(pages_per_seq, 1), run_cfg.max_ring_pages)
            if run_cfg.loop_kind == "ring4k"
            else 0
        )
        max_blks_sh = (
            cdiv(max(pages_per_seq, 1), run_cfg.max_ring_pages)
            if sh_grp > 0
            else 0
        )
        # Keep total SMEM (page_indices + scratch) <= 960 KiB (< 1 MiB Pallas limit).
        sh_smem_words = 4 * max(sh_grp * max_blks_sh, 0)
        if (max_num_seqs * pages_per_seq + 2 + run_cfg.num_slots + sh_smem_words) * 4 > 960 * 1024:
            sh_smem_words = 0
        smem_words = (
            2
            + run_cfg.num_slots
            + max(4 * max(max_num_seqs * max_blks_4k, 0), sh_smem_words)
        )
        quest_smem_base = smem_words
        use_quest_sub_cfg = (
            has_k_summary
            and run_cfg.quest_subpage
            and (k_sum_in.shape[1] == 4)
            and (kv_pack_bd4 or kv_pack_dense2)
            and (align_to(pages_per_seq, 128) * 4 <= 4096)
        )
        q_smem_mult = 4 if use_quest_sub_cfg else 1
        if has_k_summary:
            base_q_smem = (
                run_cfg.quest_top_k if sh_grp > 0 else max_num_seqs * run_cfg.quest_top_k
            )
            quest_smem_words = base_q_smem * q_smem_mult
            if (max_num_seqs * pages_per_seq + smem_words + quest_smem_words) * 4 > 960 * 1024:
                if (
                    use_quest_sub_cfg
                    and (max_num_seqs * pages_per_seq + smem_words + base_q_smem) * 4 <= 960 * 1024
                ):
                    use_quest_sub_cfg = False
                    q_smem_mult = 1
                    smem_words += base_q_smem
                else:
                    has_k_summary = False
                    use_quest_sub_cfg = False
                    q_smem_mult = 1
            else:
                smem_words += quest_smem_words
        if use_quest_sub_cfg:
            scope_name += f"-qsub{run_cfg.quest_top_k}"
        if has_k_summary:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        scratch_shapes.extend(
            [
                pltpu.SMEM((smem_words,), jnp.int32),
                pltpu.SemaphoreType.DMA((run_cfg.num_slots,)),
                pltpu.SemaphoreType.DMA((1,)),
            ]
        )
        if has_k_summary:
            quest_buf_pg = align_to(pages_per_seq, 128)
            # Standalone RPAd keeps 2 slots on ring4k (fits 32 MiB VMEM and avoids +12.6 us/L
            # serialized k_summary DMA stall), while _run_rpad_vmem_core supports 1 slot when
            # fused megakernels (K2/K=60) pass a single-slot quest_kmm_vmem_ref.
            n_kmm_slots = 1 if sh_grp > 0 else 2
            q_words_rows = 128
            scratch_shapes.extend(
                [
                    pltpu.VMEM((n_kmm_slots, quest_buf_pg, k_sum_in.shape[1], 256), k_sum_in.dtype),
                    pltpu.VMEM((8, quest_buf_pg * q_smem_mult), jnp.float32),
                    pltpu.VMEM((q_words_rows, 128), jnp.int32),
                    pltpu.SemaphoreType.DMA((n_kmm_slots,)),
                ]
            )

        tpu_version = 0 if interpret else get_tpu_version()
        out_shape = [
            jax.ShapeDtypeStruct(shape=o_out_shape, dtype=q_3d.dtype),
            (
                pltpu.HBM(shape=kv_cache_fused.shape, dtype=kv_cache_fused.dtype)
                if tpu_version >= 7
                else jax.ShapeDtypeStruct(
                    shape=kv_cache_fused.shape, dtype=kv_cache_fused.dtype
                )
            ),
        ]

        sem_kw = {}
        if not interpret:
            try:
                sem_kw = {"disable_semaphore_checks": disable_semaphore_checks}
                pltpu.CompilerParams(**sem_kw)
            except TypeError:
                sem_kw = {}

        kv_cache_input_idx = len(scalar_prefetches) + (3 if has_gate else 2)
        pallas_kwargs = {
            "grid_spec": pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=len(scalar_prefetches),
                in_specs=in_specs,
                out_specs=out_specs,
                grid=(1,),
                scratch_shapes=scratch_shapes,
            ),
            "out_shape": out_shape,
            "input_output_aliases": {kv_cache_input_idx: 1},
            "name": scope_name,
        }
        if interpret:
            pallas_kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
        else:
            pallas_kwargs["compiler_params"] = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                vmem_limit_bytes=vmem_limit_bytes,
                disable_bounds_checks=True,
                **sem_kw,
            )

        kernel = pl.pallas_call(
            functools.partial(
                _decode_fast_kernel,
                sm_scale=sm_scale,
                sliding_window=sliding_window,
                k_scale=k_scale,
                v_scale=v_scale,
                cfg=run_cfg,
                one_block_per_seq=run_one_block,
                decode_query_size=decode_query_size,
                in_kernel_pack2=in_kernel_pack2,
                has_gate=has_gate,
                out_norm_eps=out_norm_eps,
                kv_pack_dense2=kv_pack_dense2,
                probe=probe,
                interpret_mode=interpret,
                kv_pack_bd4=kv_pack_bd4,
                has_k_summary=has_k_summary,
                quest_smem_base=quest_smem_base,
            ),
            **pallas_kwargs,
        )

        extra_in = (gate_2d,) if has_gate else ()
        if tpu_version >= 7:
            k_sum_arg = (
                (pltpu.with_memory_space_constraint(k_sum_in, pltpu.HBM),)
                if has_k_summary
                else ()
            )
            o_out, updated_cache = kernel(
                *scalar_prefetches,
                q_3d,
                kv_merged,
                *extra_in,
                pltpu.with_memory_space_constraint(kv_cache_fused, pltpu.HBM),
                *k_sum_arg,
            )
        else:
            k_sum_arg = (k_sum_in,) if has_k_summary else ()
            o_out, updated_cache = kernel(
                *scalar_prefetches,
                q_3d,
                kv_merged,
                *extra_in,
                kv_cache_fused,
                *k_sum_arg,
            )

        if in_kernel_pack2:
            return o_out, updated_cache
        if native_tp16:
            o8 = o_out[:, :8, :64]
            return (
                o8.reshape(b_tokens, 512) if fused_out_pack == 2 else o8
            ), updated_cache
        if fused_out_pack == 1:
            return o_out, updated_cache
        if fused_out_pack == 2:
            g0 = o_out[:, :8, :64].reshape(b_tokens, 512)
            g1 = o_out[:, 8:, 64:].reshape(b_tokens, 512)
            return jnp.concatenate([g0, g1], axis=-1), updated_cache
        raise ValueError(f"Unsupported fused_out_pack={fused_out_pack}")

    # Group-vectorized swabatch already dispatches w_pg dynamically in-kernel;
    # wrapping it in an outer lax.switch adds ~5.5-6.5 us/occ XLA overhead.
    if (
        use_adaptive_c1024
        and cfg.duo_sink_tokens == 0
        and not _uses_swabatch_group(
            cfg,
            one_block_per_seq=one_block_per_seq,
            decode_query_size=decode_query_size,
            kv_pack_dense2=kv_pack_dense2,
            probe=probe,
            b_tokens=b_tokens,
            max_num_seqs=max_num_seqs,
        )
        and not (
            cfg.loop_kind in ("stream0b", "swafast2")
            and cfg.max_ring_pages <= (1024 // page_size)
            and one_block_per_seq
        )
    ):
        short_loop = (
            "swabatch"
            if ((sliding_window is not None or cfg.batch_full) and _is_w8_enabled(mode_str))
            else (
                "w7auto"
                if (sliding_window is None and cfg.fine_gears)
                else "stream0b"
            )
        )
        short_cfg = DecodeFastConfig(
            num_slots=4,
            chunk_sz=1024,
            loop_kind=short_loop,
            max_ring_pages=1024 // page_size,
            coalesce_dma=cfg.coalesce_dma if cfg.fine_gears else False,
            in_vmem_pack2=cfg.in_vmem_pack2,
            lazy_slot_zero=cfg.lazy_slot_zero if cfg.fine_gears else False,
            pv_bf16=cfg.pv_bf16,
            page_reduce=cfg.page_reduce,
            fp8_dots=cfg.fp8_dots,
            hoist_new_kv=cfg.hoist_new_kv,
            fine_gears=cfg.fine_gears,
            batch_full=cfg.batch_full,
            u4_flat=cfg.u4_flat,
            gear_4k=cfg.gear_4k,
            fold_128=cfg.fold_128,
            fold_col=cfg.fold_col,
            no_mask0=cfg.no_mask0,
        )
        active_mask = jnp.arange(max_num_seqs) < jnp.clip(
            distribution[0], 0, max_num_seqs
        )
        max_kv = jnp.max(jnp.where(active_mask, kv_lens, 0))
        branch_idx = (
            (max_kv - (1 if decode_query_size == 1 else 0)) > 1024
        ).astype(jnp.int32)
        return lax.switch(
            branch_idx,
            (
                lambda: _run_cfg(short_cfg, True),
                lambda: _run_cfg(cfg, one_block_per_seq),
            ),
        )
    return _run_cfg(cfg, one_block_per_seq)
