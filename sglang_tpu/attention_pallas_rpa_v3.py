# SPDX-License-Identifier: Apache-2.0
"""Pallas v3 ragged-paged-attention backend for the TPU torch_tpu platform.

Thin wrapper over :class:`BaseTpuPallasRpaAttnBackend` (see
``attention_pallas_rpa_base``) selecting the JAX/Pallas v3 kernel
(``sglang_tpu.attention.pallas.ragged_paged_attention_v3``). Selected via
``--attention-backend pallas_tpu_rpa_v3`` (the TPU platform default). Supports
attention sinks, bidirectional (``ENCODER_ONLY``) layers, and EAGLE speculative decoding (TARGET_VERIFY,
DRAFT_EXTEND_V2, multi-step draft decode). Target verification and the
decode-phase draft extension run on the kernel's DECODE range with a static
``decode_query_size``.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_pallas_rpa_base for why torch_tpu's jax_op needs real annotations).

import dataclasses
import functools
import logging
import os
from typing import Optional

import torch

from sglang_tpu.attention_pallas_rpa_base import (
    BaseTpuPallasRpaAttnBackend,
    PallasForwardMetadata,
    RpaKernelSpec,
    _build_pallas_kernel_op,
    _fused_kv_operands,
    _fused_quest_k_summary_operand,
    _get_pallas_kernel_ksum_op,
    _pool_kv_pack_heads,
    _quest_ksum_op_and_operand,
    _unpack_out_heads,
    _with_quest_rpa_mode,
    _zero_inactive_rpa_rows,
)
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

__all__ = [
    "PallasForwardMetadata",
    "TpuPallasRpaV3AttnBackend",
]

# Atomic kill switch for W9=0 TP=16 <=8K Full-Attn 4-pair 12-slice fused QE (`nomk_full_4p12`).
_ENABLE_W9_OFF_TP16_FULL_4P12 = True
# Atomic kill switch for W9=0 TP=16 <=16K Full-Attn 4-pair 16-slice fused QE (`nomk_full_4p16`).
_ENABLE_W9_OFF_TP16_FULL_4P16 = True
# Atomic kill switch for W9=0 TP=16 <=32K Full-Attn 4-pair 24-slice fused QE (`nomk_full_4p24`).
_ENABLE_W9_OFF_TP16_FULL_4P24 = True
# Atomic kill switch for W9=0 TP=16 SWA-2048 short-window fused QE (`sw_short_v2`).
_ENABLE_W9_OFF_SWA_SHORT_V2 = True
# Atomic kill switch for W9=0 TP=16 SWA-2048 2-stage ring (`s2`, discard `mixed_s3`).
_ENABLE_W9_OFF_SWA_S2 = True
# Atomic kill switch for W9=0 TP=8 dense2 long-context (>32K) bq=4096 + staged_qo.
_ENABLE_W9_OFF_TP8_LC_BQ4096 = True
# Atomic kill switch for W9=0 TP=8 dense2 long-context (>32K, >=8K Q) bq=8192 + bkv=2048 + s2 + staged_qo.
_ENABLE_W9_OFF_TP8_LC_BQ8192_BKV2048 = True
# Atomic kill switch for W9=0 TP=8 dense2 long-context (>32K, 4K..8K Q) bq=4096 + bkv=2048 + s2 + staged_qo.
_ENABLE_W9_OFF_TP8_LC_BQ4096_BKV2048 = True
# Atomic kill switch for W9=0 SWA-2048 fused query-epilogue (`sw2048_fuse`).
_ENABLE_W9_OFF_SW2048_FUSE = True
# Atomic kill switch for W9=0 TP=16 SWA-2048 VMEM mask staging (`sw10_vmem`).
_ENABLE_W9_OFF_SWA_NOMK_SW10_VMEM = True
# Atomic kill switch for W9=0 TP=8 dense2 <=32K Full-Attn K/V 2x-reuse (`nomk_k2`).
_ENABLE_W9_OFF_FULL_NOMK_K2 = True
# Atomic kill switch for W9=0 TP=8 dense2 16K Full-Attn bkv=4096.
_ENABLE_W9_OFF_TP8_16K_BKV4096 = True
# Atomic kill switch for W9=0 TP=16 SWA-2048 unaligned/tail 1-pair VREG accumulators (`sw10_1p_vreg`).
_ENABLE_W9_OFF_SWA_1P_VREG = True
# Atomic kill switch for W9=0 TP=16 <=32K Full-Attn bkv=4096.
_ENABLE_W9_OFF_TP16_16K_BKV4096 = True
# Atomic kill switch for lowering W9=0 <=32K Full-Attn bkv=4096 threshold from 16K to 8K cap.
_ENABLE_W9_OFF_FULL_8K_BKV4096 = True
# Atomic kill switch for lowering W9=0 <=32K Full-Attn bkv=4096 threshold from 8K to 4K cap.
_ENABLE_W9_OFF_FULL_4K_BKV4096 = True
# Atomic kill switch for W9=0 <=32K Full-Attn bkv=4096 s2 (discard mixed_s3).
_ENABLE_W9_OFF_FULL_BKV4K_S2 = True
# Atomic kill switch for W9=0 TP=16 long-context (>32K) bq=8192/4096 + staged_qo.
_ENABLE_W9_OFF_TP16_LC_BQ8192 = True
# Atomic kill switch for W9=0 TP=16 long-context (>32K) bkv=8192 + s2.
_ENABLE_W9_OFF_TP16_LC_BKV8192_S2 = True
# Atomic kill switch for W9=0 SWA-2048 unaligned/tail fused QE (`nomk_sw10`).
_ENABLE_W9_OFF_SWA_NOMK_SW10 = True
# Atomic kill switch for W9=0 TP=16 bd4 Full-Attn bounded-unroll unpack (`bd4_up4`).
_ENABLE_W9_OFF_TP16_BD4_UP4 = True


def _import_v3_kernel():
    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        ragged_paged_attention,
    )

    return ragged_paged_attention


_STATIONARY_Q_V2_MODES = (
    "m0_ring",
    "m0_f32e",
    "m0_ring_fuse",
    "m0_f32e_fuse",
)
_STATIONARY_Q_M0_MODES = ("m0", *_STATIONARY_Q_V2_MODES)
_STATIONARY_Q_MODES = (*_STATIONARY_Q_M0_MODES, "pilot")


def _env_block_sizes(full_env, sw_env, sliding_window):
    """The layer kind's "bq,bkv,bq_c,bkv_c" env as an int tuple, None when unset."""
    value = (sw_env if sliding_window else full_env).get()
    return tuple(int(x) for x in value.split(",")) if value else None


def _pool_kv_pack_dense2(pool) -> bool:
    """True when the fused pool packs 2 FP8 tokens per 32-bit row (``kv_pack_dense2``)."""
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

    pools = (
        (pool.full_kv_pool, pool.swa_kv_pool)
        if isinstance(pool, SWAKVPool)
        else (pool,)
    )
    flags = {
        bool(getattr(p, "kv_pack_dense2", False))
        if isinstance(p, TpuFusedMHATokenToKVPool)
        else False
        for p in pools
    }
    if len(flags) != 1:
        raise NotImplementedError(
            f"SWA sub-pools set kv_pack_dense2 differently: {flags}"
        )
    return flags.pop()


def _pool_kv_pack_bd4(pool) -> bool:
    """True when the fused pool packs 4 TP=16 FP8 tokens per 32-bit row (``kv_pack_bd4``)."""
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

    pools = (
        (pool.full_kv_pool, pool.swa_kv_pool)
        if isinstance(pool, SWAKVPool)
        else (pool,)
    )
    flags = {
        bool(getattr(p, "kv_pack_bd4", False))
        if isinstance(p, TpuFusedMHATokenToKVPool)
        else False
        for p in pools
    }
    if len(flags) != 1:
        raise NotImplementedError(
            f"SWA sub-pools set kv_pack_bd4 differently: {flags}"
        )
    return flags.pop()


def _pool_is_tp16_sq_64(pool) -> bool:
    """True when the fused pool holds 1 local KV head of dim 64 (Muse TP=16)."""
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

    pools = (
        (pool.full_kv_pool, pool.swa_kv_pool)
        if isinstance(pool, SWAKVPool)
        else (pool,)
    )
    return bool(pools) and all(
        isinstance(p, TpuFusedMHATokenToKVPool)
        and getattr(p, "kv_pack_heads", 1) == 1
        and getattr(p, "head_num", 0) == 1
        and getattr(p, "head_dim", 0) == 64
        for p in pools
    )


def _invoke_v3_kernel(
    jax_rpa,
    *,
    queries,
    keys,
    values,
    kv_cache_fused,
    kv_lens,
    page_indices,
    cu_q_lens,
    cu_kv_lens,
    distribution,
    attention_sink,
    sm_scale,
    sliding_window,
    soft_cap,
    k_scale,
    v_scale,
    decode_query_size=1,
    use_causal_mask=True,
    fused_out_pack=1,
    prepared_inputs=False,
    skip_decode=False,
    a3_out_layout=False,
    a3_out_norm_eps=None,
    a3_out_fp8_mult=None,
    skip_mixed=False,
    decode_out_norm_eps=None,
    decode_gate_in_values=False,
    decode_tp16_prepared=False,
    kv_pack_dense2=False,
    kv_pack_bd4=False,
    topk_slices_override=None,
    k_summary=None,
    l61_decode_fast=False,
):
    extra = {}
    long_prefill_tiles = False
    q_shape = getattr(queries, "shape", ()) if queries is not None else ()
    is_tp16_q = (
        (
            len(q_shape) == 5
            and q_shape[0] == 1
            and (q_shape[2] * q_shape[3]) == 8
            and q_shape[4] == 128
        )
        or (len(q_shape) == 3 and q_shape[1] == 8 and q_shape[2] == 64)
        or (prepared_inputs and len(q_shape) == 2 and q_shape[1] == 512)
    )
    bd4_env = getattr(envs, "SGLANG_TPU_KV_PACK_BD4", None)
    use_bd4 = bool(
        kv_pack_bd4
        or (
            bd4_env is not None
            and bd4_env.get()
            and is_tp16_q
            and kv_cache_fused is not None
            and len(kv_cache_fused.shape) == 5
            and kv_cache_fused.shape[1] >= 4
            and kv_cache_fused.shape[2:] == (1, 4, 128)
        )
    )
    dense2_env = getattr(envs, "SGLANG_TPU_KV_PACK_DENSE2", None)
    use_dense2 = (not use_bd4) and bool(
        kv_pack_dense2
        or (
            dense2_env is not None
            and dense2_env.get()
            and kv_cache_fused is not None
            and len(kv_cache_fused.shape) == 5
            and kv_cache_fused.shape[1] >= 8
            and kv_cache_fused.shape[2:] == (1, 4, 128)
        )
    )
    logical_page_size = (
        kv_cache_fused.shape[1] * 4
        if (use_bd4 and kv_cache_fused is not None)
        else (
            kv_cache_fused.shape[1] * 2
            if (use_dense2 and kv_cache_fused is not None)
            else (kv_cache_fused.shape[1] if kv_cache_fused is not None else 128)
        )
    )
    if use_bd4:
        extra["_kv_pack_bd4"] = True
    elif use_dense2:
        extra["_kv_pack_dense2"] = True
    allow_verify_q = decode_query_size == 1 or (
        decode_query_size > 1 and envs.SGLANG_TPU_MUSE_KERNEL_VERIFY_RPA_FAST.get()
    )
    if (
        envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.get()
        and sliding_window == 2048
        and allow_verify_q
    ):
        # Muse window-2048 decode (DECODE launch only): one 4096-key block instead
        # of two 2048 ones, measured 57.2->51.9 us at 16 seqs, 172->144 us at 64.
        extra["d_block_sizes"] = (decode_query_size, 4096, decode_query_size, 4096)
    decode_blocks = _env_block_sizes(
        envs.SGLANG_TPU_RPA_V3_DECODE_BLOCK_SIZES,
        envs.SGLANG_TPU_RPA_V3_DECODE_BLOCK_SIZES_SW,
        sliding_window,
    )
    if (
        envs.SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED.get()
        and sliding_window
        and allow_verify_q
    ):
        page_size = logical_page_size
        window_bkv = -(-(sliding_window + page_size - 1) // page_size) * page_size
        extra["d_block_sizes"] = (
            decode_query_size,
            window_bkv,
            decode_query_size,
            window_bkv,
        )
        extra["_decode_window_aligned_kv"] = True
    if decode_blocks and decode_query_size == 1:
        extra["d_block_sizes"] = decode_blocks
    if envs.SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL.get():
        extra["_decode_zero_kv_tail"] = True
    if envs.SGLANG_TPU_RPA_V3_DECODE_RING.get():
        extra["_decode_ring"] = envs.SGLANG_TPU_RPA_V3_DECODE_RING.get()
    decode_fast_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST", None)
    df_verify_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY", None)
    need_fused_post = decode_out_norm_eps is not None or decode_gate_in_values
    df_raw = decode_fast_env.get().strip() if decode_fast_env is not None else ""
    df_raw_toks = (
        set(df_raw.lower().replace(",", "_").replace("-", "_").split("_"))
        if df_raw
        else set()
    )
    allow_df_dq = decode_query_size == 1 or (
        2 <= decode_query_size <= 8
        and (
            need_fused_post
            or (df_verify_env is not None and df_verify_env.get())
            or bool(df_raw_toks & {"multiq", "verify"})
        )
    )
    if l61_decode_fast:
        df_val = (
            "tp16,w8,ring4k,c4096,pbf16,noadapt"
            if (use_bd4 or is_tp16_q)
            else "w8,ring4k,c4096,pbf16,noadapt"
        )
        if k_summary is not None:
            quest_top_k_env = getattr(envs, "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K", None)
            quest_top_k = (
                int(quest_top_k_env.get()) if quest_top_k_env is not None else 0
            )
            quest_subpage = None
            if quest_top_k <= 0:
                pq_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST", None)
                gk_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K", None)
                if pq_env is not None and pq_env.get() and gk_env is not None:
                    quest_top_k = int(gk_env.get())
                    quest_subpage = (
                        getattr(k_summary, "ndim", 0) == 3 and k_summary.shape[1] == 4
                    )
            df_val = _with_quest_rpa_mode(
                df_val,
                is_swa=(sliding_window is not None),
                quest_top_k=quest_top_k,
                quest_subpage=quest_subpage,
            )
        extra["_decode_fast"] = df_val
    elif allow_df_dq and (df_raw or need_fused_post):
        df_val = df_raw or "w7"
        w7_dec_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_W7", None)
        if (
            w7_dec_env is not None
            and w7_dec_env.get()
            and df_val.lower() in ("1", "true", "auto", "on", "v2", "2", "streamdyn")
        ):
            df_val = "w7"
        w8_dec_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_W8", None)
        if w8_dec_env is not None and w8_dec_env.get() and "w8" not in df_val.lower():
            df_val = f"{df_val}_w8"
        if decode_query_size > 1:
            vopts_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_VERIFY_OPTS", None)
            vopts_raw = vopts_env.get().strip() if vopts_env is not None else ""
            if vopts_raw:
                if vopts_raw.lower() == "auto":
                    vchunk = "c1024" if decode_query_size <= 4 else "c512"
                    vopts_raw = f"{vchunk},noz,pbf16,g4k,foldcol,noadapt,verify"
                df_val = f"{df_val},{vopts_raw}"
        adapt_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE", None)
        if (
            adapt_env is not None
            and adapt_env.get()
            and "adapt" not in df_val.lower()
            and "noadapt" not in df_val.lower()
        ):
            df_val = f"{df_val}_adapt"
        if k_summary is not None:
            quest_top_k_env = getattr(envs, "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K", None)
            quest_top_k = (
                int(quest_top_k_env.get()) if quest_top_k_env is not None else 0
            )
            df_val = _with_quest_rpa_mode(
                df_val,
                is_swa=(sliding_window is not None),
                quest_top_k=quest_top_k,
            )
        extra["_decode_fast"] = df_val
    probe_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_PROBE", None)
    if probe_env is not None and probe_env.get().strip():
        extra["_decode_probe"] = probe_env.get().strip().lower()
    mixed_blocks = _env_block_sizes(
        envs.SGLANG_TPU_RPA_V3_MIXED_BLOCK_SIZES,
        envs.SGLANG_TPU_RPA_V3_MIXED_BLOCK_SIZES_SW,
        sliding_window,
    )
    prefill_mode = envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.get().strip().lower()
    is_prepared = prepared_inputs or (
        queries is not None and getattr(queries, "ndim", 0) in (2, 5)
    )
    num_q_tokens = (
        0
        if queries is None
        else (
            queries.shape[1]
            if (is_prepared and getattr(queries, "ndim", 0) == 5)
            else queries.shape[0]
        )
    )
    w7_prefill_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS", None)
    w7_prefill_toks = (
        {
            t.strip()
            for t in w7_prefill_env.get().lower().replace(",", " ").split()
            if t.strip()
        }
        if w7_prefill_env is not None and w7_prefill_env.get().strip()
        else set()
    )
    lc_prefill_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS", None)
    lc_prefill_toks = (
        {
            t.strip()
            for t in lc_prefill_env.get().lower().replace(",", " ").split()
            if t.strip()
        }
        if lc_prefill_env is not None and lc_prefill_env.get().strip()
        else set()
    )
    raw_all_toks = w7_prefill_toks | lc_prefill_toks
    w9_prefill_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_W9", None)
    use_w9_preset = ("w9" in raw_all_toks) or bool(
        w9_prefill_env is not None and w9_prefill_env.get()
    )
    tp16_sq_env = getattr(envs, "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q", None)
    tp16_sq_explicit_env = os.environ.get("SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q")
    tp16_sq_env_on = True if tp16_sq_env is None else bool(tp16_sq_env.get())
    tp16_native_on = bool(envs.SGLANG_TPU_RPA_V3_TP16_NATIVE_PREFILL.get())
    a1_rpa_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT", None)
    allow_tp16_sq = "notp16_sq" not in raw_all_toks and (
        ("tp16_sq" in raw_all_toks)
        or bool(
            is_prepared
            and a1_rpa_env is not None
            and a1_rpa_env.get()
            and tp16_sq_env_on
        )
        or (
            tp16_sq_env_on
            and (
                use_w9_preset
                or is_prepared
                or tp16_sq_explicit_env is not None
                or not tp16_native_on
            )
        )
    )
    # stationary_q supports TP8 (16 Q / 2 packed KV) and opt-in TP16 (8 Q / 1 KV, d=64),
    # plus legacy TP16_NATIVE_PREFILL block-size routing when explicitly requested.
    is_tp8_sq_shape = False
    is_tp16_sq_shape = False
    is_tp16_legacy_native = False
    if queries is not None:
        if is_prepared:
            q_ndim = getattr(queries, "ndim", len(queries.shape))
            if q_ndim == 2:
                k_ndim = getattr(keys, "ndim", len(keys.shape)) if keys is not None else 0
                is_tp8_sq_shape = (
                    k_ndim == 2 and queries.shape[1] == 1024 and keys.shape[1] == 256
                )
                is_tp16_sq_shape = (
                    k_ndim == 2 and queries.shape[1] == 512 and keys.shape[1] == 128
                )
            else:
                is_tp8_sq_shape = (
                    q_ndim == 5
                    and queries.shape[0] == 1
                    and (queries.shape[2] * queries.shape[3]) == 16
                )
                is_tp16_sq_shape = (
                    q_ndim == 5
                    and queries.shape[0] == 1
                    and (queries.shape[2] * queries.shape[3]) == 8
                    and queries.shape[4] == 128
                )
        else:
            q_ndim = len(queries.shape)
            k_ndim = len(keys.shape) if keys is not None else 0
            is_tp8_sq_shape = (
                q_ndim == 3
                and k_ndim == 3
                and keys.shape[1] == 1
                and queries.shape[1] == 16
            )
            is_tp16_sq_shape = (
                q_ndim == 3
                and k_ndim == 3
                and keys.shape[1] == 1
                and queries.shape[1] == 8
                and queries.shape[2] == 64
            )
            is_tp16_legacy_native = (
                not allow_tp16_sq
                and envs.SGLANG_TPU_RPA_V3_TP16_NATIVE_PREFILL.get()
                and prefill_mode == "m0_ring_fuse"
                and q_ndim == 3
                and queries.shape[1:] == (8, 64)
                and k_ndim == 3
                and keys.shape[1:] == (1, 64)
            )
    is_sq_head_shape = (
        is_tp8_sq_shape
        or (allow_tp16_sq and is_tp16_sq_shape)
        or is_tp16_legacy_native
    )
    eff_skip_decode = bool(
        skip_decode
        or (
            is_prepared
            and not skip_mixed
            and envs.SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE.get()
        )
    )
    orig_num_q_tokens = num_q_tokens
    pad_short_tp16_sq = bool(
        eff_skip_decode
        and not skip_mixed
        and decode_query_size == 1
        and prefill_mode in _STATIONARY_Q_MODES
        and 0 < num_q_tokens < 256
        and allow_tp16_sq
        and is_tp16_sq_shape
        and soft_cap is None
        and attention_sink is None
    )
    is_mock_stub = False
    if pad_short_tp16_sq:
        import types

        pad_tok = 256 - orig_num_q_tokens
        is_mock_stub = isinstance(queries, types.SimpleNamespace)
        if is_mock_stub:
            q_sh = (
                (queries.shape[0], 256, *queries.shape[2:])
                if (is_prepared and len(queries.shape) == 5)
                else (256, *queries.shape[1:])
            )
            queries = types.SimpleNamespace(**{**vars(queries), "shape": q_sh})
            if isinstance(keys, types.SimpleNamespace) and hasattr(keys, "shape"):
                keys = types.SimpleNamespace(
                    **{**vars(keys), "shape": (256, *keys.shape[1:])}
                )
            if isinstance(values, types.SimpleNamespace) and hasattr(values, "shape"):
                values = types.SimpleNamespace(
                    **{**vars(values), "shape": (256, *values.shape[1:])}
                )
        else:
            import jax.numpy as jnp

            if is_prepared and queries.ndim == 5:
                queries = jnp.pad(
                    queries, ((0, 0), (0, pad_tok), (0, 0), (0, 0), (0, 0))
                )
            elif is_prepared and queries.ndim == 2:
                queries = jnp.pad(queries, ((0, pad_tok), (0, 0)))
            else:
                assert queries.ndim == 3, f"Expected 3D unprepared queries, got {queries.shape}"
                queries = jnp.pad(queries, ((0, pad_tok), (0, 0), (0, 0)))
            if keys is not None:
                keys = jnp.pad(
                    keys, ((0, pad_tok), *((0, 0) for _ in range(keys.ndim - 1)))
                )
            if values is not None:
                values = jnp.pad(
                    values,
                    ((0, pad_tok), *((0, 0) for _ in range(values.ndim - 1))),
                )
        num_q_tokens = 256
    use_stationary_q_prefill = (
        not skip_mixed
        and prefill_mode in _STATIONARY_Q_MODES
        and num_q_tokens >= 256
        and is_sq_head_shape
        and soft_cap is None
        and attention_sink is None
    )
    if use_stationary_q_prefill:
        sq_blocks_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES", None
        )
        sq_blocks_sw_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW", None
        )
        stationary_q_blocks = (
            _env_block_sizes(sq_blocks_env, sq_blocks_sw_env, sliding_window)
            if (sq_blocks_env is not None and sq_blocks_sw_env is not None)
            else None
        )
        if stationary_q_blocks and pad_short_tp16_sq and stationary_q_blocks[0] > 256:
            stationary_q_blocks = (
                256,
                stationary_q_blocks[1],
                min(stationary_q_blocks[2], 256),
                *stationary_q_blocks[3:],
            )
        per_seq_kv_capacity = 0
        if (
            page_indices is not None
            and kv_lens is not None
            and kv_cache_fused is not None
            and getattr(kv_lens, "shape", (0,)) > (0,)
        ):
            pages_per_seq = page_indices.shape[0] // kv_lens.shape[0]
            per_seq_kv_capacity = pages_per_seq * logical_page_size
        is_lc_full = (
            sliding_window is None
            and not is_tp16_legacy_native
            and prefill_mode in _STATIONARY_Q_M0_MODES
            and per_seq_kv_capacity > 32768
        )
        # Under w9 / scope_lc, keep LC_OPTS scoped to Full-Attn >32K so LC mrb1/vreg_acc1
        # never bleed onto SWA layers, while keeping default-OFF identical to cand_w9_base.
        scoped_lc_toks = (
            lc_prefill_toks
            if (is_lc_full or not (use_w9_preset or "scope_lc" in raw_all_toks))
            else {
                t
                for t in lc_prefill_toks
                if t.startswith("sw_") or t in ("w7", "w8", "w9", "tp16_sq")
            }
        )
        all_prefill_toks = w7_prefill_toks | scoped_lc_toks
        use_w8_preset = ("w8" in all_prefill_toks) and not use_w9_preset
        use_w7_preset = ("w7" in all_prefill_toks) or use_w8_preset or use_w9_preset
        use_w9_full_bf16 = (
            use_w9_preset
            and sliding_window is None
            and "nofull_fp8_qk" in raw_all_toks
        )
        is_tp16_sq_target = bool(allow_tp16_sq and is_tp16_sq_shape)
        raw_ptk_for_lc = (
            int(topk_slices_override)
            if topk_slices_override is not None
            else int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.get())
        )
        is_dense_lc_tp16 = bool(is_tp16_sq_target and raw_ptk_for_lc == 0)
        eff_lc_toks = set(lc_prefill_toks)
        if use_w9_preset and is_lc_full:
            if not (eff_lc_toks & {"bq1024", "bq2048", "bq4096", "bq8192"}):
                eff_lc_toks.add(
                    "bq8192"
                    if (
                        is_dense_lc_tp16
                        and "bkv4096" not in eff_lc_toks
                        and "bkv32768" not in eff_lc_toks
                        and "bkv32k" not in eff_lc_toks
                    )
                    else "bq4096"
                )
            tp8_bq8k = (
                not is_tp16_sq_target
                and "bq8192" in eff_lc_toks
                and num_q_tokens >= 8192
            )
            if not (
                eff_lc_toks
                & {
                    "bkv4096",
                    "bkv8192",
                    "bkv16384",
                    "bkv16k",
                    "bkv32768",
                    "bkv32k",
                    "nobkv8192",
                }
            ) and not tp8_bq8k:
                # TP=8 LC Full <=192K avoids the >4096KB IMEM cliff with bkv=4096.
                if (not is_tp16_sq_target) and per_seq_kv_capacity <= 196608:
                    eff_lc_toks.add("bkv4096")
                else:
                    eff_lc_toks.add("bkv8192")
            if not (eff_lc_toks & {"s3", "mixed_s3"}):
                eff_lc_toks.add("s2")
            if "noprefix_fast" not in eff_lc_toks:
                eff_lc_toks.add("prefix_fast")
            if "nostaged_qo" not in eff_lc_toks:
                eff_lc_toks.add("staged_qo")
            has_non8k_bkv = bool(
                eff_lc_toks
                & {
                    "bkv4096",
                    "bkv16384",
                    "bkv16k",
                    "bkv32768",
                    "bkv32k",
                    "nobkv8192",
                }
            )
            if (
                (
                    not is_tp16_sq_target
                    or (
                        is_dense_lc_tp16
                        and not has_non8k_bkv
                        and "nostaged_qo" not in eff_lc_toks
                    )
                )
                and "nogqa8" not in eff_lc_toks
                and "nogqa8" not in raw_all_toks
                and "full_nogqa8" not in raw_all_toks
            ):
                eff_lc_toks.add("gqa8")
        if (
            _ENABLE_W9_OFF_TP8_LC_BQ4096
            and not use_w9_preset
            and is_lc_full
            and is_tp8_sq_shape
            and use_dense2
            and not use_bd4
            and "nobq4096" not in raw_all_toks
            and "nobq4096" not in eff_lc_toks
            and not (
                eff_lc_toks
                & {"bq256", "bq512", "bq1024", "bq2048", "bq4096", "bq8192"}
            )
            and "full_bq512" not in all_prefill_toks
            and "full_bq1024" not in all_prefill_toks
        ):
            no_explicit_bkv_b2k = (
                "nobkv2048" not in raw_all_toks
                and "nobkv2048" not in eff_lc_toks
                and "nobkv2k" not in raw_all_toks
                and "nobkv2k" not in eff_lc_toks
                and not (
                    eff_lc_toks
                    & {
                        "bkv2048",
                        "bkv2k",
                        "bkv4096",
                        "bkv8192",
                        "bkv16384",
                        "bkv16k",
                        "bkv32768",
                        "bkv32k",
                    }
                )
            )
            use_tp8_lc_b8k_b2k = (
                _ENABLE_W9_OFF_TP8_LC_BQ8192_BKV2048
                and num_q_tokens >= 8192
                and "nobq8192" not in raw_all_toks
                and "nobq8192" not in eff_lc_toks
                and no_explicit_bkv_b2k
            )
            use_tp8_lc_b4k_b2k = (
                _ENABLE_W9_OFF_TP8_LC_BQ4096_BKV2048
                and not use_tp8_lc_b8k_b2k
                and num_q_tokens >= 4096
                and no_explicit_bkv_b2k
            )
            if use_tp8_lc_b8k_b2k:
                eff_lc_toks.add("bq8192")
                eff_lc_toks.add("bkv2048")
                if not (
                    (eff_lc_toks | raw_all_toks) & {"s3", "mixed_s3", "nos2"}
                ):
                    eff_lc_toks.add("s2")
            else:
                eff_lc_toks.add("bq4096")
                if use_tp8_lc_b4k_b2k:
                    eff_lc_toks.add("bkv2048")
                    if not (
                        (eff_lc_toks | raw_all_toks) & {"s3", "mixed_s3", "nos2"}
                    ):
                        eff_lc_toks.add("s2")
            if (
                num_q_tokens >= 1024
                and "nostaged_qo" not in eff_lc_toks
                and "nostaged_qo" not in raw_all_toks
            ):
                eff_lc_toks.add("staged_qo")
        if (
            _ENABLE_W9_OFF_TP16_LC_BQ8192
            and not use_w9_preset
            and is_lc_full
            and is_dense_lc_tp16
            and "nobq8192" not in raw_all_toks
            and "nobq8192" not in eff_lc_toks
            and "nobq4096" not in raw_all_toks
            and "nobq4096" not in eff_lc_toks
            and not (
                eff_lc_toks
                & {"bq256", "bq512", "bq1024", "bq2048", "bq4096", "bq8192"}
            )
            and "full_bq512" not in all_prefill_toks
            and "full_bq1024" not in all_prefill_toks
        ):
            eff_lc_toks.add("bq8192")
            if (
                num_q_tokens >= 1024
                and "nostaged_qo" not in eff_lc_toks
                and "nostaged_qo" not in raw_all_toks
            ):
                eff_lc_toks.add("staged_qo")
        if (
            _ENABLE_W9_OFF_TP16_LC_BKV8192_S2
            and not use_w9_preset
            and is_lc_full
            and is_dense_lc_tp16
            and use_bd4
            and num_q_tokens >= 1024
            and "nobkv8192" not in raw_all_toks
            and "nobkv8192" not in eff_lc_toks
            and "nobkv8k" not in raw_all_toks
            and "nobkv8k" not in eff_lc_toks
            and not (
                eff_lc_toks
                & {
                    "bkv2048",
                    "bkv2k",
                    "bkv4096",
                    "bkv8192",
                    "bkv16384",
                    "bkv16k",
                    "bkv32768",
                    "bkv32k",
                }
            )
            and "full_bkv4k" not in all_prefill_toks
            and "full_bkv2048" not in raw_all_toks
            and "full_bq512" not in all_prefill_toks
            and "full_bq1024" not in all_prefill_toks
        ):
            eff_lc_toks.add("bkv8192")
            if not (
                (eff_lc_toks | raw_all_toks) & {"s3", "mixed_s3", "nos2"}
            ):
                eff_lc_toks.add("s2")
        if stationary_q_blocks:
            bq_sz = stationary_q_blocks[0]
            extra["m_block_sizes"] = stationary_q_blocks
        else:
            if prefill_mode in _STATIONARY_Q_V2_MODES:
                bq_sz = (
                    512
                    if (
                        (
                            (
                                sliding_window is None
                                and (
                                    per_seq_kv_capacity > 32768
                                    or "full_bq512" in all_prefill_toks
                                    or (use_w7_preset and not use_w9_full_bf16)
                                )
                            )
                            or (
                                sliding_window is not None
                                and "sw_bq512" in all_prefill_toks
                            )
                        )
                        and num_q_tokens >= 512
                    )
                    else 256
                )
            else:
                bq_sz = 512 if num_q_tokens >= 512 else 256
            if (
                sliding_window is None
                and "full_bq1024" in all_prefill_toks
                and num_q_tokens >= 1024
            ):
                bq_sz = 1024
            if is_lc_full:
                if "bq8192" in eff_lc_toks and num_q_tokens >= 8192:
                    bq_sz = 8192
                elif (
                    "bq4096" in eff_lc_toks or "bq8192" in eff_lc_toks
                ) and num_q_tokens >= 4096:
                    bq_sz = 4096
                elif (
                    "bq2048" in eff_lc_toks
                    or "bq4096" in eff_lc_toks
                    or "bq8192" in eff_lc_toks
                ) and num_q_tokens >= 2048:
                    bq_sz = 2048
                elif (
                    "bq1024" in eff_lc_toks
                    or "bq2048" in eff_lc_toks
                    or "bq4096" in eff_lc_toks
                    or "bq8192" in eff_lc_toks
                ) and num_q_tokens >= 1024:
                    bq_sz = 1024
            if (
                is_lc_full
                and ("bkv32768" in eff_lc_toks or "bkv32k" in eff_lc_toks)
                and (use_dense2 or use_bd4 or is_tp16_sq_target)
                and num_q_tokens >= 512
            ):
                bkv_sz = 32768
                if bq_sz > 4096 and not (
                    is_tp16_sq_target
                    and queries is not None
                    and "float8_e4m3fn" in str(queries.dtype)
                ):
                    bq_sz = 4096
            elif (
                is_lc_full
                and (
                    "bkv16384" in eff_lc_toks
                    or "bkv16k" in eff_lc_toks
                    or "bkv32768" in eff_lc_toks
                    or "bkv32k" in eff_lc_toks
                )
                and num_q_tokens >= 512
            ):
                bkv_sz = 16384
            elif is_lc_full and "bkv8192" in eff_lc_toks and num_q_tokens >= 512:
                bkv_sz = 8192
            elif (
                is_lc_full
                and ("bkv2048" in eff_lc_toks or "bkv2k" in eff_lc_toks)
                and num_q_tokens >= 512
            ):
                bkv_sz = 2048
            elif (
                sliding_window is None
                and prefill_mode in _STATIONARY_Q_M0_MODES
                and num_q_tokens >= 512
                and (
                    num_q_tokens >= 16384
                    or per_seq_kv_capacity > 18432
                    or (
                        (
                            (
                                _ENABLE_W9_OFF_TP8_16K_BKV4096
                                and is_tp8_sq_shape
                                and use_dense2
                                and not use_bd4
                            )
                            or (
                                _ENABLE_W9_OFF_TP16_16K_BKV4096
                                and is_tp16_sq_target
                            )
                        )
                        and not use_w9_preset
                        and not is_lc_full
                        and per_seq_kv_capacity >= (
                            4096
                            if _ENABLE_W9_OFF_FULL_4K_BKV4096
                            else (
                                8192
                                if _ENABLE_W9_OFF_FULL_8K_BKV4096
                                else 16384
                            )
                        )
                        and num_q_tokens >= 4096
                        and "nobkv4096" not in raw_all_toks
                        and "nobkv4k" not in raw_all_toks
                        and "full_nobkv4k" not in raw_all_toks
                    )
                    or "full_bkv4k" in all_prefill_toks
                    or use_w7_preset
                )
            ):
                bkv_sz = 4096
            else:
                bkv_sz = 2048
            bkv_csz = max(256, logical_page_size)
            bkv_sz = max(bkv_sz, bkv_csz)
            if is_lc_full and not is_tp16_sq_target and bq_sz >= 8192 and bkv_sz >= 8192:
                raise ValueError(
                    f"TP=8 LC RPAm (bq_sz={bq_sz}, bkv_sz={bkv_sz}) exceeds 64 MiB VMEM; "
                    "use bq4096 or bkv4096 on TP=8."
                )
            extra["m_block_sizes"] = (bq_sz, bkv_sz, 256, bkv_csz)
        prefill_opts = {
            f"stationary_q_{prefill_mode}",
            "skip_empty_cdma",
            "mixed_s3",
        }
        if allow_tp16_sq and is_tp16_sq_shape:
            prefill_opts.add("tp16_sq")
        if (
            (is_lc_full and "s2" in eff_lc_toks)
            or (
                sliding_window is None
                and not is_lc_full
                and "full_s2" in raw_all_toks
            )
            or (
                _ENABLE_W9_OFF_FULL_BKV4K_S2
                and not use_w9_preset
                and sliding_window is None
                and not is_lc_full
                and prefill_mode in _STATIONARY_Q_M0_MODES
                and (
                    (is_tp8_sq_shape and use_dense2 and not use_bd4)
                    or is_tp16_sq_target
                )
                and extra.get("m_block_sizes", (0, 0))[1] >= 4096
                and not (raw_all_toks & {"s3", "mixed_s3", "nos2", "full_s3"})
            )
        ):
            prefill_opts.discard("mixed_s3")
        if is_lc_full and "prefix_fast" in eff_lc_toks:
            prefill_opts.add("prefix_fast")
        if is_lc_full and (
            "staged_qo" in eff_lc_toks
            or (bq_sz >= 4096 and "nostaged_qo" not in eff_lc_toks)
        ):
            prefill_opts.add("staged_qo")
        if is_lc_full and "gqa8" in eff_lc_toks:
            prefill_opts.add("gqa8")
        if is_lc_full and "sb_od" in all_prefill_toks:
            prefill_opts.add("sb_od")
        if use_w7_preset and sliding_window is not None:
            prefill_opts.update(("fp8_qk", "mrb3"))
        if use_w8_preset and sliding_window is not None:
            prefill_opts.update(("vreg_acc", "sw_short_fuse"))
        if use_w9_preset:
            if "nofp8_qk" not in raw_all_toks and (
                sliding_window is not None
                or "nofull_fp8_qk" not in raw_all_toks
            ):
                prefill_opts.add("fp8_qk")
            if not use_w9_full_bf16:
                if "nobf16_pop" not in raw_all_toks:
                    prefill_opts.add("bf16_pop")
                if "nosub8_l" not in raw_all_toks:
                    prefill_opts.add("sub8_l")
            if sliding_window is not None:
                if sliding_window == 2048 and "nosw2048_fuse" not in raw_all_toks:
                    prefill_opts.add("sw2048_fuse")
                if sliding_window == 2048 and "nosw_short_v2" not in raw_all_toks:
                    prefill_opts.add("sw_short_v2")
                if (
                    "sw_mk128" in raw_all_toks
                    or (
                        (
                            not (allow_tp16_sq and is_tp16_sq_shape)
                            or envs.SGLANG_TPU_RPA_V3_TP16_SWA_MK128.get()
                        )
                        and "nosw_mk128" not in raw_all_toks
                        and "nomk128" not in raw_all_toks
                    )
                ):
                    prefill_opts.add("mk128")
            elif use_w9_full_bf16:
                # Route W9+nofull_fp8_qk Full-Attn to the exact BF16 bq_256_256
                # staged_qo+gqa8 path rather than stripping fp8_qk off mk128.
                if not is_lc_full:
                    if (
                        "nostaged_qo" not in raw_all_toks
                        and "full_nostaged_qo" not in raw_all_toks
                    ):
                        prefill_opts.add("staged_qo")
                    if (
                        "nogqa8" not in raw_all_toks
                        and "full_nogqa8" not in raw_all_toks
                    ):
                        prefill_opts.add("gqa8")
            else:
                if "nomk128" not in raw_all_toks:
                    prefill_opts.add("mk128")
                if not is_lc_full and "noprefix_fast" not in raw_all_toks:
                    prefill_opts.add("prefix_fast")
            if "mk128" in prefill_opts:
                if "nola2" not in raw_all_toks:
                    prefill_opts.add("la2")
                if "nounroll_up" not in raw_all_toks:
                    prefill_opts.add("unroll_up")
        for w7_opt in (
            "fp8_kv",
            "fp8_qk",
            "fp8_qk_dyn",
            "fp8_qkpv",
            "fp8_qkpv_dyn",
            "fp8_qkpv_fast",
            "fp8_qkpv_s1",
            "fp8_qkpv_s0",
            "fp8_qkpv_norm",
            "gqa2_vreg",
            "gqa4_vreg",
            "vreg_acc",
            "vreg_acc1",
            "sw10_1p_vreg",
            "mk128",
            "gqa8",
            "sub8_l",
            "bf16_pop",
            "la2",
            "unroll_up",
            "sw_short_v2",
            "tp16_sq",
            "sw_short_fuse",
            "sw10_vmem",
            "tq_unroll",
            "mrb1",
            "mrb3",
            "mrb4",
            "nomk_full_4p12",
            "nomk_full_4p16",
            "nomk_full_4p24",
            "f32_exp",
            "staged_qo",
            "nomk_k2",
            "nomk_sw10",
            "bd4_up4",
            "bd4_up8",
        ):
            if w7_opt == "sw10_1p_vreg" and (
                not is_tp16_sq_target or sliding_window != 2048
            ):
                continue
            if w7_opt in all_prefill_toks:
                prefill_opts.add(w7_opt)
            if sliding_window is not None and f"sw_{w7_opt}" in all_prefill_toks:
                prefill_opts.add(w7_opt)
            if sliding_window is None and f"full_{w7_opt}" in all_prefill_toks:
                prefill_opts.add(w7_opt)
        # Keep unaligned-SWA fusion opt-in to avoid 62-layer cold-IMEM bloat.
        if (
            sliding_window in (2048, 2049)
            and "mk128" in prefill_opts
            and "nosw2048_fuse" not in raw_all_toks
            and "nosw_unalign_fuse" not in raw_all_toks
        ):
            if (
                "sw_unalign_fuse" in all_prefill_toks
                or "sw_sw_unalign_fuse" in all_prefill_toks
            ):
                prefill_opts.add("sw_unalign_fuse")
            if (
                (
                    "sw_tail_clamp" in all_prefill_toks
                    or "sw_sw_tail_clamp" in all_prefill_toks
                )
                and "nosw_tail_clamp" not in raw_all_toks
            ):
                prefill_opts.add("sw_tail_clamp")
        if sliding_window == 2048 and "sw_bkv1024" in all_prefill_toks:
            prefill_opts.add("sw_bkv1024")
        if "mk128" in prefill_opts:
            prefill_opts.difference_update(("vreg_acc", "vreg_acc1", "mrb1"))
        if "nogqa8" in all_prefill_toks:
            prefill_opts.discard("gqa8")
        if use_w9_full_bf16:
            prefill_opts.discard("fp8_qk")
        if (
            not (allow_tp16_sq and is_tp16_sq_shape)
            and envs.SGLANG_TPU_RPA_V3_TP16_NATIVE_PREFILL.get()
            and prefill_mode == "m0_ring_fuse"
            and not stationary_q_blocks
            and skip_decode
            and decode_query_size == 1
            and not is_prepared
            and use_causal_mask
            and queries.shape == (8192, 8, 64)
            and keys.shape == (8192, 1, 64)
            and str(queries.dtype) == "bfloat16"
            and str(kv_cache_fused.dtype) == "float8_e4m3fn"
            and logical_page_size == 128
            and sliding_window in (None, 2048, 2049)
        ):
            # Preserve 256-key softmax updates and their BF16 rounding boundaries.
            extra["m_block_sizes"] = (
                (512, 2048, 512, 256)
                if sliding_window is None
                else (256, 1024, 256, 256)
            )
            long_prefill_tiles = (
                sliding_window is None
                and per_seq_kv_capacity >= 65536 + 6144
                and attention_sink is None
                and soft_cap is None
                and envs.SGLANG_TPU_RPA_V3_TP16_LONG_PREFILL_TILES.get()
            )
            prefill_opts.update(("mask_skip", "visible_kv_tile"))
            if sm_scale == 0.125 and k_scale in (None, 1.0):
                prefill_opts.add("fold_scale")
        if sliding_window is None and prefill_mode in _STATIONARY_Q_M0_MODES:
            prefill_opts.add("bkv_full_unroll")
        sw2048_fuse_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_SW2048_FUSE", None)
        sw2048_fuse_explicit_off = (
            sw2048_fuse_env is not None
            and sw2048_fuse_env.is_set()
            and not sw2048_fuse_env.get()
        )
        if (
            sliding_window == 2048
            and not sw2048_fuse_explicit_off
            and "nosw2048_fuse" not in raw_all_toks
            and (
                (sw2048_fuse_env is not None and sw2048_fuse_env.get())
                or (
                    _ENABLE_W9_OFF_SW2048_FUSE
                    and not use_w9_preset
                    and prefill_mode in _STATIONARY_Q_V2_MODES
                    and (use_dense2 or use_bd4 or is_tp16_sq_target)
                )
            )
        ):
            prefill_opts.add("sw2048_fuse")
        if (
            _ENABLE_W9_OFF_FULL_NOMK_K2
            and not use_w9_preset
            and sliding_window is None
            and not is_lc_full
            and prefill_mode in _STATIONARY_Q_V2_MODES
            and is_tp8_sq_shape
            and use_dense2
            and not use_bd4
            and "mk128" not in prefill_opts
            and "staged_qo" not in prefill_opts
            and "nonomk_k2" not in raw_all_toks
            and "nofull_nomk_k2" not in raw_all_toks
        ):
            prefill_opts.add("nomk_k2")
        if (
            _ENABLE_W9_OFF_SWA_NOMK_SW10
            and not use_w9_preset
            and sliding_window == 2048
            and prefill_mode in _STATIONARY_Q_V2_MODES
            and (is_tp16_sq_target or use_bd4)
            and "sw2048_fuse" in prefill_opts
            and "mk128" not in prefill_opts
            and "staged_qo" not in prefill_opts
            and "fp8_qk_dyn" not in prefill_opts
            and "nonomk_sw10" not in raw_all_toks
            and "nosw2048_fuse" not in raw_all_toks
        ):
            prefill_opts.add("nomk_sw10")
        if (
            _ENABLE_W9_OFF_SWA_NOMK_SW10_VMEM
            and not use_w9_preset
            and sliding_window == 2048
            and (is_tp16_sq_target or use_bd4)
            and "nomk_sw10" in prefill_opts
            and "mk128" not in prefill_opts
            and "sw2048_fuse" in prefill_opts
            and "nosw10_vmem" not in raw_all_toks
        ):
            prefill_opts.add("sw10_vmem")
        raw_ptk = (
            int(topk_slices_override)
            if topk_slices_override is not None
            else int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.get())
        )
        static_sink_only_slices = -raw_ptk if raw_ptk < 0 else 0
        topk_slices = 0 if raw_ptk < 0 else raw_ptk
        topk_qstride = int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE.get())
        topk_fast_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST", None
        )
        topk_k_pair_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR", None
        )
        topk_k1_bq_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ", None
        )
        topk_sink_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES", None
        )
        topk_tail_local_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_TAIL_LOCAL", None
        )
        topk_global_k_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K", None
        )
        topk_quest_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST", None
        )
        topk_quest_intra_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST_INTRA", None
        )
        if (
            topk_slices > 0
            and is_lc_full
            and "prefix_fast" in prefill_opts
        ):
            if (
                is_tp16_sq_target
                and use_w9_preset
                and "nogqa8" not in eff_lc_toks
                and "nogqa8" not in raw_all_toks
                and "nogqa8" not in all_prefill_toks
                and "full_nogqa8" not in raw_all_toks
            ):
                prefill_opts.add("gqa8")
            extra["_prefill_topk_slices"] = topk_slices
            extra["_prefill_topk_qstride"] = topk_qstride
            topk_sink_val = (
                int(topk_sink_env.get()) if topk_sink_env is not None else 0
            )
            if topk_sink_val > 0:
                extra["_prefill_topk_sink_slices"] = topk_sink_val
            topk_tail_local_val = (
                int(topk_tail_local_env.get())
                if topk_tail_local_env is not None
                else 0
            )
            if topk_tail_local_val > 0:
                extra["_prefill_topk_tail_local"] = topk_tail_local_val
            topk_global_k_val = (
                int(topk_global_k_env.get())
                if topk_global_k_env is not None
                else 0
            )
            if topk_global_k_val > 0:
                extra["_prefill_topk_global_k"] = topk_global_k_val
            if topk_quest_env is not None and topk_quest_env.get():
                extra["_prefill_topk_quest"] = True
                if topk_quest_intra_env is not None:
                    extra["_prefill_topk_quest_intra"] = bool(
                        topk_quest_intra_env.get()
                    )
            if "kpool8" in eff_lc_toks:
                topk_kpool = 8
            elif "kpool4" in eff_lc_toks:
                topk_kpool = 4
            elif "kpool2" in eff_lc_toks:
                topk_kpool = 2
            elif (
                "kpool1" in eff_lc_toks
                or "nokpool" in eff_lc_toks
                or "kpool1" in raw_all_toks
                or "nokpool" in raw_all_toks
            ):
                topk_kpool = 1
            elif use_w9_preset and (
                per_seq_kv_capacity >= 131072
                or (topk_quest_intra_env is not None and topk_quest_intra_env.get())
            ):
                eff_bkv_sz = int(extra["m_block_sizes"][1])
                topk_quest_on = bool(extra.get("_prefill_topk_quest", False))
                topk_quest_intra_on = bool(
                    extra.get("_prefill_topk_quest_intra", False)
                )
                topk_kpool = (
                    8
                    if (
                        eff_bkv_sz == 16384
                        and (
                            is_tp16_sq_target
                            or not (topk_quest_on and topk_quest_intra_on)
                        )
                    )
                    else 4
                )
            else:
                topk_kpool = 1
            if topk_kpool > 1:
                extra["_prefill_topk_kpool"] = topk_kpool
            if topk_fast_env is not None and topk_fast_env.get():
                k_pair_val = (
                    int(topk_k_pair_env.get())
                    if topk_k_pair_env is not None
                    else 0
                )
                k1_bq_val = (
                    int(topk_k1_bq_env.get())
                    if topk_k1_bq_env is not None
                    else 0
                )
                extra["_prefill_topk_in_kernel"] = True
                extra["_prefill_topk_gqa_batch"] = (
                    8 if topk_qstride in (16, 32, 64) else 4
                )
                base_k_pair = (
                    8
                    if topk_qstride in (8, 16, 32, 64)
                    else (4 if topk_qstride == 4 else 2)
                )
                k_pair_cap = (
                    16
                    if (
                        is_tp16_sq_target
                        and topk_qstride in (16, 32)
                        and topk_kpool == 4
                    )
                    else 64
                )
                extra["_prefill_topk_k_pair"] = (
                    k_pair_val
                    if k_pair_val > 0
                    else min(k_pair_cap, base_k_pair * topk_kpool)
                )
                if k1_bq_val > 0:
                    extra["_prefill_topk_k1_bq"] = k1_bq_val
                elif topk_qstride in (16, 32, 64):
                    extra["_prefill_topk_k1_bq"] = (
                        49152 if is_tp16_sq_target else 24576
                    )
                elif topk_qstride in (4, 8):
                    extra["_prefill_topk_k1_bq"] = 16384
        elif (
            static_sink_only_slices > 0
            and is_lc_full
            and "prefix_fast" in prefill_opts
        ):
            if (
                is_tp16_sq_target
                and use_w9_preset
                and "nogqa8" not in eff_lc_toks
                and "nogqa8" not in raw_all_toks
                and "nogqa8" not in all_prefill_toks
                and "full_nogqa8" not in raw_all_toks
            ):
                prefill_opts.add("gqa8")
            extra["_prefill_topk_static_sink_slices"] = static_sink_only_slices
            topk_tail_local_val = (
                int(topk_tail_local_env.get())
                if topk_tail_local_env is not None
                else 0
            )
            if topk_tail_local_val > 0:
                extra["_prefill_topk_tail_local"] = topk_tail_local_val
        if (
            not use_w9_preset
            and sliding_window == 2048
            and (is_tp16_sq_target or use_bd4)
            and not is_tp8_sq_shape
            and "nomk_sw10" in prefill_opts
            and "sw2048_fuse" in prefill_opts
        ):
            if (
                _ENABLE_W9_OFF_SWA_SHORT_V2
                and "nosw_short_v2" not in raw_all_toks
            ):
                prefill_opts.add("sw_short_v2")
            if (
                _ENABLE_W9_OFF_SWA_S2
                and not (
                    raw_all_toks & {"s3", "mixed_s3", "nos2", "nosw_s2", "sw_s3"}
                )
            ):
                prefill_opts.discard("mixed_s3")
        if (
            not use_w9_preset
            and sliding_window is None
            and not is_lc_full
            and topk_slices == 0
            and static_sink_only_slices == 0
            and prefill_mode in _STATIONARY_Q_V2_MODES
            and (is_tp16_sq_target or use_bd4)
            and not is_tp8_sq_shape
            and "mk128" not in prefill_opts
            and "staged_qo" not in prefill_opts
            and "fp8_qk_dyn" not in prefill_opts
            and "fp8_qk" not in prefill_opts
        ):
            if not (
                prefill_opts
                & {"nomk_full_4p12", "nomk_full_4p16", "nomk_full_4p24"}
            ):
                allow_4p12 = (
                    _ENABLE_W9_OFF_TP16_FULL_4P12
                    and "nonomk_full_4p12" not in raw_all_toks
                    and "nofull_nomk_4p12" not in raw_all_toks
                )
                allow_4p16 = (
                    _ENABLE_W9_OFF_TP16_FULL_4P16
                    and "nonomk_full_4p16" not in raw_all_toks
                    and "nofull_nomk_4p16" not in raw_all_toks
                )
                allow_4p24 = (
                    _ENABLE_W9_OFF_TP16_FULL_4P24
                    and "nonomk_full_4p24" not in raw_all_toks
                    and "nofull_nomk_4p24" not in raw_all_toks
                )
                if per_seq_kv_capacity <= 8192:
                    order_4p = (
                        ("nomk_full_4p12", allow_4p12),
                        ("nomk_full_4p16", allow_4p16),
                        ("nomk_full_4p24", allow_4p24),
                    )
                elif per_seq_kv_capacity <= 16384:
                    order_4p = (
                        ("nomk_full_4p16", allow_4p16),
                        ("nomk_full_4p24", allow_4p24),
                        ("nomk_full_4p12", allow_4p12),
                    )
                else:
                    order_4p = (
                        ("nomk_full_4p24", allow_4p24),
                        ("nomk_full_4p16", allow_4p16),
                        ("nomk_full_4p12", allow_4p12),
                    )
                for opt_4p, ok_4p in order_4p:
                    if ok_4p:
                        prefill_opts.add(opt_4p)
                        break
    else:
        if mixed_blocks:
            extra["m_block_sizes"] = mixed_blocks
        prefill_opts = {
            opt
            for opt, env in (
                ("fold_scale", envs.SGLANG_TPU_RPA_V3_PREFILL_FOLD_SCALE),
                ("mask_skip", envs.SGLANG_TPU_RPA_V3_PREFILL_MASK_SKIP),
            )
            if env.get()
        }
    if eff_skip_decode:
        extra["_skip_decode"] = True
    if skip_mixed:
        extra["_skip_mixed"] = True
    if (
        use_stationary_q_prefill
        and _ENABLE_W9_OFF_SWA_1P_VREG
        and not use_w9_preset
        and "nomk_sw10" in prefill_opts
        and is_tp16_sq_target
        and "fp8_qk" not in prefill_opts
        and "fp8_qk_dyn" not in prefill_opts
        and not (raw_all_toks & {"nosw10_1p_vreg", "nosw10_1pvreg"})
    ):
        prefill_opts.add("sw10_1p_vreg")
        if (
            extra.get("m_block_sizes", (0, 0))[1] == 1024
            and not stationary_q_blocks
            and "sw_bkv1024" not in prefill_opts
            and not (
                raw_all_toks & {"sw_bkv1k", "sw_bkv1024", "sw_bkv1k_w9off"}
            )
        ):
            _bq_sw1, _, _bqc_sw1, _bkvc_sw1 = extra["m_block_sizes"]
            extra["m_block_sizes"] = (_bq_sw1, 2048, _bqc_sw1, _bkvc_sw1)
    if a3_out_layout != 0:
        if use_stationary_q_prefill and extra.get("_skip_decode", False):
            extra["_a3_out_layout"] = True
            if a3_out_norm_eps is not None:
                extra["_a3_out_norm_eps"] = float(a3_out_norm_eps)
                if a3_out_fp8_mult is not None:
                    extra["_a3_out_fp8_mult"] = float(a3_out_fp8_mult)
        else:
            fused_out_pack = a3_out_layout
    if (
        use_stationary_q_prefill
        and not stationary_q_blocks
        and prefill_mode in _STATIONARY_Q_V2_MODES
        and use_w9_preset
        and sliding_window == 2048
        and num_q_tokens >= 512
        and extra.get("_a3_out_layout", False)
        and "sw2048_fuse" in prefill_opts
        and "mk128" in prefill_opts
        and "fp8_qk_dyn" not in prefill_opts
        and "staged_qo" not in prefill_opts
        and "nosw_bq512" not in raw_all_toks
        and extra.get("m_block_sizes") is not None
        and extra["m_block_sizes"][0] == 256
    ):
        _, _bkv_sw, _bq_csz_sw, _bkv_csz_sw = extra["m_block_sizes"]
        extra["m_block_sizes"] = (512, _bkv_sw, _bq_csz_sw, _bkv_csz_sw)
    if (
        _ENABLE_W9_OFF_TP16_BD4_UP4
        and use_stationary_q_prefill
        and not stationary_q_blocks
        and not use_w9_preset
        and sliding_window is None
        and prefill_mode in _STATIONARY_Q_V2_MODES
        and use_bd4
        and not is_tp8_sq_shape
        and extra.get("m_block_sizes", (0, 0))[1] >= 4096
        and "mk128" not in prefill_opts
        and "fp8_qk_dyn" not in prefill_opts
        and "fp8_qk" not in prefill_opts
        and "bd4_up8" not in prefill_opts
        and "nobd4_up4" not in raw_all_toks
        and "nofull_bd4_up4" not in raw_all_toks
        and "full_nobd4_up4" not in raw_all_toks
    ):
        prefill_opts.add("bd4_up4")
    if prefill_opts:
        extra["_prefill_opts"] = frozenset(prefill_opts)
    if fused_out_pack != 1:
        extra["_fused_out_pack"] = fused_out_pack
    if prepared_inputs:
        extra["_prepared_inputs"] = True
    if decode_out_norm_eps is not None:
        extra["_decode_out_norm_eps"] = float(decode_out_norm_eps)
    if decode_gate_in_values:
        extra["_decode_gate_in_values"] = True
    if decode_tp16_prepared:
        extra["_decode_tp16_prepared"] = True
    if k_summary is not None:
        extra["k_summary"] = k_summary
    run = functools.partial(
        jax_rpa,
        queries,
        keys,
        values,
        kv_cache_fused,
        kv_lens,
        page_indices,
        cu_q_lens,
        cu_kv_lens,
        distribution,
        None,  # custom_mask
        attention_sink,
        causal=1 if use_causal_mask else 0,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        decode_query_size=decode_query_size,
        **extra,
    )

    if long_prefill_tiles:
        import jax
        import jax.numpy as jnp

        # Wider Q tiles amortize the long prefix scan. Keep the 512-row tile for
        # ragged batches and whenever rounding to 1024 would add padded Q work.
        live = cu_q_lens[1] - cu_q_lens[0]
        eligible = (
            (distribution[0] == 0)
            & (distribution[2] == 1)
            & (kv_lens[0] - live >= 65536)
            & (live >= 6144)
            & (2 * ((live + 1023) // 1024) == (live + 511) // 512)
        )
        tile = jnp.where(eligible, jnp.where(live % 2048 == 0, 2, 1), 0)
        lp_bkv_csz = max(256, logical_page_size)
        res = jax.lax.switch(
            tile,
            (
                run,
                functools.partial(run, m_block_sizes=(1024, 4096, 1024, lp_bkv_csz)),
                functools.partial(run, m_block_sizes=(2048, 4096, 2048, lp_bkv_csz)),
            ),
        )
    else:
        res = run()
    if pad_short_tp16_sq:
        if is_mock_stub:
            if isinstance(res, tuple) and len(res) in (2, 3) and hasattr(res[0], "__getitem__"):
                out_final = res[0]
                out_final = (
                    out_final[:, :orig_num_q_tokens]
                    if out_final.ndim == 5
                    else out_final[:orig_num_q_tokens]
                )
                return (out_final, *res[1:])
            return res
        assert isinstance(res, tuple) and len(res) in (2, 3), (
            f"Expected 2- or 3-tuple from jax_rpa, got {type(res)}"
        )
        out_final = res[0]
        out_final = (
            out_final[:, :orig_num_q_tokens]
            if out_final.ndim == 5
            else out_final[:orig_num_q_tokens]
        )
        tok_ax = 1 if out_final.ndim == 5 else 0
        assert out_final.shape[tok_ax] == orig_num_q_tokens
        return (out_final, *res[1:])
    if (
        l61_decode_fast
        and not is_mock_stub
        and (use_bd4 or is_tp16_q)
        and isinstance(res, tuple)
        and len(res) in (2, 3)
        and getattr(res[0], "ndim", 0) == 3
        and res[0].shape[1:] == (8, 64)
    ):
        res = (res[0].reshape(res[0].shape[0], 512), *res[1:])
    return res


RPA_V3_SPEC = RpaKernelSpec(
    op_name="sglang_tpu_pallas::ragged_paged_attention",
    import_kernel=_import_v3_kernel,
    invoke_kernel=_invoke_v3_kernel,
    supports_attention_sink=True,
    uses_cu_kv_lens=True,
    is_batched=False,
    supports_decode_query_size=True,
    supports_shared_decode=True,
)


def _fused_out_spec(pack: int) -> RpaKernelSpec:
    """RPA_V3_SPEC returning packed heads' own lanes (SGLANG_TPU_RPA_V3_PREFILL_FUSED_OUT)."""
    tag = f"pad{-pack}" if pack < 0 else str(pack)
    return dataclasses.replace(
        RPA_V3_SPEC,
        op_name=f"{RPA_V3_SPEC.op_name}_fused_out{tag}",
        invoke_kernel=functools.partial(_invoke_v3_kernel, fused_out_pack=pack),
        out_head_pack=abs(pack),
    )


def _prepared_spec(spec: RpaKernelSpec) -> RpaKernelSpec:
    """``spec`` taking q / merged kv already in the kernel's layout (SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT)."""
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_prepared",
        invoke_kernel=functools.partial(spec.invoke_kernel, prepared_inputs=True),
        prepared_inputs=True,
    )


def _prepared_a3_layout_spec(pack: int) -> RpaKernelSpec:
    """Prepared Stationary-Q RPA_V3_SPEC writing unpacked bf16[T, Hq * d] directly."""
    tag = f"pad{-pack}" if pack < 0 else str(pack)
    return dataclasses.replace(
        RPA_V3_SPEC,
        op_name=f"{RPA_V3_SPEC.op_name}_prepared_a3_layout{tag}",
        invoke_kernel=functools.partial(
            _invoke_v3_kernel,
            prepared_inputs=True,
            skip_decode=True,
            a3_out_layout=pack,
        ),
        out_head_pack=abs(pack),
        prepared_inputs=True,
    )


def _prepared_a3_norm_fp8_spec(
    pack: int, norm_eps: float, fp8_mult: float
) -> RpaKernelSpec:
    """Prepared Stationary-Q RPA_V3_SPEC emitting RMSNorm + static-FP8 [T, Hq * d]."""
    tag = f"pad{-pack}" if pack < 0 else str(pack)
    eps_tag = f"{norm_eps:g}".replace("-", "m").replace(".", "p")
    mult_tag = f"{fp8_mult:g}".replace("-", "m").replace(".", "p")
    return dataclasses.replace(
        RPA_V3_SPEC,
        op_name=(
            f"{RPA_V3_SPEC.op_name}_prepared_a3_layout{tag}_norm{eps_tag}_fp8m{mult_tag}"
        ),
        invoke_kernel=functools.partial(
            _invoke_v3_kernel,
            prepared_inputs=True,
            skip_decode=True,
            a3_out_layout=pack,
            a3_out_norm_eps=float(norm_eps),
            a3_out_fp8_mult=float(fp8_mult),
        ),
        out_head_pack=abs(pack),
        prepared_inputs=True,
        prepared_out_dtype=torch.float8_e4m3fn,
    )


def _skip_decode_spec(spec: RpaKernelSpec) -> RpaKernelSpec:
    """``spec`` skipping the 0-sequence DECODE sub-launch on pure extend forwards."""
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_skip_decode",
        invoke_kernel=functools.partial(spec.invoke_kernel, skip_decode=True),
    )


def _with_topk_slices(spec: RpaKernelSpec, ptk: int) -> RpaKernelSpec:
    """``spec`` overriding ``_prefill_topk_slices`` (or static sink ``< 0``) for one per-layer setting."""
    ptk_i = int(ptk)
    ptk_tag = f"ssink{-ptk_i}" if ptk_i < 0 else f"ptk{ptk_i}"
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_{ptk_tag}",
        invoke_kernel=functools.partial(
            spec.invoke_kernel, topk_slices_override=ptk_i
        ),
    )


def _parse_prefill_topk_per_layer() -> tuple[int, ...]:
    """Parse ``SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER`` into validated ints.

    Positive values must be multiples of 4 (dynamic K1+S2 top-k slices), 0 runs
    dense, and negative values ``-sk`` select K1-free static-sink + tail-local
    (first ``sk`` 128-token sink half-slices in block 0 plus ``tail_local``).
    """
    raw_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER", None)
    raw = raw_env.get().strip() if raw_env is not None else ""
    if not raw:
        return ()
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    for val in vals:
        if val > 0 and val != 2 and val % 4 != 0:
            raise ValueError(
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_PER_LAYER positive values must "
                f"be 2 or multiples of 4 (0=dense, <0=-sink_slices); got {vals}"
            )
    return vals


def _skip_mixed_spec(spec: RpaKernelSpec) -> RpaKernelSpec:
    """``spec`` skipping the 0-sequence MIXED sub-launch on pure decode forwards."""
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_skip_mixed",
        invoke_kernel=functools.partial(spec.invoke_kernel, skip_mixed=True),
    )


def _decode_gated_spec(spec: RpaKernelSpec, norm_eps: float) -> RpaKernelSpec:
    """Prepared decode ``spec`` fusing per-head RMSNorm and ``sigmoid(gate) * out``."""
    eps_tag = f"{norm_eps:.0e}".replace("-", "m").replace("+", "p")
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_onorm_{eps_tag}_gate_v2",
        invoke_kernel=functools.partial(
            spec.invoke_kernel,
            decode_out_norm_eps=float(norm_eps),
            decode_gate_in_values=True,
        ),
        keep_values_when_prepared=True,
    )


def _tp16_prepared_spec(spec: RpaKernelSpec) -> RpaKernelSpec:
    """TP=16 (8Q/1KV, d=64) prepared decode ``spec`` returning 512 output columns."""
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_tp16_sq",
        invoke_kernel=functools.partial(
            spec.invoke_kernel, decode_tp16_prepared=True
        ),
        out_head_pack=4,
    )


def _bd4_spec(spec: RpaKernelSpec) -> RpaKernelSpec:
    """Mark ``spec`` as using 4-token-per-row ``bd4`` KV cache packing."""
    return dataclasses.replace(
        spec,
        op_name=f"{spec.op_name}_bd4",
        invoke_kernel=functools.partial(spec.invoke_kernel, kv_pack_bd4=True),
    )


def _import_muse_batched_kernel():
    from sglang_tpu.attention.pallas.batched_rpa_muse.wrapper import (
        ragged_paged_attention,
    )

    return ragged_paged_attention


def _invoke_muse_batched_prefill_kernel(
    jax_rpa,
    *,
    queries,
    keys,
    values,
    kv_cache_fused,
    kv_lens,
    page_indices,
    cu_q_lens,
    cu_kv_lens,
    distribution,
    attention_sink,
    sm_scale,
    sliding_window,
    soft_cap,
    k_scale,
    v_scale,
    decode_query_size=1,
    use_causal_mask=True,
):
    """batched_rpa_muse on a v3 extend batch: same token-major KV cache, MIXED launch only."""
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.batched_rpa_muse import configs

    # Only causal extend rows reach here (TpuPallasRpaV3AttnBackend._kernel_op).
    del cu_kv_lens, decode_query_size, use_causal_mask
    return jax_rpa(
        queries,
        keys,
        values,
        kv_cache_fused,
        kv_lens,
        page_indices,
        cu_q_lens,
        # v3 extend is [0, n, n]; batched lists extend rows first: [n, n, n].
        jnp.broadcast_to(distribution[2], (3,)),
        attention_sink=attention_sink,
        sm_scale=sm_scale,
        sliding_window=sliding_window,
        soft_cap=soft_cap,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
        rpa_cases=configs.RpaCase.MIXED,
    )


MUSE_BATCHED_PREFILL_SPEC = RpaKernelSpec(
    op_name="sglang_tpu_pallas::ragged_paged_attention_v3_muse_batched_prefill",
    import_kernel=_import_muse_batched_kernel,
    invoke_kernel=_invoke_muse_batched_prefill_kernel,
    supports_attention_sink=True,
    uses_cu_kv_lens=False,
)


class TpuPallasRpaV3AttnBackend(BaseTpuPallasRpaAttnBackend):
    """RPA v3 attention backend (``--attention-backend pallas_tpu_rpa_v3``)."""

    kernel_spec = RPA_V3_SPEC

    def __init__(self, model_runner, speculative_step_id=0):
        super().__init__(model_runner, speculative_step_id)
        self._batched_prefill_op = (
            _build_pallas_kernel_op(MUSE_BATCHED_PREFILL_SPEC)
            if envs.SGLANG_TPU_MUSE_KERNEL_BATCHED_PREFILL_ATTN.get()
            else None
        )
        pack = _pool_kv_pack_heads(self.token_to_kv_pool)
        self._kv_pack_bd4 = _pool_kv_pack_bd4(self.token_to_kv_pool)
        self._kv_pack_dense2 = (not self._kv_pack_bd4) and _pool_kv_pack_dense2(
            self.token_to_kv_pool
        )
        _wrap_bd4 = _bd4_spec if self._kv_pack_bd4 else (lambda spec: spec)
        if self._kv_pack_bd4:
            self._op = _build_pallas_kernel_op(_bd4_spec(self.kernel_spec))
        self._fused_out_op = (
            _build_pallas_kernel_op(_wrap_bd4(_fused_out_spec(pack)))
            if envs.SGLANG_TPU_RPA_V3_PREFILL_FUSED_OUT.get()
            and pack > 1
            and self._dcp == 1
            else None
        )
        self._skip_decode_op = (
            _build_pallas_kernel_op(
                _wrap_bd4(
                    _skip_decode_spec(
                        _fused_out_spec(pack)
                        if self._fused_out_op is not None
                        else RPA_V3_SPEC
                    )
                )
            )
            if envs.SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE.get() and self._dcp == 1
            else None
        )
        skip_mixed_env = getattr(envs, "SGLANG_TPU_RPA_V3_SKIP_EMPTY_MIXED", None)
        decode_fused_out_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT", None)
        decode_fast_v2_env = getattr(envs, "SGLANG_TPU_RPA_V3_DECODE_FAST_V2", None)
        want_skip_mixed = bool(skip_mixed_env is not None and skip_mixed_env.get())
        want_v2 = bool(decode_fast_v2_env is not None and decode_fast_v2_env.get())
        want_decode_fused_out = bool(
            pack > 1
            and (
                (decode_fused_out_env is not None and decode_fused_out_env.get())
                or (want_v2 and want_skip_mixed)
            )
        )
        self._want_decode_fast_v2 = want_v2
        if self._dcp == 1 and (want_skip_mixed or want_decode_fused_out):
            dec_spec = (
                _fused_out_spec(pack)
                if (self._fused_out_op is not None or want_decode_fused_out)
                else RPA_V3_SPEC
            )
            if want_skip_mixed:
                dec_spec = _skip_mixed_spec(dec_spec)
            self._decode_op = _build_pallas_kernel_op(_wrap_bd4(dec_spec))
        else:
            self._decode_op = None
        decode_qkv_epi_env = getattr(envs, "SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE", None)
        decode_gate_fuse_env = getattr(
            envs, "SGLANG_TPU_MUSE_DECODE_ATTN_GATE_FUSE", None
        )
        is_tp16_sq_pool = _pool_is_tp16_sq_64(self.token_to_kv_pool)
        dec_pack = 2 if is_tp16_sq_pool else pack
        if (
            self._dcp == 1
            and (pack > 1 or is_tp16_sq_pool)
            and decode_qkv_epi_env is not None
            and decode_qkv_epi_env.get()
        ):
            dec_prep_spec = (
                _fused_out_spec(dec_pack)
                if (
                    self._fused_out_op is not None
                    or want_decode_fused_out
                    or is_tp16_sq_pool
                )
                else RPA_V3_SPEC
            )
            if is_tp16_sq_pool:
                dec_prep_spec = _tp16_prepared_spec(dec_prep_spec)
            self._decode_prepared_op = _build_pallas_kernel_op(
                _wrap_bd4(_prepared_spec(_skip_mixed_spec(dec_prep_spec)))
            )
            if decode_gate_fuse_env is not None and decode_gate_fuse_env.get():
                norm_eps = float(
                    getattr(
                        model_runner.model_config.hf_text_config, "rms_norm_eps", 1e-5
                    )
                )
                gated_base = _fused_out_spec(dec_pack)
                if is_tp16_sq_pool:
                    gated_base = _tp16_prepared_spec(gated_base)
                self._decode_prepared_gated_op = _build_pallas_kernel_op(
                    _wrap_bd4(
                        _decode_gated_spec(
                            _prepared_spec(_skip_mixed_spec(gated_base)),
                            norm_eps,
                        )
                    )
                )
            else:
                self._decode_prepared_gated_op = None
        else:
            self._decode_prepared_op = None
            self._decode_prepared_gated_op = None
        l61_prune_env = getattr(envs, "SGLANG_TPU_MUSE_L61_PRUNE", None)
        if (
            self._dcp == 1
            and (pack > 1 or is_tp16_sq_pool)
            and l61_prune_env is not None
            and l61_prune_env.get()
        ):
            l61_pack = -2 if is_tp16_sq_pool else pack
            l61_base = (
                _fused_out_spec(l61_pack)
                if (
                    self._fused_out_op is not None
                    or want_decode_fused_out
                    or is_tp16_sq_pool
                )
                else RPA_V3_SPEC
            )
            if is_tp16_sq_pool:
                l61_base = _tp16_prepared_spec(l61_base)
            l61_spec = _wrap_bd4(_prepared_spec(_skip_mixed_spec(l61_base)))
            l61_spec = dataclasses.replace(
                l61_spec,
                op_name=f"{l61_spec.op_name}_l61",
                invoke_kernel=functools.partial(
                    l61_spec.invoke_kernel, l61_decode_fast=True
                ),
                out_head_pack=2,
            )
            self._l61_decode_op = _build_pallas_kernel_op(l61_spec)
        else:
            self._l61_decode_op = None
        a1_rpa_layout_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT", None)
        a3_rpa_out_env = getattr(envs, "SGLANG_TPU_MUSE_KERNEL_A3_RPA_OUT", None)
        rpa_a3_layout_env = getattr(envs, "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT", None)
        prefill_mode = envs.SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE.get().strip().lower()
        use_rpa_a3_layout = (
            rpa_a3_layout_env is not None
            and rpa_a3_layout_env.get()
            and prefill_mode in _STATIONARY_Q_MODES
            and not (a3_rpa_out_env is not None and a3_rpa_out_env.get())
        )
        tp16_sq_backend_env = getattr(
            envs, "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q", None
        )
        is_tp16_sq_pool = _pool_is_tp16_sq_64(self.token_to_kv_pool) and bool(
            tp16_sq_backend_env is None or tp16_sq_backend_env.get()
        )
        prep_pack = -2 if is_tp16_sq_pool else pack
        prep_base_spec = _wrap_bd4(
            _prepared_a3_layout_spec(prep_pack)
            if use_rpa_a3_layout
            else _prepared_spec(
                _fused_out_spec(prep_pack)
                if (
                    (self._fused_out_op is not None or is_tp16_sq_pool)
                    and not (a3_rpa_out_env is not None and a3_rpa_out_env.get())
                )
                else RPA_V3_SPEC
            )
        )
        has_prepared = bool(
            (a1_rpa_layout_env is not None and a1_rpa_layout_env.get())
            and (pack > 1 or is_tp16_sq_pool)
            and self._dcp == 1
        )
        self._prepared_op = (
            _build_pallas_kernel_op(prep_base_spec) if has_prepared else None
        )
        self._use_rpa_a3_layout_v2 = bool(
            use_rpa_a3_layout and prefill_mode in _STATIONARY_Q_V2_MODES
        )
        self._allow_compact_2d_tp16 = bool(is_tp16_sq_pool)
        self._prefill_topk_per_layer = _parse_prefill_topk_per_layer()
        distinct_ptk = tuple(sorted(set(self._prefill_topk_per_layer)))
        self._prepared_ops_by_ptk = (
            {
                ptk: _build_pallas_kernel_op(_with_topk_slices(prep_base_spec, ptk))
                for ptk in distinct_ptk
            }
            if (has_prepared and distinct_ptk)
            else {}
        )
        self._prepared_a3_norm_fp8_ops = {}
        self._prepared_a3_norm_fp8_ops_by_ptk = {}
        if self._prepared_op is not None and self._use_rpa_a3_layout_v2:
            norm_eps = float(
                getattr(
                    model_runner.model_config.hf_text_config, "rms_norm_eps", 1e-5
                )
            )
            for eps_val in dict.fromkeys((norm_eps, 1e-5)):
                a3_norm_spec = _wrap_bd4(
                    _prepared_a3_norm_fp8_spec(prep_pack, eps_val, 32.0)
                )
                self._prepared_a3_norm_fp8_ops[(eps_val, 32.0)] = (
                    _build_pallas_kernel_op(a3_norm_spec)
                )
                for ptk in distinct_ptk:
                    self._prepared_a3_norm_fp8_ops_by_ptk[(ptk, eps_val, 32.0)] = (
                        _build_pallas_kernel_op(_with_topk_slices(a3_norm_spec, ptk))
                    )
        # Prewarm custom_op outside torch.compile so Dynamo never traces custom_jax_kernel (#1454).
        try:
            self._write_kv_only_op = (
                _get_write_kv_only_op(self._kv_pack_dense2, self._kv_pack_bd4)
                if self._dcp == 1
                else None
            )
            self._write_kv_only_ksum_mirror_64 = bool(
                self._kv_pack_bd4
                or _pool_is_tp16_sq_64(self.token_to_kv_pool)
                or _pool_is_tp16_sq_64(
                    getattr(self.token_to_kv_pool, "kv_pool", None)
                )
            )
            self._write_kv_only_ksum_op = (
                _get_write_kv_only_op(
                    self._kv_pack_dense2,
                    self._kv_pack_bd4,
                    with_k_summary=True,
                    k_summary_mirror_64=self._write_kv_only_ksum_mirror_64,
                )
                if (
                    self._dcp == 1
                    and (
                        envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.get() > 0
                        or envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.get()
                    )
                )
                else None
            )
        except ImportError:
            self._write_kv_only_op = None
            self._write_kv_only_ksum_mirror_64 = False
            self._write_kv_only_ksum_op = None
        if prefill_mode in _STATIONARY_Q_MODES or self._skip_decode_op is not None:
            sq_blk = getattr(envs, "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES", None)
            sq_blk_sw = getattr(
                envs, "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW", None
            )
            logger.info(
                "RPA v3 prefill config: mode=%s, skip_empty_decode=%s, "
                "stationary_q_blocks=%s, stationary_q_blocks_sw=%s",
                prefill_mode or "stock",
                envs.SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE.get(),
                sq_blk.get() if sq_blk is not None else "",
                sq_blk_sw.get() if sq_blk_sw is not None else "",
            )

    def _kernel_op(self, forward_batch, use_causal_mask):
        md = self.forward_metadata
        if (
            self._batched_prefill_op is not None
            and use_causal_mask
            # The metadata's distribution is v3's [0, n, n] exactly when it is
            # not decode-shaped; DCP and prefill CP run other kernels or writes.
            and forward_batch is not None
            and not forward_batch.forward_mode.is_decode()
            and md.decode_query_size == 1
            and self._dcp == 1
            and md.cp_write_segments is None
        ):
            return self._batched_prefill_op
        skip_decode_op = getattr(self, "_skip_decode_op", None)
        if (
            skip_decode_op is not None
            and forward_batch is not None
            and not forward_batch.forward_mode.is_decode()
            and md.decode_query_size == 1
            and self._dcp == 1
            and md.cp_write_segments is None
        ):
            return skip_decode_op
        decode_op = getattr(self, "_decode_op", None)
        allow_verify = (
            forward_batch is not None
            and forward_batch.forward_mode.is_target_verify()
            and envs.SGLANG_TPU_MUSE_KERNEL_VERIFY_RPA_FAST.get()
        )
        if (
            decode_op is not None
            and forward_batch is not None
            and (
                (forward_batch.forward_mode.is_decode() and md.decode_query_size == 1)
                or allow_verify
            )
            and self._dcp == 1
            and md.cp_write_segments is None
        ):
            return decode_op
        if self._fused_out_op is not None:
            return self._fused_out_op
        return self._op

    def write_kv_only(self, kv, layer, forward_batch, chunk_meta=None):
        """Write merged fp8 ``kv`` ``[T, 1, 4, 128]`` into ``layer``'s KV pool without attention."""
        md = chunk_meta if chunk_meta is not None else self.forward_metadata
        if (
            self.kv_cache_quant_dtype is None
            or (chunk_meta is None and md.cp_write_segments is not None)
            or self._dcp != 1
            or layer.k_scale_float not in (None, 1.0)
            or layer.v_scale_float not in (None, 1.0)
        ):
            raise NotImplementedError("write_kv_only needs a scale-1 packed fp8 pool")
        kv_cache, kv_layer_idx = _fused_kv_operands(
            self.token_to_kv_pool, layer.layer_id
        )
        sliding_window = layer.sliding_window_size
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        elif sliding_window is not None:
            sliding_window += 1
        is_swa = sliding_window is not None
        if chunk_meta is not None:
            if is_swa and md.swa_page_indices is not None:
                group = self._swa_layer_groups.get(layer.layer_id, 0)
                swa_grp = getattr(md, "swa_group_pages", None)
                if swa_grp is None:
                    swa_grp = md.swa_group_page_indices
                page_indices = (
                    md.swa_page_indices
                    if group == 0 or swa_grp is None
                    else swa_grp[group - 1]
                )
            else:
                page_indices = md.page_indices
            kv_lens = md.kv_lens
        else:
            page_indices = self._layer_page_indices(layer.layer_id, is_swa_layer=is_swa)
            kv_lens = self._kv_lens(forward_batch)
        bd4 = bool(getattr(self, "_kv_pack_bd4", False))
        dense2 = (not bd4) and bool(getattr(self, "_kv_pack_dense2", False))
        k_summary = (
            None
            if is_swa
            else _fused_quest_k_summary_operand(
                self.token_to_kv_pool, layer.layer_id, kv_layer_idx
            )
        )
        if k_summary is not None:
            ks_mirror_64 = bool(
                bd4 or (layer.tp_k_head_num * layer.qk_head_dim == 64)
            )
            ks_op = getattr(self, "_write_kv_only_ksum_op", None)
            prewarm_mirror_64 = bool(
                getattr(self, "_write_kv_only_ksum_mirror_64", False)
            )
            ks_mirror_mismatch = (
                (not prewarm_mirror_64) if ks_mirror_64 else prewarm_mirror_64
            )
            if ks_op is None or ks_mirror_mismatch:
                cached_ks = _WRITE_KV_ONLY_KSUM_OPS.get((dense2, bd4, ks_mirror_64))
                ks_op = (
                    cached_ks
                    if cached_ks is not None
                    else _get_write_kv_only_op(
                        dense2,
                        bd4,
                        with_k_summary=True,
                        k_summary_mirror_64=ks_mirror_64,
                    )
                )
            ks_op(
                kv,
                kv_cache,
                kv_lens,
                page_indices,
                md.cu_q_lens,
                md.cu_kv_lens,
                md.distribution,
                kv_layer_idx,
                k_summary,
            )
            return
        op = getattr(self, "_write_kv_only_op", None)
        if op is None:
            cached = _WRITE_KV_ONLY_OPS.get((dense2, bd4))
            op = cached if cached is not None else _get_write_kv_only_op(dense2, bd4)
        op(
            kv,
            kv_cache,
            kv_lens,
            page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            md.distribution,
            kv_layer_idx,
        )

    def can_forward_prepared_compact_2d(
        self,
        num_tokens: int,
        layer,
        forward_batch=None,
        chunk_meta=None,
        *,
        a3_out_norm_eps: float | None = None,
        a3_out_fp8_mult: float | None = None,
    ) -> bool:
        """True when prepared extend supports compact 2D q/kv and optional norm/FP8."""
        del forward_batch
        md = chunk_meta if chunk_meta is not None else self.forward_metadata
        if (
            self._prepared_op is None
            or not getattr(self, "_use_rpa_a3_layout_v2", False)
            or self.kv_cache_quant_dtype != torch.float8_e4m3fn
            or md is None
            or (chunk_meta is None and md.cp_write_segments is not None)
            or (chunk_meta is None and md.decode_query_size != 1)
            or num_tokens <= 0
            or num_tokens % 32 != 0
            or getattr(layer, "k_scale_float", None) not in (None, 1.0)
            or getattr(layer, "v_scale_float", None) not in (None, 1.0)
            or getattr(layer, "logit_cap", 0)
            or getattr(layer, "is_cross_attention", False)
        ):
            return False
        head_sig = (
            getattr(layer, "tp_q_head_num", 0),
            getattr(layer, "tp_k_head_num", 0),
            getattr(layer, "qk_head_dim", 0),
            getattr(layer, "v_head_dim", 0),
        )
        if head_sig == (8, 1, 64, 64):
            if not getattr(self, "_allow_compact_2d_tp16", False):
                return False
        elif head_sig != (16, 2, 64, 64):
            return False
        if a3_out_norm_eps is not None or a3_out_fp8_mult is not None:
            if a3_out_norm_eps is None or a3_out_fp8_mult is None:
                return False
            if (float(a3_out_norm_eps), float(a3_out_fp8_mult)) not in getattr(
                self, "_prepared_a3_norm_fp8_ops", {}
            ):
                return False
        return True

    def _layer_topk_slices(self, layer) -> int | None:
        """Per-Full-layer ``_prefill_topk_slices`` override when configured."""
        sched = getattr(self, "_prefill_topk_per_layer", ())
        if not sched:
            return None
        layer_id = getattr(layer, "layer_id", -1)
        lm = getattr(self.token_to_kv_pool, "layers_mapping", None)
        if lm is not None and layer_id in lm:
            fidx, is_sw = lm[layer_id]
            return None if is_sw or fidx >= len(sched) else sched[fidx]
        return sched[layer_id] if 0 <= layer_id < len(sched) else None

    def forward_prepared(
        self,
        q,
        kv,
        layer,
        forward_batch,
        chunk_meta=None,
        *,
        a3_out_norm_eps: float | None = None,
        a3_out_fp8_mult: float | None = None,
    ):
        """Causal extend on prepared 5D/2D q and merged fp8 kv; returns ``[T, Hq * d]``."""
        md = chunk_meta if chunk_meta is not None else self.forward_metadata
        if (
            self._prepared_op is None
            or self.kv_cache_quant_dtype is None
            or (chunk_meta is None and md.cp_write_segments is not None)
            or layer.k_scale_float not in (None, 1.0)
            or layer.v_scale_float not in (None, 1.0)
        ):
            raise NotImplementedError("prepared RPA inputs need a packed fp8 pool")
        num_tokens = q.shape[0] if q.ndim == 2 else q.shape[1]
        sliding_window = layer.sliding_window_size
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        elif sliding_window is not None:
            sliding_window += 1  # RPA counts the current token, SGLang does not.
        is_swa = sliding_window is not None
        ptk_ov = None if is_swa else self._layer_topk_slices(layer)
        if a3_out_norm_eps is not None or a3_out_fp8_mult is not None:
            if (
                a3_out_norm_eps is None
                or a3_out_fp8_mult is None
                or not getattr(self, "_use_rpa_a3_layout_v2", False)
                or num_tokens <= 0
                or num_tokens % 32 != 0
            ):
                raise NotImplementedError(
                    "fused a3_out_norm_eps/fp8_mult requires stationary_q_v2 "
                    "a3_out_layout with num_tokens % 32 == 0"
                )
            norm_key = (float(a3_out_norm_eps), float(a3_out_fp8_mult))
            op = (
                getattr(self, "_prepared_a3_norm_fp8_ops_by_ptk", {}).get(
                    (ptk_ov, *norm_key)
                )
                if ptk_ov is not None
                else None
            )
            if op is None:
                op = getattr(self, "_prepared_a3_norm_fp8_ops", {}).get(norm_key)
            if op is None:
                raise NotImplementedError(
                    f"no prewarmed a3_norm_fp8 op for {(a3_out_norm_eps, a3_out_fp8_mult)}"
                )
        else:
            op = (
                getattr(self, "_prepared_ops_by_ptk", {}).get(ptk_ov)
                if ptk_ov is not None
                else None
            )
            if op is None:
                op = self._prepared_op
        kv_cache, kv_layer_idx = _fused_kv_operands(
            self.token_to_kv_pool, layer.layer_id
        )
        if chunk_meta is not None:
            if is_swa and md.swa_page_indices is not None:
                group = self._swa_layer_groups.get(layer.layer_id, 0)
                swa_grp = getattr(md, "swa_group_pages", None)
                if swa_grp is None:
                    swa_grp = md.swa_group_page_indices
                page_indices = (
                    md.swa_page_indices
                    if group == 0 or swa_grp is None
                    else swa_grp[group - 1]
                )
            else:
                page_indices = md.page_indices
            kv_lens = md.kv_lens
            decode_query_size = 1
        else:
            page_indices = self._layer_page_indices(layer.layer_id, is_swa_layer=is_swa)
            kv_lens = self._kv_lens(forward_batch)
            decode_query_size = md.decode_query_size
        l61_op = getattr(self, "_l61_decode_op", None)
        bd4 = bool(getattr(self, "_kv_pack_bd4", False))
        dense2 = (not bd4) and bool(getattr(self, "_kv_pack_dense2", False))
        phys_rows = (
            kv_cache.shape[2] if kv_layer_idx is not None else kv_cache.shape[1]
        )
        logical_page_size = phys_rows * (4 if bd4 else (2 if dense2 else 1))
        pages_per_seq = page_indices.shape[0] // max(int(kv_lens.shape[0]), 1)
        use_l61_decode = (
            bool(getattr(chunk_meta, "decode_pruned", False))
            and not is_swa
            and a3_out_norm_eps is None
            and a3_out_fp8_mult is None
            and l61_op is not None
            and q.ndim == 5
            and q.shape[-1] == 128
            and int(kv_lens.shape[0]) >= 8
            and pages_per_seq * logical_page_size > 32768
        )
        if use_l61_decode:
            b_dec = int(kv_lens.shape[0])
            q_in = q[:, :b_dec] if b_dec < num_tokens else q
            kv_in = kv[:b_dec] if b_dec < num_tokens else kv
            dist_in = torch.stack(
                (md.distribution[2], md.distribution[2], md.distribution[2])
            )
            eff_op = l61_op
            num_out_tokens = q_in.shape[1]
        else:
            q_in = q
            kv_in = kv
            dist_in = md.distribution
            eff_op = op
            num_out_tokens = num_tokens
        ksum_op, k_summary = _quest_ksum_op_and_operand(
            eff_op,
            self.token_to_kv_pool,
            layer.layer_id,
            is_swa_layer=is_swa,
            kv_layer_idx=kv_layer_idx,
        )
        if ksum_op is not None:
            out = ksum_op(
                q_in,
                kv_in,
                kv_in,  # unused (values)
                kv_cache,
                kv_lens,
                page_indices,
                md.cu_q_lens,
                md.cu_kv_lens,
                dist_in,
                None,
                float(layer.scaling),
                sliding_window,
                layer.logit_cap if layer.logit_cap else None,
                1.0,
                1.0,
                decode_query_size,
                use_causal_mask=True,
                layer_idx=kv_layer_idx,
                k_summary=k_summary,
            )
        else:
            out = eff_op(
                q_in,
                kv_in,
                kv_in,  # unused (values)
                kv_cache,
                kv_lens,
                page_indices,
                md.cu_q_lens,
                md.cu_kv_lens,
                dist_in,
                None,
                float(layer.scaling),
                sliding_window,
                layer.logit_cap if layer.logit_cap else None,
                1.0,
                1.0,
                decode_query_size,
                use_causal_mask=True,
                layer_idx=kv_layer_idx,
            )
        if out.ndim == 2 and out.shape == (
            num_out_tokens,
            layer.tp_q_head_num * layer.qk_head_dim,
        ):
            res = out
        else:
            out = out.reshape(num_out_tokens, layer.tp_q_head_num, -1)
            if out.shape[-1] != layer.qk_head_dim:
                out = _unpack_out_heads(
                    out, out.shape[-1] // layer.qk_head_dim, layer.qk_head_dim
                )
            res = out.reshape(num_out_tokens, layer.tp_q_head_num * layer.qk_head_dim)
        if num_out_tokens < num_tokens:
            res = torch.nn.functional.pad(res, (0, 0, 0, num_tokens - num_out_tokens))
        return res

    def can_forward_decode_prepared(self, layer, forward_batch) -> bool:
        """True when decode (or opted-in verify) can consume D4's prepared Q and merged FP8 KV."""
        md = self.forward_metadata
        allow_verify = (
            forward_batch is not None
            and forward_batch.forward_mode.is_target_verify()
            and envs.SGLANG_TPU_MUSE_KERNEL_VERIFY_RPA_FAST.get()
        )
        return (
            getattr(self, "_decode_prepared_op", None) is not None
            and md is not None
            and forward_batch is not None
            and (
                (forward_batch.forward_mode.is_decode() and md.decode_query_size == 1)
                or allow_verify
            )
            and self._dcp == 1
            and md.cp_write_segments is None
            and self.kv_cache_quant_dtype == torch.float8_e4m3fn
            and not getattr(layer, "is_cross_attention", False)
            and (
                getattr(layer, "tp_q_head_num", 0),
                getattr(layer, "tp_k_head_num", 0),
            )
            in ((16, 2), (8, 1))
            and getattr(layer, "qk_head_dim", 0) == 64
            and getattr(layer, "v_head_dim", 0) == 64
            and not getattr(layer, "logit_cap", 0)
        )

    def _call_decode_prepared_op(
        self,
        base_op,
        q,
        kv,
        values_arg,
        kv_cache,
        kv_layer_idx,
        layer,
        forward_batch,
        sliding_window: int | None,
    ):
        md = self.forward_metadata
        page_indices = self._layer_page_indices(
            layer.layer_id, is_swa_layer=sliding_window is not None
        )
        k_scale = float(layer.k_scale_float if layer.k_scale_float is not None else 1.0)
        v_scale = float(layer.v_scale_float if layer.v_scale_float is not None else 1.0)
        distribution = self._layer_distribution(is_swa_layer=sliding_window is not None)
        kv_lens = self._kv_lens(forward_batch)
        ksum_op, k_summary = _quest_ksum_op_and_operand(
            base_op,
            self.token_to_kv_pool,
            layer.layer_id,
            is_swa_layer=sliding_window is not None,
            kv_layer_idx=kv_layer_idx,
        )
        if ksum_op is not None:
            return ksum_op(
                q,
                kv,
                values_arg,
                kv_cache,
                kv_lens,
                page_indices,
                md.cu_q_lens,
                md.cu_kv_lens,
                distribution,
                None,
                float(layer.scaling),
                sliding_window,
                None,
                k_scale,
                v_scale,
                md.decode_query_size,
                use_causal_mask=True,
                layer_idx=kv_layer_idx,
                k_summary=k_summary,
            )
        return base_op(
            q,
            kv,
            values_arg,
            kv_cache,
            kv_lens,
            page_indices,
            md.cu_q_lens,
            md.cu_kv_lens,
            distribution,
            None,
            float(layer.scaling),
            sliding_window,
            None,
            k_scale,
            v_scale,
            md.decode_query_size,
            use_causal_mask=True,
            layer_idx=kv_layer_idx,
        )

    def forward_decode_prepared(self, q, kv, layer, forward_batch):
        """Single-token decode on D4's prepared ``q`` ``[1, B, 8, 2, 128]`` and merged fp8 ``kv``."""
        md = self.forward_metadata
        if not self.can_forward_decode_prepared(layer, forward_batch):
            raise NotImplementedError(
                "decode prepared RPA inputs need SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE=1 "
                "on a packed fp8 16Q/2KV d=64 decode step"
            )
        num_tokens = q.shape[1]
        kv_cache, kv_layer_idx = _fused_kv_operands(
            self.token_to_kv_pool, layer.layer_id
        )
        sliding_window = getattr(layer, "sliding_window_size", None)
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        elif sliding_window is not None:
            sliding_window += 1
        out = self._call_decode_prepared_op(
            self._decode_prepared_op,
            q,
            kv,
            kv,  # unused (values)
            kv_cache,
            kv_layer_idx,
            layer,
            forward_batch,
            sliding_window,
        )
        capture_mode = getattr(forward_batch, "capture_hidden_mode", None)
        if capture_mode is not None and capture_mode.is_full():
            out = _zero_inactive_rpa_rows(out, md.active_num_tokens)
        expected_out_cols = layer.tp_q_head_num * layer.v_head_dim
        if out.ndim == 2 and out.shape[-1] == 2 * expected_out_cols:
            out = out[:, :expected_out_cols]
        elif out.ndim == 3 and out.shape[1] == 2 * layer.tp_q_head_num:
            out = out[:, : layer.tp_q_head_num, :]
        out = out.reshape(num_tokens, layer.tp_q_head_num, -1)
        if out.shape[-1] != layer.qk_head_dim:
            out = _unpack_out_heads(
                out, out.shape[-1] // layer.qk_head_dim, layer.qk_head_dim
            )
        return out.reshape(num_tokens, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode_prepared_gated(self, q, kv, gate, layer, forward_batch):
        """Single-token decode fusing post-RPA per-head RMSNorm + ``sigmoid(gate) * out``."""
        gated_op = getattr(self, "_decode_prepared_gated_op", None)
        if gated_op is None or not self.can_forward_decode_prepared(
            layer, forward_batch
        ):
            return None
        md = self.forward_metadata
        num_tokens = q.shape[1]
        if gate.shape != (num_tokens, layer.tp_q_head_num * layer.v_head_dim):
            return None
        kv_cache, kv_layer_idx = _fused_kv_operands(
            self.token_to_kv_pool, layer.layer_id
        )
        sliding_window = getattr(layer, "sliding_window_size", None)
        if sliding_window is not None and sliding_window <= 0:
            sliding_window = None
        elif sliding_window is not None:
            sliding_window += 1
        out = self._call_decode_prepared_op(
            gated_op,
            q,
            kv,
            gate.contiguous(),
            kv_cache,
            kv_layer_idx,
            layer,
            forward_batch,
            sliding_window,
        )
        capture_mode = getattr(forward_batch, "capture_hidden_mode", None)
        if capture_mode is not None and capture_mode.is_full():
            out = _zero_inactive_rpa_rows(out, md.active_num_tokens)
        return out.reshape(num_tokens, layer.tp_q_head_num * layer.v_head_dim)

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info, cuda_graph_bs: Optional[int] = None
    ):
        # RPA-v3 rebuilds verify metadata and has no graph-capture buffers.
        pass


_WRITE_KV_ONLY_OPS: dict[tuple[bool, bool], object] = {}
_WRITE_KV_ONLY_KSUM_OPS: dict[tuple[bool, bool, bool], object] = {}


def _get_write_kv_only_op(
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    with_k_summary: bool = False,
    k_summary_mirror_64: bool = False,
):
    if kv_pack_bd4:
        kv_pack_dense2 = False
    ks_mirror_64 = bool(kv_pack_bd4 or k_summary_mirror_64)
    if with_k_summary:
        key_ks = (bool(kv_pack_dense2), bool(kv_pack_bd4), ks_mirror_64)
        cached = _WRITE_KV_ONLY_KSUM_OPS.get(key_ks)
        if cached is not None:
            return cached
    else:
        key = (bool(kv_pack_dense2), bool(kv_pack_bd4))
        cached = _WRITE_KV_ONLY_OPS.get(key)
        if cached is not None:
            return cached

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    base_op_name = (
        "sglang_tpu_pallas::rpa_v3_write_kv_only_bd4"
        if kv_pack_bd4
        else (
            "sglang_tpu_pallas::rpa_v3_write_kv_only_d2"
            if kv_pack_dense2
            else "sglang_tpu_pallas::rpa_v3_write_kv_only"
        )
    )
    op_name = (
        f"{base_op_name}_ksum{'_m64' if (ks_mirror_64 and not kv_pack_bd4) else ''}"
        if with_k_summary
        else base_op_name
    )

    def _custom_op_device_types():
        try:
            torch._C._dispatch_key_for_device("tpu")
            return ["tpu"]
        except RuntimeError:
            return None

    if with_k_summary:
        def _wrapped_ksum(
            kv_new: jax.Array,
            kv_cache_fused: jax.Array,
            kv_lens: jax.Array,
            page_indices: jax.Array,
            cu_q_lens: jax.Array,
            cu_kv_lens: jax.Array,
            distribution: jax.Array,
            layer_idx: jax.Array | None = None,
            k_summary: jax.Array | None = None,
        ) -> tuple[jax.Array, jax.Array]:
            kv_cache_flat = kv_cache_fused
            k_summary_flat = k_summary
            if layer_idx is not None:
                num_blocks, layer_num = kv_cache_fused.shape[:2]
                kv_cache_flat = kv_cache_fused.reshape(
                    (num_blocks * layer_num,) + kv_cache_fused.shape[2:]
                )
                page_indices = page_indices * layer_num + layer_idx
                if k_summary is not None and k_summary.ndim == 4:
                    k_summary_flat = k_summary.reshape(
                        (k_summary.shape[0] * k_summary.shape[1],) + k_summary.shape[2:]
                    )
            updated_kv, updated_ks = write_kv_only_rpa_v3(
                kv_new,
                kv_cache_flat,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                k_summary=k_summary_flat,
                k_summary_mirror_64=ks_mirror_64,
            )
            return updated_kv.reshape(kv_cache_fused.shape), updated_ks.reshape(k_summary.shape)

        jax_kernel_ks = _torch_pallas.custom_jax_kernel(
            _wrapped_ksum,
            name=f"jax_{op_name}",
            static_argnums=(),
            donate_argnums=(1, 8),
            input_output_aliases={1: 0, 8: 1},
            warn_deprecated=False,
        )

        @torch.library.custom_op(
            op_name,
            mutates_args=("kv_cache_fused", "k_summary"),
            device_types=_custom_op_device_types(),
        )
        def write_kv_only_ksum_op(
            kv_new: torch.Tensor,
            kv_cache_fused: torch.Tensor,
            kv_lens: torch.Tensor,
            page_indices: torch.Tensor,
            cu_q_lens: torch.Tensor,
            cu_kv_lens: torch.Tensor,
            distribution: torch.Tensor,
            layer_idx: torch.Tensor | None = None,
            k_summary: torch.Tensor | None = None,
        ) -> None:
            with tpu_info_for_cpu_export():
                jax_kernel_ks(
                    kv_new,
                    kv_cache_fused,
                    kv_lens,
                    page_indices,
                    cu_q_lens,
                    cu_kv_lens,
                    distribution,
                    layer_idx,
                    k_summary,
                )

        @write_kv_only_ksum_op.register_fake
        def _(*args, **kwargs) -> None:
            return None

        _WRITE_KV_ONLY_KSUM_OPS[key_ks] = write_kv_only_ksum_op
        return write_kv_only_ksum_op

    def _wrapped(
        kv_new: jax.Array,
        kv_cache_fused: jax.Array,
        kv_lens: jax.Array,
        page_indices: jax.Array,
        cu_q_lens: jax.Array,
        cu_kv_lens: jax.Array,
        distribution: jax.Array,
        layer_idx: jax.Array | None = None,
    ) -> jax.Array:
        kv_cache_flat = kv_cache_fused
        if layer_idx is not None:
            num_blocks, layer_num = kv_cache_fused.shape[:2]
            kv_cache_flat = kv_cache_fused.reshape(
                (num_blocks * layer_num,) + kv_cache_fused.shape[2:]
            )
            page_indices = page_indices * layer_num + layer_idx
        updated = write_kv_only_rpa_v3(
            kv_new,
            kv_cache_flat,
            kv_lens,
            page_indices,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
        )
        return updated.reshape(kv_cache_fused.shape)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{op_name}",
        static_argnums=(),
        donate_argnums=(1,),
        input_output_aliases={1: 0},
        warn_deprecated=False,
    )

    @torch.library.custom_op(
        op_name,
        mutates_args=("kv_cache_fused",),
        device_types=_custom_op_device_types(),
    )
    def write_kv_only_op(
        kv_new: torch.Tensor,
        kv_cache_fused: torch.Tensor,
        kv_lens: torch.Tensor,
        page_indices: torch.Tensor,
        cu_q_lens: torch.Tensor,
        cu_kv_lens: torch.Tensor,
        distribution: torch.Tensor,
        layer_idx: torch.Tensor | None = None,
    ) -> None:
        with tpu_info_for_cpu_export():
            jax_kernel(
                kv_new,
                kv_cache_fused,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                layer_idx,
            )

    @write_kv_only_op.register_fake
    def _(*args, **kwargs) -> None:
        return None

    _WRITE_KV_ONLY_OPS[key] = write_kv_only_op
    return write_kv_only_op
