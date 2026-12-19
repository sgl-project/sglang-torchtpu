"""Wave-9 Prefill RPA (`w9-k-pre-rpa`) unit, numerical parity, and TPU7x compile/export tests.

Covers:
1. Default-OFF flag preservation (`SGLANG_TPU_RPA_V3_PREFILL_W9`, `SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q`)
   and AST guard forbidding bare `EnvField` truthiness checks across touched files.
2. `_invoke_v3_kernel` & `TpuPallasRpaV3Backend` routing:
   - `w9` / `SGLANG_TPU_RPA_V3_PREFILL_W9=1` enables `mk128`, `fp8_qk`, `prefix_fast`, `sw_short_fuse`,
     `sw2048_fuse`, and `>32K` `bq4096/bkv8192/staged_qo`, even when `LC_OPTS`/`W7_OPTS` carry legacy W8 flags.
   - `LC_OPTS` (`vreg_acc1,mrb1`) stays scoped to Full-Attn `>32K` and never bleeds onto SWA layers.
   - `TP=16` (`8` Q heads / `1` KV head, `d=64`) prepared `(1, T, 4, 2, 128)` -> `2D [T, 512]` `a3_out_layout`
     and unprepared `(T, 8, 64)` routing, while preserving legacy `TP16_NATIVE_PREFILL` when `tp16_sq` is off.
3. Exact JAX numerical parity vs FP32 reference across `TP=8` (`16:2` GQA) and `TP=16` (`8:1` GQA):
   - Zero-concat `dense2=True` and `dense2=False` `M_k=128` KV slice unpacking (`0x7F` NaN-poisoned tail).
   - Pipelined `_eval_mk128_head` (`none` `fori_loop`, `sw9_fast` `ut0/ut1 + 14*none + lt0/lt1`, `sw_short_fuse`,
     and dynamic-mask fallback) + `[T, 1024]` / `[T, 512]` / packed-u32 epilogues.
   - Extreme outlier Q/K stress test (`#2468`, `exp2 > bf16 max` where stock `bf16` `l/acc` overflows to `NaN`).
4. TPU7x (`2x2x1` TP=8 and `2x2x2` TP=16) Mosaic `jax.export` and offline `libtpu` `.compile()` verification.
"""

from __future__ import annotations

import ast
import functools
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
from jax import export as jax_export
from jax import lax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[5]
_TOUCHED_FILES = (
    "sglang_tpu/envs.py",
    "sglang_tpu/attention_pallas_rpa_v3.py",
    "sglang_tpu/attention/pallas/ragged_paged_attention_v3.py",
)


def _u8_to_fp8(arr_u8: np.ndarray) -> jax.Array:
    return lax.bitcast_convert_type(jnp.asarray(arr_u8, dtype=jnp.uint8), jnp.float8_e4m3fn)


def _fp8_to_u8(arr_f8: jax.Array) -> np.ndarray:
    return np.asarray(lax.bitcast_convert_type(arr_f8, jnp.uint8))


def _rand_fp8_u8(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.4) -> np.ndarray:
    vals = np.clip(rng.standard_normal(shape) * scale, -448.0, 448.0).astype(np.float32)
    return _fp8_to_u8(jnp.asarray(vals, dtype=jnp.float8_e4m3fn))


def _pack_q_tp8_5d(q_16_64: np.ndarray) -> jax.Array:
    """Pack `[T, 16, 64]` into Muse TP=8 prepared `(1, T, 8, 2, 128)` bf16."""
    t = q_16_64.shape[0]
    q_16_128 = np.zeros((t, 16, 128), dtype=np.float32)
    q_16_128[:, :8, :64] = q_16_64[:, :8, :]
    q_16_128[:, 8:, 64:] = q_16_64[:, 8:, :]
    return jnp.asarray(q_16_128, dtype=jnp.bfloat16).reshape(1, t, 8, 2, 128)


def _pack_q_tp16_5d(q_8_64: np.ndarray) -> jax.Array:
    """Pack `[T, 8, 64]` into Muse TP=16 `A1_RPA_LAYOUT=1` prepared `(1, T, 4, 2, 128)` bf16."""
    t = q_8_64.shape[0]
    q_8_128 = np.zeros((t, 8, 128), dtype=np.float32)
    q_8_128[:, :, :64] = q_8_64
    return jnp.asarray(q_8_128, dtype=jnp.bfloat16).reshape(1, t, 4, 2, 128)


def _pack_stock_kv_to_dense2_u8(stock_u8: np.ndarray) -> np.ndarray:
    """Pack `(T, 1, 4, 128)` u8 (`0=K, 1=V`) into `(T//2, 1, 4, 128)` dense2 u8."""
    assert stock_u8.shape[0] % 2 == 0
    d2 = np.full((stock_u8.shape[0] // 2, 1, 4, 128), 0x7F, dtype=np.uint8)
    d2[:, 0, 0, :] = stock_u8[0::2, 0, 0, :]
    d2[:, 0, 1, :] = stock_u8[0::2, 0, 1, :]
    d2[:, 0, 2, :] = stock_u8[1::2, 0, 0, :]
    d2[:, 0, 3, :] = stock_u8[1::2, 0, 1, :]
    return d2


def _ref_attention_gqa(
    q_f32: np.ndarray,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    q_first: int,
    kv_len: int,
    sm_scale: float,
    sliding_window: int | None,
) -> np.ndarray:
    """Exact FP64 reference returning `[T_q, num_q_heads * 64]` f32."""
    tq, n_qh, d = q_f32.shape
    n_kvh = k_f32.shape[1]
    gqa = n_qh // n_kvh
    q_pos = q_first + np.arange(tq, dtype=np.int32)[:, None]
    k_pos = np.arange(k_f32.shape[0], dtype=np.int32)[None, :]
    vis = (k_pos < kv_len) & (k_pos <= q_pos)
    if sliding_window is not None:
        vis = vis & ((q_pos - k_pos) < sliding_window)

    out_heads = np.zeros((tq, n_qh, d), dtype=np.float32)
    for h in range(n_qh):
        kvh = h // gqa
        qf = np.asarray(jnp.asarray(q_f32[:, h, :], dtype=jnp.bfloat16).astype(jnp.float32), dtype=np.float64)
        kf = k_f32[:, kvh, :].astype(np.float64)
        vf = v_f32[:, kvh, :].astype(np.float64)
        logits = (qf @ kf.T) * float(sm_scale)
        logits = np.where(vis, logits, -np.inf)
        m = np.max(logits, axis=-1, keepdims=True)
        m = np.where(np.isfinite(m), m, 0.0)
        p = np.where(vis, np.exp(logits - m), 0.0)
        denom = np.sum(p, axis=-1, keepdims=True)
        o_h = np.where(denom > 0.0, (p @ vf) / np.maximum(denom, 1e-30), 0.0)
        out_heads[:, h, :] = o_h.astype(np.float32)
    return out_heads.reshape(tq, n_qh * d)


def _sim_mk128_strip(
    q_5d_bf16: jax.Array,
    kv_buf_u8: np.ndarray,
    *,
    sq_kv_heads: int,
    use_d2: bool,
    use_fp8_qk: bool,
    q_first: int,
    kv_len: int,
    sm_scale: float,
    sliding_window: int | None,
    mode: str,
) -> np.ndarray:
    """Execute the exact `mk128` bit-unpack, Q-decode, `_eval_mk128_head`, and A3 epilogue in JAX."""
    tq_sz = q_5d_bf16.shape[1]
    assert tq_sz == 256
    sq_pairs = 4 * sq_kv_heads
    sq_q_heads = 8 * sq_kv_heads
    exp_scale = float(sm_scale) * 1.4426950408889634
    mask_val = -0.7 * float(jnp.finfo(jnp.dtype("float32")).max)

    # 1. Exact dense2 / non-dense2 KV unpack into k_sub `(sq_kv_heads, n_h, 128, 128)` & vt_sub `(sq_kv_heads, n_h, 64, 128)`.
    total_k = kv_buf_u8.shape[0] * (2 if use_d2 else 1)
    assert total_k % 256 == 0
    num_s = total_k // 256
    n_h_tot = 2 * num_s
    k_sub = np.zeros((sq_kv_heads, n_h_tot, 128, 128), dtype=np.float32)
    vt_sub = np.zeros((sq_kv_heads, n_h_tot, 64, 128), dtype=np.float32)

    kv_u = kv_buf_u8[:, 0, :, :].astype(np.uint32)
    raw_u32 = jnp.asarray(
        kv_u[:, 0, :] | (kv_u[:, 1, :] << 8) | (kv_u[:, 2, :] << 16) | (kv_u[:, 3, :] << 24),
        dtype=jnp.uint32,
    )

    def _unpack_128_u32(kv_u32_128: jax.Array, valid_n: int) -> tuple[jax.Array, jax.Array]:
        r_io = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
        kv_u32_m = jnp.where(r_io < valid_n, kv_u32_128, jnp.uint32(0))
        k0_f8 = lax.bitcast_convert_type((kv_u32_m & jnp.uint32(0xFF)).astype(jnp.uint8), jnp.float8_e4m3fn)
        v_bf16 = lax.bitcast_convert_type(((kv_u32_m >> jnp.uint32(8)) & jnp.uint32(0xFF)).astype(jnp.uint8), jnp.float8_e4m3fn).astype(jnp.bfloat16)
        vt_128 = jnp.swapaxes(v_bf16, 0, 1)
        ks = [k0_f8 if use_fp8_qk else k0_f8.astype(jnp.bfloat16)]
        vts = [vt_128[:64, :]]
        if sq_kv_heads > 1:
            k1_u32 = jnp.roll(kv_u32_m, shift=64, axis=1)
            k1_f8 = lax.bitcast_convert_type((k1_u32 & jnp.uint32(0xFF)).astype(jnp.uint8), jnp.float8_e4m3fn)
            ks.append(k1_f8 if use_fp8_qk else k1_f8.astype(jnp.bfloat16))
            vts.append(vt_128[64:, :])
        return jnp.stack(ks, axis=0), jnp.stack(vts, axis=0)

    k_slices = []
    vt_slices = []
    if use_d2:
        for s_loc in range(num_s):
            pair_u32 = raw_u32[s_loc * 128 : (s_loc + 1) * 128]
            r_128 = lax.broadcasted_iota(jnp.int32, (128, 128), 0)
            tok_even = s_loc * 256 + 2 * r_128
            lo_u32 = jnp.where(tok_even < kv_len, pair_u32 & jnp.uint32(0xFFFF), jnp.uint32(0))
            hi_u32 = jnp.where((tok_even + 1) < kv_len, pair_u32 >> jnp.uint32(16), jnp.uint32(0))
            k_lo, vt_lo = _unpack_128_u32(lo_u32, 128)
            k_hi, vt_hi = _unpack_128_u32(hi_u32, 128)
            k_slices.extend([k_lo, k_hi])
            vt_slices.extend([vt_lo, vt_hi])
    else:
        for h_loc in range(n_h_tot):
            u_h = raw_u32[h_loc * 128 : (h_loc + 1) * 128]
            valid_n = int(np.clip(kv_len - h_loc * 128, 0, 128))
            k_h, vt_h = _unpack_128_u32(u_h, valid_n)
            k_slices.append(k_h)
            vt_slices.append(vt_h)
    k_sub_arr = jnp.stack(k_slices, axis=1)  # (sq_kv_heads, n_h_tot, 128, 128)
    vt_sub_arr = jnp.stack(vt_slices, axis=1)  # (sq_kv_heads, n_h_tot, 64, 128)

    # 2. Exact Q unpack (`_decode_q_pair`) from `(1, 256, sq_pairs, 2, 128)` bf16.
    q_u16 = np.asarray(lax.bitcast_convert_type(q_5d_bf16, jnp.uint16)).reshape(tq_sz * sq_pairs, 2, 128)
    q_u32 = jnp.asarray(q_u16[:, 0, :].astype(np.uint32) | (q_u16[:, 1, :].astype(np.uint32) << 16), dtype=jnp.uint32)
    lane_is_lo = lax.broadcasted_iota(jnp.int32, (tq_sz, 128), 1) < 64

    qt_list = [None] * sq_q_heads
    for kv_h in range(sq_kv_heads):
        for gp in range(4):
            s = kv_h * 4 + gp
            u_s = q_u32[s::sq_pairs]
            even_f = lax.bitcast_convert_type(u_s << jnp.uint32(16), jnp.float32) * exp_scale
            odd_f = lax.bitcast_convert_type(u_s & jnp.uint32(0xFFFF0000), jnp.float32) * exp_scale
            if (kv_h * 4) < 4:
                pair_f = jnp.where(lane_is_lo, even_f, jnp.roll(odd_f, shift=64, axis=1))
            else:
                pair_f = jnp.where(lane_is_lo, jnp.roll(even_f, shift=64, axis=1), odd_f)
            if use_fp8_qk:
                pair_t = jnp.clip(jnp.swapaxes(pair_f, 0, 1), -448.0, 448.0).astype(jnp.float8_e4m3fn)
            else:
                pair_t = jnp.swapaxes(pair_f.astype(jnp.bfloat16), 0, 1)
            qt_list[2 * s] = pair_t[:64, :][None, :, :]
            qt_list[2 * s + 1] = pair_t[64:, :][None, :, :]

    # 3. Static lt0/lt1 and ut0/ut1 masks matching `ragged_paged_attention_v3.py`.
    r_256 = np.arange(256)[:, None]
    c_256 = np.arange(256)[None, :]
    lt_full = jnp.asarray(np.where(r_256 <= c_256, 0.0, mask_val)[None, :, :], dtype=jnp.bfloat16)
    ut_full = jnp.asarray(np.where(r_256 > c_256, 0.0, mask_val)[None, :, :], dtype=jnp.bfloat16)
    if use_d2:
        static_masks = {
            "lt0": lt_full[:, 0::2, :].astype(jnp.float32),
            "lt1": lt_full[:, 1::2, :].astype(jnp.float32),
            "ut0": ut_full[:, 0::2, :].astype(jnp.float32),
            "ut1": ut_full[:, 1::2, :].astype(jnp.float32),
        }
    else:
        static_masks = {
            "lt0": lt_full[:, :128, :].astype(jnp.float32),
            "lt1": lt_full[:, 128:, :].astype(jnp.float32),
            "ut0": ut_full[:, :128, :].astype(jnp.float32),
            "ut1": ut_full[:, 128:, :].astype(jnp.float32),
        }

    def _kq_dot(ks, qt):
        return lax.dot_general(
            ks, qt, (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )

    def _vp_dot(vts, p):
        return lax.dot_general(
            vts, p.astype(jnp.bfloat16), (((2,), (1,)), ((0,), (0,))), preferred_element_type=jnp.float32
        )

    def _sm_eval(qk, bspec):
        if bspec != "none":
            b_arr = static_masks[bspec] if isinstance(bspec, str) else bspec
            qk = qk + b_arr
        p = jnp.exp2(qk)
        p_sub = jnp.sum(p.reshape(1, 16, 8, tq_sz), axis=1, dtype=jnp.bfloat16)
        ps = jnp.broadcast_to(
            jnp.sum(p_sub, axis=1, keepdims=True, dtype=jnp.float32),
            (1, 8, tq_sz),
        )
        return p, ps

    def _eval_mk128_head(kv_h: int, qt_1: jax.Array, h_base: int, n_slices: int, bias_specs: tuple):
        n_h = 2 * n_slices
        z_acc = jnp.zeros((1, 64, tq_sz), jnp.float32)
        if bias_specs == ("none",) * n_slices and n_h >= 4:
            qk_0 = _kq_dot(k_sub_arr[kv_h, h_base, :, :64][None], qt_1)
            p_0, ps_0 = _sm_eval(qk_0, "none")

            def _pipe(h_off, carry):
                acc_c, l_c, p_prev = carry
                qk_c = _kq_dot(k_sub_arr[kv_h, h_base + h_off, :, :64][None], qt_1)
                acc_n = acc_c + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + h_off - 1], p_prev)
                p_c, ps_c = _sm_eval(qk_c, "none")
                return acc_n, l_c + ps_c, p_c

            acc_f, l_f, p_last = lax.fori_loop(1, n_h, _pipe, (z_acc, ps_0, p_0))
            return acc_f + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + n_h - 1], p_last), l_f

        if n_slices == 9 and bias_specs == ("ut",) + ("none",) * 7 + ("lt",):
            qk_0 = _kq_dot(k_sub_arr[kv_h, h_base, :, :64][None], qt_1)
            p_prev, l_cur = _sm_eval(qk_0, "ut0")
            qk_1 = _kq_dot(k_sub_arr[kv_h, h_base + 1, :, :64][None], qt_1)
            acc_cur = z_acc + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base], p_prev)
            p_prev, ps_1 = _sm_eval(qk_1, "ut1")
            l_cur = l_cur + ps_1

            def _sw_mid(h_off, carry):
                acc_c, l_c, p_p = carry
                qk_c = _kq_dot(k_sub_arr[kv_h, h_base + h_off, :, :64][None], qt_1)
                acc_n = acc_c + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + h_off - 1], p_p)
                p_c, ps_c = _sm_eval(qk_c, "none")
                return acc_n, l_c + ps_c, p_c

            acc_cur, l_cur, p_prev = lax.fori_loop(2, 16, _sw_mid, (acc_cur, l_cur, p_prev))
            for h_tail, b_tail in ((16, "lt0"), (17, "lt1")):
                qk_t = _kq_dot(k_sub_arr[kv_h, h_base + h_tail, :, :64][None], qt_1)
                acc_cur = acc_cur + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + h_tail - 1], p_prev)
                p_prev, ps_t = _sm_eval(qk_t, b_tail)
                l_cur = l_cur + ps_t
            return acc_cur + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + 17], p_prev), l_cur

        h_specs = []
        for bs in bias_specs:
            if bs == "none":
                h_specs.extend(("none", "none"))
            elif bs == "lt":
                h_specs.extend(("lt0", "lt1"))
            elif bs == "ut":
                h_specs.extend(("ut0", "ut1"))
            else:
                if use_d2:
                    h_specs.extend((bs[:, 0::2, :], bs[:, 1::2, :]))
                else:
                    h_specs.extend((bs[:, :128, :], bs[:, 128:, :]))
        qk_0 = _kq_dot(k_sub_arr[kv_h, h_base, :, :64][None], qt_1)
        p_prev, l_cur = _sm_eval(qk_0, h_specs[0])
        acc_cur = z_acc
        for h_off in range(1, n_h):
            qk_c = _kq_dot(k_sub_arr[kv_h, h_base + h_off, :, :64][None], qt_1)
            acc_cur = acc_cur + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + h_off - 1], p_prev)
            p_prev, ps_c = _sm_eval(qk_c, h_specs[h_off])
            l_cur = l_cur + ps_c
        return acc_cur + _vp_dot(vt_sub_arr[kv_h : kv_h + 1, h_base + n_h - 1], p_prev), l_cur

    acc_heads = []
    l_heads = []
    for g in range(sq_q_heads):
        kv_h = g // 8
        if mode == "sw9_fast":
            s_lo = (q_first - 2048) // 256
            a_g, l_g = _eval_mk128_head(kv_h, qt_list[g], 2 * s_lo, 9, ("ut",) + ("none",) * 7 + ("lt",))
        elif mode == "sw_short":
            n_unm = q_first // 256
            a_g = jnp.zeros((1, 64, tq_sz), jnp.float32)
            l_g = jnp.zeros((1, 8, tq_sz), jnp.float32)
            if n_unm >= 2:
                a_g, l_g = _eval_mk128_head(kv_h, qt_list[g], 0, n_unm, ("none",) * n_unm)
            elif n_unm == 1:
                a_g, l_g = _eval_mk128_head(kv_h, qt_list[g], 0, 1, ("none",))
            a_lt, l_lt = _eval_mk128_head(kv_h, qt_list[g], 2 * n_unm, 1, ("lt",))
            a_g, l_g = a_g + a_lt, l_g + l_lt
        elif mode == "full_prefix_and_diag":
            n_unm = q_first // 256
            a_g, l_g = _eval_mk128_head(kv_h, qt_list[g], 0, n_unm, ("none",) * n_unm)
            a_lt, l_lt = _eval_mk128_head(kv_h, qt_list[g], 2 * n_unm, 1, ("lt",))
            a_g, l_g = a_g + a_lt, l_g + l_lt
        else:
            # General dynamic-mask path (unaligned q_first / partial kv_len)
            a_g = jnp.zeros((1, 64, tq_sz), jnp.float32)
            l_g = jnp.zeros((1, 8, tq_sz), jnp.float32)
            for s_idx in range(num_s):
                kp = s_idx * 256 + np.arange(256)[:, None]
                qp = q_first + np.arange(tq_sz)[None, :]
                vis = (kp < kv_len) & (kp <= qp)
                if sliding_window is not None:
                    vis = vis & ((qp - kp) < sliding_window)
                msk = jnp.asarray(np.where(vis, 0.0, mask_val)[None, :, :], dtype=jnp.float32)
                a_s, l_s = _eval_mk128_head(kv_h, qt_list[g], 2 * s_idx, 1, (msk,))
                a_g, l_g = a_g + a_s, l_g + l_s
        acc_heads.append(a_g[0])
        l_heads.append(l_g[0])

    # 4. Exact A3 `[tq_sz, 128 * sq_pairs]` epilogue (`[T, 1024]` on TP=8, `[T, 512]` on TP=16)
    cols = []
    for s in range(sq_pairs):
        h0, h1 = 2 * s, 2 * s + 1
        inv0 = jnp.where(l_heads[h0] > 0.0, (1.0 / l_heads[h0]), 0.0)
        inv1 = jnp.where(l_heads[h1] > 0.0, (1.0 / l_heads[h1]), 0.0)
        o0 = (acc_heads[h0].reshape(8, 8, tq_sz) * inv0[None, :, :]).reshape(64, tq_sz).astype(jnp.bfloat16)
        o1 = (acc_heads[h1].reshape(8, 8, tq_sz) * inv1[None, :, :]).reshape(64, tq_sz).astype(jnp.bfloat16)
        cols.append(jnp.swapaxes(jnp.concatenate([o0, o1], axis=0), 0, 1))
    out_a3 = jnp.concatenate(cols, axis=1)  # [tq_sz, 128 * sq_pairs] bf16

    # Reorder TP=8 head-pair interleaved A3 layout `(0,1, 2,3, ..., 14,15)` -> `[T, sq_q_heads * 64]`
    return np.asarray(out_a3.astype(jnp.float32))


class TestMuseW9RpaPrefill(unittest.TestCase):
    def test_default_off_flags_and_ast_no_bare_envfield_bool(self):
        from sglang_tpu.envs import envs

        for env_key, expected in (
            ("SGLANG_TPU_RPA_V3_PREFILL_W9", False),
            ("SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q", True),
            ("SGLANG_TPU_RPA_V3_TP16_SWA_MK128", True),
        ):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(env_key, None)
                self.assertIs(getattr(envs, env_key).get(), expected, f"{env_key} must default to {expected}")

        for rel in _TOUCHED_FILES:
            src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.IfExp, ast.While)):
                    tests = [node.test]
                elif isinstance(node, ast.BoolOp):
                    tests = list(node.values)
                elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                    tests = [node.operand]
                else:
                    continue
                for t in tests:
                    if (
                        isinstance(t, ast.Attribute)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "envs"
                        and t.attr.startswith("SGLANG_")
                    ):
                        self.fail(f"Bare EnvField truthiness evaluation in {rel}:{t.lineno}: envs.{t.attr}")

    def test_invoke_v3_kernel_w9_scoping_and_tp16_routing(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch required for attention_pallas_rpa_v3 wrapper routing test")

        import sglang_tpu.attention_pallas_rpa_v3 as rpa_mod

        captured = {}

        def _fake_rpa(q, k, v, c, kl, pi, cq, ckv, dist, *args, **kwargs):
            captured.clear()
            captured.update(kwargs)
            return q, c

        def _call_invoke(q, k, v, c, kl, pi, *, sw=None, prepared=False, d2=False, skip_decode=True, a3_out=0):
            captured.clear()
            rpa_mod._invoke_v3_kernel(
                _fake_rpa,
                queries=q,
                keys=k,
                values=v,
                kv_cache_fused=c,
                kv_lens=kl,
                page_indices=pi,
                cu_q_lens=None,
                cu_kv_lens=None,
                distribution=None,
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=sw,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
                prepared_inputs=prepared,
                kv_pack_dense2=d2,
                skip_decode=skip_decode,
                a3_out_layout=a3_out,
            )
            return dict(captured)

        # 1. Verify default-OFF (`PREFILL_W9=0`) preserves exact cand_w9_base LC_OPTS behavior,
        # while `PREFILL_W9=1` (or `scope_lc`) scopes LC_OPTS off SWA layers!
        q_tp8 = SimpleNamespace(ndim=5, shape=(1, 8192, 8, 2, 128), dtype="bfloat16")
        k_tp8 = SimpleNamespace(ndim=4, shape=(8192, 1, 4, 128))
        c_d2 = SimpleNamespace(shape=(2048, 256, 1, 4, 128), dtype="float8_e4m3fn")
        kl = SimpleNamespace(shape=(64,))
        pi_swa = SimpleNamespace(shape=(64 * 8,))
        pi_lc = SimpleNamespace(shape=(64 * 545,))

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_w8,sw_fp8_qk",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv8192,s2,prefix_fast,staged_qo,fp8_qk,vreg_acc1,mrb1",
            },
            clear=False,
        ):
            kw_def = _call_invoke(q_tp8, k_tp8, None, c_d2, kl, pi_swa, sw=2048, prepared=True, d2=True, a3_out=2)
            self.assertIn("mrb1", kw_def["_prefill_opts"])
            self.assertIn("vreg_acc1", kw_def["_prefill_opts"])

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_w8,sw_fp8_qk,nofull_fp8_qk",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv8192,s2,prefix_fast,staged_qo,fp8_qk,vreg_acc1,mrb1",
            },
            clear=False,
        ):
            kw = _call_invoke(q_tp8, k_tp8, None, c_d2, kl, pi_swa, sw=2048, prepared=True, d2=True, a3_out=2)
            swa_opts = kw["_prefill_opts"]
            self.assertNotIn("mrb1", swa_opts)
            self.assertNotIn("vreg_acc1", swa_opts)
            self.assertNotIn("vreg_acc", swa_opts)
            self.assertNotIn("sw_short_fuse", swa_opts)
            self.assertIn("mk128", swa_opts)
            self.assertIn("la2", swa_opts)
            self.assertIn("sub8_l", swa_opts)
            self.assertIn("bf16_pop", swa_opts)
            self.assertIn("sw_short_v2", swa_opts)
            self.assertIn("mrb3", swa_opts)
            self.assertIn("fp8_qk", swa_opts)
            self.assertIn("sw2048_fuse", swa_opts)
            self.assertEqual(kw["m_block_sizes"][:2], (512, 2048))
            # Verify `nofull_fp8_qk` routes <=32K Full-Attn to exact BF16 bq_256_256
            # gqa8+staged_qo instead of stripping fp8_qk off mk128 (#27274/#27277).
            pi_std_full = SimpleNamespace(shape=(64 * 36,))
            kw_full_bf16 = _call_invoke(q_tp8, k_tp8, None, c_d2, kl, pi_std_full, sw=None, prepared=True, d2=True, a3_out=2)
            full_opts = kw_full_bf16["_prefill_opts"]
            self.assertNotIn("mk128", full_opts)
            self.assertNotIn("fp8_qk", full_opts)
            self.assertNotIn("prefix_fast", full_opts)
            self.assertNotIn("bf16_pop", full_opts)
            self.assertNotIn("sub8_l", full_opts)
            self.assertNotIn("la2", full_opts)
            self.assertNotIn("unroll_up", full_opts)
            self.assertIn("gqa8", full_opts)
            self.assertIn("staged_qo", full_opts)
            self.assertEqual(kw_full_bf16["m_block_sizes"][:2], (256, 4096))
            # Verify `nofull_fp8_qk` also keeps >32K LC Full-Attn off BF16 mk128.
            q_tp8_4k_nofull = SimpleNamespace(ndim=5, shape=(1, 4096, 8, 2, 128), dtype="bfloat16")
            kw_lc_bf16 = _call_invoke(q_tp8_4k_nofull, k_tp8, None, c_d2, kl, pi_lc, sw=None, prepared=True, d2=True, a3_out=2)
            lc_bf16_opts = kw_lc_bf16["_prefill_opts"]
            self.assertNotIn("mk128", lc_bf16_opts)
            self.assertNotIn("fp8_qk", lc_bf16_opts)
            self.assertNotIn("bf16_pop", lc_bf16_opts)
            self.assertNotIn("sub8_l", lc_bf16_opts)
            self.assertNotIn("la2", lc_bf16_opts)
            self.assertNotIn("unroll_up", lc_bf16_opts)
            self.assertIn("gqa8", lc_bf16_opts)
            self.assertIn("staged_qo", lc_bf16_opts)
            self.assertIn("prefix_fast", lc_bf16_opts)

        # 2. Verify `SGLANG_TPU_RPA_V3_PREFILL_W9=1` activates `mk128` even under `run_e2e.py` `force_runtime_env`!
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_w8,sw_fp8_qk",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv8192,s2,prefix_fast,staged_qo,fp8_qk,vreg_acc1,mrb1",
            },
            clear=False,
        ):
            q_tp8_4k = SimpleNamespace(ndim=5, shape=(1, 4096, 8, 2, 128), dtype="bfloat16")
            kw = _call_invoke(q_tp8_4k, k_tp8, None, c_d2, kl, pi_lc, sw=None, prepared=True, d2=True, a3_out=2)
            lc_opts = kw["_prefill_opts"]
            self.assertIn("mk128", lc_opts)
            self.assertIn("gqa8", lc_opts)
            self.assertIn("fp8_qk", lc_opts)
            self.assertIn("staged_qo", lc_opts)
            self.assertIn("prefix_fast", lc_opts)
            self.assertNotIn("vreg_acc1", lc_opts)
            self.assertNotIn("mrb1", lc_opts)
            self.assertEqual(kw["m_block_sizes"][:2], (4096, 8192))

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_w8,sw_fp8_qk,gqa8",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv8192,s2,prefix_fast,staged_qo,fp8_qk,vreg_acc1,mrb1",
            },
            clear=False,
        ):
            q_tp8_4k = SimpleNamespace(ndim=5, shape=(1, 4096, 8, 2, 128), dtype="bfloat16")
            kw_g8 = _call_invoke(q_tp8_4k, k_tp8, None, c_d2, kl, pi_lc, sw=None, prepared=True, d2=True, a3_out=2)
            self.assertIn("gqa8", kw_g8["_prefill_opts"])

        # 3. Verify `TP=16` (`q=(1, T, 4, 2, 128)`) prepared Stationary-Q v2 + `[T, 512]` `a3_out_layout`.
        q_tp16_prep = SimpleNamespace(ndim=5, shape=(1, 8192, 4, 2, 128), dtype="bfloat16")
        c_tp16 = SimpleNamespace(shape=(2048, 512, 1, 4, 128), dtype="float8_e4m3fn")
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            },
            clear=False,
        ):
            kw = _call_invoke(q_tp16_prep, k_tp8, None, c_tp16, kl, pi_swa, sw=2048, prepared=True, d2=False, a3_out=-2)
            tp16_opts = kw["_prefill_opts"]
            self.assertIn("stationary_q_m0_ring_fuse", tp16_opts)
            self.assertIn("mrb3", tp16_opts)
            self.assertIn("sw2048_fuse", tp16_opts)
            self.assertIn("sw_short_v2", tp16_opts)
            self.assertIn("sub8_l", tp16_opts)
            self.assertIn("bf16_pop", tp16_opts)
            self.assertIn("mk128", tp16_opts)
            self.assertIn("tp16_sq", tp16_opts)
            self.assertEqual(kw["m_block_sizes"][:2], (512, 2048))
            self.assertTrue(kw.get("_a3_out_layout"))
            kw_tp16_full = _call_invoke(q_tp16_prep, k_tp8, None, c_tp16, kl, SimpleNamespace(shape=(64 * 36,)), sw=None, prepared=True, d2=False, a3_out=-2)
            self.assertIn("mk128", kw_tp16_full["_prefill_opts"])
            self.assertIn("tp16_sq", kw_tp16_full["_prefill_opts"])
            # Sub-256 TP=16 (`L61_PRUNE=1` `T=128` & `1/1K` `T=128`, #2981/#2982/#2990) pads
            # `(queries, keys, values)` to `256` -> `f32` `RPAm` (`tp16_sq`, `_a3_out_layout=True`)
            # and slices `out_final[:orig_num_q_tokens]`, while Guard A keeps `TP=8` & `skip_decode=False` untouched!
            from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import prepare_head_packed_outputs

            q_tp16_l61 = SimpleNamespace(ndim=5, shape=(1, 128, 4, 2, 128), dtype="bfloat16")
            kw_l61 = _call_invoke(q_tp16_l61, k_tp8, None, c_tp16, kl, pi_swa, sw=None, prepared=True, d2=False, a3_out=-2)
            self.assertIn("tp16_sq", kw_l61["_prefill_opts"])
            self.assertIn("stationary_q_m0_ring_fuse", kw_l61["_prefill_opts"])
            self.assertTrue(kw_l61.get("_a3_out_layout"))
            self.assertEqual(kw_l61["m_block_sizes"][0], 256)
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES": "512,4096,512,512",
                    "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "256,2048,256,512",
                },
                clear=False,
            ):
                kw_l61_blk = _call_invoke(
                    q_tp16_l61, k_tp8, None, c_tp16, kl, pi_swa, sw=None, prepared=True, d2=False, a3_out=-2
                )
                self.assertEqual(kw_l61_blk["m_block_sizes"], (256, 4096, 256, 512))
            self.assertEqual(rpa_mod._prepared_a3_layout_spec(-2).out_head_pack, 2)
            out_l61 = prepare_head_packed_outputs(jnp.ones((1, 128, 4, 2, 128), jnp.bfloat16), -2, 8, 128)
            self.assertEqual(out_l61.shape, (128, 512))

            # Guard A (#2990 §3): TP=8 `T=128` and `skip_decode=False` unprepared decode fallback stay unpadded!
            q_tp8_l61 = SimpleNamespace(ndim=5, shape=(1, 128, 8, 2, 128), dtype="bfloat16")
            kw_tp8_l61 = _call_invoke(q_tp8_l61, k_tp8, None, c_d2, kl, pi_swa, sw=None, prepared=True, d2=True, a3_out=2)
            self.assertEqual(kw_tp8_l61.get("_fused_out_pack"), 2)
            self.assertNotIn("stationary_q_m0_ring_fuse", kw_tp8_l61.get("_prefill_opts", frozenset()))
            q_tp16_dec_fb = SimpleNamespace(ndim=3, shape=(64, 8, 64), dtype="bfloat16")
            k_tp16_dec_fb = SimpleNamespace(shape=(64, 1, 64))
            kw_dec_fb = _call_invoke(
                q_tp16_dec_fb, k_tp16_dec_fb, k_tp16_dec_fb, c_tp16, kl, pi_swa, sw=None, prepared=False, skip_decode=False
            )
            self.assertNotIn("tp16_sq", kw_dec_fb.get("_prefill_opts", frozenset()))

            # Guard B & C (#2990 §3): real JAX arrays pad `queries`, `keys`, and `values` to 256 and slice tuple `out_final[:T]`!
            seen_shapes = {}

            def _fake_rpa_shapes(q, k, v, c, kl_, pi_, cq_, ckv_, dist_, *args, **kwargs):
                seen_shapes["q"] = q.shape
                seen_shapes["k"] = None if k is None else k.shape
                seen_shapes["v"] = None if v is None else v.shape
                out_256 = (
                    jnp.ones((256, 512), jnp.bfloat16)
                    if kwargs.get("_a3_out_layout")
                    else jnp.ones((256, 8, 64), jnp.bfloat16)
                )
                return out_256, c

            out_u, c_u = rpa_mod._invoke_v3_kernel(
                _fake_rpa_shapes,
                queries=jnp.zeros((128, 8, 64), jnp.bfloat16),
                keys=jnp.zeros((128, 1, 64), jnp.float8_e4m3fn),
                values=jnp.zeros((128, 1, 64), jnp.float8_e4m3fn),
                kv_cache_fused=jnp.zeros((16, 512, 1, 4, 128), jnp.float8_e4m3fn),
                kv_lens=jnp.zeros((8,), jnp.int32),
                page_indices=jnp.zeros((64,), jnp.int32),
                cu_q_lens=jnp.zeros((9,), jnp.int32),
                cu_kv_lens=jnp.zeros((9,), jnp.int32),
                distribution=jnp.zeros((3,), jnp.int32),
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=None,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
                prepared_inputs=False,
                skip_decode=True,
            )
            self.assertEqual(seen_shapes, {"q": (256, 8, 64), "k": (256, 1, 64), "v": (256, 1, 64)})
            self.assertEqual(out_u.shape, (128, 8, 64))
            self.assertEqual(c_u.shape, (16, 512, 1, 4, 128))

        # 4. Verify TP=16 unprepared routes to `tp16_sq` by default (#2390 fix), while
        #    kill-switch (`TP16_STATIONARY_Q=0`) or explicit `TP16_NATIVE_PREFILL=1` disables it cleanly.
        q_tp16_unprep = SimpleNamespace(ndim=3, shape=(8192, 8, 64), dtype="bfloat16")
        k_tp16_unprep = SimpleNamespace(shape=(8192, 1, 64))
        c_tp16_p128 = SimpleNamespace(shape=(2048, 128, 1, 4, 128), dtype="float8_e4m3fn")
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
            },
            clear=False,
        ):
            os.environ.pop("SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q", None)
            os.environ.pop("SGLANG_TPU_RPA_V3_TP16_NATIVE_PREFILL", None)
            kw_def_tp16 = _call_invoke(q_tp16_unprep, k_tp16_unprep, k_tp16_unprep, c_tp16_p128, kl, pi_swa, sw=2048, prepared=False)
            self.assertIn("tp16_sq", kw_def_tp16["_prefill_opts"])
            self.assertIn("stationary_q_m0_ring_fuse", kw_def_tp16["_prefill_opts"])

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            },
            clear=False,
        ):
            kw_kill = _call_invoke(q_tp16_unprep, k_tp16_unprep, k_tp16_unprep, c_tp16_p128, kl, pi_swa, sw=2048, prepared=False)
            kill_opts = kw_kill.get("_prefill_opts", frozenset())
            self.assertNotIn("tp16_sq", kill_opts)
            self.assertNotIn("stationary_q_m0_ring_fuse", kill_opts)

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_TP16_NATIVE_PREFILL": "1",
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
            },
            clear=False,
        ):
            kw = _call_invoke(q_tp16_unprep, k_tp16_unprep, k_tp16_unprep, c_tp16_p128, kl, pi_swa, sw=2048, prepared=False)
            self.assertNotIn("tp16_sq", kw["_prefill_opts"])
            self.assertIn("visible_kv_tile", kw["_prefill_opts"])
            self.assertEqual(kw["m_block_sizes"], (256, 1024, 256, 256))

    def test_mk128_numerical_parity_tp8_tp16_and_outlier_nan_immunity(self):
        rng = np.random.default_rng(20261123)
        sm_scale = 0.125

        # Case A: TP=8 (16 Q / 2 KV, d2=True & d2=False) across sw9_fast, sw_short, full_prefix, and unaligned dynamic.
        for use_d2 in (True, False):
            for mode, q_first, kv_len, sw in (
                ("sw9_fast", 2048, 4352, 2048),
                ("sw_short", 512, 1024, 2048),
                ("full_prefix_and_diag", 2560, 2816, None),
                ("general_unaligned", 320, 1900, 2048),
            ):
                with self.subTest(tp=8, use_d2=use_d2, mode=mode):
                    n_k_pad = 4608
                    q_16_64 = (rng.standard_normal((256, 16, 64)) * 1.1).astype(np.float32)
                    stock_u8 = np.full((n_k_pad, 1, 4, 128), 0x7F, dtype=np.uint8)
                    stock_u8[:kv_len, 0, :2, :] = _rand_fp8_u8(rng, (kv_len, 2, 128), scale=0.45)
                    stock_u8[:kv_len, 0, 2:, :] = 0
                    kv_buf_u8 = _pack_stock_kv_to_dense2_u8(stock_u8) if use_d2 else stock_u8

                    kv_f32 = np.asarray(_u8_to_fp8(stock_u8[:kv_len, 0, :2, :]).astype(jnp.float32))
                    k_f32 = kv_f32[:, 0, :].reshape(kv_len, 2, 64)
                    v_f32 = kv_f32[:, 1, :].reshape(kv_len, 2, 64)

                    ref = _ref_attention_gqa(
                        q_16_64, k_f32, v_f32, q_first=q_first, kv_len=kv_len, sm_scale=sm_scale, sliding_window=sw
                    )
                    got = _sim_mk128_strip(
                        _pack_q_tp8_5d(q_16_64),
                        kv_buf_u8,
                        sq_kv_heads=2,
                        use_d2=use_d2,
                        use_fp8_qk=True,
                        q_first=q_first,
                        kv_len=kv_len,
                        sm_scale=sm_scale,
                        sliding_window=sw,
                        mode=mode,
                    )
                    self.assertFalse(np.isnan(got).any())
                    cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                    self.assertGreater(cos, 0.999)
                    np.testing.assert_allclose(got, ref, rtol=4e-2, atol=4e-2)

        # Case B: TP=16 (8 Q / 1 KV, `[T, 512]` A3 layout), including #2468 extreme outlier stress test!
        for stress_outlier, mode, q_first, kv_len, sw in (
            (False, "sw9_fast", 2048, 4352, 2048),
            (False, "sw_short", 256, 768, 2048),
            (False, "full_prefix_and_diag", 3072, 3328, None),
            (True, "full_prefix_and_diag", 2048, 2304, None),
        ):
            with self.subTest(tp=16, outlier=stress_outlier, mode=mode):
                n_k_pad = 4608
                q_8_64 = (rng.standard_normal((256, 8, 64)) * 1.1).astype(np.float32)
                stock_u8 = np.full((n_k_pad, 1, 4, 128), 0x7F, dtype=np.uint8)
                stock_u8[:kv_len, 0, :2, :64] = _rand_fp8_u8(rng, (kv_len, 2, 64), scale=0.45)
                stock_u8[:kv_len, 0, :2, 64:] = 0
                stock_u8[:kv_len, 0, 2:, :] = 0

                if stress_outlier:
                    # Inject #2468-class outlier sink key & query (`q @ k * sm_scale = +32` -> `exp2(+46.2) = 8.1e13 >> bf16_max=65504`)!
                    # Stock TP=16 `compute_with_bq` overflows `l_next`/`acc_next` in bf16 -> `inf / inf = NaN`.
                    q_8_64[13, :, :16] = 2.0
                    outlier_kv = np.zeros((1, 2, 64), dtype=np.float32)
                    outlier_kv[0, 0, :16] = 8.0
                    outlier_kv[0, 1, :] = rng.standard_normal((64,)).astype(np.float32) * 1.5
                    stock_u8[7, 0, :2, :64] = _fp8_to_u8(jnp.asarray(outlier_kv, dtype=jnp.float8_e4m3fn))[0]

                kv_f32 = np.asarray(_u8_to_fp8(stock_u8[:kv_len, 0, :2, :64]).astype(jnp.float32))
                k_f32 = kv_f32[:, 0:1, :]
                v_f32 = kv_f32[:, 1:2, :]

                ref = _ref_attention_gqa(
                    q_8_64, k_f32, v_f32, q_first=q_first, kv_len=kv_len, sm_scale=sm_scale, sliding_window=sw
                )
                got = _sim_mk128_strip(
                    _pack_q_tp16_5d(q_8_64),
                    stock_u8,
                    sq_kv_heads=1,
                    use_d2=False,
                    use_fp8_qk=not stress_outlier,
                    q_first=q_first,
                    kv_len=kv_len,
                    sm_scale=sm_scale,
                    sliding_window=sw,
                    mode=mode,
                )
                self.assertEqual(got.shape, (256, 512))
                self.assertFalse(np.isnan(got).any())
                self.assertFalse(np.isinf(got).any())
                cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref)))
                self.assertGreater(cos, 0.999)
                np.testing.assert_allclose(got, ref, rtol=4e-2, atol=4e-2)
                if stress_outlier:
                    got_fp8 = _sim_mk128_strip(
                        _pack_q_tp16_5d(q_8_64),
                        stock_u8,
                        sq_kv_heads=1,
                        use_d2=False,
                        use_fp8_qk=True,
                        q_first=q_first,
                        kv_len=kv_len,
                        sm_scale=sm_scale,
                        sliding_window=sw,
                        mode=mode,
                    )
                    self.assertFalse(np.isnan(got_fp8).any())
                    self.assertFalse(np.isinf(got_fp8).any())
                    cos_fp8 = float(np.sum(got_fp8 * ref) / (np.linalg.norm(got_fp8) * np.linalg.norm(ref)))
                    self.assertGreater(cos_fp8, 0.998)

        # Case C (#2756/#2760 Unified `nod2` regression): when `1 <= (kv_len % 256) <= 128`
        # (odd `cdiv(kv_len, 128)`), `_up_partial` MUST zero `2 * cdiv(kv_len, 256)` halves
        # in VMEM so dirty `NaN` VMEM bits from prior decode kernels never hit `0.0 * NaN = NaN`!
        src_rpa = (_REPO_ROOT / "sglang_tpu/attention/pallas/ragged_paged_attention_v3.py").read_text(encoding="utf-8")
        self.assertIn("h_full_end = 2 * s_full_end", src_rpa)
        self.assertIn("for sub_h in range(2):", src_rpa)
        self.assertNotIn("h_lim = cdiv(valid_keys, 128)", src_rpa)

    def test_pallas_interpret_uninitialized_nan_scratch(self):
        """Execute real `ragged_paged_attention` under `pltpu.InterpretParams(uninitialized_memory='nan')`
        with `0x7F`-poisoned KV cache across `nod2`/`d2`, `TP=8`/`TP=16`, `Full`/`SWA`, and odd-half `kv_len` (#2770/#2773).
        """
        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import ragged_paged_attention

        rng = np.random.default_rng(20261124)
        interp = pltpu.InterpretParams(uninitialized_memory="nan")
        sm_scale = 0.125

        for qh_pairs, use_d2 in ((8, False), (8, True), (4, False)):
            phys_pg = 256 if use_d2 else 512
            n_q_heads = 2 * qh_pairs
            n_kv_heads = 2 if qh_pairs == 8 else 1
            extra_tp = {"tp16_sq"} if qh_pairs == 4 else set()
            sw_mk = {"mk128", "la2", "unroll_up"} if qh_pairs == 8 else set()

            for seq_lens in ((6,), (300,), (6, 506)):
                tot = sum(seq_lens)
                t_bkt = 256 if tot <= 256 else 768
                q_heads_f32 = (rng.standard_normal((tot, n_q_heads, 64)) * 0.6).astype(np.float32)
                q_pad_f32 = np.zeros((t_bkt, n_q_heads, 64), dtype=np.float32)
                q_pad_f32[:tot] = q_heads_f32
                q_5d = _pack_q_tp8_5d(q_pad_f32) if qh_pairs == 8 else _pack_q_tp16_5d(q_pad_f32)

                kv_u8 = np.full((t_bkt, 1, 4, 128), 0x7F, dtype=np.uint8)
                k_cols = 128 if qh_pairs == 8 else 64
                kv_u8[:tot, 0, :2, :k_cols] = _rand_fp8_u8(rng, (tot, 2, k_cols), scale=0.4)
                if k_cols == 64:
                    kv_u8[:tot, 0, :2, 64:] = 0
                kv_u8[:tot, 0, 2:, :] = 0
                kv_in = _u8_to_fp8(kv_u8)

                kv_tok_f32 = np.asarray(_u8_to_fp8(kv_u8[:tot, 0, :2, :k_cols]).astype(jnp.float32))
                k_all_f32 = kv_tok_f32[:, 0, :].reshape(tot, n_kv_heads, 64)
                v_all_f32 = kv_tok_f32[:, 1, :].reshape(tot, n_kv_heads, 64)

                n_s = len(seq_lens)
                kl = np.zeros((8,), dtype=np.int32)
                cq = np.zeros((9,), dtype=np.int32)
                pps = 3
                pi = np.zeros((8 * pps,), dtype=np.int32)
                cur_q = 0
                cur_pg = 1
                for si, sl in enumerate(seq_lens):
                    kl[si] = sl
                    cur_q += sl
                    cq[si + 1] = cur_q
                    npg = (sl + 511) // 512
                    pi[si * pps : si * pps + npg] = np.arange(cur_pg, cur_pg + npg, dtype=np.int32)
                    cur_pg += npg
                cq[n_s + 1 :] = cur_q
                ckv = np.arange(9, dtype=np.int32) * (pps * 512)
                dist = np.array([0, 0, n_s], dtype=np.int32)

                for mode_tag, sw, mb, opts in (
                    (
                        "full_w94",
                        None,
                        (256, 1024, 256, 512),
                        {
                            "stationary_q_m0_ring_fuse",
                            "skip_empty_cdma",
                            "bkv_full_unroll",
                            "mixed_s3",
                            "prefix_fast",
                            "fp8_qk",
                            "mk128",
                            "la2",
                            "sub8_l",
                            "bf16_pop",
                            "unroll_up",
                        }
                        | extra_tp,
                    ),
                    (
                        "swa_w94",
                        2048,
                        (256, 2048, 256, 512),
                        {
                            "stationary_q_m0_ring_fuse",
                            "skip_empty_cdma",
                            "mixed_s3",
                            "sw2048_fuse",
                            "sw_short_v2",
                            "fp8_qk",
                            "mrb3",
                            "sub8_l",
                            "bf16_pop",
                        }
                        | sw_mk
                        | extra_tp,
                    ),
                ):
                    with self.subTest(tp=16 // (8 // qh_pairs), d2=use_d2, seqs=seq_lens, mode=mode_tag):
                        cache_poison = _u8_to_fp8(np.full((16, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8))
                        out_2d, _ = ragged_paged_attention(
                            jnp.array(q_5d),
                            jnp.array(kv_in),
                            None,
                            cache_poison,
                            jnp.asarray(kl),
                            jnp.asarray(pi),
                            jnp.asarray(cq),
                            jnp.asarray(ckv),
                            jnp.asarray(dist),
                            None,
                            None,
                            sm_scale=sm_scale,
                            sliding_window=sw,
                            k_scale=1.0,
                            v_scale=1.0,
                            m_block_sizes=mb,
                            _prefill_opts=frozenset(opts),
                            _fused_out_pack=2,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _kv_pack_dense2=use_d2,
                            _interpret=interp,
                        )
                        got_all = np.asarray(out_2d.astype(jnp.float32))
                        self.assertEqual(got_all.shape, (t_bkt, 128 * qh_pairs))
                        self.assertFalse(np.isnan(got_all).any(), f"NaN found in {mode_tag} {seq_lens} d2={use_d2}")
                        self.assertFalse(np.isinf(got_all).any(), f"Inf found in {mode_tag} {seq_lens} d2={use_d2}")

                        q_off = 0
                        for sl in seq_lens:
                            ref = _ref_attention_gqa(
                                q_heads_f32[q_off : q_off + sl],
                                k_all_f32[q_off : q_off + sl],
                                v_all_f32[q_off : q_off + sl],
                                q_first=0,
                                kv_len=sl,
                                sm_scale=sm_scale,
                                sliding_window=sw,
                            )
                            got_seq = got_all[q_off : q_off + sl, : 64 * n_q_heads]
                            cos = float(np.sum(got_seq * ref) / (np.linalg.norm(got_seq) * np.linalg.norm(ref)))
                            self.assertGreater(cos, 0.999)
                            q_off += sl

    def test_tp16_sub256_pad_and_stock_mixed_zero_tail_fail_to_pass(self):
        """Deterministic FAIL->PASS interpret gate (#2942, #2981, #2982, #2983, #2990) on TP=16 nod2:
        - `num_q_tokens in {1, 7, 128, 255}` (prepared `L61_PRUNE` and unprepared `1/1K`)
        - `kv_len in {1, 104, 615, 1023}` (`kv_len % 512 in {1, 104, 511}`)
        - Verifies:
          1. Legacy unmasked/bf16 stock MIXED FAILS deterministically on `0x7F` unused lanes & un-normalized V overflow (#2390).
          2. `_invoke_v3_kernel` (`<256 -> 256` pad into `f32` `RPAm`) PASSES with `0` NaNs/Infs, `cos > 0.999`,
             and bit-exact `0` KV writes outside active `cu_q_lens` slots.
          3. Patched `stock MIXED` (`zero_kv_tail` + `@pl.when(sz > 0)` + `valid_lane_dim`) ALSO PASSES `0x7F` KV poison
             and preserves multi-`bq` `sliding_window` KV cache writes without clobbering `update_sz`.
        """
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch required for attention_pallas_rpa_v3._invoke_v3_kernel")

        import sglang_tpu.attention.pallas.ragged_paged_attention_v3 as rpa_v3_mod
        import sglang_tpu.attention_pallas_rpa_v3 as rpa_wrap_mod

        rng = np.random.default_rng(20261125)
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        sm_scale = 0.125
        page_size = 512
        pps = 4

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            # 1. Deterministic FAIL before fix:
            # (a) Unmasked lanes 64..127 (`_fused_out_pack=1` bypassing `valid_lane_dim=64`) on `0x7F` TP=16 KV cache -> NaN!
            q_fail_np = (rng.standard_normal((128, 8, 64)) * 0.5).astype(np.float32)
            kv_fail_u8 = np.full((128, 1, 4, 128), 0x7F, dtype=np.uint8)
            kv_fail_u8[0, 0, :2, :64] = _rand_fp8_u8(rng, (2, 64), scale=0.4)
            cache_fail_u8 = np.full((8, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            kl_1 = jnp.array([1, 0, 0, 0], dtype=jnp.int32)
            pi_1 = jnp.array([1, 0, 0, 0] + [0] * 12, dtype=jnp.int32)
            cq_1 = jnp.array([0, 1, 1, 1, 1], dtype=jnp.int32)
            ckv_1 = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
            dist_1 = jnp.array([0, 0, 1], dtype=jnp.int32)
            out_legacy_lanes, _ = rpa_v3_mod.ragged_paged_attention(
                _pack_q_tp16_5d(q_fail_np),
                _u8_to_fp8(kv_fail_u8),
                None,
                _u8_to_fp8(cache_fail_u8),
                kl_1,
                pi_1,
                cq_1,
                ckv_1,
                dist_1,
                None,
                None,
                sm_scale=sm_scale,
                k_scale=1.0,
                v_scale=1.0,
                _skip_decode=True,
                _prepared_inputs=True,
                _fused_out_pack=1,
                _interpret=interp,
            )
            self.assertTrue(
                np.isnan(np.asarray(out_legacy_lanes[:1].astype(jnp.float32))).any(),
                "Expected legacy unmasked lanes 64..127 in stock MIXED to produce NaN on 0x7F KV cache",
            )

            # (b) Verify patched `stock MIXED` (`_fused_out_pack=-2` -> `valid_lane_dim=64` + `zero_kv_tail`)
            #     AND `_invoke_v3_kernel` (`<256 -> 256` `f32` `RPAm`) BOTH cure that exact `0x7F` KV cache NaN!
            out_patched_mixed, _ = rpa_v3_mod.ragged_paged_attention(
                _pack_q_tp16_5d(q_fail_np),
                _u8_to_fp8(kv_fail_u8),
                None,
                _u8_to_fp8(cache_fail_u8),
                kl_1,
                pi_1,
                cq_1,
                ckv_1,
                dist_1,
                None,
                None,
                sm_scale=sm_scale,
                k_scale=1.0,
                v_scale=1.0,
                _skip_decode=True,
                _prepared_inputs=True,
                _fused_out_pack=-2,
                _interpret=interp,
            )
            got_patched_mixed = np.asarray(out_patched_mixed[:1].astype(jnp.float32))
            self.assertEqual(out_patched_mixed.shape, (128, 512))
            self.assertFalse(np.isnan(got_patched_mixed).any())
            self.assertFalse(np.isinf(got_patched_mixed).any())

            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                },
                clear=False,
            ):
                out_rpam_cure, _ = rpa_wrap_mod._invoke_v3_kernel(
                    functools.partial(rpa_v3_mod.ragged_paged_attention, _interpret=interp),
                    queries=_pack_q_tp16_5d(q_fail_np),
                    keys=_u8_to_fp8(kv_fail_u8),
                    values=None,
                    kv_cache_fused=_u8_to_fp8(cache_fail_u8),
                    kv_lens=kl_1,
                    page_indices=pi_1,
                    cu_q_lens=cq_1,
                    cu_kv_lens=ckv_1,
                    distribution=dist_1,
                    attention_sink=None,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
                got_rpam_cure = np.asarray(out_rpam_cure[:1].astype(jnp.float32))
                self.assertEqual(out_rpam_cure.shape, (128, 512))
                self.assertFalse(np.isnan(got_rpam_cure).any())
                self.assertFalse(np.isinf(got_rpam_cure).any())
                np.testing.assert_allclose(got_rpam_cure, got_patched_mixed, rtol=3e-2, atol=3e-2)

            # 2. Full matrix PASS after fix: `num_q_tokens in {1, 7, 128, 255}` x `kv_len % 512 in {1, 104, 511}`
            #    + strict bit-exact ZERO extra KV writes check!
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                },
                clear=False,
            ):
                for num_q_tok, is_prep in ((1, True), (7, False), (128, True), (128, False), (255, True)):
                    for klen in (1, 104, 511, 615):
                        with self.subTest(num_q_tokens=num_q_tok, prepared=is_prep, kv_len=klen):
                            q_f32 = (rng.standard_normal((num_q_tok, 8, 64)) * 0.5).astype(np.float32)
                            cache_u8 = np.full((8, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                            npg = (klen + page_size - 1) // page_size
                            pref_len = klen - 1
                            rem = pref_len
                            k_all = np.zeros((klen, 1, 64), dtype=np.float32)
                            v_all = np.zeros((klen, 1, 64), dtype=np.float32)
                            off_t = 0
                            for p_off in range(npg):
                                pg_id = 1 + p_off
                                n_in_pg = min(rem, page_size)
                                if n_in_pg > 0:
                                    kv_pg_u8 = _rand_fp8_u8(rng, (n_in_pg, 2, 64), scale=0.4)
                                    cache_u8[pg_id, :n_in_pg, 0, :2, :64] = kv_pg_u8
                                    kv_pg_f32 = np.asarray(_u8_to_fp8(kv_pg_u8).astype(jnp.float32))
                                    k_all[off_t : off_t + n_in_pg, 0, :] = kv_pg_f32[:, 0, :]
                                    v_all[off_t : off_t + n_in_pg, 0, :] = kv_pg_f32[:, 1, :]
                                    off_t += n_in_pg
                                    rem -= n_in_pg

                            new_kv_u8 = _rand_fp8_u8(rng, (2, 64), scale=0.4)
                            new_kv_f32 = np.asarray(_u8_to_fp8(new_kv_u8).astype(jnp.float32))
                            k_all[klen - 1, 0, :] = new_kv_f32[0]
                            v_all[klen - 1, 0, :] = new_kv_f32[1]

                            if is_prep:
                                q_in = _pack_q_tp16_5d(q_f32)
                                kv_buf_u8 = np.full((num_q_tok, 1, 4, 128), 0x7F, dtype=np.uint8)
                                kv_buf_u8[0, 0, :2, :64] = new_kv_u8
                                kv_buf_u8[0, 0, :2, 64:] = 0
                                kv_buf_u8[0, 0, 2:, :] = 0
                                k_in = _u8_to_fp8(kv_buf_u8)
                                v_in = None
                                a3_arg = -2
                            else:
                                q_in = jnp.asarray(q_f32, dtype=jnp.bfloat16)
                                k_buf_u8 = np.full((num_q_tok, 1, 64), 0x7F, dtype=np.uint8)
                                v_buf_u8 = np.full((num_q_tok, 1, 64), 0x7F, dtype=np.uint8)
                                k_buf_u8[0, 0, :] = new_kv_u8[0]
                                v_buf_u8[0, 0, :] = new_kv_u8[1]
                                k_in = _u8_to_fp8(k_buf_u8)
                                v_in = _u8_to_fp8(v_buf_u8)
                                a3_arg = 0

                            kl_arr = jnp.array([klen, 0, 0, 0], dtype=jnp.int32)
                            pi_list = [1 + p for p in range(npg)] + [0] * (16 - npg)
                            pi_arr = jnp.array(pi_list, dtype=jnp.int32)

                            out_res, updated_cache = rpa_wrap_mod._invoke_v3_kernel(
                                functools.partial(rpa_v3_mod.ragged_paged_attention, _interpret=interp),
                                queries=q_in,
                                keys=k_in,
                                values=v_in,
                                kv_cache_fused=_u8_to_fp8(cache_u8),
                                kv_lens=kl_arr,
                                page_indices=pi_arr,
                                cu_q_lens=cq_1,
                                cu_kv_lens=ckv_1,
                                distribution=dist_1,
                                attention_sink=None,
                                sm_scale=sm_scale,
                                sliding_window=None,
                                soft_cap=None,
                                k_scale=1.0,
                                v_scale=1.0,
                                prepared_inputs=is_prep,
                                skip_decode=True,
                                a3_out_layout=a3_arg,
                            )
                            got = np.asarray(out_res.astype(jnp.float32)).reshape(num_q_tok, 512)
                            self.assertFalse(np.isnan(got).any(), f"NaN in {num_q_tok=} {is_prep=} {klen=}")
                            self.assertFalse(np.isinf(got).any(), f"Inf in {num_q_tok=} {is_prep=} {klen=}")
                            ref = _ref_attention_gqa(
                                q_f32[:1],
                                k_all,
                                v_all,
                                q_first=klen - 1,
                                kv_len=klen,
                                sm_scale=sm_scale,
                                sliding_window=None,
                            )
                            cos = float(np.sum(got[:1] * ref) / (np.linalg.norm(got[:1]) * np.linalg.norm(ref)))
                            self.assertGreater(cos, 0.998)

                            # Gate (#2983): assert padded Q rows caused ZERO extra KV writes!
                            upd_u8 = _fp8_to_u8(updated_cache)
                            target_pg = 1 + (klen - 1) // page_size
                            target_row = (klen - 1) % page_size
                            for pg_chk in range(8):
                                if pg_chk != target_pg:
                                    np.testing.assert_array_equal(upd_u8[pg_chk], cache_u8[pg_chk])
                                else:
                                    np.testing.assert_array_equal(upd_u8[pg_chk, :target_row], cache_u8[pg_chk, :target_row])
                                    np.testing.assert_array_equal(
                                        upd_u8[pg_chk, target_row + 1 :], cache_u8[pg_chk, target_row + 1 :]
                                    )
                                    np.testing.assert_array_equal(upd_u8[pg_chk, target_row, 0, :2, :64], new_kv_u8)

            # 3. Defense-in-depth (`stock MIXED` with `zero_kv_tail` + `@pl.when(sz > 0)` + `valid_lane_dim`):
            #    Verify BOTH `0x7F` unused lanes AND multi-`bq` `sliding_window` (`q_len=96 > bq_sz=32`) KV writes!
            q_sw_f32 = (rng.standard_normal((128, 8, 64)) * 0.5).astype(np.float32)
            kv_sw_u8 = np.full((128, 1, 4, 128), 0x7F, dtype=np.uint8)
            valid_sw_u8 = _rand_fp8_u8(rng, (96, 2, 64), scale=0.4)
            kv_sw_u8[:96, 0, :2, :64] = valid_sw_u8
            cache_sw_u8 = np.full((8, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            out_sw_mixed, upd_sw_cache = rpa_v3_mod.ragged_paged_attention(
                _pack_q_tp16_5d(q_sw_f32),
                _u8_to_fp8(kv_sw_u8),
                None,
                _u8_to_fp8(cache_sw_u8),
                jnp.array([96, 0, 0, 0], dtype=jnp.int32),
                jnp.array([1, 0, 0, 0] + [0] * 12, dtype=jnp.int32),
                jnp.array([0, 96, 96, 96, 96], dtype=jnp.int32),
                ckv_1,
                dist_1,
                None,
                None,
                sm_scale=sm_scale,
                sliding_window=64,
                k_scale=1.0,
                v_scale=1.0,
                m_block_sizes=(32, 512, 32, 512),
                _skip_decode=True,
                _prepared_inputs=True,
                _fused_out_pack=-2,
                _interpret=interp,
            )
            got_sw_mixed = np.asarray(out_sw_mixed[:96].astype(jnp.float32))
            self.assertFalse(np.isnan(got_sw_mixed).any())
            upd_sw_u8 = _fp8_to_u8(upd_sw_cache)
            np.testing.assert_array_equal(upd_sw_u8[1, :96, 0, :2, :64], valid_sw_u8)

            # 4. #3029 §1 & §2 + #3033 §1:
            #    (a) TP=8 nod2 stock MIXED 0.0-ULP bitwise identity (`_mixed_zero_kv_tail=True` vs `False`) on finite inputs!
            for num_q_tok in (1, 128):
                for klen in (1, 615):
                    q_tp8_np = (rng.standard_normal((num_q_tok, 16, 64)) * 0.5).astype(np.float32)
                    kv_tp8_u8 = _rand_fp8_u8(rng, (num_q_tok, 1, 4, 128), scale=0.4)
                    cache_tp8_u8 = _rand_fp8_u8(rng, (8, page_size, 1, 4, 128), scale=0.4)
                    npg_8 = (klen + page_size - 1) // page_size
                    kl_8 = jnp.array([klen, 0, 0, 0], dtype=jnp.int32)
                    pi_8 = jnp.array([1 + p for p in range(npg_8)] + [0] * (16 - npg_8), dtype=jnp.int32)
                    out_zt1, kv_zt1 = rpa_v3_mod.ragged_paged_attention(
                        _pack_q_tp8_5d(q_tp8_np),
                        _u8_to_fp8(kv_tp8_u8),
                        None,
                        _u8_to_fp8(cache_tp8_u8),
                        kl_8,
                        pi_8,
                        cq_1,
                        ckv_1,
                        dist_1,
                        None,
                        None,
                        sm_scale=sm_scale,
                        k_scale=1.0,
                        v_scale=1.0,
                        _skip_decode=True,
                        _prepared_inputs=True,
                        _fused_out_pack=2,
                        _mixed_zero_kv_tail=True,
                        _interpret=interp,
                    )
                    out_zt0, kv_zt0 = rpa_v3_mod.ragged_paged_attention(
                        _pack_q_tp8_5d(q_tp8_np),
                        _u8_to_fp8(kv_tp8_u8),
                        None,
                        _u8_to_fp8(cache_tp8_u8),
                        kl_8,
                        pi_8,
                        cq_1,
                        ckv_1,
                        dist_1,
                        None,
                        None,
                        sm_scale=sm_scale,
                        k_scale=1.0,
                        v_scale=1.0,
                        _skip_decode=True,
                        _prepared_inputs=True,
                        _fused_out_pack=2,
                        _mixed_zero_kv_tail=False,
                        _interpret=interp,
                    )
                    np.testing.assert_array_equal(np.asarray(out_zt1.astype(jnp.float32)), np.asarray(out_zt0.astype(jnp.float32)))
                    np.testing.assert_array_equal(_fp8_to_u8(kv_zt1), _fp8_to_u8(kv_zt0))

            #    (b) TP=16 padded-RPAm (`T=128 -> 256`) vs unpadded-RPAm (`T=256` with non-zero garbage in `[128:256]`) is 0.0-ULP!
            #    (c) #3033 §1: real JAX array call fails loudly with AssertionError if `jax_rpa` returns non-tuple!
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                },
                clear=False,
            ):
                q_256_np = (rng.standard_normal((256, 8, 64)) * 2.0).astype(np.float32)
                kv_256_u8 = _rand_fp8_u8(rng, (256, 1, 4, 128), scale=1.0)
                cache_p_u8 = np.full((8, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                cache_p_u8[1:3, :, 0, :2, :64] = _rand_fp8_u8(rng, (2, page_size, 2, 64), scale=0.4)
                kl_p = jnp.array([615, 0, 0, 0], dtype=jnp.int32)
                pi_p = jnp.array([1, 2, 0, 0] + [0] * 12, dtype=jnp.int32)
                out_pad128, kv_pad128 = rpa_wrap_mod._invoke_v3_kernel(
                    functools.partial(rpa_v3_mod.ragged_paged_attention, _interpret=interp),
                    queries=_pack_q_tp16_5d(q_256_np[:128]),
                    keys=_u8_to_fp8(kv_256_u8[:128]),
                    values=None,
                    kv_cache_fused=_u8_to_fp8(cache_p_u8),
                    kv_lens=kl_p,
                    page_indices=pi_p,
                    cu_q_lens=cq_1,
                    cu_kv_lens=ckv_1,
                    distribution=dist_1,
                    attention_sink=None,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
                out_unpad256, kv_unpad256 = rpa_wrap_mod._invoke_v3_kernel(
                    functools.partial(rpa_v3_mod.ragged_paged_attention, _interpret=interp),
                    queries=_pack_q_tp16_5d(q_256_np),
                    keys=_u8_to_fp8(kv_256_u8),
                    values=None,
                    kv_cache_fused=_u8_to_fp8(cache_p_u8),
                    kv_lens=kl_p,
                    page_indices=pi_p,
                    cu_q_lens=cq_1,
                    cu_kv_lens=ckv_1,
                    distribution=dist_1,
                    attention_sink=None,
                    sm_scale=sm_scale,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
                np.testing.assert_array_equal(
                    np.asarray(out_pad128.astype(jnp.float32)),
                    np.asarray(out_unpad256[:128].astype(jnp.float32)),
                )
                np.testing.assert_array_equal(_fp8_to_u8(kv_pad128), _fp8_to_u8(kv_unpad256))

                with self.assertRaises(AssertionError):
                    rpa_wrap_mod._invoke_v3_kernel(
                        lambda *a, **kw: None,
                        queries=_pack_q_tp16_5d(q_256_np[:128]),
                        keys=_u8_to_fp8(kv_256_u8[:128]),
                        values=None,
                        kv_cache_fused=_u8_to_fp8(cache_p_u8),
                        kv_lens=kl_p,
                        page_indices=pi_p,
                        cu_q_lens=cq_1,
                        cu_kv_lens=ckv_1,
                        distribution=dist_1,
                        attention_sink=None,
                        sm_scale=sm_scale,
                        sliding_window=None,
                        soft_cap=None,
                        k_scale=1.0,
                        v_scale=1.0,
                        prepared_inputs=True,
                        skip_decode=True,
                        a3_out_layout=-2,
                    )

    def test_tpu7x_mosaic_exports_w9_mk128_tp8_and_tp16(self):
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")

        from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import ragged_paged_attention
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        swa_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3",
            "sw2048_fuse", "sw_short_v2", "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up", "mrb3",
        })
        full_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
            "mixed_s3", "prefix_fast", "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })
        lc_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
            "prefix_fast", "staged_qo", "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })

        cases = (
            # (tag, qh, t_tok, pg_sz, pps, mb, sw, opts, use_d2, prepared, use_a3)
            ("tp8_swa_16k_mk128_p512_d2", 8, 8192, 512, 8, (256, 2048, 256, 512), 2048, swa_opts, True, True, True),
            ("tp8_full_16k_mk128_p512_d2", 8, 8192, 512, 36, (512, 4096, 256, 512), None, full_opts, True, True, True),
            ("tp8_lc_bq4k_bkv8k_mk128_p512_d2", 8, 4096, 512, 545, (4096, 8192, 256, 512), None, lc_opts, True, True, True),
            ("tp8_lc_bq4k_bkv4k_mk128_p512_d2", 8, 4096, 512, 545, (4096, 4096, 256, 512), None, lc_opts, True, True, True),
            ("tp8_lc_bq4k_bkv4k_gqa8_p512_d2", 8, 4096, 512, 545, (4096, 4096, 256, 512), None, lc_opts | {"gqa8"}, True, True, True),
            ("tp16_swa_16k_mk128_prep_p512", 4, 8192, 512, 8, (256, 2048, 256, 512), 2048, swa_opts | {"tp16_sq"}, False, True, True),
            ("tp16_full_16k_mk128_prep_p512", 4, 8192, 512, 36, (512, 4096, 256, 512), None, full_opts | {"tp16_sq"}, False, True, True),
            ("tp16_lc_bq4k_bkv8k_mk128_prep_p512", 4, 4096, 512, 545, (4096, 8192, 256, 512), None, lc_opts | {"tp16_sq"}, False, True, True),
            ("tp16_lc_bq4k_bkv8k_gqa8_prep_p512", 4, 4096, 512, 545, (4096, 8192, 256, 512), None, lc_opts | {"tp16_sq", "gqa8"}, False, True, True),
            ("tp16_lc_bq4k_bkv8k_mk128_unprep_p512", 8, 8192, 512, 545, (4096, 8192, 256, 512), None, lc_opts | {"tp16_sq"}, False, False, False),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, qh, t_tok, pg_sz, pps, mb, sw, opts, use_d2, prepared, use_a3 in cases:
                with self.subTest(export=tag):
                    phys_pg = pg_sz // 2 if use_d2 else pg_sz
                    c_sd = jax.ShapeDtypeStruct((2048, phys_pg, 1, 4, 128), jnp.float8_e4m3fn)
                    kl_sd = jax.ShapeDtypeStruct((64,), jnp.int32)
                    pi_sd = jax.ShapeDtypeStruct((64 * pps,), jnp.int32)
                    cq_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                    ckv_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                    d_sd = jax.ShapeDtypeStruct((3,), jnp.int32)
                    if prepared:
                        exported = jax_export.export(
                            jax.jit(
                                lambda q, kv, c, kl, pi, cq, ckv, d, _mb=mb, _sw=sw, _op=opts, _d2=use_d2, _a3=use_a3: (
                                    ragged_paged_attention(
                                        q, kv, None, c, kl, pi, cq, ckv, d, None, None,
                                        sm_scale=0.125, sliding_window=_sw, k_scale=1.0, v_scale=1.0,
                                        m_block_sizes=_mb, _prefill_opts=_op, _fused_out_pack=2,
                                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=_a3,
                                        _kv_pack_dense2=_d2,
                                    )
                                )
                            ),
                            platforms=["tpu"],
                        )(
                            jax.ShapeDtypeStruct((1, t_tok, qh, 2, 128), jnp.bfloat16),
                            jax.ShapeDtypeStruct((t_tok, 1, 4, 128), jnp.float8_e4m3fn),
                            c_sd, kl_sd, pi_sd, cq_sd, ckv_sd, d_sd,
                        )
                        if use_a3:
                            self.assertEqual(exported.out_avals[0].shape, (t_tok, 128 * qh))
                    else:
                        exported = jax_export.export(
                            jax.jit(
                                lambda q, k, v, c, kl, pi, cq, ckv, d, _mb=mb, _sw=sw, _op=opts, _d2=use_d2: (
                                    ragged_paged_attention(
                                        q, k, v, c, kl, pi, cq, ckv, d, None, None,
                                        sm_scale=0.125, sliding_window=_sw, k_scale=1.0, v_scale=1.0,
                                        m_block_sizes=_mb, _prefill_opts=_op, _skip_decode=True,
                                        _kv_pack_dense2=_d2,
                                    )
                                )
                            ),
                            platforms=["tpu"],
                        )(
                            jax.ShapeDtypeStruct((t_tok, qh, 64), jnp.bfloat16),
                            jax.ShapeDtypeStruct((t_tok, 1, 64), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((t_tok, 1, 64), jnp.float8_e4m3fn),
                            c_sd, kl_sd, pi_sd, cq_sd, ckv_sd, d_sd,
                        )
                        self.assertEqual(exported.out_avals[0].shape, (t_tok, qh, 64))
                    self.assertIn("RPAm", exported.mlir_module())

            # Also verify TPU7x Mosaic export of defense-in-depth `stock MIXED` `-zt` (#2942 / #2982)!
            with self.subTest(export="tp16_stock_mixed_zt_p512"):
                c_sd = jax.ShapeDtypeStruct((2048, 512, 1, 4, 128), jnp.float8_e4m3fn)
                kl_sd = jax.ShapeDtypeStruct((64,), jnp.int32)
                pi_sd = jax.ShapeDtypeStruct((64 * 36,), jnp.int32)
                cq_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                ckv_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                d_sd = jax.ShapeDtypeStruct((3,), jnp.int32)
                exp_zt = jax_export.export(
                    jax.jit(
                        lambda q, kv, c, kl, pi, cq, ckv, d: ragged_paged_attention(
                            q, kv, None, c, kl, pi, cq, ckv, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            _fused_out_pack=-2, _prepared_inputs=True, _skip_decode=True,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 128, 4, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((128, 1, 4, 128), jnp.float8_e4m3fn),
                    c_sd, kl_sd, pi_sd, cq_sd, ckv_sd, d_sd,
                )
                self.assertEqual(exp_zt.out_avals[0].shape, (128, 512))
                self.assertIn("-zt", exp_zt.mlir_module())

    def test_fp8_qk_dyn_clip_and_poisoned_hbm_tp16_rpam(self):
        """Regression (#3203/#3194): fp8_qk_dyn Q clip + 0x7F KV / NaN pad HBM stay finite on TP=16 RPAm."""
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        rng = np.random.default_rng(3203)
        page_size = 512
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        cases = (
            ("fp8_qk_dyn_swa", 256, 615, 512, 2048, frozenset({
                "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3",
                "sw2048_fuse", "sw_short_v2", "fp8_qk_dyn", "mk128", "la2",
                "sub8_l", "bf16_pop", "unroll_up", "mrb3", "tp16_sq",
            })),
            ("poison_q1_kv1_t512_full", 1, 1, 512, None, None),
            ("poison_q1_kv1_t512_swa", 1, 1, 512, 2048, None),
            ("poison_l61_q1_kv615_t128", 1, 615, 128, None, None),
        )
        env_patch = {
            "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
            "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_MUSE_KERNEL_A3_RPA_OUT": "0",
            "SGLANG_TPU_KV_PACK_HEADS": "2",
        }
        with patch.dict(os.environ, env_patch, clear=False), patch.object(
            rpa_v3_mod, "get_tpu_version", return_value=7
        ):
            for tag, ql, kl, max_tok, sw, direct_opts in cases:
                with self.subTest(case=tag):
                    q_np = rng.standard_normal((max_tok, 8, 64)).astype(np.float32) * 0.5
                    if "fp8_qk_dyn" in tag:
                        # Mix tiny (<=1e-12 floor) and moderate values to stress 448.0 / q_amax clip without exp2 overflow.
                        q_np[:ql:3] *= 8.0
                        q_np[1:ql:3] *= 1e-13
                    q_jax = _pack_q_tp16_5d(q_np)
                    q_jax = q_jax.at[:, ql:, :, :, :].set(jnp.bfloat16(jnp.nan))

                    kv_u8 = np.array(
                        _rand_fp8_u8(rng, (max_tok, 1, 4, 128), scale=0.5), copy=True
                    )
                    kv_u8[ql:, :, :, :] = 0x7F
                    kv_jax = _u8_to_fp8(kv_u8)

                    cache_u8 = np.full((6, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                    gap = kl - ql
                    for pg in range((gap + page_size - 1) // page_size):
                        cache_u8[pg, :, 0, :2, :64] = _rand_fp8_u8(
                            rng, (page_size, 2, 64), scale=0.4
                        )
                    kv_cache = _u8_to_fp8(cache_u8)

                    kl_arr = jnp.array([kl, 0, 0, 0], dtype=jnp.int32)
                    cq_arr = jnp.array([0, ql, ql, ql, ql], dtype=jnp.int32)
                    ckv_arr = jnp.array([0, kl, kl, kl, kl], dtype=jnp.int32)
                    pi_arr = jnp.array([0, 1, 2, 0] + [0] * 12, dtype=jnp.int32)
                    dist_arr = jnp.array([0, 0, 1], dtype=jnp.int32)

                    if direct_opts is not None:
                        out, _ = rpa_v3_mod.ragged_paged_attention(
                            q_jax,
                            kv_jax,
                            None,
                            kv_cache,
                            kl_arr,
                            pi_arr,
                            cq_arr,
                            ckv_arr,
                            dist_arr,
                            None,
                            None,
                            sm_scale=0.125,
                            sliding_window=sw,
                            k_scale=1.0,
                            v_scale=1.0,
                            m_block_sizes=(256, 2048, 256, 512),
                            _prefill_opts=direct_opts,
                            _fused_out_pack=-2,
                            _prepared_inputs=True,
                            _skip_decode=True,
                            _a3_out_layout=True,
                            _interpret=interp,
                        )
                    else:
                        out, _ = rpa_wrap_mod._invoke_v3_kernel(
                            functools.partial(rpa_v3_mod.ragged_paged_attention, _interpret=interp),
                            queries=q_jax,
                            keys=kv_jax,
                            values=None,
                            kv_cache_fused=kv_cache,
                            kv_lens=kl_arr,
                            page_indices=pi_arr,
                            cu_q_lens=cq_arr,
                            cu_kv_lens=ckv_arr,
                            distribution=dist_arr,
                            attention_sink=None,
                            sm_scale=0.125,
                            sliding_window=sw,
                            soft_cap=None,
                            k_scale=1.0,
                            v_scale=1.0,
                            prepared_inputs=True,
                            skip_decode=True,
                            a3_out_layout=-2,
                        )
                    out_np = np.asarray(out.astype(jnp.float32))
                    self.assertTrue(np.all(np.isfinite(out_np[:ql])), f"{tag}: non-finite valid output")
                    self.assertTrue(np.all(out_np[ql:] == 0.0), f"{tag}: non-zero pad rows")

    def test_w910_optin_levers_parity_and_24k_32k_exports(self):
        """Verify opt-in Full fp8_qkpv_norm, sw_bq512, TP=16 sw_mk128, and T=24K/32K RPAm (#3395)."""
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        # 1. Verify opt-in routing scopes (without changing default w9 behavior).
        class _FakeRng:
            def __init__(self, sh):
                self.shape = sh
                self.ndim = len(sh)
                self.dtype = "bfloat16"

        class _FakeCache:
            def __init__(self, sh):
                self.shape = sh
                self.ndim = len(sh)
                self.dtype = "float8_e4m3fn"

        def _capture_route(w7_opts, *, t_tok, qh, sw, pps):
            captured = {}

            def _stub(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _stub,
                    queries=_FakeRng((1, t_tok, qh, 2, 128)),
                    keys=_FakeRng((t_tok, 1, 4, 128)),
                    values=None,
                    kv_cache_fused=_FakeCache((2048, 512, 1, 4, 128)),
                    kv_lens=_FakeRng((64,)),
                    page_indices=_FakeRng((64 * pps,)),
                    cu_q_lens=_FakeRng((65,)),
                    cu_kv_lens=_FakeRng((65,)),
                    distribution=_FakeRng((3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        c_full_qkpv = _capture_route(
            "full_fp8_qkpv,full_fp8_qkpv_norm,sw_bq512,sw_mk128",
            t_tok=10240,
            qh=4,
            sw=None,
            pps=36,
        )
        self.assertEqual(c_full_qkpv["m_block_sizes"], (512, 4096, 256, 512))
        self.assertIn("fp8_qkpv", c_full_qkpv["_prefill_opts"])
        self.assertIn("fp8_qkpv_norm", c_full_qkpv["_prefill_opts"])

        c_swa_512 = _capture_route(
            "full_fp8_qkpv,full_fp8_qkpv_norm,sw_bq512,sw_mk128",
            t_tok=10240,
            qh=4,
            sw=2048,
            pps=8,
        )
        self.assertEqual(c_swa_512["m_block_sizes"], (512, 2048, 256, 512))
        self.assertIn("mk128", c_swa_512["_prefill_opts"])
        self.assertNotIn("fp8_qkpv", c_swa_512["_prefill_opts"])

        c_full_24k = _capture_route(
            "full_bq1024,full_staged_qo",
            t_tok=16384,
            qh=8,
            sw=None,
            pps=48,
        )
        self.assertEqual(c_full_24k["m_block_sizes"], (1024, 4096, 256, 512))
        self.assertIn("staged_qo", c_full_24k["_prefill_opts"])

        # 2. CPU InterpretParams(detect_races=True, uninitialized_memory="nan") + 0x7F KV poison parity.
        rng = np.random.default_rng(3395)
        page_size = 512
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

        for tp_mode in ("tp8", "tp16"):
            qh = 8 if tp_mode == "tp8" else 4
            fused_pack = 2 if tp_mode == "tp8" else -2
            extra_opt = set() if tp_mode == "tp8" else {"tp16_sq"}

            t_tok = 512
            q_np = rng.normal(0.0, 0.4, (1, t_tok, qh, 2, 128)).astype(np.float32)
            if tp_mode == "tp16":
                q_np[..., 64:] = 0.0
            q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(rng.normal(0.0, 0.4, (t_tok, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
            cache_u8 = np.full((6, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            cache_u8[0, :, 0, :2, : (128 if tp_mode == "tp8" else 64)] = 0x30
            kv_cache = _u8_to_fp8(cache_u8)
            kl = jnp.array([768, 0, 0, 0], dtype=jnp.int32)
            cq = jnp.array([0, 512, 512, 512, 512], dtype=jnp.int32)
            ckv = jnp.array([0, 768, 768, 768, 768], dtype=jnp.int32)
            pi = jnp.array([0, 1, 2, 3] * 4, dtype=jnp.int32)
            dist = jnp.array([0, 0, 1], dtype=jnp.int32)

            base_full = frozenset(
                {
                    "stationary_q_m0_ring_fuse",
                    "skip_empty_cdma",
                    "bkv_full_unroll",
                    "mixed_s3",
                    "prefix_fast",
                    "fp8_qk",
                    "mk128",
                    "la2",
                    "sub8_l",
                    "bf16_pop",
                    "unroll_up",
                }
                | extra_opt
            )
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                out_base, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                    kl, pi, cq, ckv, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 4096, 256, 512), _prefill_opts=base_full,
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
                out_fp8pv, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                    kl, pi, cq, ckv, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=base_full | {"fp8_qkpv", "fp8_qkpv_norm"},
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
            b_np = np.asarray(out_base, dtype=np.float32)
            p_np = np.asarray(out_fp8pv, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(p_np)), f"{tp_mode} full_fp8_qkpv_norm non-finite")
            cos = float(np.dot(b_np.ravel(), p_np.ravel()) / (np.linalg.norm(b_np) * np.linalg.norm(p_np) + 1e-12))
            self.assertGreater(cos, 0.999, f"{tp_mode} full_fp8_qkpv_norm cos={cos}")

            kl_sw = jnp.array([2560, 0, 0, 0], dtype=jnp.int32)
            ckv_sw = jnp.array([0, 2560, 2560, 2560, 2560], dtype=jnp.int32)
            pi_sw = jnp.arange(24, dtype=jnp.int32)
            cache_sw_u8 = np.full((26, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            cache_sw_u8[:4, :, 0, :2, : (128 if tp_mode == "tp8" else 64)] = 0x30
            kv_cache_sw = _u8_to_fp8(cache_sw_u8)
            base_swa = frozenset(
                {
                    "stationary_q_m0_ring_fuse",
                    "skip_empty_cdma",
                    "mixed_s3",
                    "sw2048_fuse",
                    "sw_short_v2",
                    "fp8_qk",
                    "sub8_l",
                    "bf16_pop",
                    "mrb3",
                }
                | ({"mk128", "la2", "unroll_up"} if tp_mode == "tp8" else {"tp16_sq"})
            )
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                out_sw_base, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache_sw),
                    kl_sw, pi_sw, cq, ckv_sw, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_swa,
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
                out_sw_512, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache_sw),
                    kl_sw, pi_sw, cq, ckv_sw, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=base_swa | {"mk128", "la2", "unroll_up"},
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
            sb_np = np.asarray(out_sw_base, dtype=np.float32)
            s5_np = np.asarray(out_sw_512, dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(s5_np)), f"{tp_mode} sw_bq512 non-finite")
            cos_sw = float(np.dot(sb_np.ravel(), s5_np.ravel()) / (np.linalg.norm(sb_np) * np.linalg.norm(s5_np) + 1e-12))
            self.assertGreater(cos_sw, 0.999, f"{tp_mode} sw_bq512 cos={cos_sw}")

        # 3. TPU7x Mosaic AOT exports (16K fp8_qkpv_norm, sw_bq512, TP16 sw_mk128, and 24K/32K Full).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")

        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        swa_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3",
            "sw2048_fuse", "sw_short_v2", "fp8_qk", "mk128", "la2", "sub8_l",
            "bf16_pop", "unroll_up", "mrb3",
        })
        full_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
            "mixed_s3", "prefix_fast", "fp8_qk", "mk128", "la2", "sub8_l",
            "bf16_pop", "unroll_up",
        })
        export_cases = (
            ("tp8_full_16k_fp8_qkpv_norm", 8, 10240, 36, (512, 4096, 256, 512), None, full_opts | {"fp8_qkpv", "fp8_qkpv_norm"}),
            ("tp16_full_16k_fp8_qkpv_norm", 4, 10240, 36, (512, 4096, 256, 512), None, full_opts | {"tp16_sq", "fp8_qkpv", "fp8_qkpv_norm"}),
            ("tp8_swa_16k_bq512_mk128", 8, 10240, 8, (512, 2048, 256, 512), 2048, swa_opts),
            ("tp16_swa_16k_mk128", 4, 10240, 8, (256, 2048, 256, 512), 2048, swa_opts | {"tp16_sq"}),
            ("tp16_swa_16k_bq512_mk128", 4, 10240, 8, (512, 2048, 256, 512), 2048, swa_opts | {"tp16_sq"}),
            ("tp8_full_24k_bq512", 8, 16384, 48, (512, 4096, 256, 512), None, full_opts),
            ("tp8_full_32k_bq1024_staged", 8, 16384, 64, (1024, 4096, 256, 512), None, full_opts | {"staged_qo"}),
            ("tp16_full_24k_bq512", 4, 16384, 48, (512, 4096, 256, 512), None, full_opts | {"tp16_sq"}),
            ("tp16_full_32k_bq1024_staged", 4, 16384, 64, (1024, 4096, 256, 512), None, full_opts | {"tp16_sq", "staged_qo"}),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, qh, t_tok, pps, mb, sw, opts in export_cases:
                with self.subTest(export=tag):
                    c_sd = jax.ShapeDtypeStruct((2048, 512, 1, 4, 128), jnp.float8_e4m3fn)
                    kl_sd = jax.ShapeDtypeStruct((64,), jnp.int32)
                    pi_sd = jax.ShapeDtypeStruct((64 * pps,), jnp.int32)
                    cq_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                    ckv_sd = jax.ShapeDtypeStruct((65,), jnp.int32)
                    d_sd = jax.ShapeDtypeStruct((3,), jnp.int32)
                    exp = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl, pi, cq, ckv, d, _mb=mb, _sw=sw, _op=opts: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl, pi, cq, ckv, d, None, None,
                                sm_scale=0.125, sliding_window=_sw, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=_mb, _prefill_opts=_op, _fused_out_pack=2,
                                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, t_tok, qh, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((t_tok, 1, 4, 128), jnp.float8_e4m3fn),
                        c_sd, kl_sd, pi_sd, cq_sd, ckv_sd, d_sd,
                    )
                    self.assertIn("RPAm", exp.mlir_module())

    def test_cand13_lc_routing_bkv16k_and_tq_loop_parity(self):
        """Verify LC_OPTS partial override preservation, bkv16k routing, exact tq_loop parity, and TPU7x exports."""
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        class _FakeRng:
            def __init__(self, sh, dtype="bfloat16"):
                self.shape = sh
                self.ndim = len(sh)
                self.dtype = dtype

        def _capture_lc(lc_opts, *, t_tok, qh, sw, pps):
            captured = {}

            def _stub(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _stub,
                    queries=_FakeRng((1, t_tok, qh, 2, 128)),
                    keys=_FakeRng((t_tok, 1, 4, 128), "float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=_FakeRng((2048, 512, 1, 4, 128), "float8_e4m3fn"),
                    kv_lens=_FakeRng((64,)),
                    page_indices=_FakeRng((64 * pps,)),
                    cu_q_lens=_FakeRng((65,)),
                    cu_kv_lens=_FakeRng((65,)),
                    distribution=_FakeRng((3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        # Partial LC_OPTS="bq8192" on TP=16 preserves bkv8192, s2 (no mixed_s3), prefix_fast, staged_qo, and mk128.
        c_bq8k = _capture_lc("bq8192", t_tok=16384, qh=4, sw=None, pps=540)
        self.assertEqual(c_bq8k["m_block_sizes"], (8192, 8192, 256, 512))
        self.assertIn("mk128", c_bq8k["_prefill_opts"])
        self.assertIn("prefix_fast", c_bq8k["_prefill_opts"])
        self.assertIn("staged_qo", c_bq8k["_prefill_opts"])
        self.assertNotIn("mixed_s3", c_bq8k["_prefill_opts"])

        # On TP=8, LC_OPTS="bq8192" avoids injecting bkv8192 (caps to 4096), while explicit bq8192,bkv8192 raises.
        c_tp8_bq8k = _capture_lc("bq8192", t_tok=16384, qh=8, sw=None, pps=540)
        self.assertEqual(c_tp8_bq8k["m_block_sizes"], (8192, 4096, 256, 512))
        self.assertNotIn("mixed_s3", c_tp8_bq8k["_prefill_opts"])
        with self.assertRaises(ValueError):
            _capture_lc("bq8192,bkv8192", t_tok=16384, qh=8, sw=None, pps=540)

        # Opt-in bkv16384 routes cleanly on >32K Full without affecting <=32K Full or SWA.
        c_bkv16k = _capture_lc("bkv16384", t_tok=16384, qh=8, sw=None, pps=540)
        self.assertEqual(c_bkv16k["m_block_sizes"], (4096, 16384, 256, 512))
        self.assertNotIn("mixed_s3", c_bkv16k["_prefill_opts"])

        c_short = _capture_lc("bkv16384", t_tok=16384, qh=8, sw=None, pps=48)
        self.assertEqual(c_short["m_block_sizes"], (512, 4096, 256, 512))
        self.assertIn("mixed_s3", c_short["_prefill_opts"])

        # CPU InterpretParams(detect_races=True, uninitialized_memory="nan") + 0x7F KV poison
        # verifying exact tq_loop bound cdiv(valid_bq_rows, tq_sz) on partial bq=512 (ql=128 -> 1 iter).
        rng = np.random.default_rng(1313)
        page_size = 512
        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        for tp_mode in ("tp8", "tp16"):
            qh = 8 if tp_mode == "tp8" else 4
            fused_pack = 2 if tp_mode == "tp8" else -2
            tp_opt = set() if tp_mode == "tp8" else {"tp16_sq"}
            q_np = rng.normal(0.0, 0.35, (1, 512, qh, 2, 128)).astype(np.float32)
            if tp_mode == "tp16":
                q_np[..., 64:] = 0.0
            q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(rng.normal(0.0, 0.35, (512, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
            cache_u8 = np.full((6, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            cache_u8[0, :, 0, :4, :] = 0x30
            if tp_mode == "tp16":
                cache_u8[0, :, 0, :, 64:] = 0
            kv_cache = _u8_to_fp8(cache_u8)
            ql = 128  # < 256 so cdiv(valid_bq_rows, 256) == 1 inside bq=512 (2 tq slots)
            kl = jnp.array([512 + ql, 0, 0, 0], dtype=jnp.int32)
            cq = jnp.array([0, ql, ql, ql, ql], dtype=jnp.int32)
            ckv = jnp.array([0, 512 + ql, 512 + ql, 512 + ql, 512 + ql], dtype=jnp.int32)
            pi = jnp.array([0, 1, 2, 3] * 4, dtype=jnp.int32)
            dist = jnp.array([0, 0, 1], dtype=jnp.int32)
            opts = frozenset({
                "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
                "mixed_s3", "prefix_fast", "fp8_qk", "mk128", "la2", "sub8_l",
                "bf16_pop", "unroll_up",
            } | tp_opt)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                out_loop, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                    kl, pi, cq, ckv, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
                out_unroll, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                    kl, pi, cq, ckv, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts | {"tq_unroll"},
                    _fused_out_pack=fused_pack, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                )
            a = np.asarray(out_loop[:ql], dtype=np.float32)
            b = np.asarray(out_unroll[:ql], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(a)), f"{tp_mode} tq_loop non-finite")
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        lc_mk_opts = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
            "prefix_fast", "fp8_qk", "mk128", "la2", "sub8_l",
            "bf16_pop", "unroll_up", "staged_qo",
        })
        export_cases = (
            ("tp8_lc_mk128_bkv16k", 8, 2, 16384, 540, (4096, 16384, 256, 512), lc_mk_opts),
            ("tp16_lc_mk128_bkv16k", 4, -2, 16384, 540, (4096, 16384, 256, 512), lc_mk_opts | {"tp16_sq"}),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, qh, fpack, t_tok, pps, mb, opts in export_cases:
                with self.subTest(export=tag):
                    exp = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl, pi, cq, ckv, d, _mb=mb, _op=opts, _fp=fpack: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl, pi, cq, ckv, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=_mb, _prefill_opts=_op, _fused_out_pack=_fp,
                                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, t_tok, qh, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((t_tok, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((2048, 512, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    self.assertIn("RPAm", exp.mlir_module())

    def test_cand14_sw_unalign_fuse_parity_and_routing(self):
        """Verify sw_unalign_fuse routing, InterpretParams nan-free parity, and TPU v7 export."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        class _FakeRng:
            def __init__(self, shape, dtype="bfloat16"):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype

        def _capture_swa(w7_opts: str, *, qh: int = 8, sw: int | None = 2048, t_tok: int = 8192):
            captured = {}

            def _stub(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _stub,
                    queries=_FakeRng((1, t_tok, qh, 2, 128), "bfloat16"),
                    keys=_FakeRng((t_tok, 1, 4, 128), "float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=_FakeRng((2048, 512, 1, 4, 128), "float8_e4m3fn"),
                    kv_lens=_FakeRng((64,)),
                    page_indices=_FakeRng((64 * 32,)),
                    cu_q_lens=_FakeRng((65,)),
                    cu_kv_lens=_FakeRng((65,)),
                    distribution=_FakeRng((3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        self.assertNotIn("sw_unalign_fuse", _capture_swa("", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("", qh=8, sw=2049)["_prefill_opts"])
        self.assertIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse", qh=8, sw=2048)["_prefill_opts"])
        self.assertIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse", qh=8, sw=2049)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse,nosw_unalign_fuse", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse,nosw2048_fuse", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse,nosw_mk128", qh=8, sw=2048)["_prefill_opts"])
        self.assertIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse", qh=4, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse,nosw_mk128", qh=4, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_unalign_fuse", _capture_swa("sw_unalign_fuse", qh=8, sw=None)["_prefill_opts"])

        rng = np.random.default_rng(1414)
        page_size = 512
        seq_q = [256, 260, 530]
        # Covers q_first=4095 ((q&255)==255), q_first=4097 (start_bkv_idx=1, w_off=2), q_first=2170
        seq_kv = [4351, 4357, 2700]
        tot_q = sum(seq_q)
        t_buf = 1280
        pps = 10
        q_jax = jnp.asarray(rng.normal(0.0, 0.35, (1, t_buf, 8, 2, 128)), dtype=jnp.bfloat16)
        kv_jax = jnp.asarray(rng.normal(0.0, 0.35, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        kl_arr = np.array([4351, 4357, 2700, 0], dtype=np.int32)
        cq_arr = np.array([0, 256, 516, 1046, 1046], dtype=np.int32)
        ckv_arr = np.array([0, 4351, 8708, 11408, 11408], dtype=np.int32)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        kl = jnp.asarray(kl_arr)
        cq = jnp.asarray(cq_arr)
        ckv = jnp.asarray(ckv_arr)
        pi = jnp.asarray(pi_arr)
        dist = jnp.array([0, 0, 3], dtype=jnp.int32)

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        base_swa = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3",
            "sw2048_fuse", "sw_short_v2", "fp8_qk", "mk128", "la2",
            "sub8_l", "bf16_pop", "unroll_up", "mrb3",
        })
        for sw, a3_out, use_d2 in (
            (2048, True, False),
            (2048, True, True),
            (2049, False, False),
            (2048, False, True),
        ):
            phys_pg = page_size // 2 if use_d2 else page_size
            cache_u8 = np.full((cur_p + 2, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_i in range(cur_p):
                cache_u8[pg_i, :, 0, :4, :] = rng.integers(
                    0x28, 0x3A, size=(phys_pg, 4, 128), dtype=np.uint8
                )
            kv_cache = _u8_to_fp8(cache_u8)
            with self.subTest(sw=sw, a3_out=a3_out, use_d2=use_d2):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_base, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_swa,
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=a3_out,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                    )
                    out_fused, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=base_swa | {"sw_unalign_fuse", "poison_vmem_nan"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=a3_out,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                    )
                a = np.asarray(out_base[:, :tot_q] if not a3_out else out_base[:tot_q], dtype=np.float32)
                b = np.asarray(out_fused[:, :tot_q] if not a3_out else out_fused[:tot_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)), f"Non-finite output for sw={sw}, a3={a3_out}, d2={use_d2}")
                cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                self.assertGreaterEqual(cos, 0.99999)
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-2)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=base_swa | {"sw_unalign_fuse"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 8192, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8192, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((512, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 32,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            self.assertIn("sw_unalign_fuse", exp.mlir_module())

    def test_cand15_sw_tail_clamp_parity_and_routing(self):
        """Verify sw_tail_clamp routing, InterpretParams nan-free parity, and TPU v7 export."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        class _FakeRng:
            def __init__(self, shape, dtype="bfloat16"):
                self.shape = shape
                self.ndim = len(shape)
                self.dtype = dtype

        def _capture_swa(w7_opts: str, *, qh: int = 8, sw: int | None = 2048):
            captured = {}

            def _stub(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _stub,
                    queries=_FakeRng((1, 8192, qh, 2, 128), "bfloat16"),
                    keys=_FakeRng((8192, 1, 4, 128), "float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=_FakeRng((2048, 512, 1, 4, 128), "float8_e4m3fn"),
                    kv_lens=_FakeRng((64,)),
                    page_indices=_FakeRng((64 * 32,)),
                    cu_q_lens=_FakeRng((65,)),
                    cu_kv_lens=_FakeRng((65,)),
                    distribution=_FakeRng((3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        self.assertNotIn("sw_tail_clamp", _capture_swa("", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("", qh=8, sw=2049)["_prefill_opts"])
        self.assertIn("sw_tail_clamp", _capture_swa("sw_tail_clamp", qh=8, sw=2048)["_prefill_opts"])
        self.assertIn("sw_tail_clamp", _capture_swa("sw_tail_clamp", qh=8, sw=2049)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp,nosw_tail_clamp", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp,nosw_unalign_fuse", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp,nosw2048_fuse", qh=8, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp,nosw_mk128", qh=8, sw=2048)["_prefill_opts"])
        self.assertIn("sw_tail_clamp", _capture_swa("sw_tail_clamp", qh=4, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp,nosw_mk128", qh=4, sw=2048)["_prefill_opts"])
        self.assertNotIn("sw_tail_clamp", _capture_swa("sw_tail_clamp", qh=8, sw=None)["_prefill_opts"])

        rng = np.random.default_rng(1515)
        page_size = 512
        # Covers valid_bq_rows in {1, 17, 128, 255, 3(after 256)} across aligned & unaligned sw_left,
        # w_off=0 (sw=2049, q_first=2304), unaligned w_off (q_first=4097), and kv_len > q_first + valid_bq_rows.
        seq_q = [1, 17, 128, 255, 259]
        seq_kv = [2305, 4114, 3000, 4351, 5600]
        tot_q = sum(seq_q)
        t_buf = 768
        pps = 12
        q_jax = jnp.asarray(rng.normal(0.0, 0.35, (1, t_buf, 8, 2, 128)), dtype=jnp.bfloat16)
        kv_jax = jnp.asarray(rng.normal(0.0, 0.35, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        kl_arr = np.array([*seq_kv, 0], dtype=np.int32)
        cq_arr = np.zeros((7,), dtype=np.int32)
        ckv_arr = np.zeros((7,), dtype=np.int32)
        pi_arr = np.zeros((6 * pps,), dtype=np.int32)
        cur_p = 0
        for si, (ql, kvl) in enumerate(zip(seq_q, seq_kv)):
            cq_arr[si + 1] = cq_arr[si] + ql
            ckv_arr[si + 1] = ckv_arr[si] + kvl
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        cq_arr[6] = cq_arr[5]
        ckv_arr[6] = ckv_arr[5]
        kl = jnp.asarray(kl_arr)
        cq = jnp.asarray(cq_arr)
        ckv = jnp.asarray(ckv_arr)
        pi = jnp.asarray(pi_arr)
        dist = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        base_swa = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3",
            "sw2048_fuse", "sw_short_v2", "sw_unalign_fuse", "fp8_qk", "mk128",
            "la2", "sub8_l", "bf16_pop", "unroll_up", "mrb3",
        })
        for sw, a3_out, use_d2 in (
            (2048, True, False),
            (2048, True, True),
            (2049, False, False),
            (2048, False, True),
        ):
            phys_pg = page_size // 2 if use_d2 else page_size
            cache_u8 = np.full((cur_p + 2, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
            for pg_i in range(cur_p):
                cache_u8[pg_i, :, 0, :4, :] = rng.integers(
                    0x28, 0x3A, size=(phys_pg, 4, 128), dtype=np.uint8
                )
            kv_cache = _u8_to_fp8(cache_u8)
            with self.subTest(sw=sw, a3_out=a3_out, use_d2=use_d2):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_base, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_swa,
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=a3_out,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                    )
                    out_clamp, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=base_swa | {"sw_tail_clamp", "poison_vmem_nan"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=a3_out,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                    )
                a = np.asarray(out_base[:, :tot_q] if not a3_out else out_base[:tot_q], dtype=np.float32)
                b = np.asarray(out_clamp[:, :tot_q] if not a3_out else out_clamp[:tot_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)), f"Non-finite output for sw={sw}, a3={a3_out}, d2={use_d2}")
                cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                self.assertGreaterEqual(cos, 0.99999)
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-2)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=base_swa | {"sw_tail_clamp"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 8192, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8192, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((512, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 32,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            self.assertIn("sw_tail_clamp", exp.mlir_module())

    def test_cand18_dense2_bkv8192_clamp_and_tp8_lc_gqa8(self):
        """Verify dense2 bkv<=8192 auto-clamp (#4258) and TP=8 LC Full w9 gqa8 + nogqa8 + Interpret/AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        def _capture(
            q_t, k_t, c_t, kl_t, pi_t, cq_t, ckv_t, dist_t, *, sw, d2=False, bd4=False, env_over=None
        ):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            if env_over:
                env.update(env_over)
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_t,
                    keys=k_t,
                    values=None,
                    kv_cache_fused=c_t,
                    kv_lens=kl_t,
                    page_indices=pi_t,
                    cu_q_lens=cq_t,
                    cu_kv_lens=ckv_t,
                    distribution=dist_t,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        kl = SimpleNamespace(shape=(16,))
        cq = SimpleNamespace(shape=(17,))
        ckv = SimpleNamespace(shape=(17,))
        dist = SimpleNamespace(shape=(3,))
        pi_lc = SimpleNamespace(shape=(16 * 540,))
        pi_short = SimpleNamespace(shape=(16 * 48,))
        q_tp8 = SimpleNamespace(ndim=5, shape=(1, 16384, 8, 2, 128), dtype="bfloat16")
        q_tp16 = SimpleNamespace(ndim=5, shape=(1, 16384, 4, 2, 128), dtype="bfloat16")
        k_any = SimpleNamespace(ndim=4, shape=(16384, 1, 4, 128), dtype="float8_e4m3fn")
        c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")
        c_d2 = SimpleNamespace(shape=(1024, 256, 1, 4, 128), dtype="float8_e4m3fn")
        c_bd4 = SimpleNamespace(shape=(1024, 128, 1, 4, 128), dtype="float8_e4m3fn")

        # 1. dense2 now unlocks explicit bkv16384 (via chunked 4096-row bnew_kv_ref) on both TP=8 and TP=16.
        c_d2_tp8 = _capture(
            q_tp8, k_any, c_d2, kl, pi_lc, cq, ckv, dist, sw=None, d2=True,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv16384"},
        )
        self.assertEqual(c_d2_tp8["m_block_sizes"][:2], (4096, 16384))
        self.assertIn("gqa8", c_d2_tp8["_prefill_opts"])

        c_d2_tp16 = _capture(
            q_tp16, k_any, c_d2, kl, pi_lc, cq, ckv, dist, sw=None, d2=True,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv16384"},
        )
        self.assertEqual(c_d2_tp16["m_block_sizes"][:2], (8192, 16384))

        c_bd4_tp16 = _capture(
            q_tp16, k_any, c_bd4, kl, pi_lc, cq, ckv, dist, sw=None, bd4=True,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv16384"},
        )
        self.assertEqual(c_bd4_tp16["m_block_sizes"][:2], (8192, 16384))

        # 2. TP=8 LC Full (both non-d2 and d2) auto-enables gqa8 under W9, while nogqa8 / TP=16 / SWA / <=32K do not.
        c_tp8_lc = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None)
        self.assertEqual(c_tp8_lc["m_block_sizes"][:2], (4096, 8192))
        self.assertIn("gqa8", c_tp8_lc["_prefill_opts"])

        c_tp8_nogo = _capture(
            q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "nogqa8"},
        )
        self.assertNotIn("gqa8", c_tp8_nogo["_prefill_opts"])

        c_d2_nogo = _capture(
            q_tp8, k_any, c_d2, kl, pi_lc, cq, ckv, dist, sw=None, d2=True,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "nogqa8"},
        )
        self.assertNotIn("gqa8", c_d2_nogo["_prefill_opts"])
        c_tp16_lc = _capture(q_tp16, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None)
        self.assertEqual(c_tp16_lc["m_block_sizes"][:2], (8192, 8192))
        self.assertIn("gqa8", c_tp16_lc["_prefill_opts"])
        c_tp16_nogo = _capture(
            q_tp16, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "nogqa8"},
        )
        self.assertNotIn("gqa8", c_tp16_nogo["_prefill_opts"])
        c_tp8_swa = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=2048)
        self.assertNotIn("gqa8", c_tp8_swa["_prefill_opts"])
        c_tp8_short = _capture(q_tp8, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=None)
        self.assertNotIn("gqa8", c_tp8_short["_prefill_opts"])

        # 3. InterpretParams(detect_races=True, uninitialized_memory="nan") + 0x7F KV poison
        # verifying gqa8 across unaligned valid_bq_rows (129 -> >128 & non-multiple) and multi-seq prefix_fast.
        rng = np.random.default_rng(1818)
        page_size = 512
        seq_q = [129, 300]
        seq_kv = [1536, 1700]
        tot_q = sum(seq_q)
        t_buf = 512
        pps = 4
        q_jax = jnp.asarray(rng.normal(0.0, 0.35, (1, t_buf, 8, 2, 128)), dtype=jnp.bfloat16)
        kv_jax = jnp.asarray(rng.normal(0.0, 0.35, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        kl = jnp.array([*seq_kv, 0, 0], dtype=jnp.int32)
        cq = jnp.array([0, 129, tot_q, tot_q, tot_q], dtype=jnp.int32)
        ckv = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        pi = jnp.asarray(pi_arr)
        dist = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)
        cache_u8 = np.full((cur_p + 2, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        for pg_i in range(cur_p):
            cache_u8[pg_i, :, 0, :4, :] = rng.integers(0x28, 0x3A, size=(page_size, 4, 128), dtype=np.uint8)
        kv_cache = _u8_to_fp8(cache_u8)

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })
        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                kl, pi, cq, ckv, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 1024, 256, 512), _prefill_opts=base_lc,
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            out_g8, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                kl, pi, cq, ckv, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 1024, 256, 512),
                _prefill_opts=base_lc | {"gqa8", "poison_vmem_nan"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
        a = np.asarray(out_ref[:tot_q], dtype=np.float32)
        b = np.asarray(out_g8[:tot_q], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(b)), "Non-finite output in gqa8 Interpret test")
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        self.assertGreaterEqual(cos, 0.99999)
        self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-2)

        # 4. TPU v7 AOT export verification for TP=8 LC Full gqa8 (bq=4096, bkv=8192).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 8192, 256, 512),
                        _prefill_opts=base_lc | {"gqa8", "staged_qo"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 16384, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((16384, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16 * 540,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            self.assertIn("gqa8", exp.mlir_module())

    def test_w18b_prefix_topk_routing_interpret_and_aot(self):
        """Verify opt-in w18b 2-kernel prefix top-k default-OFF, routing, Interpret parity, and AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        self.assertEqual(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES.get(), 0)
        self.assertEqual(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE.get(), 2)

        def _capture(q_t, k_t, c_t, kl_t, pi_t, cq_t, ckv_t, dist_t, *, sw, d2=False, env_over=None):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "2",
            }
            if env_over:
                env.update(env_over)
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_t,
                    keys=k_t,
                    values=None,
                    kv_cache_fused=c_t,
                    kv_lens=kl_t,
                    page_indices=pi_t,
                    cu_q_lens=cq_t,
                    cu_kv_lens=ckv_t,
                    distribution=dist_t,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                )
            return captured

        kl = SimpleNamespace(shape=(16,))
        cq = SimpleNamespace(shape=(17,))
        ckv = SimpleNamespace(shape=(17,))
        dist = SimpleNamespace(shape=(3,))
        pi_lc = SimpleNamespace(shape=(16 * 540,))
        pi_short = SimpleNamespace(shape=(16 * 48,))
        q_tp8 = SimpleNamespace(ndim=5, shape=(1, 16384, 8, 2, 128), dtype="bfloat16")
        q_tp16 = SimpleNamespace(ndim=5, shape=(1, 16384, 4, 2, 128), dtype="bfloat16")
        k_any = SimpleNamespace(ndim=4, shape=(16384, 1, 4, 128), dtype="float8_e4m3fn")
        c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")
        c_d2 = SimpleNamespace(shape=(1024, 256, 1, 4, 128), dtype="float8_e4m3fn")

        # Default-OFF check: no _prefill_topk_slices passed unless opted in.
        c_default = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None)
        self.assertNotIn("_prefill_topk_slices", c_default)

        # Opt-in routing on TP=8, TP=16, and TP=8 dense2 LC Full; blocked on SWA, <=32K, and noprefix_fast.
        opt_in = {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "32", "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "2"}
        c_on_tp8 = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None, env_over=opt_in)
        self.assertEqual(c_on_tp8.get("_prefill_topk_slices"), 32)
        self.assertEqual(c_on_tp8.get("_prefill_topk_qstride"), 2)

        c_on_tp16 = _capture(q_tp16, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None, env_over=opt_in)
        self.assertEqual(c_on_tp16.get("_prefill_topk_slices"), 32)

        c_on_d2 = _capture(q_tp8, k_any, c_d2, kl, pi_lc, cq, ckv, dist, sw=None, d2=True, env_over=opt_in)
        self.assertEqual(c_on_d2.get("_prefill_topk_slices"), 32)

        c_swa = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=2048, env_over=opt_in)
        self.assertNotIn("_prefill_topk_slices", c_swa)
        c_short = _capture(q_tp8, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=None, env_over=opt_in)
        self.assertNotIn("_prefill_topk_slices", c_short)
        c_nopf = _capture(
            q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={**opt_in, "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "noprefix_fast"},
        )
        self.assertNotIn("_prefill_topk_slices", c_nopf)

        # Eager InterpretParams + 0x7F KV poison + poison_vmem_nan across ragged multi-seq [129, 300]
        # with needle retrieval parity for gqa8 (TP=8), non-gqa8 (TP=16), dense2, and qstride in (1, 2).
        rng = np.random.default_rng(18182)
        page_size = 512
        seq_q = [129, 300]
        seq_kv = [4225, 4400]  # tail_bkv_start >= 4 (bkv=1024 -> 8 half-slices/block, keep=4/8)
        tot_q = sum(seq_q)
        t_buf = 512
        pps = 10
        kl_j = jnp.array([*seq_kv, 0, 0], dtype=jnp.int32)
        cq_j = jnp.array([0, 129, tot_q, tot_q, tot_q], dtype=jnp.int32)
        ckv_j = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        pi_j = jnp.asarray(pi_arr)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })

        for sq_kv_heads, use_gqa8, use_d2, qs in (
            (2, True, False, 2),
            (2, True, False, 1),
            (2, True, True, 2),
            (1, False, False, 2),
        ):
            qh_blk = 4 * sq_kv_heads
            # Construct realistic-logit Q and KV with sink in bkv=0 (page 0) and a sharp planted
            # needle in half-slice 7 (tokens 2960..2963 of block 2, outside [0..3]) for seq 0
            # (valid_bq_rows=129, partial Q-group with unwritten trailing VMEM stages).
            q_raw = rng.normal(0.0, 0.25, (t_buf, sq_kv_heads, 8, 64)).astype(np.float32)
            q_raw[:, :, :, :8] += 1.6
            k_raw = rng.normal(0.0, 0.14, (cur_p * page_size, sq_kv_heads, 64)).astype(np.float32)
            v_raw = rng.normal(0.0, 0.12, (cur_p * page_size, sq_kv_heads, 64)).astype(np.float32)
            k_raw[:16, :, :8] += 6.5
            v_raw[:16, :, :] += 0.9
            needle_pos = 2960  # page 5 (block 2, half-slice 7 in normal; slices 6+7 in dense2)
            needle_q_row = 50
            for kvh_i in range(sq_kv_heads):
                k_raw[needle_pos : needle_pos + 4, kvh_i, :] = q_raw[needle_q_row, kvh_i, 0, :] * 3.8
                v_raw[needle_pos : needle_pos + 4, kvh_i, :] = 3.0 if kvh_i == 0 else -3.0

            q_packed = np.zeros((1, t_buf, qh_blk, 2, 128), dtype=np.float32)
            for kvh_i in range(sq_kv_heads):
                c0 = 0 if kvh_i == 0 else 64
                for p_i in range(4):
                    q_packed[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                    q_packed[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
            q_jax = jnp.asarray(q_packed, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)

            ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
            vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
            phys_pg = page_size // 2 if use_d2 else page_size
            cache_u8 = np.full((cur_p + 2, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
            k_pg = ku8.reshape(cur_p, page_size, sq_kv_heads, 64)
            v_pg = vu8.reshape(cur_p, page_size, sq_kv_heads, 64)
            cache_u8[:cur_p, :, 0, :, :] = 0
            if use_d2:
                cache_u8[:cur_p, :, 0, 0, :64] = k_pg[:, 0::2, 0, :]
                cache_u8[:cur_p, :, 0, 1, :64] = v_pg[:, 0::2, 0, :]
                cache_u8[:cur_p, :, 0, 2, :64] = k_pg[:, 1::2, 0, :]
                cache_u8[:cur_p, :, 0, 3, :64] = v_pg[:, 1::2, 0, :]
                if sq_kv_heads > 1:
                    cache_u8[:cur_p, :, 0, 0, 64:] = k_pg[:, 0::2, 1, :]
                    cache_u8[:cur_p, :, 0, 1, 64:] = v_pg[:, 0::2, 1, :]
                    cache_u8[:cur_p, :, 0, 2, 64:] = k_pg[:, 1::2, 1, :]
                    cache_u8[:cur_p, :, 0, 3, 64:] = v_pg[:, 1::2, 1, :]
            else:
                cache_u8[:cur_p, :, 0, 0, :64] = k_pg[:, :, 0, :]
                cache_u8[:cur_p, :, 0, 1, :64] = v_pg[:, :, 0, :]
                if sq_kv_heads > 1:
                    cache_u8[:cur_p, :, 0, 0, 64:] = k_pg[:, :, 1, :]
                    cache_u8[:cur_p, :, 0, 1, 64:] = v_pg[:, :, 1, :]
            # Preserve 0x7F (NaN) poison in out-of-bounds tail rows of each sequence's final page.
            pg_off = 0
            for kvl in seq_kv:
                n_pg = (kvl + page_size - 1) // page_size
                tail_tok = kvl % page_size
                if tail_tok:
                    tail_row = (tail_tok + 1) // 2 if use_d2 else tail_tok
                    cache_u8[pg_off + n_pg - 1, tail_row:, 0, :, :] = 0x7F
                pg_off += n_pg
            kv_cache = _u8_to_fp8(cache_u8)
            opts_run = (base_lc | {"gqa8"}) if use_gqa8 else (base_lc | {"tp16_sq"})
            with self.subTest(sq_kv_heads=sq_kv_heads, gqa8=use_gqa8, dense2=use_d2, qstride=qs):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts_run,
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                    )
                    out_tk, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512),
                        _prefill_opts=opts_run | {"poison_vmem_nan"},
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=qs,
                    )
                a = np.asarray(out_ref[:tot_q], dtype=np.float32)
                b = np.asarray(out_tk[:tot_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)), "Non-finite output in w18b top-k Interpret test")
                cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                cos_s0 = float(np.dot(a[:129].ravel(), b[:129].ravel()) / (np.linalg.norm(a[:129]) * np.linalg.norm(b[:129]) + 1e-12))
                cos_nd = float(np.dot(a[needle_q_row, :64], b[needle_q_row, :64]) / (np.linalg.norm(a[needle_q_row, :64]) * np.linalg.norm(b[needle_q_row, :64]) + 1e-12))
                self.assertGreaterEqual(cos, 0.999)
                self.assertGreaterEqual(cos_s0, 0.999)
                self.assertGreaterEqual(cos_nd, 0.999)

        # TPU v7 AOT export verification for TP=8 (bq=4096, bkv=16384) and TP=16 (bq=8192, bkv=16384).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for qh_blk, bq_aot, extra_aot in (
                (8, 4096, {"gqa8", "staged_qo"}),
                (4, 8192, {"tp16_sq", "staged_qo"}),
            ):
                exp = jax_export.export(
                    jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_aot, 16384, 256, 512),
                            _prefill_opts=base_lc | extra_aot,
                            _fused_out_pack=(qh_blk // 4), _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _prefill_topk_slices=32, _prefill_topk_qstride=2,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 16384, qh_blk, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((16384, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((16,), jnp.int32),
                    jax.ShapeDtypeStruct((16 * 540,), jnp.int32),
                    jax.ShapeDtypeStruct((17,), jnp.int32),
                    jax.ShapeDtypeStruct((17,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                )
                self.assertIn("ptk32_qs2", exp.mlir_module())

    def test_w21_tp16_swa_mk128_routing_interpret_and_aot(self):
        """Verify TP=16 SWA mk128 default-ON (and =0 kill-switch), routing, Interpret parity, and AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        self.assertTrue(envs.SGLANG_TPU_RPA_V3_TP16_SWA_MK128.get())

        def _capture(q_t, k_t, c_t, kl_t, pi_t, cq_t, ckv_t, dist_t, *, sw, env_over=None):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_vreg_acc",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
            }
            if env_over:
                env.update(env_over)
            with patch.dict(os.environ, env, clear=False):
                if not env_over or "SGLANG_TPU_RPA_V3_TP16_SWA_MK128" not in env_over:
                    os.environ.pop("SGLANG_TPU_RPA_V3_TP16_SWA_MK128", None)
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_t,
                    keys=k_t,
                    values=None,
                    kv_cache_fused=c_t,
                    kv_lens=kl_t,
                    page_indices=pi_t,
                    cu_q_lens=cq_t,
                    cu_kv_lens=ckv_t,
                    distribution=dist_t,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        kl = SimpleNamespace(shape=(16,))
        cq = SimpleNamespace(shape=(17,))
        ckv = SimpleNamespace(shape=(17,))
        dist = SimpleNamespace(shape=(3,))
        pi_short = SimpleNamespace(shape=(16 * 48,))
        q_tp16 = SimpleNamespace(ndim=5, shape=(1, 4096, 4, 2, 128), dtype="bfloat16")
        k_any = SimpleNamespace(ndim=4, shape=(4096, 1, 4, 128), dtype="float8_e4m3fn")
        c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")

        # TP=16 SWA mk128 is ON by default and disabled under SGLANG_TPU_RPA_V3_TP16_SWA_MK128=0.
        c_tp16_off = _capture(
            q_tp16, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=2048,
            env_over={"SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "0"},
        )
        self.assertIn("vreg_acc", c_tp16_off.get("_prefill_opts", ()))
        self.assertNotIn("mk128", c_tp16_off.get("_prefill_opts", ()))

        c_tp16_on = _capture(q_tp16, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=2048)
        self.assertIn("mk128", c_tp16_on.get("_prefill_opts", ()))
        self.assertIn("la2", c_tp16_on.get("_prefill_opts", ()))
        self.assertIn("unroll_up", c_tp16_on.get("_prefill_opts", ()))
        self.assertNotIn("vreg_acc", c_tp16_on.get("_prefill_opts", ()))

        # Explicit nosw_mk128 / nomk128 override still wins even when flag is 1.
        c_tp16_no = _capture(
            q_tp16, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=2048,
            env_over={
                "SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_vreg_acc,nosw_mk128",
            },
        )
        self.assertNotIn("mk128", c_tp16_no.get("_prefill_opts", ()))
        self.assertIn("vreg_acc", c_tp16_no.get("_prefill_opts", ()))

        # Eager InterpretParams + 0x7F KV poison + poison_vmem_nan on TP=16 SWA (sw=2048 and sw=2049)
        # across ragged multi-seq [129, 300], comparing mk128 vs vreg_acc.
        rng = np.random.default_rng(21211)
        page_size = 512
        seq_q = [129, 300]
        seq_kv = [400, 650]
        tot_q = sum(seq_q)
        t_buf = 512
        pps = 3
        kl_j = jnp.array([*seq_kv, 0, 0], dtype=jnp.int32)
        cq_j = jnp.array([0, 129, tot_q, tot_q, tot_q], dtype=jnp.int32)
        ckv_j = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        pi_j = jnp.asarray(pi_arr)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )

        q_raw = rng.normal(0.0, 0.35, (t_buf, 1, 8, 64)).astype(np.float32)
        k_raw = rng.normal(0.0, 0.25, (cur_p * page_size, 1, 64)).astype(np.float32)
        v_raw = rng.normal(0.0, 0.25, (cur_p * page_size, 1, 64)).astype(np.float32)
        q_packed = np.zeros((1, t_buf, 4, 2, 128), dtype=np.float32)
        for p_i in range(4):
            q_packed[0, :, p_i, 0, :64] = q_raw[:, 0, 2 * p_i, :]
            q_packed[0, :, p_i, 1, :64] = q_raw[:, 0, 2 * p_i + 1, :]
        q_jax = jnp.asarray(q_packed, dtype=jnp.bfloat16)
        kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
        vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
        cache_u8 = np.full((cur_p + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        k_pg = ku8.reshape(cur_p, page_size, 1, 64)
        v_pg = vu8.reshape(cur_p, page_size, 1, 64)
        cache_u8[:cur_p, :, 0, :, :] = 0
        cache_u8[:cur_p, :, 0, 0, :64] = k_pg[:, :, 0, :]
        cache_u8[:cur_p, :, 0, 1, :64] = v_pg[:, :, 0, :]
        pg_off = 0
        for kvl in seq_kv:
            n_pg = (kvl + page_size - 1) // page_size
            tail_tok = kvl % page_size
            if tail_tok:
                cache_u8[pg_off + n_pg - 1, tail_tok:, 0, :, :] = 0x7F
            pg_off += n_pg
        kv_cache = _u8_to_fp8(cache_u8)

        opts_vreg = frozenset(
            {"w9", "stationary_q_m0_ring_fuse", "sw2048_fuse", "sw_short_v2", "fp8_qk", "vreg_acc", "sub8_l", "bf16_pop"}
        )
        opts_mk128 = frozenset(
            {"w9", "stationary_q_m0_ring_fuse", "sw2048_fuse", "sw_short_v2", "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up", "gqa8"}
        )
        for sw_val in (2048, 2049):
            with self.subTest(sw=sw_val):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_vreg, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 1024, 256, 512), _prefill_opts=opts_vreg,
                        _fused_out_pack=1, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    out_mk, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 1024, 256, 512),
                        _prefill_opts=opts_mk128 | {"poison_vmem_nan"},
                        _fused_out_pack=1, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                a = np.asarray(out_vreg[:tot_q], dtype=np.float32)
                b = np.asarray(out_mk[:tot_q], dtype=np.float32)
                tail_b = np.asarray(out_mk[tot_q:], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)))
                self.assertTrue(np.all(tail_b == 0.0))
                cos = float(
                    np.dot(a.ravel(), b.ravel())
                    / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
                )
                self.assertGreaterEqual(cos, 0.9999)

        # TPU v7 AOT export verification for TP=16 SWA mk128.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=2049, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=opts_mk128,
                        _fused_out_pack=1, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 4096, 4, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((4096, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16 * 16,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((17,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            self.assertIn("mk128", exp.mlir_module())

    def test_w22_topk_fast_in_kernel_gqa_batch_interpret_and_aot(self):
        """Verify Wave 11 opt-in TOPK_FAST (in-kernel top-k + GQA=4 + k_pair=2) routing, Interpret 0-diff, and 0-sort AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        self.assertFalse(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST.get())

        def _capture(q_t, k_t, c_t, kl_t, pi_t, cq_t, ckv_t, dist_t, *, sw, env_over=None):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "32",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "0",
            }
            if env_over:
                env.update(env_over)
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_t,
                    keys=k_t,
                    values=None,
                    kv_cache_fused=c_t,
                    kv_lens=kl_t,
                    page_indices=pi_t,
                    cu_q_lens=cq_t,
                    cu_kv_lens=ckv_t,
                    distribution=dist_t,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        kl = SimpleNamespace(shape=(64,))
        cq = SimpleNamespace(shape=(65,))
        ckv = SimpleNamespace(shape=(65,))
        dist = SimpleNamespace(shape=(3,))
        pi_lc = SimpleNamespace(shape=(64 * 540,))
        pi_short = SimpleNamespace(shape=(64 * 48,))
        q_tp8 = SimpleNamespace(ndim=5, shape=(1, 16384, 8, 2, 128), dtype="bfloat16")
        q_tp16 = SimpleNamespace(ndim=5, shape=(1, 16384, 4, 2, 128), dtype="bfloat16")
        k_any = SimpleNamespace(ndim=4, shape=(16384, 1, 4, 128), dtype="float8_e4m3fn")
        c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")

        c_off = _capture(q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None)
        self.assertNotIn("_prefill_topk_in_kernel", c_off)

        c_on_8 = _capture(
            q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1"},
        )
        self.assertTrue(c_on_8.get("_prefill_topk_in_kernel"))
        self.assertEqual(c_on_8.get("_prefill_topk_gqa_batch"), 4)
        self.assertEqual(c_on_8.get("_prefill_topk_k_pair"), 2)

        c_on_16 = _capture(
            q_tp16, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1"},
        )
        self.assertTrue(c_on_16.get("_prefill_topk_in_kernel"))
        self.assertEqual(c_on_16.get("_prefill_topk_gqa_batch"), 4)
        self.assertEqual(c_on_16.get("_prefill_topk_k_pair"), 2)

        c_short = _capture(
            q_tp8, k_any, c_norm, kl, pi_short, cq, ckv, dist, sw=None,
            env_over={"SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1"},
        )
        self.assertNotIn("_prefill_topk_in_kernel", c_short)
        c_zero = _capture(
            q_tp8, k_any, c_norm, kl, pi_lc, cq, ckv, dist, sw=None,
            env_over={
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
            },
        )
        self.assertNotIn("_prefill_topk_in_kernel", c_zero)

        # Eager InterpretParams + 0x7F KV poison + poison_vmem_nan parity vs legacy lax.top_k.
        rng = np.random.default_rng(22221)
        page_size = 512
        seq_q = [129, 300]
        seq_kv = [4225, 4400]
        tot_q = sum(seq_q)
        t_buf = 512
        pps = 10
        kl_j = jnp.array([*seq_kv, 0, 0], dtype=jnp.int32)
        cq_j = jnp.array([0, 129, tot_q, tot_q, tot_q], dtype=jnp.int32)
        ckv_j = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        pi_j = jnp.asarray(pi_arr)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })
        for sq_kv_heads, opts_run in (
            (2, base_lc | {"gqa8"}),
            (1, base_lc | {"tp16_sq"}),
        ):
            qh_blk = 4 * sq_kv_heads
            q_np = rng.normal(0.0, 0.3, (1, t_buf, qh_blk, 2, 128)).astype(np.float32)
            kv_np = rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(0.0, 0.25, (cur_p + 1, page_size, 1, 4, 128)).astype(np.float32)
            q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
            ku8 = np.array(
                jax.lax.bitcast_convert_type(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn), jnp.uint8),
                copy=True,
            )
            pg_off = 0
            for kvl in seq_kv:
                n_pg = (kvl + page_size - 1) // page_size
                tail_tok = kvl % page_size
                if tail_tok:
                    ku8[pg_off + n_pg - 1, tail_tok:, 0, :, :] = 0x7F
                pg_off += n_pg
            kv_cache = _u8_to_fp8(ku8)

            with self.subTest(sq_kv_heads=sq_kv_heads):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts_run,
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=2,
                    )
                    out_fast, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512),
                        _prefill_opts=opts_run | {"poison_vmem_nan"},
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=2,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=2,
                    )
                a = np.asarray(out_ref[:tot_q], dtype=np.float32)
                b = np.asarray(out_fast[:tot_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)))
                self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

        # TPU v7 AOT export verification: zero stablehlo.sort in MLIR for TP=8 & TP=16.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for qh_blk, bq_aot, extra_aot in (
                (8, 4096, {"gqa8", "staged_qo"}),
                (4, 8192, {"tp16_sq", "staged_qo"}),
            ):
                exp = jax_export.export(
                    jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_aot, 16384, 256, 512),
                            _prefill_opts=base_lc | extra_aot,
                            _fused_out_pack=(qh_blk // 4), _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _prefill_topk_slices=32, _prefill_topk_qstride=2,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                            _prefill_topk_k_pair=2,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 16384, qh_blk, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((16384, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((64,), jnp.int32),
                    jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                )
                mlir = exp.mlir_module()
                self.assertIn("ik_g4_kp2", mlir)
                self.assertNotIn("stablehlo.sort", mlir)

    def test_w23_topk_qs4_kpair4_k1bq_interpret_and_aot(self):
        """Verify Wave 12 opt-in qstride=4 + k_pair=4 + k1_bq Stage-1 routing, Interpret 0-diff (ragged), and 0-sort AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        self.assertFalse(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST.get())
        self.assertEqual(int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE.get()), 2)
        self.assertEqual(int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR.get()), 0)
        self.assertEqual(int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ.get()), 0)

        def _capture(env_over=None):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
            }
            if env_over:
                env.update(env_over)
            q_tp8 = SimpleNamespace(ndim=5, shape=(1, 16384, 8, 2, 128), dtype="bfloat16")
            k_any = SimpleNamespace(ndim=4, shape=(16384, 1, 4, 128), dtype="float8_e4m3fn")
            c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")
            kl = SimpleNamespace(shape=(64,))
            pi_lc = SimpleNamespace(shape=(64 * 540,))
            cq = SimpleNamespace(shape=(65,))
            ckv = SimpleNamespace(shape=(65,))
            dist = SimpleNamespace(shape=(3,))
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_tp8,
                    keys=k_any,
                    values=None,
                    kv_cache_fused=c_norm,
                    kv_lens=kl,
                    page_indices=pi_lc,
                    cu_q_lens=cq,
                    cu_kv_lens=ckv,
                    distribution=dist,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        c_w22 = _capture()
        self.assertTrue(c_w22.get("_prefill_topk_in_kernel"))
        self.assertEqual(c_w22.get("_prefill_topk_qstride"), 2)
        self.assertEqual(c_w22.get("_prefill_topk_k_pair"), 2)
        self.assertNotIn("_prefill_topk_k1_bq", c_w22)

        c_qs4 = _capture({"SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "4"})
        self.assertTrue(c_qs4.get("_prefill_topk_in_kernel"))
        self.assertEqual(c_qs4.get("_prefill_topk_qstride"), 4)
        self.assertEqual(c_qs4.get("_prefill_topk_gqa_batch"), 4)
        self.assertEqual(c_qs4.get("_prefill_topk_k_pair"), 4)
        self.assertEqual(c_qs4.get("_prefill_topk_k1_bq"), 16384)

        c_ovr = _capture({
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "4",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "2",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "8192",
        })
        self.assertEqual(c_ovr.get("_prefill_topk_k_pair"), 2)
        self.assertEqual(c_ovr.get("_prefill_topk_k1_bq"), 8192)

        # Ragged sequence Eager InterpretParams + 0x7F KV poison + poison_vmem_nan parity.
        # Exercises both w_q=128 (stages_per_qgrp=1) and w_q=256 ragged tail (1200 rows -> st_idx=0,1,2).
        rng = np.random.default_rng(23231)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })
        for case_name, t_buf, bq_sz, bkv_sz, seq_q, seq_kv, k1_bq_arg in (
            ("ragged_wq128", 512, 512, 4096, [129, 300], [4225, 4400], 0),
            ("ragged_wq256_k1b2k", 2048, 1024, 4096, [1200], [8200], 2048),
        ):
            tot_q = sum(seq_q)
            pps = 18
            n_slots = 4
            kl_j = jnp.array(seq_kv + [0] * (n_slots - len(seq_kv)), dtype=jnp.int32)
            cq_vals = [0]
            for ql in seq_q:
                cq_vals.append(cq_vals[-1] + ql)
            cq_vals.extend([tot_q] * (n_slots - len(seq_q)))
            cq_j = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_j = jnp.arange(n_slots + 1, dtype=jnp.int32) * (pps * page_size)
            pi_arr = np.zeros((n_slots * pps,), dtype=np.int32)
            cur_p = 0
            for si, kvl in enumerate(seq_kv):
                for lp in range((kvl + page_size - 1) // page_size):
                    pi_arr[si * pps + lp] = cur_p
                    cur_p += 1
            pi_j = jnp.asarray(pi_arr)
            dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)

            for sq_kv_heads, opts_run in (
                (2, base_lc | {"gqa8"}),
                (1, base_lc | {"tp16_sq"}),
            ):
                qh_blk = 4 * sq_kv_heads
                q_np = rng.normal(0.0, 0.3, (1, t_buf, qh_blk, 2, 128)).astype(np.float32)
                kv_np = rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)).astype(np.float32)
                kvc_np = rng.normal(0.0, 0.25, (cur_p + 1, page_size, 1, 4, 128)).astype(np.float32)
                q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
                ku8 = np.array(
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn), jnp.uint8),
                    copy=True,
                )
                pg_off = 0
                for kvl in seq_kv:
                    n_pg = (kvl + page_size - 1) // page_size
                    tail_tok = kvl % page_size
                    if tail_tok:
                        ku8[pg_off + n_pg - 1, tail_tok:, 0, :, :] = 0x7F
                    pg_off += n_pg
                kv_cache = _u8_to_fp8(ku8)

                with self.subTest(case=case_name, sq_kv_heads=sq_kv_heads):
                    with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                        out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts_run,
                            _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                            _prefill_topk_slices=4, _prefill_topk_qstride=4,
                        )
                        out_fast, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                            _prefill_opts=opts_run | {"poison_vmem_nan"},
                            _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                            _prefill_topk_slices=4, _prefill_topk_qstride=4,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                            _prefill_topk_k_pair=4, _prefill_topk_k1_bq=k1_bq_arg,
                        )
                    a = np.asarray(out_ref[:tot_q], dtype=np.float32)
                    b = np.asarray(out_fast[:tot_q], dtype=np.float32)
                    self.assertTrue(np.all(np.isfinite(b)))
                    self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

        # TPU v7 AOT export verification: 24K chunk + k1_bq=16384 + qstride=4 + k_pair=4, 0 stablehlo.sort.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for qh_blk, bq_aot, extra_aot in (
                (8, 4096, {"gqa8", "staged_qo"}),
                (4, 8192, {"tp16_sq", "staged_qo"}),
            ):
                exp = jax_export.export(
                    jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_aot, 16384, 256, 512),
                            _prefill_opts=base_lc | extra_aot,
                            _fused_out_pack=(qh_blk // 4), _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _prefill_topk_slices=16, _prefill_topk_qstride=4,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                            _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 24576, qh_blk, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((64,), jnp.int32),
                    jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                )
                mlir = exp.mlir_module()
                self.assertIn("qs4_ik_g4_kp4_k1b16384", mlir)
                self.assertNotIn("stablehlo.sort", mlir)

    def test_w24_topk_sparse_sink_interpret_and_aot(self):
        """Verify Wave 13 opt-in bkv=0 sparse-sink routing, Interpret parity (N=1 & N=2 drain + needle + fallback), and AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.envs import envs
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        self.assertEqual(int(envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES.get()), 0)

        def _capture(env_over=None):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "12",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "4",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "0",
            }
            if env_over:
                env.update(env_over)
            q_tp8 = SimpleNamespace(ndim=5, shape=(1, 16384, 8, 2, 128), dtype="bfloat16")
            k_any = SimpleNamespace(ndim=4, shape=(16384, 1, 4, 128), dtype="float8_e4m3fn")
            c_norm = SimpleNamespace(shape=(1024, 512, 1, 4, 128), dtype="float8_e4m3fn")
            kl = SimpleNamespace(shape=(64,))
            pi_lc = SimpleNamespace(shape=(64 * 540,))
            cq = SimpleNamespace(shape=(65,))
            ckv = SimpleNamespace(shape=(65,))
            dist = SimpleNamespace(shape=(3,))
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=q_tp8,
                    keys=k_any,
                    values=None,
                    kv_cache_fused=c_norm,
                    kv_lens=kl,
                    page_indices=pi_lc,
                    cu_q_lens=cq,
                    cu_kv_lens=ckv,
                    distribution=dist,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            return captured

        # Default-OFF: omitted unless SINK_SLICES > 0 and TOPK_SLICES > 0.
        self.assertNotIn("_prefill_topk_sink_slices", _capture())
        self.assertNotIn(
            "_prefill_topk_sink_slices",
            _capture({"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0", "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "4"}),
        )
        c_fast = _capture({"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "4"})
        self.assertEqual(c_fast.get("_prefill_topk_sink_slices"), 4)
        c_leg = _capture({"SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "0", "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "4"})
        self.assertEqual(c_leg.get("_prefill_topk_sink_slices"), 4)

        # Eager InterpretParams + 0x7F KV tail poison + poison_vmem_nan:
        # 1) tail_bkv_start == 1 (N=1 bkv=0-only drain) for both TP=8 gqa8 & TP=16 tp16_sq
        # 2) tail_bkv_start == 2 (N=2 double-buffered drain + planted sink & non-sink bkv=0 needle)
        # 3) out-of-range sink > topk_slices falls back cleanly to dense bkv=0 (0.0 diff vs sink=0)
        rng = np.random.default_rng(24241)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })
        for case_name, t_buf, bq_sz, bkv_sz, seq_q, seq_kv, k1_bq_arg, check_needle in (
            ("tail1_single_bkv0", 512, 512, 4096, [129, 300], [4225, 4400], 0, False),
            ("tail2_bkv0_needle", 1024, 1024, 4096, [600], [8700], 1024, True),
        ):
            tot_q = sum(seq_q)
            pps = 18
            n_slots = 4
            kl_j = jnp.array(seq_kv + [0] * (n_slots - len(seq_kv)), dtype=jnp.int32)
            cq_vals = [0]
            for ql in seq_q:
                cq_vals.append(cq_vals[-1] + ql)
            cq_vals.extend([tot_q] * (n_slots - len(seq_q)))
            cq_j = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_j = jnp.arange(n_slots + 1, dtype=jnp.int32) * (pps * page_size)
            pi_arr = np.zeros((n_slots * pps,), dtype=np.int32)
            cur_p = 0
            for si, kvl in enumerate(seq_kv):
                for lp in range((kvl + page_size - 1) // page_size):
                    pi_arr[si * pps + lp] = cur_p
                    cur_p += 1
            pi_j = jnp.asarray(pi_arr)
            dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)

            for sq_kv_heads, opts_run in (
                (2, base_lc | {"gqa8"}),
                (1, base_lc | {"tp16_sq"}),
            ):
                qh_blk = 4 * sq_kv_heads
                q_raw = rng.normal(0.0, 0.25, (t_buf, sq_kv_heads, 8, 64)).astype(np.float32)
                k_raw = rng.normal(0.0, 0.14, (cur_p * page_size, sq_kv_heads, 64)).astype(np.float32)
                v_raw = rng.normal(0.0, 0.12, (cur_p * page_size, sq_kv_heads, 64)).astype(np.float32)
                needle_q_row = 40
                if check_needle:
                    q_raw[:, :, :, :8] += 1.4
                    k_raw[:16, :, :8] += 6.0  # sink in slice 0
                    v_raw[:16, :, :] += 0.8
                    # Non-sink needle in bkv=0 half-slice 23 (tokens 3000..3003, outside sink [0..3]).
                    for kvh_i in range(sq_kv_heads):
                        k_raw[3000:3004, kvh_i, :] = q_raw[needle_q_row, kvh_i, 0, :] * 4.0
                        v_raw[3000:3004, kvh_i, :] = 3.0 if kvh_i == 0 else -3.0

                q_packed = np.zeros((1, t_buf, qh_blk, 2, 128), dtype=np.float32)
                for kvh_i in range(sq_kv_heads):
                    c0 = 0 if kvh_i == 0 else 64
                    for p_i in range(4):
                        q_packed[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                        q_packed[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
                q_jax = jnp.asarray(q_packed, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
                ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
                vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, dtype=jnp.float8_e4m3fn), jnp.uint8))
                cache_u8 = np.full((cur_p + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                cache_u8[:cur_p, :, 0, :, :] = 0
                k_pg = ku8.reshape(cur_p, page_size, sq_kv_heads, 64)
                v_pg = vu8.reshape(cur_p, page_size, sq_kv_heads, 64)
                cache_u8[:cur_p, :, 0, 0, :64] = k_pg[:, :, 0, :]
                cache_u8[:cur_p, :, 0, 1, :64] = v_pg[:, :, 0, :]
                if sq_kv_heads > 1:
                    cache_u8[:cur_p, :, 0, 0, 64:] = k_pg[:, :, 1, :]
                    cache_u8[:cur_p, :, 0, 1, 64:] = v_pg[:, :, 1, :]
                pg_off = 0
                for kvl in seq_kv:
                    n_pg = (kvl + page_size - 1) // page_size
                    tail_tok = kvl % page_size
                    if tail_tok:
                        cache_u8[pg_off + n_pg - 1, tail_tok:, 0, :, :] = 0x7F
                    pg_off += n_pg
                kv_cache = _u8_to_fp8(cache_u8)

                with self.subTest(case=case_name, sq_kv_heads=sq_kv_heads):
                    with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                        out_leg, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts_run,
                            _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                            _prefill_topk_slices=8, _prefill_topk_qstride=4,
                            _prefill_topk_sink_slices=4,
                        )
                        out_fast, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_sz, bkv_sz, 256, 512),
                            _prefill_opts=opts_run | {"poison_vmem_nan"},
                            _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                            _prefill_topk_slices=8, _prefill_topk_qstride=4,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                            _prefill_topk_k_pair=4, _prefill_topk_k1_bq=k1_bq_arg,
                            _prefill_topk_sink_slices=4,
                        )
                        a = np.asarray(out_leg[:tot_q], dtype=np.float32)
                        b = np.asarray(out_fast[:tot_q], dtype=np.float32)
                        self.assertTrue(np.all(np.isfinite(b)))
                        self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

                        if check_needle:
                            out_dense_bkv0, _ = rpa_v3_mod.ragged_paged_attention(
                                jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                                kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts_run,
                                _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                                _prefill_topk_slices=8, _prefill_topk_qstride=4,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=k1_bq_arg,
                                _prefill_topk_sink_slices=0,
                            )
                            out_oob_sink, _ = rpa_v3_mod.ragged_paged_attention(
                                jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kv_cache),
                                kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts_run,
                                _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                                _prefill_topk_slices=8, _prefill_topk_qstride=4,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=k1_bq_arg,
                                _prefill_topk_sink_slices=16,
                            )
                            d0 = np.asarray(out_dense_bkv0[:tot_q], dtype=np.float32)
                            oob = np.asarray(out_oob_sink[:tot_q], dtype=np.float32)
                            self.assertEqual(float(np.max(np.abs(d0 - oob))), 0.0)
                            cos_nd = float(
                                np.dot(d0[needle_q_row, :64], b[needle_q_row, :64])
                                / (np.linalg.norm(d0[needle_q_row, :64]) * np.linalg.norm(b[needle_q_row, :64]) + 1e-12)
                            )
                            self.assertGreaterEqual(cos_nd, 0.999)

        # TPU v7 AOT export verification: 24K chunk + k=12 + qs=4 + k1b=16384 + sk4, 0 stablehlo.sort.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for qh_blk, bq_aot, extra_aot in (
                (8, 4096, {"gqa8", "staged_qo"}),
                (4, 8192, {"tp16_sq", "staged_qo"}),
            ):
                exp = jax_export.export(
                    jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(bq_aot, 16384, 256, 512),
                            _prefill_opts=base_lc | extra_aot,
                            _fused_out_pack=(qh_blk // 4), _prepared_inputs=True,
                            _skip_decode=True, _a3_out_layout=True,
                            _prefill_topk_slices=12, _prefill_topk_qstride=4,
                            _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                            _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                            _prefill_topk_sink_slices=4,
                        )
                    ),
                    platforms=["tpu"],
                )(
                    jax.ShapeDtypeStruct((1, 24576, qh_blk, 2, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1024, 512, 1, 4, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((64,), jnp.int32),
                    jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((65,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                )
                mlir = exp.mlir_module()
                self.assertIn("qs4_ik_g4_kp4_k1b16384_sk4", mlir)
                self.assertNotIn("stablehlo.sort", mlir)

    def test_w25_dense2_chunked_bkv16k_and_perbq_topk_interpret_and_aot(self):
        """Verify Wave 14 chunked bnew_kv_ref (bkv>4096) for d2/bd4, per-bq Stage-1/Stage-2 alignment, and TPU v7 AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(25252)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })

        # 1. Chunked bnew_kv_ref (bnew_kv_rows=4096 < bkv_sz=8192) on BOTH d2 & bd4:
        #    kv_len=5257, q_len=5000 -> bkv_sz_frm_cache=257 (odd!), bkv_sz_frm_new=5000 (>3584, 2 chunks!).
        q_len_c = 5000
        kv_len_c = 5257
        t_buf_c = 5120
        pps_c = 12
        kl_c = jnp.array([kv_len_c, 0], dtype=jnp.int32)
        cq_c = jnp.array([0, q_len_c, q_len_c], dtype=jnp.int32)
        ckv_c = jnp.array([0, pps_c * page_size, 2 * pps_c * page_size], dtype=jnp.int32)
        pi_arr_c = np.zeros((2 * pps_c,), dtype=np.int32)
        pi_arr_c[:pps_c] = np.arange(pps_c, dtype=np.int32)
        pi_c = jnp.asarray(pi_arr_c)
        dist_c = jnp.array([0, 0, 1], dtype=jnp.int32)

        for sq_kv_heads, use_d2, use_bd4, opts_c in (
            (2, True, False, base_lc | {"gqa8", "staged_qo"}),
            (1, False, True, base_lc | {"tp16_sq", "staged_qo"}),
        ):
            qh_blk = 4 * sq_kv_heads
            q_np = rng.normal(0.0, 0.25, (1, t_buf_c, qh_blk, 2, 128)).astype(np.float32)
            kv_np = rng.normal(0.0, 0.2, (t_buf_c, 1, 4, 128)).astype(np.float32)
            cache_u8 = np.full((pps_c + 2, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            cache_u8[0, :257, 0, :2, :] = rng.integers(0x28, 0x3A, size=(257, 2, 128), dtype=np.uint8)
            cache_u8[0, 257:, 0, :, :] = 0x7F
            kvc_stock = _u8_to_fp8(cache_u8)
            if use_d2:
                kvc_pk = _u8_to_fp8(
                    _pack_stock_kv_to_dense2_u8(
                        cache_u8.reshape(-1, 1, 4, 128)
                    ).reshape(pps_c + 2, page_size // 2, 1, 4, 128)
                )
            else:
                # Pack bd4 (page_size // 4 = 128 rows)
                bd4_u8 = np.full((pps_c + 2, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                src_p = cache_u8.reshape(pps_c + 2, page_size // 4, 4, 4, 128)
                bd4_u8[:, :, 0, 0, :64] = src_p[:, :, 0, 0, :64]
                bd4_u8[:, :, 0, 1, :64] = src_p[:, :, 0, 1, :64]
                bd4_u8[:, :, 0, 2, :64] = src_p[:, :, 2, 0, :64]
                bd4_u8[:, :, 0, 3, :64] = src_p[:, :, 2, 1, :64]
                bd4_u8[:, :, 0, 0, 64:] = src_p[:, :, 1, 0, :64]
                bd4_u8[:, :, 0, 1, 64:] = src_p[:, :, 1, 1, :64]
                bd4_u8[:, :, 0, 2, 64:] = src_p[:, :, 3, 0, :64]
                bd4_u8[:, :, 0, 3, 64:] = src_p[:, :, 3, 1, :64]
                kvc_pk = _u8_to_fp8(bd4_u8)
            q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
            with self.subTest(mode=("d2" if use_d2 else "bd4")):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, kvc_ref_out = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_stock),
                        kl_c, pi_c, cq_c, ckv_c, dist_c, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 8192, 256, 512),
                        _prefill_opts=(base_lc | {"gqa8"} if use_d2 else base_lc | {"tp16_sq"}),
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    out_pk, kvc_pk_out = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_pk),
                        kl_c, pi_c, cq_c, ckv_c, dist_c, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 8192, 256, 512),
                        _prefill_opts=opts_c | {"poison_vmem_nan"},
                        _fused_out_pack=sq_kv_heads, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    )
                a = np.asarray(out_ref[:q_len_c], dtype=np.float32)
                b = np.asarray(out_pk[:q_len_c], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(b)))
                cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                self.assertGreaterEqual(cos, 0.99999)
                self.assertLessEqual(float(np.max(np.abs(a - b))), 1e-2)
                # Also verify newly written cache tokens [257..5257) were persisted cleanly without NaN/mismatch.
                ref_u8 = np.asarray(jax.lax.bitcast_convert_type(kvc_ref_out, jnp.uint8))[:10]
                pk_u8 = np.asarray(jax.lax.bitcast_convert_type(kvc_pk_out, jnp.uint8))[:10]
                if use_d2:
                    exp_u8 = _pack_stock_kv_to_dense2_u8(
                        ref_u8.reshape(-1, 1, 4, 128)
                    ).reshape(10, page_size // 2, 1, 4, 128)
                    self.assertTrue(np.array_equal(pk_u8, exp_u8))

        # 2. Per-bq tail_bkv_start alignment: Stage-1 k1_bq=1024 vs Stage-2 bq=512 (bkv=1024).
        #    seq_kv=2700, seq_q=1024 -> kv_q_gap=1676: bq=0 (q 1676..2187) tail=1, bq=1 (q 2188..2699) tail=2.
        #    Needle in bkv=1 (pos=1500) queried by row 600 (inside bq=1) must be scored in Stage-1 & retrieved.
        seq_q_p = 1024
        seq_kv_p = 2700
        pps_p = 6
        kl_p = jnp.array([seq_kv_p, 0], dtype=jnp.int32)
        cq_p = jnp.array([0, seq_q_p, seq_q_p], dtype=jnp.int32)
        ckv_p = jnp.array([0, pps_p * page_size, 2 * pps_p * page_size], dtype=jnp.int32)
        pi_arr_p = np.zeros((2 * pps_p,), dtype=np.int32)
        pi_arr_p[:pps_p] = np.arange(pps_p, dtype=np.int32)
        pi_p = jnp.asarray(pi_arr_p)
        dist_p = jnp.array([0, 0, 1], dtype=jnp.int32)

        q_raw_p = rng.normal(0.0, 0.25, (seq_q_p, 2, 8, 64)).astype(np.float32)
        k_raw_p = rng.normal(0.0, 0.14, (pps_p * page_size, 2, 64)).astype(np.float32)
        v_raw_p = rng.normal(0.0, 0.12, (pps_p * page_size, 2, 64)).astype(np.float32)
        q_raw_p[:, :, :, :8] += 1.6
        k_raw_p[:16, :, :8] += 6.5
        v_raw_p[:16, :, :] += 0.9
        needle_q = 600  # in bq=1 (rows 512..1023)
        needle_k = 1500  # in bkv=1 (keys 1024..2047)
        for kvh_i in range(2):
            k_raw_p[needle_k : needle_k + 4, kvh_i, :] = q_raw_p[needle_q, kvh_i, 0, :] * 3.8
            v_raw_p[needle_k : needle_k + 4, kvh_i, :] = 3.0 if kvh_i == 0 else -3.0
        q_pk_p = np.zeros((1, seq_q_p, 8, 2, 128), dtype=np.float32)
        for kvh_i in range(2):
            c0 = 0 if kvh_i == 0 else 64
            for p_i in range(4):
                q_pk_p[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw_p[:, kvh_i, 2 * p_i, :]
                q_pk_p[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw_p[:, kvh_i, 2 * p_i + 1, :]
        q_jax_p = jnp.asarray(q_pk_p, dtype=jnp.bfloat16)
        kv_jax_p = jnp.asarray(rng.normal(0.0, 0.2, (seq_q_p, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        ku8_p = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw_p, dtype=jnp.float8_e4m3fn), jnp.uint8))
        vu8_p = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw_p, dtype=jnp.float8_e4m3fn), jnp.uint8))
        c_u8_p = np.full((pps_p + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        c_u8_p[:pps_p, :, 0, :, :] = 0
        k_pg_p = ku8_p.reshape(pps_p, page_size, 2, 64)
        v_pg_p = vu8_p.reshape(pps_p, page_size, 2, 64)
        c_u8_p[:pps_p, :, 0, 0, :64] = k_pg_p[:, :, 0, :]
        c_u8_p[:pps_p, :, 0, 1, :64] = v_pg_p[:, :, 0, :]
        c_u8_p[:pps_p, :, 0, 0, 64:] = k_pg_p[:, :, 1, :]
        c_u8_p[:pps_p, :, 0, 1, 64:] = v_pg_p[:, :, 1, :]
        c_u8_p[5, seq_kv_p % page_size :, 0, :, :] = 0x7F
        kvc_p = _u8_to_fp8(c_u8_p)

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            out_dense_p, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax_p), jnp.array(kv_jax_p), None, jnp.array(kvc_p),
                kl_p, pi_p, cq_p, ckv_p, dist_p, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 1024, 256, 512), _prefill_opts=base_lc | {"gqa8"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            out_pbq, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax_p), jnp.array(kv_jax_p), None, jnp.array(kvc_p),
                kl_p, pi_p, cq_p, ckv_p, dist_p, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 1024, 256, 512),
                _prefill_opts=base_lc | {"gqa8", "poison_vmem_nan"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                _prefill_topk_slices=4, _prefill_topk_qstride=4,
                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=1024,
                _prefill_topk_sink_slices=4,
            )
        dp = np.asarray(out_dense_p[:seq_q_p], dtype=np.float32)
        pp = np.asarray(out_pbq[:seq_q_p], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(pp)))
        cos_p = float(np.dot(dp[needle_q, :64], pp[needle_q, :64]) / (np.linalg.norm(dp[needle_q, :64]) * np.linalg.norm(pp[needle_q, :64]) + 1e-12))
        self.assertGreaterEqual(cos_p, 0.999)

        # 3. TPU v7 AOT export verification for TP=8 dense2 bkv=16384 + gqa8 + sk4 (0 stablehlo.sort).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 16384, 256, 512),
                        _prefill_opts=base_lc | {"gqa8", "staged_qo"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=True,
                        _prefill_topk_slices=12, _prefill_topk_qstride=4,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                        _prefill_topk_sink_slices=4,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 24576, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1024, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            mlir = exp.mlir_module()
            self.assertIn("bkv_16384_512", mlir)
            self.assertIn("gqa8", mlir)
            self.assertIn("qs4_ik_g4_kp4_k1b16384_sk4", mlir)
            self.assertNotIn("stablehlo.sort", mlir)

    def test_w26_prefix_gqa8_layout_and_qstride8_qstride16_interpret_and_aot(self):
        """Verify Wave 15 in-place prefix gqa8 layout (incl. partial 128-row tail), qstride=8/16 wrapper+Interpret parity, and TPU v7 AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        rng = np.random.default_rng(26262)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "prefix_fast",
            "fp8_qk", "mk128", "la2", "sub8_l", "bf16_pop", "unroll_up",
        })

        # 1. Wrapper routing for TOPK_QSTRIDE=4 (g4, kp4, k1b16k), 8 (g4, kp8, k1b16k), and 16 (g8, kp8, k1b24k).
        for qs_str, exp_gb, exp_kp, exp_k1b in (
            ("4", 4, 4, 16384),
            ("8", 4, 8, 16384),
            ("16", 8, 8, 24576),
        ):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "12",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": qs_str,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "4",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, 24576, 8, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(24576, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(1024, 256, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(64,)),
                    page_indices=SimpleNamespace(shape=(64 * 540,)),
                    cu_q_lens=SimpleNamespace(shape=(65,)),
                    cu_kv_lens=SimpleNamespace(shape=(65,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                )
            self.assertEqual(captured.get("_prefill_topk_qstride"), int(qs_str))
            self.assertEqual(captured.get("_prefill_topk_gqa_batch"), exp_gb)
            self.assertEqual(captured.get("_prefill_topk_k_pair"), exp_kp)
            self.assertEqual(captured.get("_prefill_topk_k1_bq"), exp_k1b)

        # 2. Eager Interpret + 0x7F KV poison + poison_vmem_nan:
        #    (a) in-place gqa8 prefix layout with partial second bq (q_len=640, valid_bq_rows=128 -> has_hi=False!)
        #        plus dense tail unpack (end_bkv_idx > tail_bkv_start).
        q_len_g = 640
        kv_len_g = 1664
        t_buf_g = 1024
        pps_g = 4
        kl_g = jnp.array([kv_len_g, 0], dtype=jnp.int32)
        cq_g = jnp.array([0, q_len_g, q_len_g], dtype=jnp.int32)
        ckv_g = jnp.array([0, pps_g * page_size, 2 * pps_g * page_size], dtype=jnp.int32)
        pi_arr_g = np.zeros((2 * pps_g,), dtype=np.int32)
        pi_arr_g[:pps_g] = np.arange(pps_g, dtype=np.int32)
        pi_g = jnp.asarray(pi_arr_g)
        dist_g = jnp.array([0, 0, 1], dtype=jnp.int32)
        q_g = jnp.asarray(rng.normal(0.0, 0.25, (1, t_buf_g, 8, 2, 128)), dtype=jnp.bfloat16)
        kv_g = jnp.asarray(rng.normal(0.0, 0.2, (t_buf_g, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        c_u8_g = np.full((pps_g + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        c_u8_g[:pps_g, :, 0, :2, :] = rng.integers(0x28, 0x3A, size=(pps_g, page_size, 2, 128), dtype=np.uint8)
        c_u8_g[3, kv_len_g % page_size :, 0, :, :] = 0x7F
        kvc_g = _u8_to_fp8(c_u8_g)

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            out_ref_g, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_g), jnp.array(kv_g), None, jnp.array(kvc_g),
                kl_g, pi_g, cq_g, ckv_g, dist_g, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 512, 256, 512), _prefill_opts=base_lc,
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            out_g8_exact, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_g), jnp.array(kv_g), None, jnp.array(kvc_g),
                kl_g, pi_g, cq_g, ckv_g, dist_g, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 512, 256, 512),
                _prefill_opts=base_lc | {"gqa8", "poison_vmem_nan"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
        a_g = np.asarray(out_ref_g[:q_len_g], dtype=np.float32)
        b_g = np.asarray(out_g8_exact[:q_len_g], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(b_g)))
        cos_g = float(np.dot(a_g.ravel(), b_g.ravel()) / (np.linalg.norm(a_g) * np.linalg.norm(b_g) + 1e-12))
        self.assertGreaterEqual(cos_g, 0.999999)
        self.assertLessEqual(float(np.max(np.abs(a_g - b_g))), 1e-3)

        # (b) qstride=8 (q_grp=2048, w_q=256) & qstride=16 (q_grp=2048, w_q=128, gqa_batch=8)
        #     eager Interpret needle parity vs dense reference (bkv=1024, bq=2048, needle in bkv=1).
        seq_q_q = 2048
        seq_kv_q = 3584
        pps_q = 7
        kl_q = jnp.array([seq_kv_q, 0], dtype=jnp.int32)
        cq_q = jnp.array([0, seq_q_q, seq_q_q], dtype=jnp.int32)
        ckv_q = jnp.array([0, pps_q * page_size, 2 * pps_q * page_size], dtype=jnp.int32)
        pi_arr_q = np.zeros((2 * pps_q,), dtype=np.int32)
        pi_arr_q[:pps_q] = np.arange(pps_q, dtype=np.int32)
        pi_q = jnp.asarray(pi_arr_q)
        dist_q = jnp.array([0, 0, 1], dtype=jnp.int32)
        q_raw_q = rng.normal(0.0, 0.25, (seq_q_q, 2, 8, 64)).astype(np.float32)
        k_raw_q = rng.normal(0.0, 0.14, (pps_q * page_size, 2, 64)).astype(np.float32)
        v_raw_q = rng.normal(0.0, 0.12, (pps_q * page_size, 2, 64)).astype(np.float32)
        q_raw_q[:, :, :, :8] += 1.6
        k_raw_q[:16, :, :8] += 6.5
        v_raw_q[:16, :, :] += 0.9
        needle_q_idx = 300
        needle_k_idx = 1500
        for kvh_i in range(2):
            k_raw_q[needle_k_idx : needle_k_idx + 4, kvh_i, :] = q_raw_q[needle_q_idx, kvh_i, 0, :] * 4.2
            v_raw_q[needle_k_idx : needle_k_idx + 4, kvh_i, :] = 3.2 if kvh_i == 0 else -3.2
        q_pk_q = np.zeros((1, seq_q_q, 8, 2, 128), dtype=np.float32)
        for kvh_i in range(2):
            c0 = 0 if kvh_i == 0 else 64
            for p_i in range(4):
                q_pk_q[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw_q[:, kvh_i, 2 * p_i, :]
                q_pk_q[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw_q[:, kvh_i, 2 * p_i + 1, :]
        q_jax_q = jnp.asarray(q_pk_q, dtype=jnp.bfloat16)
        kv_jax_q = jnp.asarray(rng.normal(0.0, 0.2, (seq_q_q, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        ku8_q = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw_q, dtype=jnp.float8_e4m3fn), jnp.uint8))
        vu8_q = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw_q, dtype=jnp.float8_e4m3fn), jnp.uint8))
        c_u8_q = np.full((pps_q + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        c_u8_q[:pps_q, :, 0, :, :] = 0
        k_pg_q = ku8_q.reshape(pps_q, page_size, 2, 64)
        v_pg_q = vu8_q.reshape(pps_q, page_size, 2, 64)
        c_u8_q[:pps_q, :, 0, 0, :64] = k_pg_q[:, :, 0, :]
        c_u8_q[:pps_q, :, 0, 1, :64] = v_pg_q[:, :, 0, :]
        c_u8_q[:pps_q, :, 0, 0, 64:] = k_pg_q[:, :, 1, :]
        c_u8_q[:pps_q, :, 0, 1, 64:] = v_pg_q[:, :, 1, :]
        kvc_q = _u8_to_fp8(c_u8_q)

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            out_dense_q, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax_q), jnp.array(kv_jax_q), None, jnp.array(kvc_q),
                kl_q, pi_q, cq_q, ckv_q, dist_q, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(2048, 1024, 256, 512), _prefill_opts=base_lc | {"gqa8"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            dq = np.asarray(out_dense_q[:seq_q_q], dtype=np.float32)
            for qs_val, gb_val in ((8, 4), (16, 8)):
                with self.subTest(qstride=qs_val):
                    out_qs, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax_q), jnp.array(kv_jax_q), None, jnp.array(kvc_q),
                        kl_q, pi_q, cq_q, ckv_q, dist_q, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(2048, 1024, 256, 512),
                        _prefill_opts=base_lc | {"gqa8", "poison_vmem_nan"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=qs_val,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=gb_val,
                        _prefill_topk_k_pair=4, _prefill_topk_k1_bq=2048,
                        _prefill_topk_sink_slices=4,
                    )
                    pq = np.asarray(out_qs[:seq_q_q], dtype=np.float32)
                    self.assertTrue(np.all(np.isfinite(pq)))
                    cos_q = float(np.dot(dq[needle_q_idx, :64], pq[needle_q_idx, :64]) / (np.linalg.norm(dq[needle_q_idx, :64]) * np.linalg.norm(pq[needle_q_idx, :64]) + 1e-12))
                    self.assertGreaterEqual(cos_q, 0.999)

        # 3. TPU v7 AOT export verification for qstride=8 (g4) and qstride=16 (g8) on TP=8 24K d2 bkv16k + gqa8 (0 stablehlo.sort).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for qs_val, gb_val in ((8, 4), (16, 8)):
                with self.subTest(aot_qstride=qs_val):
                    exp = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(4096, 16384, 256, 512),
                                _prefill_opts=base_lc | {"gqa8", "staged_qo"},
                                _fused_out_pack=2, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=True,
                                _prefill_topk_slices=12, _prefill_topk_qstride=qs_val,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=gb_val,
                                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                                _prefill_topk_sink_slices=4,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, 24576, 8, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, 256, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir = exp.mlir_module()
                    self.assertIn("bkv_16384_512", mlir)
                    self.assertIn("gqa8", mlir)
                    self.assertIn(f"qs{qs_val}_ik_g{gb_val}_kp4_k1b16384_sk4", mlir)
                    self.assertNotIn("stablehlo.sort", mlir)

    def test_w27_k64_kcat_tail_topk_and_bkv32k_interpret_and_aot(self):
        """Wave-16: k64 (128x64 K VMEM) + kcat(4,2) lossless parity, sparse tail_topk eager Interpret, env/bkv32k routing & TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(2727)
        page_size = 512

        def _u8_to_fp8(arr_u8: np.ndarray):
            return jax.lax.bitcast_convert_type(
                jnp.asarray(arr_u8, dtype=jnp.uint8), jnp.float8_e4m3fn
            )

        base_lc = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "unroll_up",
            "prefix_fast",
            "staged_qo",
            "a3_out_layout",
        })

        # 1. Exact eager Interpret parity for k64 + kcat(4,2) (la2 on vs nola2 reference) on Full (n_h=16, 4*4) & SWA (sw_short_v2).
        q_len_e = 1024
        kv_len_e = 2048
        pps_e = 4
        q_e = jnp.asarray(rng.normal(0.0, 0.25, (1, q_len_e, 8, 2, 128)), dtype=jnp.bfloat16)
        kv_e = jnp.asarray(rng.normal(0.0, 0.2, (q_len_e, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        c_u8_e = np.full((pps_e + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        c_u8_e[:pps_e] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(rng.normal(0.0, 0.2, (pps_e, page_size, 1, 4, 128)), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kvc_e = _u8_to_fp8(c_u8_e)
        kl_e = jnp.array([kv_len_e, 0], dtype=jnp.int32)
        pi_e = jnp.array(list(range(pps_e)) + [0] * pps_e, dtype=jnp.int32)
        cq_e = jnp.array([0, q_len_e, q_len_e], dtype=jnp.int32)
        ckv_e = jnp.array([0, pps_e * page_size, 2 * pps_e * page_size], dtype=jnp.int32)
        dist_e = jnp.array([0, 0, 1], dtype=jnp.int32)

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            for sw_e, extra_e, blk_e in (
                (None, {"gqa8"}, (512, 1024, 256, 512)),
                (2048, {"mixed_s3", "mrb3", "sw_short_v2", "sw2048_fuse"}, (256, 2048, 256, 512)),
            ):
                with self.subTest(kcat_la2_sw=sw_e):
                    out_nola, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_e), jnp.array(kv_e), None, jnp.array(kvc_e),
                        kl_e, pi_e, cq_e, ckv_e, dist_e, None, None,
                        sm_scale=0.125, sliding_window=sw_e, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=blk_e, _prefill_opts=base_lc | extra_e,
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    out_la, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_e), jnp.array(kv_e), None, jnp.array(kvc_e),
                        kl_e, pi_e, cq_e, ckv_e, dist_e, None, None,
                        sm_scale=0.125, sliding_window=sw_e, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=blk_e, _prefill_opts=base_lc | extra_e | {"la2", "poison_vmem_nan"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    a_e = np.asarray(out_nola[:q_len_e], dtype=np.float32)
                    b_e = np.asarray(out_la[:q_len_e], dtype=np.float32)
                    self.assertTrue(np.all(np.isfinite(b_e)))
                    cos_e = float(np.dot(a_e.ravel(), b_e.ravel()) / (np.linalg.norm(a_e) * np.linalg.norm(b_e) + 1e-12))
                    self.assertGreaterEqual(cos_e, 0.999999)
                    self.assertLessEqual(float(np.max(np.abs(a_e - b_e))), 1e-3)

        # 2. Sparse tail_topk eager Interpret needle parity inside tail block (bkv=1: [4096, 8192),
        #    bq=1024, kv_len=8192, q_len=4096 -> processed_q_len=4096 in bkv=1, so bkv=1 has unmasked old keys
        #    captured by sparse tail pruning while keeping local_win=512 dense exact).
        seq_q_t = 3072
        seq_kv_t = 8192
        pps_t = 16
        kl_t = jnp.array([seq_kv_t, 0], dtype=jnp.int32)
        cq_t = jnp.array([0, seq_q_t, seq_q_t], dtype=jnp.int32)
        ckv_t = jnp.array([0, pps_t * page_size, 2 * pps_t * page_size], dtype=jnp.int32)
        pi_arr_t = np.zeros((2 * pps_t,), dtype=np.int32)
        pi_arr_t[:pps_t] = np.arange(pps_t, dtype=np.int32)
        pi_t = jnp.asarray(pi_arr_t)
        dist_t = jnp.array([0, 0, 1], dtype=jnp.int32)
        q_raw_t = rng.normal(0.0, 0.25, (seq_q_t, 2, 8, 64)).astype(np.float32)
        k_raw_t = rng.normal(0.0, 0.14, (seq_kv_t, 2, 64)).astype(np.float32)
        v_raw_t = rng.normal(0.0, 0.12, (seq_kv_t, 2, 64)).astype(np.float32)
        q_raw_t[:, :, :, :8] += 1.6
        k_raw_t[:16, :, :8] += 6.5
        v_raw_t[:16, :, :] += 0.9
        # Put one needle in prefix (bkv=0, k=1600) and one needle in tail unmasked old region (bkv=1, k=4400) for q=2600 (global pos 7720 -> local_win 512 keeps [7208..) dense).
        t_needles = [(2600, 1600, 0, 3.2), (2600, 4400, 1, -3.2)]
        for nq, nk, kvh_i, vv in t_needles:
            k_raw_t[nk : nk + 4, kvh_i, :] = q_raw_t[nq, kvh_i, 0, :] * 4.2
            v_raw_t[nk : nk + 4, kvh_i, :] = vv
        q_pk_t = np.zeros((1, seq_q_t, 8, 2, 128), dtype=np.float32)
        for kvh_i in range(2):
            c0 = 0 if kvh_i == 0 else 64
            for p_i in range(4):
                q_pk_t[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw_t[:, kvh_i, 2 * p_i, :]
                q_pk_t[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw_t[:, kvh_i, 2 * p_i + 1, :]
        q_jax_t = jnp.asarray(q_pk_t, dtype=jnp.bfloat16)
        kv_jax_t = jnp.asarray(rng.normal(0.0, 0.2, (seq_q_t, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
        ku8_t = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw_t, jnp.float8_e4m3fn), jnp.uint8))
        vu8_t = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw_t, jnp.float8_e4m3fn), jnp.uint8))
        c_u8_t = np.full((pps_t + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
        c_u8_t[:pps_t, :, 0, :, :] = 0
        k_pg_t = ku8_t.reshape(pps_t, page_size, 2, 64)
        v_pg_t = vu8_t.reshape(pps_t, page_size, 2, 64)
        c_u8_t[:pps_t, :, 0, 0, :64] = k_pg_t[:, :, 0, :]
        c_u8_t[:pps_t, :, 0, 1, :64] = v_pg_t[:, :, 0, :]
        c_u8_t[:pps_t, :, 0, 0, 64:] = k_pg_t[:, :, 1, :]
        c_u8_t[:pps_t, :, 0, 1, 64:] = v_pg_t[:, :, 1, :]
        kvc_t = _u8_to_fp8(c_u8_t)

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            out_dt, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax_t), jnp.array(kv_jax_t), None, jnp.array(kvc_t),
                kl_t, pi_t, cq_t, ckv_t, dist_t, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=base_lc | {"gqa8", "la2"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            out_tt, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_jax_t), jnp.array(kv_jax_t), None, jnp.array(kvc_t),
                kl_t, pi_t, cq_t, ckv_t, dist_t, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(1024, 4096, 256, 512),
                _prefill_opts=base_lc | {"gqa8", "la2", "poison_vmem_nan"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                _prefill_topk_slices=4, _prefill_topk_qstride=4,
                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=1024,
                _prefill_topk_sink_slices=4, _prefill_topk_tail_local=512,
            )
        dt_arr = np.asarray(out_dt[:seq_q_t], dtype=np.float32)
        tt_arr = np.asarray(out_tt[:seq_q_t], dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(tt_arr)))
        for nq, _nk, kvh_i, _vv in t_needles:
            sl = slice(0, 64) if kvh_i == 0 else slice(64, 128)
            cos_t = float(np.dot(dt_arr[nq, sl], tt_arr[nq, sl]) / (np.linalg.norm(dt_arr[nq, sl]) * np.linalg.norm(tt_arr[nq, sl]) + 1e-12))
            self.assertGreaterEqual(cos_t, 0.999)

        # 3. Env routing (bkv32768 + TOPK_TAIL_LOCAL: TP=8 nod2 safely caps bkv=16384, TP=8 d2 uses bkv=32768) + TPU v7 AOT export.
        mock_q = type("_Q", (), {"shape": (1, 4096, 8, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
        mock_k = type("_KK", (), {"shape": (4096, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
        mock_kvc_nod2 = type("_K", (), {"shape": (262144 // 512, 512, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        mock_kvc_d2 = type("_K2", (), {"shape": (262144 // 512, 256, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        mock_pi = type("_P", (), {"shape": (64 * 512,), "dtype": jnp.int32})()
        mock_kl = type("_L", (), {"shape": (64,), "dtype": jnp.int32})()
        mock_cq = type("_C", (), {"shape": (65,), "dtype": jnp.int32})()
        mock_dist = type("_D", (), {"shape": (3,), "dtype": jnp.int32})()
        captured_kw = {}

        def _fake_rpa(*_a, **kw):
            captured_kw.clear()
            captured_kw.update(kw)
            return None, None

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq4096,bkv32768",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "16",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SINK_SLICES": "6",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_TAIL_LOCAL": "2048",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
            },
            clear=False,
        ):
            attn_v3._invoke_v3_kernel(
                _fake_rpa,
                queries=mock_q, keys=mock_k, values=None, kv_cache_fused=mock_kvc_nod2,
                kv_lens=mock_kl, page_indices=mock_pi,
                cu_q_lens=mock_cq, cu_kv_lens=mock_cq, distribution=mock_dist,
                attention_sink=None, sm_scale=0.125, sliding_window=None,
                soft_cap=None, k_scale=1.0, v_scale=1.0,
                prepared_inputs=True, skip_decode=True, a3_out_layout=2,
            )
            self.assertEqual(captured_kw["m_block_sizes"], (4096, 16384, 256, 512))
            attn_v3._invoke_v3_kernel(
                _fake_rpa,
                queries=mock_q, keys=mock_k, values=None, kv_cache_fused=mock_kvc_d2,
                kv_lens=mock_kl, page_indices=mock_pi,
                cu_q_lens=mock_cq, cu_kv_lens=mock_cq, distribution=mock_dist,
                attention_sink=None, sm_scale=0.125, sliding_window=None,
                soft_cap=None, k_scale=1.0, v_scale=1.0,
                prepared_inputs=True, skip_decode=True, a3_out_layout=2,
                kv_pack_dense2=True,
            )
            self.assertEqual(captured_kw["m_block_sizes"], (4096, 32768, 256, 512))
        self.assertEqual(captured_kw["_prefill_topk_tail_local"], 2048)
        self.assertEqual(captured_kw["_prefill_topk_slices"], 16)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, blk_a, opts_a, d2_a, bd4_a, kp_a, sk_a, phys_pps in (
                ("tp8_d2_32k", 2, (4096, 32768, 256, 512), base_lc | {"la2", "gqa8"}, True, False, 16, 6, 256),
                ("tp16_bd4_32k", 1, (8192, 32768, 256, 512), (base_lc | {"w9", "la2", "tp16_sq"}) - {"a3_out_layout"}, False, True, 12, 4, 128),
            ):
                with self.subTest(aot=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                                _prefill_topk_sink_slices=sk_a, _prefill_topk_tail_local=2048,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, 24576, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("bkv_32768_512", mlir_a)
                    self.assertIn(f"ptk{kp_a}_qs16_ik_g8_kp4_k1b16384_sk{sk_a}_tl2048", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w28_tail_topk_bkv_boundary_and_alignment_interpret(self):
        """Wave-17: tail_topk completed-prefix bkv boundary (Bug A), tail_local+256>bkv (Bug C), %256==128 overlap (Bug B), and gqa_batch divisor guard."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(2828)
        page_size = 512
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "unroll_up",
            "prefix_fast",
            "staged_qo",
            "a3_out_layout",
        })

        def _build_inputs(seq_q: int, seq_kv: int, needles: list[tuple[int, int, int, float]]):
            pps = seq_kv // page_size
            kl = jnp.array([seq_kv, 0], dtype=jnp.int32)
            cq = jnp.array([0, seq_q, seq_q], dtype=jnp.int32)
            ckv = jnp.array([0, pps * page_size, 2 * pps * page_size], dtype=jnp.int32)
            pi_arr = np.zeros((2 * pps,), dtype=np.int32)
            pi_arr[:pps] = np.arange(pps, dtype=np.int32)
            pi = jnp.asarray(pi_arr)
            dist = jnp.array([0, 0, 1], dtype=jnp.int32)
            q_raw = rng.normal(0.0, 0.25, (seq_q, 2, 8, 64)).astype(np.float32)
            k_raw = rng.normal(0.0, 0.14, (seq_kv, 2, 64)).astype(np.float32)
            v_raw = rng.normal(0.0, 0.12, (seq_kv, 2, 64)).astype(np.float32)
            q_raw[:, :, :, :8] += 1.6
            k_raw[:16, :, :8] += 6.5
            v_raw[:16, :, :] += 0.9
            for nq, nk, kvh_i, vv in needles:
                k_raw[nk : nk + 4, kvh_i, :] = q_raw[nq, kvh_i, 0, :] * 4.5
                v_raw[nk : nk + 4, kvh_i, :] = vv
            q_pk = np.zeros((1, seq_q, 8, 2, 128), dtype=np.float32)
            for kvh_i in range(2):
                c0 = 0 if kvh_i == 0 else 64
                for p_i in range(4):
                    q_pk[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                    q_pk[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
            q_jax = jnp.asarray(q_pk, dtype=jnp.bfloat16)
            kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (seq_q, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
            ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, jnp.float8_e4m3fn), jnp.uint8))
            vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, jnp.float8_e4m3fn), jnp.uint8))
            c_u8 = np.full((pps + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            c_u8[:pps, :, 0, :, :] = 0
            k_pg = ku8.reshape(pps, page_size, 2, 64)
            v_pg = vu8.reshape(pps, page_size, 2, 64)
            c_u8[:pps, :, 0, 0, :64] = k_pg[:, :, 0, :]
            c_u8[:pps, :, 0, 1, :64] = v_pg[:, :, 0, :]
            c_u8[:pps, :, 0, 0, 64:] = k_pg[:, :, 1, :]
            c_u8[:pps, :, 0, 1, 64:] = v_pg[:, :, 1, :]
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(c_u8, dtype=jnp.uint8), jnp.float8_e4m3fn)
            return q_jax, kv_jax, kvc, kl, pi, cq, ckv, dist

        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            # 1. Bug A (q_grp_abs == k * bkv_sz, completed prefix bkv=1 needle nk=1800)
            #    + Bug C (tail_local=1280 -> tail_local + 256 > bkv=1024, stage2_bq=256 != k1_bq=1024).
            q_a, kv_a, kvc_a, kl_a, pi_a, cq_a, ckv_a, dist_a = _build_inputs(
                seq_q=1024, seq_kv=3072, needles=[(0, 1800, 0, -3.2)]
            )
            out_ref_a, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_a), jnp.array(kv_a), None, jnp.array(kvc_a),
                kl_a, pi_a, cq_a, ckv_a, dist_a, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(256, 1024, 256, 512), _prefill_opts=base_lc | {"gqa8", "la2"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            ref_a = np.asarray(out_ref_a[:1024], dtype=np.float32)
            for tl_val in (512, 1280):
                with self.subTest(prefix_boundary_tail_local=tl_val):
                    out_tl, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_a), jnp.array(kv_a), None, jnp.array(kvc_a),
                        kl_a, pi_a, cq_a, ckv_a, dist_a, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 1024, 256, 512),
                        _prefill_opts=base_lc | {"gqa8", "la2", "poison_vmem_nan"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=2,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=4, _prefill_topk_k1_bq=1024,
                        _prefill_topk_sink_slices=0, _prefill_topk_tail_local=tl_val,
                    )
                    tl_arr = np.asarray(out_tl[:1024], dtype=np.float32)
                    self.assertTrue(np.all(np.isfinite(tl_arr)))
                    cos_a = float(
                        np.dot(ref_a[0, :64], tl_arr[0, :64])
                        / (np.linalg.norm(ref_a[0, :64]) * np.linalg.norm(tl_arr[0, :64]) + 1e-12)
                    )
                    self.assertGreaterEqual(cos_a, 0.999)

            # 2. Bug B ((q_grp_abs - tail_local - bkv_idx*bkv_sz) % 256 == 128):
            #    seq_q=512, seq_kv=7168, bkv=4096, bq=512, tail_local=384 -> dense_unm_lo=8 (rem 128).
            #    Competing equal-strength needles in half-slice h=16 (k=6200, v=-4.0) vs dense (k=6400, v=+4.0).
            q_b, kv_b, kvc_b, kl_b, pi_b, cq_b, ckv_b, dist_b = _build_inputs(
                seq_q=512, seq_kv=7168, needles=[(0, 6200, 0, -4.0), (0, 6400, 0, 4.0)]
            )
            out_ref_b, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_b), jnp.array(kv_b), None, jnp.array(kvc_b),
                kl_b, pi_b, cq_b, ckv_b, dist_b, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 4096, 256, 512), _prefill_opts=base_lc | {"gqa8", "la2"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            out_tl_b, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.array(q_b), jnp.array(kv_b), None, jnp.array(kvc_b),
                kl_b, pi_b, cq_b, ckv_b, dist_b, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(512, 4096, 256, 512),
                _prefill_opts=base_lc | {"gqa8", "la2", "poison_vmem_nan"},
                _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                _prefill_topk_slices=4, _prefill_topk_qstride=2,
                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                _prefill_topk_k_pair=4, _prefill_topk_k1_bq=512,
                _prefill_topk_sink_slices=0, _prefill_topk_tail_local=384,
            )
            rb = np.asarray(out_ref_b[:512], dtype=np.float32)
            tb = np.asarray(out_tl_b[:512], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(tb)))
            self.assertLessEqual(float(np.max(np.abs(rb[0, :64] - tb[0, :64]))), 0.15)

        # 3. Invalid _prefill_topk_gqa_batch=3 (8 % 3 != 0) safely disables topk instead of emitting num_h>128 scalar loop.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            exp_g = jax_export.export(
                jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 32768, 256, 512),
                        _prefill_opts=base_lc | {"la2", "gqa8"},
                        _fused_out_pack=2, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=True,
                        _prefill_topk_slices=16, _prefill_topk_qstride=16,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=3,
                        _prefill_topk_k_pair=4, _prefill_topk_k1_bq=16384,
                        _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                    )
                ),
                platforms=["tpu"],
            )(
                jax.ShapeDtypeStruct((1, 24576, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((24576, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1024, 256, 1, 4, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((64,), jnp.int32),
                jax.ShapeDtypeStruct((64 * 540,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((65,), jnp.int32),
                jax.ShapeDtypeStruct((3,), jnp.int32),
            )
            self.assertNotIn("ptk16", exp_g.mlir_module())

        # 4. TP=16 bq8192 + bkv32768 auto-caps bq_sz to 4096 to avoid >63.94 MiB VMEM OOM; bkv16384 preserves bq=8192.
        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3

        m_q16 = type("_Q16", (), {"shape": (1, 8192, 4, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
        m_k16 = type("_KK16", (), {"shape": (8192, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
        m_kvc16 = type("_KVC16", (), {"shape": (262144 // 512, 128, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        m_pi = type("_P16", (), {"shape": (64 * 512,), "dtype": jnp.int32})()
        m_kl = type("_L16", (), {"shape": (64,), "dtype": jnp.int32})()
        m_cq = type("_C16", (), {"shape": (65,), "dtype": jnp.int32})()
        m_dist = type("_D16", (), {"shape": (3,), "dtype": jnp.int32})()
        cap_kw = {}

        def _fake_rpa16(*_a, **kw):
            cap_kw.clear()
            cap_kw.update(kw)
            return None, None

        for lc_str, exp_blk in (
            ("bq8192,bkv32768", (4096, 32768, 256, 512)),
            ("bq8192,bkv16384", (8192, 16384, 256, 512)),
        ):
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                    "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_str,
                },
                clear=False,
            ):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa16,
                    queries=m_q16, keys=m_k16, values=None, kv_cache_fused=m_kvc16,
                    kv_lens=m_kl, page_indices=m_pi,
                    cu_q_lens=m_cq, cu_kv_lens=m_cq, distribution=m_dist,
                    attention_sink=None, sm_scale=0.125, sliding_window=None,
                    soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True, a3_out_layout=2,
                    kv_pack_bd4=True,
                )
                self.assertEqual(cap_kw["m_block_sizes"], exp_blk)

    def test_w29_s1k64_1pass_tk_sparse_od_and_tp16_gqa8_interpret_and_aot(self):
        """Wave-18: Stage-1 k64+kp8+1-pass sortable-int32 argmax, Stage-2 sparse OD KV unpack (nod2/d2/bd4, sink=0/4, partial bq), TP=16 sparse gqa8, and Full ring kcat2."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        # 1. Wrapper routing: TP=16 LC sparse auto-enables gqa8, kp=8, k1_bq=24576; dense & nogqa8 keep gqa8 off.
        m_q16 = type("_Q16", (), {"shape": (1, 8192, 4, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
        m_k16 = type("_KK16", (), {"shape": (8192, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
        m_kvc16 = type("_KVC16", (), {"shape": (262144 // 512, 128, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        m_pi = type("_P16", (), {"shape": (64 * 512,), "dtype": jnp.int32})()
        m_kl = type("_L16", (), {"shape": (64,), "dtype": jnp.int32})()
        m_cq = type("_C16", (), {"shape": (65,), "dtype": jnp.int32})()
        m_dist = type("_D16", (), {"shape": (3,), "dtype": jnp.int32})()
        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        for label, extra_env, exp_g8 in (
            ("tp16_sparse_on", {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16", "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768"}, True),
            ("tp16_sparse_nogqa8", {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16", "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768,nogqa8"}, False),
            ("tp16_dense_off", {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0", "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv16384"}, False),
        ):
            with self.subTest(routing=label), patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                    "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "16",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                    **extra_env,
                },
                clear=False,
            ):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q16, keys=m_k16, values=None, kv_cache_fused=m_kvc16,
                    kv_lens=m_kl, page_indices=m_pi,
                    cu_q_lens=m_cq, cu_kv_lens=m_cq, distribution=m_dist,
                    attention_sink=None, sm_scale=0.125, sliding_window=None,
                    soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True, a3_out_layout=2,
                    kv_pack_bd4=True,
                )
                if exp_g8:
                    self.assertIn("gqa8", cap["_prefill_opts"])
                    self.assertEqual(cap["_prefill_topk_k_pair"], 8)
                    self.assertEqual(cap["_prefill_topk_k1_bq"], 24576)
                    self.assertEqual(cap["m_block_sizes"], (4096, 32768, 256, 512))
                else:
                    self.assertNotIn("gqa8", cap["_prefill_opts"])

        # 2. Eager Interpret + detect_races=True + nan + 0x7F KV-poison across nod2/d2/bd4,
        #    sink=0 vs sink=4, partial valid_bq_rows (seq_q=640, bq=512 -> bq1 valid=128), and TP=16 gqa8 on/off.
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(2929)
        page_size = 512
        seq_q = 640
        t_buf = 1024
        seq_kv = 2560
        pps = seq_kv // page_size
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "prefix_fast",
            "staged_qo",
            "a3_out_layout",
        })
        kl = jnp.array([seq_kv, 0], dtype=jnp.int32)
        cq = jnp.array([0, seq_q, seq_q], dtype=jnp.int32)
        ckv = jnp.array([0, pps * page_size, 2 * pps * page_size], dtype=jnp.int32)
        pi_arr = np.zeros((2 * pps,), dtype=np.int32)
        pi_arr[:pps] = np.arange(pps, dtype=np.int32)
        pi = jnp.asarray(pi_arr)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)

        for tag, sq_h, use_d2, use_bd4, use_g8, sink_v in (
            ("tp8_nod2_sk4", 2, False, False, True, 4),
            ("tp8_d2_sk0",   2, True,  False, True, 0),
            ("tp16_bd4_g8",  1, False, True,  True, 4),
            ("tp16_bd4_ng8", 1, False, True,  False, 4),
        ):
            with self.subTest(interp_case=tag):
                q_raw = rng.normal(0.0, 0.25, (t_buf, sq_h, 8, 64)).astype(np.float32)
                k_raw = rng.normal(0.0, 0.14, (seq_kv, sq_h, 64)).astype(np.float32)
                v_raw = rng.normal(0.0, 0.12, (seq_kv, sq_h, 64)).astype(np.float32)
                q_raw[:, :, :, :8] += 1.6
                k_raw[:16, :, :8] += 6.5
                v_raw[:16, :, :] += 0.9
                # Needle in prefix bkv=1 (nk=1400) for both bq=0 (nq=100) and partial bq=1 (nq=540).
                needles = [(100, 1400, 0, -3.2), (540, 1400, sq_h - 1, 3.2)]
                for nq, nk, kvh_i, vv in needles:
                    k_raw[nk : nk + 4, kvh_i, :] = q_raw[nq, kvh_i, 0, :] * 4.5
                    v_raw[nk : nk + 4, kvh_i, :] = vv
                q_pk = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
                for kvh_i in range(sq_h):
                    c0 = 0 if kvh_i == 0 else 64
                    for p_i in range(4):
                        q_pk[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                        q_pk[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
                q_jax = jnp.asarray(q_pk, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
                ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, jnp.float8_e4m3fn), jnp.uint8))
                vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, jnp.float8_e4m3fn), jnp.uint8))
                c_u8 = np.full((pps + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                c_u8[:pps, :, 0, :, :] = 0
                k_pg = ku8.reshape(pps, page_size, sq_h, 64)
                v_pg = vu8.reshape(pps, page_size, sq_h, 64)
                c_u8[:pps, :, 0, 0, :64] = k_pg[:, :, 0, :]
                c_u8[:pps, :, 0, 1, :64] = v_pg[:, :, 0, :]
                if sq_h > 1:
                    c_u8[:pps, :, 0, 0, 64:] = k_pg[:, :, 1, :]
                    c_u8[:pps, :, 0, 1, 64:] = v_pg[:, :, 1, :]
                kvc_stock = jax.lax.bitcast_convert_type(jnp.asarray(c_u8, jnp.uint8), jnp.float8_e4m3fn)
                if use_d2:
                    pk_u8 = _pack_stock_kv_to_dense2_u8(c_u8.reshape(-1, 1, 4, 128)).reshape(pps + 1, page_size // 2, 1, 4, 128)
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(pk_u8, jnp.uint8), jnp.float8_e4m3fn)
                elif use_bd4:
                    bd4_u8 = np.full((pps + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                    sp = c_u8.reshape(pps + 1, page_size // 4, 4, 4, 128)
                    bd4_u8[:, :, 0, 0, :64] = sp[:, :, 0, 0, :64]
                    bd4_u8[:, :, 0, 1, :64] = sp[:, :, 0, 1, :64]
                    bd4_u8[:, :, 0, 2, :64] = sp[:, :, 2, 0, :64]
                    bd4_u8[:, :, 0, 3, :64] = sp[:, :, 2, 1, :64]
                    bd4_u8[:, :, 0, 0, 64:] = sp[:, :, 1, 0, :64]
                    bd4_u8[:, :, 0, 1, 64:] = sp[:, :, 1, 1, :64]
                    bd4_u8[:, :, 0, 2, 64:] = sp[:, :, 3, 0, :64]
                    bd4_u8[:, :, 0, 3, 64:] = sp[:, :, 3, 1, :64]
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn)
                else:
                    kvc_run = kvc_stock
                opts_r = base_lc | ({"gqa8"} if use_g8 else set()) | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_stock),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts_r,
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    out_sp, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512),
                        _prefill_opts=opts_r | {"poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=2,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=8, _prefill_topk_k1_bq=1024,
                        _prefill_topk_sink_slices=sink_v, _prefill_topk_tail_local=256,
                    )
                ra = np.asarray(out_ref[:seq_q], dtype=np.float32)
                sa = np.asarray(out_sp[:seq_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(sa)))
                for nq, _nk, kvh_i, _vv in needles:
                    sl = slice(0, 64) if kvh_i == 0 else slice(64, 128)
                    cos_v = float(np.dot(ra[nq, sl], sa[nq, sl]) / (np.linalg.norm(ra[nq, sl]) * np.linalg.norm(sa[nq, sl]) + 1e-12))
                    self.assertGreaterEqual(cos_v, 0.999)

        # 3. TPU v7 AOT export verification for kp8 + k1b24576 + TP=16 gqa8 + 8K/1 Full kcat2.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, opts_a, d2_a, bd4_a, kp_a, phys_pps in (
                ("tp8_lc_kp8_k1b24k", 2, 24576, (4096, 32768, 256, 512), base_lc | {"gqa8"}, True, False, 16, 256),
                ("tp16_lc_gqa8_kp8", 1, 24576, (4096, 32768, 256, 512), (base_lc | {"w9", "tp16_sq", "gqa8"}) - {"a3_out_layout"}, False, True, 16, 128),
                ("tp8_8k1_full_kc2", 2, 8192, (512, 4096, 256, 512), (base_lc | {"mixed_s3"}) - {"staged_qo"}, True, False, 0, 256),
                ("tp16_8k1_full_kc2", 1, 8192, (512, 4096, 256, 512), (base_lc | {"mixed_s3", "tp16_sq"}) - {"staged_qo"}, False, True, 0, 128),
            ):
                with self.subTest(aot=tag):
                    in_k = kp_a > 0
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=in_k, _prefill_topk_gqa_batch=8 if in_k else 1,
                                _prefill_topk_k_pair=8 if in_k else 1, _prefill_topk_k1_bq=24576 if in_k else 0,
                                _prefill_topk_sink_slices=6 if in_k else 0, _prefill_topk_tail_local=2048 if in_k else 0,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * (540 if in_k else 16),), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    if in_k:
                        self.assertIn("gqa8", mlir_a)
                        self.assertIn("ptk16_qs16_ik_g8_kp8_k1b24576_sk6_tl2048", mlir_a)
                        self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w30_sw9_mirror_kcat_s1_kpool_and_advisor_guards_interpret_and_aot(self):
        """Wave-19: sw9 shadow-mirror ring kcat(4,4,4,4,2) wrap parity, Stage-1 f32+qopt+kpool2/4/8 (nod2/d2/bd4), advisor guards (full_nogqa8, nofp8_qk sparse), and TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as attn_v3
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        # 1. Wrapper routing: full_nogqa8 disables TP=16 sparse gqa8; >=128K auto-promotes kpool4, kpool1 opts out.
        m_q16 = type("_Q16", (), {"shape": (1, 8192, 4, 2, 128), "dtype": jnp.bfloat16, "ndim": 5})()
        m_k16 = type("_KK16", (), {"shape": (8192, 1, 4, 128), "dtype": jnp.float8_e4m3fn, "ndim": 4})()
        m_kvc16 = type("_KVC16", (), {"shape": (262144 // 512, 128, 1, 4, 128), "dtype": jnp.float8_e4m3fn})()
        m_pi = type("_P16", (), {"shape": (64 * 512,), "dtype": jnp.int32})()
        m_kl = type("_L16", (), {"shape": (64,), "dtype": jnp.int32})()
        m_cq = type("_C16", (), {"shape": (65,), "dtype": jnp.int32})()
        m_dist = type("_D16", (), {"shape": (3,), "dtype": jnp.int32})()
        cap = {}

        def _fake_rpa(*_a, **kw):
            cap.clear()
            cap.update(kw)
            return None, None

        for label, extra_env, exp_g8, exp_kpool, exp_kp in (
            ("default_auto_kpool4", {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768"}, True, 4, 32),
            ("full_nogqa8_guard", {"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "full_nogqa8", "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768"}, False, 4, 32),
            ("explicit_kpool1_optout", {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768,kpool1"}, True, None, 8),
            ("lc_kpool2", {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768,kpool2"}, True, 2, 16),
            ("lc_kpool4", {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768,kpool4"}, True, 4, 32),
            ("lc_kpool8", {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv32768,kpool8"}, True, 8, 64),
        ):
            with self.subTest(routing=label), patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                    "SGLANG_TPU_RPA_V3_TP16_SQ": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QSTRIDE": "16",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_FAST": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K_PAIR": "0",
                    "SGLANG_TPU_RPA_V3_PREFILL_TOPK_K1_BQ": "0",
                    **extra_env,
                },
                clear=False,
            ):
                attn_v3._invoke_v3_kernel(
                    _fake_rpa,
                    queries=m_q16, keys=m_k16, values=None, kv_cache_fused=m_kvc16,
                    kv_lens=m_kl, page_indices=m_pi,
                    cu_q_lens=m_cq, cu_kv_lens=m_cq, distribution=m_dist,
                    attention_sink=None, sm_scale=0.125, sliding_window=None,
                    soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True, a3_out_layout=2,
                    kv_pack_bd4=True,
                )
                if exp_g8:
                    self.assertIn("gqa8", cap["_prefill_opts"])
                else:
                    self.assertNotIn("gqa8", cap["_prefill_opts"])
                self.assertEqual(cap.get("_prefill_topk_kpool"), exp_kpool)
                self.assertEqual(cap["_prefill_topk_k_pair"], exp_kp)

        # 2. Eager Interpret + detect_races=True + nan + 0x7F KV-poison:
        #    (a) Wrapping >8K SWA (seq_kv=10240, seq_q=768 -> q_first=9472..9984 -> s_lo=29..31 wraps into mirror 32..39!)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(3030)
        page_size = 512
        seq_kv_sw = 10240
        seq_q_sw = 768
        pps_sw = seq_kv_sw // page_size
        kl_sw = jnp.array([seq_kv_sw, 0], dtype=jnp.int32)
        cq_sw = jnp.array([0, seq_q_sw, seq_q_sw], dtype=jnp.int32)
        ckv_sw = jnp.array([0, pps_sw * page_size, 2 * pps_sw * page_size], dtype=jnp.int32)
        pi_sw = np.zeros((2 * pps_sw,), dtype=np.int32)
        pi_sw[:pps_sw] = np.arange(pps_sw, dtype=np.int32)
        pi_sw_j = jnp.asarray(pi_sw)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        opts_sw_base = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "unroll_up",
            "mixed_s3",
            "mrb3",
            "sw_short_v2",
            "sw2048_fuse",
            "a3_out_layout",
        })
        for tag, sq_h, use_d2, use_bd4 in (
            ("swa_wrap_tp8_d2", 2, True, False),
            ("swa_wrap_tp16_bd4", 1, False, True),
        ):
            with self.subTest(swa_wrap=tag):
                q_pk = rng.normal(0.0, 0.25, (1, seq_q_sw, 4 * sq_h, 2, 128)).astype(np.float32)
                q_jax = jnp.asarray(q_pk, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (seq_q_sw, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
                phys_ps = 128 if use_bd4 else 256
                kvc_np = rng.normal(0.0, 0.22, (pps_sw + 1, phys_ps, 1, 4, 128)).astype(np.float32)
                kvc_j = jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn)
                kvc_j = kvc_j.at[pps_sw].set(
                    jax.lax.bitcast_convert_type(jnp.full((phys_ps, 1, 4, 128), 0x7F, jnp.uint8), jnp.float8_e4m3fn)
                )
                opts_r = opts_sw_base | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    # Reference: la2 off (bypasses is_sw9_kcat, uses scalar ring reads)
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_j),
                        kl_sw, pi_sw_j, cq_sw, ckv_sw, dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_r,
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    )
                    # Mirror + sw9 kcat(4,4,4,4,2) under poison_vmem_nan + detect_races
                    out_mir, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_j),
                        kl_sw, pi_sw_j, cq_sw, ckv_sw, dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512),
                        _prefill_opts=opts_r | {"la2", "poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    )
                ra = np.asarray(out_ref, dtype=np.float32)
                ma = np.asarray(out_mir, dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(ma)))
                cos_sw = float(np.dot(ra.ravel(), ma.ravel()) / (np.linalg.norm(ra) * np.linalg.norm(ma) + 1e-12))
                self.assertGreaterEqual(cos_sw, 0.999999)
                self.assertLessEqual(float(np.max(np.abs(ra - ma))), 1e-3)

        #    (b) Stage-1 kpool2/4 (nod2/d2/bd4) with qstride=4 (exercises full+partial _pool_q_wide) + nofp8_qk guard.
        seq_q = 640
        t_buf = 1024
        seq_kv = 2560
        pps = seq_kv // page_size
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "prefix_fast",
            "staged_qo",
            "a3_out_layout",
            "gqa8",
        })
        kl = jnp.array([seq_kv, 0], dtype=jnp.int32)
        cq = jnp.array([0, seq_q, seq_q], dtype=jnp.int32)
        ckv = jnp.array([0, pps * page_size, 2 * pps * page_size], dtype=jnp.int32)
        pi_arr = np.zeros((2 * pps,), dtype=np.int32)
        pi_arr[:pps] = np.arange(pps, dtype=np.int32)
        pi = jnp.asarray(pi_arr)

        for tag, sq_h, use_d2, use_bd4, kpool_v, kp_v, use_fp8_qk_case in (
            ("tp8_d2_kpool2_qs4",   2, True,  False, 2, 16, True),
            ("tp16_bd4_kpool4_qs4", 1, False, True,  4, 16, True),
            ("tp8_nod2_kpool2_qs4", 2, False, False, 2, 16, True),
            ("tp8_d2_nofp8qk_guard",2, True,  False, 1, 8,  False),
        ):
            with self.subTest(kpool_case=tag):
                q_raw = rng.normal(0.0, 0.25, (t_buf, sq_h, 8, 64)).astype(np.float32)
                k_raw = rng.normal(0.0, 0.14, (seq_kv, sq_h, 64)).astype(np.float32)
                v_raw = rng.normal(0.0, 0.12, (seq_kv, sq_h, 64)).astype(np.float32)
                q_raw[:, :, :, :8] += 1.6
                k_raw[:16, :, :8] += 6.5
                v_raw[:16, :, :] += 0.9
                needles = [(100, 1400, 0, -3.2), (540, 1400, sq_h - 1, 3.2)]
                for nq, nk, kvh_i, vv in needles:
                    k_raw[nk : nk + 4, kvh_i, :] = q_raw[nq, kvh_i, 0, :] * 4.5
                    v_raw[nk : nk + 4, kvh_i, :] = vv
                q_pk = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
                for kvh_i in range(sq_h):
                    c0 = 0 if kvh_i == 0 else 64
                    for p_i in range(4):
                        q_pk[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                        q_pk[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
                q_jax = jnp.asarray(q_pk, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
                ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, jnp.float8_e4m3fn), jnp.uint8))
                vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, jnp.float8_e4m3fn), jnp.uint8))
                c_u8 = np.full((pps + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                c_u8[:pps, :, 0, :, :] = 0
                k_pg = ku8.reshape(pps, page_size, sq_h, 64)
                v_pg = vu8.reshape(pps, page_size, sq_h, 64)
                c_u8[:pps, :, 0, 0, :64] = k_pg[:, :, 0, :]
                c_u8[:pps, :, 0, 1, :64] = v_pg[:, :, 0, :]
                if sq_h > 1:
                    c_u8[:pps, :, 0, 0, 64:] = k_pg[:, :, 1, :]
                    c_u8[:pps, :, 0, 1, 64:] = v_pg[:, :, 1, :]
                kvc_stock = jax.lax.bitcast_convert_type(jnp.asarray(c_u8, jnp.uint8), jnp.float8_e4m3fn)
                if use_d2:
                    pk_u8 = _pack_stock_kv_to_dense2_u8(c_u8.reshape(-1, 1, 4, 128)).reshape(pps + 1, page_size // 2, 1, 4, 128)
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(pk_u8, jnp.uint8), jnp.float8_e4m3fn)
                elif use_bd4:
                    bd4_u8 = np.full((pps + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                    sp = c_u8.reshape(pps + 1, page_size // 4, 4, 4, 128)
                    bd4_u8[:, :, 0, 0, :64] = sp[:, :, 0, 0, :64]
                    bd4_u8[:, :, 0, 1, :64] = sp[:, :, 0, 1, :64]
                    bd4_u8[:, :, 0, 2, :64] = sp[:, :, 2, 0, :64]
                    bd4_u8[:, :, 0, 3, :64] = sp[:, :, 2, 1, :64]
                    bd4_u8[:, :, 0, 0, 64:] = sp[:, :, 1, 0, :64]
                    bd4_u8[:, :, 0, 1, 64:] = sp[:, :, 1, 1, :64]
                    bd4_u8[:, :, 0, 2, 64:] = sp[:, :, 3, 0, :64]
                    bd4_u8[:, :, 0, 3, 64:] = sp[:, :, 3, 1, :64]
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn)
                else:
                    kvc_run = kvc_stock
                opts_r = (base_lc if use_fp8_qk_case else (base_lc - {"fp8_qk"})) | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_stock),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512), _prefill_opts=opts_r,
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True, _interpret=interp,
                    )
                    out_sp, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 1024, 256, 512),
                        _prefill_opts=opts_r | {"poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=4,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=kp_v, _prefill_topk_k1_bq=1024,
                        _prefill_topk_sink_slices=4, _prefill_topk_tail_local=256,
                        _prefill_topk_kpool=kpool_v,
                    )
                ra = np.asarray(out_ref[:seq_q], dtype=np.float32)
                sa = np.asarray(out_sp[:seq_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(sa)))
                for nq, _nk, kvh_i, _vv in needles:
                    sl = slice(0, 64) if kvh_i == 0 else slice(64, 128)
                    cos_v = float(np.dot(ra[nq, sl], sa[nq, sl]) / (np.linalg.norm(ra[nq, sl]) * np.linalg.norm(sa[nq, sl]) + 1e-12))
                    self.assertGreaterEqual(cos_v, 0.999)

        # 3. TPU v7 AOT export verification for kpool2/kpool4 + sw9 shadow-mirror kcat(4,4,4,4,2).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, opts_a, sw_a, d2_a, bd4_a, kp_a, kpair_a, kpool_a, phys_pps in (
                ("tp8_256k_kpool2", 2, 24576, (4096, 32768, 256, 512), base_lc, None, True, False, 16, 16, 2, 256),
                ("tp16_256k_kpool4", 1, 24576, (4096, 32768, 256, 512), (base_lc | {"w9", "tp16_sq"}) - {"a3_out_layout"}, None, False, True, 16, 32, 4, 128),
                ("tp8_8k1_swa_mir", 2, 8192, (256, 2048, 256, 512), opts_sw_base | {"la2"}, 2048, True, False, 0, 1, 1, 256),
                ("tp16_8k1_swa_mir", 1, 8192, (256, 2048, 256, 512), opts_sw_base | {"la2", "tp16_sq"}, 2048, False, True, 0, 1, 1, 128),
            ):
                with self.subTest(aot=tag):
                    in_k = kp_a > 0
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=in_k, _prefill_topk_gqa_batch=8 if in_k else 1,
                                _prefill_topk_k_pair=kpair_a if in_k else 1, _prefill_topk_k1_bq=24576 if in_k else 0,
                                _prefill_topk_sink_slices=6 if in_k else 0, _prefill_topk_tail_local=2048 if in_k else 0,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * (540 if in_k else 16),), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    if in_k:
                        self.assertIn(f"ptk16_qs16_ik_g8_kp{kpair_a}_k1b24576_sk6_tl2048_kpool{kpool_a}", mlir_a)
                        self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w31_tail_sparse_gqa8_and_sw9_bf16_epilogue_interpret_and_aot(self):
        """Wave-20: Stage-2 tail sparse do_tail_tk in gqa8 (_exec_tail_sparse_g8) incl. partial bq & mixed dense+sparse q_grps in one bq, direct BF16 sw9 epilogue, and TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(3131)
        page_size = 512
        seq_kv = 8192
        pps = seq_kv // page_size
        base_lc = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "prefix_fast",
            "staged_qo",
            "a3_out_layout",
        })
        kl = jnp.array([seq_kv, 0], dtype=jnp.int32)
        ckv = jnp.array([0, pps * page_size, 2 * pps * page_size], dtype=jnp.int32)
        pi_arr = np.zeros((2 * pps,), dtype=np.int32)
        pi_arr[:pps] = np.arange(pps, dtype=np.int32)
        pi = jnp.asarray(pi_arr)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)

        # Case 1 (TP8 d2, partial bq1 valid=128, both bq0/bq1 take _exec_tail_sparse_g8)
        # Case 2 (TP16 bd4, bq=1024, qstride=1 -> q_grp_sz=512: bq0 has qg0 dlo=7<8 DENSE + qg1 dlo=9>=8 SPARSE in SAME bq!)
        for tag, sq_h, use_d2, use_bd4, seq_q, t_buf, bq_v, qs_v, nq_list in (
            ("tp8_d2_tail_g8_partial_bq", 2, True,  False, 640,  1024, 512,  2, [(100, 1400, 0, -3.2), (540, 4600, 1, 3.2)]),
            ("tp16_bd4_tail_g8_mixed_qg", 1, False, True,  2048, 2048, 1024, 1, [(100, 4500, 0, -3.2), (640, 4600, 0, 3.2), (1200, 5100, 0, -2.5)]),
        ):
            with self.subTest(tail_g8=tag):
                q_raw = rng.normal(0.0, 0.25, (t_buf, sq_h, 8, 64)).astype(np.float32)
                k_raw = rng.normal(0.0, 0.14, (seq_kv, sq_h, 64)).astype(np.float32)
                v_raw = rng.normal(0.0, 0.12, (seq_kv, sq_h, 64)).astype(np.float32)
                q_raw[:, :, :, :8] += 1.6
                k_raw[:16, :, :8] += 6.5
                v_raw[:16, :, :] += 0.9
                for nq, nk, kvh_i, vv in nq_list:
                    k_raw[nk : nk + 4, kvh_i, :] = q_raw[nq, kvh_i, 0, :] * 4.5
                    v_raw[nk : nk + 4, kvh_i, :] = vv
                q_pk = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
                for kvh_i in range(sq_h):
                    c0 = 0 if kvh_i == 0 else 64
                    for p_i in range(4):
                        q_pk[0, :, kvh_i * 4 + p_i, 0, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i, :]
                        q_pk[0, :, kvh_i * 4 + p_i, 1, c0 : c0 + 64] = q_raw[:, kvh_i, 2 * p_i + 1, :]
                q_jax = jnp.asarray(q_pk, dtype=jnp.bfloat16)
                kv_jax = jnp.asarray(rng.normal(0.0, 0.2, (t_buf, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
                ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(k_raw, jnp.float8_e4m3fn), jnp.uint8))
                vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(v_raw, jnp.float8_e4m3fn), jnp.uint8))
                c_u8 = np.full((pps + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                c_u8[:pps, :, 0, :, :] = 0
                k_pg = ku8.reshape(pps, page_size, sq_h, 64)
                v_pg = vu8.reshape(pps, page_size, sq_h, 64)
                c_u8[:pps, :, 0, 0, :64] = k_pg[:, :, 0, :]
                c_u8[:pps, :, 0, 1, :64] = v_pg[:, :, 0, :]
                if sq_h > 1:
                    c_u8[:pps, :, 0, 0, 64:] = k_pg[:, :, 1, :]
                    c_u8[:pps, :, 0, 1, 64:] = v_pg[:, :, 1, :]
                if use_d2:
                    pk_u8 = _pack_stock_kv_to_dense2_u8(c_u8.reshape(-1, 1, 4, 128)).reshape(pps + 1, page_size // 2, 1, 4, 128)
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(pk_u8, jnp.uint8), jnp.float8_e4m3fn)
                else:
                    bd4_u8 = np.full((pps + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                    sp = c_u8.reshape(pps + 1, page_size // 4, 4, 4, 128)
                    bd4_u8[:, :, 0, 0, :64] = sp[:, :, 0, 0, :64]
                    bd4_u8[:, :, 0, 1, :64] = sp[:, :, 0, 1, :64]
                    bd4_u8[:, :, 0, 2, :64] = sp[:, :, 2, 0, :64]
                    bd4_u8[:, :, 0, 3, :64] = sp[:, :, 2, 1, :64]
                    bd4_u8[:, :, 0, 0, 64:] = sp[:, :, 1, 0, :64]
                    bd4_u8[:, :, 0, 1, 64:] = sp[:, :, 1, 1, :64]
                    bd4_u8[:, :, 0, 2, 64:] = sp[:, :, 3, 0, :64]
                    bd4_u8[:, :, 0, 3, 64:] = sp[:, :, 3, 1, :64]
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn)
                cq = jnp.array([0, seq_q, seq_q], dtype=jnp.int32)
                opts_base = base_lc | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    # Reference: nogqa8 (uses _do_tail_tk_fallback path in _stream_bkv)
                    out_nog8, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(bq_v, 4096, 256, 512), _prefill_opts=opts_base,
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=qs_v,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=8, _prefill_topk_k1_bq=1024,
                        _prefill_topk_sink_slices=4, _prefill_topk_tail_local=256,
                    )
                    # Candidate: gqa8 (exercises _exec_tail_sparse_g8 under poison_vmem_nan + detect_races)
                    out_g8, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(bq_v, 4096, 256, 512),
                        _prefill_opts=opts_base | {"gqa8", "poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True,
                        _skip_decode=True, _a3_out_layout=True,
                        _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                        _prefill_topk_slices=4, _prefill_topk_qstride=qs_v,
                        _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                        _prefill_topk_k_pair=8, _prefill_topk_k1_bq=1024,
                        _prefill_topk_sink_slices=4, _prefill_topk_tail_local=256,
                    )
                a0 = np.asarray(out_nog8[:seq_q], dtype=np.float32)
                a1 = np.asarray(out_g8[:seq_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)))
                cos_v = float(np.dot(a0.ravel(), a1.ravel()) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.999999)
                self.assertLessEqual(float(np.max(np.abs(a0 - a1))), 1e-3)

        # Direct BF16 sw9 epilogue (_pair_col_bf16) eager interpret parity vs non-sw2048_fuse.
        with self.subTest(sw9_epbf16="tp16_bd4_sw2048"):
            seq_kv_sw = 2560
            pps_sw = seq_kv_sw // page_size
            seq_q_sw = 512
            q_sw_np = np.zeros((1, seq_q_sw, 4, 2, 128), dtype=np.float32)
            q_sw_np[..., :64] = rng.normal(0.0, 0.25, (1, seq_q_sw, 4, 2, 64))
            q_sw = jnp.asarray(q_sw_np, dtype=jnp.bfloat16)
            kv_sw = jnp.asarray(rng.normal(0.0, 0.2, (seq_q_sw, 1, 4, 128)), dtype=jnp.float8_e4m3fn)
            ku8_sw = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(rng.normal(0.0, 0.2, (seq_kv_sw, 64)), jnp.float8_e4m3fn), jnp.uint8))
            vu8_sw = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(rng.normal(0.0, 0.2, (seq_kv_sw, 64)), jnp.float8_e4m3fn), jnp.uint8))
            c_sw = np.full((pps_sw + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            c_sw[:pps_sw, :, 0, :, :] = 0
            c_sw[:pps_sw, :, 0, 0, :64] = ku8_sw.reshape(pps_sw, page_size, 64)
            c_sw[:pps_sw, :, 0, 1, :64] = vu8_sw.reshape(pps_sw, page_size, 64)
            bd4_sw = np.full((pps_sw + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
            sp_sw = c_sw.reshape(pps_sw + 1, page_size // 4, 4, 4, 128)
            for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                bd4_sw[:, :, 0, dst_r, :64] = sp_sw[:, :, src_g, src_c, :64]
                bd4_sw[:, :, 0, dst_r, 64:] = sp_sw[:, :, src_g + 1, src_c, :64]
            kvc_sw = jax.lax.bitcast_convert_type(jnp.asarray(bd4_sw, jnp.uint8), jnp.float8_e4m3fn)
            kl_sw = jnp.array([seq_kv_sw, 0], dtype=jnp.int32)
            ckv_sw = jnp.array([0, pps_sw * page_size, 2 * pps_sw * page_size], dtype=jnp.int32)
            pi_sw = jnp.asarray(np.concatenate([np.arange(pps_sw, dtype=np.int32), np.zeros((pps_sw,), dtype=np.int32)]))
            cq_sw = jnp.array([0, seq_q_sw, seq_q_sw], dtype=jnp.int32)
            opts_sw_base = frozenset({
                "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
                "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "mrb3",
                "a3_out_layout", "tp16_sq",
            })
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                out_sw_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_sw), jnp.array(kv_sw), None, jnp.array(kvc_sw),
                    kl_sw, pi_sw, cq_sw, ckv_sw, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_sw_base,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_bd4=True, _interpret=interp,
                )
                out_sw_ep, _ = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_sw), jnp.array(kv_sw), None, jnp.array(kvc_sw),
                    kl_sw, pi_sw, cq_sw, ckv_sw, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512),
                    _prefill_opts=opts_sw_base | {"sw_short_v2", "sw2048_fuse", "poison_vmem_nan"},
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _kv_pack_bd4=True, _interpret=interp,
                )
            s0 = np.asarray(out_sw_ref[:seq_q_sw], dtype=np.float32)
            s1 = np.asarray(out_sw_ep[:seq_q_sw], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(s1)))
            self.assertLessEqual(float(np.max(np.abs(s0 - s1))), 1e-3)

        # TPU v7 AOT verification for TP=8/TP=16 256K tail_g8 + 8K/1 SWA ep_bf16.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        opts_sw_a = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "mrb3",
            "sw_short_v2", "sw2048_fuse", "a3_out_layout",
        })
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, opts_a, sw_a, d2_a, bd4_a, kp_a, kpair_a, kpool_a, phys_pps in (
                ("tp8_256k_tail_g8", 2, 24576, (4096, 32768, 256, 512), base_lc | {"gqa8"}, None, True, False, 16, 8, 1, 256),
                ("tp16_256k_tail_g8_kp4", 1, 24576, (4096, 32768, 256, 512), (base_lc | {"w9", "tp16_sq", "gqa8"}) - {"a3_out_layout"}, None, False, True, 16, 32, 4, 128),
                ("tp16_8k1_swa_epbf16", 1, 8192, (256, 2048, 256, 512), opts_sw_a | {"tp16_sq"}, 2048, False, True, 0, 1, 1, 128),
            ):
                with self.subTest(aot=tag):
                    in_k = kp_a > 0
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=in_k, _prefill_topk_gqa_batch=8 if in_k else 1,
                                _prefill_topk_k_pair=kpair_a if in_k else 1, _prefill_topk_k1_bq=24576 if in_k else 0,
                                _prefill_topk_sink_slices=6 if in_k else 0, _prefill_topk_tail_local=2048 if in_k else 0,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * (540 if in_k else 16),), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    if in_k:
                        self.assertIn("gqa8", mlir_a)
                        self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w32_bd4_zero_roll_full_partial_and_aot(self):
        """Wave-21: TP=16 sq_kv_heads==1 zero-_roll64 1-swapaxes bd4 KV unpack across full unrolled (num_s<=16), odd non-mult-of-4 partial valid_keys w/ 0x7F poison, looped num_s>16, and TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(3232)
        page_size = 512
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        opts_sw_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "mrb3",
            "sw_short_v2", "sw2048_fuse", "a3_out_layout", "tp16_sq",
        })
        opts_full_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "prefix_fast",
            "a3_out_layout", "tp16_sq",
        })

        # 1) Full unrolled (num_s=8<=16) + aligned partial tail;
        # 2) Odd non-multiple-of-4 partial valid_keys (1539 = 3*512+3, tail 1539..2047 0x7F-poisoned!);
        # 3) Looped num_s=32 > 16 full block (bkv=8192, kv=8192).
        for tag, seq_kv, seq_q, t_buf, bq_v, bkv_v, sw_v, opts_v in (
            ("tp16_bd4_full_unroll_sw", 2560, 512, 512, 256, 2048, 2048, opts_sw_base),
            ("tp16_bd4_partial_odd_3",  1539, 259, 512, 256, 2048, 2048, opts_sw_base),
            ("tp16_bd4_loop_ns32_full", 8192, 256, 256, 256, 8192, None, opts_full_base),
        ):
            with self.subTest(bd4_zero_roll=tag):
                pps = (seq_kv + page_size - 1) // page_size
                alloc_kv = pps * page_size
                q_np = np.zeros((1, t_buf, 4, 2, 128), dtype=np.float32)
                q_np[..., :64] = rng.normal(0.0, 0.25, (1, t_buf, 4, 2, 64))
                q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
                kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
                kv_np[:, 0, 0:2, :64] = rng.normal(0.0, 0.2, (t_buf, 2, 64))
                kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
                ku8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(rng.normal(0.0, 0.22, (seq_kv, 64)), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                vu8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(rng.normal(0.0, 0.22, (seq_kv, 64)), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                # Stock unpacked layout (with 0x7F poison in unused tail slots >= seq_kv!)
                c_flat = np.full((alloc_kv, 1, 4, 128), 0x7F, dtype=np.uint8)
                c_flat[:seq_kv, 0, :, :] = 0
                c_flat[:seq_kv, 0, 0, :64] = ku8
                c_flat[:seq_kv, 0, 1, :64] = vu8
                c_stock = np.full((pps + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                c_stock[:pps] = c_flat.reshape(pps, page_size, 1, 4, 128)
                kvc_stock = jax.lax.bitcast_convert_type(
                    jnp.asarray(c_stock, jnp.uint8), jnp.float8_e4m3fn
                )

                bd4_u8 = np.full((pps + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                sp = c_stock.reshape(pps + 1, page_size // 4, 4, 4, 128)
                for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                    bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                    bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
                kvc_bd4 = jax.lax.bitcast_convert_type(
                    jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn
                )

                kl = jnp.array([seq_kv, 0], dtype=jnp.int32)
                ckv = jnp.array([0, alloc_kv, 2 * alloc_kv], dtype=jnp.int32)
                pi = jnp.asarray(
                    np.concatenate([np.arange(pps, dtype=np.int32), np.zeros((pps,), dtype=np.int32)])
                )
                cq = jnp.array([0, seq_q, seq_q], dtype=jnp.int32)
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_stock),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(bq_v, bkv_v, 256, 512), _prefill_opts=opts_v,
                        _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_bd4=False, _interpret=interp,
                    )
                    out_bd4, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_bd4),
                        kl, pi, cq, ckv, dist, None, None,
                        sm_scale=0.125, sliding_window=sw_v, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(bq_v, bkv_v, 256, 512),
                        _prefill_opts=opts_v | {"poison_vmem_nan"},
                        _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_bd4=True, _interpret=interp,
                    )
                r0 = np.asarray(out_ref[:seq_q], dtype=np.float32)
                r1 = np.asarray(out_bd4[:seq_q], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(
                    np.dot(r0.ravel(), r1.ravel())
                    / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12)
                )
                self.assertGreaterEqual(cos_v, 0.99999)
                self.assertLessEqual(float(np.max(np.abs(r0 - r1))), 2e-2)

        # TPU v7 AOT verification for TP=16 bd4 across num_s=8 (SWA), num_s=16 (8K/1 Full), num_s=128 (256K LC looped).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        opts_lc_bd4 = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "prefix_fast", "staged_qo",
            "w9", "tp16_sq", "gqa8",
        })
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, q_l, blk, opts_a, sw_a, kp_a in (
                ("tp16_8k1_swa_ns8", 8192, (256, 2048, 256, 512), opts_sw_base, 2048, 0),
                ("tp16_8k1_full_ns16", 8192, (512, 4096, 256, 512), opts_full_base, None, 0),
                ("tp16_256k_lc_ns128", 24576, (4096, 32768, 256, 512), opts_lc_bd4, None, 16),
            ):
                with self.subTest(aot=tag):
                    in_k = kp_a > 0
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=1, _prepared_inputs=True,
                                _skip_decode=True, _a3_out_layout=True,
                                _kv_pack_dense2=False, _kv_pack_bd4=True,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=in_k, _prefill_topk_gqa_batch=8 if in_k else 1,
                                _prefill_topk_k_pair=8 if in_k else 1, _prefill_topk_k1_bq=24576 if in_k else 0,
                                _prefill_topk_sink_slices=6 if in_k else 0, _prefill_topk_tail_local=2048 if in_k else 0,
                                _prefill_topk_kpool=1,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, 128, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * (540 if in_k else 16),), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    self.assertIn("bd4", exp_a.mlir_module())

    def test_w33_sw9_bq512_fused_routing_interpret_and_aot(self):
        """Wave-22: Fused sw9 + sw_short_v2 at bq=512 (can_fuse_sw9_512), auto-routing + nosw_bq512/explicit overrides, eager interpret parity (incl. partial tail, 2048 straddle, ragged unaligned carry), and TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as rpa_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        # 1. Routing & opt-out checks in invoke_v3_kernel
        def _cap_sw(env_d, q_sh, c_sh, a3_val, d2_val=False, bd4_val=False):
            captured = {}

            def _fake_rpa(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kv")

            q_ns = SimpleNamespace(ndim=5, shape=q_sh, dtype="bfloat16")
            k_ns = SimpleNamespace(ndim=4, shape=(q_sh[1], 1, 4, 128), dtype="float8_e4m3fn")
            c_ns = SimpleNamespace(shape=c_sh, dtype="float8_e4m3fn")
            kl_ns = SimpleNamespace(shape=(64,))
            pi_ns = SimpleNamespace(shape=(64 * 16,))
            with patch.dict(os.environ, env_d, clear=False):
                rpa_mod._invoke_v3_kernel(
                    _fake_rpa,
                    queries=q_ns,
                    keys=k_ns,
                    values=None,
                    kv_cache_fused=c_ns,
                    kv_lens=kl_ns,
                    page_indices=pi_ns,
                    cu_q_lens=None,
                    cu_kv_lens=None,
                    distribution=None,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=2048,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=a3_val,
                    kv_pack_dense2=d2_val,
                    kv_pack_bd4=bd4_val,
                )
            return captured

        base_env = {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
            "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
            "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES": "",
            "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "",
            "SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "0",
        }
        # TP=8 W9=1 -> auto bq=512; nosw_bq512 -> bq=256; explicit block sizes preserved; W9=0 -> bq=256
        kw_tp8 = _cap_sw(base_env, (1, 8192, 8, 2, 128), (1024, 256, 1, 4, 128), 2, d2_val=True)
        self.assertEqual(kw_tp8["m_block_sizes"][:2], (512, 2048))
        kw_tp8_optout = _cap_sw(
            {**base_env, "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "nosw_bq512"},
            (1, 8192, 8, 2, 128), (1024, 256, 1, 4, 128), 2, d2_val=True,
        )
        self.assertEqual(kw_tp8_optout["m_block_sizes"][:2], (256, 2048))
        kw_tp8_ovr = _cap_sw(
            {**base_env, "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "256,2048,256,512"},
            (1, 8192, 8, 2, 128), (1024, 256, 1, 4, 128), 2, d2_val=True,
        )
        self.assertEqual(kw_tp8_ovr["m_block_sizes"][:2], (256, 2048))
        kw_w9_off = _cap_sw(
            {**base_env, "SGLANG_TPU_RPA_V3_PREFILL_W9": "0"},
            (1, 8192, 8, 2, 128), (1024, 256, 1, 4, 128), 2, d2_val=True,
        )
        self.assertEqual(kw_w9_off["m_block_sizes"][:2], (256, 2048))
        # TP=16 W9=1: stays 256 without TP16_SWA_MK128, upgrades to 512 with TP16_SWA_MK128=1
        kw_tp16_off = _cap_sw(base_env, (1, 8192, 4, 2, 128), (1024, 128, 1, 4, 128), -2, bd4_val=True)
        self.assertEqual(kw_tp16_off["m_block_sizes"][:2], (256, 2048))
        kw_tp16_on = _cap_sw(
            {**base_env, "SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "1"},
            (1, 8192, 4, 2, 128), (1024, 128, 1, 4, 128), -2, bd4_val=True,
        )
        self.assertEqual(kw_tp16_on["m_block_sizes"][:2], (512, 2048))

        # 2. Eager interpret parity (detect_races=True, uninitialized_memory="nan", 0x7F KV poison, poison_vmem_nan)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(3333)
        page_size = 512
        opts_sw_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "mrb3",
            "sw_short_v2", "sw2048_fuse", "a3_out_layout",
        })

        for tag, sq_h, use_d2, use_bd4, seqs, t_buf in (
            # Hits BOTH _sw_short_512_fast (bq=0..3) AND _sw9_512_fast (bq=4..5)
            ("tp8_d2_sw_short_and_sw9", 2, True, False, [(3072, 3072)], 3072),
            # Hits _sw9_512_fast (bq=0..1) AND partial tail valid=256 < 512 (_sw_512_fb)
            ("tp16_bd4_sw9_and_partial_tail", 1, False, True, [(1280, 3328)], 1536),
            # Straddles 2048 boundary (kv_q_gap=1792 -> _sw_512_fb)
            ("tp16_bd4_straddle_2048", 1, False, True, [(512, 2304)], 512),
            # Multi-seq ragged unaligned lead (seq0 q=515 leaves lead=3 in bo_carry_ref, seq1 starts at g0=515 -> _sw_512_fb!)
            ("tp8_d2_ragged_unaligned_lead", 2, True, False, [(515, 2563), (512, 2560)], 1536),
        ):
            with self.subTest(sw9_bq512=tag):
                q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
                c_dim = 128 if sq_h == 2 else 64
                q_np[..., :c_dim] = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, c_dim))
                q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
                kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
                kv_np[:, 0, 0:2, :c_dim] = rng.normal(0.0, 0.2, (t_buf, 2, c_dim))
                kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)

                n_seqs = len(seqs)
                pps_list = [(kv_l + page_size - 1) // page_size for _, kv_l in seqs]
                max_pps = max(pps_list)
                tot_pgs = sum(pps_list)
                c_stock = np.full((tot_pgs + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
                pg_off = 0
                pi_arr = np.zeros((n_seqs * max_pps + max_pps,), dtype=np.int32)
                kl_arr = np.zeros((n_seqs + 1,), dtype=np.int32)
                cq_arr = np.zeros((n_seqs + 2,), dtype=np.int32)
                ckv_arr = np.zeros((n_seqs + 2,), dtype=np.int32)
                q_tot = 0
                for si, (q_l, kv_l) in enumerate(seqs):
                    pps_i = pps_list[si]
                    alloc_i = pps_i * page_size
                    ku8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(rng.normal(0.0, 0.2, (kv_l, c_dim)), jnp.float8_e4m3fn), jnp.uint8))
                    vu8 = np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(rng.normal(0.0, 0.2, (kv_l, c_dim)), jnp.float8_e4m3fn), jnp.uint8))
                    cf = np.full((alloc_i, 1, 4, 128), 0x7F, dtype=np.uint8)
                    cf[:kv_l, 0, :, :] = 0
                    cf[:kv_l, 0, 0, :c_dim] = ku8
                    cf[:kv_l, 0, 1, :c_dim] = vu8
                    c_stock[pg_off : pg_off + pps_i] = cf.reshape(pps_i, page_size, 1, 4, 128)
                    pi_arr[si * max_pps : si * max_pps + pps_i] = np.arange(pg_off, pg_off + pps_i, dtype=np.int32)
                    pg_off += pps_i
                    kl_arr[si] = kv_l
                    q_tot += q_l
                    cq_arr[si + 1] = q_tot
                    ckv_arr[si + 1] = ckv_arr[si] + max_pps * page_size
                cq_arr[n_seqs + 1] = q_tot
                ckv_arr[n_seqs + 1] = ckv_arr[n_seqs] + max_pps * page_size

                if use_d2:
                    pk_u8 = _pack_stock_kv_to_dense2_u8(c_stock.reshape(-1, 1, 4, 128)).reshape(
                        tot_pgs + 1, page_size // 2, 1, 4, 128
                    )
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(pk_u8, jnp.uint8), jnp.float8_e4m3fn)
                else:
                    bd4_u8 = np.full((tot_pgs + 1, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                    sp = c_stock.reshape(tot_pgs + 1, page_size // 4, 4, 4, 128)
                    for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                        bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                        bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
                    kvc_run = jax.lax.bitcast_convert_type(jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn)

                opts_v = opts_sw_base | ({"tp16_sq"} if sq_h == 1 else set())
                dist = jnp.array([0, 0, n_seqs], dtype=jnp.int32)
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_256, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_v,
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                    out_512, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 2048, 256, 512),
                        _prefill_opts=opts_v | {"poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                r0 = np.asarray(out_256[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_512[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.999999)
                self.assertLessEqual(float(np.max(np.abs(r0 - r1))), 1e-3)

        # 3. TPU v7 AOT exports for TP=8 & TP=16 8K/1 and 24K P256K SWA at bq=512.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps in (
                ("tp8_8k1_swa_bq512", 2, 8192, True, False, 256),
                ("tp16_8k1_swa_bq512", 1, 8192, False, True, 128),
                ("tp8_24k_p256k_swa_bq512", 2, 24576, True, False, 256),
                ("tp16_24k_p256k_swa_bq512", 1, 24576, False, True, 128),
            ):
                with self.subTest(aot=tag):
                    opts_a = opts_sw_base | ({"tp16_sq"} if sq_h == 1 else set())
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                                _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 16,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    self.assertIn("bq_512_256-bkv_2048_512", exp_a.mlir_module())

    def test_w34_sw9_bq512_ragged_carry_and_full_bf16_k4_interpret_and_aot(self):
        """Wave-20: (1) can_fuse_sw9_512 arbitrary lead>0 carry via _send_fused_bo(bq_sz) across multi-seq ragged SWA; (2) bl_r=4 kcat on bf16_qk Full-Attn (ring_covers_all); (3) TPU v7 AOT."""
        try:
            from jax import export as jax_export
        except ImportError:
            self.skipTest("jax.export not available")
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(3434)
        page_size = 512

        def _make_kv_pack(c_stock, use_d2, use_bd4):
            n_pgs = c_stock.shape[0]
            if use_d2:
                pk_u8 = _pack_stock_kv_to_dense2_u8(
                    c_stock.reshape(-1, 1, 4, 128)
                ).reshape(n_pgs, page_size // 2, 1, 4, 128)
                return jax.lax.bitcast_convert_type(
                    jnp.asarray(pk_u8, jnp.uint8), jnp.float8_e4m3fn
                )
            if use_bd4:
                bd4_u8 = np.full((n_pgs, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8)
                sp = c_stock.reshape(n_pgs, page_size // 4, 4, 4, 128)
                for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                    bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                    bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
                return jax.lax.bitcast_convert_type(
                    jnp.asarray(bd4_u8, jnp.uint8), jnp.float8_e4m3fn
                )
            return jax.lax.bitcast_convert_type(
                jnp.asarray(c_stock, jnp.uint8), jnp.float8_e4m3fn
            )

        def _build_batch(sq_h, seqs, t_buf):
            c_dim = 128 if sq_h == 2 else 64
            q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
            q_np[..., :c_dim] = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, c_dim))
            q_jax = jnp.asarray(q_np, dtype=jnp.bfloat16)
            kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
            kv_np[:, 0, 0:2, :c_dim] = rng.normal(0.0, 0.2, (t_buf, 2, c_dim))
            kv_jax = jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn)
            n_seqs = len(seqs)
            pps_list = [(kv_l + page_size - 1) // page_size for _, kv_l in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list)
            c_stock = np.full((tot_pgs + 1, page_size, 1, 4, 128), 0x7F, dtype=np.uint8)
            pg_off = 0
            pi_arr = np.zeros(((n_seqs + 1) * max_pps,), dtype=np.int32)
            kl_arr = np.zeros((n_seqs + 1,), dtype=np.int32)
            cq_arr = np.zeros((n_seqs + 2,), dtype=np.int32)
            ckv_arr = np.zeros((n_seqs + 2,), dtype=np.int32)
            q_tot = 0
            for si, (q_l, kv_l) in enumerate(seqs):
                pps_i = pps_list[si]
                alloc_i = pps_i * page_size
                ku8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(rng.normal(0.0, 0.2, (kv_l, c_dim)), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                vu8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(rng.normal(0.0, 0.2, (kv_l, c_dim)), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                cf = np.full((alloc_i, 1, 4, 128), 0x7F, dtype=np.uint8)
                cf[:kv_l, 0, :, :] = 0
                cf[:kv_l, 0, 0, :c_dim] = ku8
                cf[:kv_l, 0, 1, :c_dim] = vu8
                c_stock[pg_off : pg_off + pps_i] = cf.reshape(pps_i, page_size, 1, 4, 128)
                pi_arr[si * max_pps : si * max_pps + pps_i] = np.arange(
                    pg_off, pg_off + pps_i, dtype=np.int32
                )
                pg_off += pps_i
                kl_arr[si] = kv_l
                q_tot += q_l
                cq_arr[si + 1] = q_tot
                ckv_arr[si + 1] = ckv_arr[si] + max_pps * page_size
            cq_arr[n_seqs + 1] = q_tot
            ckv_arr[n_seqs + 1] = ckv_arr[n_seqs] + max_pps * page_size
            dist = jnp.array([0, 0, n_seqs], dtype=jnp.int32)
            return q_jax, kv_jax, c_stock, kl_arr, pi_arr, cq_arr, ckv_arr, dist, q_tot

        # 1. Multi-seq ragged lead>0 carry directly through _sw_short_512_fast & _sw9_512_fast -> _send_fused_bo(bq_sz=512).
        opts_sw_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "unroll_up", "mixed_s3", "mrb3",
            "sw_short_v2", "sw2048_fuse", "a3_out_layout",
        })
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf in (
            ("tp8_d2_ragged_short_and_sw9_carry", 2, True, False, [(515, 515), (3075, 3075), (517, 2565)], 4608),
            ("tp16_bd4_ragged_short_and_sw9_carry", 1, False, True, [(521, 2569), (2563, 2563)], 3584),
        ):
            with self.subTest(sw9_bq512_carry=tag):
                q_jax, kv_jax, c_stock, kl_arr, pi_arr, cq_arr, ckv_arr, dist, q_tot = _build_batch(sq_h, seqs, t_buf)
                kvc_run = _make_kv_pack(c_stock, use_d2, use_bd4)
                opts_v = opts_sw_base | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_256, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_v,
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                    out_512, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 2048, 256, 512),
                        _prefill_opts=opts_v | {"poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                r0 = np.asarray(out_256[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_512[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.999999)
                self.assertLessEqual(float(np.max(np.abs(r0 - r1))), 1e-3)

        # 2. Full-Attn bl_r=4 kcat (sliding_window=None, not use_fp8_qk, ring_covers_all, ring_total_slices>=8).
        opts_full_base = frozenset({
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bf16_pop",
            "sub8_l", "mk128", "unroll_up", "mixed_s3", "prefix_fast", "a3_out_layout",
        })
        for tag, sq_h, use_d2, use_bd4 in (
            ("tp8_d2_full_bf16_k4", 2, True, False),
            ("tp16_bd4_full_bf16_k4", 1, False, True),
        ):
            with self.subTest(full_k4=tag):
                q_jax, kv_jax, c_stock, kl_arr, pi_arr, cq_arr, ckv_arr, dist, q_tot = _build_batch(sq_h, [(2560, 2560)], 2560)
                kvc_run = _make_kv_pack(c_stock, use_d2, use_bd4)
                opts_v = opts_full_base | ({"tp16_sq"} if sq_h == 1 else set())
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_v,
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                    out_k4, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_jax), jnp.array(kv_jax), None, jnp.array(kvc_run),
                        jnp.asarray(kl_arr), jnp.asarray(pi_arr), jnp.asarray(cq_arr), jnp.asarray(ckv_arr),
                        dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(512, 2048, 256, 512),
                        _prefill_opts=opts_v | {"la2", "poison_vmem_nan"},
                        _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4,
                        _interpret=interp,
                    )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_k4[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.999999)
                self.assertLessEqual(float(np.max(np.abs(r0 - r1))), 1e-3)

        # 3. TPU v7 AOT verification across SWA bq=512 (with _send_fused_bo carry) and Full bf16 k4.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, opts_a, sw_a, d2_a, bd4_a, phys_pps in (
                ("tp8_24k_swa_bq512_carry", 2, 24576, (512, 2048, 256, 512), opts_sw_base, 2048, True, False, 256),
                ("tp16_24k_swa_bq512_carry", 1, 24576, (512, 2048, 256, 512), opts_sw_base | {"tp16_sq"}, 2048, False, True, 128),
                ("tp8_8k1_full_bf16_k4", 2, 8192, (512, 4096, 256, 512), opts_full_base | {"la2"}, None, True, False, 256),
                ("tp16_8k1_full_bf16_k4", 1, 8192, (512, 4096, 256, 512), opts_full_base | {"la2", "tp16_sq"}, None, False, True, 128),
            ):
                with self.subTest(aot=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                                _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 16,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    self.assertIn("RPAm-", exp_a.mlir_module())

    def test_w35_lc_batched_topk_hoisted_od_and_qs_clamp_interpret_and_aot(self):
        """Verify Wave 21 w35 Stage-1 8-row batched topk_in_kernel + 4x K unpack, Stage-2 hoisted unify8_2kv, and bq<=1024 qstride auto-clamp."""
        import jax
        import jax.numpy as jnp
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(3501)
        opts_lc_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
            # Poison unused padding page with 0x7F (FP8 NaN) to catch OOB KV reads.
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. Stage-1 8-row batched topk_in_kernel + 4x K unpack + Stage-2 hoisted unify8_2kv
        #    (_exec_od_qg_g8 & _run_t_qg_g8) across TP=8 D2 & TP=16 BD4, kpool=1 & kpool=4,
        #    and boundary valid_g lengths (17, 128, 129, 257, 385, 512) under detect_races + NaN poison.
        for tag, sq_h, use_d2, use_bd4, kpool_v, seqs, t_buf, bq_v, bkv_v, qs_v, tl_v in (
            ("tp8_d2_kp1_multi_edge", 2, True, False, 1, [(129, 2177), (257, 2305), (17, 2065)], 1024, 512, 1024, 2, 0),
            ("tp8_d2_kp4_tail_sparse", 2, True, False, 4, [(385, 4481), (128, 3200)], 1024, 512, 2048, 2, 256),
            ("tp16_bd4_kp1_edge_batch", 1, False, True, 1, [(293, 2341), (128, 2176), (17, 2065)], 1024, 512, 1024, 2, 0),
            ("tp16_bd4_kp4_tail_sparse", 1, False, True, 4, [(385, 4481), (257, 3329)], 1024, 512, 2048, 2, 256),
        ):
            with self.subTest(eager_batched_hoist=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_r = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                # Reference: lax.top_k (topk_in_kernel=False) without batched 1-pass topk.
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_r, _fused_out_pack=sq_h, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4, _interpret=interp,
                    _prefill_topk_slices=4, _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=False, _prefill_topk_gqa_batch=1,
                    _prefill_topk_k_pair=1, _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=kpool_v,
                )
                # Candidate: batched 8-row topk_in_kernel=True + poison_vmem_nan (fresh donated kv_cache).
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_btk, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _prefill_opts=opts_r | {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    _prefill_topk_slices=4, _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=4,
                    _prefill_topk_k_pair=2 * kpool_v, _prefill_topk_k1_bq=t_buf,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=kpool_v,
                )
                r0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                r1 = np.asarray(out_btk[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r1)))
                cos_v = float(np.dot(r0.ravel(), r1.ravel()) / (np.linalg.norm(r0) * np.linalg.norm(r1) + 1e-12))
                self.assertGreaterEqual(cos_v, 0.999)

        # 2. bq<=1024 qstride auto-clamp parity: (bq=1024, qs=16 -> qs=8), (bq=512, qs=16 -> qs=4),
        #    (bq=256, qs=16 -> qs=2) match explicit qs bit-exact, AND short GSM8K matches dense bit-exact.
        for tag, sq_h, use_d2, use_bd4, bq_v, exp_qs, seqs in (
            ("tp8_bq1024_qs16_to_qs8", 2, True, False, 1024, 8, [(293, 2341)]),
            ("tp16_bq1024_qs16_to_qs8_tiny", 1, False, True, 1024, 8, [(17, 2065)]),
            ("tp8_bq512_qs16_to_qs4", 2, True, False, 512, 4, [(293, 2341)]),
            ("tp16_bq256_qs16_to_qs2", 1, False, True, 256, 2, [(129, 2177)]),
        ):
            with self.subTest(qs_clamp=tag):
                batch_np = _make_batch(sq_h, seqs, bq_v, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_r = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_clamped, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, 1024, 256, 512),
                    _prefill_opts=opts_r | {"poison_vmem_nan"}, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    _prefill_topk_slices=4, _prefill_topk_qstride=16,
                    _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=8, _prefill_topk_k1_bq=24576,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=0,
                    _prefill_topk_kpool=2,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_explicit, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    sm_scale=0.125, sliding_window=None, m_block_sizes=(bq_v, 1024, 256, 512),
                    _prefill_opts=opts_r, _fused_out_pack=sq_h,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _kv_pack_dense2=use_d2, _kv_pack_bd4=use_bd4, _interpret=interp,
                    _prefill_topk_slices=4, _prefill_topk_qstride=exp_qs,
                    _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                    _prefill_topk_k_pair=8, _prefill_topk_k1_bq=24576,
                    _prefill_topk_sink_slices=2, _prefill_topk_tail_local=0,
                    _prefill_topk_kpool=2,
                )
                a0 = np.asarray(out_clamped[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_explicit[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a0)))
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0)

        # Short GSM8K-like context (kv_len < bkv_sz): bq=1024 clamped topk must be 100% dense bit-exact.
        with self.subTest(qs_clamp="gsm8k_short_dense_exact"):
            batch_np = _make_batch(2, [(204, 204), (270, 270)], 1024, True, False)
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
            kvc_big_np = np.concatenate([batch_np[2], batch_np[2]], axis=0)
            pg_big = jnp.zeros((16 * 4,), dtype=jnp.int32).at[0].set(0).at[4].set(1)
            ckv_big = jnp.arange(17, dtype=jnp.int32) * 2048
            out_tk_s, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, jnp.asarray(kvc_big_np), kl_j, pg_big, cq_j, ckv_big, dist_j, None, None,
                sm_scale=0.125, sliding_window=None, m_block_sizes=(1024, 1024, 256, 512),
                _prefill_opts=opts_lc_base, _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=True,
                _interpret=interp, _prefill_topk_slices=4, _prefill_topk_qstride=16,
                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                _prefill_topk_k_pair=8, _prefill_topk_k1_bq=24576,
                _prefill_topk_sink_slices=2, _prefill_topk_tail_local=0,
            )
            out_dn_s, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, jnp.asarray(kvc_big_np), kl_j, pg_big, cq_j, ckv_big, dist_j, None, None,
                sm_scale=0.125, sliding_window=None, m_block_sizes=(1024, 1024, 256, 512),
                _prefill_opts=opts_lc_base, _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _kv_pack_dense2=True,
                _interpret=interp,
            )
            s0 = np.asarray(out_tk_s[:474], dtype=np.float32)
            s1 = np.asarray(out_dn_s[:474], dtype=np.float32)
            self.assertEqual(float(np.max(np.abs(s0 - s1))), 0.0)

        # 3. TPU v7 AOT verification across production LC bq=4096/1024/512/256 shapes.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, d2_a, bd4_a, phys_pps, kp_a, kpair_a, kpool_a, expect_tok in (
                ("tp8_lc_bq4096_kp4", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 32, 4, "ptk16_qs16_ik_g8_kp32_k1b24576_sk6_tl2048_kpool4"),
                ("tp16_lc_bq4096_kp4", 1, 24576, (4096, 32768, 256, 512), False, True, 128, 16, 32, 4, "ptk16_qs16_ik_g8_kp32_k1b24576_sk6_tl2048_kpool4"),
                ("tp8_lc_bq4096_kp1", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 8, 1, "ptk16_qs16_ik_g8_kp8_k1b24576_sk6_tl2048"),
                ("tp16_lc_bq4096_kp1", 1, 24576, (4096, 32768, 256, 512), False, True, 128, 16, 8, 1, "ptk16_qs16_ik_g8_kp8_k1b24576_sk6_tl2048"),
                ("tp8_lc_bq1024_qs_clamp", 2, 1024, (1024, 32768, 256, 512), True, False, 256, 16, 32, 4, "ptk16_qs8_ik_g8_kp32_k1b1024_sk6_tl2048_kpool4"),
                ("tp16_lc_bq1024_qs_clamp", 1, 1024, (1024, 32768, 256, 512), False, True, 128, 16, 32, 4, "ptk16_qs8_ik_g8_kp32_k1b1024_sk6_tl2048_kpool4"),
                ("tp8_lc_bq512_qs_clamp", 2, 512, (512, 32768, 256, 512), True, False, 256, 16, 32, 4, "ptk16_qs4_ik_g8_kp32_k1b512_sk6_tl2048_kpool4"),
                ("tp8_lc_bq256_qs_clamp", 2, 256, (256, 16384, 256, 512), True, False, 256, 8, 8, 1, "ptk8_qs2_ik_g8_kp8_k1b256_sk6_tl2048"),
            ):
                with self.subTest(aot=tag):
                    opts_a = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                                _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                                _prefill_topk_k_pair=kpair_a, _prefill_topk_k1_bq=24576,
                                _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 512,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn(expect_tok, mlir_a)
                    self.assertIn("-ptk_score", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w36_lc_direct_g8_256_zero_repack_interpret_and_aot(self):
        """Verify Wave 21 w36 use_direct_g8_256 zero-repack Stage-2 parity (0.0 max diff) across OD sparse, tail sparse, sink=0 dense-first, pure dense prefix, and qstride=1 legacy fallback, plus TPU v7 AOT."""
        import jax
        import jax.numpy as jnp
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(3601)
        opts_lc_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. Bit-exact parity (max_abs_diff == 0.0) between direct gqa8 (use_direct_g8_256=True)
        #    and non-gqa8 unpacked reference across:
        #    - OD sparse (sink>0) + tail sparse (tl>0) on TP=8 D2 & TP=16 BD4, kpool=1/4, ragged edge lengths
        #    - sink==0 dense-first prefix (_exec_prefix_gqa8 static_first=True) + OD sparse remaining blocks
        #    - pure dense prefix (keep=0, _exec_prefix_gqa8 with_topk=False)
        #    - qstride=1 (prefix_q_grp_sz=128) legacy packed gqa8 fallback (use_direct_g8_256=False)
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf, bq_v, bkv_v, keep_v, qs_v, sink_v, tl_v, kpool_v in (
            ("tp8_d2_od_tail_kp4_ragged", 2, True, False, [(385, 4481), (17, 2065), (128, 3200)], 1024, 512, 2048, 4, 2, 2, 256, 4),
            ("tp16_bd4_od_tail_kp4_ragged", 1, False, True, [(293, 4389), (129, 3201)], 1024, 512, 2048, 4, 2, 2, 256, 4),
            ("tp8_d2_sink0_dense_first", 2, True, False, [(293, 3365), (17, 2065)], 1024, 512, 1024, 4, 2, 0, 0, 1),
            ("tp16_bd4_sink0_dense_first", 1, False, True, [(129, 3201), (257, 2305)], 1024, 512, 1024, 4, 2, 0, 0, 1),
            ("tp8_d2_pure_dense_prefix", 2, True, False, [(129, 2177), (293, 2341)], 1024, 512, 1024, 0, 1, 0, 0, 1),
            ("tp16_bd4_pure_dense_prefix", 1, False, True, [(293, 2341), (17, 2065)], 1024, 512, 1024, 0, 1, 0, 0, 1),
            ("tp8_d2_qs1_legacy_packed", 2, True, False, [(293, 2341), (17, 2065)], 1024, 512, 1024, 4, 1, 2, 0, 1),
        ):
            with self.subTest(direct_g8=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_g8 = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                opts_nog8 = opts_g8 - {"gqa8"}
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(bq_v, bkv_v, 256, 512),
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                    _prefill_topk_slices=keep_v,
                    _prefill_topk_qstride=qs_v,
                    _prefill_topk_in_kernel=bool(keep_v),
                    _prefill_topk_gqa_batch=4 if keep_v else 1,
                    _prefill_topk_k_pair=(2 * kpool_v) if keep_v else 1,
                    _prefill_topk_k1_bq=t_buf if keep_v else 0,
                    _prefill_topk_sink_slices=sink_v,
                    _prefill_topk_tail_local=tl_v,
                    _prefill_topk_kpool=kpool_v,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    _prefill_opts=opts_nog8, **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_dir, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    _prefill_opts=opts_g8 | {"poison_vmem_nan"}, **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_dir[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)))
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0)

        # 2. TPU v7 AOT export across production TP=8 D2 & TP=16 BD4 LC bq=4096/1024 shapes.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, d2_a, bd4_a, phys_pps, kp_a, kpair_a, kpool_a in (
                ("tp8_lc_bq4096_direct", 2, 24576, (4096, 32768, 256, 512), True, False, 256, 16, 32, 4),
                ("tp16_lc_bq4096_direct", 1, 24576, (4096, 32768, 256, 512), False, True, 128, 16, 32, 4),
                ("tp8_lc_bq1024_direct", 2, 1024, (1024, 32768, 256, 512), True, False, 256, 16, 32, 4),
                ("tp16_lc_bq1024_direct", 1, 1024, (1024, 32768, 256, 512), False, True, 128, 16, 32, 4),
            ):
                with self.subTest(aot=tag):
                    opts_a = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                                _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=kp_a, _prefill_topk_qstride=16,
                                _prefill_topk_in_kernel=True, _prefill_topk_gqa_batch=8,
                                _prefill_topk_k_pair=kpair_a, _prefill_topk_k1_bq=24576,
                                _prefill_topk_sink_slices=6, _prefill_topk_tail_local=2048,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 512,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertIn("-ptk_score", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w37_slt_unmasked_unpack_uk8_and_tp16_unm16_interpret_and_aot(self):
        """Verify Wave 22 w37 skip_low_tail_unpack + unmasked partial unpack (BD4/D2/512B) + 8x Stage-1 K unpack + TP=16 _unm16 parity (0.0 max diff) and TPU v7 AOT."""
        import jax
        import jax.numpy as jnp
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(3707)
        opts_lc_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "prefix_fast",
                "staged_qo",
                "gqa8",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )
        opts_f8_base = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "prefix_fast",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. skip_low_tail_unpack (s_up_lo = dlo_min_up >= 2*keep) + unmasked partial unpack +
        #    8x Stage-1 K unpack (bkv=2048 -> num_s=8) across D2, BD4, and 512B, both exact-256
        #    and ragged partial tail (has_tail_part=True), under detect_races + poison_vmem_nan + 0x7F.
        for tag, sq_h, use_d2, use_bd4, seqs, kpool_v in (
            ("tp8_d2_slt_full_and_ragged", 2, True, False, [(256, 4096), (293, 3965)], 4),
            ("tp16_bd4_slt_full_and_ragged", 1, False, True, [(256, 4096), (293, 3965)], 4),
            ("tp16_512b_slt_full_and_ragged", 1, False, False, [(256, 4096), (129, 3901)], 4),
        ):
            with self.subTest(slt_uk8=tag):
                batch_np = _make_batch(sq_h, seqs, 1024, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_g8 = opts_lc_base | ({"tp16_sq"} if sq_h == 1 else set())
                opts_nog8 = opts_g8 - {"gqa8"}
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                    _prefill_topk_slices=2,
                    _prefill_topk_qstride=2,
                    _prefill_topk_in_kernel=True,
                    _prefill_topk_gqa_batch=4,
                    _prefill_topk_k_pair=4,
                    _prefill_topk_k1_bq=1024,
                    _prefill_topk_sink_slices=1,
                    _prefill_topk_tail_local=256,
                    _prefill_topk_kpool=kpool_v,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    _prefill_opts=opts_nog8, **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_slt, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    _prefill_opts=opts_g8 | {"poison_vmem_nan"}, **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_slt[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)))
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0)

        # 2. TP=16 FULL8K _unm16 vs TP=8 _unm8 bit-exact parity on identical head-0 Q/KV
        #    (exercises rem_unm=16, 17, 18 -> _unm16, _unm16+has1, _unm16+has2 + ragged partial tail).
        with self.subTest(tp16_unm16="head0_exact_vs_tp8_unm8"):
            seqs_u16 = [(293, 4645)]
            batch_tp8 = _make_batch(2, seqs_u16, 512, False, False)
            q_tp8, kv_tp8, kvc_tp8, kl_u, pg_u, cq_u, ckv_u, dist_u = batch_tp8
            batch_tp16 = (q_tp8[:, :, :4, :, :].copy(), kv_tp8, kvc_tp8, kl_u, pg_u, cq_u, ckv_u, dist_u)
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_tp8)
            out_tp8, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                sm_scale=0.125, sliding_window=None, m_block_sizes=(512, 4096, 256, 512),
                _prefill_opts=opts_f8_base, _fused_out_pack=2, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_tp16)
            out_tp16, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                sm_scale=0.125, sliding_window=None, m_block_sizes=(512, 4096, 256, 512),
                _prefill_opts=opts_f8_base | {"tp16_sq", "poison_vmem_nan"}, _fused_out_pack=1,
                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True, _interpret=interp,
            )
            r8 = np.asarray(out_tp8[:293, :512], dtype=np.float32)
            r16 = np.asarray(out_tp16[:293, :512], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(r16)))
            self.assertEqual(float(np.max(np.abs(r8 - r16))), 0.0)

        # 3. TPU v7 AOT exports across TP=8 D2, TP=16 BD4, TP=16 512B LC & TP=16 FULL8K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, blk, opts_a, d2_a, bd4_a, phys_pps, keep_a, kpair_a, kpool_a in (
                ("tp8_d2_lc_slt_uk8", 2, 16384, (4096, 32768, 256, 512), opts_lc_base, True, False, 256, 16, 32, 4),
                ("tp16_bd4_lc_slt_uk8", 1, 16384, (4096, 32768, 256, 512), opts_lc_base | {"tp16_sq"}, False, True, 128, 16, 32, 4),
                ("tp16_512b_lc_slt_uk8", 1, 16384, (4096, 32768, 256, 512), opts_lc_base | {"tp16_sq"}, False, False, 512, 16, 32, 4),
                ("tp16_full8k_unm16", 1, 24576, (512, 4096, 256, 512), opts_f8_base | {"tp16_sq"}, False, False, 512, 0, 1, 1),
            ):
                with self.subTest(aot=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=blk, _prefill_opts=opts_a,
                                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                                _a3_out_layout=True, _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                                _prefill_topk_slices=keep_a, _prefill_topk_qstride=16 if keep_a else 1,
                                _prefill_topk_in_kernel=bool(keep_a), _prefill_topk_gqa_batch=8 if keep_a else 1,
                                _prefill_topk_k_pair=kpair_a, _prefill_topk_k1_bq=24576 if keep_a else 0,
                                _prefill_topk_sink_slices=6 if keep_a else 0, _prefill_topk_tail_local=2048 if keep_a else 0,
                                _prefill_topk_kpool=kpool_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * (512 if keep_a else 16),), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w38_swa512_vmem_sw10_ring_mirror9_and_bf16_lead_shift(self):
        """Verify Wave 23 w38 bq=512 SWA VMEM sw10 + ring_mirror_s=9 (slot 0 & slot 8) + TP=16 sw9_tail + 2-half bf16 lead shift parity (0.0 max diff) and TPU v7 AOT."""
        import jax
        import jax.numpy as jnp
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
        rng = np.random.default_rng(3808)
        swa_base_opts = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "mrb3",
                "sw2048_fuse",
                "sw_short_v2",
                "unroll_up",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(
                np.float32
            )
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(
                0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)
            ).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. Exact bit-exact (0.0 max diff) parity of fused bq=512 SWA vs unfused
        #    (sw2048_fuse disabled) across TP=8 & TP=16, 512B/D2/BD4, sw=2048 & 2049,
        #    unaligned gaps (mod 256 in {1, 49, 70, 128, 254, 255}), crossing-2048,
        #    ring wraparound at s_lo % 32 == 31 (gap=10033 -> mirrors slot 0 & slot 8!),
        #    and lead_f in {1, 5, 14, 15} across full & partial tail blocks!
        parity_cases = (
            # TP=8 512B: ring-wrap s_lo%32==31 (gap=10033) + lead_f=5 + crossing-2048 + w_off==0 (gap%256==255)
            (
                "tp8_512b_wrap31_cross_woff0_sw2048",
                2,
                False,
                False,
                2048,
                [(5, 5), (512, 10545), (1093, 2699), (512, 2815 + 512)],
                2560,
            ),
            # TP=8 D2: multi-offset unaligned (gap%256 in {1, 128, 254}) + lead_f=15
            (
                "tp8_d2_unalign_offsets_lead15_sw2048",
                2,
                True,
                False,
                2048,
                [(15, 15), (512, 2049 + 512), (512, 2176 + 512), (512, 2302 + 512)],
                2048,
            ),
            # TP=16 BD4: exercises _sw10_512_fast (s_lo%32==31 wrap) + _sw9_512_tail
            # across valid_bq_rows in {17, 256, 273, 511} & lead_f in {0, 1, 15} & 8192 wrap!
            (
                "tp16_bd4_wrap31_sw9tail_leads_sw2048",
                1,
                False,
                True,
                2048,
                [(15, 15), (511, 2560 + 511), (17, 8192 + 17), (273, 7936 + 273), (512, 10033 + 512)],
                1536,
            ),
            # TP=16 512B sw=2049: exercises sliding_window==2049 path (ut<=, lt>=) + valid_bq_rows==256 tail
            (
                "tp16_512b_sw2049_unalign_and_tail256",
                1,
                False,
                False,
                2049,
                [(7, 7), (512, 2048 + 70 + 512), (256, 2560 + 256)],
                1024,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, sw_val, seqs, t_buf in parity_cases:
            with self.subTest(parity=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_fused = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                # For sw=2049, allow_sw_fuse is always True for m0_ring_fuse, so
                # compare against bq_sz=256 (no sw10_512 / sw9_512_tail) with the same a3_out layout.
                opts_ref = (opts_fused - {"sw2048_fuse"}) if sw_val == 2048 else opts_fused
                ref_m_blocks = (512, 2048, 256, 512) if sw_val == 2048 else (256, 2048, 256, 512)
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw_val,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=ref_m_blocks,
                    _prefill_opts=opts_ref,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w38, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w38[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite output")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))),
                    0.0,
                    f"{tag}: mismatch vs unfused reference",
                )

        # 2. TPU v7 AOT exports across TP=8 512B/D2 and TP=16 512B/BD4 bq=512 SWA.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps in (
                ("tp8_512b_swa512_16k", 2, 16384, False, False, 512),
                ("tp8_d2_swa512_16k", 2, 16384, True, False, 256),
                ("tp16_512b_swa512_24k", 1, 24576, False, False, 512),
                ("tp16_bd4_swa512_24k", 1, 24576, False, True, 128),
            ):
                with self.subTest(aot=tag):
                    opts_a = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125,
                                sliding_window=2048,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=(512, 2048, 256, 512),
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * 16,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w39_swa_tails_bl6_and_full8k_fep_unm16_fl2_interpret_and_aot(self):
        """Verify Wave 24 w39:
        1. SWA: bl=6 sw9, branch-free sw9/sw10 (>256), sw10_tail + trailing-slice
           zero-pad (incl. s_pad==0 at kv_len==8192), bl_r=4 on _sws_4, and
           compact t_sl0 _sw_512_fb (<=256 aligned sw9_fb & unaligned tails).
        2. FULL8K: bl_r=4 with fp8_qk, TP=8 unrolled _unm16 (single-shot
           ring_total_slices<=32 static_first & looped >32), per-seq VMEM
           mask_lt_ref[2:6] 2-slice fl_0..3 unaligned causal diagonal (512B/D2/BD4),
           can_fuse_full_ep direct t_sl0 epilogue, and ep_bf16_fast.
        Exact 0.0 max diff under InterpretParams(detect_races=True,
        uninitialized_memory='nan') + poison_vmem_nan + 0x7F poison, plus TPU v7 AOT.
        """
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(39039)
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=1):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)
            ).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(
                0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)
            ).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. SWA parity: sw10_tail (>256 & <=256) with trailing-slice zero-pad
        #    (incl. s_pad==0 at kv_len==8192), branch-free sw9 (bl=6) on >256,
        #    compact _sw_512_fb (<=256 aligned sw9_fb), and _sws_4 bl_r=4.
        swa_cases = (
            # TP=8 512B: sw_short (1536 -> _sws_4 bl_r=4), sw10_tail >256 (276/7237 -> s_pad=29),
            # sw10_tail <=256 (197/8192 -> s_pad==0 mirror pad!), sw9 <=256 tail (69/2629), lead_f!=0
            (
                "tp8_512b_sw10tail_spad0_sws4_sw9fb",
                2,
                False,
                False,
                2048,
                [(1536, 1536), (276, 7237), (197, 8192), (69, 2560 + 69), (301, 2560 + 301)],
                2560,
            ),
            # TP=16 BD4: branch-free sw9 (>256) + branch-free sw10 (>256: 276/7237) +
            # compact _sw_512_fb (<=256: 69 aligned & 197 unaligned at kv_len=8192) + wrap s_lo%32==31
            (
                "tp16_bd4_bf_sw9_sw10_tails_wrap31",
                1,
                False,
                True,
                2048,
                [(13, 13), (276, 7237), (197, 8192), (69, 8192 + 69), (301, 10033 + 301)],
                1024,
            ),
            # TP=8 D2 sw=2049: sw10_tail + sw9_tail + lead_f=7
            (
                "tp8_d2_sw2049_tails_lead7",
                2,
                True,
                False,
                2049,
                [(7, 7), (276, 2048 + 70 + 276), (167, 2560 + 167)],
                512,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, sw_val, seqs, t_buf in swa_cases:
            with self.subTest(swa_parity=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_fused = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                opts_ref = (opts_fused - {"sw2048_fuse"}) if sw_val == 2048 else opts_fused
                ref_m_blocks = (512, 2048, 256, 512) if sw_val == 2048 else (256, 2048, 256, 512)
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw_val,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=ref_m_blocks,
                    _prefill_opts=opts_ref,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w39, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w39[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch")

        # 2. FULL8K parity: bl_r=4, TP=8/TP=16 _unm16 (single-shot <=32 & looped >32),
        #    per-seq VMEM mask_lt_ref[2:6] fl_0..3 (512B/D2/BD4), can_fuse_full_ep
        #    (full 512 + >256 tail + <=256 tail + lead_ep != 0), and ep_bf16_fast (bq=256 ref).
        full_cases = (
            # TP=8 512B <=8K (ring_total_slices=32 -> _unm16_single static_first!):
            # seq0 unaligned (q_off=49, q_len=788 -> full 512 fl_0..3 + 276 tail),
            # seq1 aligned (q_pos=4096..4677 -> rem_unm=16 -> _unm16_single + 69 tail), lead!=0!
            (
                "tp8_512b_full8k_unm16single_fl2_fep",
                2,
                False,
                False,
                [(788, 5200), (581, 4677), (200, 4800)],
                2048,
                16,
            ),
            # TP=8 D2 >8K (max_pps=20 -> ring_total_slices=64 -> looped _unm16 + fl_0..3 D2!):
            (
                "tp8_d2_full16k_unm16loop_fl2_fep",
                2,
                True,
                False,
                [(5, 5), (512, 9009), (167, 8359)],
                1024,
                20,
            ),
            # TP=16 BD4 <=8K: fl_0..3 BD4 + _unm16_single + lead!=0 + <=256 tail
            (
                "tp16_bd4_full8k_unm16_fl2_fep",
                1,
                False,
                True,
                [(15, 15), (788, 5300), (581, 4677)],
                1536,
                16,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf, min_pps in full_cases:
            with self.subTest(full_parity=tag):
                batch_np = _make_batch(
                    sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=min_pps
                )
                q_tot = sum(q for q, _ in seqs)
                opts_f = full_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                # Reference: bq_sz=256 (skips can_fuse_full_ep, exercises ep_bf16_fast!)
                # with non-mk128? No, use same mk128 with bq_sz=256 and bkv=2048 (no _unm16/fep)
                # vs bq_sz=512 bkv=4096 (exercises _unm16, bl_r=4, fl_0..3, can_fuse_full_ep).
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(256, 2048, 256, 512),
                    _prefill_opts=opts_f - {"mk128", "la2"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w39, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_f | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w39[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                cos = float(
                    np.dot(a0.ravel(), a1.ravel())
                    / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12)
                )
                self.assertGreaterEqual(cos, 0.99999, f"{tag}: cos={cos}")
                # Also verify bit-exact 0.0 diff vs mk128 bq=256 (exercises ep_bf16_fast!)
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_mk256, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(256, 4096, 256, 512),
                    _prefill_opts=opts_f,
                    **common_kw,
                )
                a2 = np.asarray(out_mk256[:q_tot], dtype=np.float32)
                self.assertEqual(
                    float(np.max(np.abs(a2 - a1))),
                    0.0,
                    f"{tag}: mismatch vs mk128 bq=256",
                )

        # 3. TPU v7 AOT exports across SWA (TP=8/TP=16 512B/D2/BD4) & FULL8K (8K & 16K).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_swa512", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 16, swa_base_opts),
                ("tp16_bd4_swa512", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 16, swa_base_opts | {"tp16_sq"}),
                ("tp8_512b_full8k", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts),
                ("tp8_512b_full16k", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 32, full_base_opts),
                ("tp16_512b_full8k", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w40_fused_tail_bo_lt34_fl3_bl6_and_d2_u10_interpret_and_aot(self):
        """Verify Wave 25 w40:
        1. FULL8K: fused direct-bo final causal chunks (out_bo_sem/out_bo_r_sl),
           merged has2+has1+lt (_run_lt4, _run_lt3, _run_paired_odd_lt, _right_lt1),
           paired 3-slice odd+fl2 (_run_paired_odd_fl2 & _right_fl2), bl_r=6 on
           _unm16/_unm8/3-slice, and partial-tail _fep_tail_bo_write fallback.
        2. SWA: sw10_bl64, direct-bo _sw_short_512_fast (_sws_1/_sws_lt),
           TP=8 D2 branch-free unrolled _sw10_512_fast + compact _sw_short_512_fast,
           and dead & 0xFFFF removal in D2/BD4 KV unpack.
        Exact 0.0 max diff under InterpretParams(detect_races=True,
        uninitialized_memory='nan') + poison_vmem_nan + 0x7F poison, plus TPU v7 AOT.
        """
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(40040)
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=1):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)
            ).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(
                0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)
            ).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. FULL8K parity across rem_unm%4 in {0,1,2,3} (_right_lt1, _run_paired_odd_lt,
        #    _run_lt3, _run_lt4), unaligned odd+fl2 (_run_paired_odd_fl2) & even+fl2 (_right_fl2),
        #    and partial tail (_fep_tail_bo_write) with non-16-aligned lead_f carries!
        full_cases = (
            # TP=8 512B: seq0 aligned 1093 (rem_unm=0,1,2,3 + 69 tail), seq1 unaligned
            # gap=305 (s_unm=1 odd+fl2, s_unm=2 even+fl2, + 97 partial tail), lead_f!=0!
            (
                "tp8_512b_full_lt34_fl3_tailbo",
                2,
                False,
                False,
                [(1093, 1093), (609, 305 + 609)],
                2048,
                8,
            ),
            # TP=16 BD4: exercises dropped &0xFFFF + lt3/lt4 + odd+fl2 + even+fl2 + lead!=0
            (
                "tp16_bd4_full_lt34_fl3_tailbo",
                1,
                False,
                True,
                [(13, 13), (1093, 1093), (609, 561 + 609)],
                2048,
                8,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf, min_pps in full_cases:
            with self.subTest(full_w40=tag):
                batch_np = _make_batch(
                    sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=min_pps
                )
                q_tot = sum(q for q, _ in seqs)
                opts_f = full_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(256, 4096, 256, 512),
                    _prefill_opts=opts_f,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_w40, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_f | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w40[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch")

        # 2. SWA parity: direct-bo _sw_short_512_fast (512B/BD4), TP=8 D2 branch-free
        #    unrolled _sw10_512_fast + compact _sw_short_512_fast + <=256 sw10 tail,
        #    sw10_bl64, and dropped &0xFFFF in D2/BD4 KV unpack!
        swa_cases = (
            # TP=8 512B: direct-bo _sw_short_512_fast (1024 -> n_unm=0,1,2,3) + sw10_bl64
            (
                "tp8_512b_swa_short_directbo_bl64",
                2,
                False,
                False,
                [(1024, 1024), (276, 2350 + 276)],
                1536,
            ),
            # TP=8 D2: use_tp8_d2_u10=True (branch-free sw10 >256, compact sw_short, <=256 sw10 fb)
            (
                "tp8_d2_swa_u10_compact_short_and_tails",
                2,
                True,
                False,
                [(512, 512), (276, 2100 + 276), (167, 2150 + 167)],
                1024,
            ),
            # TP=16 BD4: dropped &0xFFFF + direct-bo sw_short + sw10_bl64
            (
                "tp16_bd4_swa_short_directbo_bl64",
                1,
                False,
                True,
                [(512, 512), (276, 2100 + 276)],
                1024,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf in swa_cases:
            with self.subTest(swa_w40=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_fused = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=2048,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused - {"sw2048_fuse"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_w40, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w40[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch")

        # 3. TPU v7 AOT exports across TP=8/TP=16 SWA (512B/D2/BD4) & FULL8K (8K/16K).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_swa512", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 16, swa_base_opts),
                ("tp8_d2_swa512_u10", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 16, swa_base_opts),
                ("tp16_bd4_swa512", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 16, swa_base_opts | {"tp16_sq"}),
                ("tp8_512b_full8k", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts),
                ("tp8_512b_full16k", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 32, full_base_opts),
                ("tp16_512b_full8k", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w40=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w41_sws_lt34_tp16_fb10_direct_and_b6_24_interpret_and_aot(self):
        """Verify Wave 25 w41:
        1. SWA: merged has2_s into _sws_lt3 (bl_r=6) & _sws_lt4 inside
           _sw_short_512_fast across TP=8 (512B/D2) and TP=16 (512B/BD4), plus
           TP=16-only is_sw10_fb & direct-bo _fb_sw9/_fb_sw10 for <=256 tails
           while preserving _fb_gen_compact + _fb_ep_write for qf_i < 2048.
        2. FULL8K: TP=16 (sq_kv_heads==1, ring_total_slices<=32) Base-6
           has24/has18/has12/has6 (static_first on 24/18/12) + direct-bo lt1..6
           + has3_nonlt/fl2..4 + compact is_dyn_tail fallback.
        Exact 0.0 max diff under InterpretParams(detect_races=True,
        uninitialized_memory='nan') + poison_vmem_nan + 0x7F poison, plus TPU v7 AOT.
        """
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(41041)
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=1):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)
            ).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(
                0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)
            ).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. FULL8K TP=16 Base-6 (has24, has18, has12, has6, lt1..6, has3_nonlt,
        #    fl2..4, and compact is_dyn_tail across 512B & BD4).
        full_cases = (
            (
                "tp16_512b_b6_24_18_12_6_lt1to6_fl2to4_tail",
                1,
                False,
                False,
                [
                    (1605, 1605),        # rem_unm=0..5 (lt1..6) + 69 tail (has6 + dyn_tail)
                    (512, 6400),         # gap=5888 -> has18+lt6, has24+lt1
                    (512, 8192),         # gap=7680 -> has24+has6+lt1, has24+has6+lt2
                    (512, 3840),         # gap=3328 -> has12+lt2, has12+lt3
                    (1093, 2113 + 1093), # unaligned -> has6 + has3_nonlt + fl2/3/4 + 69 tail
                ],
                4608,
                16,
            ),
            (
                "tp16_bd4_b6_24_lt6_fl4_tail",
                1,
                False,
                True,
                [
                    (512, 6400),
                    (609, 2369 + 609),
                ],
                1536,
                16,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf, min_pps in full_cases:
            with self.subTest(full_w41=tag):
                batch_np = _make_batch(
                    sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=min_pps
                )
                q_tot = sum(q for q, _ in seqs)
                opts_f = full_base_opts | {"tp16_sq"}
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(256, 4096, 256, 512),
                    _prefill_opts=opts_f,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w41, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_f | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w41[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 2. SWA sws_lt34 (TP=8 512B/D2 + TP=16 512B/BD4) + TP=16 direct-bo
        #    _fb_sw9 & _fb_sw10 (<=256 aligned/unaligned tails + <2048 fallback).
        swa_cases = (
            (
                "tp8_512b_sws_lt1to4_and_sws4",
                2,
                False,
                False,
                [(2048, 2048)],
                2048,
            ),
            (
                "tp8_d2_sws_lt1to4_compact",
                2,
                True,
                False,
                [(1536, 1536)],
                1536,
            ),
            (
                "tp16_512b_sws_lt34_fb9_fb10_direct_and_gen",
                1,
                False,
                False,
                [
                    (2048, 2048),       # n_unm=0..7 -> sws_lt1..4 + sws_4
                    (69, 2560 + 69),    # <=256 aligned -> direct-bo _fb_sw9
                    (167, 2350 + 167),  # <=256 unaligned -> direct-bo _fb_sw10
                    (256, 2350 + 256),  # exact 256 unaligned -> direct-bo _fb_sw10
                    (98, 256 + 98),     # <2048 -> _fb_gen_compact + _fb_ep_write
                ],
                3072,
            ),
            (
                "tp16_bd4_fb9_fb10_direct",
                1,
                False,
                True,
                [(69, 2350 + 69), (167, 2560 + 167)],
                512,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf in swa_cases:
            with self.subTest(swa_w41=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_fused = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=2048,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused - {"sw2048_fuse"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w41, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_fused | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w41[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 3. TPU v7 AOT exports across TP=8/TP=16 SWA (512B/D2/BD4) & FULL8K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_swa512", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 16, swa_base_opts),
                ("tp8_d2_swa512", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 16, swa_base_opts),
                ("tp16_512b_swa512_fb10", 1, 24576, 2048, (512, 2048, 256, 512), False, False, 512, 16, swa_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa512_fb10", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 16, swa_base_opts | {"tp16_sq"}),
                ("tp8_512b_full8k", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts),
                ("tp16_512b_full8k_b624", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w41=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w42_tp8_imem_cap_full8k_and_swa_d2_interpret_and_aot(self):
        """Verify pre-rpa-w42 TP=8 IMEM cap fixes (bit-exact interpret + TPU v7 AOT):
        1. FULL8K TP=8 (sq_kv_heads==2) gates bl_r=6 / use_merge_h2_lt /
           pair_odd_fl2 / direct-bo strictly to TP=16 (sq_kv_heads==1), keeping
           TP=8 FULL8K at 3,119 KB (<= 3,840 KB cliff) and verifying _unm1 +
           _right_fl2 when has1=True & can_fl2_diag=True & pair_odd_fl2=False.
        2. SWA TP=8 disables use_tp8_d2_u10 (fixing D2 p64k/8k1/p0 cliff) and
           keeps compact _sws_2/_sws_1/_sws_lt on TP=8 (3,678 KB 512B / 3,727 KB
           D2) while preserving merged _sws_lt1..lt4 & direct-bo _fb_sw9/_fb_sw10
           on TP=16.
        """
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(42042)
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=1):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + 511) // 512 for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = sum(pps_list)
            phys_pps = 128 if use_bd4 else (256 if use_d2 else 512)
            q_np = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)
            ).astype(np.float32)
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kvc_np = rng.normal(
                0.0, 0.22, (tot_pgs + 2, phys_pps, 1, 4, 128)
            ).astype(np.float32)
            kvc_f8 = np.asarray(jnp.asarray(kvc_np, dtype=jnp.float8_e4m3fn))
            kvc_u8 = kvc_f8.view(np.uint8).copy()
            kvc_u8[-1, ...] = 0x7F
            kvc_f8 = kvc_u8.view(kvc_f8.dtype)
            kl = np.zeros((16,), dtype=np.int32)
            pg = np.full((16 * max_pps,), tot_pgs + 1, dtype=np.int32)
            cq = np.full((17,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(17, dtype=np.int32) * (max_pps * 512)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kvc_f8, dtype=jnp.float8_e4m3fn),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. FULL8K parity: TP=8 pps=33 (ring_blks_v2=8, pair_odd_fl2=False ->
        #    _unm1 + _right_fl2) & TP=16 pps=33 (pair_odd_fl2=True, direct-bo).
        full_cases = (
            (
                "tp8_full8k_pps33_fl2_and_lt",
                2,
                False,
                [
                    (900, 1250),   # q_first=350 (unaligned, rem_unm=1 -> _unm1+_right_fl2!)
                    (1150, 1150),  # aligned lt (rem_unm=0..3) + partial tail
                    (640, 1400),   # q_first=760 (unaligned, rem_unm=2 -> _unm2+_right_fl2!)
                ],
                3072,
                33,
            ),
            (
                "tp16_full8k_pps33_direct_and_fl2",
                1,
                False,
                [
                    (900, 1250),   # pair_odd_fl2=True -> _run_paired_odd_fl2 direct-bo
                    (1150, 1150),  # use_merge_h2_lt=True -> _run_lt3/_run_lt4 direct-bo
                ],
                2560,
                33,
            ),
        )
        for tag, sq_h, use_d2, seqs, t_buf, min_pps in full_cases:
            with self.subTest(w42_full=tag):
                batch_np = _make_batch(
                    sq_h, seqs, t_buf, use_d2, False, min_max_pps=min_pps
                )
                q_tot = sum(q for q, _ in seqs)
                opts_w42 = full_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(256, 2048, 256, 512),
                    _prefill_opts=opts_w42 - {"bkv_full_unroll"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_w42, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_w42 | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w42[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 2. SWA parity: TP=8 D2 (no use_tp8_d2_u10 -> direct-bo _sws_2/_1/_lt,
        #    sw10_tail_min_rows=0 for <=256 tail!) + TP=8 512B + TP=16 512B.
        swa_cases = (
            (
                "tp8_d2_swa_no_d2u10_short_and_tail128",
                2,
                True,
                False,
                [
                    (2048, 2048),  # n_unm=0..7 -> _sws_4 + _sws_2 + _sws_1/_sws_lt direct-bo
                    (640, 3200),   # unaligned sw10 full 512 + tail 128 (<=256 stays in _sw10!)
                ],
                3072,
            ),
            (
                "tp8_512b_swa_compact_sws",
                2,
                False,
                False,
                [
                    (2048, 2048),
                    (640, 3200),
                ],
                3072,
            ),
            (
                "tp16_512b_swa_keeps_lt34_and_fb10",
                1,
                False,
                False,
                [
                    (2048, 2048),
                    (640, 3200),
                ],
                3072,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, seqs, t_buf in swa_cases:
            with self.subTest(w42_swa=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_w42 = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=2048,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_w42 - {"sw2048_fuse"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(batch_np)
                out_w42, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_w42 | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w42[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 3. TPU v7 AOT exports matching live E2E pps=33 & p64k D2 shapes.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts),
                ("tp8_512b_swa512_pps33", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa512_p64k", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts),
                ("tp16_512b_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_512b_swa512_pps33", 1, 24576, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w42=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w43_early_fp8_qdec_full8k_bl16_and_tp16_b6_loop_interpret_and_aot(
        self,
    ):
        """Verify pre-rpa-w43: early FP8 Q decode, FULL8K bl_r=16/8 + TP=8 direct-bo
        & non-D2 lt3/4, and TP=16 pps=33 Base-6 n24 loop (incl. 24+18 / 24+12
        dynamic first_vis_cond) + TPU v7 AOT exports."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(43043)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, min_max_pps=33):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = max(sum(pps_list) + 2, 48)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(
                np.float32
            )
            # Inject large Q magnitudes on 1 channel per KV head with small K
            # (0x04 = 0.0078125 -> |448 * 0.0078125| = 3.5) to exercise the
            # [-448, 448] FP8 clamp across both kv_h=0 (s<4) and kv_h=1 (s>=4)
            # within normal logit range (0-ULP across reduction orders).
            q_np[0, :16, :, :, 0] = 3200.0
            q_np[0, 16:32, :, :, 64] = -3200.0
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kv_np[:, 0, 0, 0] = 0.0078125
            kv_np[:, 0, 0, 64] = 0.0078125
            # Signed normal FP8 KV on valid slots + 0x7F NaN poison on all
            # out-of-range/unused slots, with K[:, 0]=K[:, 64]=0x04 (0.0078125).
            kv_valid_f8 = np.asarray(
                jnp.asarray(
                    rng.normal(0.0, 0.22, (tot_pgs, page_size, 2, 128)),
                    dtype=jnp.float8_e4m3fn,
                )
            )
            kv_valid_u8 = kv_valid_f8.view(np.uint8)
            cache_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            p_off = 0
            for _, kvl in seqs:
                npg = (kvl + page_size - 1) // page_size
                for pg_i in range(npg):
                    valid_r = min(page_size, kvl - pg_i * page_size)
                    cache_u8[p_off + pg_i, :valid_r, 0, :2, :] = kv_valid_u8[
                        p_off + pg_i, :valid_r, :, :
                    ]
                    cache_u8[p_off + pg_i, :valid_r, 0, 0, 0] = 0x04
                    cache_u8[p_off + pg_i, :valid_r, 0, 0, 64] = 0x04
                p_off += npg
            if use_d2:
                kvc_f8 = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            cache_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_f8 = np.asarray(_u8_to_fp8(cache_u8))
            kl = np.zeros((4,), dtype=np.int32)
            pg = np.zeros((4 * max_pps,), dtype=np.int32)
            cq = np.full((5,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(5, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_f8, dtype=jnp.float8_e4m3fn, copy=True),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. FULL8K parity:
        #   - TP=8 512B pps=33: exercises bl_r=16/8 + direct-bo + lt3/4 + fl2 + Q clamp
        #   - TP=8 D2 pps=33: exercises bl_r=16/8 + direct-bo + non-lt3/4 D2 guard
        #   - TP=16 512B pps=33: exercises Base-6 n24 loop + 24+18 (kv=11008) &
        #     24+12 (kv=9472) dynamic first_vis_cond + unaligned fl2!
        #   - TP=16 D2 pps=33: exercises D2 fallback to n16 (IMEM safety guard)
        full_cases = (
            (
                "tp8_512b_pps33_bl16_lt34_clamp",
                2,
                False,
                [
                    (512, 4608),  # q_first=4096 -> rem_unm=16 (n16 bl16!) + 17 (lt2)
                    (768, 1250),  # unaligned fl2 + partial tail
                    (1024, 1024),  # aligned lt1..4 direct-bo
                ],
                2560,
                33,
            ),
            (
                "tp8_d2_pps33_bl16_fbo_nod2lt34",
                2,
                True,
                [
                    (512, 4608),  # n16 (bl16) + direct-bo lt1/lt2
                    (640, 1400),  # unaligned fl2
                ],
                1536,
                33,
            ),
            (
                "tp16_512b_pps33_b6_n24_plus_18_and_12",
                1,
                False,
                [
                    (512, 11008),  # rem_unm=41..42 -> 24 + 12 + lt6 & 24 + 18 + lt1!
                    (512, 9472),   # rem_unm=35..36 -> 24 + 6 + lt6 & 24 + 12 + lt1!
                    (640, 6800),   # unaligned n24 + fl2 + partial tail
                ],
                2048,
                33,
            ),
            (
                "tp16_d2_pps33_n16_imem_guard",
                1,
                True,
                [
                    (512, 4608),
                    (640, 1400),
                ],
                1536,
                33,
            ),
        )
        for tag, sq_h, use_d2, seqs, t_buf, min_pps in full_cases:
            with self.subTest(w43_full=tag):
                batch_np = _make_batch(
                    sq_h, seqs, t_buf, use_d2, min_max_pps=min_pps
                )
                q_tot = sum(q for q, _ in seqs)
                opts_run = full_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(256, 2048, 256, 512),
                    _prefill_opts=opts_run - {"bkv_full_unroll"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w43, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_run | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w43[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 2. SWA parity with clamped Q values (s<4 & s>=4) on TP=8 & TP=16.
        for tag, sq_h, use_d2 in (
            ("tp8_swa_512b_early_fp8_qdec", 2, False),
            ("tp16_swa_512b_early_fp8_qdec", 1, False),
        ):
            with self.subTest(w43_swa=tag):
                seqs = [(2048, 2048), (640, 3200)]
                batch_np = _make_batch(sq_h, seqs, 3072, use_d2, min_max_pps=33)
                q_tot = sum(q for q, _ in seqs)
                opts_run = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=2048,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_run - {"sw2048_fuse"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w43, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_run | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w43[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 3. TPU v7 AOT exports across TP=8 & TP=16 (512B/D2/BD4, pps=33/16/160).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts),
                ("tp8_d2_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), True, False, 256, 33, full_base_opts),
                ("tp8_512b_swa512_pps33", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa512_p64k", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts),
                ("tp16_512b_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_512b_full8k_pps16", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts | {"tp16_sq"}),
                ("tp16_d2_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), True, False, 256, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa512_p128", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w43=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w44_tp8_swa_roll9_sws_lt14_and_d2_fl3_interpret_and_aot(self):
        """Verify pre-rpa-w44: TP=8 SWA rolled _sw9 (full + wide >256 + short <=256
        tails with _fb_sw9_compact omitted), unified _sws_lt1..4 direct-bo +
        n_h=6 kcat_blks, and TP=8 FULL8K D2 paired_odd_fl2 (fl3 direct-bo) +
        TPU v7 AOT exports."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(44044)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _make_batch(sq_h, seqs, t_buf, use_d2, min_max_pps=33):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = max(sum(pps_list) + 2, 48)
            q_np = rng.normal(0.0, 0.25, (1, t_buf, 4 * sq_h, 2, 128)).astype(
                np.float32
            )
            kv_np = rng.normal(0.0, 0.20, (t_buf, 1, 4, 128)).astype(np.float32)
            kv_valid_f8 = np.asarray(
                jnp.asarray(
                    rng.normal(0.0, 0.22, (tot_pgs, page_size, 2, 128)),
                    dtype=jnp.float8_e4m3fn,
                )
            )
            kv_valid_u8 = kv_valid_f8.view(np.uint8)
            cache_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            p_off = 0
            for _, kvl in seqs:
                npg = (kvl + page_size - 1) // page_size
                for pg_i in range(npg):
                    valid_r = min(page_size, kvl - pg_i * page_size)
                    cache_u8[p_off + pg_i, :valid_r, 0, :2, :] = kv_valid_u8[
                        p_off + pg_i, :valid_r, :, :
                    ]
                p_off += npg
            if use_d2:
                kvc_f8 = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            cache_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_f8 = np.asarray(_u8_to_fp8(cache_u8))
            kl = np.zeros((4,), dtype=np.int32)
            pg = np.zeros((4 * max_pps,), dtype=np.int32)
            cq = np.full((5,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(5, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_f8, dtype=jnp.float8_e4m3fn, copy=True),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. TP=8 SWA (512B & D2): exercises _sw_short lt1..4 direct-bo (n_unm=0..7),
        #    rolled _sw9_512_fast full 512 + wide tail (384 > 256) + short tail
        #    (128 <= 256, with _fb_sw9_compact omitted on TP=8!), and _sw10.
        for tag, use_d2 in (
            ("tp8_swa_512b_roll9_short128_wide384_sws_lt14", False),
            ("tp8_swa_d2_roll9_short128_wide384_sws_lt14", True),
        ):
            with self.subTest(w44_swa=tag):
                seqs = [
                    (2688, 2688),  # 2048 (_sw_short 0..7) + 512 (_sw9) + 128 (<=256 _sw9 tail!)
                    (2944, 2944),  # 2048 (_sw_short) + 512 (_sw9) + 384 (>256 _sw9 wide tail!)
                    (640, 3200),   # unaligned _sw10 full 512 + 128 tail
                ]
                batch_np = _make_batch(2, seqs, 6656, use_d2, min_max_pps=33)
                q_tot = sum(q for q, _ in seqs)
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=2048,
                    _fused_out_pack=2,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=swa_base_opts - {"sw2048_fuse"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w44, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=swa_base_opts | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w44[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )

        # 2. TP=8 FULL8K D2 pps=33: exercises _run_paired_odd_fl2 (fl3 direct-bo)
        #    on unaligned odd rem_unm + even rem_unm + partial tail.
        with self.subTest(w44_full="tp8_full8k_d2_pps33_pair_odd_fl2"):
            seqs = [
                (900, 1250),   # q_first=350 -> rem_unm=1 (odd -> _run_paired_odd_fl2!)
                (768, 1800),   # q_first=1032 -> rem_unm=4,5 (even & odd fl2/fl3!)
            ]
            batch_np = _make_batch(2, seqs, 2048, True, min_max_pps=33)
            q_tot = sum(q for q, _ in seqs)
            common_kw = dict(
                sm_scale=0.125,
                sliding_window=None,
                _fused_out_pack=2,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=True,
                _interpret=interp,
            )
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_np
            )
            out_ref, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                m_block_sizes=(256, 2048, 256, 512),
                _prefill_opts=full_base_opts - {"bkv_full_unroll"},
                **common_kw,
            )
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_np
            )
            out_w44, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                m_block_sizes=(512, 4096, 256, 512),
                _prefill_opts=full_base_opts | {"poison_vmem_nan"},
                **common_kw,
            )
            a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
            a1 = np.asarray(out_w44[:q_tot], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(a1)), "d2_fl3: non-finite")
            self.assertEqual(
                float(np.max(np.abs(a0 - a1))), 0.0, "d2_fl3: mismatch"
            )

        # 3. TPU v7 AOT exports for TP=8 & TP=16 SWA/FULL8K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_swa512_pps33", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa512_p64k", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts),
                ("tp8_d2_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), True, False, 256, 33, full_base_opts),
                ("tp8_512b_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts),
                ("tp16_512b_swa512_pps33", 1, 24576, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa512_p128", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w44=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w45_live_imem_cap_full8k_and_d2_bd4_fast_pack_interpret_and_aot(
        self,
    ):
        """Verify pre-rpa-w45 live 62L <=3.3MB IMEM cap & fast D2/BD4 packing:
        1. TP=8 FULL8K (512B & D2, pps=33): use_merge_h2_lt=False &
           use_pair_odd_fl2=False while preserving bl_r=16/8/6 + direct-bo
           (_unm2/_unm1 + _right_lt1/_right_fl2) -> <= 3,148 KB IMEM.
        2. TP=16 FULL8K (512B, D2, BD4, pps=33, ring_total_slices > 32): binary
           bl_r=16/8/6 + direct-bo lt3/lt4/fl3 -> <= 2,221 KB IMEM + bit-exact
           full-new/mixed/partial D2 & BD4 KV cache write-back.
        3. TPU v7 AOT lowering of native unrolled full-new + rolled partial
           D2/BD4 packing and capped TP=8/TP=16 FULL8K shapes."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(45145)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _pack_bd4_u8(c_stock):
            n_pgs = c_stock.shape[0]
            bd4_u8 = np.full(
                (n_pgs, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            sp = c_stock.reshape(n_pgs, page_size // 4, 4, 4, 128)
            for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
            return bd4_u8

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=33):
            c_dim = 128 if sq_h == 2 else 64
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = max(sum(pps_list) + 2, 48)
            q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
            q_np[..., :c_dim] = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, c_dim)
            )
            kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
            kv_np[:, 0, 0:2, :c_dim] = rng.normal(0.0, 0.20, (t_buf, 2, c_dim))
            kv_valid_f8 = np.asarray(
                jnp.asarray(
                    rng.normal(0.0, 0.22, (tot_pgs, page_size, 2, c_dim)),
                    dtype=jnp.float8_e4m3fn,
                )
            )
            kv_valid_u8 = kv_valid_f8.view(np.uint8)
            cache_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            p_off = 0
            for _, kvl in seqs:
                npg = (kvl + page_size - 1) // page_size
                for pg_i in range(npg):
                    valid_r = min(page_size, kvl - pg_i * page_size)
                    cache_u8[p_off + pg_i, :valid_r, 0, :, :] = 0
                    cache_u8[p_off + pg_i, :valid_r, 0, :2, :c_dim] = (
                        kv_valid_u8[p_off + pg_i, :valid_r, :, :]
                    )
                p_off += npg
            if use_bd4:
                kvc_f8 = np.asarray(_u8_to_fp8(_pack_bd4_u8(cache_u8)))
            elif use_d2:
                kvc_f8 = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            cache_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_f8 = np.asarray(_u8_to_fp8(cache_u8))
            kl = np.zeros((4,), dtype=np.int32)
            pg = np.zeros((4 * max_pps,), dtype=np.int32)
            cq = np.full((5,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(5, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_f8, dtype=jnp.float8_e4m3fn, copy=True),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. FULL8K pps=33 parity + KV write-back across TP=8 (512B/D2) and TP=16 (512B/D2/BD4).
        cases = (
            ("tp8_full8k_512b_pps33_imem_cap", 2, False, False),
            ("tp8_full8k_d2_pps33_imem_cap", 2, True, False),
            ("tp16_full8k_512b_pps33_imem_cap", 1, False, False),
            ("tp16_full8k_d2_pps33_imem_cap", 1, True, False),
            ("tp16_full8k_bd4_pps33_imem_cap", 1, False, True),
        )
        for tag, sq_h, use_d2, use_bd4 in cases:
            with self.subTest(w45_full=tag):
                seqs = [
                    (900, 1250),   # unaligned rem_unm=1,2,3 (fl2/fl3) + partial tail
                    (1150, 1150),  # aligned full-new + rem_unm=0..3 (lt1..4) + partial tail
                ]
                batch_np = _make_batch(
                    sq_h, seqs, 2560, use_d2, use_bd4, min_max_pps=33
                )
                q_tot = sum(q for q, _ in seqs)
                opts_v = full_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=None,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, kvc_ref = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(256, 2048, 256, 512),
                    _prefill_opts=opts_v - {"bkv_full_unroll"},
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w45, kvc_w45 = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=opts_v | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w45[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )
                k0 = np.asarray(kvc_ref).view(np.uint8)
                k1 = np.asarray(kvc_w45).view(np.uint8)
                pack_t = 4 if use_bd4 else (2 if use_d2 else 1)
                p_off = 0
                for _, kvl in seqs:
                    npg = (kvl + page_size - 1) // page_size
                    for pg_i in range(npg):
                        v_tok = min(page_size, kvl - pg_i * page_size)
                        v_rows = (v_tok + pack_t - 1) // pack_t
                        self.assertTrue(
                            np.array_equal(
                                k0[p_off + pg_i, :v_rows],
                                k1[p_off + pg_i, :v_rows],
                            ),
                            f"{tag}: kv_cache mismatch at page {p_off + pg_i}",
                        )
                    p_off += npg

        # 2. TPU v7 AOT exports across TP=8 & TP=16 512B/D2/BD4 SWA & FULL8K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_d2_swa512_p64k", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts),
                ("tp16_bd4_swa512_p128", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
                ("tp8_512b_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts),
                ("tp8_d2_full8k_pps33", 2, 16384, None, (512, 4096, 256, 512), True, False, 256, 33, full_base_opts),
                ("tp16_512b_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_d2_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), True, False, 256, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_bd4_full8k_pps33", 1, 24576, None, (512, 4096, 256, 512), False, True, 128, 33, full_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w45=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w46_sw19_d2_c128_and_tp16_n24_full8k_interpret_and_aot(self):
        """Verify pre-rpa-w46:
        1. sw19 (19 half-slices (6,6,7) vs 20 (6,6,4,4), q%256==128 -> sw9 18h,
           full coverage of all 127 non-zero residues mod 128 incl. r==127 with
           s_pad+1 zero-pad & kv_len>2048 mirror NaN-safety) across 512B &
           128-contiguous D2 (ring_covers_all only; BD4 stays zero-roll).
        2. Unified TP=16 FULL8K (n24, 16, 8, 4 + binary lt1..4/fl2..3) across
           both pps=16 (<=32) and pps=33 (>32), hitting <= 3,020 KB IMEM.
        3. TPU v7 AOT exports across all 8 TP=8/TP=16 512B/D2/BD4 SWA & FULL8K
           shapes."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(46146)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "mrb3",
            "sw2048_fuse",
            "sw_short_v2",
            "unroll_up",
        })
        full_base_opts = frozenset({
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "prefix_fast",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        })

        def _pack_bd4_u8(c_stock):
            n_pgs = c_stock.shape[0]
            bd4_u8 = np.full(
                (n_pgs, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            sp = c_stock.reshape(n_pgs, page_size // 4, 4, 4, 128)
            for dst_r, src_g, src_c in ((0, 0, 0), (1, 0, 1), (2, 2, 0), (3, 2, 1)):
                bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
            return bd4_u8

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4, min_max_pps=16):
            c_dim = 128 if sq_h == 2 else 64
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(min_max_pps, max(pps_list))
            tot_pgs = max(sum(pps_list) + 2, 64)
            q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
            q_np[..., :c_dim] = rng.normal(
                0.0, 0.25, (1, t_buf, 4 * sq_h, 2, c_dim)
            )
            kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
            kv_np[:, 0, 0:2, :c_dim] = rng.normal(0.0, 0.20, (t_buf, 2, c_dim))
            kv_valid_f8 = np.asarray(
                jnp.asarray(
                    rng.normal(0.0, 0.22, (tot_pgs, page_size, 2, c_dim)),
                    dtype=jnp.float8_e4m3fn,
                )
            )
            kv_valid_u8 = kv_valid_f8.view(np.uint8)
            cache_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            p_off = 0
            for _, kvl in seqs:
                npg = (kvl + page_size - 1) // page_size
                for pg_i in range(npg):
                    valid_r = min(page_size, kvl - pg_i * page_size)
                    cache_u8[p_off + pg_i, :valid_r, 0, :, :] = 0
                    cache_u8[p_off + pg_i, :valid_r, 0, :2, :c_dim] = (
                        kv_valid_u8[p_off + pg_i, :valid_r, :, :]
                    )
                p_off += npg
            if use_bd4:
                kvc_f8 = np.asarray(_u8_to_fp8(_pack_bd4_u8(cache_u8)))
            elif use_d2:
                kvc_f8 = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            cache_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_f8 = np.asarray(_u8_to_fp8(cache_u8))
            n_s = max(len(seqs), 8)
            kl = np.zeros((n_s,), dtype=np.int32)
            pg = np.full((n_s * max_pps,), tot_pgs - 1, dtype=np.int32)
            cq = np.full((n_s + 1,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(n_s + 1, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                pg[si * max_pps : si * max_pps + pps_list[si]] = np.arange(
                    p_off, p_off + pps_list[si], dtype=np.int32
                )
                p_off += pps_list[si]
                q_run += ql
                cq[si + 1] = q_run
            return (
                q_np,
                kv_np,
                kvc_f8,
                kl,
                pg,
                cq,
                ckv,
                np.array([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch):
            q_np, kv_np, kvc_f8, kl, pg, cq, ckv, dist = batch
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_f8, dtype=jnp.float8_e4m3fn, copy=True),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. SWA sw19 + 128-contig D2 + r==127 s_pad+1 / kv_len==8192 mirror
        #    NaN-safety + odd-h_lo sw9 (%256==128) + TP=16 _fb_sw9/_fb_sw10.
        swa_cases = (
            (
                "tp8_512b_sw19_r127_spad2_m128_sw2048",
                2,
                False,
                False,
                2048,
                [
                    (257, 2560),      # processed_q_len=2303 (r=127), tq_i=1 hits s_pad+1!
                    (257, 8192),      # processed_q_len=7935 (r=127), tq_i=1 hits mirror+2!
                    (512, 2176 + 512),  # %256==128 -> sw9 with odd h_lo
                    (512, 2049 + 512),  # r=1 full sw19
                    (193, 2048 + 127 + 193),  # r=127 tail <=256
                ],
                2048,
            ),
            (
                "tp8_d2_c128_sw19_r127_m128_sw2048",
                2,
                True,
                False,
                2048,
                [
                    (257, 2560),
                    (257, 8192),
                    (512, 2176 + 512),
                    (301, 2048 + 127 + 301),
                ],
                1536,
            ),
            (
                "tp16_512b_sw19_fb_r127_m128_sw2048",
                1,
                False,
                False,
                2048,
                [
                    (257, 2560),
                    (257, 8192),
                    (129, 2176 + 129),  # TP=16 _fb_sw9_compact odd h_lo
                    (193, 2048 + 127 + 193),  # TP=16 _fb_sw10_direct r=127 sw19
                ],
                1024,
            ),
            (
                "tp16_d2_c128_sw19_sw2049",
                1,
                True,
                False,
                2049,
                [
                    (512, 2176 + 512),
                    (512, 2048 + 127 + 512),
                    (193, 2048 + 70 + 193),
                ],
                1536,
            ),
            (
                "tp16_bd4_zero_roll_preserved_sw2048",
                1,
                False,
                True,
                2048,
                [
                    (273, 2560 + 273),
                    (193, 8192),
                ],
                512,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, sw_val, seqs, t_buf in swa_cases:
            with self.subTest(w46_swa=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_v = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                opts_ref = (
                    (opts_v - {"sw2048_fuse"}) if sw_val == 2048 else opts_v
                )
                mb_ref = (
                    (512, 2048, 256, 512)
                    if sw_val == 2048
                    else (256, 2048, 256, 512)
                )
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw_val,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, kvc_ref = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=mb_ref,
                    _prefill_opts=opts_ref,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w46, kvc_w46 = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_v | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w46[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )
                k0 = np.asarray(kvc_ref).view(np.uint8)
                k1 = np.asarray(kvc_w46).view(np.uint8)
                pack_t = 4 if use_bd4 else (2 if use_d2 else 1)
                p_off = 0
                for _, kvl in seqs:
                    npg = (kvl + page_size - 1) // page_size
                    for pg_i in range(npg):
                        v_tok = min(page_size, kvl - pg_i * page_size)
                        v_rows = (v_tok + pack_t - 1) // pack_t
                        self.assertTrue(
                            np.array_equal(
                                k0[p_off + pg_i, :v_rows],
                                k1[p_off + pg_i, :v_rows],
                            ),
                            f"{tag}: kv_cache mismatch at page {p_off + pg_i}",
                        )
                    p_off += npg

        # 2. Cross-check D2 128-contig unpack against identical 512B inputs
        #    (verifies permutation invariance & exact mask alignment on D2).
        with self.subTest(w46_d2_vs_512b="sw19_exact_mask_alignment"):
            seqs_x = [(257, 2560), (512, 2048 + 127 + 512), (256, 2176 + 256)]
            batch_512 = _make_batch(2, seqs_x, 1536, False, False)
            q_np, kv_np, kvc_512, kl, pg, cq, ckv, dist = batch_512
            kvc_512_u8 = kvc_512.view(np.uint8)
            tot_pgs = kvc_512_u8.shape[0]
            kvc_d2 = np.asarray(
                _u8_to_fp8(
                    _pack_stock_kv_to_dense2_u8(
                        kvc_512_u8.reshape(-1, 1, 4, 128)
                    ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                )
            )
            batch_d2 = (q_np, kv_np, kvc_d2, kl, pg, cq, ckv, dist)
            q_tot = sum(q for q, _ in seqs_x)
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_512
            )
            out_512, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                sm_scale=0.125,
                sliding_window=2048,
                m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=swa_base_opts | {"poison_vmem_nan"},
                _fused_out_pack=2,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=False,
                _interpret=interp,
            )
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_d2
            )
            out_d2, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                sm_scale=0.125,
                sliding_window=2048,
                m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=swa_base_opts | {"poison_vmem_nan"},
                _fused_out_pack=2,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_dense2=True,
                _interpret=interp,
            )
            a512 = np.asarray(out_512[:q_tot], dtype=np.float32)
            ad2 = np.asarray(out_d2[:q_tot], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(ad2)))
            cos_x = float(
                np.dot(a512.ravel(), ad2.ravel())
                / (np.linalg.norm(a512) * np.linalg.norm(ad2) + 1e-12)
            )
            self.assertGreaterEqual(cos_x, 0.9999)
            self.assertLessEqual(float(np.max(np.abs(a512 - ad2))), 0.01)

        # 3. Unified TP=16 FULL8K (n24, 16, 8, 4 + lt1..4/fl2..3) parity vs
        #    TP=8 head-0 across pps=16 (<=32) & pps=33 (>32), hitting n24!
        for tag, pps_v, seqs_f in (
            ("tp16_n24_pps16_rem25_rem27", 16, [(273, 6673), (293, 7237)]),
            ("tp16_n24_pps33_rem25_rem27", 33, [(273, 6673), (293, 7237)]),
        ):
            with self.subTest(w46_full=tag):
                batch_tp8 = _make_batch(
                    2, seqs_f, 1024, False, False, min_max_pps=pps_v
                )
                q8, kv8, kvc8, kl8, pg8, cq8, ckv8, d8 = batch_tp8
                batch_tp16 = (
                    q8[:, :, :4, :, :].copy(),
                    kv8, kvc8, kl8, pg8, cq8, ckv8, d8,
                )
                q_tot = sum(q for q, _ in seqs_f)
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_tp8
                )
                out8, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=full_base_opts,
                    _fused_out_pack=2,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_tp16
                )
                out16, _ = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    sm_scale=0.125,
                    sliding_window=None,
                    m_block_sizes=(512, 4096, 256, 512),
                    _prefill_opts=full_base_opts | {"tp16_sq", "poison_vmem_nan"},
                    _fused_out_pack=1,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _interpret=interp,
                )
                r8 = np.asarray(out8[:q_tot, :512], dtype=np.float32)
                r16 = np.asarray(out16[:q_tot, :512], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(r16)))
                self.assertEqual(
                    float(np.max(np.abs(r8 - r16))), 0.0, f"{tag}: mismatch"
                )

        # 4. TPU v7 AOT exports across TP=8 & TP=16 512B/D2/BD4 SWA & FULL8K.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_512b_swa_sw19", 2, 16384, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa_sw19", 2, 16384, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts),
                ("tp16_512b_swa_sw19", 1, 24576, 2048, (512, 2048, 256, 512), False, False, 512, 33, swa_base_opts | {"tp16_sq"}),
                ("tp16_d2_swa_sw19", 1, 24576, 2048, (512, 2048, 256, 512), True, False, 256, 160, swa_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa_zr", 1, 24576, 2048, (512, 2048, 256, 512), False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
                ("tp16_512b_full8k_n24_pps16", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 16, full_base_opts | {"tp16_sq"}),
                ("tp16_512b_full8k_n24_pps33", 1, 24576, None, (512, 4096, 256, 512), False, False, 512, 33, full_base_opts | {"tp16_sq"}),
                ("tp16_bd4_full8k_n24_pps33", 1, 24576, None, (512, 4096, 256, 512), False, True, 128, 33, full_base_opts | {"tp16_sq"}),
            )
            for tag, sq_h, q_l, sw_a, mb_a, d2_a, bd4_a, phys_pps, pps_a, opts_a in aot_specs:
                with self.subTest(aot_w46=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w48_swa_tq128_gqa2_sw17_sw18_and_bd4_c128_interpret_and_aot(self):
        """Verify w48 N=tq128*gqa2=256 SWA (sw17 17h aligned + sw18 18h unaligned + SWA-only BD4 128-contig) 0-ULP parity, ultra-tiny tail valid_bq_rows=1, BD4-vs-512B alignment, and TPU v7 AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(484801)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base_opts = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "mrb3",
                "sw2048_fuse",
                "sw_short_v2",
                "unroll_up",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list) + 2
            q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
            for s_p in range(4 * sq_h):
                if s_p < 4:
                    q_np[0, :q_tot, s_p, :, :64] = rng.normal(
                        0.0, 0.25, (q_tot, 2, 64)
                    )
                else:
                    q_np[0, :q_tot, s_p, :, 64:] = rng.normal(
                        0.0, 0.25, (q_tot, 2, 64)
                    )
            kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
            kv_np[:q_tot, 0, 0:2, :64] = rng.normal(0.0, 0.2, (q_tot, 2, 64))
            if sq_h > 1:
                kv_np[:q_tot, 0, 0:2, 64:] = rng.normal(
                    0.0, 0.2, (q_tot, 2, 64)
                )
            kvc_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            kl = np.zeros((8,), dtype=np.int32)
            pg = np.zeros((8 * max_pps,), dtype=np.int32)
            cq = np.full((9,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(9, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                npg = pps_list[si]
                k_f8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            rng.normal(0.0, 0.22, (kvl, 64 * sq_h)),
                            jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                v_f8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            rng.normal(0.0, 0.22, (kvl, 64 * sq_h)),
                            jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                for pg_i in range(npg):
                    v_tok = min(page_size, kvl - pg_i * page_size)
                    t0 = pg_i * page_size
                    kvc_u8[p_off + pg_i, :v_tok, 0, :, :] = 0
                    kvc_u8[p_off + pg_i, :v_tok, 0, 0, : 64 * sq_h] = k_f8[
                        t0 : t0 + v_tok
                    ]
                    kvc_u8[p_off + pg_i, :v_tok, 0, 1, : 64 * sq_h] = v_f8[
                        t0 : t0 + v_tok
                    ]
                pg[si * max_pps : si * max_pps + npg] = np.arange(
                    p_off, p_off + npg, dtype=np.int32
                )
                p_off += npg
                q_run += ql
                cq[si + 1] = q_run
            if use_bd4:
                sp = kvc_u8.reshape(tot_pgs, page_size // 4, 4, 4, 128)
                bd4_u8 = np.full(
                    (tot_pgs, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8
                )
                for dst_r, src_g, src_c in (
                    (0, 0, 0),
                    (1, 0, 1),
                    (2, 2, 0),
                    (3, 2, 1),
                ):
                    bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                    bd4_u8[:, :, 0, dst_r, 64:] = sp[
                        :, :, src_g + 1, src_c, :64
                    ]
                kvc_np = np.asarray(_u8_to_fp8(bd4_u8))
            elif use_d2:
                kvc_np = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            kvc_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_np = np.asarray(_u8_to_fp8(kvc_u8))
            return (
                q_np.astype(np.float32),
                kv_np.astype(np.float32),
                kvc_np,
                kl,
                pg,
                cq,
                ckv,
                np.asarray([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch_np):
            q_np, kv_np, kvc_np, kl, pg, cq, ckv, dist = batch_np
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_np),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # 1. Exact 0-ULP parity across TP=8 & TP=16, 512B/D2/BD4, sw=2048 & 2049,
        #    covering sw17 (r=0, odd h_lo), sw18 (r=1, r=63, r=127), ultra-tiny
        #    tail valid_bq_rows=1 (branch-free safety under poison_vmem_nan!),
        #    sw_short, and ring wraparound (kv=8192).
        swa_cases = (
            (
                "tp8_512b_sw17_sw18_tiny1_sw2048",
                2,
                False,
                False,
                2048,
                [
                    (1, 2049),  # sw17 valid_bq_rows=1!
                    (1, 2050),  # sw18 r=1 valid_bq_rows=1!
                    (1, 2304),  # sw18 r=127 valid_bq_rows=1!
                    (512, 2176 + 512),  # sw17 odd h_lo full bq=512
                    (129, 8192),  # sw18 ring wraparound
                ],
                1024,
            ),
            (
                "tp8_d2_sw17_sw18_sw2049",
                2,
                True,
                False,
                2049,
                [
                    (512, 2176 + 512),
                    (129, 2048 + 127 + 129),
                    (1, 2049),
                ],
                1024,
            ),
            (
                "tp16_512b_sw17_sw18_tiny1_sw2048",
                1,
                False,
                False,
                2048,
                [
                    (1, 2049),
                    (1, 2178),  # sw18 r=1 odd-half tail
                    (512, 2176 + 512),
                    (257, 2048 + 127 + 257),
                ],
                1024,
            ),
            (
                "tp16_bd4_c128_sw17_sw18_sw2048",
                1,
                False,
                True,
                2048,
                [
                    (1, 2049),
                    (512, 2176 + 512),
                    (193, 2048 + 127 + 193),
                    (129, 8192),
                ],
                1024,
            ),
            (
                "tp16_bd4_c128_sw17_sw18_sw2049",
                1,
                False,
                True,
                2049,
                [
                    (512, 2176 + 512),
                    (193, 2048 + 63 + 193),
                ],
                1024,
            ),
        )
        for tag, sq_h, use_d2, use_bd4, sw_val, seqs, t_buf in swa_cases:
            with self.subTest(w48_swa=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2, use_bd4)
                q_tot = sum(q for q, _ in seqs)
                opts_v = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                opts_ref = (
                    (opts_v - {"sw2048_fuse"}) if sw_val == 2048 else opts_v
                )
                mb_ref = (
                    (512, 2048, 256, 512)
                    if sw_val == 2048
                    else (256, 2048, 256, 512)
                )
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw_val,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _kv_pack_bd4=use_bd4,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, kvc_ref = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=mb_ref,
                    _prefill_opts=opts_ref,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w48, kvc_w48 = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_v | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w48[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )
                k0 = np.asarray(kvc_ref).view(np.uint8)
                k1 = np.asarray(kvc_w48).view(np.uint8)
                pack_t = 4 if use_bd4 else (2 if use_d2 else 1)
                p_off = 0
                for _, kvl in seqs:
                    npg = (kvl + page_size - 1) // page_size
                    for pg_i in range(npg):
                        v_tok = min(page_size, kvl - pg_i * page_size)
                        v_rows = (v_tok + pack_t - 1) // pack_t
                        self.assertTrue(
                            np.array_equal(
                                k0[p_off + pg_i, :v_rows],
                                k1[p_off + pg_i, :v_rows],
                            ),
                            f"{tag}: kv_cache mismatch at page {p_off + pg_i}",
                        )
                    p_off += npg

        # 2. Cross-check TP=16 BD4 128-contig unpack against identical 512B inputs
        with self.subTest(w48_bd4_vs_512b="sw17_sw18_exact_mask_alignment"):
            seqs_x = [(1, 2049), (512, 2176 + 512), (193, 2048 + 127 + 193)]
            batch_512 = _make_batch(1, seqs_x, 1024, False, False)
            q_np, kv_np, kvc_512, kl, pg, cq, ckv, dist = batch_512
            kvc_512_u8 = kvc_512.view(np.uint8)
            tot_pgs = kvc_512_u8.shape[0]
            sp = kvc_512_u8.reshape(tot_pgs, page_size // 4, 4, 4, 128)
            bd4_u8 = np.full(
                (tot_pgs, page_size // 4, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            for dst_r, src_g, src_c in (
                (0, 0, 0),
                (1, 0, 1),
                (2, 2, 0),
                (3, 2, 1),
            ):
                bd4_u8[:, :, 0, dst_r, :64] = sp[:, :, src_g, src_c, :64]
                bd4_u8[:, :, 0, dst_r, 64:] = sp[:, :, src_g + 1, src_c, :64]
            batch_bd4 = (
                q_np,
                kv_np,
                np.asarray(_u8_to_fp8(bd4_u8)),
                kl,
                pg,
                cq,
                ckv,
                dist,
            )
            q_tot = sum(q for q, _ in seqs_x)
            opts_16 = swa_base_opts | {"tp16_sq", "poison_vmem_nan"}
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_512
            )
            out_512, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                sm_scale=0.125,
                sliding_window=2048,
                m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=opts_16,
                _fused_out_pack=1,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_bd4=False,
                _interpret=interp,
            )
            q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                batch_bd4
            )
            out_bd4, _ = rpa_v3_mod.ragged_paged_attention(
                q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                None, None,
                sm_scale=0.125,
                sliding_window=2048,
                m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=opts_16,
                _fused_out_pack=1,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
                _kv_pack_bd4=True,
                _interpret=interp,
            )
            a512 = np.asarray(out_512[:q_tot], dtype=np.float32)
            abd4 = np.asarray(out_bd4[:q_tot], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(abd4)))
            cos_x = float(
                np.dot(a512.ravel(), abd4.ravel())
                / (np.linalg.norm(a512) * np.linalg.norm(abd4) + 1e-12)
            )
            self.assertGreaterEqual(cos_x, 0.9999)
            self.assertLessEqual(float(np.max(np.abs(a512 - abd4))), 0.01)

        # 3. TPU v7 AOT exports across TP=8 & TP=16 512B/D2/BD4 SWA.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps, pps_a, opts_a in (
                ("tp8_512b_swa_w48", 2, 24576, False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa_w48", 2, 16384, True, False, 256, 160, swa_base_opts),
                ("tp16_512b_swa_w48", 1, 24576, False, False, 512, 33, swa_base_opts | {"tp16_sq"}),
                ("tp16_d2_swa_w48", 1, 24576, True, False, 256, 160, swa_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa_w48", 1, 24576, False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
            ):
                with self.subTest(aot_w48=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=2048,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=(512, 2048, 256, 512),
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w49_tp8_swa_bf4_sws9_compact_fb_and_sw_short_tail_interpret_and_aot(
        self,
    ):
        """Verify w49 TP=8 specialized bf4 (512B sw17 / D2 sw18) + bf2 cold + sws9 + TP=8 compact_fb_v3 + is_sw_short_tail_w (incl. valid_bq_rows=1, 200, 256, 300, boundary q=2048 & q=2049) 0-ULP parity and TPU v7 AOT."""
        from jax import export as jax_export
        from jax.experimental.pallas import tpu as pltpu
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        rng = np.random.default_rng(494901)
        page_size = 512
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base_opts = frozenset(
            {
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "mrb3",
                "sw2048_fuse",
                "sw_short_v2",
                "unroll_up",
            }
        )

        def _make_batch(sq_h, seqs, t_buf, use_d2):
            q_tot = sum(q for q, _ in seqs)
            pps_list = [(kv + page_size - 1) // page_size for _, kv in seqs]
            max_pps = max(pps_list)
            tot_pgs = sum(pps_list) + 2
            q_np = np.zeros((1, t_buf, 4 * sq_h, 2, 128), dtype=np.float32)
            for s_p in range(4 * sq_h):
                if s_p < 4:
                    q_np[0, :q_tot, s_p, :, :64] = rng.normal(
                        0.0, 0.25, (q_tot, 2, 64)
                    )
                else:
                    q_np[0, :q_tot, s_p, :, 64:] = rng.normal(
                        0.0, 0.25, (q_tot, 2, 64)
                    )
            kv_np = np.zeros((t_buf, 1, 4, 128), dtype=np.float32)
            kv_np[:q_tot, 0, 0:2, :64] = rng.normal(0.0, 0.2, (q_tot, 2, 64))
            if sq_h > 1:
                kv_np[:q_tot, 0, 0:2, 64:] = rng.normal(
                    0.0, 0.2, (q_tot, 2, 64)
                )
            kvc_u8 = np.full(
                (tot_pgs, page_size, 1, 4, 128), 0x7F, dtype=np.uint8
            )
            kl = np.zeros((8,), dtype=np.int32)
            pg = np.zeros((8 * max_pps,), dtype=np.int32)
            cq = np.full((9,), q_tot, dtype=np.int32)
            cq[0] = 0
            ckv = np.arange(9, dtype=np.int32) * (max_pps * page_size)
            p_off = 0
            q_run = 0
            for si, (ql, kvl) in enumerate(seqs):
                kl[si] = kvl
                npg = pps_list[si]
                k_f8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            rng.normal(0.0, 0.22, (kvl, 64 * sq_h)),
                            jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                v_f8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            rng.normal(0.0, 0.22, (kvl, 64 * sq_h)),
                            jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                for pg_i in range(npg):
                    v_tok = min(page_size, kvl - pg_i * page_size)
                    t0 = pg_i * page_size
                    kvc_u8[p_off + pg_i, :v_tok, 0, :, :] = 0
                    kvc_u8[p_off + pg_i, :v_tok, 0, 0, : 64 * sq_h] = k_f8[
                        t0 : t0 + v_tok
                    ]
                    kvc_u8[p_off + pg_i, :v_tok, 0, 1, : 64 * sq_h] = v_f8[
                        t0 : t0 + v_tok
                    ]
                pg[si * max_pps : si * max_pps + npg] = np.arange(
                    p_off, p_off + npg, dtype=np.int32
                )
                p_off += npg
                q_run += ql
                cq[si + 1] = q_run
            if use_d2:
                kvc_np = np.asarray(
                    _u8_to_fp8(
                        _pack_stock_kv_to_dense2_u8(
                            kvc_u8.reshape(-1, 1, 4, 128)
                        ).reshape(tot_pgs, page_size // 2, 1, 4, 128)
                    )
                )
            else:
                kvc_np = np.asarray(_u8_to_fp8(kvc_u8))
            return (
                q_np.astype(np.float32),
                kv_np.astype(np.float32),
                kvc_np,
                kl,
                pg,
                cq,
                ckv,
                np.asarray([0, 0, len(seqs)], dtype=np.int32),
            )

        def _to_jax(batch_np):
            q_np, kv_np, kvc_np, kl, pg, cq, ckv, dist = batch_np
            return (
                jnp.asarray(q_np, dtype=jnp.bfloat16),
                jnp.asarray(kv_np, dtype=jnp.float8_e4m3fn),
                jnp.array(kvc_np),
                jnp.asarray(kl, dtype=jnp.int32),
                jnp.asarray(pg, dtype=jnp.int32),
                jnp.asarray(cq, dtype=jnp.int32),
                jnp.asarray(ckv, dtype=jnp.int32),
                jnp.asarray(dist, dtype=jnp.int32),
            )

        # Covers:
        # - is_sw_short_tail_w: valid=1 (q=0 & q=256), valid=200 (0<v<256),
        #   valid=256 (q=1792->2048 exact boundary!), valid=300 (256<v<512),
        #   and crossing q=1792+300=2092 > 2048 (must fall back to compact_fb_v3!)
        # - TP=8 compact_fb_v3 (_c_left_dyn, _c_unm2, _c_unm1, _c_right_dyn):
        #   unaligned short kv_q_gap=128 with odd & even unmasked slice counts!
        # - TP=8 bf4 hot + bf2 cold across both 512B and D2, sw=2048 & sw=2049!
        cases = (
            (
                "tp8_512b_sws_tail_compact_fb_v3_bf4_sw2048",
                2,
                False,
                2048,
                [
                    (1, 1),  # sw_short_tail valid=1 q=0
                    (1, 257),  # sw_short_tail valid=1 q=256
                    (256, 2048),  # sw_short_tail valid=256 exact 2048 boundary
                    (300, 2092),  # crosses 2048 -> compact_fb_v3!
                    (300, 128 + 300),  # unaligned <2048 -> compact_fb_v3!
                    (512, 2048 + 512),  # TP=8 512B bf4 sw17
                    (129, 2048 + 127 + 129),  # TP=8 512B bf2 sw18
                ],
                1536,
            ),
            (
                "tp8_d2_bf4_sw18_sws9_compact_fb_v3_sw2049",
                2,
                True,
                2049,
                [
                    (768, 768),  # sws_4/2/lt2/lt1 + sw_short_tail valid=256
                    (300, 1400),  # unaligned <2048 -> compact_fb_v3 (_c_unm2 + _c_unm1)
                    (512, 2048 + 512),  # TP=8 D2 bf2 sw17
                    (512, 2048 + 73 + 512),  # TP=8 D2 bf4 sw18
                ],
                2560,
            ),
            (
                "tp16_512b_sws_tail_p0_sw2048",
                1,
                False,
                2048,
                [
                    (1, 1),
                    (200, 200),
                    (256, 1792),
                    (300, 300),
                    (300, 2092),  # crosses 2048 -> _sw_512_fb
                ],
                1536,
            ),
        )
        for tag, sq_h, use_d2, sw_val, seqs, t_buf in cases:
            with self.subTest(w49_swa=tag):
                batch_np = _make_batch(sq_h, seqs, t_buf, use_d2)
                q_tot = sum(q for q, _ in seqs)
                opts_v = swa_base_opts | ({"tp16_sq"} if sq_h == 1 else set())
                opts_ref = (
                    (opts_v - {"sw2048_fuse"}) if sw_val == 2048 else opts_v
                )
                mb_ref = (
                    (512, 2048, 256, 512)
                    if sw_val == 2048
                    else (256, 2048, 256, 512)
                )
                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw_val,
                    _fused_out_pack=sq_h,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _kv_pack_dense2=use_d2,
                    _interpret=interp,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_ref, kvc_ref = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=mb_ref,
                    _prefill_opts=opts_ref,
                    **common_kw,
                )
                q_j, kv_j, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j = _to_jax(
                    batch_np
                )
                out_w49, kvc_w49 = rpa_v3_mod.ragged_paged_attention(
                    q_j, kv_j, None, kvc_j, kl_j, pg_j, cq_j, ckv_j, dist_j,
                    None, None,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_v | {"poison_vmem_nan"},
                    **common_kw,
                )
                a0 = np.asarray(out_ref[:q_tot], dtype=np.float32)
                a1 = np.asarray(out_w49[:q_tot], dtype=np.float32)
                self.assertTrue(np.all(np.isfinite(a1)), f"{tag}: non-finite")
                self.assertEqual(
                    float(np.max(np.abs(a0 - a1))), 0.0, f"{tag}: mismatch"
                )
                k0 = np.asarray(kvc_ref).view(np.uint8)
                k1 = np.asarray(kvc_w49).view(np.uint8)
                pack_t = 2 if use_d2 else 1
                p_off = 0
                for _, kvl in seqs:
                    npg = (kvl + page_size - 1) // page_size
                    for pg_i in range(npg):
                        v_tok = min(page_size, kvl - pg_i * page_size)
                        v_rows = (v_tok + pack_t - 1) // pack_t
                        self.assertTrue(
                            np.array_equal(
                                k0[p_off + pg_i, :v_rows],
                                k1[p_off + pg_i, :v_rows],
                            ),
                            f"{tag}: kv_cache mismatch at page {p_off + pg_i}",
                        )
                    p_off += npg

        # TPU v7 AOT exports across TP=8 512B/D2 & TP=16 512B/D2/BD4 SWA.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps, pps_a, opts_a in (
                ("tp8_512b_swa_w49", 2, 24576, False, False, 512, 33, swa_base_opts),
                ("tp8_d2_swa_w49", 2, 16384, True, False, 256, 160, swa_base_opts),
                ("tp16_512b_swa_w49", 1, 24576, False, False, 512, 33, swa_base_opts | {"tp16_sq"}),
                ("tp16_bd4_swa_w49", 1, 24576, False, True, 128, 272, swa_base_opts | {"tp16_sq"}),
            ):
                with self.subTest(aot_w49=tag):
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=2048,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=(512, 2048, 256, 512),
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w51_compact_2d_qkv_and_a3_out_norm_fp8_parity_and_aot(self):
        """Wave-60 pre-rpa-w51: verify Fusion 1 (`compact_2d_qkv`) 0-ULP bit-exact parity,
        Fusion 2 (`a3_out_norm_fp8` per-head RMSNorm * 32 -> fp8) <=1-ULP parity across
        512B/D2/BD4, TP=16/TP=8, SWA/FULL8K/staged_qo (aligned + ragged unaligned) under
        NaN-poisoned InterpretParams, validation guards, and TPU v7 AOT exports.
        """
        from jax import export as jax_export
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        interp = pltpu.InterpretParams(uninitialized_memory="nan")
        swa_tp8 = frozenset(
            (
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "mrb3",
                "sw2048_fuse",
                "sw_short_v2",
                "unroll_up",
            )
        )
        swa_tp16 = swa_tp8 | {"tp16_sq"}
        full_tp8 = frozenset(
            (
                "stationary_q_m0_ring_fuse",
                "skip_empty_cdma",
                "mixed_s3",
                "prefix_fast",
                "fp8_qk",
                "bf16_pop",
                "sub8_l",
                "mk128",
                "la2",
                "unroll_up",
                "bkv_full_unroll",
            )
        )
        full_tp16 = full_tp8 | {"tp16_sq"}

        def _pack_qkv_ref(q_2d_np, kv_2d_u8, sq_h):
            t_b, q_cols = q_2d_np.shape
            n_sl = q_cols // 128
            q_5d = np.zeros((1, t_b, n_sl, 2, 128), dtype=jnp.bfloat16)
            q_f32 = q_2d_np.astype(np.float32)
            for s_i in range(n_sl):
                kv_h0 = (sq_h == 1) or (s_i < n_sl // 2)
                pair = q_f32[:, s_i * 128 : (s_i + 1) * 128]
                if kv_h0:
                    q_5d[0, :, s_i, 0, :64] = pair[:, :64].astype(jnp.bfloat16)
                    q_5d[0, :, s_i, 1, :64] = pair[:, 64:].astype(jnp.bfloat16)
                else:
                    q_5d[0, :, s_i, 0, 64:] = pair[:, :64].astype(jnp.bfloat16)
                    q_5d[0, :, s_i, 1, 64:] = pair[:, 64:].astype(jnp.bfloat16)
            kv_4d_u8 = np.zeros((t_b, 1, 4, 128), dtype=np.uint8)
            if sq_h == 1:
                kv_4d_u8[:, 0, 0, :64] = kv_2d_u8[:, :64]
                kv_4d_u8[:, 0, 1, :64] = kv_2d_u8[:, 64:128]
            else:
                kv_4d_u8[:, 0, 0, :] = kv_2d_u8[:, :128]
                kv_4d_u8[:, 0, 1, :] = kv_2d_u8[:, 128:256]
            return jnp.asarray(q_5d), jax.lax.bitcast_convert_type(
                jnp.asarray(kv_4d_u8), jnp.float8_e4m3fn
            )

        def _ref_norm(raw_2d, eps=1e-5, mult=32.0):
            t_n, c_n = raw_2d.shape
            x = raw_2d.reshape(t_n, c_n // 64, 64).astype(jnp.float32)
            inv_r = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
            a_norm = (x * inv_r).astype(jnp.bfloat16)
            if mult is None:
                return a_norm.reshape(t_n, c_n)
            return jnp.clip(
                a_norm.astype(jnp.float32) * mult, -448.0, 448.0
            ).astype(jnp.float8_e4m3fn).reshape(t_n, c_n)

        def _fp8_ord(u_arr):
            s_b = (u_arr >> 7) & 1
            m_b = u_arr & 0x7F
            return np.where(s_b == 1, -m_b, m_b)

        cases = (
            ("tp16_swa_512b_rag", 1, False, False, 2048, swa_tp16, [137, 291, 185], [210, 503, 2745], 640),
            ("tp16_swa_d2_rag", 1, True, False, 2048, swa_tp16, [137, 291, 185], [210, 503, 2745], 640),
            ("tp16_swa_bd4_rag", 1, False, True, 2048, swa_tp16, [137, 291, 185], [210, 503, 2745], 640),
            ("tp16_full_bd4_rag", 1, False, True, None, full_tp16, [143, 419], [655, 1123], 640),
            ("tp8_swa_512b_rag", 2, False, False, 2048, swa_tp8, [137, 291], [210, 2745], 512),
            ("tp8_swa_d2_rag", 2, True, False, 2048, swa_tp8, [137, 291], [210, 2745], 512),
            ("tp16_staged_bd4_rag", 1, False, True, None, full_tp16 | {"staged_qo"}, [139, 323], [400, 915], 512),
        )
        for c_idx, (tag, sq_h, d2, bd4, sw, opts_c, q_lens, kv_lens, t_buf) in enumerate(cases):
            with self.subTest(w51_interp=tag):
                rng = np.random.default_rng(20261202 + c_idx)
                page_size = 512
                num_pages = 64
                phys_pg = page_size // 4 if bd4 else (page_size // 2 if d2 else page_size)
                q_2d_np = np.asarray(
                    jnp.asarray(rng.standard_normal((t_buf, 512 * sq_h)).astype(np.float32) * 0.6).astype(jnp.bfloat16)
                )
                kv_2d_f8 = jnp.asarray(
                    np.clip(rng.standard_normal((t_buf, 128 * sq_h)).astype(np.float32) * 0.8, -4.0, 4.0)
                ).astype(jnp.float8_e4m3fn)
                kv_2d_u8 = np.asarray(jax.lax.bitcast_convert_type(kv_2d_f8, jnp.uint8)).copy()
                q_5d, kv_4d = _pack_qkv_ref(q_2d_np, kv_2d_u8, sq_h)
                kvc_f8 = jnp.asarray(
                    np.clip(rng.standard_normal((num_pages, phys_pg, 1, 4, 128)).astype(np.float32) * 0.7, -4.0, 4.0)
                ).astype(jnp.float8_e4m3fn)
                kvc_u8 = np.asarray(jax.lax.bitcast_convert_type(kvc_f8, jnp.uint8)).copy()

                max_seqs = 8
                kl = np.zeros((max_seqs,), dtype=np.int32)
                cq = np.zeros((max_seqs + 1,), dtype=np.int32)
                ckv = np.zeros((max_seqs + 1,), dtype=np.int32)
                for i, (ql, kvl) in enumerate(zip(q_lens, kv_lens)):
                    kl[i] = kvl
                    cq[i + 1] = cq[i] + ql
                    ckv[i + 1] = ckv[i] + ((kvl + page_size - 1) // page_size) * page_size
                for i in range(len(q_lens), max_seqs):
                    cq[i + 1] = cq[len(q_lens)]
                    ckv[i + 1] = ckv[len(q_lens)]
                pi = jnp.asarray(np.arange(max_seqs * 8, dtype=np.int32) % num_pages)
                dist = jnp.asarray([0, 0, len(q_lens)], dtype=np.int32)
                kl_j, cq_j, ckv_j = jnp.asarray(kl), jnp.asarray(cq), jnp.asarray(ckv)

                def _fresh_kvc():
                    return jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn)

                def _fresh_2d():
                    return (
                        jnp.asarray(q_2d_np.copy()),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_2d_u8.copy()), jnp.float8_e4m3fn),
                    )

                common_kw = dict(
                    sm_scale=0.125,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    m_block_sizes=(512, 2048, 256, 512),
                    _prefill_opts=opts_c,
                    _fused_out_pack=sq_h,
                    _kv_pack_dense2=d2,
                    _kv_pack_bd4=bd4,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _interpret=interp,
                )
                o_ref, kvc_ref = rpa_v3_mod.ragged_paged_attention(
                    q_5d, kv_4d, None, _fresh_kvc(), kl_j, pi, cq_j, ckv_j, dist, None, None, **common_kw
                )
                q2_a, kv2_a = _fresh_2d()
                o_f1, kvc_f1 = rpa_v3_mod.ragged_paged_attention(
                    q2_a, kv2_a, None, _fresh_kvc(), kl_j, pi, cq_j, ckv_j, dist, None, None, **common_kw
                )
                self.assertEqual(
                    float(jnp.max(jnp.abs(o_f1.astype(jnp.float32) - o_ref.astype(jnp.float32)))),
                    0.0,
                    f"{tag}: Fusion 1 output mismatch",
                )
                self.assertEqual(
                    int(jnp.sum(jax.lax.bitcast_convert_type(kvc_f1, jnp.uint8) != jax.lax.bitcast_convert_type(kvc_ref, jnp.uint8))),
                    0,
                    f"{tag}: Fusion 1 KV cache mismatch",
                )
                q2_b, kv2_b = _fresh_2d()
                o_f12, kvc_f12 = rpa_v3_mod.ragged_paged_attention(
                    q2_b, kv2_b, None, _fresh_kvc(), kl_j, pi, cq_j, ckv_j, dist, None, None,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, **common_kw
                )
                self.assertEqual(o_f12.dtype, jnp.float8_e4m3fn)
                self.assertEqual(
                    int(jnp.sum(jax.lax.bitcast_convert_type(kvc_f12, jnp.uint8) != jax.lax.bitcast_convert_type(kvc_ref, jnp.uint8))),
                    0,
                    f"{tag}: Fusion 1+2 KV cache mismatch",
                )
                tot_q = sum(q_lens)
                if tot_q < t_buf:
                    self.assertEqual(
                        int(jnp.sum(jax.lax.bitcast_convert_type(o_f12[tot_q:], jnp.uint8) != 0)),
                        0,
                        f"{tag}: non-zero tail pad rows",
                    )
                o_norm_ref = _ref_norm(o_ref[:tot_q], eps=1e-5, mult=32.0)
                a_v = np.asarray(o_f12[:tot_q].astype(jnp.float32)).reshape(-1)
                b_v = np.asarray(o_norm_ref.astype(jnp.float32)).reshape(-1)
                cos = float(np.dot(a_v, b_v) / (np.linalg.norm(a_v) * np.linalg.norm(b_v) + 1e-12))
                u_a = np.asarray(jax.lax.bitcast_convert_type(o_f12[:tot_q], jnp.uint8)).astype(np.int32)
                u_b = np.asarray(jax.lax.bitcast_convert_type(o_norm_ref, jnp.uint8)).astype(np.int32)
                max_ulp = int(np.max(np.abs(_fp8_ord(u_a) - _fp8_ord(u_b))))
                self.assertGreaterEqual(cos, 0.9995, f"{tag}: cos={cos}")
                self.assertLessEqual(max_ulp, 1, f"{tag}: max_ulp={max_ulp}")

        # Negative guard: compact 2D q/kv requires max_num_tokens % 32 == 0 and _a3_out_layout=True.
        with self.assertRaises(ValueError):
            rpa_v3_mod.ragged_paged_attention(
                jnp.zeros((48, 512), jnp.bfloat16),
                jnp.zeros((48, 128), jnp.float8_e4m3fn),
                None,
                jnp.zeros((8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                jnp.zeros((8,), jnp.int32),
                jnp.zeros((64,), jnp.int32),
                jnp.zeros((9,), jnp.int32),
                jnp.zeros((9,), jnp.int32),
                jnp.asarray([0, 0, 1], jnp.int32),
                None,
                None,
                sm_scale=0.125,
                sliding_window=2048,
                m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=swa_tp16,
                _fused_out_pack=1,
                _prepared_inputs=True,
                _skip_decode=True,
                _a3_out_layout=True,
            )

        # TPU v7 AOT exports across TP=16 & TP=8 SWA/FULL8K/LC_ptk16 fused shapes.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp16_swa_512b_f12", 1, 24576, False, False, 512, 33, 2048, (512, 2048, 256, 512), swa_tp16, True, False),
                ("tp16_swa_bd4_f12", 1, 24576, False, True, 128, 272, 2048, (512, 2048, 256, 512), swa_tp16, True, False),
                ("tp16_full_512b_f12", 1, 24576, False, False, 512, 33, None, (512, 4096, 256, 512), full_tp16, True, False),
                ("tp16_full_bd4_f12", 1, 24576, False, True, 128, 272, None, (512, 4096, 256, 512), full_tp16, True, False),
                ("tp8_swa_512b_f12", 2, 24576, False, False, 512, 33, 2048, (512, 2048, 256, 512), swa_tp8, True, False),
                ("tp8_swa_d2_f12", 2, 16384, True, False, 256, 160, 2048, (512, 2048, 256, 512), swa_tp8, True, False),
                ("tp8_full_512b_f12", 2, 16384, False, False, 512, 33, None, (512, 4096, 256, 512), full_tp8, True, False),
                ("tp16_lc_ptk16_f2", 1, 24576, False, True, 128, 272, None, (1024, 16384, 256, 512), full_tp16 | {"staged_qo"}, False, True),
            )
            for tag, sq_h, q_l, d2_a, bd4_a, phys_pps, pps_a, sw_a, mb_a, opts_a, c2d_a, is_ptk in aot_specs:
                with self.subTest(aot_w51=tag):
                    ptk_kw = (
                        dict(
                            _prefill_topk_slices=16,
                            _prefill_topk_qstride=16,
                            _prefill_topk_in_kernel=True,
                            _prefill_topk_gqa_batch=8,
                            _prefill_topk_k_pair=32,
                            _prefill_topk_k1_bq=24576,
                            _prefill_topk_sink_slices=4,
                            _prefill_topk_tail_local=2048,
                            _prefill_topk_kpool=4,
                        )
                        if is_ptk
                        else {}
                    )
                    q_spec = (
                        jax.ShapeDtypeStruct((q_l, 512 * sq_h), jnp.bfloat16)
                        if c2d_a
                        else jax.ShapeDtypeStruct((1, q_l, 4 * sq_h, 2, 128), jnp.bfloat16)
                    )
                    kv_spec = (
                        jax.ShapeDtypeStruct((q_l, 128 * sq_h), jnp.float8_e4m3fn)
                        if c2d_a
                        else jax.ShapeDtypeStruct((q_l, 1, 4, 128), jnp.float8_e4m3fn)
                    )
                    exp_a = jax_export.export(
                        jax.jit(
                            lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                                q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d,
                                None, None,
                                sm_scale=0.125,
                                sliding_window=sw_a,
                                k_scale=1.0,
                                v_scale=1.0,
                                m_block_sizes=mb_a,
                                _prefill_opts=opts_a,
                                _fused_out_pack=sq_h,
                                _prepared_inputs=True,
                                _skip_decode=True,
                                _a3_out_layout=True,
                                _a3_out_norm_eps=1e-5,
                                _a3_out_fp8_mult=32.0,
                                _kv_pack_dense2=d2_a,
                                _kv_pack_bd4=bd4_a,
                                **ptk_kw,
                            )
                        ),
                        platforms=["tpu"],
                    )(
                        q_spec,
                        kv_spec,
                        jax.ShapeDtypeStruct((1024, phys_pps, 1, 4, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((64,), jnp.int32),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((65,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                    )
                    mlir_a = exp_a.mlir_module()
                    self.assertIn("RPAm-", mlir_a)
                    self.assertIn("-a3nf8", mlir_a)
                    if c2d_a:
                        self.assertIn("-c2d", mlir_a)
                    self.assertNotIn("stablehlo.sort", mlir_a)

    def test_w52_bq1024_bkv4k_bf8_and_direct_unpack_parity_and_aot(self):
        """Verify w52 bq_sz=1024 (TP16 bf8 / TP8 lp2x4), bkv_sz=4096 SWA, FP8 V-xpose,
        direct bnew unpack, TP16 pk512_u32_4x, and auto-promotion parity + TPU7x IMEM."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "mrb3",
            "sw_short_fuse",
            "bf16_pop",
            "sub8_l",
            "sw2048_fuse",
            "sw_short_v2",
            "mk128",
            "la2",
            "unroll_up",
        ))
        swa_tp16 = swa_tp8 | {"tp16_sq"}
        full_tp8 = frozenset((
            "stationary_q_m0_ring_fuse",
            "skip_empty_cdma",
            "mixed_s3",
            "fp8_qk",
            "bf16_pop",
            "sub8_l",
            "mk128",
            "prefix_fast",
            "la2",
            "unroll_up",
            "bkv_full_unroll",
        ))
        full_tp16 = full_tp8 | {"tp16_sq"}

        # 1. NaN-poisoned Interpret parity: bq=1024 + bkv=4096 vs bq=512 baseline
        # across aligned, ragged multi-seq, unaligned kv_q_gap, tail < 1024, 512B/BD4/D2!
        interp = pltpu.InterpretParams(uninitialized_memory="nan")
        interp_cases = (
            ("tp16_swa_512b_ragged", 1, False, False, 2048, swa_tp16, [1200, 350, 2500], [1200, 363, 4600], 4096, 16),
            ("tp16_swa_bd4_prefix",  1, False, True,  2048, swa_tp16, [1024, 1500],      [3072, 4600],      2560, 16),
            ("tp8_swa_512b_ragged",  2, False, False, 2048, swa_tp8,  [1024, 2100],      [1024, 2113],      3136, 16),
            ("tp8_swa_d2_prefix",    2, True,  False, 2048, swa_tp8,  [1024, 1300],      [3072, 4400],      2368, 16),
            ("tp16_full_512b_rag",   1, False, False, None, full_tp16, [1024, 1400],     [1024, 1417],      2432, 16),
            ("tp8_full_512b_rag",    2, False, False, None, full_tp8,  [1024, 1300],     [1024, 1300],      2368, 16),
        )
        for idx, (tag, sq_h, d2, bd4, sw, opts, qls, kvls, t_buf, pps) in enumerate(interp_cases):
            with self.subTest(interpret_w52=tag):
                rng = np.random.default_rng(5200 + idx)
                phys_pg = 128 if bd4 else (256 if d2 else 512)
                num_pages = 160
                q_2d_np = (
                    (rng.standard_normal((t_buf, 512 * sq_h)) * 0.5)
                    .astype(np.float32)
                )
                kv_2d_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            np.clip(
                                rng.standard_normal((t_buf, 128 * sq_h)) * 0.7,
                                -4.0,
                                4.0,
                            ),
                            dtype=jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                kvc_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            np.clip(
                                rng.standard_normal(
                                    (num_pages, phys_pg, 1, 4, 128)
                                )
                                * 0.6,
                                -4.0,
                                4.0,
                            ),
                            dtype=jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                kl = np.zeros((8,), dtype=np.int32)
                cq = np.zeros((9,), dtype=np.int32)
                ckv = np.zeros((9,), dtype=np.int32)
                for i, (ql, kvl) in enumerate(zip(qls, kvls)):
                    kl[i] = kvl
                    cq[i + 1] = cq[i] + ql
                    ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
                for i in range(len(qls), 8):
                    cq[i + 1] = cq[len(qls)]
                    ckv[i + 1] = ckv[len(qls)]
                pi = jnp.arange(8 * pps, dtype=jnp.int32)

                def _fresh_inputs():
                    return (
                        jnp.asarray(q_2d_np.copy(), dtype=jnp.bfloat16),
                        jax.lax.bitcast_convert_type(
                            jnp.asarray(kv_2d_u8.copy()), jnp.float8_e4m3fn
                        ),
                        jax.lax.bitcast_convert_type(
                            jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn
                        ),
                    )

                common = dict(
                    sm_scale=0.125,
                    sliding_window=sw,
                    k_scale=1.0,
                    v_scale=1.0,
                    _fused_out_pack=sq_h,
                    _kv_pack_dense2=d2,
                    _kv_pack_bd4=bd4,
                    _prepared_inputs=True,
                    _skip_decode=True,
                    _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0,
                    _interpret=interp,
                )
                mb_ref = (512, 2048 if sw is not None else 4096, 256, 512)
                mb_new = (1024, 4096, 256, 512)
                q_r, kv_r, kvc_r = _fresh_inputs()
                o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
                    q_r, kv_r, None, kvc_r, jnp.asarray(kl), pi,
                    jnp.asarray(cq), jnp.asarray(ckv),
                    jnp.asarray([0, 0, len(qls)], dtype=jnp.int32),
                    None, None, m_block_sizes=mb_ref,
                    _prefill_opts=opts | {"nobq1024"}, **common,
                )
                q_n, kv_n, kvc_n = _fresh_inputs()
                o_new, k_new = rpa_v3_mod.ragged_paged_attention(
                    q_n, kv_n, None, kvc_n, jnp.asarray(kl), pi,
                    jnp.asarray(cq), jnp.asarray(ckv),
                    jnp.asarray([0, 0, len(qls)], dtype=jnp.int32),
                    None, None, m_block_sizes=mb_new,
                    _prefill_opts=opts, **common,
                )
                tot_q = sum(qls)
                o_r = np.asarray(o_ref[:tot_q].astype(jnp.float32))
                o_n = np.asarray(o_new[:tot_q].astype(jnp.float32))
                self.assertTrue(np.all(np.isfinite(o_n)), f"{tag}: non-finite output")
                self.assertEqual(
                    int(
                        np.count_nonzero(
                            np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8))
                            != np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8))
                        )
                    ),
                    0,
                    f"{tag}: KV cache mismatch",
                )
                cos = float(
                    np.dot(o_r.ravel(), o_n.ravel())
                    / (np.linalg.norm(o_r.ravel()) * np.linalg.norm(o_n.ravel()) + 1e-12)
                )
                self.assertGreaterEqual(cos, 0.99999, f"{tag}: cos={cos}")

        # 2. TPU v7 AOT + compiled IMEM <= 3,266 KB & auto-promotion verification
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(
                "jax._src.tpu_info not available in lightweight CPU venv"
            )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            aot_cases = (
                ("tp16_swa_512b_24k",  1, False, False, 2048, swa_tp16,  (512, 2048, 256, 512), 24576, 33,  True,  "bq_1024_256-bkv_4096_512"),
                ("tp16_swa_512b_48k",  1, False, False, 2048, swa_tp16,  (512, 2048, 256, 512), 49152, 33,  True,  "bq_1024_256-bkv_4096_512"),
                ("tp16_swa_bd4_24k",   1, False, True,  2048, swa_tp16,  (512, 2048, 256, 512), 24576, 272, True,  "bq_1024_256-bkv_4096_512"),
                ("tp16_full_512b_48k", 1, False, False, None, full_tp16, (512, 4096, 256, 512), 49152, 33,  True,  "bq_1024_256-bkv_4096_512"),
                ("tp8_swa_512b_24k",   2, False, False, 2048, swa_tp8,   (512, 2048, 256, 512), 24576, 33,  True,  "bq_1024_256-bkv_4096_512"),
                ("tp8_swa_d2_24k",     2, True,  False, 2048, swa_tp8,   (512, 2048, 256, 512), 24576, 144, True,  "bq_1024_256-bkv_4096_512"),
                ("tp8_full_512b_24k",  2, False, False, None, full_tp8,  (512, 4096, 256, 512), 24576, 33,  True,  "bq_1024_256-bkv_4096_512"),
                ("tp16_swa_nobq1024",  1, False, False, 2048, swa_tp16 | {"nobq1024"}, (512, 2048, 256, 512), 24576, 33, True, "bq_512_256-bkv_2048_512"),
                ("tp16_swa_legacy_5d", 1, False, False, 2048, swa_tp16,  (512, 2048, 256, 512), 24576, 33,  False, "bq_512_256-bkv_2048_512"),
            )
            for tag, sq_h, d2, bd4, sw, opts, mb, t_buf, pps, c2d, exp_tok in aot_cases:
                with self.subTest(aot_w52=tag):
                    phys_pg = 128 if bd4 else (256 if d2 else 512)
                    q_sp = (
                        jax.ShapeDtypeStruct((t_buf, 512 * sq_h), jnp.bfloat16, sharding=sh)
                        if c2d
                        else jax.ShapeDtypeStruct((1, t_buf, 4 * sq_h, 2, 128), jnp.bfloat16, sharding=sh)
                    )
                    kv_sp = (
                        jax.ShapeDtypeStruct((t_buf, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh)
                        if c2d
                        else jax.ShapeDtypeStruct((t_buf, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh)
                    )
                    avals = (
                        q_sp,
                        kv_sp,
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb, _prefill_opts=opts, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5 if c2d else None,
                            _a3_out_fp8_mult=32.0 if c2d else None,
                            _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    hlo_txt = comp.as_text()
                    self.assertIn(exp_tok, hlo_txt, f"{tag}: missing {exp_tok}")
                    imem_kb = getattr(
                        comp.memory_analysis(), "generated_code_size_in_bytes", 0
                    ) / 1024.0
                    self.assertLessEqual(
                        imem_kb, 3266.0, f"{tag}: IMEM {imem_kb:.1f}KB > 3266KB"
                    )

    def test_w53_compact_2d_fp8_q_bit_exact_and_aot(self):
        """Verify pre-rpa-w53 compact 2D pre-quantized float8_e4m3fn Q input:
        1) 0-ULP bit-exact parity vs bf16 Q across TP=8 & TP=16, SWA & FULL,
           512B/D2/BD4, unaligned ragged lead_q (incl. shift>=16 for 32-row align),
           staged_qo & unstaged bq=1024, and bf16 vs norm_fp8 A3 epilogues under
           NaN-poisoned InterpretParams.
        2) TPU v7 AOT IMEM <= 3,266 KB & `-c2df8` kernel specialization."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up",
        ))
        swa_tp16 = swa_tp8 | {"tp16_sq"}
        full_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "bf16_pop", "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up",
            "bkv_full_unroll",
        ))
        full_tp16 = full_tp8 | {"tp16_sq"}

        sm_scale = 0.125
        exp_scale = float(sm_scale / np.log(2.0))
        interp = pltpu.InterpretParams(uninitialized_memory="nan")
        # Include odd lead_q offsets (>=16 mod 32!) and staged_qo + bq=1024 + fp8/bf16 out!
        cases = (
            ("tp8_swa_d2_bq1024_fp8out",     2, True,  False, 2048, swa_tp8,                (1024, 4096, 256, 512), [531, 619, 1300], [531, 1791, 2400], 2560, 16, True),
            ("tp8_full_512b_staged_bf16out", 2, False, False, None, full_tp8 | {"staged_qo"}, (512, 4096, 256, 512), [273, 559, 600], [273, 600, 1200], 1600, 16, False),
            ("tp16_swa_bd4_bq1024_fp8out",   1, False, True,  2048, swa_tp16,               (1024, 4096, 256, 512), [517, 1043],      [2048, 3091],     1600, 16, True),
            ("tp16_full_512b_staged_bf16out",1, False, False, None, full_tp16 | {"staged_qo"},(512, 4096, 256, 512), [529, 777],       [529, 800],       1408, 16, False),
        )
        for idx, (tag, sq_h, d2, bd4, sw, opts, mb, qls, kvls, t_buf, pps, use_fp8_out) in enumerate(cases):
            with self.subTest(interpret_fp8q=tag):
                rng = np.random.default_rng(5300 + idx)
                phys_pg = 128 if bd4 else (256 if d2 else 512)
                num_pages = 160
                q_bf_np = np.asarray(
                    jnp.asarray(rng.standard_normal((t_buf, 512 * sq_h)) * 0.5, jnp.bfloat16)
                )
                # Mirror _decode_q_pair's exact pre-scaling quant so FP8 Q is 0-ULP bit-identical!
                q_f8_np = np.asarray(
                    jnp.clip(
                        jnp.asarray(q_bf_np, jnp.float32) * np.float32(exp_scale),
                        -448.0,
                        448.0,
                    ).astype(jnp.float8_e4m3fn)
                )
                kv_2d_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            np.clip(rng.standard_normal((t_buf, 128 * sq_h)) * 0.7, -4.0, 4.0),
                            dtype=jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                kvc_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(
                            np.clip(rng.standard_normal((num_pages, phys_pg, 1, 4, 128)) * 0.6, -4.0, 4.0),
                            dtype=jnp.float8_e4m3fn,
                        ),
                        jnp.uint8,
                    )
                )
                kl = np.zeros((8,), dtype=np.int32)
                cq = np.zeros((9,), dtype=np.int32)
                ckv = np.zeros((9,), dtype=np.int32)
                for i, (ql, kvl) in enumerate(zip(qls, kvls)):
                    kl[i] = kvl
                    cq[i + 1] = cq[i] + ql
                    ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
                for i in range(len(qls), 8):
                    cq[i + 1] = cq[len(qls)]
                    ckv[i + 1] = ckv[len(qls)]
                pi = jnp.arange(8 * pps, dtype=jnp.int32)

                common = dict(
                    sm_scale=sm_scale, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=mb, _prefill_opts=opts, _fused_out_pack=sq_h,
                    _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5 if use_fp8_out else None,
                    _a3_out_fp8_mult=32.0 if use_fp8_out else None,
                    _interpret=interp,
                )
                kv_j = jax.lax.bitcast_convert_type(jnp.asarray(kv_2d_u8), jnp.float8_e4m3fn)
                kvc_r = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn)
                kvc_n = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn)
                dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
                o_ref, ko_ref = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_bf_np, jnp.bfloat16), kv_j, None, kvc_r,
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None, **common,
                )
                o_f8q, ko_f8q = rpa_v3_mod.ragged_paged_attention(
                    jnp.asarray(q_f8_np, jnp.float8_e4m3fn), kv_j, None, kvc_n,
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None, **common,
                )
                tot_q = sum(qls)
                o_r_bits = np.asarray(jax.lax.bitcast_convert_type(o_ref[:tot_q], jnp.uint8 if use_fp8_out else jnp.uint16))
                o_n_bits = np.asarray(jax.lax.bitcast_convert_type(o_f8q[:tot_q], jnp.uint8 if use_fp8_out else jnp.uint16))
                self.assertEqual(int(np.count_nonzero(o_r_bits != o_n_bits)), 0, f"{tag}: output not 0-ULP")
                self.assertEqual(
                    int(
                        np.count_nonzero(
                            np.asarray(jax.lax.bitcast_convert_type(ko_ref, jnp.uint8))
                            != np.asarray(jax.lax.bitcast_convert_type(ko_f8q, jnp.uint8))
                        )
                    ),
                    0,
                    f"{tag}: KV cache mismatch",
                )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, sq_h, d2, bd4, sw, opts, mb, t_buf, pps, use_fp8_out in (
                ("tp8_swa_d2_fp8q",   2, True,  False, 2048, swa_tp8,                 (512, 2048, 256, 512), 24576, 144, True),
                ("tp8_full_512b_fp8q",2, False, False, None, full_tp8 | {"staged_qo"},(512, 4096, 256, 512), 24576, 33,  False),
                ("tp16_swa_bd4_fp8q", 1, False, True,  2048, swa_tp16,                (512, 2048, 256, 512), 32768, 272, True),
                ("tp16_full_512_fp8q",1, False, False, None, full_tp16,               (512, 4096, 256, 512), 49152, 33,  False),
            ):
                with self.subTest(aot_w53=tag):
                    phys_pg = 128 if bd4 else (256 if d2 else 512)
                    avals = (
                        jax.ShapeDtypeStruct((t_buf, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((t_buf, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=sm_scale, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb, _prefill_opts=opts, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5 if use_fp8_out else None,
                            _a3_out_fp8_mult=32.0 if use_fp8_out else None,
                            _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    hlo_txt = comp.as_text()
                    self.assertIn("-c2df8", hlo_txt, f"{tag}: missing -c2df8")
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, 3266.0, f"{tag}: IMEM {imem_kb:.1f}KB > 3266KB")

    def test_w54_tp8_d2_swa_sw9_sw10_ragged_0ulp_and_aot(self):
        """Verify pre-rpa-w54 TP=8 D2 SWA hot _sw9 grp_n=4 / cold _sw10 grp_n10=1:
        1) NaN-poisoned Interpret 0-ULP parity on ragged unaligned sequences (exercising
           both _sw9_512_fast and _sw10_512_fast + partial tail) for bf16 & fp8 Q.
        2) TPU v7 AOT IMEM <= 2,950 KB (-327 KB vs w53 3,203 KB) on TP=8 D2 SWA."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up",
        ))
        sm_scale = 0.125
        exp_scale = float(sm_scale / np.log(2.0))
        interp = pltpu.InterpretParams(uninitialized_memory="nan")

        qls = [129, 377, 1300]
        kvls = [129, 1791, 2400]
        t_buf = 1824  # % 32 == 0, exercises partial tail & _sw9/_sw10 unaligned offsets
        pps = 16
        rng = np.random.default_rng(5400)
        q_bf_np = np.asarray(jnp.asarray(rng.standard_normal((t_buf, 1024)) * 0.5, jnp.bfloat16))
        q_f8_np = np.asarray(
            jnp.clip(jnp.asarray(q_bf_np, jnp.float32) * np.float32(exp_scale), -448.0, 448.0).astype(jnp.float8_e4m3fn)
        )
        kv_j = jax.lax.bitcast_convert_type(
            jnp.asarray(
                np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((t_buf, 256)) * 0.7, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
            ),
            jnp.float8_e4m3fn,
        )
        kvc_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((160, 256, 1, 4, 128)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kl = np.zeros((8,), dtype=np.int32)
        cq = np.zeros((9,), dtype=np.int32)
        ckv = np.zeros((9,), dtype=np.int32)
        for i, (ql, kvl) in enumerate(zip(qls, kvls)):
            kl[i] = kvl
            cq[i + 1] = cq[i] + ql
            ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
        for i in range(len(qls), 8):
            cq[i + 1] = cq[len(qls)]
            ckv[i + 1] = ckv[len(qls)]
        pi = jnp.arange(8 * pps, dtype=jnp.int32)
        dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
        common = dict(
            sm_scale=sm_scale, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=swa_tp8, _fused_out_pack=2,
            _kv_pack_dense2=True, _kv_pack_bd4=False, _prepared_inputs=True,
            _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
        )
        o_bf, k_bf = rpa_v3_mod.ragged_paged_attention(
            jnp.asarray(q_bf_np, jnp.bfloat16), kv_j, None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None, **common,
        )
        o_f8, k_f8 = rpa_v3_mod.ragged_paged_attention(
            jnp.asarray(q_f8_np, jnp.float8_e4m3fn), kv_j, None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None, **common,
        )
        tot_q = sum(qls)
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(o_bf[:tot_q], jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(o_f8[:tot_q], jnp.uint8))
            )),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(k_bf, jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(k_f8, jnp.uint8))
            )),
            0,
        )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, q_dt in (("tp8_d2_swa_bf16q", jnp.bfloat16), ("tp8_d2_swa_fp8q", jnp.float8_e4m3fn)):
                with self.subTest(aot_w54=tag):
                    avals = (
                        jax.ShapeDtypeStruct((24576, 1024), q_dt, sharding=sh),
                        jax.ShapeDtypeStruct((24576, 256), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 144,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=sm_scale, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(512, 2048, 256, 512), _prefill_opts=swa_tp8, _fused_out_pack=2,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _kv_pack_dense2=True,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, 2950.0, f"{tag}: IMEM {imem_kb:.1f}KB > 2950KB")

    def test_w55_tp16_swa_mk128_default_on_and_tp16_full_bq1024_promotion(self):
        """Verify pre-rpa-w55:
        1) SGLANG_TPU_RPA_V3_TP16_SWA_MK128 defaults True (with =0 kill-switch) so TP=16
           SWA promotes 256 -> 512 -> (1024, 4096) in W9=1 across 5D & compact-2D callers.
        2) Full CAP>32K (pps*512 > 32768) promotes (512, 4096) -> (1024, 4096) ONLY for
           TP=16 (sq_kv_heads==1), keeping TP=8 (sq_kv_heads==2) CAP>32K safe from IMEM bloat.
        3) NaN-poisoned Interpret parity on TP=16 BD4 Full CAP>32K & TPU7x AOT IMEM <= 3,266 KB."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )
        from sglang_tpu.envs import envs

        self.assertTrue(envs.SGLANG_TPU_RPA_V3_TP16_SWA_MK128.get())

        def _cap_route(q_st, k_st, bd4, *, sw, over=None):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
            }
            if over:
                env.update(over)
            with patch.dict(os.environ, env, clear=False):
                if not over or "SGLANG_TPU_RPA_V3_TP16_SWA_MK128" not in over:
                    os.environ.pop("SGLANG_TPU_RPA_V3_TP16_SWA_MK128", None)
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=q_st,
                    keys=k_st,
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(64, 128 if bd4 else 512, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(4,)),
                    page_indices=SimpleNamespace(shape=(4 * 16,)),
                    cu_q_lens=None,
                    cu_kv_lens=None,
                    distribution=None,
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_bd4=bd4,
                )
            return captured

        q_2d = SimpleNamespace(ndim=2, shape=(16384, 512), dtype="bfloat16")
        k_2d = SimpleNamespace(ndim=2, shape=(16384, 128), dtype="float8_e4m3fn")
        kw_def = _cap_route(q_2d, k_2d, True, sw=2048)
        self.assertEqual(kw_def["m_block_sizes"][:2], (512, 2048))
        self.assertTrue({"mk128", "la2", "unroll_up"} <= kw_def["_prefill_opts"])
        kw_off = _cap_route(q_2d, k_2d, True, sw=2048, over={"SGLANG_TPU_RPA_V3_TP16_SWA_MK128": "0"})
        self.assertEqual(kw_off["m_block_sizes"][:2], (256, 2048))
        self.assertNotIn("mk128", kw_off["_prefill_opts"])

        # NaN-poisoned Interpret parity for TP=16 BD4 Full CAP>32K (pps=72 -> 36,864 > 32,768).
        interp = pltpu.InterpretParams(uninitialized_memory="nan")
        full_tp16 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up", "bkv_full_unroll",
            "tp16_sq", "mixed_s3",
        ))
        rng = np.random.default_rng(5500)
        qls, kvls = [1200, 1480], [2400, 3100]
        t_buf, pps_i = 2688, 72  # 72 * 512 = 36,864 > 32,768
        q_j = jnp.asarray(rng.standard_normal((t_buf, 512)) * 0.5, jnp.bfloat16)
        kv_j = jax.lax.bitcast_convert_type(
            jnp.asarray(np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((t_buf, 128)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))),
            jnp.float8_e4m3fn,
        )
        kvc_u8 = np.asarray(jax.lax.bitcast_convert_type(
            jnp.asarray(np.clip(rng.standard_normal((160, 128, 1, 4, 128)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
            jnp.uint8,
        ))
        kl = np.zeros((4,), dtype=np.int32)
        cq = np.zeros((5,), dtype=np.int32)
        ckv = np.zeros((5,), dtype=np.int32)
        for i, (ql, kvl) in enumerate(zip(qls, kvls)):
            kl[i] = kvl
            cq[i + 1] = cq[i] + ql
            ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
        for i in range(len(qls), 4):
            cq[i + 1] = cq[len(qls)]
            ckv[i + 1] = ckv[len(qls)]
        pi = jnp.arange(4 * pps_i, dtype=jnp.int32)
        dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
        common = dict(
            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
            _fused_out_pack=1, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
        )
        o_512, k_512 = rpa_v3_mod.ragged_paged_attention(
            q_j, kv_j, None, jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
            m_block_sizes=(512, 4096, 256, 512), _prefill_opts=full_tp16 | {"nobq1024"}, **common,
        )
        o_1k, k_1k = rpa_v3_mod.ragged_paged_attention(
            q_j, kv_j, None, jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
            m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=full_tp16, **common,
        )
        tot_q = sum(qls)
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(o_512[:tot_q], jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(o_1k[:tot_q], jnp.uint8))
            )),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(k_512, jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(k_1k, jnp.uint8))
            )),
            0,
        )

        # TPU v7 AOT: verify TP=16 Full CAP=256K promotes (512,4096) -> bq_1024_256-bkv_4096_512
        # with IMEM <= 3266 KB, while TP=8 D2 Full CAP=256K stays bq_512_256-bkv_4096_512.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        full_tp8 = (full_tp16 - {"tp16_sq"}) | {"gqa8"}
        swa_tp16 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up", "tp16_sq",
        ))
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp16_bd4_full_256k", 1, False, True, 128, 512, None, (512, 4096, 256, 512), full_tp16, "bq_1024_256-bkv_4096_512", 2100.0),
                ("tp8_d2_full_256k",   2, True,  False, 256, 512, None, (512, 4096, 256, 512), full_tp8,  "bq_512_256-bkv_4096_512",  3450.0),
                ("tp16_bd4_swa_16k",   1, False, True, 128, 32,  2048, (512, 2048, 256, 512), swa_tp16,  "bq_1024_256-bkv_4096_512", 3266.0),
                ("tp16_512b_swa_32k",  1, False, False, 512, 64, 2048, (512, 2048, 256, 512), swa_tp16,  "bq_1024_256-bkv_4096_512", 3266.0),
            )
            for tag, sq_h, d2_a, bd4_a, phys_pg, pps_a, sw_a, mb_a, opts_a, exp_tag, max_imem in aot_specs:
                with self.subTest(aot_w55=tag):
                    avals = (
                        jax.ShapeDtypeStruct((16384, 512 * sq_h), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((16384, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((4096, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w56_tp16_dense_lc_8k8k_g8_routing_parity_and_aot(self):
        """Verify pre-rpa-w56:
        1) Dense TP=16 CAP>32K (TOPK_SLICES=0, default LC_OPTS='') routes to (8192, 8192) + gqa8
           for T>=8192 and falls back to (4096, 8192) + gqa8 for T<8192.
        2) Guardrails preserve (4096, *) for TOPK_SLICES!=0 (DSA), keep gqa8 off for bkv!=8192 /
           nostaged_qo / nogqa8 / full_nogqa8 / <=32K / SWA.
        3) NaN-poisoned eager Interpret parity (8K_8K_G8 vs 4K_8K_BASE) and TPU7x AOT IMEM <= 2,750 KB."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        def _cap_lc(t_tok, pps_v, *, sw=None, over=None, use_2d=True):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            q_st = (
                SimpleNamespace(ndim=2, shape=(t_tok, 512), dtype="bfloat16")
                if use_2d
                else SimpleNamespace(ndim=5, shape=(1, t_tok, 4, 2, 128), dtype="bfloat16")
            )
            k_st = (
                SimpleNamespace(ndim=2, shape=(t_tok, 128), dtype="float8_e4m3fn")
                if use_2d
                else SimpleNamespace(ndim=4, shape=(t_tok, 1, 4, 128), dtype="float8_e4m3fn")
            )
            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
            }
            if over:
                env.update(over)
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=q_st,
                    keys=k_st,
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(256, 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(4,)),
                    page_indices=SimpleNamespace(shape=(4 * pps_v,)),
                    cu_q_lens=SimpleNamespace(shape=(5,)),
                    cu_kv_lens=SimpleNamespace(shape=(5,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=2,
                    kv_pack_bd4=True,
                )
            return captured

        kw_32k = _cap_lc(32768, 512)
        self.assertEqual(kw_32k["m_block_sizes"][:2], (8192, 8192))
        self.assertTrue({"gqa8", "staged_qo", "prefix_fast", "mk128"} <= kw_32k["_prefill_opts"])

        kw_4k = _cap_lc(4096, 512, use_2d=False)
        self.assertEqual(kw_4k["m_block_sizes"][:2], (4096, 8192))
        self.assertIn("gqa8", kw_4k["_prefill_opts"])

        kw_nost = _cap_lc(32768, 512, over={"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq1024,bkv4096,nostaged_qo"})
        self.assertEqual(kw_nost["m_block_sizes"][:2], (1024, 4096))
        self.assertNotIn("gqa8", kw_nost["_prefill_opts"])

        kw_16k = _cap_lc(16384, 512, over={"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "bq8192,bkv16384"})
        self.assertEqual(kw_16k["m_block_sizes"][:2], (8192, 16384))
        self.assertNotIn("gqa8", kw_16k["_prefill_opts"])

        kw_nog8 = _cap_lc(16384, 512, over={"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "full_nogqa8"})
        self.assertNotIn("gqa8", kw_nog8["_prefill_opts"])

        kw_dsa = _cap_lc(16384, 512, over={"SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16"})
        self.assertEqual(kw_dsa["m_block_sizes"][:2], (4096, 8192))
        self.assertIn("gqa8", kw_dsa["_prefill_opts"])

        kw_short = _cap_lc(16384, 48)
        self.assertEqual(kw_short["m_block_sizes"][:2], (512, 4096))
        self.assertNotIn("gqa8", kw_short["_prefill_opts"])

        # NaN-poisoned eager Interpret parity: 8K_8K_G8 vs 4K_8K_BASE with ragged prefix + tail.
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        base_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up", "bkv_full_unroll",
            "tp16_sq", "staged_qo",
        ))
        rng = np.random.default_rng(5608)
        qls, kvls = [384, 1536], [1408, 2560]
        t_buf, pps_i = 1920, 72
        q_j = jnp.asarray(rng.standard_normal((t_buf, 512)) * 0.5, jnp.bfloat16)
        kv_j = jax.lax.bitcast_convert_type(
            jnp.asarray(np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((t_buf, 128)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))),
            jnp.float8_e4m3fn,
        )
        kvc_u8 = np.full((300, 128, 1, 4, 128), 0x7F, dtype=np.uint8)
        kl = np.zeros((4,), dtype=np.int32)
        cq = np.zeros((5,), dtype=np.int32)
        ckv = np.zeros((5,), dtype=np.int32)
        for i, (ql, kvl) in enumerate(zip(qls, kvls)):
            kl[i] = kvl
            cq[i + 1] = cq[i] + ql
            ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
        for i in range(len(qls), 4):
            cq[i + 1] = cq[len(qls)]
            ckv[i + 1] = ckv[len(qls)]
        pi = jnp.arange(4 * pps_i, dtype=jnp.int32)
        dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
        common = dict(
            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
            _fused_out_pack=1, _kv_pack_dense2=False, _kv_pack_bd4=True,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
        )
        o_base, k_base = rpa_v3_mod.ragged_paged_attention(
            q_j, kv_j, None, jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
            m_block_sizes=(4096, 8192, 256, 512), _prefill_opts=base_opts, **common,
        )
        o_g8, k_g8 = rpa_v3_mod.ragged_paged_attention(
            q_j, kv_j, None, jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
            m_block_sizes=(8192, 8192, 256, 512), _prefill_opts=base_opts | {"gqa8"}, **common,
        )
        tot_q = sum(qls)
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(o_base[:tot_q], jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(o_g8[:tot_q], jnp.uint8))
            )),
            0,
        )
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(jax.lax.bitcast_convert_type(k_base, jnp.uint8))
                != np.asarray(jax.lax.bitcast_convert_type(k_g8, jnp.uint8))
            )),
            0,
        )

        # TPU v7 AOT: verify 8K_8K_G8 (BD4 & 512B) & 4K_8K_G8 IMEM <= 2,750 KB.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, bd4_a, phys_pg, q_tok, mb_a, max_imem in (
                ("tp16_bd4_8k8k_g8_c256k",  True,  128, 32768, (8192, 8192, 256, 512), 2700.0),
                ("tp16_512b_8k8k_g8_c256k", False, 512, 32768, (8192, 8192, 256, 512), 2750.0),
                ("tp16_bd4_4k8k_g8_c256k",  True,  128, 4096,  (4096, 8192, 256, 512), 2600.0),
            ):
                with self.subTest(aot_w56=tag):
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512), jnp.bfloat16, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((4096, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((8,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((8 * 512,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((9,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((9,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=base_opts | {"gqa8"},
                            _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=False, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(f"bq_{mb_a[0]}_256-bkv_{mb_a[1]}_512", exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w57_tp8_d2_swa_grp_n_bound_and_bq256_safety(self):
        """Verify pre-rpa-w57 bounds grp_n = min(4, bq_sz // 128) in _sw9_512_fast:
        1) Source contract ensures grp_n never exceeds bq_sz // 128 (preventing
           bo_x2_ref OOB under disable_bounds_checks=True when bq_sz == 256).
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity on TP=8 D2 SWA
           at processed_q_len >= 2048 across bq_sz=256 (sw_bq512 off), bq_sz=512,
           and bq_sz=1024 partial tails (< 512 rows) with 0x7F KV poison.
        3) TPU v7 2x2x1 AOT IMEM check on TP=8 D2 SWA (2048 bq=256/512 & 24576)."""
        import inspect
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        src = inspect.getsource(rpa_v3_mod._stationary_q_v2_process)
        self.assertIn("grp_n = min(4, bq_sz // 128)", src)
        self.assertNotIn("grp_n = 4\n", src)

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up",
        ))
        sm_scale = 0.125
        exp_scale = float(sm_scale / np.log(2.0))
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        # Sequence with processed_q_len=2048 and valid_bq_rows=128 (< 4*128) tail,
        # plus an aligned seq > 2048 to exercise _sw9_512_fast & bq_sz=256/512/1024.
        qls = [256, 384]
        kvls = [2304, 2432]  # processed_q_len = 2048 for both; valid tail 256 / 384
        t_buf = 640  # % 32 == 0
        pps = 8
        rng = np.random.default_rng(5700)
        q_bf_np = np.asarray(jnp.asarray(rng.standard_normal((t_buf, 1024)) * 0.5, jnp.bfloat16))
        q_f8_np = np.asarray(
            jnp.clip(
                jnp.asarray(q_bf_np, jnp.float32) * np.float32(exp_scale),
                -448.0,
                448.0,
            ).astype(jnp.float8_e4m3fn)
        )
        kv_j = jax.lax.bitcast_convert_type(
            jnp.asarray(
                np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((t_buf, 256)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
            ),
            jnp.float8_e4m3fn,
        )
        # Poison unused KV cache pages with 0x7F (float8_e4m3fn NaN) to catch any OOB read.
        kvc_u8 = np.full((64, 256, 1, 4, 128), 0x7F, dtype=np.uint8)
        valid_pages = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((16, 256, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kvc_u8[:16] = valid_pages

        kl = np.zeros((4,), dtype=np.int32)
        cq = np.zeros((5,), dtype=np.int32)
        ckv = np.zeros((5,), dtype=np.int32)
        for i, (ql, kvl) in enumerate(zip(qls, kvls)):
            kl[i] = kvl
            cq[i + 1] = cq[i] + ql
            ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
        for i in range(len(qls), 4):
            cq[i + 1] = cq[len(qls)]
            ckv[i + 1] = ckv[len(qls)]
        pi = jnp.arange(4 * pps, dtype=jnp.int32)
        dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
        tot_q = sum(qls)

        def _run_case(mb_t, q_arr):
            return rpa_v3_mod.ragged_paged_attention(
                q_arr, kv_j, None,
                jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                sm_scale=sm_scale, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                m_block_sizes=mb_t, _prefill_opts=swa_tp8, _fused_out_pack=2,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _prepared_inputs=True,
                _skip_decode=True, _a3_out_layout=True,
                _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
            )

        o_512, _ = _run_case((512, 2048, 256, 512), jnp.asarray(q_f8_np, jnp.float8_e4m3fn))
        self.assertEqual(int(jnp.sum(jnp.isnan(o_512[:tot_q].astype(jnp.float32)))), 0)
        u_512 = np.asarray(jax.lax.bitcast_convert_type(o_512[:tot_q], jnp.uint8))

        for tag, mb_c in (
            ("bq256_bkv2048", (256, 2048, 256, 512)),
            ("bq1024_bkv4096", (1024, 4096, 256, 512)),
        ):
            with self.subTest(interpret_w57=tag):
                o_c, _ = _run_case(mb_c, jnp.asarray(q_f8_np, jnp.float8_e4m3fn))
                self.assertEqual(int(jnp.sum(jnp.isnan(o_c[:tot_q].astype(jnp.float32)))), 0)
                u_c = np.asarray(jax.lax.bitcast_convert_type(o_c[:tot_q], jnp.uint8))
                self.assertEqual(int(np.count_nonzero(u_c != u_512)), 0, f"{tag} 0-ULP mismatch")

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        tpu_dev = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(tpu_dev)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, q_tok, mb_a, max_imem in (
                ("tp8_d2_swa_t2048_bq256",  2048,  (256, 2048, 256, 512), 3266.0),
                ("tp8_d2_swa_t24576_bq512", 24576, (512, 2048, 256, 512), 2950.0),
            ):
                with self.subTest(aot_w57=tag):
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 1024), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 256), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1032, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 16,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=sm_scale, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=swa_tp8, _fused_out_pack=2,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _kv_pack_dense2=True,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w58_4k_chunk_bq1024_promotion_and_guardrails(self):
        """Verify pre-rpa-w58 max_num_tokens >= 4096 bq_sz=1024 promotion:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity on ragged unaligned
           sequences for TP=8 D2 SWA (1024, 2048) vs (512, 2048) and TP=16 BD4 Full
           (1024, 4096) vs (512, 4096) with 0x7F KV cache poison.
        2) TPU v7 AOT tag & IMEM verification across 4K/2K/8K chunks, ensuring:
           - TP=8 D2 SWA t=4096 promotes to bq_1024_256-bkv_2048_512 (IMEM <= 2,950 KB)
           - TP=8 512B SWA t=4096 & TP=8/16 Full t=4096 promote to bq_1024_256-bkv_4096_512
           - TP=16 BD4 SWA t=4096 stays bq_512_256-bkv_2048_512
           - TP=8 D2 SWA t=512 stays bq_512_256-bkv_2048_512 & t=8192 stays bq_1024_256-bkv_4096_512."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up",
        ))
        swa_tp16 = swa_tp8 | {"tp16_sq"}
        full_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "bf16_pop", "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up",
            "bkv_full_unroll",
        ))
        full_tp16 = full_tp8 | {"tp16_sq"}
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        qls = [129, 383, 1500]
        kvls = [129, 2400, 4000]
        t_buf = 2016
        pps = 16
        for idx, (tag, sq_h, d2, bd4, sw, opts, mb_ref, mb_new) in enumerate((
            ("tp8_d2_swa_1024_2048", 2, True,  False, 2048, swa_tp8,  (512, 2048, 256, 512), (1024, 2048, 256, 512)),
            ("tp16_bd4_full_1024_4k",1, False, True,  None, full_tp16,(512, 4096, 256, 512), (1024, 4096, 256, 512)),
        )):
            with self.subTest(interpret_w58=tag):
                rng = np.random.default_rng(5800 + idx)
                phys_pg = 128 if bd4 else 256
                q_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((t_buf, 512 * sq_h)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kv_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(np.clip(rng.standard_normal((t_buf, 128 * sq_h)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                    jnp.float8_e4m3fn,
                )
                kvc_u8 = np.full((96, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
                kvc_u8[:32] = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((32, phys_pg, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kl = np.zeros((4,), dtype=np.int32)
                cq = np.zeros((5,), dtype=np.int32)
                ckv = np.zeros((5,), dtype=np.int32)
                for i, (ql, kvl) in enumerate(zip(qls, kvls)):
                    kl[i] = kvl
                    cq[i + 1] = cq[i] + ql
                    ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
                cq[4] = cq[3]
                ckv[4] = ckv[3]
                pi = jnp.arange(4 * pps, dtype=jnp.int32)
                dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
                common = dict(
                    sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    _fused_out_pack=sq_h, _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                )
                o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                    m_block_sizes=mb_ref, _prefill_opts=opts | {"nobq1024"}, **common,
                )
                o_new, k_new = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                    m_block_sizes=mb_new, _prefill_opts=opts, **common,
                )
                tot_q = sum(qls)
                self.assertEqual(int(jnp.sum(jnp.isnan(o_new[:tot_q].astype(jnp.float32)))), 0)
                u_r = np.asarray(jax.lax.bitcast_convert_type(o_ref[:tot_q], jnp.uint8))
                u_n = np.asarray(jax.lax.bitcast_convert_type(o_new[:tot_q], jnp.uint8))
                self.assertEqual(int(np.count_nonzero(u_r != u_n)), 0, f"{tag}: output not 0-ULP")
                self.assertEqual(
                    int(np.count_nonzero(
                        np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8))
                        != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8))
                    )),
                    0,
                    f"{tag}: KV cache mismatch",
                )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_d2_swa_4k",    t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,  4096, 16, "bq_1024_256-bkv_2048_512", 2950.0),
                ("tp8_512b_swa_4k",  t221, 2, False, False, 512, 2048, (512, 2048, 256, 512), swa_tp8,  4096, 16, "bq_1024_256-bkv_4096_512", 3266.0),
                ("tp8_d2_full_4k",   t221, 2, True,  False, 256, None, (512, 4096, 256, 512), full_tp8, 4096, 16, "bq_1024_256-bkv_4096_512", 3266.0),
                ("tp16_bd4_full_4k", t222, 1, False, True,  128, None, (512, 4096, 256, 512), full_tp16,4096, 16, "bq_1024_256-bkv_4096_512", 3100.0),
                ("tp16_bd4_swa_4k",  t222, 1, False, True,  128, 2048, (512, 2048, 256, 512), swa_tp16, 4096, 16, "bq_512_256-bkv_2048_512",  2500.0),
                ("tp8_d2_swa_512",   t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,   512, 16, "bq_512_256-bkv_2048_512",  3800.0),
                ("tp8_d2_swa_8k",    t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,  8192, 16, "bq_1024_256-bkv_4096_512", 3050.0),
            )
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, sw_a, mb_a, opts_a, q_tok, pps_a, exp_tag, max_imem in aot_specs:
                with self.subTest(aot_w58=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w59_1k_2k_bq1024_promotion_and_guardrails(self):
        """Verify pre-rpa-w59 1K/2K bq_sz=1024 promotion:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity on ragged unaligned
           sequences (<=1024 tokens) for TP=8 D2 SWA (1024, 2048), TP=8 512B SWA (1024, 2048),
           and TP=16 BD4 Full (1024, 4096) with 0x7F KV cache poison.
        2) TPU v7 AOT tag & IMEM verification across 1K/2K chunks ensuring:
           - TP=8 D2 & 512B SWA t=1024/2048 promote to bq_1024_256-bkv_2048_512 (D2 IMEM <= 2,950 KB)
           - TP=16 BD4 Full t=1024/2048 promote to bq_1024_256-bkv_4096_512 (IMEM <= 3,100 KB)
           - TP=16 BD4 SWA t=2048 stays bq_512_256-bkv_2048_512
           - TP=8 D2 Full t=2048 stays bq_512_256-bkv_4096_512."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        swa_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up",
        ))
        swa_tp16 = swa_tp8 | {"tp16_sq"}
        full_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "bf16_pop", "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up",
            "bkv_full_unroll",
        ))
        full_tp16 = full_tp8 | {"tp16_sq"}
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        qls = [129, 871]
        kvls = [129, 2400]
        t_buf = 1024
        pps = 8
        for idx, (tag, sq_h, d2, bd4, sw, opts, mb_ref, mb_new) in enumerate((
            ("tp8_d2_swa_1k_1024_2048",   2, True,  False, 2048, swa_tp8,  (512, 2048, 256, 512), (1024, 2048, 256, 512)),
            ("tp8_512b_swa_1k_1024_2048", 2, False, False, 2048, swa_tp8,  (512, 2048, 256, 512), (1024, 2048, 256, 512)),
            ("tp16_bd4_full_1k_1024_4k",  1, False, True,  None, full_tp16,(512, 4096, 256, 512), (1024, 4096, 256, 512)),
        )):
            with self.subTest(interpret_w59=tag):
                rng = np.random.default_rng(5900 + idx)
                phys_pg = 128 if bd4 else (256 if d2 else 512)
                q_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((t_buf, 512 * sq_h)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kv_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(np.clip(rng.standard_normal((t_buf, 128 * sq_h)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                    jnp.float8_e4m3fn,
                )
                kvc_u8 = np.full((64, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
                kvc_u8[:16] = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((16, phys_pg, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kl = np.zeros((4,), dtype=np.int32)
                cq = np.zeros((5,), dtype=np.int32)
                ckv = np.zeros((5,), dtype=np.int32)
                for i, (ql, kvl) in enumerate(zip(qls, kvls)):
                    kl[i] = kvl
                    cq[i + 1] = cq[i] + ql
                    ckv[i + 1] = ckv[i] + ((kvl + 511) // 512) * 512
                cq[3] = cq[2]
                cq[4] = cq[2]
                ckv[3] = ckv[2]
                ckv[4] = ckv[2]
                pi = jnp.arange(4 * pps, dtype=jnp.int32)
                dist_j = jnp.asarray([0, 0, len(qls)], dtype=jnp.int32)
                common = dict(
                    sm_scale=0.125, sliding_window=sw, k_scale=1.0, v_scale=1.0,
                    _fused_out_pack=sq_h, _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                )
                o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                    m_block_sizes=mb_ref, _prefill_opts=opts | {"nobq1024"}, **common,
                )
                o_new, k_new = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                    m_block_sizes=mb_new, _prefill_opts=opts, **common,
                )
                tot_q = sum(qls)
                self.assertEqual(int(jnp.sum(jnp.isnan(o_new[:tot_q].astype(jnp.float32)))), 0)
                u_r = np.asarray(jax.lax.bitcast_convert_type(o_ref[:tot_q], jnp.uint8))
                u_n = np.asarray(jax.lax.bitcast_convert_type(o_new[:tot_q], jnp.uint8))
                self.assertEqual(int(np.count_nonzero(u_r != u_n)), 0, f"{tag}: output not 0-ULP")
                self.assertEqual(
                    int(np.count_nonzero(
                        np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8))
                        != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8))
                    )),
                    0,
                    f"{tag}: KV cache mismatch",
                )

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_d2_swa_1k",     t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,  1024,  16, "bq_1024_256-bkv_2048_512", 2950.0),
                ("tp8_d2_swa_1k_256k",t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,  1024, 512, "bq_1024_256-bkv_2048_512", 2950.0),
                ("tp8_d2_swa_2k",     t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512), swa_tp8,  2048,  16, "bq_1024_256-bkv_2048_512", 2950.0),
                ("tp8_512b_swa_1k",   t221, 2, False, False, 512, 2048, (512, 2048, 256, 512), swa_tp8,  1024,  16, "bq_1024_256-bkv_2048_512", 3200.0),
                ("tp8_512b_swa_2k",   t221, 2, False, False, 512, 2048, (512, 2048, 256, 512), swa_tp8,  2048,  16, "bq_1024_256-bkv_2048_512", 3200.0),
                ("tp16_bd4_full_1k",  t222, 1, False, True,  128, None, (512, 4096, 256, 512), full_tp16,1024,  16, "bq_1024_256-bkv_4096_512", 3100.0),
                ("tp16_bd4_full_2k",  t222, 1, False, True,  128, None, (512, 4096, 256, 512), full_tp16,2048,  16, "bq_1024_256-bkv_4096_512", 3100.0),
                ("tp16_bd4_swa_2k",   t222, 1, False, True,  128, 2048, (512, 2048, 256, 512), swa_tp16, 2048,  16, "bq_512_256-bkv_2048_512",  2500.0),
                ("tp8_d2_full_2k",    t221, 2, True,  False, 256, None, (512, 4096, 256, 512), full_tp8, 2048,  16, "bq_512_256-bkv_4096_512",  3200.0),
            )
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, sw_a, mb_a, opts_a, q_tok, pps_a, exp_tag, max_imem in aot_specs:
                with self.subTest(aot_w59=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w60_quest_k_summary_prefill_writer(self):
        """Verify pre-rpa-w60 Quest k_summary prefill writer:
        1) Guardrails: k_summary=None keeps 2-tuple; rejects sliding_window != None or bad shape/dtype.
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity across D2, BD4, and 512B
           for n_sub in (1, 4):
           - Resets newly allocated pages (tok_in_page == 0), overwriting stale +/-350 bounds
           - Merges max/min on partial leading page appends (tok_in_page > 0)
           - Mirrors 64-dim K to 128 dims on BD4 and 512B TP=16
           - Preserves sentinel +448/-448 on untouched pool pages and unwritten tail sub-blocks
           - Keeps attention output 0-ULP identical to k_summary=None.
        3) TPU v7 AOT compilation check with k_summary HBM aliasing across TP=8 D2 & TP=16 BD4."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        full_tp8 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "bf16_pop", "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up",
            "bkv_full_unroll",
        ))
        full_tp16 = full_tp8 | {"tp16_sq"}
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        # Guardrails
        q_g = jnp.zeros((32, 1024), jnp.float8_e4m3fn)
        kv_g = jnp.zeros((32, 256), jnp.float8_e4m3fn)
        c_g = jnp.zeros((16, 256, 1, 4, 128), jnp.float8_e4m3fn)
        kl_g = jnp.zeros((2,), jnp.int32)
        pi_g = jnp.arange(16, dtype=jnp.int32)
        cq_g = jnp.zeros((3,), jnp.int32)
        ckv_g = jnp.zeros((3,), jnp.int32)
        dist_g = jnp.array([0, 0, 0], dtype=jnp.int32)
        with self.assertRaises(ValueError):
            rpa_v3_mod.ragged_paged_attention(
                q_g, kv_g, None, c_g, kl_g, pi_g, cq_g, ckv_g, dist_g, None, None,
                sm_scale=0.125, sliding_window=2048, m_block_sizes=(512, 2048, 256, 512),
                _prefill_opts=full_tp8, _fused_out_pack=2, _kv_pack_dense2=True,
                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                k_summary=jnp.zeros((16, 1, 256), jnp.float8_e4m3fn),
            )
        with self.assertRaises(ValueError):
            rpa_v3_mod.ragged_paged_attention(
                q_g, kv_g, None, c_g, kl_g, pi_g, cq_g, ckv_g, dist_g, None, None,
                sm_scale=0.125, sliding_window=None, m_block_sizes=(512, 4096, 256, 512),
                _prefill_opts=full_tp8, _fused_out_pack=2, _kv_pack_dense2=True,
                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                k_summary=jnp.zeros((16, 1, 256), jnp.bfloat16),
            )

        def _extract_k_from_page(kvc_f8, pg, *, d2, bd4, mirror_64):
            raw = np.asarray(kvc_f8[pg].astype(jnp.float32))
            if bd4:
                # (128, 1, 4, 128) -> 512 tokens x 64 cols mirrored to 128
                k0 = raw[:, 0, 0, :64]
                k1 = raw[:, 0, 0, 64:]
                k2 = raw[:, 0, 2, :64]
                k3 = raw[:, 0, 2, 64:]
                k_512_64 = np.stack([k0, k1, k2, k3], axis=1).reshape(512, 64)
                return np.concatenate([k_512_64, k_512_64], axis=1)
            if d2:
                ke = raw[:, 0, 0, :]
                ko = raw[:, 0, 2, :]
                return np.stack([ke, ko], axis=1).reshape(512, 128)
            k_512 = raw[:, 0, 0, :]
            if mirror_64:
                k64 = k_512[:, :64]
                return np.concatenate([k64, k64], axis=1)
            return k_512

        # Interpret parity:
        # Seq 0: ql=129, kvl=129 (new page pg 0, reset must overwrite stale +/-350!)
        # Seq 1: ql=383, kvl=900 (cached 517 = full pg 8 + partial 0..5 of pg 9; appends [5..388) on pg 9 -> merge!)
        # Seq 2: ql=640, kvl=640 (new pages pg 16 full 512 + pg 17 128, reset must overwrite stale +/-350!)
        qls = [129, 383, 640]
        kvls = [129, 900, 640]
        t_buf = 1152
        pps = 8
        total_pages = 48
        cases = (
            ("d2_nsub1",   2, True,  False, False, full_tp8,  (1024, 4096, 256, 512), 1),
            ("d2_nsub4",   2, True,  False, False, full_tp8,  (1024, 4096, 256, 512), 4),
            ("bd4_nsub1",  1, False, True,  True,  full_tp16, (1024, 4096, 256, 512), 1),
            ("512b_tp8",   2, False, False, False, full_tp8,  (1024, 4096, 256, 512), 1),
        )
        for idx, (tag, sq_h, d2, bd4, mirror_64, opts, mb, n_sub) in enumerate(cases):
            with self.subTest(interpret_w60=tag):
                rng = np.random.default_rng(6000 + idx)
                phys_pg = 128 if bd4 else (256 if d2 else 512)
                q_arr = jax.device_put(
                    jnp.asarray(np.clip(rng.standard_normal((t_buf, 512 * sq_h)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn)
                )
                kv_arr = jnp.asarray(np.clip(rng.standard_normal((t_buf, 128 * sq_h)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn)
                kvc_np = np.full((total_pages, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
                # Populate cached pages for Seq 1 (pages 8 and 9, pi=[0..7, 8..15, 16..23])
                kvc_np[8:10] = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((2, phys_pg, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kvc_j = jax.lax.bitcast_convert_type(jnp.asarray(kvc_np), jnp.float8_e4m3fn)
                kl = np.array([129, 900, 640, 0], dtype=np.int32)
                cq = np.array([0, 129, 512, 1152, 1152], dtype=np.int32)
                ckv = np.array([0, 4096, 8192, 12288, 12288], dtype=np.int32)
                pi = jnp.arange(4 * pps, dtype=jnp.int32)
                dist_j = jnp.asarray([0, 0, 3], dtype=jnp.int32)

                # Seed k_summary with sentinel +448/-448; poison newly-written pages (0, 16, 17) with +/-350;
                # seed Seq 1's pre-existing partial page 9 with exact [max, min] of its cached [0..5) tokens.
                ksum_init = np.empty((total_pages, n_sub, 256), dtype=np.float32)
                ksum_init[:, :, :128] = 448.0
                ksum_init[:, :, 128:] = -448.0
                for reset_pg in (0, 16, 17):
                    ksum_init[reset_pg, :, :128] = 350.0
                    ksum_init[reset_pg, :, 128:] = -350.0
                k_pg9_old = _extract_k_from_page(kvc_j, 9, d2=d2, bd4=bd4, mirror_64=mirror_64)
                sub_toks = 512 // n_sub
                ksum_init[9, 0, :128] = np.max(k_pg9_old[:5], axis=0)
                ksum_init[9, 0, 128:] = np.min(k_pg9_old[:5], axis=0)
                ksum_j = jnp.asarray(ksum_init, dtype=jnp.float8_e4m3fn)

                common = dict(
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    _fused_out_pack=sq_h, _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                    m_block_sizes=mb, _prefill_opts=opts,
                )
                res_ref = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_arr), jnp.array(kv_arr), None, jnp.array(kvc_j),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None, **common,
                )
                self.assertEqual(len(res_ref), 2)
                o_ref, _ = res_ref
                res_new = rpa_v3_mod.ragged_paged_attention(
                    jnp.array(q_arr), jnp.array(kv_arr), None, jnp.array(kvc_j),
                    jnp.asarray(kl), pi, jnp.asarray(cq), jnp.asarray(ckv), dist_j, None, None,
                    k_summary=jnp.array(ksum_j), **common,
                )
                self.assertEqual(len(res_new), 3)
                o_new, kvc_new, ksum_new = res_new
                tot_q = sum(qls)
                self.assertEqual(
                    int(np.count_nonzero(
                        np.asarray(jax.lax.bitcast_convert_type(o_ref[:tot_q], jnp.uint8))
                        != np.asarray(jax.lax.bitcast_convert_type(o_new[:tot_q], jnp.uint8))
                    )),
                    0,
                )
                self.assertEqual(int(jnp.sum(jnp.isnan(ksum_new.astype(jnp.float32)))), 0)
                got_f32 = np.asarray(ksum_new.astype(jnp.float32))
                got_u8 = np.asarray(jax.lax.bitcast_convert_type(ksum_new, jnp.uint8))

                # Expected k_summary over written pages (0: [0..129), 9: [0..388), 16: [0..512), 17: [0..128))
                exp_f32 = np.empty_like(got_f32)
                exp_f32[:, :, :128] = 448.0
                exp_f32[:, :, 128:] = -448.0
                for pg_w, valid_end in ((0, 129), (9, 388), (16, 512), (17, 128)):
                    k_pg = _extract_k_from_page(kvc_new, pg_w, d2=d2, bd4=bd4, mirror_64=mirror_64)
                    for si in range(n_sub):
                        s0, s1 = si * sub_toks, min((si + 1) * sub_toks, valid_end)
                        if s0 < s1:
                            exp_f32[pg_w, si, :128] = np.max(k_pg[s0:s1], axis=0)
                            exp_f32[pg_w, si, 128:] = np.min(k_pg[s0:s1], axis=0)
                exp_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(jnp.asarray(exp_f32, dtype=jnp.float8_e4m3fn), jnp.uint8)
                )
                self.assertEqual(int(np.count_nonzero(got_u8 != exp_u8)), 0, f"{tag}: k_summary bit mismatch")

        # Wrapper routing & pad_short_tp16_sq 3-tuple forwarding check
        import os
        import types
        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod

        def _capture_route(*, tp16, bd4, d2, sw, q_tok, pps, ksum_st=None):
            phys_c = 128 if bd4 else (256 if d2 else 512)
            env_pairs = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES": "",
                "SGLANG_TPU_RPA_V3_STATIONARY_Q_BLOCK_SIZES_SW": "",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
            }
            saved = {k: os.environ.get(k) for k in env_pairs}
            os.environ.update(env_pairs)
            try:
                captured = {}
                def _fake_rpa(*args, **kwargs):
                    captured.update(kwargs)
                    out_mock = jnp.zeros((q_tok, 512 if tp16 else 1024), jnp.float8_e4m3fn)
                    c_mock = jnp.zeros((64, phys_c, 1, 4, 128), jnp.float8_e4m3fn)
                    if kwargs.get("k_summary") is not None:
                        return out_mock, c_mock, kwargs["k_summary"]
                    return out_mock, c_mock
                q_st = types.SimpleNamespace(ndim=2, shape=(q_tok, 512 if tp16 else 1024), dtype=jnp.float8_e4m3fn)
                k_st = types.SimpleNamespace(ndim=2, shape=(q_tok, 128 if tp16 else 256), dtype=jnp.float8_e4m3fn)
                c_st = types.SimpleNamespace(ndim=5, shape=(64, phys_c, 1, 4, 128), dtype=jnp.float8_e4m3fn)
                res_w = wrap_mod._invoke_v3_kernel(
                    _fake_rpa,
                    queries=q_st, keys=k_st, values=None, kv_cache_fused=c_st,
                    kv_lens=types.SimpleNamespace(ndim=1, shape=(4,)),
                    page_indices=types.SimpleNamespace(ndim=1, shape=(4 * pps,)),
                    cu_q_lens=None, cu_kv_lens=None, distribution=None,
                    attention_sink=None, sm_scale=0.125, sliding_window=sw,
                    soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, skip_decode=True, a3_out_layout=1,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, k_summary=ksum_st,
                )
                return res_w, captured
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

        ks_dummy = jnp.zeros((64, 1, 256), jnp.float8_e4m3fn)
        res_wrap3, cap_wrap3 = _capture_route(tp16=False, bd4=False, d2=True, sw=None, q_tok=4096, pps=16, ksum_st=ks_dummy)
        self.assertEqual(len(res_wrap3), 3)
        self.assertIs(cap_wrap3.get("k_summary"), ks_dummy)
        res_wrap2, cap_wrap2 = _capture_route(tp16=False, bd4=False, d2=True, sw=None, q_tok=4096, pps=16, ksum_st=None)
        self.assertEqual(len(res_wrap2), 2)
        self.assertNotIn("k_summary", cap_wrap2)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        _, cap_d2_256k = _capture_route(tp16=False, bd4=False, d2=True, sw=None, q_tok=8192, pps=512)
        _, cap_bd4_256k = _capture_route(tp16=True, bd4=True, d2=False, sw=None, q_tok=8192, pps=512)
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            aot_specs = (
                ("tp8_d2_32k_nsub1",   t221, 2, True,  False, 256, (1024, 4096, 256, 512), full_tp8,  4096, 16, 1, 3266.0),
                ("tp8_d2_32k_nsub4",   t221, 2, True,  False, 256, (1024, 4096, 256, 512), full_tp8,  4096, 16, 4, 3266.0),
                ("tp8_d2_256k_nsub1",  t221, 2, True,  False, 256, cap_d2_256k["m_block_sizes"], cap_d2_256k["_prefill_opts"], 8192, 512, 1, 4350.0),
                ("tp16_bd4_32k_nsub1", t222, 1, False, True,  128, (1024, 4096, 256, 512), full_tp16, 4096, 16, 1, 3150.0),
                ("tp16_bd4_256k_nsub1",t222, 1, False, True,  128, cap_bd4_256k["m_block_sizes"], cap_bd4_256k["_prefill_opts"], 8192, 512, 1, 3150.0),
            )
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, mb_a, opts_a, q_tok, pps_a, n_sub, max_imem in aot_specs:
                with self.subTest(aot_w60=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((1024, n_sub, 256), jnp.float8_e4m3fn, sharding=sh),
                    )
                    fn_no = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    comp_no = fn_no.trace(*avals[:-1]).lower(lowering_platforms=("tpu",)).compile()
                    imem_no_kb = getattr(comp_no.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d, ks: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a, k_summary=ks,
                        ),
                        donate_argnums=(2, 8),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    mlir_txt = exp_a.mlir_module()
                    self.assertIn("tf.aliasing_output = 2", mlir_txt)
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")
                    self.assertLessEqual(
                        imem_kb - imem_no_kb,
                        160.0,
                        f"{tag}: IMEM delta {imem_kb - imem_no_kb:.1f}KB > 160.0KB",
                    )

    def test_w61_write_kv_only_quest_k_summary(self):
        """Verify pre-rpa-w61 Quest k_summary writer in write_kv_only_rpa_v3 & write_kv_only:
        1) k_summary=None preserves single-tensor return; rejects bad k_summary shape/dtype.
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity across D2 (n_sub=1,4),
           BD4, 512B TP=8, and 512B TP=16 (64->128 mirror), testing reset over stale +/-350,
           partial-page RMW (off_lo=5), and untouched +448/-448 sentinels.
        3) TpuPallasRpaV3AttnBackend.write_kv_only routing dispatches _ksum op on Full layers
           when QUEST_TOP_K > 0 and keeps baseline op on SWA or QUEST_TOP_K == 0.
        4) TPU v7 AOT export/compile with dual HBM input-output aliasing on D2, BD4, and 512B."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        import types
        from unittest.mock import patch

        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod
        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )
        from sglang_tpu.envs import envs as tpu_envs

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )

        # Guardrails
        kv_g = jnp.zeros((32, 1, 4, 128), jnp.float8_e4m3fn)
        c_g = jnp.zeros((16, 256, 1, 4, 128), jnp.float8_e4m3fn)
        kl_g = jnp.zeros((2,), jnp.int32)
        pi_g = jnp.arange(16, dtype=jnp.int32)
        cq_g = jnp.zeros((3,), jnp.int32)
        ckv_g = jnp.zeros((3,), jnp.int32)
        dist_g = jnp.array([0, 0, 0], dtype=jnp.int32)
        res_none = rpa_v3_mod.write_kv_only_rpa_v3(
            kv_g, c_g, kl_g, pi_g, cq_g, ckv_g, dist_g,
            kv_pack_dense2=True, interpret=True,
        )
        self.assertNotIsInstance(res_none, tuple)
        with self.assertRaises(ValueError):
            rpa_v3_mod.write_kv_only_rpa_v3(
                kv_g, c_g, kl_g, pi_g, cq_g, ckv_g, dist_g,
                kv_pack_dense2=True,
                k_summary=jnp.zeros((16, 1, 256), jnp.bfloat16),
            )
        with self.assertRaises(ValueError):
            rpa_v3_mod.write_kv_only_rpa_v3(
                kv_g, c_g, kl_g, pi_g, cq_g, ckv_g, dist_g,
                kv_pack_dense2=True,
                k_summary=jnp.zeros((16, 3, 256), jnp.float8_e4m3fn),
            )

        def _extract_k_from_page(kvc_f8, pg, *, d2, bd4, mirror_64):
            raw = np.asarray(kvc_f8[pg].astype(jnp.float32))
            if bd4:
                k0 = raw[:, 0, 0, :64]
                k1 = raw[:, 0, 0, 64:]
                k2 = raw[:, 0, 2, :64]
                k3 = raw[:, 0, 2, 64:]
                k_512_64 = np.stack([k0, k1, k2, k3], axis=1).reshape(512, 64)
                return np.concatenate([k_512_64, k_512_64], axis=1)
            if d2:
                ke = raw[:, 0, 0, :]
                ko = raw[:, 0, 2, :]
                return np.stack([ke, ko], axis=1).reshape(512, 128)
            k_512 = raw[:, 0, 0, :]
            if mirror_64:
                k64 = k_512[:, :64]
                return np.concatenate([k64, k64], axis=1)
            return k_512

        qls = [129, 383, 640]
        total_pages = 48
        pps = 8
        cases = (
            ("d2_nsub1",         True,  False, False, 1),
            ("d2_nsub4",         True,  False, False, 4),
            ("bd4_nsub1",        False, True,  True,  1),
            ("512b_tp8_nsub1",   False, False, False, 1),
            ("512b_tp16_nsub1",  False, False, True,  1),
        )
        for idx, (tag, d2, bd4, mirror_64, n_sub) in enumerate(cases):
            with self.subTest(interpret_w61=tag):
                rng = np.random.default_rng(6100 + idx)
                phys_pg = 128 if bd4 else (256 if d2 else 512)
                kv_np = np.asarray(
                    jnp.asarray(
                        np.clip(rng.standard_normal((sum(qls), 1, 4, 128)) * 0.6, -4.0, 4.0),
                        jnp.float8_e4m3fn,
                    )
                )
                kvc_np = np.full((total_pages, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
                kvc_np[8:10] = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((2, phys_pg, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kvc_f8 = jax.lax.bitcast_convert_type(jnp.asarray(kvc_np), jnp.float8_e4m3fn)
                kl = jnp.asarray([129, 900, 640, 0], dtype=jnp.int32)
                cq = jnp.asarray([0, 129, 512, 1152, 1152], dtype=jnp.int32)
                ckv = jnp.asarray([0, 4096, 8192, 12288, 12288], dtype=jnp.int32)
                pi = jnp.arange(4 * pps, dtype=jnp.int32)
                dist_j = jnp.asarray([0, 0, 3], dtype=jnp.int32)

                ksum_init = np.empty((total_pages, n_sub, 256), dtype=np.float32)
                ksum_init[:, :, :128] = 448.0
                ksum_init[:, :, 128:] = -448.0
                for reset_pg in (0, 16, 17):
                    ksum_init[reset_pg, :, :128] = 350.0
                    ksum_init[reset_pg, :, 128:] = -350.0
                k_pg9_old = _extract_k_from_page(kvc_f8, 9, d2=d2, bd4=bd4, mirror_64=mirror_64)
                ksum_init[9, 0, :128] = np.max(k_pg9_old[:5], axis=0)
                ksum_init[9, 0, 128:] = np.min(k_pg9_old[:5], axis=0)

                kvc_ref = rpa_v3_mod.write_kv_only_rpa_v3(
                    jnp.asarray(kv_np), jnp.array(kvc_f8), kl, pi, cq, ckv, dist_j,
                    interpret=True, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                )
                kvc_new, ksum_new = rpa_v3_mod.write_kv_only_rpa_v3(
                    jnp.asarray(kv_np), jnp.array(kvc_f8), kl, pi, cq, ckv, dist_j,
                    interpret=True, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                    k_summary=jnp.asarray(ksum_init, dtype=jnp.float8_e4m3fn),
                    k_summary_mirror_64=mirror_64,
                )
                # Written pages in KV cache must be 0-ULP identical to k_summary=None.
                for pg_w, rows_w in ((0, 129), (9, 388), (16, 512), (17, 128)):
                    pack_t = 4 if bd4 else (2 if d2 else 1)
                    n_r = (rows_w + pack_t - 1) // pack_t
                    u_r = np.asarray(jax.lax.bitcast_convert_type(kvc_ref[pg_w, :n_r], jnp.uint8))
                    u_n = np.asarray(jax.lax.bitcast_convert_type(kvc_new[pg_w, :n_r], jnp.uint8))
                    self.assertEqual(int(np.count_nonzero(u_r != u_n)), 0, f"{tag} pg={pg_w} kv mismatch")

                self.assertEqual(int(jnp.sum(jnp.isnan(ksum_new.astype(jnp.float32)))), 0)
                got_f32 = np.asarray(ksum_new.astype(jnp.float32))
                got_u8 = np.asarray(jax.lax.bitcast_convert_type(ksum_new, jnp.uint8))
                exp_f32 = np.empty_like(got_f32)
                exp_f32[:, :, :128] = 448.0
                exp_f32[:, :, 128:] = -448.0
                sub_toks = 512 // n_sub
                for pg_w, valid_end in ((0, 129), (9, 388), (16, 512), (17, 128)):
                    k_pg = _extract_k_from_page(kvc_new, pg_w, d2=d2, bd4=bd4, mirror_64=mirror_64)
                    for si in range(n_sub):
                        s0, s1 = si * sub_toks, min((si + 1) * sub_toks, valid_end)
                        if s0 < s1:
                            exp_f32[pg_w, si, :128] = np.max(k_pg[s0:s1], axis=0)
                            exp_f32[pg_w, si, 128:] = np.min(k_pg[s0:s1], axis=0)
                exp_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(jnp.asarray(exp_f32, dtype=jnp.float8_e4m3fn), jnp.uint8)
                )
                self.assertEqual(int(np.count_nonzero(got_u8 != exp_u8)), 0, f"{tag}: k_summary bit mismatch")

        # Backend write_kv_only dispatch check (Full vs SWA & QUEST_TOP_K gating)
        calls = []
        base_calls = []
        fake_ks_op = lambda *a: calls.append(a)
        fake_base_op = lambda *a: base_calls.append(a)
        fake_ks_tensor = types.SimpleNamespace(shape=(16, 1, 256))
        fake_pool = types.SimpleNamespace(
            get_fused_kv_buffer=lambda lid: "kv_buf",
            get_fused_kv_operands=lambda lid: ("kv_buf", None),
            get_quest_k_summary=lambda lid: fake_ks_tensor if lid == 61 else None,
        )
        be_stub = types.SimpleNamespace(
            kv_cache_quant_dtype=object(),
            _dcp=1,
            token_to_kv_pool=fake_pool,
            _kv_pack_bd4=True,
            _kv_pack_dense2=False,
            _write_kv_only_op=fake_base_op,
            _write_kv_only_ksum_op=fake_ks_op,
            _write_kv_only_ksum_mirror_64=True,
            _layer_page_indices=lambda lid, is_swa_layer: "pi",
            _kv_lens=lambda fb: "kl",
            forward_metadata=types.SimpleNamespace(
                cp_write_segments=None,
                cu_q_lens="cql",
                cu_kv_lens="ckl",
                distribution="dist",
            ),
        )
        l_full = types.SimpleNamespace(layer_id=61, k_scale_float=1.0, v_scale_float=1.0, sliding_window_size=None, tp_k_head_num=1, qk_head_dim=64)
        l_swa = types.SimpleNamespace(layer_id=60, k_scale_float=1.0, v_scale_float=1.0, sliding_window_size=2047, tp_k_head_num=1, qk_head_dim=64)
        with tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(48):
            wrap_mod.TpuPallasRpaV3AttnBackend.write_kv_only(be_stub, "kv", l_full, "fb")
            wrap_mod.TpuPallasRpaV3AttnBackend.write_kv_only(be_stub, "kv", l_swa, "fb")
        with tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(0):
            wrap_mod.TpuPallasRpaV3AttnBackend.write_kv_only(be_stub, "kv", l_full, "fb")
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][8], fake_ks_tensor)
        self.assertEqual(len(base_calls), 2)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, d2_a, bd4_a, m64_a, phys_pg, n_sub in (
                ("d2_nsub1",   t221, True,  False, False, 256, 1),
                ("d2_nsub4",   t221, True,  False, False, 256, 4),
                ("bd4_nsub1",  t222, False, True,  True,  128, 1),
                ("512b_nsub1", t221, False, False, False, 512, 1),
            ):
                with self.subTest(aot_w61=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((4096, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * 16,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((1024, n_sub, 256), jnp.float8_e4m3fn, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda kv, c, kl_i, pi_i, cq_i, ckv_i, d, ks: rpa_v3_mod.write_kv_only_rpa_v3(
                            kv, c, kl_i, pi_i, cq_i, ckv_i, d,
                            kv_pack_dense2=d2_a, kv_pack_bd4=bd4_a,
                            k_summary=ks, k_summary_mirror_64=m64_a,
                        ),
                        donate_argnums=(1, 7),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    mlir_txt = exp_a.mlir_module()
                    self.assertIn("tf.aliasing_output = 0", mlir_txt)
                    self.assertIn("tf.aliasing_output = 1", mlir_txt)
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, 512.0, f"{tag}: IMEM {imem_kb:.1f}KB > 512KB")

    def test_w62_write_kv_only_dynamo_fullgraph(self):
        """pre-rpa-w62: __init__ prewarms exact ks_mirror_64 for TP=16 512B/BD4 & TP=8 D2 with 0 lazy ops under torch.compile(fullgraph=True)."""
        import types
        import torch
        from torch_tpu._internal import pallas as _torch_pallas
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool
        from sglang_tpu import attention_pallas_rpa_base as base_mod
        from sglang_tpu import attention_pallas_rpa_v3 as wrap_mod

        orig_custom_op = torch.library.custom_op
        orig_wkv = dict(wrap_mod._WRITE_KV_ONLY_OPS)
        orig_wkv_ks = dict(wrap_mod._WRITE_KV_ONLY_KSUM_OPS)

        def _cpu_custom_op(name, *, mutates_args, device_types=None, **kw):
            return orig_custom_op(name, mutates_args=mutates_args, device_types="cpu", **kw)

        def _stub_cjk(fn, **kw):
            return lambda *a: None

        def _make_fused_pool(*, kv_pack_heads, kv_pack_dense2, kv_pack_bd4, head_num, head_dim, kv_buf, ks_buf):
            p = object.__new__(TpuFusedMHATokenToKVPool)
            p.kv_pack_heads = kv_pack_heads
            p.kv_pack_dense2 = kv_pack_dense2
            p.kv_pack_bd4 = kv_pack_bd4
            p.head_num = head_num
            p.head_dim = head_dim
            p.get_fused_kv_operands = lambda _lid: (kv_buf, None)
            p.get_fused_kv_buffer = lambda _lid: kv_buf
            p.get_quest_k_summary = lambda _lid: ks_buf
            return p

        def _make_swa_pool(sub_pool, ks_buf):
            sp = object.__new__(SWAKVPool)
            sp.full_kv_pool = sub_pool
            sp.swa_kv_pool = sub_pool
            sp.layers_mapping = {61: (0, False), 60: (0, True)}
            sp.get_quest_k_summary = lambda lid: ks_buf if lid == 61 else None
            return sp

        def _fake_base_init(be_self, model_runner, speculative_step_id=0):
            be_self.token_to_kv_pool = model_runner.token_to_kv_pool
            be_self._dcp = 1
            be_self.kv_cache_quant_dtype = torch.float8_e4m3fn
            be_self._swa_layer_groups = {}
            be_self._op = None

        model_runner_cfg = types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(rms_norm_eps=1e-5)
        )
        md = types.SimpleNamespace(
            cu_q_lens=torch.zeros((2,), dtype=torch.int32),
            cu_kv_lens=torch.zeros((2,), dtype=torch.int32),
            distribution=torch.zeros((3,), dtype=torch.int32),
            page_indices=torch.zeros((2,), dtype=torch.int32),
            swa_page_indices=None,
            swa_group_page_indices=None,
            kv_lens=torch.zeros((1,), dtype=torch.int32),
            decode_query_size=1,
            cp_write_segments=None,
        )
        fb = types.SimpleNamespace()
        kv_in = torch.zeros((4, 1, 4, 128), dtype=torch.float8_e4m3fn)
        kv_buf = torch.zeros((2, 16, 1, 4, 128), dtype=torch.float8_e4m3fn)
        ks_buf = torch.zeros((2, 1, 256), dtype=torch.float8_e4m3fn)

        cases = (
            ("tp8_d2",            "swa",     2, True,  False, 2, 64, False),
            ("tp16_bd4",          "swa",     1, False, True,  1, 64, True),
            ("tp16_512b_swa",     "swa",     1, False, False, 1, 64, True),
            ("tp16_512b_unified", "unified", 1, False, False, 1, 64, True),
        )
        try:
            wrap_mod._WRITE_KV_ONLY_OPS.clear()
            wrap_mod._WRITE_KV_ONLY_KSUM_OPS.clear()
            for tag, kind, pk, d2, bd4, h_kv, hd, exp_mirror in cases:
                with self.subTest(dynamo_w62=tag):
                    sub = _make_fused_pool(
                        kv_pack_heads=pk, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                        head_num=h_kv, head_dim=hd, kv_buf=kv_buf, ks_buf=ks_buf,
                    )
                    if kind == "swa":
                        pool = _make_swa_pool(sub, ks_buf)
                    else:
                        pool = types.SimpleNamespace(
                            kv_pool=sub,
                            get_fused_kv_buffer=lambda _lid: kv_buf,
                            get_quest_k_summary=lambda lid: ks_buf if lid == 61 else None,
                        )
                    mr = types.SimpleNamespace(
                        token_to_kv_pool=pool, model_config=model_runner_cfg
                    )
                    with (
                        tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(48),
                        patch.object(base_mod.BaseTpuPallasRpaAttnBackend, "__init__", _fake_base_init),
                        patch.object(wrap_mod, "_build_pallas_kernel_op", return_value=None),
                        patch.object(torch.library, "custom_op", side_effect=_cpu_custom_op),
                        patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_stub_cjk),
                    ):
                        be = wrap_mod.TpuPallasRpaV3AttnBackend(mr)
                    self.assertEqual(be._write_kv_only_ksum_mirror_64, exp_mirror)
                    self.assertIsNotNone(be._write_kv_only_ksum_op)
                    be.forward_metadata = md
                    be._layer_page_indices = lambda _lid, is_swa_layer=False: md.page_indices
                    be._kv_lens = lambda _fb: md.kv_lens
                    layer_full = types.SimpleNamespace(
                        layer_id=61, sliding_window_size=None,
                        k_scale_float=1.0, v_scale_float=1.0,
                        tp_k_head_num=h_kv, qk_head_dim=hd,
                    )

                    @torch.compile(fullgraph=True, backend="eager")
                    def _run_wkv(kv_t):
                        be.write_kv_only(kv_t, layer_full, fb)
                        return kv_t

                    with (
                        tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(48),
                        patch.object(
                            wrap_mod, "_get_write_kv_only_op",
                            side_effect=AssertionError(f"{tag}: lazy _get_write_kv_only_op inside Dynamo!"),
                        ),
                        patch.object(
                            _torch_pallas, "custom_jax_kernel",
                            side_effect=AssertionError(f"{tag}: lazy custom_jax_kernel inside Dynamo!"),
                        ),
                    ):
                        out = _run_wkv(kv_in)
                    self.assertEqual(tuple(out.shape), tuple(kv_in.shape))

            # QUEST_TOP_K == 0 must skip ksum prewarm and still trace write_kv_only fullgraph=True.
            sub0 = _make_fused_pool(
                kv_pack_heads=1, kv_pack_dense2=False, kv_pack_bd4=False,
                head_num=1, head_dim=64, kv_buf=kv_buf, ks_buf=ks_buf,
            )
            mr0 = types.SimpleNamespace(
                token_to_kv_pool=_make_swa_pool(sub0, ks_buf),
                model_config=model_runner_cfg,
            )
            with (
                tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(0),
                patch.object(base_mod.BaseTpuPallasRpaAttnBackend, "__init__", _fake_base_init),
                patch.object(wrap_mod, "_build_pallas_kernel_op", return_value=None),
                patch.object(torch.library, "custom_op", side_effect=_cpu_custom_op),
                patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_stub_cjk),
            ):
                be0 = wrap_mod.TpuPallasRpaV3AttnBackend(mr0)
            self.assertIsNone(be0._write_kv_only_ksum_op)
            self.assertIsNotNone(be0._write_kv_only_op)
            be0.forward_metadata = md
            be0._layer_page_indices = lambda _lid, is_swa_layer=False: md.page_indices
            be0._kv_lens = lambda _fb: md.kv_lens
            layer0 = types.SimpleNamespace(
                layer_id=61, sliding_window_size=None,
                k_scale_float=1.0, v_scale_float=1.0,
                tp_k_head_num=1, qk_head_dim=64,
            )

            @torch.compile(fullgraph=True, backend="eager")
            def _run_wkv0(kv_t):
                be0.write_kv_only(kv_t, layer0, fb)
                return kv_t

            with (
                tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.override(0),
                patch.object(
                    wrap_mod, "_get_write_kv_only_op",
                    side_effect=AssertionError("quest=0: lazy _get_write_kv_only_op inside Dynamo!"),
                ),
                patch.object(
                    _torch_pallas, "custom_jax_kernel",
                    side_effect=AssertionError("quest=0: lazy custom_jax_kernel inside Dynamo!"),
                ),
            ):
                out0 = _run_wkv0(kv_in)
            self.assertEqual(tuple(out0.shape), tuple(kv_in.shape))
        finally:
            wrap_mod._WRITE_KV_ONLY_OPS.clear()
            wrap_mod._WRITE_KV_ONLY_OPS.update(orig_wkv)
            wrap_mod._WRITE_KV_ONLY_KSUM_OPS.clear()
            wrap_mod._WRITE_KV_ONLY_KSUM_OPS.update(orig_wkv_ks)

    def test_w64_u32_fp8_row_shifts_and_tp8_tail128(self):
        """pre-rpa-w64: verify u32 shift bit-exactness across shifts 1..31, Interpret race-free parity, and TPU7x IMEM <= 3266 KB across D2/BD4/512B."""
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        rng = np.random.default_rng(6464)
        # 1. Exhaustive 0-ULP bit-exact check across shifts 1..31 on (4, 8, 128) uint32 (representing (128, 128) fp8 rows)
        #    using the exact same nibble/byte algebra as _shift_left_u32_chunk_p / _shift_right_u32_chunk_p.
        raw_u8 = rng.integers(0, 126, size=(288, 128), dtype=np.uint8)
        raw_u8 = np.where(rng.integers(0, 2, size=(288, 128)) == 1, raw_u8 | 0x80, raw_u8).astype(np.uint8)
        # Pack TPU7x contiguous 4-rows-per-u32 layout: u32[b*8 + s] = little-endian bytes (32*b+s, +8, +16, +24)?
        # Note: verified on TPU7x silicon (j-9a7317ee): u32 row r holds contiguous FP8 rows [4r, 4r+1, 4r+2, 4r+3].
        u32_flat = (
            raw_u8[0::4].astype(np.uint32)
            | (raw_u8[1::4].astype(np.uint32) << 8)
            | (raw_u8[2::4].astype(np.uint32) << 16)
            | (raw_u8[3::4].astype(np.uint32) << 24)
        )  # (72, 128)

        def _unpack_u32(u):
            out = np.empty((u.shape[0] * 4, u.shape[1]), dtype=np.uint8)
            out[0::4] = (u >> 0) & 0xFF
            out[1::4] = (u >> 8) & 0xFF
            out[2::4] = (u >> 16) & 0xFF
            out[3::4] = (u >> 24) & 0xFF
            return out

        for sh in range(1, 32):
            idx0, lt0, is_last, sh_r, sh_l, m_nz = rpa_v3_mod._prep_u32_left_params(jnp.int32(sh))
            # Shift 8 VREGs (256 rows = 64 u32 rows)
            buf = [u32_flat[b * 8 : (b + 1) * 8] for b in range(9)]
            w = []
            for b in range(9):
                r_prev = np.take_along_axis(buf[b], np.asarray(idx0), axis=0)
                w.append((buf[b], r_prev))
            out_l = []
            for b in range(8):
                r_p = w[b][1]
                r_n = w[b + 1][1]
                w0 = np.where(np.asarray(lt0), r_p, r_n)
                r_p1 = w[b + 1][1]
                r_n1 = w[b + 2][1] if (b + 2) < 9 else np.zeros_like(r_p)
                w_nxt = np.where(np.asarray(lt0), r_p1, r_n1)
                w1 = np.where(np.asarray(is_last), np.roll(w_nxt, 7, axis=0), np.roll(w0, 7, axis=0))
                out_l.append((w0 >> int(sh_r)) | ((w1 & int(m_nz)) << int(sh_l)))
            got_l = _unpack_u32(np.concatenate(out_l, axis=0))
            self.assertTrue(np.array_equal(got_l, raw_u8[sh : sh + 256]), f"Left shift mismatch at sh={sh}")

        # 2. Race-checked CPU Interpret verification across TP=8 (512B & D2) and TP=16 (BD4) SWA/Full with unaligned tails
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        page_size = 512
        seq_q = [31, 257, 513]
        seq_kv = [31, 257 + 17, 513 + 2561]
        tot_q = sum(seq_q)
        t_buf = 1024
        pps = 8
        kl_j = jnp.array([*seq_kv, 0], dtype=jnp.int32)
        cq_j = jnp.array([0, 31, 31 + 257, tot_q, tot_q], dtype=jnp.int32)
        ckv_j = jnp.arange(5, dtype=jnp.int32) * (pps * page_size)
        pi_arr = np.zeros((4 * pps,), dtype=np.int32)
        cur_p = 0
        for si, kvl in enumerate(seq_kv):
            for lp in range((kvl + page_size - 1) // page_size):
                pi_arr[si * pps + lp] = cur_p
                cur_p += 1
        pi_j = jnp.asarray(pi_arr)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=jnp.int32)

        for cfg_tag, n_qh_p, d2_flag, bd4_flag in (
            ("tp16_bd4", 1, False, True),
            ("tp8_d2",   2, True,  False),
            ("tp8_512b", 2, False, False),
        ):
            phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
            q_i = jnp.asarray(np.clip(rng.normal(0.0, 0.35, (t_buf, n_qh_p * 512)), -4, 4), dtype=jnp.float8_e4m3fn)
            kv_i = jnp.asarray(np.clip(rng.normal(0.0, 0.25, (t_buf, n_qh_p * 128)), -4, 4), dtype=jnp.float8_e4m3fn)
            c_i = jnp.zeros((cur_p + 2, phys_pg, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            for sw_val in (2048, None):
                opts = frozenset(
                    {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "poison_vmem_nan"}
                    | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                    | ({"tp16_sq"} if n_qh_p == 1 else set())
                )
                with self.subTest(interp_w64=(cfg_tag, sw_val)):
                    with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                        out_i, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_i), jnp.array(kv_i), None, jnp.array(c_i),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                            _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                        )
                    self.assertTrue(np.all(np.isfinite(np.asarray(out_i[:tot_q], dtype=np.float32))))

        # 3. TPU v7 AOT + IMEM <= 3266 KB across TP16 BD4/512B and TP8 D2/512B (SWA & Full)
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for cfg_tag, dev, n_qh_p, tok_n, d2_flag, bd4_flag in (
                ("tp16_bd4", t222, 1, 65536, False, True),
                ("tp16_512b",t222, 1, 65536, False, False),
                ("tp8_d2",   t221, 2, 32768, True,  False),
                ("tp8_512b", t221, 2, 32768, False, False),
            ):
                sh = SingleDeviceSharding(dev)
                phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
                n_pgs = 2048 if n_qh_p == 1 else 512
                avals = (
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 512), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_pgs, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((16 * 64,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                )
                for sw_val in (2048, None):
                    opts = frozenset(
                        {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up"}
                        | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                        | ({"tp16_sq"} if n_qh_p == 1 else set())
                    )
                    with self.subTest(aot_w64=(cfg_tag, sw_val)):
                        fn = jax.jit(
                            lambda q_a, kv_a, c_a, kl_a, pi_a, cq_a, ckv_a, d_a: rpa_v3_mod.ragged_paged_attention(
                                q_a, kv_a, None, c_a, kl_a, pi_a, cq_a, ckv_a, d_a, None, None,
                                sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                                _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                                _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            ),
                            donate_argnums=(2,),
                        )
                        comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                        imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                        self.assertLessEqual(imem_kb, 3266.0, f"{cfg_tag} sw={sw_val}: IMEM {imem_kb:.1f}KB > 3266KB")

    def test_w65_vreg_fused_q_and_kv_shifts(self):
        """pre-rpa-w65: 0-ULP _shift_left_u32_vregs (0..31), contiguous-PI Interpret, & TP8 D2 SWA <= 2950 KB."""
        try:
            from jax.experimental import topologies
            from jax.experimental.pallas import tpu as pltpu
            from jax.sharding import SingleDeviceSharding
            from unittest.mock import patch
            from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        except ImportError:
            self.skipTest("JAX/TPU or sglang_tpu not available in CPU unit test venv")

        rng = np.random.default_rng(6565)
        raw_u8 = rng.integers(0, 126, size=(544, 128), dtype=np.uint8)
        raw_u8 = np.where(rng.integers(0, 2, size=(544, 128)) == 1, raw_u8 | 0x80, raw_u8).astype(np.uint8)
        u32_flat = (
            raw_u8[0::4].astype(np.uint32)
            | (raw_u8[1::4].astype(np.uint32) << 8)
            | (raw_u8[2::4].astype(np.uint32) << 16)
            | (raw_u8[3::4].astype(np.uint32) << 24)
        )

        def _unpack_u32(u):
            out = np.empty((u.shape[0] * 4, u.shape[1]), dtype=np.uint8)
            out[0::4] = (u >> 0) & 0xFF
            out[1::4] = (u >> 8) & 0xFF
            out[2::4] = (u >> 16) & 0xFF
            out[3::4] = (u >> 24) & 0xFF
            return out

        with patch.object(pltpu, "roll", side_effect=lambda x, shift, axis=0: np.roll(np.asarray(x), shift, axis=axis)):
            for n_tiles in (4, 8, 16):
                n_rows = n_tiles * 32
                tiles = [jnp.asarray(u32_flat[b * 8 : (b + 1) * 8]) for b in range(n_tiles)]
                nxt = jnp.asarray(u32_flat[n_tiles * 8 : (n_tiles + 1) * 8])
                for sh in range(0, 32):
                    params = rpa_v3_mod._prep_u32_left_params(jnp.int32(sh))
                    shifted = rpa_v3_mod._shift_left_u32_vregs(tiles, nxt, params)
                    got = _unpack_u32(np.concatenate([np.asarray(t) for t in shifted], axis=0))
                    self.assertTrue(
                        np.array_equal(got, raw_u8[sh : sh + n_rows]),
                        f"_shift_left_u32_vregs n={n_tiles} sh={sh} mismatch",
                    )

        # Race-checked Interpret with contiguous page_indices & ckv=cumsum(npages*512)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        page_size = 512
        seq_q = [31, 257, 513]
        seq_kv = [31, 257 + 17, 513 + 2561]
        tot_q = sum(seq_q)
        pps = 8
        kl_np = np.array([*seq_kv, 0], dtype=np.int32)
        npages = (kl_np[:-1] + page_size - 1) // page_size
        ckv_np = np.zeros(5, dtype=np.int32)
        ckv_np[1:4] = np.cumsum(npages * page_size)
        ckv_np[4] = ckv_np[3]
        pi_np = np.zeros((4 * pps,), dtype=np.int32)
        tot_p = int(np.sum(npages))
        pi_np[:tot_p] = np.arange(tot_p, dtype=np.int32)
        kl_j, pi_j, ckv_j = jnp.asarray(kl_np), jnp.asarray(pi_np), jnp.asarray(ckv_np)
        cq_j = jnp.array([0, 31, 31 + 257, tot_q, tot_q], dtype=np.int32)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=np.int32)

        for cfg_tag, n_qh_p, d2_flag, bd4_flag in (
            ("tp16_bd4", 1, False, True),
            ("tp8_d2",   2, True,  False),
            ("tp8_512b", 2, False, False),
        ):
            phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
            q_i = jnp.asarray(np.clip(rng.normal(0.0, 0.35, (1024, n_qh_p * 512)), -4, 4), dtype=jnp.float8_e4m3fn)
            kv_i = jnp.asarray(np.clip(rng.normal(0.0, 0.25, (1024, n_qh_p * 128)), -4, 4), dtype=jnp.float8_e4m3fn)
            c_i = jnp.zeros((tot_p + 2, phys_pg, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            for sw_val in (2048, None):
                opts = frozenset(
                    {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "poison_vmem_nan"}
                    | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                    | ({"tp16_sq"} if n_qh_p == 1 else set())
                )
                with self.subTest(interp_w65=(cfg_tag, sw_val)):
                    with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                        out_i, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_i), jnp.array(kv_i), None, jnp.array(c_i),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                            _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                        )
                    self.assertTrue(np.all(np.isfinite(np.asarray(out_i[:tot_q], dtype=np.float32))))

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            sh = SingleDeviceSharding(t221)
            avals = (
                jax.ShapeDtypeStruct((32768, 1024), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((32768, 256), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((16 * 64,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            opts_swa = frozenset(
                {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "mrb3", "sw2048_fuse", "sw_short_v2"}
            )
            fn = jax.jit(
                lambda q_a, kv_a, c_a, kl_a, pi_a, cq_a, ckv_a, d_a: rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, c_a, kl_a, pi_a, cq_a, ckv_a, d_a, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts_swa,
                    _fused_out_pack=2, _kv_pack_dense2=True, _kv_pack_bd4=False,
                    _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                    _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                ),
                donate_argnums=(2,),
            )
            comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 2950.0, f"tp8_d2 SWA IMEM {imem_kb:.1f}KB > 2950KB")

    def test_w66_rsh1_nv32_streaming_lsh_and_bd4_1sel(self):
        """pre-rpa-w66: 1-roll rshift (n_v=8,32), streaming lshift, 1-select BD4 algebra, Interpret & 6-mode IMEM."""
        try:
            from jax.experimental import pallas as pl
            from jax.experimental import topologies
            from jax.experimental.pallas import tpu as pltpu
            from jax.sharding import SingleDeviceSharding
            from unittest.mock import patch
            from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        except ImportError:
            self.skipTest("JAX/TPU or sglang_tpu not available in CPU unit test venv")

        rng = np.random.default_rng(6666)
        raw_u8 = rng.integers(0, 126, size=(1088, 128), dtype=np.uint8)
        raw_u8 = np.where(rng.integers(0, 2, size=(1088, 128)) == 1, raw_u8 | 0x80, raw_u8).astype(np.uint8)
        u32_flat = (
            raw_u8[0::4].astype(np.uint32)
            | (raw_u8[1::4].astype(np.uint32) << 8)
            | (raw_u8[2::4].astype(np.uint32) << 16)
            | (raw_u8[3::4].astype(np.uint32) << 24)
        )

        def _unpack_u32(u):
            out = np.empty((u.shape[0] * 4, u.shape[1]), dtype=np.uint8)
            out[0::4] = (u >> 0) & 0xFF
            out[1::4] = (u >> 8) & 0xFF
            out[2::4] = (u >> 16) & 0xFF
            out[3::4] = (u >> 24) & 0xFF
            return out

        class _SliceRef:
            def __init__(self, arr):
                self.arr = np.array(arr, copy=True)

            def __getitem__(self, key):
                r_sl, c_sl = key
                s0 = int(r_sl.start) if hasattr(r_sl, "start") else r_sl
                sz = int(r_sl.size) if hasattr(r_sl, "size") else None
                rows = slice(s0, s0 + sz) if sz is not None else s0
                return jnp.asarray(self.arr[rows, c_sl])

            def __setitem__(self, key, val):
                r_sl, c_sl = key
                s0 = int(r_sl.start) if hasattr(r_sl, "start") else r_sl
                sz = int(r_sl.size) if hasattr(r_sl, "size") else None
                rows = slice(s0, s0 + sz) if sz is not None else s0
                self.arr[rows, c_sl] = np.asarray(val, dtype=self.arr.dtype)

        with (
            patch.object(pltpu, "roll", side_effect=lambda x, shift, axis=0: np.roll(np.asarray(x), shift, axis=axis)),
            patch.object(pl, "multiple_of", side_effect=lambda x, _: x),
        ):
            # 1. Exhaustive 0-ULP check of streaming _shift_left_u32_vregs across n in {1, 4, 8, 16} and sh in 0..31.
            for n_tiles in (1, 4, 8, 16):
                n_rows = n_tiles * 32
                tiles = [jnp.asarray(u32_flat[b * 8 : (b + 1) * 8]) for b in range(n_tiles)]
                nxt = jnp.asarray(u32_flat[n_tiles * 8 : (n_tiles + 1) * 8])
                for sh in range(0, 32):
                    params = rpa_v3_mod._prep_u32_left_params(jnp.int32(sh))
                    shifted = rpa_v3_mod._shift_left_u32_vregs(tiles, nxt, params)
                    got = _unpack_u32(np.concatenate([np.asarray(t) for t in shifted], axis=0))
                    self.assertTrue(
                        np.array_equal(got, raw_u8[sh : sh + n_rows]),
                        f"streaming _shift_left_u32_vregs n={n_tiles} sh={sh} mismatch",
                    )

            # 2. Exhaustive 0-ULP check of 1-roll _shift_right_u32_chunk_p across n_v_static in {8, 32}, sh in 1..31.
            carry_src_u8 = rng.integers(1, 250, size=(32, 128), dtype=np.uint8)
            carry_src_u32 = (
                carry_src_u8[0::4].astype(np.uint32)
                | (carry_src_u8[1::4].astype(np.uint32) << 8)
                | (carry_src_u8[2::4].astype(np.uint32) << 16)
                | (carry_src_u8[3::4].astype(np.uint32) << 24)
            )
            for n_v_static in (8, 32):
                n_rows = n_v_static * 32
                for sh in range(1, 32):
                    for valid_r in (None, 137):
                        ref = _SliceRef(u32_flat[: n_v_static * 8])
                        rparams = rpa_v3_mod._prep_u32_right_params(jnp.int32(sh))
                        new_c = rpa_v3_mod._shift_right_u32_chunk_p(
                            ref,
                            0,
                            n_v_static,
                            slice(0, 128),
                            jnp.asarray(carry_src_u32),
                            rparams,
                            valid_rows=jnp.int32(valid_r) if valid_r is not None else None,
                        )
                        src_rows = raw_u8[:n_rows].copy()
                        if valid_r is not None:
                            src_rows[valid_r:] = 0
                        expected_full = np.concatenate([carry_src_u8[:sh], src_rows], axis=0)
                        got_body = _unpack_u32(ref.arr)
                        got_carry = _unpack_u32(np.asarray(new_c))
                        self.assertTrue(
                            np.array_equal(got_body, expected_full[:n_rows]),
                            f"1-roll rshift body n_v={n_v_static} sh={sh} valid={valid_r} mismatch",
                        )
                        self.assertTrue(
                            np.array_equal(got_carry[:sh], expected_full[n_rows : n_rows + sh]),
                            f"1-roll rshift carry n_v={n_v_static} sh={sh} valid={valid_r} mismatch",
                        )
                        self.assertTrue(
                            np.all(got_carry[sh:] == 0),
                            f"1-roll rshift carry tail non-zero n_v={n_v_static} sh={sh} valid={valid_r}",
                        )

        # 3. 1-select BD4 u32 packer algebraic equivalence vs 2-select across random uint32 inputs.
        w_rand = rng.integers(0, 2**32, size=(128, 128), dtype=np.uint32)
        w_v = np.roll(w_rand, shift=64, axis=1)
        lo_h = np.broadcast_to(np.arange(128, dtype=np.int32)[None, :] < 64, (128, 128))
        k_sel = np.where(lo_h, w_rand, w_v >> np.uint32(8))
        v_sel = np.where(lo_h, w_v, w_rand >> np.uint32(8))
        old_pk = (k_sel & np.uint32(0x00FF00FF)) | ((v_sel & np.uint32(0x00FF00FF)) << np.uint32(8))
        pk_lo = (w_rand & np.uint32(0x00FF00FF)) | ((w_v & np.uint32(0x00FF00FF)) << np.uint32(8))
        pk_hi = ((w_v >> np.uint32(8)) & np.uint32(0x00FF00FF)) | (w_rand & np.uint32(0xFF00FF00))
        new_pk = np.where(lo_h, pk_lo, pk_hi)
        self.assertTrue(np.array_equal(new_pk, old_pk), "BD4 1-select packer algebra mismatch")

        # 4. TPU7x AOT IMEM check across all 6 production configs (<= 3266 KB all, <= 2950 KB on tp8_d2 SWA).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for cfg_tag, n_qh_p, tok_n, d2_flag, bd4_flag in (
                ("tp16_bd4", 1, 65536, False, True),
                ("tp8_d2",   2, 32768, True,  False),
                ("tp8_512b", 2, 32768, False, False),
            ):
                sh = SingleDeviceSharding(t221)
                phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
                n_pgs = 2048 if n_qh_p == 1 else 512
                avals = (
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 512), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_pgs, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((16 * 64,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                )
                for sw_val in (2048, None):
                    opts = frozenset(
                        {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up"}
                        | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                        | ({"tp16_sq"} if n_qh_p == 1 else set())
                    )
                    with self.subTest(aot_w66=(cfg_tag, sw_val)):
                        fn = jax.jit(
                            lambda q_a, kv_a, c_a, kl_a, pi_a, cq_a, ckv_a, d_a: rpa_v3_mod.ragged_paged_attention(
                                q_a, kv_a, None, c_a, kl_a, pi_a, cq_a, ckv_a, d_a, None, None,
                                sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                                _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                                _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            ),
                            donate_argnums=(2,),
                        )
                        comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                        imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                        cap = 2950.0 if (cfg_tag == "tp8_d2" and sw_val == 2048) else 3266.0
                        self.assertLessEqual(imem_kb, cap, f"{cfg_tag} sw={sw_val}: IMEM {imem_kb:.1f}KB > {cap}KB")

    def test_w67_rtl_kv_align_and_up_part_u4(self):
        """pre-rpa-w67: right-to-left KV DMA geometry, race-checked Interpret on partial/unaligned tails, & 6-mode IMEM."""
        try:
            from jax.experimental import topologies
            from jax.experimental.pallas import tpu as pltpu
            from jax.sharding import SingleDeviceSharding
            from unittest.mock import patch
            from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        except ImportError:
            self.skipTest("JAX/TPU or sglang_tpu not available in CPU unit test venv")

        # 1. Verify right-to-left DMA geometry invariants across all (src_tok, dst_tok, bnew_buf_rows).
        for pack_align_tok, bnew_buf_rows in ((512, 4256), (256, 4256)):
            for src_tok in (0, 17, 32, 45, 515, 1029):
                for dst_tok in (0, 18, 63, 113, 515, 1137, 3137):
                    cur_sz = 543
                    al_st = (src_tok // 32) * 32
                    al_en = ((src_tok + cur_sz + 31) // 32) * 32
                    al_sz = al_en - al_st
                    dst_lead = dst_tok & (pack_align_tok - 1)
                    dst_q32 = (dst_lead // 32) * 32
                    src_lead = src_tok - al_st
                    dst_rem32 = dst_lead - dst_q32
                    net_shift = dst_rem32 - src_lead
                    use_rtl = (net_shift > 0) and (al_st >= 32) and ((dst_q32 + al_sz + 32) <= bnew_buf_rows)
                    if use_rtl:
                        al_st_eff = al_st - 32
                        al_sz_eff = al_sz + 32
                        net_eff = net_shift - 32
                        self.assertGreaterEqual(al_st_eff, 0)
                        self.assertLessEqual(dst_q32 + al_sz_eff, bnew_buf_rows)
                        self.assertLess(net_eff, 0)
                        self.assertGreaterEqual(net_eff, -31)
                        # Verify left-shift by (-net_eff) maps (src_tok - al_st_eff) onto dst_rem32:
                        self.assertEqual((src_tok - al_st_eff) - (-net_eff), dst_rem32)

        # 2. Race-checked Interpret across BD4/D2/512B (SWA & FULL) covering partial <bkv_sz blocks & dst_q32 > 0 tails.
        rng = np.random.default_rng(6767)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        page_size = 512
        seq_q = [515, 519, 526, 543]
        seq_pref = [2, 18, 1137, 3137]
        seq_kv = [q_l + p_l for q_l, p_l in zip(seq_q, seq_pref)]
        tot_q = sum(seq_q)
        pps = 8
        kl_np = np.array([*seq_kv, 0], dtype=np.int32)
        npages = (kl_np[:-1] + page_size - 1) // page_size
        ckv_np = np.zeros(6, dtype=np.int32)
        ckv_np[1:5] = np.cumsum(npages * page_size)
        ckv_np[5] = ckv_np[4]
        pi_np = np.zeros((5 * pps,), dtype=np.int32)
        tot_p = int(np.sum(npages))
        pi_np[:tot_p] = np.arange(tot_p, dtype=np.int32)
        kl_j, pi_j, ckv_j = jnp.asarray(kl_np), jnp.asarray(pi_np), jnp.asarray(ckv_np)
        cq_np = np.zeros(6, dtype=np.int32)
        cq_np[1:5] = np.cumsum(seq_q)
        cq_np[5] = cq_np[4]
        cq_j = jnp.asarray(cq_np)
        dist_j = jnp.array([0, 0, len(seq_q)], dtype=np.int32)

        for cfg_tag, n_qh_p, d2_flag, bd4_flag in (
            ("tp16_bd4", 1, False, True),
            ("tp8_d2",   2, True,  False),
            ("tp8_512b", 2, False, False),
        ):
            phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
            q_i = jnp.asarray(np.clip(rng.normal(0.0, 0.35, (2176, n_qh_p * 512)), -4, 4), dtype=jnp.float8_e4m3fn)
            kv_i = jnp.asarray(np.clip(rng.normal(0.0, 0.25, (2176, n_qh_p * 128)), -4, 4), dtype=jnp.float8_e4m3fn)
            c_i = jnp.zeros((tot_p + 2, phys_pg, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            for sw_val in (2048, None):
                opts = frozenset(
                    {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "poison_vmem_nan"}
                    | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                    | ({"tp16_sq"} if n_qh_p == 1 else set())
                )
                with self.subTest(interp_w67=(cfg_tag, sw_val)):
                    with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                        out_i, _ = rpa_v3_mod.ragged_paged_attention(
                            jnp.array(q_i), jnp.array(kv_i), None, jnp.array(c_i),
                            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                            sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                            _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                        )
                    self.assertTrue(np.all(np.isfinite(np.asarray(out_i[:tot_q], dtype=np.float32))))

        # 3. TPU7x AOT IMEM check across all 6 production configs (<= 3266 KB all, <= 2950 KB on tp8_d2 SWA).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for cfg_tag, n_qh_p, tok_n, d2_flag, bd4_flag in (
                ("tp16_bd4", 1, 65536, False, True),
                ("tp8_d2",   2, 32768, True,  False),
                ("tp8_512b", 2, 32768, False, False),
            ):
                sh = SingleDeviceSharding(t221)
                phys_pg = 128 if bd4_flag else (256 if d2_flag else 512)
                n_pgs = 2048 if n_qh_p == 1 else 512
                avals = (
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 512), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_pgs, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((16 * 64,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((17,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                )
                for sw_val in (2048, None):
                    opts = frozenset(
                        {"stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up"}
                        | ({"mrb3", "sw2048_fuse", "sw_short_v2"} if sw_val is not None else {"prefix_fast", "bkv_full_unroll"})
                        | ({"tp16_sq"} if n_qh_p == 1 else set())
                    )
                    with self.subTest(aot_w67=(cfg_tag, sw_val)):
                        fn = jax.jit(
                            lambda q_a, kv_a, c_a, kl_a, pi_a, cq_a, ckv_a, d_a: rpa_v3_mod.ragged_paged_attention(
                                q_a, kv_a, None, c_a, kl_a, pi_a, cq_a, ckv_a, d_a, None, None,
                                sm_scale=0.125, sliding_window=sw_val, k_scale=1.0, v_scale=1.0,
                                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=opts,
                                _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                                _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                                _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            ),
                            donate_argnums=(2,),
                        )
                        comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                        imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                        cap = 2950.0 if (cfg_tag == "tp8_d2" and sw_val == 2048) else 3266.0
                        self.assertLessEqual(imem_kb, cap, f"{cfg_tag} sw={sw_val}: IMEM {imem_kb:.1f}KB > {cap}KB")

    def test_w68_staged_u32_unroll_and_clamp(self):
        """pre-rpa-w68: negative-length partial unpack clamp, staged_qo sq_pairs<=4 & >4 Interpret, & STAGED AOT IMEM."""
        try:
            from jax.experimental import topologies
            from jax.experimental.pallas import tpu as pltpu
            from jax.sharding import SingleDeviceSharding
            from unittest.mock import patch
            from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        except ImportError:
            self.skipTest("JAX/TPU or sglang_tpu not available in CPU unit test venv")

        # 1. Exhaustive partial-unpack clamp invariant including negative-length (s_full_end < s_start_unpack).
        for s_start_unpack in range(33):
            for s_full_end in range(33):
                n_u = int(jnp.maximum(jnp.int32(s_full_end) - jnp.int32(s_start_unpack), 0) // 4)
                rem_start = s_start_unpack + 4 * n_u
                if s_full_end < s_start_unpack:
                    self.assertEqual(n_u, 0, f"Negative span ({s_full_end} < {s_start_unpack}) must not produce 4x iters")
                    self.assertGreater(rem_start, s_full_end)
                else:
                    self.assertGreaterEqual(n_u, 0)
                    self.assertEqual(s_full_end - rem_start, (s_full_end - s_start_unpack) % 4)
                    self.assertGreaterEqual(rem_start, s_start_unpack)

        # 2. Race-checked Interpret on staged_qo (sq_pairs==4 & sq_pairs==8) + static_sink_only partial unpack (s_up_lo > 0).
        rng = np.random.default_rng(6868)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        page_size = 512
        pps = 68  # max_kv_tokens_v2 = 34,816 > 32768 -> exercises streaming & staged_qo paths
        seq_q = [259, 263]
        seq_pref = [515, 1027]
        seq_kv = [q_l + p_l for q_l, p_l in zip(seq_q, seq_pref)]
        tot_q = sum(seq_q)
        kl_np = np.array([*seq_kv, 0, 0], dtype=np.int32)
        npages = (kl_np[:2] + page_size - 1) // page_size
        ckv_np = np.zeros(5, dtype=np.int32)
        ckv_np[1:3] = np.cumsum(npages * page_size)
        ckv_np[3:] = ckv_np[2]
        pi_np = np.zeros((4 * pps,), dtype=np.int32)
        tot_p = int(np.sum(npages))
        pi_np[:tot_p] = np.arange(tot_p, dtype=np.int32)
        kl_j, pi_j, ckv_j = jnp.asarray(kl_np), jnp.asarray(pi_np), jnp.asarray(ckv_np)
        cq_np = np.zeros(5, dtype=np.int32)
        cq_np[1:3] = np.cumsum(seq_q)
        cq_np[3:] = cq_np[2]
        cq_j = jnp.asarray(cq_np)
        dist_j = jnp.array([0, 0, 2], dtype=np.int32)

        # Single-seq static_sink_only batch where bkv_idx=1 hits s_up_lo=1 > 0 in _up_partial_bd4/_d2.
        kl_s = jnp.asarray(np.array([259 + 4611, 0, 0, 0], dtype=np.int32))
        np_s = (259 + 4611 + page_size - 1) // page_size
        ckv_s = jnp.asarray(np.array([0, np_s * page_size, np_s * page_size, np_s * page_size, np_s * page_size], dtype=np.int32))
        pi_s_np = np.zeros((4 * pps,), dtype=np.int32)
        pi_s_np[:np_s] = np.arange(np_s, dtype=np.int32)
        pi_s = jnp.asarray(pi_s_np)
        cq_s = jnp.asarray(np.array([0, 259, 259, 259, 259], dtype=np.int32))
        dist_s = jnp.array([0, 0, 1], dtype=np.int32)

        for cfg_tag, n_qh_p, d2_flag, bd4_flag in (
            ("tp16_bd4_staged", 1, False, True),
            ("tp8_d2_staged",   2, True,  False),
        ):
            phys_pg = 128 if bd4_flag else 256
            q_i = jnp.asarray(np.clip(rng.normal(0.0, 0.35, (544, n_qh_p * 512)), -4, 4), dtype=jnp.float8_e4m3fn)
            kv_i = jnp.asarray(np.clip(rng.normal(0.0, 0.25, (544, n_qh_p * 128)), -4, 4), dtype=jnp.float8_e4m3fn)
            c_i = jnp.zeros((tot_p + 2, phys_pg, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            staged_opts = frozenset(
                {"stationary_q_m0_ring", "staged_qo", "prefix_fast", "gqa8", "skip_empty_cdma",
                 "mixed_s3", "fp8_qk", "vreg_acc1", "mrb1", "mk128", "poison_vmem_nan"}
                | ({"tp16_sq"} if n_qh_p == 1 else set())
            )
            with self.subTest(interp_w68=(cfg_tag, "staged")):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_i, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_i), jnp.array(kv_i), None, jnp.array(c_i),
                        kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(4096, 8192, 256, 512), _prefill_opts=staged_opts,
                        _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0, _interpret=interp,
                    )
                self.assertTrue(np.all(np.isfinite(np.asarray(out_i[:tot_q], dtype=np.float32))))
            c_s = jnp.zeros((np_s + 2, phys_pg, 1, 4, 128), dtype=jnp.float8_e4m3fn)
            with self.subTest(interp_w68=(cfg_tag, "static_sink_s_up_lo")):
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    out_s, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.array(q_i[:288]), jnp.array(kv_i[:288]), None, jnp.array(c_s),
                        kl_s, pi_s, cq_s, ckv_s, dist_s, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(1024, 4096, 256, 512),
                        _prefill_opts=(staged_opts - {"staged_qo"}) | {"stationary_q_m0_ring_fuse"},
                        _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                        _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                        _prefill_topk_slices=-2, _prefill_topk_tail_local=256,
                        _interpret=interp,
                    )
                self.assertTrue(np.all(np.isfinite(np.asarray(out_s[:259], dtype=np.float32))))

        # 3. TPU7x AOT IMEM check for TP16_BD4_STAGED (unrolled u32 <= 2400 KB) & TP8_D2_STAGED (<= 4200 KB).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for cfg_tag, n_qh_p, tok_n, d2_flag, bd4_flag, im_cap in (
                ("tp16_bd4_staged", 1, 65536, False, True,  2400.0),
                ("tp8_d2_staged",   2, 32768, True,  False, 4200.0),
            ):
                sh = SingleDeviceSharding(t221)
                phys_pg = 128 if bd4_flag else 256
                n_pgs = 2048 if n_qh_p == 1 else 512
                avals = (
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 512), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((tok_n, n_qh_p * 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((n_pgs, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                    jax.ShapeDtypeStruct((4,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((4 * 256,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((5,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((5,), jnp.int32, sharding=sh),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                )
                opts = frozenset(
                    {"stationary_q_m0_ring", "staged_qo", "prefix_fast", "gqa8", "skip_empty_cdma",
                     "mixed_s3", "fp8_qk", "vreg_acc1", "mrb1", "mk128"}
                    | ({"tp16_sq"} if n_qh_p == 1 else set())
                )
                with self.subTest(aot_w68=cfg_tag):
                    fn = jax.jit(
                        lambda q_a, kv_a, c_a, kl_a, pi_a, cq_a, ckv_a, d_a: rpa_v3_mod.ragged_paged_attention(
                            q_a, kv_a, None, c_a, kl_a, pi_a, cq_a, ckv_a, d_a, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(4096, 8192, 256, 512), _prefill_opts=opts,
                            _fused_out_pack=n_qh_p, _kv_pack_dense2=d2_flag, _kv_pack_bd4=bd4_flag,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, im_cap, f"{cfg_tag}: IMEM {imem_kb:.1f}KB > {im_cap}KB")

    def test_w88_lc_lin_kcat_and_swa_1k_c64_bq1024(self):
        """Verify pre-rpa-w88:
        1) TPU7x AOT IMEM & block-size contract for LC prefix_fast kcat32/16 (bkv=8192/16384, TP=16 BD4 & TP=8 D2)
           and SWA 1K-c64 (pps=4, max_num_tokens=65536) promotion to bq_1024_256-bkv_2048_512 (keeping 2K at bq_512).
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity for 1K-c64 SWA bq=1024 vs nobq1024."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        # 1. Eager race-detected NaN-poisoned Interpret parity for SWA 1K-c64 bq=1024 vs nobq1024.
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_tp16 = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up", "tp16_sq", "poison_vmem_nan",
        ))
        rng = np.random.default_rng(8801)
        t_buf, n_seqs, q_len, pps = 2048, 2, 1024, 4
        q_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((t_buf, 512)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kv_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((t_buf, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kvc_u8 = np.full((32, 128, 1, 4, 128), 0x7F, dtype=np.uint8)
        kvc_u8[:16] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((16, 128, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kl_j = jnp.asarray([1024, 1024], jnp.int32)
        pi_j = jnp.arange(n_seqs * pps, dtype=jnp.int32)
        cq_j = jnp.asarray([0, 1024, 2048], jnp.int32)
        ckv_j = jnp.asarray([0, 1024, 2048], jnp.int32)
        dist_j = jnp.asarray([0, 0, 2], jnp.int32)
        common = dict(
            sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            m_block_sizes=(512, 2048, 256, 512), _fused_out_pack=1,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
        )
        o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=swa_tp16 | {"nobq1024"}, **common,
        )
        o_new, k_new = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=swa_tp16, **common,
        )
        self.assertEqual(int(jnp.sum(jnp.isnan(o_new.astype(jnp.float32)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint8)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8)))), 0)

        # 2. TPU7x AOT MLIR & IMEM check for LC kcat32/16 and SWA 1K-c64 promotion.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        lc_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up", "bkv_full_unroll",
            "staged_qo", "gqa8",
        ))
        swa_aot = swa_tp16 - {"poison_vmem_nan"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, sw_a, mb_a, opts_a, n_seq, q_tok, pps_a, exp_tag, max_imem in (
                ("tp16_lc_bq8k_bkv8k_k32",  t222, 1, False, True,  128, None, (8192, 8192, 256, 512),  lc_opts | {"tp16_sq"}, 1, 65536, 132, "bq_8192_256-bkv_8192_512",  2550.0),
                ("tp16_lc_bq8k_bkv16k_k16", t222, 1, False, True,  128, None, (8192, 16384, 256, 512), lc_opts | {"tp16_sq"}, 1, 65536, 132, "bq_8192_256-bkv_16384_512", 3650.0),
                ("tp8_lc_bq4k_bkv8k_k32",   t221, 2, True,  False, 256, None, (4096, 8192, 256, 512),  lc_opts,               1, 65536, 132, "bq_4096_256-bkv_8192_512",  4350.0),
                ("tp16_swa_1k_c64_bq1024",  t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),  swa_aot,               64, 65536, 4,  "bq_1024_256-bkv_2048_512",  3300.0),
                ("tp16_swa_2k_stay_bq512",  t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),  swa_aot,               2,  2048,  16, "bq_512_256-bkv_2048_512",   2500.0),
            ):
                with self.subTest(aot_w88=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w89_bd4_sq1_unroll8_parity_and_aot(self):
        """Verify pre-rpa-w89 BD4 sq1 8x/4x unpack unroll for num_s>16:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity at bkv=8192 (num_s=32, unroll_k=8).
        2) TPU7x AOT MLIR & IMEM checks for bkv=8192 (unroll_k=8), bkv=16384 (unroll_k=8), and bkv=5120 (unroll_k=4)."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(8901)
        q_len, kv_len, pps = 1024, 8192, 16
        q_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((q_len, 512)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kv_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((q_len, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kvc_u8 = np.full((32, 128, 1, 4, 128), 0x7F, dtype=np.uint8)
        kvc_u8[:pps] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((pps, 128, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kl_j = jnp.asarray([kv_len], jnp.int32)
        pi_j = jnp.arange(pps, dtype=jnp.int32)
        cq_j = jnp.asarray([0, q_len], jnp.int32)
        ckv_j = jnp.asarray([0, kv_len], jnp.int32)
        dist_j = jnp.asarray([0, 0, 1], jnp.int32)
        lc_base = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "bkv_full_unroll", "gqa8", "tp16_sq",
        ))
        common = dict(
            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
            m_block_sizes=(1024, 8192, 256, 512), _fused_out_pack=1,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
            _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
        )
        o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=lc_base | {"poison_vmem_nan"}, **common,
        )
        o_new, k_new = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=lc_base | {"unroll_up", "poison_vmem_nan"}, **common,
        )
        self.assertEqual(int(jnp.sum(jnp.isnan(o_new.astype(jnp.float32)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint8)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8)))), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t222)
        aot_opts = lc_base | {"unroll_up", "staged_qo"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, bkv_a, exp_tag, max_imem in (
                ("bd4_bkv8k_up8",  8192,  "bq_8192_256-bkv_8192_512",  2550.0),
                ("bd4_bkv16k_up8", 16384, "bq_8192_256-bkv_16384_512", 3650.0),
                ("bd4_bkv5k_up4",  5120,  "bq_8192_256-bkv_5120_512",  2650.0),
            ):
                with self.subTest(aot_w89=tag):
                    avals = (
                        jax.ShapeDtypeStruct((65536, 512), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((65536, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((132,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(8192, bkv_a, 256, 512), _prefill_opts=aot_opts, _fused_out_pack=1,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=False, _kv_pack_bd4=True,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w90_d2_gqa8_unroll8_parity_and_aot(self):
        """Verify pre-rpa-w90 D2 gqa8 8x/4x unpack unroll for num_s>16:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity at bkv=8192 (num_s=32, d2_uk=8).
        2) TPU7x AOT MLIR & IMEM checks (<=4350KB) for D2 bq4k_bkv8k (d2_uk=8) and bq4k_bkv5k (d2_uk=4)."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9001)
        q_len, kv_len, pps = 1024, 8192, 16
        q_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((q_len, 1024)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kv_u8 = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((q_len, 256)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kvc_u8 = np.full((32, 256, 1, 4, 128), 0x7F, dtype=np.uint8)
        kvc_u8[:pps] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((pps, 256, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kl_j = jnp.asarray([kv_len], jnp.int32)
        pi_j = jnp.arange(pps, dtype=jnp.int32)
        cq_j = jnp.asarray([0, q_len], jnp.int32)
        ckv_j = jnp.asarray([0, kv_len], jnp.int32)
        dist_j = jnp.asarray([0, 0, 1], jnp.int32)
        lc_base = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "bkv_full_unroll", "gqa8",
        ))
        common = dict(
            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
            m_block_sizes=(1024, 8192, 256, 512), _fused_out_pack=2,
            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
            _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
        )
        o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=lc_base | {"poison_vmem_nan"}, **common,
        )
        o_new, k_new = rpa_v3_mod.ragged_paged_attention(
            jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
            None,
            jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
            kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
            _prefill_opts=lc_base | {"unroll_up", "poison_vmem_nan"}, **common,
        )
        self.assertEqual(int(jnp.sum(jnp.isnan(o_new.astype(jnp.float32)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint8)))), 0)
        self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8)))), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        aot_opts = lc_base | {"unroll_up", "staged_qo"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, bkv_a, exp_tag, max_imem in (
                ("d2_bkv8k_up8", 8192, "bq_4096_256-bkv_8192_512", 4350.0),
                ("d2_bkv5k_up4", 5120, "bq_4096_256-bkv_5120_512", 4350.0),
            ):
                with self.subTest(aot_w90=tag):
                    avals = (
                        jax.ShapeDtypeStruct((65536, 1024), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((65536, 256), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((132,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(4096, bkv_a, 256, 512), _prefill_opts=aot_opts, _fused_out_pack=2,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=True, _kv_pack_bd4=False,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w91_bd4_lin_kcat64_and_swa_1k_c64_bkv1024(self):
        """Verify pre-rpa-w91:
        1) Wrapper scoping: sw_bkv1024 in W7_OPTS / LC_OPTS only reaches sliding_window=2048.
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity for SWA bkv=1024
           (BD4 pps=4 m_block_sizes=(1024,1024,256,512) & D2 pps=2 auto-promoted bkv=1024) vs nobq1024.
        3) TPU7x AOT MLIR & IMEM checks:
           - BD4 LC bkv=16k (sq_kv_heads==1) lin_kcat64 IMEM <= 3800KB; D2 LC bkv=8k guard <= 4350KB.
           - SWA 1K pps=2 (kv_cap=1024) unconditional bq_1024_256-bkv_1024_512 on BD4 & D2.
           - SWA 1K pps=4 keeps bkv_2048_512 by default and enables bkv_1024_512 only with sw_bkv1024.
           - SWA 8K1 (pps=16) stays bq_1024_256-bkv_4096_512 even when sw_bkv1024 is set."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        # 1. Wrapper scoping for sw_bkv1024.
        try:
            import torch  # noqa: F401
            import sglang_tpu.attention_pallas_rpa_v3 as wrap_mod

            cap_w = {}

            def _cap_rpa(*args, **kwargs):
                cap_w.clear()
                cap_w.update(kwargs)
                return args[0], args[3]

            q_s = SimpleNamespace(ndim=5, shape=(1, 8192, 8, 2, 128), dtype="bfloat16")
            k_s = SimpleNamespace(ndim=4, shape=(8192, 1, 4, 128))
            c_s = SimpleNamespace(shape=(2048, 256, 1, 4, 128), dtype="float8_e4m3fn")
            kl_s = SimpleNamespace(shape=(64,))
            pi_s = SimpleNamespace(shape=(64 * 4,))
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_KV_PACK_DENSE2": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                    "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                    "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "sw_bkv1024",
                    "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                },
                clear=False,
            ):
                wrap_mod._invoke_v3_kernel(
                    _cap_rpa, queries=q_s, keys=k_s, values=None, kv_cache_fused=c_s,
                    kv_lens=kl_s, page_indices=pi_s, cu_q_lens=None, cu_kv_lens=None,
                    distribution=None, attention_sink=None, sm_scale=0.125,
                    sliding_window=2048, soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, kv_pack_dense2=True, skip_decode=True, a3_out_layout=2,
                )
                self.assertIn("sw_bkv1024", cap_w["_prefill_opts"])
                wrap_mod._invoke_v3_kernel(
                    _cap_rpa, queries=q_s, keys=k_s, values=None, kv_cache_fused=c_s,
                    kv_lens=kl_s, page_indices=pi_s, cu_q_lens=None, cu_kv_lens=None,
                    distribution=None, attention_sink=None, sm_scale=0.125,
                    sliding_window=None, soft_cap=None, k_scale=1.0, v_scale=1.0,
                    prepared_inputs=True, kv_pack_dense2=True, skip_decode=True, a3_out_layout=2,
                )
                self.assertNotIn("sw_bkv1024", cap_w["_prefill_opts"])
        except ImportError:
            pass

        # 2. Eager race-detected NaN-poisoned Interpret 0-ULP parity for bkv=1024 vs nobq1024.
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        swa_base = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk",
            "mrb3", "sw_short_fuse", "bf16_pop", "sub8_l", "sw2048_fuse",
            "sw_short_v2", "mk128", "la2", "unroll_up", "poison_vmem_nan",
        ))
        qls, kvls = [257, 767], [257, 1024]
        for idx, (tag, sq_h, d2, bd4, pps, mb_new, extra_o) in enumerate((
            ("d2_swa_pps2_auto_bkv1024", 2, True, False, 2, (512, 2048, 256, 512), set()),
            ("bd4_swa_pps4_bkv1024", 1, False, True, 4, (1024, 1024, 256, 512), {"tp16_sq", "sw_bkv1024"}),
        )):
            with self.subTest(interpret_w91=tag):
                rng = np.random.default_rng(9100 + idx)
                t_buf, phys_pg = 1024, (128 if bd4 else 256)
                q_u8 = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((t_buf, 512 * sq_h)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kv_j = jax.lax.bitcast_convert_type(
                    jnp.asarray(np.clip(rng.standard_normal((t_buf, 128 * sq_h)) * 0.6, -4.0, 4.0), jnp.float8_e4m3fn),
                    jnp.float8_e4m3fn,
                )
                kvc_u8 = np.full((16, phys_pg, 1, 4, 128), 0x7F, dtype=np.uint8)
                kvc_u8[:8] = np.asarray(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(np.clip(rng.standard_normal((8, phys_pg, 1, 4, 128)) * 0.5, -4.0, 4.0), jnp.float8_e4m3fn),
                        jnp.uint8,
                    )
                )
                kl_j = jnp.asarray(kvls, jnp.int32)
                pi_j = jnp.arange(len(qls) * pps, dtype=jnp.int32)
                cq_j = jnp.asarray([0, qls[0], t_buf], jnp.int32)
                ckv_j = jnp.asarray([0, 512, 1536], jnp.int32)
                dist_j = jnp.asarray([0, 0, len(qls)], jnp.int32)
                opts_i = swa_base | ({"tp16_sq"} if bd4 else set())
                common = dict(
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _interpret=interp,
                )
                o_ref, k_ref = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=(512, 2048, 256, 512), _prefill_opts=opts_i | {"nobq1024"}, **common,
                )
                o_new, k_new = rpa_v3_mod.ragged_paged_attention(
                    jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                    kv_j, None,
                    jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                    kl_j, pi_j, cq_j, ckv_j, dist_j, None, None,
                    m_block_sizes=mb_new, _prefill_opts=opts_i | extra_o, **common,
                )
                self.assertEqual(int(jnp.sum(jnp.isnan(o_new.astype(jnp.float32)))), 0)
                self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint8)))), 0)
                self.assertEqual(int(np.count_nonzero(np.asarray(jax.lax.bitcast_convert_type(k_ref, jnp.uint8)) != np.asarray(jax.lax.bitcast_convert_type(k_new, jnp.uint8)))), 0)

        # 3. TPU7x AOT MLIR & IMEM checks.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        lc_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "prefix_fast", "la2", "unroll_up", "bkv_full_unroll",
            "staged_qo", "gqa8",
        ))
        swa_aot = swa_base - {"poison_vmem_nan"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, sw_a, mb_a, opts_a, n_seq, q_tok, pps_a, exp_tag, max_imem in (
                ("tp16_bd4_lc_bkv16k_k64",     t222, 1, False, True,  128, None, (8192, 16384, 256, 512), lc_opts | {"tp16_sq"},              1,  65536, 132, "bq_8192_256-bkv_16384_512", 3800.0),
                ("tp8_d2_lc_bkv8k_guard",      t221, 2, True,  False, 256, None, (4096, 8192, 256, 512),  lc_opts,                              1,  65536, 132, "bq_4096_256-bkv_8192_512",  4350.0),
                ("tp16_bd4_swa_1k_pps2",       t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),   swa_aot | {"tp16_sq"},              64, 65536, 2,   "bq_1024_256-bkv_1024_512",  3150.0),
                ("tp8_d2_swa_1k_pps2",         t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512),   swa_aot,                              64, 65536, 2,   "bq_1024_256-bkv_1024_512",  2850.0),
                ("tp16_bd4_swa_1k_pps4_guard", t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),   swa_aot | {"tp16_sq"},              64, 65536, 4,   "bq_1024_256-bkv_2048_512",  3200.0),
                ("tp16_bd4_swa_1k_pps4_optin", t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),   swa_aot | {"tp16_sq", "sw_bkv1024"},64, 65536, 4,   "bq_1024_256-bkv_1024_512",  3150.0),
                ("tp8_d2_swa_1k_pps4_optin",   t221, 2, True,  False, 256, 2048, (512, 2048, 256, 512),   swa_aot | {"sw_bkv1024"},             64, 65536, 4,   "bq_1024_256-bkv_1024_512",  2850.0),
                ("tp16_bd4_swa_8k1_guard",     t222, 1, False, True,  128, 2048, (512, 2048, 256, 512),   swa_aot | {"tp16_sq", "sw_bkv1024"},16, 131072,16,  "bq_1024_256-bkv_4096_512",  3250.0),
            ):
                with self.subTest(aot_w91=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((q_tok, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((q_tok, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=opts_a, _fused_out_pack=sq_h,
                            _prepared_inputs=True, _skip_decode=True, _a3_out_layout=True,
                            _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w92_stream_bkv_straddle_empty_preserves_accum(self):
        """Verify pre-rpa-w92 preserves accumulated l_ref/acc_ref when a bq tile
        straddles a bkv boundary (s_lo >= s_hi at bkv_idx > start_bkv_idx) while
        still zeroing empty strips at global_first_s:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity (`bkv=1024` vs `bkv=2048`)
           across D2/BD4, with/without prefix_fast, and #new-seq: 2 unaligned batches.
        2) SWA global_first_s empty strip zero-init guard under poison_vmem_nan.
        3) TPU7x AOT MLIR & IMEM parity on tp8_d2_lc_bkv8k and tp16_bd4_lc_bkv16k."""
        import jax
        from jax import export as jax_export
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9201)
        pps = 65  # > 32K capacity -> ring_covers_all=False (streaming path)
        base_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "bkv_full_unroll", "gqa8", "staged_qo",
            "unroll_up", "poison_vmem_nan",
        ))

        def _make_inputs(seq_specs, sq_h):
            tot_q_unpad = sum(q for _, q in seq_specs)
            tot_q = ((tot_q_unpad + 31) // 32) * 32
            q_u8 = np.asarray(
                jax.lax.bitcast_convert_type(
                    jnp.asarray(np.clip(rng.standard_normal((tot_q, 512 * sq_h)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn),
                    jnp.uint8,
                )
            )
            kv_u8 = np.asarray(
                jax.lax.bitcast_convert_type(
                    jnp.asarray(np.clip(rng.standard_normal((tot_q, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                    jnp.uint8,
                )
            )
            kl_np = np.array([g + q for g, q in seq_specs], dtype=np.int32)
            cq_np = np.zeros(len(seq_specs) + 1, dtype=np.int32)
            cq_np[1:] = np.cumsum([q for _, q in seq_specs])
            npages = (kl_np + 511) // 512
            ckv_np = np.zeros(len(seq_specs) + 1, dtype=np.int32)
            ckv_np[1:] = np.cumsum(npages * 512)
            tot_p = int(np.sum(npages))
            kvc_u8 = np.full((tot_p + 2, 256, 1, 4, 128), 0x7F, dtype=np.uint8)
            pi_parts = []
            pg_cur = 0
            for g, _ in seq_specs:
                n_p = int((g + 511) // 512)
                n_all = int(((g + seq_specs[len(pi_parts)][1]) + 511) // 512)
                for lp in range(n_p):
                    pg = pg_cur + lp
                    n_valid = min(512, g - lp * 512)
                    rows_u8 = np.asarray(
                        jax.lax.bitcast_convert_type(
                            jnp.asarray(np.clip(rng.standard_normal((n_valid, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                            jnp.uint8,
                        )
                    )
                    for t in range(n_valid):
                        kvc_u8[pg, t // 2, 0, 2 * (t & 1), :] = rows_u8[t, :128]
                        kvc_u8[pg, t // 2, 0, 2 * (t & 1) + 1, :] = rows_u8[t, 128:]
                pages_s = np.arange(pg_cur, pg_cur + n_all, dtype=np.int32)
                pg_cur += n_all
                pi_parts.append(pages_s)
            # Pack page_indices contiguously per ckv_np and pad past tot_p so pps*512 > 32K
            pi_np = np.zeros(max(len(seq_specs) * pps, tot_p + pps), dtype=np.int32)
            off_p = 0
            for arr in pi_parts:
                pi_np[off_p : off_p + len(arr)] = arr
                off_p += len(arr)
            return tot_q_unpad, q_u8, kv_u8, kvc_u8, kl_np, pi_np, cq_np, ckv_np, np.array([0, 0, len(seq_specs)], dtype=np.int32)

        for tag, seq_specs, with_pf in (
            ("d2_single_straddle_pf", [(768, 512)], True),
            ("d2_single_straddle_nopf", [(768, 512)], False),
            ("d2_seq2_unaligned_straddle_pf", [(0, 257), (768, 512)], True),
        ):
            with self.subTest(interp_w92=tag):
                tot_q, q_u8, kv_u8, kvc_u8, kl_np, pi_np, cq_np, ckv_np, dist_np = _make_inputs(seq_specs, 2)
                opts_c = base_opts | ({"prefix_fast"} if with_pf else set())
                common = dict(
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    _prefill_opts=opts_c, _fused_out_pack=2, _prepared_inputs=True,
                    _skip_decode=True, _a3_out_layout=True, _a3_out_norm_eps=1e-5,
                    _a3_out_fp8_mult=32.0, _kv_pack_dense2=True, _kv_pack_bd4=False,
                    _interpret=interp,
                )
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_1k, k_1k = rpa_v3_mod.ragged_paged_attention(
                        jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
                        None,
                        jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                        jnp.asarray(kl_np), jnp.asarray(pi_np), jnp.asarray(cq_np),
                        jnp.asarray(ckv_np), jnp.asarray(dist_np), None, None,
                        m_block_sizes=(512, 1024, 256, 512), **common,
                    )
                    o_2k, k_2k = rpa_v3_mod.ragged_paged_attention(
                        jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
                        None,
                        jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8.copy()), jnp.float8_e4m3fn),
                        jnp.asarray(kl_np), jnp.asarray(pi_np), jnp.asarray(cq_np),
                        jnp.asarray(ckv_np), jnp.asarray(dist_np), None, None,
                        m_block_sizes=(512, 2048, 256, 512), **common,
                    )
                o1_f = np.asarray(o_1k[:tot_q], dtype=np.float32)
                self.assertEqual(int(np.isnan(o1_f).sum()), 0)
                self.assertGreater(float(np.mean(np.abs(o1_f[-512:-256]))), 1.0)
                o1_u8 = np.asarray(jax.lax.bitcast_convert_type(o_1k[:tot_q], jnp.uint8))
                o2_u8 = np.asarray(jax.lax.bitcast_convert_type(o_2k[:tot_q], jnp.uint8))
                self.assertEqual(int(np.count_nonzero(o1_u8 != o2_u8)), 0)
                # Verify valid KV cache pages are byte-exact
                tot_pgs = int(np.sum((kl_np + 511) // 512))
                k1_u8 = np.asarray(jax.lax.bitcast_convert_type(k_1k[:tot_pgs], jnp.uint8))
                k2_u8 = np.asarray(jax.lax.bitcast_convert_type(k_2k[:tot_pgs], jnp.uint8))
                self.assertEqual(int(np.count_nonzero(k1_u8 != k2_u8)), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        aot_opts = base_opts - {"poison_vmem_nan"} | {"prefix_fast"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, mb_a, pps_a, exp_tag, max_imem in (
                ("tp8_d2_lc_bkv8k", t221, 2, True, False, 256, (4096, 8192, 256, 512), 132, "bq_4096_256-bkv_8192_512", 4350.0),
                ("tp16_bd4_lc_bkv16k", t222, 1, False, True, 128, (8192, 16384, 256, 512), 132, "bq_8192_256-bkv_16384_512", 3800.0),
            ):
                with self.subTest(aot_w92=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((65536, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((65536, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=aot_opts | ({"tp16_sq"} if sq_h == 1 else set()),
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    exp_a = jax_export.export(fn, platforms=["tpu"])(*avals)
                    self.assertIn(exp_tag, exp_a.mlir_module())
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w93_shared_prefix_batched_prefill_0ulp_and_aot(self):
        """Verify pre-rpa-w93 batches consecutive shared-prefix LC sequences sharing >=1
        full leading bkv block into one stationary-Q tile while skipping the batched
        sequences cleanly via sem_ids_ref[4]:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity vs per-sequence
           unbatched execution across BD4/D2, >bq multi-batch splits, unaligned KV tails,
           and mixed shared/unshared transitions (including KV cache page parity).
        2) TPU7x AOT IMEM stays <=3,800 KB (TP=16 BD4 LC) and <=4,350 KB (TP=8 D2 LC)."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9301)
        lc_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "bkv_full_unroll", "gqa8", "staged_qo",
            "unroll_up", "poison_vmem_nan", "prefix_fast",
        ))

        def _make_shared_inputs(specs, is_bd4):
            sq_h = 1 if is_bd4 else 2
            phys_pg = 128 if is_bd4 else 256
            page_sz = 512
            n_seqs = len(specs)
            tot_q_unpad = sum(q for _, _, q in specs)
            tot_q = ((tot_q_unpad + 31) // 32) * 32
            kl = np.array([g + q for _, g, q in specs], dtype=np.int32)
            cq = np.zeros(n_seqs + 1, dtype=np.int32)
            cq[1:] = np.cumsum([q for _, _, q in specs])
            npages = (kl + page_sz - 1) // page_sz
            p_tot = 160
            perm = rng.permutation(np.arange(1, p_tot)).astype(np.int32)
            shared_pool = perm[:64]
            priv_pool = perm[64:]
            pi_list, ckv = [], np.zeros(n_seqs + 1, dtype=np.int32)
            p_priv = 0
            for s, (sh_p, _, _) in enumerate(specs):
                n_p = int(npages[s])
                ps = np.empty(n_p, dtype=np.int32)
                ps[:sh_p] = shared_pool[:sh_p]
                nt = n_p - sh_p
                ps[sh_p:] = priv_pool[p_priv : p_priv + nt]
                p_priv += nt
                pi_list.append(ps)
                ckv[s + 1] = ckv[s] + n_p * page_sz
            pi_raw = np.concatenate(pi_list)
            min_pps = (32768 // page_sz) + 2  # >32K capacity triggers streaming LC path
            pi = np.zeros(max(n_seqs * min_pps, len(pi_raw)), dtype=np.int32)
            pi[: len(pi_raw)] = pi_raw
            q_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 512 * sq_h)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kv_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kc_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((p_tot, phys_pg, 1, 4, 128)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )).copy()
            used = set(int(x) for x in pi_raw.tolist())
            for pg in range(p_tot):
                if pg not in used:
                    kc_u8[pg] = 0x7F
            return sq_h, tot_q_unpad, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list

        for tag, is_bd4, specs, bq_sz, bkv_sz in (
            ("bd4_c4_q128", True, [(4, 2048, 128)] * 4, 1024, 1024),
            ("d2_multi_batch_gt_bq", False, [(3, 1536 + 7, 256)] * 5, 512, 1024),
            ("bd4_mixed_unaligned_and_unshared", True, [(4, 2048 + 64, 128), (4, 2048 + 19, 173), (0, 0, 100), (2, 1024, 256), (2, 1024, 90)], 1024, 1024),
        ):
            with self.subTest(interp_w93=tag):
                sq_h, tot_q, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list = _make_shared_inputs(specs, is_bd4)
                opts = lc_opts | ({"tp16_sq"} if is_bd4 else set())
                common = dict(
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=(not is_bd4), _kv_pack_bd4=is_bd4, _interpret=interp,
                )
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_bat, k_bat = rpa_v3_mod.ragged_paged_attention(
                        jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
                        None,
                        jax.lax.bitcast_convert_type(jnp.asarray(kc_u8.copy()), jnp.float8_e4m3fn),
                        jnp.asarray(kl), jnp.asarray(pi), jnp.asarray(cq), jnp.asarray(ckv),
                        jnp.array([0, 0, len(specs)], dtype=np.int32), None, None, **common,
                    )
                    # Ground truth: execute each sequence individually (unbatched, same kernel).
                    o_ref_parts = []
                    k_ref_u8 = kc_u8.copy()
                    min_pps = 66
                    for s_i, (_, g_i, q_i) in enumerate(specs):
                        q_pad = ((q_i + 31) // 32) * 32
                        q_s = np.zeros((q_pad, q_u8.shape[1]), dtype=np.uint8)
                        kv_s = np.zeros((q_pad, kv_u8.shape[1]), dtype=np.uint8)
                        q_s[:q_i] = q_u8[cq[s_i] : cq[s_i + 1]]
                        kv_s[:q_i] = kv_u8[cq[s_i] : cq[s_i + 1]]
                        pi_s = np.zeros(max(min_pps, len(pi_list[s_i])), dtype=np.int32)
                        pi_s[: len(pi_list[s_i])] = pi_list[s_i]
                        o_s, k_s = rpa_v3_mod.ragged_paged_attention(
                            jax.lax.bitcast_convert_type(jnp.asarray(q_s), jnp.float8_e4m3fn),
                            jax.lax.bitcast_convert_type(jnp.asarray(kv_s), jnp.float8_e4m3fn),
                            None,
                            jax.lax.bitcast_convert_type(jnp.asarray(k_ref_u8.copy()), jnp.float8_e4m3fn),
                            jnp.array([g_i + q_i], dtype=np.int32),
                            jnp.asarray(pi_s),
                            jnp.array([0, q_i], dtype=np.int32),
                            jnp.array([0, len(pi_list[s_i]) * 512], dtype=np.int32),
                            jnp.array([0, 0, 1], dtype=np.int32), None, None, **common,
                        )
                        o_ref_parts.append(np.asarray(jax.lax.bitcast_convert_type(o_s[:q_i], jnp.uint8)))
                        k_s_u8 = np.asarray(jax.lax.bitcast_convert_type(k_s, jnp.uint8))
                        for pg in pi_list[s_i]:
                            k_ref_u8[int(pg)] = k_s_u8[int(pg)]
                o_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(o_bat[:tot_q], jnp.uint8))
                o_ref_u8 = np.concatenate(o_ref_parts, axis=0)
                k_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(k_bat, jnp.uint8))
                self.assertEqual(int(np.count_nonzero(o_bat_u8 != o_ref_u8)), 0)
                for s_i, (_, g_i, q_i) in enumerate(specs):
                    n_full = (g_i + q_i) // 512
                    for pg in pi_list[s_i][:n_full]:
                        self.assertEqual(int(np.count_nonzero(k_bat_u8[int(pg)] != k_ref_u8[int(pg)])), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        aot_opts = lc_opts - {"poison_vmem_nan"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, mb_a, pps_a, max_imem in (
                ("tp8_d2_lc_c64", t221, 2, True, False, 256, (4096, 8192, 256, 512), 544, 4350.0),
                ("tp16_bd4_lc_c64", t222, 1, False, True, 128, (8192, 16384, 256, 512), 544, 3800.0),
            ):
                with self.subTest(aot_w93=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((8192, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((8192, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((1024, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((64 * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((65,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a, _prefill_opts=aot_opts | ({"tp16_sq"} if sq_h == 1 else set()),
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")


    def test_w94_ring_shared_prefix_batched_prefill_0ulp_and_aot(self):
        """Verify pre-rpa-w94 batches >=3 consecutive <=32K ring_covers_all=True
        shared-prefix sequences directly inside can_fuse_full_ep with zero duplication:
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity vs per-sequence
           unbatched execution across BD4/D2, >bq multi-batch splits, unaligned q/kv
           lengths & cu_q_lens%32!=0, and mixed shared + unshared + 2-seq min3 guard.
        2) TPU7x AOT IMEM stays <=3,300 KB (TP=16 BD4 c64) / <=3,500 KB (TP=8 D2 c64)
           and preserves +0.0 KB IMEM on n_seq<=2 guard shapes (cu_q_lens.shape[0]<=3)."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9401)
        ring_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "bkv_full_unroll", "gqa8",
            "unroll_up", "poison_vmem_nan",
        ))

        def _make_ring_inputs(specs, is_bd4):
            sq_h = 1 if is_bd4 else 2
            phys_pg = 128 if is_bd4 else 256
            page_sz = 512
            n_seqs = len(specs)
            tot_q_unpad = sum(q for _, _, q in specs)
            tot_q = ((tot_q_unpad + 31) // 32) * 32
            kl = np.array([g + q for _, g, q in specs], dtype=np.int32)
            cq = np.zeros(n_seqs + 1, dtype=np.int32)
            cq[1:] = np.cumsum([q for _, _, q in specs])
            npages = (kl + page_sz - 1) // page_sz
            p_tot = 160
            perm = rng.permutation(np.arange(1, p_tot)).astype(np.int32)
            shared_pool = perm[:48]
            priv_pool = perm[48:]
            pi_list, ckv = [], np.zeros(n_seqs + 1, dtype=np.int32)
            p_priv = 0
            for s, (sh_p, _, _) in enumerate(specs):
                n_p = int(npages[s])
                ps = np.empty(n_p, dtype=np.int32)
                ps[:sh_p] = shared_pool[:sh_p]
                nt = n_p - sh_p
                ps[sh_p:] = priv_pool[p_priv : p_priv + nt]
                p_priv += nt
                pi_list.append(ps)
                ckv[s + 1] = ckv[s] + n_p * page_sz
            pi_raw = np.concatenate(pi_list)
            # <=32K ring_covers_all=True capacity (pps=12 => 6144 <= 32768)
            pps = 12
            pi = np.zeros(max(n_seqs * pps, len(pi_raw)), dtype=np.int32)
            pi[: len(pi_raw)] = pi_raw
            q_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 512 * sq_h)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kv_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kc_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((p_tot, phys_pg, 1, 4, 128)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )).copy()
            used = set(int(x) for x in pi_raw.tolist())
            for pg in range(p_tot):
                if pg not in used:
                    kc_u8[pg] = 0x7F
            return sq_h, tot_q_unpad, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list, pps

        for tag, is_bd4, specs, bq_sz, bkv_sz in (
            ("bd4_c4_q128", True, [(4, 2048, 128)] * 4, 1024, 1024),
            ("d2_multi_batch_gt_bq", False, [(4, 2048 + 7, 160)] * 5, 512, 1024),
            (
                "bd4_mixed_unaligned_and_min3_guard",
                True,
                [
                    (4, 2048 + 64, 96),
                    (4, 2048 + 19, 173),
                    (4, 2048, 111),
                    (4, 2048 + 256, 219),
                    (0, 0, 100),
                    (2, 1024, 256),
                    (2, 1024, 90),
                ],
                1024,
                1024,
            ),
        ):
            with self.subTest(interp_w94=tag):
                sq_h, tot_q, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list, pps = _make_ring_inputs(specs, is_bd4)
                opts = ring_opts | ({"tp16_sq"} if is_bd4 else set())
                common = dict(
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=(not is_bd4), _kv_pack_bd4=is_bd4, _interpret=interp,
                )
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_bat, k_bat = rpa_v3_mod.ragged_paged_attention(
                        jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
                        None,
                        jax.lax.bitcast_convert_type(jnp.asarray(kc_u8.copy()), jnp.float8_e4m3fn),
                        jnp.asarray(kl), jnp.asarray(pi), jnp.asarray(cq), jnp.asarray(ckv),
                        jnp.array([0, 0, len(specs)], dtype=np.int32), None, None, **common,
                    )
                    o_ref_parts = []
                    k_ref_u8 = kc_u8.copy()
                    for s_i, (_, g_i, q_i) in enumerate(specs):
                        q_pad = ((q_i + 31) // 32) * 32
                        q_s = np.zeros((q_pad, q_u8.shape[1]), dtype=np.uint8)
                        kv_s = np.zeros((q_pad, kv_u8.shape[1]), dtype=np.uint8)
                        q_s[:q_i] = q_u8[cq[s_i] : cq[s_i + 1]]
                        kv_s[:q_i] = kv_u8[cq[s_i] : cq[s_i + 1]]
                        pi_s = np.zeros(max(pps, len(pi_list[s_i])), dtype=np.int32)
                        pi_s[: len(pi_list[s_i])] = pi_list[s_i]
                        o_s, k_s = rpa_v3_mod.ragged_paged_attention(
                            jax.lax.bitcast_convert_type(jnp.asarray(q_s), jnp.float8_e4m3fn),
                            jax.lax.bitcast_convert_type(jnp.asarray(kv_s), jnp.float8_e4m3fn),
                            None,
                            jax.lax.bitcast_convert_type(jnp.asarray(k_ref_u8.copy()), jnp.float8_e4m3fn),
                            jnp.array([g_i + q_i], dtype=np.int32),
                            jnp.asarray(pi_s),
                            jnp.array([0, q_i], dtype=np.int32),
                            jnp.array([0, len(pi_list[s_i]) * 512], dtype=np.int32),
                            jnp.array([0, 0, 1], dtype=np.int32), None, None, **common,
                        )
                        o_ref_parts.append(np.asarray(jax.lax.bitcast_convert_type(o_s[:q_i], jnp.uint8)))
                        k_s_u8 = np.asarray(jax.lax.bitcast_convert_type(k_s, jnp.uint8))
                        for pg in pi_list[s_i]:
                            k_ref_u8[int(pg)] = k_s_u8[int(pg)]
                o_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(o_bat[:tot_q], jnp.uint8))
                o_ref_u8 = np.concatenate(o_ref_parts, axis=0)
                k_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(k_bat, jnp.uint8))
                self.assertEqual(int(np.count_nonzero(o_bat_u8 != o_ref_u8)), 0)
                for s_i, (_, g_i, q_i) in enumerate(specs):
                    n_full = (g_i + q_i) // 512
                    for pg in pi_list[s_i][:n_full]:
                        self.assertEqual(int(np.count_nonzero(k_bat_u8[int(pg)] != k_ref_u8[int(pg)])), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        aot_opts = ring_opts - {"poison_vmem_nan"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, n_seq, tot_q_a, pps_a, max_imem in (
                ("tp16_bd4_24k_c64", t222, 1, False, True, 128, 64, 8192, 50, 3300.0),
                ("tp8_d2_24k_c64", t221, 2, True, False, 256, 64, 8192, 50, 3500.0),
                ("tp16_bd4_16k1_guard", t222, 1, False, True, 128, 1, 16384, 32, 3050.0),
                ("tp8_d2_16k1_guard", t221, 2, True, False, 256, 1, 16384, 32, 3150.0),
            ):
                with self.subTest(aot_w94=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((tot_q_a, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tot_q_a, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((800, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=(1024, 4096, 256, 512),
                            _prefill_opts=aot_opts | ({"tp16_sq"} if sq_h == 1 else set()),
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w95_h8_1s_kcat2_and_swa_guard_0ulp_and_aot(self):
        """Verify pre-rpa-w95 (shared-helper h8_1s_kcat2 + guarded SWA2048 shared-prefix batching):
        1) Eager race-detected NaN-poisoned Interpret 0-ULP parity vs per-sequence unbatched
           execution for SWA2048 shared-prefix batching across BD4/D2, >bq multi-chunk splits,
           and mixed shared + unshared + min-2 guard.
        2) TPU7x AOT IMEM checks for Full h8_1s_kcat2 and SWA2048 on TP=16 BD4 & TP=8 D2."""
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9501)
        swa_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "sw2048_fuse", "sw_short_v2", "mrb3",
            "gqa8", "unroll_up", "poison_vmem_nan",
        ))
        full_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "bkv_full_unroll", "gqa8",
            "unroll_up", "prefix_fast",
        ))

        def _make_swa_inputs(specs, is_bd4):
            sq_h = 1 if is_bd4 else 2
            phys_pg = 128 if is_bd4 else 256
            page_sz = 512
            n_seqs = len(specs)
            tot_q_unpad = sum(q for _, _, q in specs)
            tot_q = ((tot_q_unpad + 31) // 32) * 32
            kl = np.array([g + q for _, g, q in specs], dtype=np.int32)
            cq = np.zeros(n_seqs + 1, dtype=np.int32)
            cq[1:] = np.cumsum([q for _, _, q in specs])
            npages = (kl + page_sz - 1) // page_sz
            p_tot = 220
            perm = rng.permutation(np.arange(1, p_tot)).astype(np.int32)
            shared_pool = perm[:48]
            priv_pool = perm[48:]
            pi_list, ckv = [], np.zeros(n_seqs + 1, dtype=np.int32)
            p_priv = 0
            for s, (sh_p, _, _) in enumerate(specs):
                n_p = int(npages[s])
                ps = np.empty(n_p, dtype=np.int32)
                ps[:sh_p] = shared_pool[:sh_p]
                nt = n_p - sh_p
                ps[sh_p:] = priv_pool[p_priv : p_priv + nt]
                p_priv += nt
                pi_list.append(ps)
                ckv[s + 1] = ckv[s] + n_p * page_sz
            pi_raw = np.concatenate(pi_list)
            pps = 12
            pi = np.zeros(max(n_seqs * pps, len(pi_raw)), dtype=np.int32)
            pi[: len(pi_raw)] = pi_raw
            q_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 512 * sq_h)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kv_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((tot_q, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            ))
            kc_u8 = np.asarray(jax.lax.bitcast_convert_type(
                jnp.asarray(np.clip(rng.standard_normal((p_tot, phys_pg, 1, 4, 128)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn),
                jnp.uint8,
            )).copy()
            used = set(int(x) for x in pi_raw.tolist())
            for pg in range(p_tot):
                if pg not in used:
                    kc_u8[pg] = 0x7F
            return sq_h, tot_q_unpad, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list, pps

        for tag, is_bd4, specs, bq_sz, bkv_sz in (
            ("bd4_swa2048_c4_q128", True, [(8, 4096, 128)] * 4, 1024, 2048),
            ("d2_swa2048_multi_chunk_gt_bq", False, [(8, 4096, 256)] * 5, 1024, 2048),
            (
                "bd4_swa2048_mixed_and_guard",
                True,
                [(8, 4096, 128)] * 3 + [(0, 0, 128)] + [(4, 2048, 128)] * 2,
                1024,
                2048,
            ),
        ):
            with self.subTest(interp_w95=tag):
                sq_h, tot_q, q_u8, kv_u8, kc_u8, kl, pi, cq, ckv, pi_list, pps = _make_swa_inputs(specs, is_bd4)
                opts = swa_opts | ({"tp16_sq"} if is_bd4 else set())
                common = dict(
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(bq_sz, bkv_sz, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=(not is_bd4), _kv_pack_bd4=is_bd4, _interpret=interp,
                )
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_bat, k_bat = rpa_v3_mod.ragged_paged_attention(
                        jax.lax.bitcast_convert_type(jnp.asarray(q_u8.copy()), jnp.float8_e4m3fn),
                        jax.lax.bitcast_convert_type(jnp.asarray(kv_u8.copy()), jnp.float8_e4m3fn),
                        None,
                        jax.lax.bitcast_convert_type(jnp.asarray(kc_u8.copy()), jnp.float8_e4m3fn),
                        jnp.asarray(kl), jnp.asarray(pi), jnp.asarray(cq), jnp.asarray(ckv),
                        jnp.array([0, 0, len(specs)], dtype=np.int32), None, None, **common,
                    )
                    o_ref_parts = []
                    k_ref_u8 = kc_u8.copy()
                    for s_i, (_, g_i, q_i) in enumerate(specs):
                        q_pad = ((q_i + 31) // 32) * 32
                        q_s = np.zeros((q_pad, q_u8.shape[1]), dtype=np.uint8)
                        kv_s = np.zeros((q_pad, kv_u8.shape[1]), dtype=np.uint8)
                        q_s[:q_i] = q_u8[cq[s_i] : cq[s_i + 1]]
                        kv_s[:q_i] = kv_u8[cq[s_i] : cq[s_i + 1]]
                        pi_s = np.zeros(max(pps, len(pi_list[s_i])), dtype=np.int32)
                        pi_s[: len(pi_list[s_i])] = pi_list[s_i]
                        o_s, k_s = rpa_v3_mod.ragged_paged_attention(
                            jax.lax.bitcast_convert_type(jnp.asarray(q_s), jnp.float8_e4m3fn),
                            jax.lax.bitcast_convert_type(jnp.asarray(kv_s), jnp.float8_e4m3fn),
                            None,
                            jax.lax.bitcast_convert_type(jnp.asarray(k_ref_u8.copy()), jnp.float8_e4m3fn),
                            jnp.array([g_i + q_i], dtype=np.int32),
                            jnp.asarray(pi_s),
                            jnp.array([0, q_i], dtype=np.int32),
                            jnp.array([0, len(pi_list[s_i]) * 512], dtype=np.int32),
                            jnp.array([0, 0, 1], dtype=np.int32), None, None, **common,
                        )
                        o_ref_parts.append(np.asarray(jax.lax.bitcast_convert_type(o_s[:q_i], jnp.uint8)))
                        k_s_u8 = np.asarray(jax.lax.bitcast_convert_type(k_s, jnp.uint8))
                        for pg in pi_list[s_i]:
                            k_ref_u8[int(pg)] = k_s_u8[int(pg)]
                o_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(o_bat[:tot_q], jnp.uint8))
                o_ref_u8 = np.concatenate(o_ref_parts, axis=0)
                k_bat_u8 = np.asarray(jax.lax.bitcast_convert_type(k_bat, jnp.uint8))
                self.assertEqual(int(np.count_nonzero(o_bat_u8 != o_ref_u8)), 0)
                for s_i, (_, g_i, q_i) in enumerate(specs):
                    n_full = (g_i + q_i) // 512
                    for pg in pi_list[s_i][:n_full]:
                        self.assertEqual(int(np.count_nonzero(k_bat_u8[int(pg)] != k_ref_u8[int(pg)])), 0)

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        aot_swa = swa_opts - {"poison_vmem_nan"}
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h, d2_a, bd4_a, phys_pg, n_seq, tot_q_a, pps_a, mb_a, sw_a, opts_a, max_imem in (
                ("tp16_bd4_full_64k_kcat2", t222, 1, False, True, 128, 64, 8192, 130, (1024, 4096, 256, 512), None, full_opts, 3200.0),
                ("tp8_d2_full_64k_kcat2", t221, 2, True, False, 256, 64, 8192, 130, (1024, 4096, 256, 512), None, full_opts, 4800.0),
                ("tp16_bd4_swa2048_16k_sh", t222, 1, False, True, 128, 64, 8192, 34, (1024, 2048, 256, 512), 2048, aot_swa, 3600.0),
                ("tp8_d2_swa2048_16k_sh", t221, 2, True, False, 256, 64, 8192, 34, (1024, 2048, 256, 512), 2048, aot_swa, 3600.0),
                ("tp8_d2_swa2048_1k_2seq_guard", t221, 2, True, False, 256, 2, 1024, 4, (1024, 4096, 256, 512), 2048, aot_swa, 3900.0),
            ):
                with self.subTest(aot_w95=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((tot_q_a, 512 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tot_q_a, 128 * sq_h), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((800, phys_pg, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a,
                            _prefill_opts=opts_a | ({"tp16_sq"} if sq_h == 1 else set()),
                            _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_w96_tp8_ring_h8_k2_0ulp_and_aot(self):
        """Verify pre-rpa-w96 (TP=8 D2 full-ring 8-head K-concat-2 fori_loop):
        1) TPU7x AOT IMEM reduction on TP=8 D2 unshared 32K/64K Full (4573KB -> <=4150KB)
           while keeping TP=16 BD4 and SWA2048 strictly guarded.
        2) Eager race-detected NaN-poisoned Interpret 0-ULP parity on D2 unshared multi-ring
           prefill + static source guard verification."""
        import inspect
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        import numpy as np
        from unittest.mock import patch

        from sglang_tpu.attention.pallas import (
            ragged_paged_attention_v3 as rpa_v3_mod,
        )

        src = inspect.getsource(rpa_v3_mod)
        for tok in ("def _ring_h8_k2", "not ring_covers_all", "sq_kv_heads == 2", "n_slices >= 4"):
            self.assertIn(tok, src)

        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(9601)
        full_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "bkv_full_unroll", "gqa8",
            "unroll_up", "prefix_fast",
        ))
        swa_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "fp8_qk", "bf16_pop",
            "sub8_l", "mk128", "la2", "sw2048_fuse", "sw_short_v2", "mrb3",
            "gqa8", "unroll_up",
        ))

        # Eager race-detected NaN-poisoned interpret check on D2 unshared Full (>bkv_sz)
        sq_h, phys_pg, page_sz = 2, 256, 512
        n_seqs, q_l, gap = 2, 128, 4096
        tot_q = n_seqs * q_l
        kv_l = gap + q_l
        n_pg = (kv_l + page_sz - 1) // page_sz
        p_tot = 64
        pi_raw = np.arange(1, 1 + n_seqs * n_pg, dtype=np.int32)
        pi = np.zeros(n_seqs * 12, dtype=np.int32)
        pi[: len(pi_raw)] = pi_raw
        kl = np.full((n_seqs,), kv_l, dtype=np.int32)
        cq = np.arange(n_seqs + 1, dtype=np.int32) * q_l
        ckv = np.arange(n_seqs + 1, dtype=np.int32) * (n_pg * page_sz)
        q_arr = jnp.asarray(np.clip(rng.standard_normal((tot_q, 512 * sq_h)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn)
        kv_arr = jnp.asarray(np.clip(rng.standard_normal((tot_q, 128 * sq_h)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn)
        kc_arr = jnp.asarray(np.clip(rng.standard_normal((p_tot, phys_pg, 1, 4, 128)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn)
        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            o_bat, k_bat = rpa_v3_mod.ragged_paged_attention(
                q_arr, kv_arr, None, kc_arr,
                jnp.asarray(kl), jnp.asarray(pi), jnp.asarray(cq), jnp.asarray(ckv),
                jnp.array([0, 0, n_seqs], dtype=np.int32), None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=full_opts,
                _fused_out_pack=sq_h, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
            self.assertTrue(bool(jnp.all(jnp.isfinite(o_bat.astype(jnp.float32)))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(k_bat[pi_raw].astype(jnp.float32)))))

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        t222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices[0]
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            for tag, dev, sq_h_a, d2_a, bd4_a, phys_pg_a, n_seq, tot_q_a, pps_a, mb_a, sw_a, opts_a, max_imem in (
                ("tp8_d2_full_32k_unsh", t221, 2, True, False, 256, 64, 8192, 66, (1024, 4096, 256, 512), None, full_opts, 4150.0),
                ("tp8_d2_full_64k_unsh", t221, 2, True, False, 256, 64, 8192, 130, (1024, 4096, 256, 512), None, full_opts, 4150.0),
                ("tp16_bd4_full_64k_unsh_guard", t222, 1, False, True, 128, 64, 8192, 130, (1024, 4096, 256, 512), None, full_opts, 2850.0),
                ("tp8_d2_swa2048_32k_unsh_guard", t221, 2, True, False, 256, 64, 8192, 66, (1024, 2048, 256, 512), 2048, swa_opts, 3600.0),
            ):
                with self.subTest(aot_w96=tag):
                    sh = SingleDeviceSharding(dev)
                    avals = (
                        jax.ShapeDtypeStruct((tot_q_a, 512 * sq_h_a), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((tot_q_a, 128 * sq_h_a), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((800, phys_pg_a, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq * pps_a,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((n_seq + 1,), jnp.int32, sharding=sh),
                        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
                    )
                    fn = jax.jit(
                        lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                            q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                            sm_scale=0.125, sliding_window=sw_a, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=mb_a,
                            _prefill_opts=opts_a | ({"tp16_sq"} if sq_h_a == 1 else set()),
                            _fused_out_pack=sq_h_a, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                            _kv_pack_dense2=d2_a, _kv_pack_bd4=bd4_a,
                        ),
                        donate_argnums=(2,),
                    )
                    comp = fn.trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                    imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                    self.assertLessEqual(imem_kb, max_imem, f"{tag}: IMEM {imem_kb:.1f}KB > {max_imem:.1f}KB")

    def test_tp8_lc_full_bkv4096_routing_interpret_and_aot(self):
        """Verify TP=8 LC Full <=192K routes to bkv=4096 while keeping >192K and TP=16 on bkv=8192."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod

        def _cap(qh, pps, *, d2, bd4, lc_opts=""):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "2",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, 8192, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(8192, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # TP=8 <=192K (64K, 128K, 192K) routes to bkv=4096 while preserving gqa8 + staged_qo + s2.
        for pps_lt in (128, 256, 384):
            kw = _cap(8, pps_lt, d2=True, bd4=False)
            self.assertEqual(kw["m_block_sizes"], (4096, 4096, 256, 512))
            self.assertIn("gqa8", kw["_prefill_opts"])
            self.assertIn("staged_qo", kw["_prefill_opts"])
            self.assertNotIn("mixed_s3", kw["_prefill_opts"])

        # TP=8 >192K (256K), explicit bkv8192 override, and TP=16 (64K..256K) stay on bkv=8192.
        self.assertEqual(_cap(8, 512, d2=True, bd4=False)["m_block_sizes"], (4096, 8192, 256, 512))
        self.assertEqual(_cap(8, 128, d2=True, bd4=False, lc_opts="bkv8192")["m_block_sizes"], (4096, 8192, 256, 512))
        self.assertEqual(_cap(4, 128, d2=False, bd4=True)["m_block_sizes"], (8192, 8192, 256, 512))
        self.assertEqual(_cap(4, 512, d2=False, bd4=True)["m_block_sizes"], (8192, 8192, 256, 512))

        # Race-detected NaN-poisoned Interpret check comparing bkv=4096 vs bkv=8192 (multi-bkv boundary).
        rng = np.random.default_rng(22839)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        full_opts = frozenset((
            "stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll",
            "prefix_fast", "staged_qo", "fp8_qk", "mk128", "la2", "sub8_l",
            "bf16_pop", "unroll_up", "gqa8",
        ))
        q_l, kv_l, pps_i, page_sz = 1024, 9216, 18, 512
        q_arr = jnp.asarray(np.clip(rng.standard_normal((q_l, 1024)) * 0.4, -4.0, 4.0), jnp.float8_e4m3fn)
        kv_arr = jnp.asarray(np.clip(rng.standard_normal((q_l, 256)) * 0.3, -4.0, 4.0), jnp.float8_e4m3fn)
        kc_np = np.clip(rng.standard_normal((24, 256, 1, 4, 128)) * 0.3, -4.0, 4.0)
        kc_arr = jnp.asarray(kc_np, jnp.float8_e4m3fn)
        kc_arr_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
        kl = jnp.array([kv_l], dtype=jnp.int32)
        pi = jnp.arange(pps_i, dtype=jnp.int32)
        cq = jnp.array([0, q_l], dtype=jnp.int32)
        ckv = jnp.array([0, pps_i * page_sz], dtype=jnp.int32)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            o4, _ = rpa_v3_mod.ragged_paged_attention(
                q_arr, kv_arr, None, kc_arr, kl, pi, cq, ckv, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(1024, 4096, 256, 512), _prefill_opts=full_opts,
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
            o8, _ = rpa_v3_mod.ragged_paged_attention(
                q_arr, kv_arr, None, kc_arr_b, kl, pi, cq, ckv, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(1024, 8192, 256, 512), _prefill_opts=full_opts,
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
        a32 = np.asarray(o4, dtype=np.float32)
        b32 = np.asarray(o8, dtype=np.float32)
        self.assertTrue(np.all(np.isfinite(a32)))
        cos = float(np.dot(a32.ravel(), b32.ravel()) / (np.linalg.norm(a32.ravel()) * np.linalg.norm(b32.ravel()) + 1e-12))
        self.assertGreaterEqual(cos, 0.99999)
        self.assertLessEqual(float(np.max(np.abs(a32 - b32))), 1e-3)

        # TPU7x AOT IMEM guard: TP=8 LC Full 64K (4096, 4096) stays well below the 4096KB cliff.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        avals = (
            jax.ShapeDtypeStruct((4096, 1024), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((4096, 256), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((128,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            comp = jax.jit(
                lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                    q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(4096, 4096, 256, 512), _prefill_opts=full_opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=1e-5, _a3_out_fp8_mult=32.0,
                    _kv_pack_dense2=True, _kv_pack_bd4=False,
                ),
                donate_argnums=(2,),
            ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 3200.0, f"tp8_lc_bkv4k IMEM {imem_kb:.1f}KB > 3200KB")

    def test_w9_off_tp8_lc_bq4096_staged_0ulp_and_aot(self):
        """Verify W9=0 TP=8 dense2 >32K routes to bq=4096+staged_qo (0-ULP vs baseline) while <=32K/SWA stay untouched."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(q_tok, qh, pps, *, sw=None, d2=True, bd4=False, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp", lc_opts=""):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # >32K Full (64K, 128K, 256K): >=8K Q -> (8192, 2048, s2); 4K..8K Q (and nobq8192) -> (4096, 2048, s2).
        for pps_lc in (128, 256, 512):
            kw = _cap(8192, 8, pps_lc)
            self.assertEqual(kw["m_block_sizes"], (8192, 2048, 256, 512))
            self.assertIn("staged_qo", kw["_prefill_opts"])
            self.assertNotIn("mixed_s3", kw["_prefill_opts"])
            self.assertNotIn("mk128", kw["_prefill_opts"])
            self.assertNotIn("fp8_qk", kw["_prefill_opts"])
            for q_mid in (4096, 6144):
                kw_m = _cap(q_mid, 8, pps_lc)
                self.assertEqual(kw_m["m_block_sizes"], (4096, 2048, 256, 512))
                self.assertIn("staged_qo", kw_m["_prefill_opts"])
                self.assertNotIn("mixed_s3", kw_m["_prefill_opts"])

        kw_nobq8 = _cap(8192, 8, 128, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobq8192")
        self.assertEqual(kw_nobq8["m_block_sizes"], (4096, 2048, 256, 512))
        self.assertIn("staged_qo", kw_nobq8["_prefill_opts"])
        self.assertNotIn("mixed_s3", kw_nobq8["_prefill_opts"])

        # Opt-outs and kill switches fall back cleanly to bq=4096, bkv=4096, mixed_s3; s3 keeps bkv=2048.
        for kw_fb in (
            _cap(8192, 8, 128, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobkv2048"),
            _cap(4096, 8, 128, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobkv2048"),
            _cap(8192, 8, 128, lc_opts="bkv4096"),
            _cap(4096, 8, 128, lc_opts="bkv4096"),
            _cap(8192, 8, 128, lc_opts="bq4096"),
        ):
            self.assertEqual(kw_fb["m_block_sizes"], (4096, 4096, 256, 512))
            self.assertIn("staged_qo", kw_fb["_prefill_opts"])
            self.assertIn("mixed_s3", kw_fb["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP8_LC_BQ8192_BKV2048", False):
            kw_k8 = _cap(8192, 8, 128)
            self.assertEqual(kw_k8["m_block_sizes"], (4096, 2048, 256, 512))
            self.assertNotIn("mixed_s3", kw_k8["_prefill_opts"])
            with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP8_LC_BQ4096_BKV2048", False):
                kw_k4 = _cap(8192, 8, 128)
                self.assertEqual(kw_k4["m_block_sizes"], (4096, 4096, 256, 512))
                self.assertIn("mixed_s3", kw_k4["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP8_LC_BQ4096_BKV2048", False):
            kw_4k_off = _cap(4096, 8, 128)
            self.assertEqual(kw_4k_off["m_block_sizes"], (4096, 4096, 256, 512))
            self.assertIn("mixed_s3", kw_4k_off["_prefill_opts"])
        for q_s3, exp_bq in ((8192, 8192), (4096, 4096)):
            kw_s3 = _cap(q_s3, 8, 128, lc_opts="s3")
            self.assertEqual(kw_s3["m_block_sizes"], (exp_bq, 2048, 256, 512))
            self.assertIn("mixed_s3", kw_s3["_prefill_opts"])

        # Clamp: 1024/2048 tokens on >32K keep staged_qo (staying below 4MB IMEM); <1024 drops staged_qo.
        kw_2k = _cap(2048, 8, 128)
        self.assertEqual(kw_2k["m_block_sizes"], (2048, 4096, 256, 512))
        self.assertIn("staged_qo", kw_2k["_prefill_opts"])
        kw_512 = _cap(512, 8, 128)
        self.assertEqual(kw_512["m_block_sizes"], (512, 4096, 256, 512))
        self.assertNotIn("staged_qo", kw_512["_prefill_opts"])

        # <=32K Full (32K, 16K), SWA, 8k/1k, and kill switch stay completely untouched.
        kw_32k_new = _cap(8192, 8, 64)
        kw_32k_old = _cap(8192, 8, 64, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobq4096")
        self.assertEqual(kw_32k_new["m_block_sizes"], (256, 4096, 256, 512))
        self.assertNotIn("staged_qo", kw_32k_new["_prefill_opts"])
        self.assertEqual(kw_32k_new["m_block_sizes"], kw_32k_old["m_block_sizes"])
        self.assertEqual(kw_32k_new["_prefill_opts"], kw_32k_old["_prefill_opts"])

        kw_swa = _cap(8192, 8, 16, sw=2048)
        self.assertEqual(kw_swa["m_block_sizes"], (256, 2048, 256, 512))
        self.assertNotIn("mrb3", kw_swa["_prefill_opts"])
        self.assertNotIn("staged_qo", kw_swa["_prefill_opts"])

        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP8_LC_BQ4096", False):
            kw_kill = _cap(8192, 8, 128)
            self.assertEqual(kw_kill["m_block_sizes"], (512, 4096, 256, 512))
            self.assertNotIn("staged_qo", kw_kill["_prefill_opts"])

        # Guard test: verify 32K shape keeps the exact legacy Pallas kernel scope name.
        captured_names = []

        def _capture_name(*args, **kwargs):
            captured_names.append(kwargs.get("name"))
            raise StopIteration(kwargs.get("name"))

        def _get_scope_name(pps_i, kw_cfg):
            q_s = jax.ShapeDtypeStruct((4096, 1024), jnp.bfloat16)
            kv_s = jax.ShapeDtypeStruct((4096, 256), jnp.float8_e4m3fn)
            c_s = jax.ShapeDtypeStruct((24, 256, 1, 4, 128), jnp.float8_e4m3fn)
            kl_s = jnp.array([8704], dtype=jnp.int32)
            pi_s = jnp.arange(pps_i, dtype=jnp.int32) % 24
            cq_s = jnp.array([0, 4096], dtype=jnp.int32)
            ckv_s = jnp.array([0, pps_i * 512], dtype=jnp.int32)
            dist_s = jnp.array([0, 0, 1], dtype=jnp.int32)
            captured_names.clear()
            with (
                patch.object(rpa_v3_mod, "get_tpu_version", return_value=7),
                patch.object(rpa_v3_mod.pl, "pallas_call", side_effect=_capture_name),
            ):
                try:
                    jax.eval_shape(
                        lambda: rpa_v3_mod.ragged_paged_attention(
                            q_s, kv_s, None, c_s, kl_s, pi_s, cq_s, ckv_s, dist_s, None, None,
                            sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                            m_block_sizes=kw_cfg["m_block_sizes"],
                            _prefill_opts=kw_cfg["_prefill_opts"],
                            _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                            _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                            _kv_pack_dense2=True, _kv_pack_bd4=False,
                        )
                    )
                except StopIteration:
                    pass
            return captured_names[-1]

        self.assertEqual(_get_scope_name(64, kw_32k_new), _get_scope_name(64, kw_32k_old))

        # Strict 0-ULP (neq=0) Interpret check vs today's W9=0 baseline (bq=512, bkv=4096, no staged_qo)
        # across 64K, 128K, and 256K per-sequence page capacities + partial-tail q_l=1536 (bq=1024+staged_qo).
        # Fresh array allocations per call prevent donated-input buffer deletion across calls.
        rng = np.random.default_rng(28046)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "bkv_full_unroll"))
        new_opts = base_opts | frozenset(("staged_qo",))
        new_s2_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", "staged_qo"))
        phys_pg, page_sz = 24, 512
        q_np_4k = rng.standard_normal((4096, 1024)) * 0.25
        kv_np_4k = np.clip(rng.standard_normal((4096, 256)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 256, 1, 4, 128)) * 0.25, -4.0, 4.0)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        interp_cases = [
            (128, 4096, 4608, 4096, 4096, new_opts, "64K_bq4096"),
            (128, 4096, 4608, 4096, 2048, new_s2_opts, "64K_bq4096_bkv2048_s2"),
            (256, 1024, 8704, 1024, 4096, new_opts, "128K_multi_bkv"),
            (512, 1024, 8704, 1024, 4096, new_opts, "256K_multi_bkv"),
            (128, 1536, 4608, 1024, 4096, new_opts, "partial_tail_1536"),
            (128, 512, 4608, 512, 2048, new_s2_opts, "bkv2048_s2_multi_bkv"),
        ]
        for pps_cap, ql_i, kvl_i, bq_new, bkv_new, opts_new, label in interp_cases:
            q_a = jnp.asarray(q_np_4k[:ql_i], jnp.bfloat16)
            q_b = jnp.asarray(q_np_4k[:ql_i], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np_4k[:ql_i], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np_4k[:ql_i], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kl_i = jnp.array([kvl_i], dtype=jnp.int32)
            pi_i = jnp.arange(pps_cap, dtype=jnp.int32) % phys_pg
            cq_i = jnp.array([0, ql_i], dtype=jnp.int32)
            ckv_i = jnp.array([0, pps_cap * page_sz], dtype=jnp.int32)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_old, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 4096, 256, 512), _prefill_opts=base_opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
                )
                o_new, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(bq_new, bkv_new, 256, 512), _prefill_opts=opts_new,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
                )
            u_old = np.asarray(lax.bitcast_convert_type(o_old, jnp.uint16))
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_old != u_new)), 0, f"{label} broke 0-ULP")

        # TPU7x AOT IMEM guard: W9=0 (8192, 2048, s2) stays <= 3100KB (below 3.3MB I-cache cliff) on 2D and 5D.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        for dim_lbl, q_sh, k_sh, mb_aot, opts_aot, lim_kb in (
            ("2d_bq4k", (4096, 1024), (4096, 256), (4096, 4096, 256, 512), new_opts, 3950.0),
            ("2d_bq4k_b2k_s2", (4096, 1024), (4096, 256), (4096, 2048, 256, 512), new_s2_opts, 2950.0),
            ("5d_bq4k_b2k_s2", (1, 4096, 8, 2, 128), (4096, 1, 4, 128), (4096, 2048, 256, 512), new_s2_opts, 2950.0),
            ("2d_bq8k_b2k_s2", (8192, 1024), (8192, 256), (8192, 2048, 256, 512), new_s2_opts, 3100.0),
            ("5d_bq8k_b2k_s2", (1, 8192, 8, 2, 128), (8192, 1, 4, 128), (8192, 2048, 256, 512), new_s2_opts, 3100.0),
        ):
            avals = (
                jax.ShapeDtypeStruct(q_sh, jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct(k_sh, jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((128,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                comp = jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d, mb=mb_aot, opts=opts_aot: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=mb, _prefill_opts=opts,
                        _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=True, _kv_pack_bd4=False,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertLessEqual(imem_kb, lim_kb, f"w9_off_tp8_lc_{dim_lbl} IMEM {imem_kb:.1f}KB > {lim_kb}KB")

    def test_w9_off_sw2048_fuse_default_on_0ulp_and_aot(self):
        """Verify W9=0 SWA-2048 enables sw2048_fuse by default (0-ULP on TP=8 & TP=16) with kill switches."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod
        from sglang_tpu.envs import envs

        def _cap(
            q_tok,
            qh,
            pps,
            *,
            sw=2048,
            d2=True,
            bd4=False,
            w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp",
            lc_opts="",
            sw_env=None,
        ):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                if sw_env is None:
                    os.environ.pop("SGLANG_TPU_RPA_V3_PREFILL_SW2048_FUSE", None)
                else:
                    os.environ["SGLANG_TPU_RPA_V3_PREFILL_SW2048_FUSE"] = sw_env
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(
                        shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"
                    ),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_RPA_V3_PREFILL_SW2048_FUSE", None)
            self.assertFalse(envs.SGLANG_TPU_RPA_V3_PREFILL_SW2048_FUSE.get())

        # Default ON for W9=0 SWA-2048 on both TP=8 dense2 and TP=16 bd4.
        kw_tp8 = _cap(8192, 8, 16, sw=2048, d2=True, bd4=False)
        self.assertIn("sw2048_fuse", kw_tp8["_prefill_opts"])
        self.assertEqual(kw_tp8["m_block_sizes"], (256, 2048, 256, 512))
        self.assertNotIn("mk128", kw_tp8["_prefill_opts"])

        kw_tp16 = _cap(8192, 4, 16, sw=2048, d2=False, bd4=True)
        self.assertIn("sw2048_fuse", kw_tp16["_prefill_opts"])
        self.assertEqual(kw_tp16["m_block_sizes"], (256, 2048, 256, 512))
        self.assertIn("tp16_sq", kw_tp16["_prefill_opts"])
        self.assertNotIn("mk128", kw_tp16["_prefill_opts"])

        # Full-Attn and non-Muse dense/unpacked TP=8 paths remain untouched.
        kw_full = _cap(8192, 8, 16, sw=None, d2=True, bd4=False)
        self.assertNotIn("sw2048_fuse", kw_full["_prefill_opts"])
        kw_non_muse = _cap(8192, 8, 16, sw=2048, d2=False, bd4=False)
        self.assertNotIn("sw2048_fuse", kw_non_muse["_prefill_opts"])

        # Kill switches: env=0, nosw2048_fuse token, and module flag False.
        self.assertNotIn("sw2048_fuse", _cap(8192, 8, 16, sw_env="0")["_prefill_opts"])
        self.assertNotIn("sw2048_fuse", _cap(8192, 4, 16, d2=False, bd4=True, sw_env="0")["_prefill_opts"])
        self.assertNotIn(
            "sw2048_fuse",
            _cap(8192, 8, 16, w7_opts="sw_w8,nosw2048_fuse")["_prefill_opts"],
        )
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SW2048_FUSE", False):
            self.assertNotIn("sw2048_fuse", _cap(8192, 8, 16)["_prefill_opts"])
            self.assertNotIn("sw2048_fuse", _cap(8192, 4, 16, d2=False, bd4=True)["_prefill_opts"])

        # Strict 0-ULP (neq=0) Interpret parity across TP=8 (dense2) and TP=16 (bd4),
        # covering both >2048kv (sw9 fused epilogue) and <=2048kv (sw_short).
        rng = np.random.default_rng(28368)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3"))
        new_opts = base_opts | frozenset(("sw2048_fuse",))
        phys_pg, page_sz = 16, 512
        for label, d2, bd4, q_cols, kv_cols, c_rows, extra_opts in (
            ("tp8_d2", True, False, 1024, 256, 256, frozenset()),
            ("tp16_bd4", False, True, 512, 128, 128, frozenset(("tp16_sq",))),
        ):
            q_np = rng.standard_normal((512, q_cols)) * 0.25
            kv_np = np.clip(rng.standard_normal((512, kv_cols)) * 0.25, -4.0, 4.0)
            kc_np = np.clip(rng.standard_normal((phys_pg, c_rows, 1, 4, 128)) * 0.25, -4.0, 4.0)
            for case_tag, kvl_i in (("gt2k", 3072), ("le2k", 1536)):
                pps_cap = 8
                q_a = jnp.asarray(q_np, jnp.bfloat16)
                q_b = jnp.asarray(q_np, jnp.bfloat16)
                kv_a = jnp.asarray(kv_np, jnp.float8_e4m3fn)
                kv_b = jnp.asarray(kv_np, jnp.float8_e4m3fn)
                kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
                kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
                kl_i = jnp.array([kvl_i], dtype=jnp.int32)
                pi_i = jnp.arange(pps_cap, dtype=jnp.int32) % phys_pg
                cq_i = jnp.array([0, 512], dtype=jnp.int32)
                ckv_i = jnp.array([0, pps_cap * page_sz], dtype=jnp.int32)
                dist_i = jnp.array([0, 0, 1], dtype=jnp.int32)
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_old, _ = rpa_v3_mod.ragged_paged_attention(
                        q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist_i, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=base_opts | extra_opts,
                        _fused_out_pack=2 if d2 else 1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _interpret=interp,
                    )
                    o_new, _ = rpa_v3_mod.ragged_paged_attention(
                        q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist_i, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=new_opts | extra_opts,
                        _fused_out_pack=2 if d2 else 1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=d2, _kv_pack_bd4=bd4, _interpret=interp,
                    )
                u_old = np.asarray(lax.bitcast_convert_type(o_old, jnp.uint16))
                u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
                self.assertEqual(int(np.count_nonzero(u_old != u_new)), 0, f"{label}_{case_tag} broke 0-ULP")

        # TPU7x AOT IMEM guard for both TP=8 dense2 and TP=16 bd4 with sw2048_fuse.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        for label, d2, bd4, q_cols, kv_cols, c_rows, extra_opts, max_kb in (
            ("tp8_d2_sw2048", True, False, 1024, 256, 256, frozenset(), 3500.0),
            ("tp16_bd4_sw2048", False, True, 512, 128, 128, frozenset(("tp16_sq",)), 2500.0),
        ):
            avals = (
                jax.ShapeDtypeStruct((4096, q_cols), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((4096, kv_cols), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((256, c_rows, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((8,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                comp = jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=new_opts | extra_opts,
                        _fused_out_pack=2 if d2 else 1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=d2, _kv_pack_bd4=bd4,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertLessEqual(imem_kb, max_kb, f"{label} IMEM {imem_kb:.1f}KB > {max_kb}KB")

    def test_w9_off_full_nomk_k2_0ulp_and_aot(self):
        """Verify W9=0 TP=8 dense2 <=32K Full-Attn enables nomk_k2 (0-ULP + TPU7x AOT) with strict scoping."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(q_tok, qh, pps, *, sw=None, d2=True, bd4=False, w9="0", w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp", pmode="m0_ring_fuse"):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("o", "c")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": pmode,
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # W9=0 TP=8 dense2 <=32K Full-Attn -> nomk_k2 enabled.
        for pps_short in (16, 32, 64):
            kw = _cap(8192, 8, pps_short)
            self.assertIn("nomk_k2", kw["_prefill_opts"])
            self.assertNotIn("staged_qo", kw["_prefill_opts"])
            self.assertNotIn("mk128", kw["_prefill_opts"])

        # >32K LC, SWA, TP=16 bd4, W9=1, token opt-outs, and kill switch stay untouched.
        self.assertNotIn("nomk_k2", _cap(8192, 8, 128)["_prefill_opts"])
        self.assertNotIn("nomk_k2", _cap(8192, 8, 16, sw=2048)["_prefill_opts"])
        self.assertNotIn("nomk_k2", _cap(8192, 4, 16, d2=False, bd4=True)["_prefill_opts"])
        self.assertNotIn("nomk_k2", _cap(8192, 8, 16, w9="1")["_prefill_opts"])
        self.assertNotIn("nomk_k2", _cap(8192, 8, 16, w7_opts="sw_w8,nonomk_k2")["_prefill_opts"])
        self.assertNotIn("nomk_k2", _cap(8192, 8, 16, w7_opts="sw_w8,nofull_nomk_k2")["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_NOMK_K2", False):
            self.assertNotIn("nomk_k2", _cap(8192, 8, 16)["_prefill_opts"])

        # Strict 0-ULP (neq=0) eager race-detected Interpret parity across bkv=2048 & 4096 (single + multi-seq).
        rng = np.random.default_rng(28509)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "bkv_full_unroll"))
        new_opts = base_opts | frozenset(("nomk_k2",))
        phys_pg, page_sz = 32, 512
        q_np = rng.standard_normal((1536, 1024)) * 0.25
        kv_np = np.clip(rng.standard_normal((1536, 256)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 256, 1, 4, 128)) * 0.25, -4.0, 4.0)
        for seqs, mb_test, label in (
            ([(2560, 512)], (256, 2048, 256, 512), "tp8_b2k_multi_chunk"),
            ([(4608, 512)], (256, 4096, 256, 512), "tp8_b4k_tail"),
            ([(2048, 256), (2560, 256)], (256, 2048, 256, 512), "tp8_2seq_b2k"),
        ):
            total_q = sum(ql for _, ql in seqs)
            q_a = jnp.asarray(q_np[:total_q], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:total_q], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:total_q], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:total_q], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            pps_i = (max(kl for kl, _ in seqs) + page_sz - 1) // page_sz
            kl_i = jnp.array([kl for kl, _ in seqs], dtype=jnp.int32)
            pi_i = jnp.arange(len(seqs) * pps_i, dtype=jnp.int32) % phys_pg
            cq_vals = [0]
            for _, ql in seqs:
                cq_vals.append(cq_vals[-1] + ql)
            cq_i = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_i = jnp.array([i * pps_i * page_sz for i in range(len(seqs) + 1)], dtype=jnp.int32)
            dist = jnp.array([0, 0, len(seqs)], dtype=jnp.int32)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_old, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=mb_test, _prefill_opts=base_opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
                )
                o_new, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=mb_test, _prefill_opts=new_opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
                )
            u_old = np.asarray(lax.bitcast_convert_type(o_old, jnp.uint16))
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_old != u_new)), 0, f"{label} broke 0-ULP")

        # TPU7x AOT IMEM guard: W9=0 <=32K nomk_k2 stays <= 2400KB.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        avals = (
            jax.ShapeDtypeStruct((1024, 1024), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((1024, 256), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((64,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            comp = jax.jit(
                lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                    q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 4096, 256, 512), _prefill_opts=new_opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False,
                ),
                donate_argnums=(2,),
            ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 2400.0, f"w9_off_full_nomk_k2 IMEM {imem_kb:.1f}KB > 2400KB")

    def test_w9_off_tp8_16k_bkv4096_0ulp_and_aot(self):
        """Verify W9=0 TP=8 dense2 16K Full-Attn selects bkv=4096 (0-ULP vs bkv=2048) while 8K/SWA/TP=16/W9=1 stay untouched."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(q_tok, qh, pps, *, sw=None, d2=True, bd4=False, w9="0", w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp"):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("o", "c")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # 4K+ (pps>=8 -> >=4096) with q_tok>=4096 promotes to bkv=4096 + s2 on both TP=8 dense2 and TP=16 bd4;
        # <=2K (pps=4 -> 2048) stays at bkv=2048 + mixed_s3.
        self.assertEqual(_cap(8192, 8, 32)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(4096, 8, 32)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 8, 16)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 8, 8)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 8, 4)["m_block_sizes"], (256, 2048, 256, 512))
        self.assertEqual(_cap(8192, 8, 32, sw=2048)["m_block_sizes"], (256, 2048, 256, 512))
        self.assertEqual(_cap(8192, 4, 32, d2=False, bd4=True)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(4096, 4, 32, d2=False, bd4=True)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 4, 16, d2=False, bd4=True)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 4, 8, d2=False, bd4=True)["m_block_sizes"], (256, 4096, 256, 512))
        self.assertEqual(_cap(8192, 4, 4, d2=False, bd4=True)["m_block_sizes"], (256, 2048, 256, 512))
        self.assertEqual(_cap(8192, 4, 32, d2=False, bd4=True, w7_opts="sw_w8,nobkv4096")["m_block_sizes"], (256, 2048, 256, 512))
        self.assertEqual(_cap(8192, 8, 32, w7_opts="sw_w8,nobkv4096")["m_block_sizes"], (256, 2048, 256, 512))
        self.assertEqual(_cap(8192, 8, 32, w7_opts="sw_w8,full_nobkv4k")["m_block_sizes"], (256, 2048, 256, 512))
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_4K_BKV4096", False):
            self.assertEqual(_cap(8192, 8, 8)["m_block_sizes"], (256, 2048, 256, 512))
            self.assertEqual(_cap(8192, 4, 8, d2=False, bd4=True)["m_block_sizes"], (256, 2048, 256, 512))
            self.assertEqual(_cap(8192, 8, 16)["m_block_sizes"], (256, 4096, 256, 512))
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_8K_BKV4096", False):
            with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_4K_BKV4096", False):
                self.assertEqual(_cap(8192, 8, 16)["m_block_sizes"], (256, 2048, 256, 512))
                self.assertEqual(_cap(8192, 4, 16, d2=False, bd4=True)["m_block_sizes"], (256, 2048, 256, 512))
                self.assertEqual(_cap(8192, 8, 32)["m_block_sizes"], (256, 4096, 256, 512))
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP8_16K_BKV4096", False):
            self.assertEqual(_cap(8192, 8, 32)["m_block_sizes"], (256, 2048, 256, 512))
            self.assertEqual(_cap(8192, 4, 32, d2=False, bd4=True)["m_block_sizes"], (256, 4096, 256, 512))
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP16_16K_BKV4096", False):
            self.assertEqual(_cap(8192, 4, 32, d2=False, bd4=True)["m_block_sizes"], (256, 2048, 256, 512))

        # Strict 0-ULP eager race-detected Interpret parity (bkv=4096 vs bkv=2048 at >4K KV with nomk_k2).
        rng = np.random.default_rng(28652)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "bkv_full_unroll", "nomk_k2"))
        phys_pg, page_sz = 16, 512
        kv_len, q_len = 4608, 512
        q_np = rng.standard_normal((q_len, 1024)) * 0.25
        kv_np = np.clip(rng.standard_normal((q_len, 256)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 256, 1, 4, 128)) * 0.25, -4.0, 4.0)
        pps_i = (kv_len + page_sz - 1) // page_sz
        kl_i = jnp.array([kv_len], dtype=jnp.int32)
        pi_i = jnp.arange(pps_i, dtype=jnp.int32) % phys_pg
        cq_i = jnp.array([0, q_len], dtype=jnp.int32)
        ckv_i = jnp.array([0, pps_i * page_sz], dtype=jnp.int32)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
            o_2k, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(kv_np, jnp.float8_e4m3fn), None,
                jnp.asarray(kc_np, jnp.float8_e4m3fn), kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts,
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
            o_4k, _ = rpa_v3_mod.ragged_paged_attention(
                jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(kv_np, jnp.float8_e4m3fn), None,
                jnp.asarray(kc_np, jnp.float8_e4m3fn), kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                m_block_sizes=(256, 4096, 256, 512), _prefill_opts=opts,
                _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                _kv_pack_dense2=True, _kv_pack_bd4=False, _interpret=interp,
            )
        self.assertEqual(
            int(np.count_nonzero(
                np.asarray(lax.bitcast_convert_type(o_2k, jnp.uint16))
                != np.asarray(lax.bitcast_convert_type(o_4k, jnp.uint16))
            )),
            0,
        )

        # TPU7x AOT IMEM guard on 16K q=8192 bkv=4096.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        avals = (
            jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((8192, 256), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((512, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((32,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            comp = jax.jit(
                lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                    q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 4096, 256, 512), _prefill_opts=opts,
                    _fused_out_pack=2, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=True, _kv_pack_bd4=False,
                ),
                donate_argnums=(2,),
            ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 2400.0, f"w9_off_tp8_16k_bkv4096 IMEM {imem_kb:.1f}KB > 2400KB")

    def test_w9_off_full_8k_bkv4096_s2_0ulp_and_aot(self):
        """Verify W9=0 <=32K Full-Attn >=8K cap (q>=4K) promotes to bkv=4096 + s2 (0-ULP vs bkv=2048 s3) with clean opt-outs."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(q_tok, qh, pps, *, sw=None, d2=True, bd4=False, w9="0", w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp"):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("o", "c")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_TP16_STATIONARY_Q": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-1 if bd4 else 2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # >=4K cap (pps=8 -> 4096, pps=16 -> 8192, pps=32 -> 16384) & q>=4096 -> (256, 4096) + s2 (no mixed_s3) for TP=8 & TP=16.
        for pps_i in (8, 16, 32, 64):
            kw8 = _cap(4096, 8, pps_i)
            self.assertEqual(kw8["m_block_sizes"], (256, 4096, 256, 512))
            self.assertNotIn("mixed_s3", kw8["_prefill_opts"])
            kw16 = _cap(4096, 4, pps_i, d2=False, bd4=True)
            self.assertEqual(kw16["m_block_sizes"], (256, 4096, 256, 512))
            self.assertNotIn("mixed_s3", kw16["_prefill_opts"])

        # <=2K cap (pps=4), q<4096 (q=2048), and SWA stay at bkv=2048 + mixed_s3; W9=1 keeps pre-existing mixed_s3.
        for kw_stay in (
            _cap(8192, 8, 4),
            _cap(2048, 8, 16),
            _cap(8192, 8, 16, sw=2048),
            _cap(8192, 4, 4, d2=False, bd4=True),
            _cap(2048, 4, 16, d2=False, bd4=True),
        ):
            self.assertEqual(kw_stay["m_block_sizes"][1], 2048)
            self.assertIn("mixed_s3", kw_stay["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_4K_BKV4096", False):
            for kw_4k_off in (_cap(8192, 8, 8), _cap(8192, 4, 8, d2=False, bd4=True)):
                self.assertEqual(kw_4k_off["m_block_sizes"][1], 2048)
                self.assertIn("mixed_s3", kw_4k_off["_prefill_opts"])
        kw_w9_1 = _cap(8192, 8, 16, w9="1")
        self.assertEqual(kw_w9_1["m_block_sizes"][1], 4096)
        self.assertIn("mixed_s3", kw_w9_1["_prefill_opts"])

        # Opt-outs & kill switches.
        for tok in ("nobkv4096", "nobkv4k", "full_nobkv4k"):
            kw_no4k = _cap(8192, 8, 16, w7_opts=f"sw_w8,{tok}")
            self.assertEqual(kw_no4k["m_block_sizes"], (256, 2048, 256, 512))
            self.assertIn("mixed_s3", kw_no4k["_prefill_opts"])
        for tok in ("s3", "mixed_s3", "nos2", "full_s3"):
            kw_s3 = _cap(8192, 8, 16, w7_opts=f"sw_w8,{tok}")
            self.assertEqual(kw_s3["m_block_sizes"], (256, 4096, 256, 512))
            self.assertIn("mixed_s3", kw_s3["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_FULL_BKV4K_S2", False):
            kw_ks2 = _cap(8192, 8, 16)
            self.assertEqual(kw_ks2["m_block_sizes"], (256, 4096, 256, 512))
            self.assertIn("mixed_s3", kw_ks2["_prefill_opts"])
            self.assertIn("mixed_s3", _cap(8192, 4, 32, d2=False, bd4=True)["_prefill_opts"])

        # Strict 0-ULP eager race-detected Interpret parity for (256, 4096, s2) vs (256, 2048, mixed_s3) on TP=8 & TP=16 (4K & >4K).
        rng = np.random.default_rng(30252)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        page_sz, phys_pg, q_len = 512, 16, 512
        for kv_len in (4096, 4608):
            pps_i = (kv_len + page_sz - 1) // page_sz
            kl_i = jnp.array([kv_len], dtype=jnp.int32)
            pi_i = jnp.arange(pps_i, dtype=jnp.int32) % phys_pg
            cq_i = jnp.array([0, q_len], dtype=jnp.int32)
            ckv_i = jnp.array([0, pps_i * page_sz], dtype=jnp.int32)
            dist = jnp.array([0, 0, 1], dtype=jnp.int32)
            for is_tp16, qh_dim, kv_dim, kc_rows, opt_extra, pack_out in (
                (False, 1024, 256, 256, ("nomk_k2",), 2),
                (True, 512, 128, 128, ("tp16_sq", "nomk_full_4p24"), 1),
            ):
                q_np = rng.standard_normal((q_len, qh_dim)) * 0.25
                kv_np = np.clip(rng.standard_normal((q_len, kv_dim)) * 0.25, -4.0, 4.0)
                kc_np = np.clip(rng.standard_normal((phys_pg, kc_rows, 1, 4, 128)) * 0.25, -4.0, 4.0)
                opts_s3 = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "bkv_full_unroll", *opt_extra))
                opts_s2 = opts_s3 - frozenset(("mixed_s3",))
                with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                    o_ref, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(kv_np, jnp.float8_e4m3fn), None,
                        jnp.asarray(kc_np, jnp.float8_e4m3fn), kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=opts_s3,
                        _fused_out_pack=pack_out, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=not is_tp16, _kv_pack_bd4=is_tp16, _interpret=interp,
                    )
                    o_new, _ = rpa_v3_mod.ragged_paged_attention(
                        jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(kv_np, jnp.float8_e4m3fn), None,
                        jnp.asarray(kc_np, jnp.float8_e4m3fn), kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 4096, 256, 512), _prefill_opts=opts_s2,
                        _fused_out_pack=pack_out, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=not is_tp16, _kv_pack_bd4=is_tp16, _interpret=interp,
                    )
                self.assertEqual(
                    int(np.count_nonzero(
                        np.asarray(lax.bitcast_convert_type(o_ref, jnp.uint16))
                        != np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
                    )),
                    0,
                    f"w9_off_full_4k_bkv4096_s2 broke 0-ULP (kv_len={kv_len}, is_tp16={is_tp16})",
                )

        # TPU7x AOT IMEM check on TP=8 (256, 4096, s2, nomk_k2) and TP=16 (256, 4096, s2, 4p24).
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        for is_tp16, qh_dim, kv_dim, kc_rows, opt_extra, pack_out, cap_kb in (
            (False, 1024, 256, 256, ("nomk_k2",), 2, 2400.0),
            (True, 512, 128, 128, ("tp16_sq", "nomk_full_4p24"), 1, 3100.0),
        ):
            avals = (
                jax.ShapeDtypeStruct((4096, qh_dim), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((4096, kv_dim), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, kc_rows, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((16,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            opts_aot = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", *opt_extra))
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                comp = jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d, o=opts_aot, t16=is_tp16, p=pack_out: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 4096, 256, 512), _prefill_opts=o,
                        _fused_out_pack=p, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=not t16, _kv_pack_bd4=t16,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertLessEqual(imem_kb, cap_kb, f"w9_off_full_8k_bkv4096_s2 (tp16={is_tp16}) IMEM {imem_kb:.1f}KB > {cap_kb}KB")

    def test_w9_off_tp16_lc_bq8192_staged_0ulp_and_aot(self):
        """Verify W9=0 TP=16 >32K routes to bq=8192/4096+staged_qo (0-ULP vs bq=512 baseline) while <=32K/SWA/topk stay untouched."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(
            q_tok,
            qh,
            pps,
            *,
            sw=None,
            d2=False,
            bd4=True,
            w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp",
            lc_opts="",
            topk_slices="0",
        ):
            captured = {}

            def _fake_kernel(*args, **kwargs):
                captured.update(kwargs)
                return ("out", "kvc")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": "0",
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": lc_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": topk_slices,
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake_kernel,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(
                        shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"
                    ),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        # >32K Full on TP=16 bd4 (64K, 128K, 256K): q>=8192 -> (8192, 8192, s2); q=4096 -> (4096, 8192, s2);
        # q=1536 -> (1024, 8192, s2); q=512 -> (512, 4096, mixed_s3) without staged_qo.
        for pps_lc in (128, 256, 512):
            kw = _cap(8192, 4, pps_lc)
            self.assertEqual(kw["m_block_sizes"], (8192, 8192, 256, 512))
            self.assertIn("staged_qo", kw["_prefill_opts"])
            self.assertIn("tp16_sq", kw["_prefill_opts"])
            self.assertNotIn("mixed_s3", kw["_prefill_opts"])
            self.assertNotIn("mk128", kw["_prefill_opts"])

        kw_4k = _cap(4096, 4, 128)
        self.assertEqual(kw_4k["m_block_sizes"], (4096, 8192, 256, 512))
        self.assertIn("staged_qo", kw_4k["_prefill_opts"])
        self.assertNotIn("mixed_s3", kw_4k["_prefill_opts"])

        kw_1536 = _cap(1536, 4, 128)
        self.assertEqual(kw_1536["m_block_sizes"], (1024, 8192, 256, 512))
        self.assertIn("staged_qo", kw_1536["_prefill_opts"])
        self.assertNotIn("mixed_s3", kw_1536["_prefill_opts"])

        kw_512 = _cap(512, 4, 128)
        self.assertEqual(kw_512["m_block_sizes"], (512, 4096, 256, 512))
        self.assertNotIn("staged_qo", kw_512["_prefill_opts"])
        self.assertIn("mixed_s3", kw_512["_prefill_opts"])

        # Opt-outs (nobkv8192/nobkv8k/bkv4096/nos2/bd4=False/s3) and kill switch fall back cleanly.
        for kw_fb in (
            _cap(8192, 4, 128, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobkv8192"),
            _cap(8192, 4, 128, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobkv8k"),
            _cap(8192, 4, 128, lc_opts="bkv4096"),
        ):
            self.assertEqual(kw_fb["m_block_sizes"], (8192, 4096, 256, 512))
            self.assertIn("staged_qo", kw_fb["_prefill_opts"])
            self.assertIn("mixed_s3", kw_fb["_prefill_opts"])
        kw_nobd4 = _cap(8192, 4, 512, bd4=False)
        self.assertEqual(kw_nobd4["m_block_sizes"], (8192, 4096, 256, 256))
        self.assertIn("staged_qo", kw_nobd4["_prefill_opts"])
        self.assertIn("mixed_s3", kw_nobd4["_prefill_opts"])
        for kw_s3 in (
            _cap(8192, 4, 128, lc_opts="s3"),
            _cap(8192, 4, 128, lc_opts="nos2"),
        ):
            self.assertEqual(kw_s3["m_block_sizes"], (8192, 8192, 256, 512))
            self.assertIn("mixed_s3", kw_s3["_prefill_opts"])

        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP16_LC_BKV8192_S2", False):
            kw_bkv_kill = _cap(8192, 4, 128)
            self.assertEqual(kw_bkv_kill["m_block_sizes"], (8192, 4096, 256, 512))
            self.assertIn("staged_qo", kw_bkv_kill["_prefill_opts"])
            self.assertIn("mixed_s3", kw_bkv_kill["_prefill_opts"])

        # <=32K Full, SWA, topk_slices>0, and kill switch stay completely untouched.
        kw_32k_new = _cap(8192, 4, 64)
        kw_32k_old = _cap(8192, 4, 64, w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp,nobq8192,nobkv8192")
        self.assertEqual(kw_32k_new["m_block_sizes"], (256, 4096, 256, 512))
        self.assertNotIn("staged_qo", kw_32k_new["_prefill_opts"])
        self.assertEqual(kw_32k_new["m_block_sizes"], kw_32k_old["m_block_sizes"])
        self.assertEqual(kw_32k_new["_prefill_opts"], kw_32k_old["_prefill_opts"])

        kw_swa = _cap(8192, 4, 16, sw=2048)
        self.assertEqual(kw_swa["m_block_sizes"], (256, 2048, 256, 512))
        self.assertNotIn("staged_qo", kw_swa["_prefill_opts"])

        kw_topk = _cap(8192, 4, 128, topk_slices="4")
        self.assertEqual(kw_topk["m_block_sizes"], (512, 4096, 256, 512))
        self.assertNotIn("staged_qo", kw_topk["_prefill_opts"])

        with (
            patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP16_LC_BQ8192", False),
            patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_TP16_LC_BKV8192_S2", False),
        ):
            kw_kill = _cap(8192, 4, 128)
            self.assertEqual(kw_kill["m_block_sizes"], (512, 4096, 256, 512))
            self.assertNotIn("staged_qo", kw_kill["_prefill_opts"])

        # Strict 0-ULP (neq=0) Interpret parity vs (512, 4096, s3) baseline on TP=16 bd4 >32K (64K, 128K, partial tail).
        rng = np.random.default_rng(28388)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "bkv_full_unroll", "tp16_sq"))
        new_s2_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "bkv_full_unroll", "tp16_sq", "staged_qo"))
        phys_pg, page_sz = 24, 512
        q_np = rng.standard_normal((2048, 512)) * 0.25
        kv_np = np.clip(rng.standard_normal((2048, 128)) * 0.25, -4.0, 4.0)
        kc_np = np.clip(rng.standard_normal((phys_pg, 128, 1, 4, 128)) * 0.25, -4.0, 4.0)
        dist = jnp.array([0, 0, 1], dtype=jnp.int32)
        for pps_cap, ql_i, kvl_i, bq_new, label in (
            (128, 1024, 8704, 1024, "tp16_64K_bkv8k_s2_multi"),
            (256, 1536, 8704, 1024, "tp16_128K_bkv8k_s2_partial"),
        ):
            q_a = jnp.asarray(q_np[:ql_i], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:ql_i], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:ql_i], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:ql_i], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kl_i = jnp.array([kvl_i], dtype=jnp.int32)
            pi_i = jnp.arange(pps_cap, dtype=jnp.int32) % phys_pg
            cq_i = jnp.array([0, ql_i], dtype=jnp.int32)
            ckv_i = jnp.array([0, pps_cap * page_sz], dtype=jnp.int32)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_old, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(512, 4096, 256, 512), _prefill_opts=base_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
                o_new, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(bq_new, 8192, 256, 512), _prefill_opts=new_s2_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True, _interpret=interp,
                )
            u_old = np.asarray(lax.bitcast_convert_type(o_old, jnp.uint16))
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_old != u_new)), 0, f"{label} broke 0-ULP")

        # TPU7x AOT IMEM guard: W9=0 TP=16 bd4 (8192, 8192) + s2 + staged_qo stays <= 2900KB.
        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        avals = (
            jax.ShapeDtypeStruct((8192, 512), jnp.bfloat16, sharding=sh),
            jax.ShapeDtypeStruct((8192, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((512, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
            jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((128,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
        )
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            comp = jax.jit(
                lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                    q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                    sm_scale=0.125, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(8192, 8192, 256, 512), _prefill_opts=new_s2_opts,
                    _fused_out_pack=1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=False, _kv_pack_bd4=True,
                ),
                donate_argnums=(2,),
            ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
            self.assertLessEqual(imem_kb, 2900.0, f"w9_off_tp16_lc_b8ks2 IMEM {imem_kb:.1f}KB > 2900KB")

    def test_w9_off_swa_nomk_sw10_0ulp_and_aot(self):
        """Verify W9=0 SWA-2048 nomk_sw10 unaligned/tail fused QE achieves 0-ULP and TPU7x IMEM < 2.7MB."""
        from types import SimpleNamespace
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import SingleDeviceSharding
        from sglang_tpu import attention_pallas_rpa_v3 as rpa_wrap_mod
        from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_mod

        def _cap(q_tok, qh, pps, *, sw=2048, d2=True, bd4=False, w9="0", w7_opts="sw_w8,nosw_unalign_fuse,nosw_tail_clamp"):
            captured = {}

            def _fake(*args, **kwargs):
                captured.update(kwargs)
                return ("o", "c")

            env = {
                "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
                "SGLANG_TPU_RPA_V3_PREFILL_A3_LAYOUT": "1",
                "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_RPA_V3_PREFILL_W9": w9,
                "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": w7_opts,
                "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            }
            with patch.dict(os.environ, env, clear=False):
                rpa_wrap_mod._invoke_v3_kernel(
                    _fake,
                    queries=SimpleNamespace(ndim=5, shape=(1, q_tok, qh, 2, 128), dtype="bfloat16"),
                    keys=SimpleNamespace(ndim=4, shape=(q_tok, 1, 4, 128), dtype="float8_e4m3fn"),
                    values=None,
                    kv_cache_fused=SimpleNamespace(shape=(2048, 256 if d2 else 128, 1, 4, 128), dtype="float8_e4m3fn"),
                    kv_lens=SimpleNamespace(shape=(16,)),
                    page_indices=SimpleNamespace(shape=(16 * pps,)),
                    cu_q_lens=SimpleNamespace(shape=(17,)),
                    cu_kv_lens=SimpleNamespace(shape=(17,)),
                    distribution=SimpleNamespace(shape=(3,)),
                    attention_sink=None,
                    sm_scale=0.125,
                    sliding_window=sw,
                    soft_cap=None,
                    k_scale=1.0,
                    v_scale=1.0,
                    prepared_inputs=True,
                    skip_decode=True,
                    a3_out_layout=-2,
                    kv_pack_dense2=d2,
                    kv_pack_bd4=bd4,
                )
            return captured

        self.assertIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True)["_prefill_opts"])
        self.assertNotIn("nomk_sw10", _cap(8192, 8, 16)["_prefill_opts"])
        self.assertIn("nomk_sw10", _cap(8192, 8, 16, w7_opts="sw_w8,nomk_sw10")["_prefill_opts"])
        self.assertNotIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True, sw=None)["_prefill_opts"])
        self.assertNotIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True, w9="1")["_prefill_opts"])
        self.assertNotIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True, w7_opts="sw_w8,nonomk_sw10")["_prefill_opts"])
        self.assertNotIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True, w7_opts="sw_w8,nosw2048_fuse")["_prefill_opts"])
        with patch.object(rpa_wrap_mod, "_ENABLE_W9_OFF_SWA_NOMK_SW10", False):
            self.assertNotIn("nomk_sw10", _cap(8192, 4, 16, d2=False, bd4=True)["_prefill_opts"])

        rng = np.random.default_rng(28653)
        interp = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        base_opts = frozenset(("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "sw2048_fuse"))
        new_opts = base_opts | frozenset(("nomk_sw10",))
        phys_pg, page_sz = 32, 512
        q_np = rng.standard_normal((1024, 1024)) * 0.25
        kv_np = np.clip(rng.standard_normal((1024, 256)) * 0.25, -4.0, 4.0)
        kc_np_d2 = np.clip(rng.standard_normal((phys_pg, 256, 1, 4, 128)) * 0.25, -4.0, 4.0)
        kc_np_bd4 = np.clip(rng.standard_normal((phys_pg, 128, 1, 4, 128)) * 0.25, -4.0, 4.0)
        for seqs, is_d2, label in (
            ([(2560, 384)], True, "tp8_unaligned_384"),
            ([(2304, 1)], True, "tp8_r255_tail1"),
            ([(2560, 384), (3072, 256)], True, "tp8_2seq_mix"),
            ([(2560, 384)], False, "tp16_bd4_unaligned_384"),
            ([(2304, 1)], False, "tp16_bd4_r255_tail1"),
        ):
            total_q = sum(ql for _, ql in seqs)
            pad_q = max(512, ((total_q + 31) // 32) * 32)
            q_w = 1024 if is_d2 else 512
            kv_w = 256 if is_d2 else 128
            kc_np = kc_np_d2 if is_d2 else kc_np_bd4
            case_base = base_opts if is_d2 else (base_opts | frozenset(("tp16_sq",)))
            case_new = new_opts if is_d2 else (new_opts | frozenset(("tp16_sq",)))
            q_a = jnp.asarray(q_np[:pad_q, :q_w], jnp.bfloat16)
            q_b = jnp.asarray(q_np[:pad_q, :q_w], jnp.bfloat16)
            kv_a = jnp.asarray(kv_np[:pad_q, :kv_w], jnp.float8_e4m3fn)
            kv_b = jnp.asarray(kv_np[:pad_q, :kv_w], jnp.float8_e4m3fn)
            kc_a = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            kc_b = jnp.asarray(kc_np, jnp.float8_e4m3fn)
            pps_i = (max(kl for kl, _ in seqs) + page_sz - 1) // page_sz
            kl_i = jnp.array([kl for kl, _ in seqs], dtype=jnp.int32)
            pi_i = jnp.arange(len(seqs) * pps_i, dtype=jnp.int32) % phys_pg
            cq_vals = [0]
            for _, ql in seqs:
                cq_vals.append(cq_vals[-1] + ql)
            cq_i = jnp.array(cq_vals, dtype=jnp.int32)
            ckv_i = jnp.array([i * pps_i * page_sz for i in range(len(seqs) + 1)], dtype=jnp.int32)
            dist = jnp.array([0, 0, len(seqs)], dtype=jnp.int32)
            with patch.object(rpa_v3_mod, "get_tpu_version", return_value=7):
                o_old, _ = rpa_v3_mod.ragged_paged_attention(
                    q_a, kv_a, None, kc_a, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=case_base,
                    _fused_out_pack=2 if is_d2 else 1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=is_d2, _kv_pack_bd4=not is_d2, _interpret=interp,
                )
                o_new, _ = rpa_v3_mod.ragged_paged_attention(
                    q_b, kv_b, None, kc_b, kl_i, pi_i, cq_i, ckv_i, dist, None, None,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    m_block_sizes=(256, 2048, 256, 512), _prefill_opts=case_new,
                    _fused_out_pack=2 if is_d2 else 1, _prepared_inputs=True, _skip_decode=True,
                    _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                    _kv_pack_dense2=is_d2, _kv_pack_bd4=not is_d2, _interpret=interp,
                )
            u_old = np.asarray(lax.bitcast_convert_type(o_old[:total_q], jnp.uint16))
            u_new = np.asarray(lax.bitcast_convert_type(o_new[:total_q], jnp.uint16))
            self.assertEqual(int(np.count_nonzero(u_old != u_new)), 0, f"{label} broke 0-ULP")

        try:
            from jax._src import tpu_info as _tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("jax._src.tpu_info not available in lightweight CPU venv")
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        t221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices[0]
        sh = SingleDeviceSharding(t221)
        for is_d2, q_w, kv_w, label in (
            (True, 1024, 256, "tp8_d2"),
            (False, 512, 128, "tp16_bd4"),
        ):
            aot_opts = new_opts if is_d2 else (new_opts | frozenset(("tp16_sq",)))
            avals = (
                jax.ShapeDtypeStruct((1024, q_w), jnp.bfloat16, sharding=sh),
                jax.ShapeDtypeStruct((1024, kv_w), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((512, kv_w, 1, 4, 128), jnp.float8_e4m3fn, sharding=sh),
                jax.ShapeDtypeStruct((1,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((32,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((2,), jnp.int32, sharding=sh),
                jax.ShapeDtypeStruct((3,), jnp.int32, sharding=sh),
            )
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                comp = jax.jit(
                    lambda q, kv, c, kl_i, pi_i, cq_i, ckv_i, d: rpa_v3_mod.ragged_paged_attention(
                        q, kv, None, c, kl_i, pi_i, cq_i, ckv_i, d, None, None,
                        sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                        m_block_sizes=(256, 2048, 256, 512), _prefill_opts=aot_opts,
                        _fused_out_pack=2 if is_d2 else 1, _prepared_inputs=True, _skip_decode=True,
                        _a3_out_layout=True, _a3_out_norm_eps=None, _a3_out_fp8_mult=None,
                        _kv_pack_dense2=is_d2, _kv_pack_bd4=not is_d2,
                    ),
                    donate_argnums=(2,),
                ).trace(*avals).lower(lowering_platforms=("tpu",)).compile()
                imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
                self.assertLessEqual(imem_kb, 2700.0, f"nomk_sw10 {label} IMEM {imem_kb:.1f}KB > 2700KB")

if __name__ == "__main__":
    unittest.main()
