# SPDX-License-Identifier: Apache-2.0
"""NVFP4 / fp8 weight dequantization and the matvec dots on them."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    FP4_GROUP,
    FP4_PACK,
    LANE,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _lane_amax_tree,
    _quant_fp8_rows,
)


def _dequant_fp4(words, scale, via_fp8=False):
    """``[cw, N]`` u32 + ``[cw*8/16, N]`` scales -> ``[cw*8, N]`` bf16."""
    cw, n = words.shape
    f4 = pltpu.bitcast(words, jnp.float4_e2m1fn)
    v = (
        f4.astype(jnp.float8_e4m3fn).astype(jnp.bfloat16)
        if via_fp8
        else f4.astype(jnp.bfloat16)
    )
    gq = cw * FP4_PACK // FP4_GROUP
    s = scale if scale.dtype == jnp.bfloat16 else scale.astype(jnp.bfloat16)
    s = jnp.broadcast_to(s[:, None, :], (gq, FP4_GROUP, n)).reshape(cw * FP4_PACK, n)
    return v * s


def _scale_rows(sslot, g0, gn, N, blk, n0=0):
    """Scale rows [g0, g0 + gn) of a slab as f32.

    e4m3 slabs tile 32 rows: a narrower slice reads its whole tile once (cached in
    blk) and slices it.
    """
    if sslot.dtype != jnp.float8_e4m3fn or gn % 32 == 0:
        return sslot[pl.ds(g0, gn), pl.ds(n0, N)].astype(jnp.float32), blk
    if g0 % 32 == 0 or blk is None:
        blk = sslot[pl.ds(g0 - g0 % 32, 32), pl.ds(n0, N)].astype(jnp.float32)
    return blk[g0 % 32 : g0 % 32 + gn], blk


QBLOCK_TN = 512  # output columns per accumulator (up to 32 rows)


def _load_qblock_scale(sslot, g: int, n0: int, tn: int) -> jax.Array:
    """Load block scale row ``g`` across columns ``[n0, n0 + tn)`` as f32 ``[1, tn]``."""
    if sslot.dtype == jnp.uint32:
        w = sslot[pl.ds(g // 2, 1), pl.ds(n0, tn)]
        if g % 2 == 0:
            return jax.lax.bitcast_convert_type(w << jnp.uint32(16), jnp.float32)
        return jax.lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
    if sslot.ndim == 3:
        return sslot[g // 8, pl.ds(g % 8, 1), pl.ds(n0, tn)].astype(jnp.float32)
    return sslot[pl.ds(g, 1), pl.ds(n0, tn)].astype(jnp.float32)


def _qblock_scale_row(sslot, g: int, n0: int, tn: int, blk: jax.Array | None):
    """Load block scale row ``g`` across ``[n0, n0 + tn)`` as f32 ``[1, tn]``, caching
    8-row bf16 VMEM tiles (or 2-row packed u32 pairs) across sequential ``g``."""
    if sslot.dtype == jnp.uint32:
        if g % 2 == 0 or blk is None:
            blk = sslot[pl.ds(g // 2, 1), pl.ds(n0, tn)]
        if g % 2 == 0:
            return (
                jax.lax.bitcast_convert_type(blk << jnp.uint32(16), jnp.float32),
                blk,
            )
        return (
            jax.lax.bitcast_convert_type(blk & jnp.uint32(0xFFFF0000), jnp.float32),
            blk,
        )
    if sslot.ndim == 3:
        if g % 8 == 0 or blk is None:
            blk = sslot[g // 8, :, pl.ds(n0, tn)].astype(jnp.float32)
        return blk[g % 8 : g % 8 + 1, :], blk
    if sslot.dtype == jnp.bfloat16 and sslot.shape[0] >= (g // 8 + 1) * 8:
        if g % 8 == 0 or blk is None:
            blk = sslot[pl.ds((g // 8) * 8, 8), pl.ds(n0, tn)].astype(jnp.float32)
        return blk[g % 8 : g % 8 + 1, :], blk
    return _load_qblock_scale(sslot, g, n0, tn), blk


def _qblock_scale_pair(sslot, n0: int, tn: int) -> tuple[jax.Array, jax.Array]:
    """Load scale rows 0 and 1 across ``[n0, n0 + tn)`` in one VMEM read for 2-block W2."""
    s0, blk = _qblock_scale_row(sslot, 0, n0, tn, None)
    s1, _ = _qblock_scale_row(sslot, 1, n0, tn, blk)
    return s0, s1


def _fp4_qblock_dot(
    x: jax.Array | None,
    wslot,
    sslot,
    K: int,
    N: int,
    block: int,
    lhs_chunk_fn: Callable[[int, int, bool], jax.Array] | None = None,
    out_stage_ref=None,
    post_scale: jax.Array | None = None,
    nrows: int | None = None,
) -> jax.Array | None:
    """x [R, K] @ an NVFP4 slab requantized to one scale per block K rows (scale rows
    [0, K / block) of sslot) -> f32 [R, N]: raw codes go to the MXU as e4m3 (exact) and each
    block's partial takes its scale row after the dot, as qblock_dot."""
    m = nrows if nrows is not None else x.shape[0]
    tn_step = min(N, QBLOCK_TN if m <= 32 else QBLOCK_TN // 2)
    xb = None if x is None else x.astype(jnp.bfloat16)
    cols = []
    for n0 in range(0, N, tn_step):
        tn = min(tn_step, N - n0)
        acc = None
        s_blk = None
        for k0 in range(0, K, block):
            w = pltpu.bitcast(
                wslot[pl.ds(k0 // FP4_PACK, block // FP4_PACK), pl.ds(n0, tn)],
                jnp.float4_e2m1fn,
            ).astype(jnp.float8_e4m3fn)
            if lhs_chunk_fn is not None:
                lhs = lhs_chunk_fn(k0 // FP4_PACK, block // FP4_PACK, False).astype(
                    jnp.bfloat16
                )
            else:
                lhs = xb[:, k0 : k0 + block]
            part = jnp.dot(lhs, w, preferred_element_type=jnp.float32)
            s, s_blk = _qblock_scale_row(sslot, k0 // block, n0, tn, s_blk)
            acc = part * s if acc is None else acc + part * s
        if post_scale is not None:
            acc = acc * post_scale
        if out_stage_ref is not None:
            out_stage_ref[:, pl.ds(n0, tn)] = acc.astype(out_stage_ref.dtype)
        else:
            cols.append(acc)
    if out_stage_ref is not None:
        return None
    return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)


def qblock_dot(
    x: jax.Array,
    wslot,
    sslot,
    k0: int,
    K: int,
    n0: int,
    tn: int,
    block: int,
    *,
    scale_override: jax.Array | None = None,
) -> jax.Array:
    """x [R, K] bf16 @ rows [k0, k0 + K) x columns [n0, n0 + tn) of a block-scaled NVFP4 slab ->
    f32 [R, tn]: each dot pushes raw codes (as e4m3) of one block and scales its partial by
    the block's row."""
    acc = None
    s_blk = None
    for kk in range(k0, k0 + K, block):
        w = pltpu.bitcast(
            wslot[pl.ds(kk // FP4_PACK, block // FP4_PACK), pl.ds(n0, tn)],
            jnp.float4_e2m1fn,
        ).astype(jnp.float8_e4m3fn)
        part = jnp.dot(
            x[:, kk - k0 : kk - k0 + block], w, preferred_element_type=jnp.float32
        )
        if scale_override is not None and K == block:
            s = scale_override
        else:
            s, s_blk = _qblock_scale_row(sslot, kk // block, n0, tn, s_blk)
        acc = part * s if acc is None else acc + part * s
    return acc


def _load_qblock_scale_pair(
    sslot, g_pair: int, n0: int, tn: int, nrows: int
) -> tuple[jax.Array, jax.Array]:
    """Load scale rows ``(2 * g_pair, 2 * g_pair + 1)`` across ``[n0, n0 + tn)`` as f32.

    For packed ``u32`` scale pairs at ``nrows <= 8``, broadcasts the 1-row u32 slab before
    unpacking both bf16 halves to halve XLU broadcasts. For 3D/2D ``bf16`` scale slabs
    (``tp_unstrided_scales``), reads only the disjoint 2-row pair aligned to ``T(8,128)(2,1)``
    so XLA cannot CSE-pin all four 8-row f32 scale tiles (16 VREGs) across outer iterations
    of ``_fp4_qblock_w13_packed``.
    """
    if sslot.dtype == jnp.uint32 and nrows <= 8:
        wb = jnp.broadcast_to(sslot[pl.ds(g_pair, 1), pl.ds(n0, tn)], (nrows, tn))
        s0 = jax.lax.bitcast_convert_type(wb << jnp.uint32(16), jnp.float32)
        s1 = jax.lax.bitcast_convert_type(wb & jnp.uint32(0xFFFF0000), jnp.float32)
        return s0, s1
    if sslot.ndim == 3:
        s_pair = sslot[g_pair // 4, pl.ds(2 * (g_pair % 4), 2), pl.ds(n0, tn)].astype(
            jnp.float32
        )
        return s_pair[0:1, :], s_pair[1:2, :]
    if sslot.dtype == jnp.bfloat16 and sslot.shape[0] >= (g_pair + 1) * 2:
        s_pair = sslot[pl.ds(2 * g_pair, 2), pl.ds(n0, tn)].astype(jnp.float32)
        return s_pair[0:1, :], s_pair[1:2, :]
    s0, blk = _qblock_scale_row(sslot, 2 * g_pair, n0, tn, None)
    s1, _ = _qblock_scale_row(sslot, 2 * g_pair + 1, n0, tn, blk)
    return s0, s1


def _fp4_qblock_w13_packed(
    gather_u32_fn,
    w13,
    s13,
    He: int,
    Il: int,
    block: int,
    nrows: int,
    *,
    fuse_gu: bool = False,
    split_gather: bool = False,
) -> list[jax.Array]:
    """K-outer QBLOCK W13 for compact/16-row arms (``Il == 512``) from packed bf16x2 ``x``.

    Args:
        gather_u32_fn: Callback ``(u0, width) -> [nrows, width] u32`` reading packed bf16x2
            inputs (low 16 bits = columns ``[u0, u0 + width)``, high 16 bits = columns
            ``[He // 2 + u0, He // 2 + u0 + width)``).
        w13, s13: Packed NVFP4 gate/up weights ``[He // 8, 2 * Il]`` and QBLOCK scale slab.
        He, Il, block, nrows: Static hidden width, local intermediate width, qblock size, rows.
        fuse_gu: When True (used for ``nrows == 8``), fuse gate and up into a single
            ``2 * Il`` (1024-col) MXU dot per K-block to halve LHS preps.
        split_gather: When True (used for ``nrows >= 8``), gather ``block`` (256) u32 words
            at a time so the first MXU dot fires after half the gather loads and peak live
            input VREGs halve while preserving identical IEEE-754 summation order.
    """
    half_blocks = (He // 2) // block
    n_half_pairs = half_blocks // 2
    bw = block // FP4_PACK
    if fuse_gu:
        acc_gu = None
        for gp in range(n_half_pairs):
            if split_gather:
                w0 = gather_u32_fn(gp * (2 * block), block)
                x_lo0 = jax.lax.bitcast_convert_type(
                    w0 << jnp.uint32(16), jnp.float32
                ).astype(jnp.bfloat16)
                x_hi0 = jax.lax.bitcast_convert_type(
                    w0 & jnp.uint32(0xFFFF0000), jnp.float32
                ).astype(jnp.bfloat16)
                s0, s1 = _load_qblock_scale_pair(s13, gp, 0, 2 * Il, nrows)
                k0_w = (2 * gp) * bw
                w_0 = pltpu.bitcast(
                    w13[pl.ds(k0_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                p0 = jnp.dot(x_lo0, w_0, preferred_element_type=jnp.float32) * s0
                acc_gu = p0 if acc_gu is None else (acc_gu + p0)
                w1 = gather_u32_fn(gp * (2 * block) + block, block)
                x_lo1 = jax.lax.bitcast_convert_type(
                    w1 << jnp.uint32(16), jnp.float32
                ).astype(jnp.bfloat16)
                x_hi1 = jax.lax.bitcast_convert_type(
                    w1 & jnp.uint32(0xFFFF0000), jnp.float32
                ).astype(jnp.bfloat16)
                k1_w = (2 * gp + 1) * bw
                w_1 = pltpu.bitcast(
                    w13[pl.ds(k1_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                acc_gu = (
                    acc_gu
                    + jnp.dot(x_lo1, w_1, preferred_element_type=jnp.float32) * s1
                )
                g_hi = gp + n_half_pairs
                sh0, sh1 = _load_qblock_scale_pair(s13, g_hi, 0, 2 * Il, nrows)
                kh0_w = (2 * g_hi) * bw
                wh_0 = pltpu.bitcast(
                    w13[pl.ds(kh0_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                acc_gu = (
                    acc_gu
                    + jnp.dot(x_hi0, wh_0, preferred_element_type=jnp.float32) * sh0
                )
                kh1_w = (2 * g_hi + 1) * bw
                wh_1 = pltpu.bitcast(
                    w13[pl.ds(kh1_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                acc_gu = (
                    acc_gu
                    + jnp.dot(x_hi1, wh_1, preferred_element_type=jnp.float32) * sh1
                )
            else:
                w = gather_u32_fn(gp * (2 * block), 2 * block)
                x_lo = jax.lax.bitcast_convert_type(
                    w << jnp.uint32(16), jnp.float32
                ).astype(jnp.bfloat16)
                x_hi = jax.lax.bitcast_convert_type(
                    w & jnp.uint32(0xFFFF0000), jnp.float32
                ).astype(jnp.bfloat16)
                for g_pair, x_pair in ((gp, x_lo), (gp + n_half_pairs, x_hi)):
                    k0_w = (2 * g_pair) * bw
                    k1_w = (2 * g_pair + 1) * bw
                    s0, s1 = _load_qblock_scale_pair(s13, g_pair, 0, 2 * Il, nrows)
                    w_0 = pltpu.bitcast(
                        w13[pl.ds(k0_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                    ).astype(jnp.float8_e4m3fn)
                    p0 = (
                        jnp.dot(
                            x_pair[:, :block], w_0, preferred_element_type=jnp.float32
                        )
                        * s0
                    )
                    acc_gu = p0 if acc_gu is None else (acc_gu + p0)
                    w_1 = pltpu.bitcast(
                        w13[pl.ds(k1_w, bw), pl.ds(0, 2 * Il)], jnp.float4_e2m1fn
                    ).astype(jnp.float8_e4m3fn)
                    acc_gu = (
                        acc_gu
                        + jnp.dot(
                            x_pair[:, block:], w_1, preferred_element_type=jnp.float32
                        )
                        * s1
                    )
        acc_g, acc_u = acc_gu[:, :Il], acc_gu[:, Il:]
        h = (acc_g * jax.nn.sigmoid(acc_g) * acc_u).astype(jnp.bfloat16)
        return [h[:, c0 : c0 + block] for c0 in range(0, Il, block)]

    acc_g = acc_u = None
    for gp in range(n_half_pairs):
        if split_gather:
            w0 = gather_u32_fn(gp * (2 * block), block)
            x_lo0 = jax.lax.bitcast_convert_type(
                w0 << jnp.uint32(16), jnp.float32
            ).astype(jnp.bfloat16)
            x_hi0 = jax.lax.bitcast_convert_type(
                w0 & jnp.uint32(0xFFFF0000), jnp.float32
            ).astype(jnp.bfloat16)
            k0_w = (2 * gp) * bw
            sg0, sg1 = _load_qblock_scale_pair(s13, gp, 0, Il, nrows)
            wg0 = pltpu.bitcast(
                w13[pl.ds(k0_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            pg0 = jnp.dot(x_lo0, wg0, preferred_element_type=jnp.float32) * sg0
            acc_g = pg0 if acc_g is None else (acc_g + pg0)
            su0, su1 = _load_qblock_scale_pair(s13, gp, Il, Il, nrows)
            wu0 = pltpu.bitcast(
                w13[pl.ds(k0_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            pu0 = jnp.dot(x_lo0, wu0, preferred_element_type=jnp.float32) * su0
            acc_u = pu0 if acc_u is None else (acc_u + pu0)
            w1 = gather_u32_fn(gp * (2 * block) + block, block)
            x_lo1 = jax.lax.bitcast_convert_type(
                w1 << jnp.uint32(16), jnp.float32
            ).astype(jnp.bfloat16)
            x_hi1 = jax.lax.bitcast_convert_type(
                w1 & jnp.uint32(0xFFFF0000), jnp.float32
            ).astype(jnp.bfloat16)
            k1_w = (2 * gp + 1) * bw
            wg1 = pltpu.bitcast(
                w13[pl.ds(k1_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_g = (
                acc_g + jnp.dot(x_lo1, wg1, preferred_element_type=jnp.float32) * sg1
            )
            wu1 = pltpu.bitcast(
                w13[pl.ds(k1_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_u = (
                acc_u + jnp.dot(x_lo1, wu1, preferred_element_type=jnp.float32) * su1
            )
            g_hi = gp + n_half_pairs
            kh0_w = (2 * g_hi) * bw
            kh1_w = (2 * g_hi + 1) * bw
            sgh0, sgh1 = _load_qblock_scale_pair(s13, g_hi, 0, Il, nrows)
            wgh0 = pltpu.bitcast(
                w13[pl.ds(kh0_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_g = (
                acc_g + jnp.dot(x_hi0, wgh0, preferred_element_type=jnp.float32) * sgh0
            )
            wgh1 = pltpu.bitcast(
                w13[pl.ds(kh1_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_g = (
                acc_g + jnp.dot(x_hi1, wgh1, preferred_element_type=jnp.float32) * sgh1
            )
            suh0, suh1 = _load_qblock_scale_pair(s13, g_hi, Il, Il, nrows)
            wuh0 = pltpu.bitcast(
                w13[pl.ds(kh0_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_u = (
                acc_u + jnp.dot(x_hi0, wuh0, preferred_element_type=jnp.float32) * suh0
            )
            wuh1 = pltpu.bitcast(
                w13[pl.ds(kh1_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
            ).astype(jnp.float8_e4m3fn)
            acc_u = (
                acc_u + jnp.dot(x_hi1, wuh1, preferred_element_type=jnp.float32) * suh1
            )
        else:
            w = gather_u32_fn(gp * (2 * block), 2 * block)
            x_lo = jax.lax.bitcast_convert_type(
                w << jnp.uint32(16), jnp.float32
            ).astype(jnp.bfloat16)
            x_hi = jax.lax.bitcast_convert_type(
                w & jnp.uint32(0xFFFF0000), jnp.float32
            ).astype(jnp.bfloat16)
            for g_pair, x_pair in ((gp, x_lo), (gp + n_half_pairs, x_hi)):
                k0_w = (2 * g_pair) * bw
                k1_w = (2 * g_pair + 1) * bw
                xb0 = x_pair[:, :block]
                xb1 = x_pair[:, block:]
                sg0, sg1 = _load_qblock_scale_pair(s13, g_pair, 0, Il, nrows)
                wg0 = pltpu.bitcast(
                    w13[pl.ds(k0_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                pg0 = jnp.dot(xb0, wg0, preferred_element_type=jnp.float32) * sg0
                acc_g = pg0 if acc_g is None else (acc_g + pg0)
                wg1 = pltpu.bitcast(
                    w13[pl.ds(k1_w, bw), pl.ds(0, Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                acc_g = (
                    acc_g + jnp.dot(xb1, wg1, preferred_element_type=jnp.float32) * sg1
                )
                su0, su1 = _load_qblock_scale_pair(s13, g_pair, Il, Il, nrows)
                wu0 = pltpu.bitcast(
                    w13[pl.ds(k0_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                pu0 = jnp.dot(xb0, wu0, preferred_element_type=jnp.float32) * su0
                acc_u = pu0 if acc_u is None else (acc_u + pu0)
                wu1 = pltpu.bitcast(
                    w13[pl.ds(k1_w, bw), pl.ds(Il, Il)], jnp.float4_e2m1fn
                ).astype(jnp.float8_e4m3fn)
                acc_u = (
                    acc_u + jnp.dot(xb1, wu1, preferred_element_type=jnp.float32) * su1
                )
    h = (acc_g * jax.nn.sigmoid(acc_g) * acc_u).astype(jnp.bfloat16)
    return [h[:, c0 : c0 + block] for c0 in range(0, Il, block)]


def _fp4_qblock_w13(
    x: jax.Array, w13, s13, He: int, Il: int, block: int
) -> list[jax.Array]:
    """silu(x @ gate) * (x @ up) in block-sized bf16 chunks [R, block] (x dies immediately)."""
    xb = x.astype(jnp.bfloat16)
    hs = []
    for c0 in range(0, Il, block):
        g = qblock_dot(xb, w13, s13, 0, He, c0, block, block)
        u = qblock_dot(xb, w13, s13, 0, He, Il + c0, block, block)
        hs.append((g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16))
    return hs


def _fp4_qblock_w2_tiles(
    hs: list[jax.Array],
    w2,
    s2,
    He: int,
    Il: int,
    block: int,
    *,
    compute_amax: bool = False,
) -> tuple[list[jax.Array], jax.Array | None]:
    """Tile-by-tile h @ w2 for paired compact arms (<=8 rows) in 1024-col tiles.

    Returns the list of ``[R, 1024]`` f32 output quarter tiles directly so
    ``_pack_y_tiles`` can pack them without concatenating and re-slicing. When
    ``compute_amax`` is True, each tile's per-lane absmax reduces immediately.
    """
    tn = min(He, 1024)
    tiles = range(0, He, tn)
    cols = []
    amax = None
    if len(hs) == 2:
        s0_0, s1_0 = _qblock_scale_pair(s2, 0, tn)
        p0 = qblock_dot(hs[0], w2, s2, 0, block, 0, tn, block, scale_override=s0_0)
        y0 = p0 + qblock_dot(
            hs[1], w2, s2, block, block, 0, tn, block, scale_override=s1_0
        )
        cols.append(y0)
        if compute_amax:
            amax = _lane_amax_tree(y0)
        for n0 in tiles[1:]:
            s0_t, s1_t = _qblock_scale_pair(s2, n0, tn)
            yt = qblock_dot(
                hs[0], w2, s2, 0, block, n0, tn, block, scale_override=s0_t
            ) + qblock_dot(
                hs[1], w2, s2, block, block, n0, tn, block, scale_override=s1_t
            )
            cols.append(yt)
            if compute_amax:
                amax = jnp.maximum(amax, _lane_amax_tree(yt))
        return cols, amax
    parts = [
        [qblock_dot(h, w2, s2, kb * block, block, n0, tn, block) for n0 in tiles]
        for kb, h in enumerate(hs)
    ]
    for t in range(len(tiles)):
        y = parts[0][t]
        for p in parts[1:]:
            y = y + p[t]
        cols.append(y)
        if compute_amax:
            ta = _lane_amax_tree(y)
            amax = ta if amax is None else jnp.maximum(amax, ta)
    return cols, amax


def _fp4_qblock_w2_tiles_8row(
    hs: list[jax.Array],
    w2,
    s2,
    He: int,
    Il: int,
    block: int,
    *,
    compute_amax: bool = False,
) -> tuple[list[jax.Array], list[jax.Array], jax.Array | None]:
    """Compute 4-row QBLOCK W2 (``He == 4096``, ``len(hs) == 2``) in ``tn=1024`` quarter tiles,
    stacked into two full 8-sublane ``[8, 1024]`` VREG pairs ``([y0; y1], [y2; y3])``.

    Halves live ``A.y`` register pressure (16 VREGs instead of 32 half-empty 4-row VREGs)
    and halves per-lane ``amax`` and ``_pack_y_tiles_8row`` VPU work while keeping the
    fast ``tn=1024`` W2 schedule and remaining bit-identical to ``_fp4_qblock_w2_tiles``.

    Args:
        hs: Two ``[4, block]`` bf16 intermediate activation strips (``Il == 2 * block``).
        w2, s2: Packed NVFP4 W2 weights ``[Il // 8, He]`` and QBLOCK scale slab.
        He: Static expert hidden width (4096, multiple of ``4 * LANE``).
        Il: Local intermediate width per TP rank (512 = ``2 * block``).
        block: Quantization K-block size (256).
        compute_amax: When True (``y_quant=1``), returns bit-exact ``[4, LANE]`` f32 per-lane
            absmax across all four quarters.

    Returns:
        ``([y01], [y23], amax)`` where ``y01`` and ``y23`` are ``[8, He // 4]`` f32 arrays.
    """
    q_w = He // 4

    def _w2_tile(n0: int) -> jax.Array:
        s0, s1 = _qblock_scale_pair(s2, n0, q_w)
        return qblock_dot(
            hs[0], w2, s2, 0, block, n0, q_w, block, scale_override=s0
        ) + qblock_dot(hs[1], w2, s2, block, block, n0, q_w, block, scale_override=s1)

    y01 = jnp.concatenate([_w2_tile(0), _w2_tile(q_w)], axis=0)
    amax8 = _lane_amax_tree(y01) if compute_amax else None
    y23 = jnp.concatenate([_w2_tile(2 * q_w), _w2_tile(3 * q_w)], axis=0)
    if compute_amax:
        amax8 = jnp.maximum(amax8, _lane_amax_tree(y23))
    amax = jnp.maximum(amax8[:4], amax8[4:]) if compute_amax else None
    return [y01], [y23], amax


def _fp4_qblock_w2_stage_f32(
    hs: list[jax.Array],
    w2,
    s2,
    b01_ref,
    b23_ref,
    He: int,
    Il: int,
    block: int,
    *,
    compute_amax: bool = False,
) -> jax.Array | None:
    """Stream 4-row QBLOCK W2 (``He == 4096``, ``len(hs) == 2``) as exact f32 into two ``[8, 1024]`` VMEM refs.

    Computes ``tn=1024`` quarter tiles and pairs ``(y0, y1)`` and ``(y2, y3)`` into full
    8-sublane TPU VMEM tiles so each write emits native unmasked ``(8, 128)`` stores
    (16 stores instead of 32 half-empty 4-row stores) and halves per-lane ``amax`` VPU
    work while staying bit-identical to ``_fp4_qblock_w2_tiles``.

    Args:
        hs: Two ``[4, block]`` bf16 intermediate activation strips (``Il == 2 * block``).
        w2, s2: Packed NVFP4 W2 weights ``[Il // 8, He]`` and QBLOCK scale slab.
        b01_ref: ``[8, He // 4]`` f32 VMEM ref receiving ``y0`` (rows 0..3) and ``y1`` (rows 4..7).
        b23_ref: ``[8, He // 4]`` f32 VMEM ref receiving ``y2`` (rows 0..3) and ``y3`` (rows 4..7).
        He: Static expert hidden width (4096).
        Il: Local intermediate width per TP rank (512 = ``2 * block``).
        block: Quantization K-block size (256).
        compute_amax: When True (``y_quant=1``), returns bit-exact ``[4, LANE]`` f32 per-lane
            absmax across all four quarters.

    Returns:
        ``[4, LANE]`` f32 per-lane absmax when ``compute_amax`` is True, else None.
    """
    q_w = He // 4

    def _w2_tile(n0: int) -> jax.Array:
        s0, s1 = _qblock_scale_pair(s2, n0, q_w)
        return qblock_dot(
            hs[0], w2, s2, 0, block, n0, q_w, block, scale_override=s0
        ) + qblock_dot(hs[1], w2, s2, block, block, n0, q_w, block, scale_override=s1)

    y01 = jnp.concatenate([_w2_tile(0), _w2_tile(q_w)], axis=0)
    b01_ref[:, :] = y01
    amax8 = _lane_amax_tree(y01) if compute_amax else None
    y23 = jnp.concatenate([_w2_tile(2 * q_w), _w2_tile(3 * q_w)], axis=0)
    b23_ref[:, :] = y23
    if not compute_amax:
        return None
    amax8 = jnp.maximum(amax8, _lane_amax_tree(y23))
    return jnp.maximum(amax8[:4], amax8[4:])


def _fp4_qblock_w2_stage_f32_8row(
    hs: list[jax.Array],
    w2,
    s2,
    b_refs,
    He: int,
    Il: int,
    block: int,
    *,
    compute_amax: bool = False,
) -> jax.Array | None:
    """Stream 8-row QBLOCK W2 (``He == 4096``, ``len(hs) == 2``) as exact f32 into four ``[8, 1024]`` VMEM refs.

    Used by software-pipelined ``ex_p8`` to stage expert B's four full 8-sublane output
    quarters into VMEM so ``B.pack + scatter`` overlaps the next pair's W13 MXU dots,
    producing output bit-identical to ``_fp4_qblock_w2_tiles``.

    Args:
        hs: Two ``[8, block]`` bf16 intermediate activation strips (``Il == 2 * block``).
        w2, s2: Packed NVFP4 W2 weights ``[Il // 8, He]`` and QBLOCK scale slab.
        b_refs: Sequence of 4 ``[8, He // 4]`` f32 VMEM refs receiving quarters ``0..3``.
        He, Il, block: Static expert hidden width (4096), local inter width (512), qblock (256).
        compute_amax: When True (``y_quant=1``), returns bit-exact ``[8, LANE]`` f32 absmax.

    Returns:
        ``[8, LANE]`` f32 per-lane absmax when ``compute_amax`` is True, else None.
    """
    q_w = He // 4
    amax = None
    for q in range(4):
        n0 = q * q_w
        s0, s1 = _qblock_scale_pair(s2, n0, q_w)
        yq = qblock_dot(
            hs[0], w2, s2, 0, block, n0, q_w, block, scale_override=s0
        ) + qblock_dot(hs[1], w2, s2, block, block, n0, q_w, block, scale_override=s1)
        b_refs[q][:, :] = yq
        if compute_amax:
            aq = _lane_amax_tree(yq)
            amax = aq if amax is None else jnp.maximum(amax, aq)
    return amax


def _fp4_qblock_ffn(
    x: jax.Array | None,
    w13,
    s13,
    w2,
    s2,
    He: int,
    Il: int,
    block: int,
    gather_x_fn=None,
    *,
    return_tiles: bool = False,
    compute_amax: bool = False,
) -> jax.Array | tuple[list[jax.Array], jax.Array | None]:
    """silu(x @ gate) * (x @ up) @ w2 on block-scaled slabs -> f32 [R, He], in values. h comes
    in block columns (gate and up of a block together) and w2 runs K block by K block over
    every column tile, so the MXU streams w2 while the last block's SiLU is in flight.

    When ``gather_x_fn`` is provided (``x`` is None), ``gather_x_fn(kk, block)`` is called
    during ``c0 == 0`` to lazily gather and unpack each ``[R, block]`` bf16 input strip
    (optionally returning ``(lo, hi)`` for packed bf16x2 inputs so both halves are cached
    in registers on the first pass).
    """
    if gather_x_fn is not None:
        hs = []
        n_blocks = He // block
        x_cache: list[jax.Array | None] = [None] * n_blocks
        half_blocks = n_blocks // 2
        for c0 in range(0, Il, block):
            g = u = None
            sg_blk = su_blk = None
            for bi, kk in enumerate(range(0, He, block)):
                xb = x_cache[bi]
                if xb is None:
                    got = gather_x_fn(kk, block)
                    if isinstance(got, tuple):
                        xb, xhi = got
                        x_cache[bi] = xb
                        x_cache[bi + half_blocks] = xhi
                    else:
                        xb = got
                        x_cache[bi] = xb
                wg = pltpu.bitcast(
                    w13[pl.ds(kk // FP4_PACK, block // FP4_PACK), pl.ds(c0, block)],
                    jnp.float4_e2m1fn,
                ).astype(jnp.float8_e4m3fn)
                wu = pltpu.bitcast(
                    w13[
                        pl.ds(kk // FP4_PACK, block // FP4_PACK),
                        pl.ds(Il + c0, block),
                    ],
                    jnp.float4_e2m1fn,
                ).astype(jnp.float8_e4m3fn)
                sg, sg_blk = _qblock_scale_row(s13, kk // block, c0, block, sg_blk)
                su, su_blk = _qblock_scale_row(s13, kk // block, Il + c0, block, su_blk)
                pg = jnp.dot(xb, wg, preferred_element_type=jnp.float32) * sg
                pu = jnp.dot(xb, wu, preferred_element_type=jnp.float32) * su
                g = pg if g is None else g + pg
                u = pu if u is None else u + pu
            hs.append((g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16))
        nrows = hs[0].shape[0]
    else:
        hs = _fp4_qblock_w13(x, w13, s13, He, Il, block)
        nrows = x.shape[0]
    tn = min(He, 1024 if nrows <= 8 else (QBLOCK_TN if nrows <= 32 else QBLOCK_TN // 2))
    tiles = list(range(0, He, tn))
    amax = None
    if len(hs) == 2:
        spairs = [_qblock_scale_pair(s2, n0, tn) for n0 in tiles]
        cols = [
            qblock_dot(
                hs[0], w2, s2, 0, block, n0, tn, block, scale_override=spairs[t][0]
            )
            for t, n0 in enumerate(tiles)
        ]
        for t, n0 in enumerate(tiles):
            cols[t] = cols[t] + qblock_dot(
                hs[1], w2, s2, block, block, n0, tn, block, scale_override=spairs[t][1]
            )
            if compute_amax:
                at = _lane_amax_tree(cols[t])
                amax = at if amax is None else jnp.maximum(amax, at)
    else:
        cols = [qblock_dot(hs[0], w2, s2, 0, block, n0, tn, block) for n0 in tiles]
        for kb in range(1, len(hs)):
            h = hs[kb]
            for t, n0 in enumerate(tiles):
                cols[t] = cols[t] + qblock_dot(
                    h, w2, s2, kb * block, block, n0, tn, block
                )
        if compute_amax:
            for col in cols:
                at = _lane_amax_tree(col)
                amax = at if amax is None else jnp.maximum(amax, at)
    if return_tiles:
        return cols, amax
    return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)


def _fp4_qblock_ffn_staged(
    lhs_stage,
    w13,
    s13,
    w2,
    s2,
    nrows: int,
    He: int,
    Il: int,
    block: int,
    compute_amax: bool = False,
    gather_x_fn=None,
    g_tmp_ref=None,
    y_stage_refs=None,
) -> jax.Array | None:
    """Spill-free QBLOCK FP4 FFN for busy arms (``nrows >= 16``, multiple of 16) using dead VMEM.

    Args:
        lhs_stage: Either a single bf16 VMEM ref of shape ``[>= nrows, >= He]`` or a 3-tuple
            ``(lo_ref, hi_ref, h_ref)`` where ``lo_ref``/``hi_ref`` hold the two ``He // 2``
            column halves of ``x`` (and receive ``y`` on exit) and ``h_ref`` stages ``[nrows, Il]``
            intermediate activations. When ``gather_x_fn`` is None, rows ``[0, nrows)`` must
            already hold the gathered bf16 expert inputs ``x``. When ``gather_x_fn`` is given,
            ``c0 == 0`` populates ``lhs_stage`` on the fly as each K-block is gathered.
        w13, s13: Expert gate/up packed NVFP4 words ``[He // 8, 2 * Il]`` and block scales.
        w2, s2: Expert down packed NVFP4 words ``[Il // 8, He]`` and block scales.
        nrows: Static number of rows in this arm (multiple of 16, ``>= 16``).
        He: Expert hidden width (columns of ``x`` and ``y``, e.g. 4096).
        Il: Local intermediate width per TP rank (e.g. 512).
        block: Quantization K-block size (e.g. 256).
        compute_amax: When True (``y_quant=1``), incrementally reduces per-lane (128-wide)
            ``abs(y)`` into ``[nrows, LANE]`` f32 while each W2 column strip is still in
            vregs so downstream ``_pack_int8_scaled`` skips rescanning ``y``.
        gather_x_fn: Optional callback ``(kk, block) -> jax.Array | None`` called on the
            first ``c0 == 0`` K-sweep.
        g_tmp_ref: Optional scratch f32 VMEM ref ``[nrows, block]`` used by the ``nrows > 32``
            rolled path to spill ``silu(gate)`` between the gate and up sweeps so peak
            accumulator live vregs stay <= 56 (avoiding VREG spills while keeping full
            ``block``-wide 256-col TPU7x MXU utilization and 1.0x weight reads).

    Returns:
        ``[nrows, LANE]`` f32 per-lane abs-max when ``compute_amax`` is True, else None.
    """
    half = He // 2
    if isinstance(lhs_stage, tuple):
        lo_ref, hi_ref, h_ref = lhs_stage
    else:
        lo_ref = lhs_stage.at[pl.ds(0, nrows), pl.ds(0, half)]
        hi_ref = lhs_stage.at[pl.ds(0, nrows), pl.ds(half, half)]
        h_ref = (
            lhs_stage.at[pl.ds(0, nrows), pl.ds(He, Il)]
            if lhs_stage.shape[1] >= He + Il
            else None
        )
    stage_h = nrows > 32 and h_ref is not None
    n_kb = Il // block

    # For large busy arms (nrows > 32, e.g. ex_f64), flat-unrolling W13 + W2 across
    # all columns blows the 64-vreg TPU7x file (~22% VSTORE:SPILL), while narrowing
    # MXU tiles to 128 cols doubles vmatmul count on the 256-wide MXU. Keeping full
    # block-wide (256-col) MXU dots inside rolled loops and separating gate vs up
    # accumulators via g_tmp_ref (64 KiB) retains 1.0x weight reads and 1.0x MXU ops
    # while holding peak vregs below 56 (<1% spills).
    if (
        stage_h
        and gather_x_fn is None
        and g_tmp_ref is not None
        and Il % block == 0
        and half % block == 0
        and block % LANE == 0
        and half % (4 * block) == 0
    ):
        half_blocks = half // block
        bw = block // FP4_PACK

        def _w13_col_step(ci, carry_):
            c0 = pl.multiple_of(ci * block, block)
            g = None
            sg_blk = None
            for h_idx, x_half_ref in enumerate((lo_ref, hi_ref)):
                for bi in range(half_blocks):
                    g_idx = h_idx * half_blocks + bi
                    xb = x_half_ref[pl.ds(0, nrows), pl.ds(bi * block, block)]
                    wg = pltpu.bitcast(
                        w13[pl.ds(g_idx * bw, bw), pl.ds(c0, block)],
                        jnp.float4_e2m1fn,
                    ).astype(jnp.float8_e4m3fn)
                    sg, sg_blk = _qblock_scale_row(s13, g_idx, c0, block, sg_blk)
                    pg = jnp.dot(xb, wg, preferred_element_type=jnp.float32) * sg
                    g = pg if g is None else g + pg
            g_tmp_ref[...] = g * jax.nn.sigmoid(g)
            u = None
            su_blk = None
            for h_idx, x_half_ref in enumerate((lo_ref, hi_ref)):
                for bi in range(half_blocks):
                    g_idx = h_idx * half_blocks + bi
                    xb = x_half_ref[pl.ds(0, nrows), pl.ds(bi * block, block)]
                    wu = pltpu.bitcast(
                        w13[pl.ds(g_idx * bw, bw), pl.ds(Il + c0, block)],
                        jnp.float4_e2m1fn,
                    ).astype(jnp.float8_e4m3fn)
                    su, su_blk = _qblock_scale_row(s13, g_idx, Il + c0, block, su_blk)
                    pu = jnp.dot(xb, wu, preferred_element_type=jnp.float32) * su
                    u = pu if u is None else u + pu
            h_ref[pl.ds(0, nrows), pl.ds(c0, block)] = (g_tmp_ref[...] * u).astype(
                jnp.bfloat16
            )
            return carry_

        jax.lax.fori_loop(0, Il // block, _w13_col_step, 0)

        amax = jnp.zeros((nrows, LANE), jnp.float32) if compute_amax else None
        strip_tiles = 4
        strip_w = strip_tiles * block
        n_strips_half = half // strip_w
        for h_idx, y_half_ref in enumerate((lo_ref, hi_ref)):
            n_base = h_idx * half

            def _w2_strip_step(si, am_acc, y_half_ref=y_half_ref, n_base=n_base):
                hs_loc = [
                    h_ref[pl.ds(0, nrows), pl.ds(kb * block, block)]
                    for kb in range(n_kb)
                ]
                s_off = pl.multiple_of(si * strip_w, block)
                for ti in range(strip_tiles):
                    c_off = pl.multiple_of(s_off + ti * block, block)
                    n0 = pl.multiple_of(n_base + c_off, block)
                    s_pair = _qblock_scale_pair(s2, n0, block) if n_kb == 2 else None
                    acc = None
                    for kb in range(n_kb):
                        p = qblock_dot(
                            hs_loc[kb],
                            w2,
                            s2,
                            kb * block,
                            block,
                            n0,
                            block,
                            block,
                            scale_override=(s_pair[kb] if s_pair is not None else None),
                        )
                        acc = p if acc is None else acc + p
                    yb = acc.astype(jnp.bfloat16)
                    y_half_ref[pl.ds(0, nrows), pl.ds(c_off, block)] = yb
                    if compute_amax:
                        for k in range(0, block, LANE):
                            a = jnp.abs(yb[:, k : k + LANE]).astype(jnp.float32)
                            am_acc = jnp.maximum(am_acc, a)
                return am_acc

            if compute_amax:
                amax = jax.lax.fori_loop(0, n_strips_half, _w2_strip_step, amax)
            else:
                jax.lax.fori_loop(0, n_strips_half, _w2_strip_step, 0)
        return amax
    hs = []
    for c0 in range(0, Il, block):
        g = u = None
        sg_blk = su_blk = None
        for kk in range(0, He, block):
            xb = (
                gather_x_fn(kk, block)
                if (gather_x_fn is not None and c0 == 0)
                else None
            )
            if xb is None:
                if kk < half:
                    xb = lo_ref[pl.ds(0, nrows), pl.ds(kk, block)]
                else:
                    xb = hi_ref[pl.ds(0, nrows), pl.ds(kk - half, block)]
            wg = pltpu.bitcast(
                w13[pl.ds(kk // FP4_PACK, block // FP4_PACK), pl.ds(c0, block)],
                jnp.float4_e2m1fn,
            ).astype(jnp.float8_e4m3fn)
            wu = pltpu.bitcast(
                w13[pl.ds(kk // FP4_PACK, block // FP4_PACK), pl.ds(Il + c0, block)],
                jnp.float4_e2m1fn,
            ).astype(jnp.float8_e4m3fn)
            sg, sg_blk = _qblock_scale_row(s13, kk // block, c0, block, sg_blk)
            su, su_blk = _qblock_scale_row(s13, kk // block, Il + c0, block, su_blk)
            pg = jnp.dot(xb, wg, preferred_element_type=jnp.float32) * sg
            pu = jnp.dot(xb, wu, preferred_element_type=jnp.float32) * su
            g = pg if g is None else g + pg
            u = pu if u is None else u + pu
        hb = (g * jax.nn.sigmoid(g) * u).astype(jnp.bfloat16)
        if stage_h:
            h_ref[pl.ds(0, nrows), pl.ds(c0, block)] = hb
        else:
            hs.append(hb)

    tn = min(He, QBLOCK_TN if nrows <= 32 else QBLOCK_TN // 2)
    amax = None

    def _emit_strip(n0, width, acc):
        nonlocal amax
        yb = acc.astype(jnp.bfloat16)
        if n0 < half:
            lo_ref[pl.ds(0, nrows), pl.ds(n0, width)] = yb
        else:
            hi_ref[pl.ds(0, nrows), pl.ds(n0 - half, width)] = yb
        if compute_amax:
            for k in range(0, width, LANE):
                a = jnp.abs(yb[:, k : k + LANE]).astype(jnp.float32)
                amax = a if amax is None else jnp.maximum(amax, a)

    if (
        y_stage_refs is not None
        and not stage_h
        and n_kb == 2
        and He == 4096
        and tn == 512
    ):
        # Stage all K0 (hs[0]) f32 partial products into two [nrows, He // 2] VMEM
        # halves so K0 W2 dots overlap with hs[1] W13+SiLU (eliminating the W13->W2
        # MXU bubble) and hs[0] dies before K1 runs, preserving bit-exact f32 sums.
        lo_f32_ref, hi_f32_ref = y_stage_refs
        for n0 in range(0, He, tn):
            p0 = qblock_dot(hs[0], w2, s2, 0, block, n0, tn, block)
            if n0 < half:
                lo_f32_ref[pl.ds(0, nrows), pl.ds(n0, tn)] = p0
            else:
                hi_f32_ref[pl.ds(0, nrows), pl.ds(n0 - half, tn)] = p0
        for n0 in range(0, He, tn):
            p0 = (
                lo_f32_ref[pl.ds(0, nrows), pl.ds(n0, tn)]
                if n0 < half
                else hi_f32_ref[pl.ds(0, nrows), pl.ds(n0 - half, tn)]
            )
            p1 = qblock_dot(hs[1], w2, s2, block, block, n0, tn, block)
            _emit_strip(n0, tn, p0 + p1)
        return amax

    lead_step = 256
    lead_n = (
        min(He, 1024 if nrows <= 16 else 512)
        if (not stage_h and n_kb >= 2 and He >= 512 and He % lead_step == 0)
        else 0
    )
    if lead_n:
        lead_spairs = (
            [
                _qblock_scale_pair(s2, n0, lead_step)
                for n0 in range(0, lead_n, lead_step)
            ]
            if n_kb == 2
            else None
        )
        lead_accs = [
            qblock_dot(
                hs[0],
                w2,
                s2,
                0,
                block,
                n0,
                lead_step,
                block,
                scale_override=(
                    lead_spairs[idx][0] if lead_spairs is not None else None
                ),
            )
            for idx, n0 in enumerate(range(0, lead_n, lead_step))
        ]
        for idx, n0 in enumerate(range(0, lead_n, lead_step)):
            acc = lead_accs[idx]
            for kb in range(1, n_kb):
                acc = acc + qblock_dot(
                    hs[kb],
                    w2,
                    s2,
                    kb * block,
                    block,
                    n0,
                    lead_step,
                    block,
                    scale_override=(
                        lead_spairs[idx][1]
                        if (lead_spairs is not None and kb == 1)
                        else None
                    ),
                )
            _emit_strip(n0, lead_step, acc)

    for n0 in range(lead_n, He, tn):
        s_pair = _qblock_scale_pair(s2, n0, tn) if n_kb == 2 else None
        acc = None
        for kb in range(n_kb):
            h = h_ref[pl.ds(0, nrows), pl.ds(kb * block, block)] if stage_h else hs[kb]
            p = qblock_dot(
                h,
                w2,
                s2,
                kb * block,
                block,
                n0,
                tn,
                block,
                scale_override=(s_pair[kb] if s_pair is not None else None),
            )
            acc = p if acc is None else acc + p
        _emit_strip(n0, tn, acc)
    return amax


def _nocomp_ffn(
    x: jax.Array, w13, s13, w2, s2, He: int, Il: int, block: int
) -> jax.Array:
    """Profiling only (MKConfig.ex_nocomp): zeros in _fp4_qblock_ffn's shape, no compute."""
    return jnp.zeros((x.shape[0], He), jnp.float32)


def _fp4_dot(
    x,
    wslot,
    sslot,
    K,
    N,
    chunk_words,
    fast_bf16=False,
    via_fp8=False,
    n_tile=0,
    lhs_chunk_fn=None,
    prequant_sc=None,
    out_stage_ref=None,
    post_scale=None,
    nrows=None,
    qblock=0,
):
    if qblock:
        if prequant_sc is not None:
            raise ValueError("qblock fp4 dots take a bf16 LHS (no prequantized fp8 x)")
        return _fp4_qblock_dot(
            x,
            wslot,
            sslot,
            K,
            N,
            qblock,
            lhs_chunk_fn,
            out_stage_ref,
            post_scale,
            nrows,
        )
    kw = K // FP4_PACK
    if fast_bf16:
        chunk_words = min(kw, 32)
    xb = None
    if lhs_chunk_fn is None and fast_bf16:
        xb = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    direct_bf16 = fast_bf16 and sslot.dtype == jnp.bfloat16
    tn_step = max(256, n_tile // 4) if (n_tile > 0 and N > 512) else N
    cols = [] if out_stage_ref is None else None
    for n0 in range(0, N, tn_step):
        tn = min(tn_step, N - n0)
        acc = blk = None
        for c in range(0, kw, chunk_words):
            cw = min(chunk_words, kw - c)
            g0 = c * FP4_PACK // FP4_GROUP
            gq = cw * FP4_PACK // FP4_GROUP
            if direct_bf16:
                sc = sslot[pl.ds(g0, gq), pl.ds(n0, tn)]
            else:
                sc, blk = _scale_rows(sslot, g0, gq, tn, blk, n0=n0)
            w = _dequant_fp4(wslot[pl.ds(c, cw), pl.ds(n0, tn)], sc, via_fp8=via_fp8)
            if lhs_chunk_fn is not None:
                lhs = lhs_chunk_fn(c, cw, False)
            elif xb is not None:
                lhs = xb[:, c * FP4_PACK : (c + cw) * FP4_PACK]
            else:
                lhs = x[:, c * FP4_PACK : (c + cw) * FP4_PACK].astype(jnp.bfloat16)
            part = jnp.dot(lhs, w, preferred_element_type=jnp.float32)
            acc = part if acc is None else acc + part
        if post_scale is not None:
            acc = acc * post_scale
        if out_stage_ref is not None:
            if isinstance(out_stage_ref, tuple):
                lo_out, hi_out = out_stage_ref
                half_n = N // 2
                val = acc if lo_out.dtype == jnp.float32 else acc.astype(jnp.bfloat16)
                if n0 < half_n:
                    lo_out[:, pl.ds(n0, tn)] = val
                else:
                    hi_out[:, pl.ds(n0 - half_n, tn)] = val
            else:
                out_stage_ref[:, pl.ds(n0, tn)] = (
                    acc
                    if out_stage_ref.dtype == jnp.float32
                    else acc.astype(jnp.bfloat16)
                )
        else:
            cols.append(acc)
    if out_stage_ref is not None:
        return None
    return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)


def _fp4_blockdiag_dot(
    xc,
    wslot,
    sslot,
    K,
    N,
    kc,
    kperm=False,
    fp8_lhs=False,
    n_tile=0,
    prequant_sc=None,
    nrows=None,
    post_scale=None,
    qblock=0,
):
    """``xc [A, K]`` bf16 @ an NVFP4 slab (``wslot`` u32 words ``[K/8, N]``, block-16 scales

    ``sslot [K/16, N]``) -> f32 ``[A, N]``, exact in f32 (or native fp8xfp8 when
    ``fp8_lhs``). qblock: the slab is block-scaled instead and A rows run a plain dot.
    """
    if qblock:
        if prequant_sc is not None:
            raise ValueError("qblock fp4 dots take a bf16 LHS (no prequantized fp8 x)")
        return _fp4_qblock_dot(
            xc, wslot, sslot, K, N, qblock, post_scale=post_scale, nrows=nrows
        )
    A = (
        nrows
        if nrows is not None
        else (xc.shape[0] if xc is not None else prequant_sc.shape[0])
    )
    if kperm:
        assert kc == 256, f"kperm blockdiag requires kc=256, got {kc}"
    kc = min(K, kc)
    gpc = kc // FP4_GROUP
    rows = A * gpc
    col_iota = jax.lax.broadcasted_iota(jnp.int32, (rows, kc), 1)
    diag = jax.lax.broadcasted_iota(jnp.int32, (rows, kc), 0) % gpc == (
        col_iota % FP4_GROUP if kperm else col_iota // FP4_GROUP
    )
    can_fp8_m = A >= 32 and A % 32 == 0
    use_fp8_lhs = (fp8_lhs or prequant_sc is not None) and can_fp8_m
    if use_fp8_lhs and prequant_sc is None:
        xf, x_sc = _quant_fp8_rows(xc)
    elif use_fp8_lhs:
        xf, x_sc = xc, prequant_sc
    else:
        xf = x_sc = None
    z_lhs = jnp.zeros((rows, kc), jnp.float8_e4m3fn if use_fp8_lhs else jnp.bfloat16)

    def make_lhs(c0):
        if use_fp8_lhs:
            xs = xf[:, c0 : c0 + kc]
        else:
            xs = xc[:, c0 : c0 + kc].astype(jnp.bfloat16)
        return jnp.where(
            diag,
            jnp.broadcast_to(xs[:, None, :], (A, gpc, kc)).reshape(rows, kc),
            z_lhs,
        )

    # At A >= 4 (rows >= 64), cap column tile at 512 ([64, 512] f32 = 32 vregs) and
    # compute make_lhs(c0) on the fly so %v never spills on the 64-vreg v7x file.
    bd_tn = min(n_tile, 512) if (n_tile > 0 and A >= 4) else n_tile
    if bd_tn > 0 and N > bd_tn and A >= 4:
        cols = []
        for n0 in range(0, N, bd_tn):
            tn = min(bd_tn, N - n0)
            acc = blk = None
            for c0 in range(0, K, kc):
                lhs = make_lhs(c0)
                w = pltpu.bitcast(
                    wslot[pl.ds(c0 // FP4_PACK, kc // FP4_PACK), pl.ds(n0, tn)],
                    jnp.float4_e2m1fn,
                ).astype(jnp.float8_e4m3fn)
                res = jnp.dot(lhs, w, preferred_element_type=jnp.float32)
                s, blk = _scale_rows(sslot, c0 // FP4_GROUP, gpc, tn, blk, n0=n0)
                part = res * (jnp.concatenate([s] * A, axis=0) if A > 1 else s)
                acc = part if acc is None else acc + part
            cols.append(
                jnp.concatenate(
                    [
                        jnp.sum(acc[a * gpc : (a + 1) * gpc], axis=0, keepdims=True)
                        for a in range(A)
                    ],
                    axis=0,
                )
            )
        out = jnp.concatenate(cols, axis=1)
        sc_mul = x_sc if (use_fp8_lhs and x_sc is not None) else None
        if post_scale is not None:
            sc_mul = post_scale if sc_mul is None else sc_mul * post_scale
        return out * sc_mul if sc_mul is not None else out

    acc = blk = None
    for c0 in range(0, K, kc):
        lhs = make_lhs(c0)
        w = pltpu.bitcast(
            wslot[pl.ds(c0 // FP4_PACK, kc // FP4_PACK), pl.ds(0, N)],
            jnp.float4_e2m1fn,
        ).astype(jnp.float8_e4m3fn)
        res = jnp.dot(lhs, w, preferred_element_type=jnp.float32)
        s, blk = _scale_rows(sslot, c0 // FP4_GROUP, gpc, N, blk)
        part = res * (jnp.concatenate([s] * A, axis=0) if A > 1 else s)
        acc = part if acc is None else acc + part
    out = jnp.concatenate(
        [
            jnp.sum(acc[a * gpc : (a + 1) * gpc], axis=0, keepdims=True)
            for a in range(A)
        ],
        axis=0,
    )
    sc_mul = x_sc if (use_fp8_lhs and x_sc is not None) else None
    if post_scale is not None:
        sc_mul = post_scale if sc_mul is None else sc_mul * post_scale
    return out * sc_mul if sc_mul is not None else out


def _fp8_dot(
    x,
    wslot,
    scale_row,
    K,
    N,
    chunk_words,
    fp8_lhs=False,
    lhs_chunk_fn=None,
    prequant_sc=None,
    out_stage_ref=None,
    post_scale=None,
    nrows=None,
    roll_n_loop: bool = False,
):
    """fp8 weights held as ``[K/4, N]`` u32 words; channelwise ``scale_row [1, N]``.

    Args:
        x: Input activations ``[M, K]`` (or ``None`` when ``lhs_chunk_fn`` supplies tiles).
        wslot: VMEM ref of packed fp8 weights ``[K // 4, N]`` uint32.
        scale_row: Either an f32 array ``[1, N]`` or a callable ``(n0, tn) -> [1, tn]``
            reading per-tile channel scales directly from VMEM (required when
            ``roll_n_loop=True``).
        K, N, chunk_words: Contraction width, output width, and u32 words per K chunk.
        fp8_lhs: Enable native fp8 x fp8 dots when ``M`` is a multiple of 32.
        lhs_chunk_fn: Optional callback ``(c_w, cw_w, out_fp8) -> [M, 8 * cw_w]`` supplying
            LHS tiles at static K-chunk offsets.
        prequant_sc, post_scale: Optional per-row f32 scales.
        out_stage_ref: Optional VMEM ref (or ``(lo_out, hi_out)`` half-ref pair) for staging.
        nrows: Explicit static row count when ``x`` is None.
        roll_n_loop: When True on staged dots (cold FP8 ``ex_fch`` fallback), rolls only the
            outer N-tile loop into ``jax.lax.fori_loop`` while keeping the inner K-chunk loop
            statically unrolled (zero K-loop MXU drains, bit-identical IEEE-754 summation
            order, ~1.4k-1.5k IMEM bundles reclaimed across L0 + L61).
    """
    kw = K // 4
    m_rows = (
        nrows
        if nrows is not None
        else (
            x.shape[0]
            if x is not None
            else (
                (
                    out_stage_ref[0].shape[0]
                    if isinstance(out_stage_ref, tuple)
                    else out_stage_ref.shape[0]
                )
                if out_stage_ref is not None
                else 0
            )
        )
    )
    can_fp8_m = m_rows >= 32 and m_rows % 32 == 0
    use_fp8_lhs = (fp8_lhs or prequant_sc is not None) and can_fp8_m
    if use_fp8_lhs:
        chunk_words = min(kw, 128)  # 128 u32 words = 512 fp8 contraction depth
    xf = x_sc = None
    if lhs_chunk_fn is None:
        if use_fp8_lhs and prequant_sc is None:
            xf, x_sc = _quant_fp8_rows(x)
        elif use_fp8_lhs:
            xf, x_sc = x, prequant_sc
    else:
        x_sc = prequant_sc
    tn_step = 256 if (out_stage_ref is not None and N > 256) else N
    row_mul = x_sc if (use_fp8_lhs and x_sc is not None) else None
    if post_scale is not None:
        row_mul = post_scale if row_mul is None else row_mul * post_scale

    def _dot_one_n_tile(n0, tn):
        acc = None
        for c in range(0, kw, chunk_words):
            cw = min(chunk_words, kw - c)
            w = pltpu.bitcast(wslot[pl.ds(c, cw), pl.ds(n0, tn)], jnp.float8_e4m3fn)
            if lhs_chunk_fn is not None:
                lhs = lhs_chunk_fn(c // 2, cw // 2, use_fp8_lhs)
            elif use_fp8_lhs:
                lhs = xf[:, c * 4 : (c + cw) * 4]
            else:
                lhs = x[:, c * 4 : (c + cw) * 4].astype(jnp.bfloat16)
            part = jnp.dot(
                lhs,
                w,
                preferred_element_type=jnp.float32,
            )
            acc = part if acc is None else acc + part
        sc_sub = (
            scale_row(n0, tn) if callable(scale_row) else scale_row[:, n0 : n0 + tn]
        )
        return acc * (row_mul * sc_sub) if row_mul is not None else acc * sc_sub

    tn_roll = 512
    can_roll_n = bool(
        roll_n_loop
        and out_stage_ref is not None
        and callable(scale_row)
        and N % tn_roll == 0
        and (
            not isinstance(out_stage_ref, tuple)
            or (N % 2 == 0 and (N // 2) % tn_roll == 0)
        )
    )
    if can_roll_n:
        # Use a single 512-col N-tile per loop iteration so one jnp.dot drives
        # mxu0 (256 cols) and mxu1 (256 cols) in lockstep at dp=2 (18c/tile)
        # without K-splitting or staggering two separate 256-col dots.
        if isinstance(out_stage_ref, tuple):
            lo_out, hi_out = out_stage_ref
            half_n = N // 2
            n_nh = half_n // tn_roll

            for out_ref, n_base in ((lo_out, 0), (hi_out, half_n)):

                def _n_step_half(ni, carry_, out_ref=out_ref, n_base=n_base):
                    c_off = pl.multiple_of(ni * tn_roll, tn_roll)
                    acc = _dot_one_n_tile(
                        pl.multiple_of(n_base + c_off, tn_roll), tn_roll
                    )
                    out_ref[:, pl.ds(c_off, tn_roll)] = (
                        acc
                        if out_ref.dtype == jnp.float32
                        else acc.astype(jnp.bfloat16)
                    )
                    return carry_

                jax.lax.fori_loop(0, n_nh, _n_step_half, 0)
        else:

            def _n_step_single(ni, carry_):
                n0_tr = pl.multiple_of(ni * tn_roll, tn_roll)
                acc = _dot_one_n_tile(n0_tr, tn_roll)
                out_stage_ref[:, pl.ds(n0_tr, tn_roll)] = (
                    acc
                    if out_stage_ref.dtype == jnp.float32
                    else acc.astype(jnp.bfloat16)
                )
                return carry_

            jax.lax.fori_loop(0, N // tn_roll, _n_step_single, 0)
        return None

    cols = [] if out_stage_ref is None else None
    for n0 in range(0, N, tn_step):
        tn = min(tn_step, N - n0)
        acc = _dot_one_n_tile(n0, tn)
        if out_stage_ref is not None:
            if isinstance(out_stage_ref, tuple):
                lo_out, hi_out = out_stage_ref
                half_n = N // 2
                val = acc if lo_out.dtype == jnp.float32 else acc.astype(jnp.bfloat16)
                if n0 < half_n:
                    lo_out[:, pl.ds(n0, tn)] = val
                else:
                    hi_out[:, pl.ds(n0 - half_n, tn)] = val
            else:
                out_stage_ref[:, pl.ds(n0, tn)] = (
                    acc
                    if out_stage_ref.dtype == jnp.float32
                    else acc.astype(jnp.bfloat16)
                )
        else:
            cols.append(acc)
    if out_stage_ref is not None:
        return None
    return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=1)
