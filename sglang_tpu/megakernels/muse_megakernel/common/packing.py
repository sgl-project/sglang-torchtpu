# SPDX-License-Identifier: Apache-2.0
"""bf16 / fp8 / int8 row packing into u32 words and per-row fp8 scaling."""

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


def _bf16_bits(x):
    """f32 -> its round-to-nearest-even bf16 bit pattern in the low 16 bits of a u32."""
    b = jax.lax.bitcast_convert_type(x, jnp.uint32)
    return (b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) >> 16


def _pack_bf16x2(x):
    """f32/bf16 ``[..., 2n]`` -> u32 ``[..., n]``: bf16 of the first half low, of the second half high.

    Halves a collective payload without a 16-row bf16 tile on 8-row buffers.
    When ``x`` is already ``bfloat16``, low 16 bits after f32 upcast are already zero, so
    software RNE rounding is skipped (bit-identical, 3 VALU ops instead of 12).
    """
    n = x.shape[-1] // 2
    if x.dtype == jnp.bfloat16:
        b = jax.lax.bitcast_convert_type(x.astype(jnp.float32), jnp.uint32)
        return (b[..., :n] >> 16) | (b[..., n:] & jnp.uint32(0xFFFF0000))
    return _bf16_bits(x[..., :n]) | (_bf16_bits(x[..., n:]) << 16)


def _unpack_bf16x2(w):
    lo = jax.lax.bitcast_convert_type(w << 16, jnp.float32)
    hi = jax.lax.bitcast_convert_type(w & jnp.uint32(0xFFFF0000), jnp.float32)
    return jnp.concatenate([lo, hi], axis=-1)


def y_words(c: MKConfig) -> int:
    """u32 words per (row, slot) expert partial in ysend / pad_y."""
    return (c.expert_hidden // 4 + LANE) if c.y_quant else (c.expert_hidden // 2)


def _row_amax(ax):
    """Row-wise max of non-negative 2D tensor [M, K] using 128-lane VPU tree before 1 XLU max."""
    if ax.ndim == 2 and ax.shape[1] > LANE and ax.shape[1] % LANE == 0:
        n_tiles = ax.shape[1] // LANE
        tiles = [ax[:, k * LANE : (k + 1) * LANE] for k in range(n_tiles)]
        while len(tiles) > 1:
            tiles = [
                jnp.maximum(tiles[2 * i], tiles[2 * i + 1])
                if 2 * i + 1 < len(tiles)
                else tiles[2 * i]
                for i in range((len(tiles) + 1) // 2)
            ]
        return jnp.max(tiles[0], axis=1, keepdims=True)
    return jnp.max(ax, axis=1, keepdims=True)


def _scale_fp8_range(x, nonneg: bool = False):
    """Per-row scale of x [M, K] into [-448, 448] f32 without fp8 cast -> (x_scaled, x_sc [M, 1])."""
    x32 = x if x.dtype == jnp.float32 else x.astype(jnp.float32)
    amax = _row_amax(x32 if nonneg else jnp.abs(x32))
    sc = amax * jnp.float32(1.0 / 448.0)
    # Route sc through select so libtpu does not rematerialize amax / 448 at every consumer.
    sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
    inv = jnp.where(
        amax == 0,
        jnp.zeros_like(amax),
        jnp.float32(448.0) / jnp.maximum(amax, jnp.float32(1e-30)),
    )
    return x32 * inv, sc


def _quant_fp8_rows(x, nonneg: bool = False):
    """Per-row dynamic float8_e4m3fn quantization of x [M, K] -> (x_fp8, x_sc [M, 1] f32)."""
    x_scaled, sc = _scale_fp8_range(x, nonneg=nonneg)
    return x_scaled.astype(jnp.float8_e4m3fn), sc


def _lane_amax_tree(x):
    """Per-lane absmax across ``[..., 128 * k]`` -> ``[..., 128]`` f32 via balanced binary tree."""
    n_lanes = x.shape[-1] // LANE
    tiles = [
        jnp.abs(x[..., k * LANE : (k + 1) * LANE]).astype(jnp.float32)
        for k in range(n_lanes)
    ]
    while len(tiles) > 1:
        tiles = [
            jnp.maximum(tiles[2 * i], tiles[2 * i + 1])
            if 2 * i + 1 < len(tiles)
            else tiles[2 * i]
            for i in range((len(tiles) + 1) // 2)
        ]
    return tiles[0]


def _pack_int8_scaled_tiles(quarters, amax):
    """4 quarter tiles ``4 x [..., n]`` + precomputed per-lane ``amax [..., 128]`` -> ``u32 [..., n + 128]``."""
    n = quarters[0].shape[-1]
    sc = amax * jnp.float32(1.0 / 127.0)
    sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
    inv = jnp.where(
        amax == 0,
        jnp.zeros_like(amax),
        jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
    )
    inv_n = inv if n == LANE else jnp.concatenate([inv] * (n // LANE), axis=-1)
    ubs = []
    for xb in quarters:
        xb32 = xb if xb.dtype == jnp.float32 else xb.astype(jnp.float32)
        qb = jnp.clip(jnp.rint(xb32 * inv_n), -127.0, 127.0).astype(jnp.int32)
        ubs.append(jax.lax.bitcast_convert_type(qb, jnp.uint32) & jnp.uint32(0xFF))
    words = (ubs[0] | (ubs[1] << 8)) | ((ubs[2] << 16) | (ubs[3] << 24))
    sc_u32 = jax.lax.bitcast_convert_type(sc, jnp.uint32)
    return jnp.concatenate([words, sc_u32], axis=-1)


def _pack_int8_scaled(x, amax=None):
    """f32/bf16 [..., 4n] -> u32 [..., n + LANE]: 4 signed int8s per u32 + per-lane (block-32) f32 scales."""
    n = x.shape[-1] // 4
    if amax is None:
        amax = _lane_amax_tree(x)
    sc = amax * jnp.float32(1.0 / 127.0)
    sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
    inv = jnp.where(
        amax == 0,
        jnp.zeros_like(amax),
        jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
    )
    cols = []
    for c0 in range(0, n, LANE):
        w = None
        for b in range(4):
            xb = x[..., b * n + c0 : b * n + c0 + LANE]
            xb32 = xb if xb.dtype == jnp.float32 else xb.astype(jnp.float32)
            qb = jnp.clip(jnp.rint(xb32 * inv), -127.0, 127.0).astype(jnp.int32)
            ub = jax.lax.bitcast_convert_type(qb, jnp.uint32) & jnp.uint32(0xFF)
            w = ub if b == 0 else (w | (ub << (8 * b)))
        cols.append(w)
    cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
    return jnp.concatenate(cols, axis=-1)


def _pack_y_tiles(tiles, amax, c: MKConfig):
    """Pack pre-tiled W2 output ``4 x [..., He // 4]`` (when He == 4096) without concat/reslice."""
    if len(tiles) == 4:
        if c.y_quant:
            return _pack_int8_scaled_tiles(tiles, amax)
        w0 = _bf16_bits(tiles[0]) | (_bf16_bits(tiles[2]) << 16)
        w1 = _bf16_bits(tiles[1]) | (_bf16_bits(tiles[3]) << 16)
        return jnp.concatenate([w0, w1], axis=-1)
    y = tiles[0] if len(tiles) == 1 else jnp.concatenate(tiles, axis=-1)
    return _pack_y(y, c)


def _unpack_int8_scaled(w):
    """u32 [..., n + LANE] -> f32 [..., 4n] using lane-replicated scale (zero XLU ops)."""
    n = w.shape[-1] - LANE
    words = jax.lax.bitcast_convert_type(w[..., :n], jnp.int32)
    sc_tile = jax.lax.bitcast_convert_type(w[..., n : n + LANE], jnp.float32)
    sc_n = sc_tile if n == LANE else jnp.concatenate([sc_tile] * (n // LANE), axis=-1)
    q0 = ((words << 24) >> 24).astype(jnp.float32) * sc_n
    q1 = ((words << 16) >> 24).astype(jnp.float32) * sc_n
    q2 = ((words << 8) >> 24).astype(jnp.float32) * sc_n
    q3 = (words >> 24).astype(jnp.float32) * sc_n
    return jnp.concatenate([q0, q1, q2, q3], axis=-1)


def _pack_y_staged(y_ref, row0: int, nrows_strip: int, He: int, c: MKConfig, amax=None):
    """Pack bf16 rows ``[row0, row0 + nrows_strip)`` of VMEM ref ``y_ref`` without spilling.

    ``y_ref`` may be a single ``[>= row0 + nrows_strip, He]`` bf16 ref or a
    ``(lo_ref, hi_ref)`` pair holding the two ``He // 2`` column halves.
    Reads one ``LANE``-wide (128-col) tile per byte-quarter for ``y_quant=1`` (peak ~24 vregs
    for 16 rows instead of 64+) and 256-col strips for ``y_quant=0``.
    """
    rs = pl.ds(row0, nrows_strip)
    half = He // 2
    if isinstance(y_ref, tuple):
        lo_ref, hi_ref = y_ref
    else:
        lo_ref = y_ref.at[:, pl.ds(0, half)]
        hi_ref = y_ref.at[:, pl.ds(half, half)]

    def _read_slice(col0: int, width: int):
        if col0 < half:
            return lo_ref[rs, pl.ds(col0, width)]
        return hi_ref[rs, pl.ds(col0 - half, width)]

    if c.y_quant:
        n = He // 4
        if amax is None:
            amax = jnp.maximum(
                _lane_amax_tree(lo_ref[rs, pl.ds(0, half)]),
                _lane_amax_tree(hi_ref[rs, pl.ds(0, half)]),
            )
        sc = amax * jnp.float32(1.0 / 127.0)
        sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
        inv = jnp.where(
            amax == 0,
            jnp.zeros_like(amax),
            jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
        )
        cols = []
        for c0 in range(0, n, LANE):
            w = None
            for b in range(4):
                xb32 = _read_slice(b * n + c0, LANE).astype(jnp.float32)
                qb = jnp.clip(jnp.rint(xb32 * inv), -127.0, 127.0).astype(jnp.int32)
                ub = jax.lax.bitcast_convert_type(qb, jnp.uint32) & jnp.uint32(0xFF)
                w = ub if b == 0 else (w | (ub << (8 * b)))
            cols.append(w)
        cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
        return jnp.concatenate(cols, axis=-1)
    step = min(half, 256)
    cols = []
    for c0 in range(0, half, step):
        lo = jax.lax.bitcast_convert_type(
            lo_ref[rs, pl.ds(c0, step)].astype(jnp.float32), jnp.uint32
        )
        hi = jax.lax.bitcast_convert_type(
            hi_ref[rs, pl.ds(c0, step)].astype(jnp.float32), jnp.uint32
        )
        cols.append((lo >> 16) | (hi & jnp.uint32(0xFFFF0000)))
    return cols[0] if len(cols) == 1 else jnp.concatenate(cols, axis=-1)


def _add_unpacked_y_tiles(ysum_tiles, w_ref, c: MKConfig):
    """Unpack one TP source ``w_ref [K, yw]`` u32 and accumulate into ``He // LANE`` f32 tiles."""
    He = c.expert_hidden
    n_tiles = He // LANE
    if ysum_tiles is None:
        ysum_tiles = [None] * n_tiles
    if c.y_quant:
        n = He // 4
        q_tiles = n // LANE
        sc = jax.lax.bitcast_convert_type(
            w_ref[:, pl.ds(n, LANE)], jnp.float32
        )  # [K, LANE], 1 vreg
        for t in range(q_tiles):
            wd = jax.lax.bitcast_convert_type(
                w_ref[:, pl.ds(t * LANE, LANE)], jnp.int32
            )  # [K, LANE], 1 vreg
            for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
                qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(jnp.float32)
                idx = b * q_tiles + t
                val = qb * sc
                ysum_tiles[idx] = (
                    val if ysum_tiles[idx] is None else (ysum_tiles[idx] + val)
                )
        return ysum_tiles
    half = He // 2
    h_tiles = half // LANE
    for t in range(h_tiles):
        wd = w_ref[:, pl.ds(t * LANE, LANE)]  # [K, LANE] u32, 1 vreg
        lo = jax.lax.bitcast_convert_type(wd << 16, jnp.float32)
        hi = jax.lax.bitcast_convert_type(wd & jnp.uint32(0xFFFF0000), jnp.float32)
        ysum_tiles[t] = lo if ysum_tiles[t] is None else (ysum_tiles[t] + lo)
        ysum_tiles[h_tiles + t] = (
            hi if ysum_tiles[h_tiles + t] is None else (ysum_tiles[h_tiles + t] + hi)
        )
    return ysum_tiles


def _finish_combine_row(
    ysum_tiles, is_live, smr, pw_row: int, wk_r, u_send_ref, r, c: MKConfig
):
    """Apply post-expert RMSNorm, weighted top-k combine, and u_send pack on tiled ``ysum_tiles``."""
    He = c.expert_hidden
    n_tiles = He // LANE
    ysc_tiles = []
    sq0 = sq1 = None
    for t in range(n_tiles):
        yt = (
            jnp.where(is_live, ysum_tiles[t], 0.0)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        pwt = smr[pw_row : pw_row + 1, t * LANE : (t + 1) * LANE]  # [1, LANE] f32
        ysc = yt * pwt
        ysc_tiles.append(ysc)
        sq = ysc * ysc
        if t % 2 == 0:
            sq0 = sq if sq0 is None else (sq0 + sq)
        else:
            sq1 = sq if sq1 is None else (sq1 + sq)
    sq_lane = sq0 if sq1 is None else (sq0 + sq1)
    mean_sq = jnp.sum(sq_lane, axis=-1, keepdims=True) * jnp.float32(1.0 / He)
    nrm = jax.lax.rsqrt(mean_sq + c.post_eps)  # [K, 1] f32
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode() >= 1:
        u_tiles = []
        u_amax = None
        for t in range(n_tiles):
            yn = (ysc_tiles[t] * nrm).astype(jnp.bfloat16).astype(jnp.float32)
            ut = jnp.sum(yn * wk_r, axis=0, keepdims=True)
            u_tiles.append(ut)
            ua = jnp.abs(ut)
            u_amax = ua if u_amax is None else jnp.maximum(u_amax, ua)
        q_tiles = n_tiles // 4
        quarters = [
            jnp.concatenate(u_tiles[b * q_tiles : (b + 1) * q_tiles], axis=-1)
            for b in range(4)
        ]
        u_send_ref[pl.ds(r, 1), :] = _pack_int8_scaled_tiles(quarters, u_amax)
        return
    h_tiles = n_tiles // 2
    u_pack = []
    for t in range(h_tiles):
        yn_lo = (ysc_tiles[t] * nrm).astype(jnp.bfloat16).astype(jnp.float32)
        u_lo = jnp.sum(yn_lo * wk_r, axis=0, keepdims=True)
        yn_hi = (ysc_tiles[h_tiles + t] * nrm).astype(jnp.bfloat16).astype(jnp.float32)
        u_hi = jnp.sum(yn_hi * wk_r, axis=0, keepdims=True)
        u_pack.append(_bf16_bits(u_lo) | (_bf16_bits(u_hi) << 16))
    u_send_ref[pl.ds(r, 1), :] = jnp.concatenate(u_pack, axis=-1)


def _pack_y(x, c: MKConfig, amax=None):
    if c.y_quant:
        return _pack_int8_scaled(x, amax=amax)
    return _pack_bf16x2(
        x if x.dtype in (jnp.float32, jnp.bfloat16) else x.astype(jnp.float32)
    )


def _unpack_y(w, c: MKConfig):
    return _unpack_int8_scaled(w) if c.y_quant else _unpack_bf16x2(w)


def coll_fp8_mode() -> int:
    return int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_COLL_FP8", "2"))


def hl_words(c: MKConfig, for_rs: bool = False) -> int:
    """u32 words per row of o_send / f_send / pad_o_ag / pad_f (and pad_o_rs when for_rs)."""
    m = coll_fp8_mode()
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return c.hidden_local // 4 + LANE
    return c.hidden_local // 2


def u_words(c: MKConfig) -> int:
    """u32 words per row of u_send / pad_u."""
    m = coll_fp8_mode()
    if c.row_tile and c.tiled_vmem_pads and m >= 1:
        return c.expert_hidden // 4 + LANE
    return c.expert_hidden // 2


def _pack_hl(x, c: MKConfig, for_rs: bool = False):
    m = coll_fp8_mode()
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return _pack_int8_scaled(x)
    return _pack_bf16x2(x)


def _unpack_hl(w, c: MKConfig, for_rs: bool = False):
    m = coll_fp8_mode()
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return _unpack_int8_scaled(w)
    return _unpack_bf16x2(w)


def _pack_u(x, c: MKConfig):
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode() >= 1:
        return _pack_int8_scaled(x)
    return _pack_bf16x2(x)


def _unpack_u(w, c: MKConfig):
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode() >= 1:
        return _unpack_int8_scaled(w)
    return _unpack_bf16x2(w)


def _unpack_u_to_lhs(w_ref, lhs_ref, r0, r_ok, c: MKConfig):
    """Unpack ``w_ref [M, u_words]`` directly into ``lhs_ref[r0:r0+M, :He]`` bf16 (~6 vregs).

    Supports both 2D ``[R, H]`` and 3D ``[tp, R, Hl]`` (``_alias_lhs_w13``) ``lhs_ref``.
    Processes one 128-lane u32 tile at a time to avoid materializing a full
    ``[M, He]`` f32 intermediate (64+ vregs at M=16, He=4096) and spilling.
    """
    M = w_ref.shape[0]
    He = c.expert_hidden
    Hl = c.hidden_local
    lhs_3d = lhs_ref.ndim == 3

    def _put(col0: int, val):
        if lhs_3d:
            lhs_ref[col0 // Hl, pl.ds(r0, M), pl.ds(col0 % Hl, LANE)] = val
        else:
            lhs_ref[pl.ds(r0, M), pl.ds(col0, LANE)] = val

    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode() >= 1:
        n = He // 4
        q_tiles = n // LANE
        sc = jax.lax.bitcast_convert_type(w_ref[:, pl.ds(n, LANE)], jnp.float32)
        for t in range(q_tiles):
            wd = jax.lax.bitcast_convert_type(
                w_ref[:, pl.ds(t * LANE, LANE)], jnp.int32
            )
            for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
                qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(jnp.float32) * sc
                _put(
                    (b * q_tiles + t) * LANE,
                    jnp.where(r_ok, qb, 0.0).astype(jnp.bfloat16),
                )
        return
    half = He // 2
    h_tiles = half // LANE
    for t in range(h_tiles):
        wd = w_ref[:, pl.ds(t * LANE, LANE)]
        lo = jax.lax.bitcast_convert_type(wd << 16, jnp.float32)
        hi = jax.lax.bitcast_convert_type(wd & jnp.uint32(0xFFFF0000), jnp.float32)
        _put(t * LANE, jnp.where(r_ok, lo, 0.0).astype(jnp.bfloat16))
        _put((h_tiles + t) * LANE, jnp.where(r_ok, hi, 0.0).astype(jnp.bfloat16))


def _unpack_u_pair8_to_lhs(w0_ref, w1_ref, lhs_ref, r0, r_ok, c: MKConfig):
    """Unpack two 8-row ``[8, u_words]`` refs into 16-row-aligned ``lhs_ref[r0:r0+16, :He]`` bf16."""
    He = c.expert_hidden
    Hl = c.hidden_local
    lhs_3d = lhs_ref.ndim == 3

    def _put(col0: int, val):
        if lhs_3d:
            lhs_ref[col0 // Hl, pl.ds(r0, 16), pl.ds(col0 % Hl, LANE)] = val
        else:
            lhs_ref[pl.ds(r0, 16), pl.ds(col0, LANE)] = val

    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode() >= 1:
        n = He // 4
        q_tiles = n // LANE
        sc = jax.lax.bitcast_convert_type(
            jnp.concatenate(
                [w0_ref[:, pl.ds(n, LANE)], w1_ref[:, pl.ds(n, LANE)]], axis=0
            ),
            jnp.float32,
        )
        for t in range(q_tiles):
            wd = jax.lax.bitcast_convert_type(
                jnp.concatenate(
                    [
                        w0_ref[:, pl.ds(t * LANE, LANE)],
                        w1_ref[:, pl.ds(t * LANE, LANE)],
                    ],
                    axis=0,
                ),
                jnp.int32,
            )
            for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
                qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(jnp.float32) * sc
                _put(
                    (b * q_tiles + t) * LANE,
                    jnp.where(r_ok, qb, 0.0).astype(jnp.bfloat16),
                )
        return
    half = He // 2
    h_tiles = half // LANE
    for t in range(h_tiles):
        wd = jnp.concatenate(
            [w0_ref[:, pl.ds(t * LANE, LANE)], w1_ref[:, pl.ds(t * LANE, LANE)]],
            axis=0,
        )
        lo = jax.lax.bitcast_convert_type(wd << 16, jnp.float32)
        hi = jax.lax.bitcast_convert_type(wd & jnp.uint32(0xFFFF0000), jnp.float32)
        _put(t * LANE, jnp.where(r_ok, lo, 0.0).astype(jnp.bfloat16))
        _put((h_tiles + t) * LANE, jnp.where(r_ok, hi, 0.0).astype(jnp.bfloat16))
