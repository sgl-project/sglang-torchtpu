# SPDX-License-Identifier: Apache-2.0
"""bf16 / fp8 / int8 row packing into u32 words and per-row fp8 scaling."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import FP4_PACK, LANE


def _pack_bf16_pair(lo, hi):
    """Pack two equal-shape f32/bf16 arrays into u32 (``lo`` in low 16 bits, ``hi`` in high 16).

    Uses hardware RNE f32->bf16 conversion (3 VALU ops) instead of software bit-rounding
    (12 ops), producing bit-identical uint32 packed bf16 words.
    """
    lo_bf = lo if lo.dtype == jnp.bfloat16 else lo.astype(jnp.bfloat16)
    hi_bf = hi if hi.dtype == jnp.bfloat16 else hi.astype(jnp.bfloat16)
    b_lo = jax.lax.bitcast_convert_type(lo_bf.astype(jnp.float32), jnp.uint32)
    b_hi = jax.lax.bitcast_convert_type(hi_bf.astype(jnp.float32), jnp.uint32)
    return (b_lo >> 16) | (b_hi & jnp.uint32(0xFFFF0000))


def _pack_bf16x2(x):
    """f32/bf16 ``[..., 2n]`` -> u32 ``[..., n]``: bf16 of the first half low, of the second half high.

    Halves a collective payload without a 16-row bf16 tile on 8-row buffers, using
    hardware RNE f32->bf16 conversion instead of software bit-rounding.
    """
    n = x.shape[-1] // 2
    x_bf = x if x.dtype == jnp.bfloat16 else x.astype(jnp.bfloat16)
    b = jax.lax.bitcast_convert_type(x_bf.astype(jnp.float32), jnp.uint32)
    return (b[..., :n] >> 16) | (b[..., n:] & jnp.uint32(0xFFFF0000))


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


def _pack_i8x4(q0, q1, q2, q3, *, hw_pack: bool = True):
    """Pack four int32 tensors (values in [-127, 127]) into one uint32 tensor (bytes 0..3)."""
    if hw_pack:
        return pltpu.pack_elementwise((q0, q1, q2, q3), packed_dtype=jnp.int8)
    u0 = jax.lax.bitcast_convert_type(q0, jnp.uint32) & jnp.uint32(0xFF)
    u1 = jax.lax.bitcast_convert_type(q1, jnp.uint32) & jnp.uint32(0xFF)
    u2 = jax.lax.bitcast_convert_type(q2, jnp.uint32) & jnp.uint32(0xFF)
    u3 = jax.lax.bitcast_convert_type(q3, jnp.uint32) & jnp.uint32(0xFF)
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)


def _pack_u8x4(e0, e1, e2, e3, *, hw_pack: bool = True):
    """Pack four int32 tensors (values in [0, 255]) into one uint32 tensor (bytes 0..3)."""
    if hw_pack:
        return pltpu.pack_elementwise((e0, e1, e2, e3), packed_dtype=jnp.uint8)
    u0 = jax.lax.bitcast_convert_type(e0, jnp.uint32) & jnp.uint32(0xFF)
    u1 = jax.lax.bitcast_convert_type(e1, jnp.uint32) & jnp.uint32(0xFF)
    u2 = jax.lax.bitcast_convert_type(e2, jnp.uint32) & jnp.uint32(0xFF)
    u3 = jax.lax.bitcast_convert_type(e3, jnp.uint32) & jnp.uint32(0xFF)
    return u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)


def _e8m0_quant_params(amax):
    """Compute unsigned biased exponent ``e8`` (i32 in [0, 253]) and exact ``inv = 2^(127-e8)``.

    Avoids float reciprocal/division and ``float8_e8m0fnu`` hardware quirks:
    ``e8 == 0`` maps to exact ``+0.0`` on both quantize (``inv = 0``) and decode
    (``bitcast(0 << 23, f32) = +0.0``), while ``1 <= e8 <= 253`` produces exact normal
    powers of two with ``amax / 127.0 <= 2^(e8 - 127) < 2 * amax / 127.0``.
    """
    t = amax * jnp.float32(1.0 / 127.0)
    bits = jax.lax.bitcast_convert_type(t, jnp.uint32)
    e_ceil = ((bits + jnp.uint32(0x007FFFFF)) >> jnp.uint32(23)).astype(jnp.int32)
    e8 = jnp.clip(jnp.where(amax == 0, jnp.int32(0), e_ceil), 0, 253)
    inv_bits = jnp.where(
        e8 == 0,
        jnp.uint32(0),
        (jnp.int32(254) - e8).astype(jnp.uint32) << jnp.uint32(23),
    )
    return e8, jax.lax.bitcast_convert_type(inv_bits, jnp.float32)


def _e8m0_byte_to_f32(w_u32, byte_idx: int):
    """Decode unsigned e8m0 exponent byte ``byte_idx`` (0..3) of u32 ``w_u32`` -> exact f32."""
    exp_mask = jnp.uint32(0x7F800000)
    if byte_idx == 0:
        bits = (w_u32 << jnp.uint32(23)) & exp_mask
    elif byte_idx == 1:
        bits = (w_u32 << jnp.uint32(15)) & exp_mask
    elif byte_idx == 2:
        bits = (w_u32 << jnp.uint32(7)) & exp_mask
    else:
        bits = (w_u32 >> jnp.uint32(1)) & exp_mask
    return jax.lax.bitcast_convert_type(bits, jnp.float32)


def _pack_int8_scaled_tiles(quarters, amax, *, hw_pack: bool = False):
    """4 quarter tiles ``4 x [..., n]`` + precomputed per-lane ``amax [..., 128]`` -> ``u32 [..., n + 128]``.

    Args:
        quarters: Four equal-shape float32/bfloat16 arrays ``[..., n]`` (``n`` a multiple
            of ``LANE`` = 128) holding the four column quarters to pack into signed int8 bytes.
        amax: Precomputed per-lane absmax ``[..., 128]`` in float32 across the four quarters.
        hw_pack: When True, emit native ``pltpu.pack_elementwise(..., packed_dtype=jnp.int8)``
            (1 hardware pack instruction per 4 bytes in little-endian byte order, bit-identical
            to the mask/shift/OR fallback for values in ``[-127, 127]``).
    """
    n = quarters[0].shape[-1]
    sc = amax * jnp.float32(1.0 / 127.0)
    sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
    inv = jnp.where(
        amax == 0,
        jnp.zeros_like(amax),
        jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
    )
    cols = []
    for c0 in range(0, n, LANE):
        if hw_pack:
            qs = []
            for xb in quarters:
                xt = xb[..., c0 : c0 + LANE]
                xt32 = xt if xt.dtype == jnp.float32 else xt.astype(jnp.float32)
                qs.append(
                    jnp.clip(jnp.rint(xt32 * inv), -127.0, 127.0).astype(jnp.int32)
                )
            w = pltpu.pack_elementwise(tuple(qs), packed_dtype=jnp.int8)
        else:
            w = None
            for b, xb in enumerate(quarters):
                xt = xb[..., c0 : c0 + LANE]
                xt32 = xt if xt.dtype == jnp.float32 else xt.astype(jnp.float32)
                qb = jnp.clip(jnp.rint(xt32 * inv), -127.0, 127.0).astype(jnp.int32)
                ub = jax.lax.bitcast_convert_type(qb, jnp.uint32) & jnp.uint32(0xFF)
                w = ub if b == 0 else (w | (ub << (8 * b)))
        cols.append(w)
    cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
    return jnp.concatenate(cols, axis=-1)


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
    hw_pack = x.ndim == 2 and x.shape[0] % 8 == 0
    cols = []
    for c0 in range(0, n, LANE):
        if hw_pack:
            qs = []
            for b in range(4):
                xb = x[..., b * n + c0 : b * n + c0 + LANE]
                xb32 = xb if xb.dtype == jnp.float32 else xb.astype(jnp.float32)
                qs.append(
                    jnp.clip(jnp.rint(xb32 * inv), -127.0, 127.0).astype(jnp.int32)
                )
            cols.append(pltpu.pack_elementwise(tuple(qs), packed_dtype=jnp.int8))
        else:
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
    """Pack pre-tiled W2 output ``4 x [..., He // 4]`` without concatenating/reslicing."""
    if len(tiles) == 4:
        if c.y_quant:
            return _pack_int8_scaled_tiles(tiles, amax, hw_pack=True)
        w0 = _pack_bf16_pair(tiles[0], tiles[2])
        w1 = _pack_bf16_pair(tiles[1], tiles[3])
        return jnp.concatenate([w0, w1], axis=-1)
    y = tiles[0] if len(tiles) == 1 else jnp.concatenate(tiles, axis=-1)
    return _pack_y(y, c)


def _pack_y_tiles_8row(y01_parts, y23_parts, He: int, amax, c: MKConfig):
    """Pack 4-row W2 outputs held as 8-sublane stacked VREG pairs ``([q0; q1], [q2; q3])``.

    Scaling, rounding, clipping, and i32/bf16 conversion execute at 2x sublane utilization
    (8 rows per VREG) directly from registers with zero VMEM staging, producing output
    bit-identical to ``_pack_y_tiles``.

    Args:
        y01_parts: Sequence of ``[8, tn]`` f32 arrays covering ``[0, He // 4)`` with quarter 0
            in rows ``0..3`` and quarter 1 in rows ``4..7``.
        y23_parts: Sequence of ``[8, tn]`` f32 arrays covering ``[0, He // 4)`` with quarter 2
            in rows ``0..3`` and quarter 3 in rows ``4..7``.
        He: Static expert hidden width (multiple of ``4 * LANE``).
        amax: Precomputed ``[4, LANE]`` f32 per-lane absmax when ``c.y_quant`` is True.
        c: Active MKConfig.

    Returns:
        ``[4, y_words(c)]`` uint32 packed expert partials.
    """
    if c.y_quant:
        sc = amax * jnp.float32(1.0 / 127.0)
        sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
        inv = jnp.where(
            amax == 0,
            jnp.zeros_like(amax),
            jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
        )
        inv8 = jnp.concatenate([inv, inv], axis=0)
        cols = []
        for y01, y23 in zip(y01_parts, y23_parts):
            tn = y01.shape[-1]
            for c0 in range(0, tn, LANE):
                q01 = jnp.clip(
                    jnp.rint(y01[:, c0 : c0 + LANE] * inv8), -127.0, 127.0
                ).astype(jnp.int32)
                q23 = jnp.clip(
                    jnp.rint(y23[:, c0 : c0 + LANE] * inv8), -127.0, 127.0
                ).astype(jnp.int32)
                cols.append(
                    pltpu.pack_elementwise(
                        (q01[:4], q01[4:], q23[:4], q23[4:]), packed_dtype=jnp.int8
                    )
                )
        cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
        return jnp.concatenate(cols, axis=-1)
    w0_parts = []
    w1_parts = []
    for y01, y23 in zip(y01_parts, y23_parts):
        w01 = _pack_bf16_pair(y01, y23)
        w0_parts.append(w01[:4])
        w1_parts.append(w01[4:])
    return jnp.concatenate(w0_parts + w1_parts, axis=-1)


def _pack_y_staged_f32(b01_ref, b23_ref, He: int, amax, c: MKConfig):
    """Pack 4-row exact-f32 staged W2 output from two ``[8, He // 4]`` VMEM refs.

    Reads full 8-sublane tiles ``[q0; q1]`` and ``[q2; q3]`` so scaling, rounding,
    clipping, and i32/bf16 conversion execute at 2x sublane utilization (half the VMEM
    loads and VPU ops) while producing output bit-identical to ``_pack_y_tiles``.

    Args:
        b01_ref: ``[8, He // 4]`` f32 VMEM ref with quarter 0 (rows 0..3) and quarter 1 (rows 4..7).
        b23_ref: ``[8, He // 4]`` f32 VMEM ref with quarter 2 (rows 0..3) and quarter 3 (rows 4..7).
        He: Static expert hidden width (multiple of ``4 * LANE``).
        amax: Precomputed ``[4, LANE]`` f32 per-lane absmax when ``c.y_quant`` is True.
        c: Active MKConfig.

    Returns:
        ``[4, y_words(c)]`` uint32 packed expert partials.
    """
    n = He // 4
    if c.y_quant:
        sc = amax * jnp.float32(1.0 / 127.0)
        sc = jnp.where(amax == 0, jnp.zeros_like(sc), sc)
        inv = jnp.where(
            amax == 0,
            jnp.zeros_like(amax),
            jnp.float32(127.0) / jnp.maximum(amax, jnp.float32(1e-30)),
        )
        inv8 = jnp.concatenate([inv, inv], axis=0)
        cols = []
        for c0 in range(0, n, LANE):
            q01 = jnp.clip(
                jnp.rint(b01_ref[:, pl.ds(c0, LANE)] * inv8), -127.0, 127.0
            ).astype(jnp.int32)
            q23 = jnp.clip(
                jnp.rint(b23_ref[:, pl.ds(c0, LANE)] * inv8), -127.0, 127.0
            ).astype(jnp.int32)
            cols.append(
                pltpu.pack_elementwise(
                    (q01[:4], q01[4:], q23[:4], q23[4:]), packed_dtype=jnp.int8
                )
            )
        cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
        return jnp.concatenate(cols, axis=-1)
    step = min(n, 256)
    w0_parts = []
    w1_parts = []
    for c0 in range(0, n, step):
        w01 = _pack_bf16_pair(
            b01_ref[:, pl.ds(c0, step)],
            b23_ref[:, pl.ds(c0, step)],
        )
        w0_parts.append(w01[:4])
        w1_parts.append(w01[4:])
    return jnp.concatenate(w0_parts + w1_parts, axis=-1)


def _pack_y_staged_f32_pair(ab_refs, He: int, amax_ab, c: MKConfig):
    """Pack 8-row exact-f32 staged W2 quarters from four ``[8, He // 4]`` VMEM refs.

    Used by software-pipelined 8-row ``ex_p8`` staging (all 8 rows = expert B). Executes
    scaling, rounding, clipping, and ``pack_elementwise`` at full 8-sublane width with
    zero sublane shuffles or slices, producing output bit-identical to ``_pack_y_tiles``.

    Args:
        ab_refs: Sequence of 4 ``[8, He // 4]`` f32 VMEM refs for quarters ``0..3``.
        He: Static expert hidden width (multiple of ``4 * LANE``).
        amax_ab: Precomputed ``[8, LANE]`` f32 per-lane absmax when ``c.y_quant`` is True.
        c: Active MKConfig.

    Returns:
        ``[8, y_words(c)]`` uint32 packed expert partials.
    """
    n = He // 4
    if c.y_quant:
        sc = amax_ab * jnp.float32(1.0 / 127.0)
        sc = jnp.where(amax_ab == 0, jnp.zeros_like(sc), sc)
        inv = jnp.where(
            amax_ab == 0,
            jnp.zeros_like(amax_ab),
            jnp.float32(127.0) / jnp.maximum(amax_ab, jnp.float32(1e-30)),
        )
        cols = []
        for c0 in range(0, n, LANE):
            qs = [
                jnp.clip(
                    jnp.rint(ab_refs[b][:, pl.ds(c0, LANE)] * inv), -127.0, 127.0
                ).astype(jnp.int32)
                for b in range(4)
            ]
            cols.append(pltpu.pack_elementwise(tuple(qs), packed_dtype=jnp.int8))
        cols.append(jax.lax.bitcast_convert_type(sc, jnp.uint32))
        return jnp.concatenate(cols, axis=-1)
    step = min(n, 256)
    w0_parts = []
    w1_parts = []
    for c0 in range(0, n, step):
        w0_parts.append(
            _pack_bf16_pair(
                ab_refs[0][:, pl.ds(c0, step)],
                ab_refs[2][:, pl.ds(c0, step)],
            )
        )
        w1_parts.append(
            _pack_bf16_pair(
                ab_refs[1][:, pl.ds(c0, step)],
                ab_refs[3][:, pl.ds(c0, step)],
            )
        )
    return jnp.concatenate(w0_parts + w1_parts, axis=-1)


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
            qs = []
            for b in range(4):
                xb32 = _read_slice(b * n + c0, LANE).astype(jnp.float32)
                qs.append(
                    jnp.clip(jnp.rint(xb32 * inv), -127.0, 127.0).astype(jnp.int32)
                )
            cols.append(pltpu.pack_elementwise(tuple(qs), packed_dtype=jnp.int8))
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


def _combine_row_to_yn_f32(
    ysum_tiles, is_live, smr, pw_row: int, stage_ref, dst_row0, c: MKConfig
):
    """Apply post-expert RMSNorm on ``ysum_tiles`` and stage f32 ``ysc * nrm [K, He]`` in ``stage_ref``.

    Args:
        ysum_tiles: ``He // LANE`` float32 tiles of shape ``[K, LANE]`` summed across TP ranks.
        is_live: Scalar bool predicate indicating whether this row is below ``n_live``.
        smr: Small-weights VMEM ref holding ``post_expert_w`` at ``pw_row``.
        pw_row: Row index of ``post_expert_w`` inside ``smr``.
        stage_ref: VMEM f32 ref ``[>= dst_row0 + K, He]`` receiving normalized outputs.
        dst_row0: Destination row offset inside ``stage_ref`` (multiple of ``K``).
        c: Active MKConfig.
    """
    He = c.expert_hidden
    K = c.top_k
    n_tiles = He // LANE
    ysc_tiles = []
    sq0 = sq1 = None
    # Pair consecutive [K, LANE] tiles into [2*K, LANE] bf16 so each hardware
    # vpack.c.f32.bf16 packs two tiles instead of duplicating one tile per pack.
    for t0 in range(0, n_tiles, 2):
        y0 = jnp.where(is_live, ysum_tiles[t0], 0.0)
        if t0 + 1 < n_tiles:
            y1 = jnp.where(is_live, ysum_tiles[t0 + 1], 0.0)
            y01 = (
                jnp.concatenate([y0, y1], axis=0)
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            pair = ((t0, y01[:K]), (t0 + 1, y01[K:]))
        else:
            pair = ((t0, y0.astype(jnp.bfloat16).astype(jnp.float32)),)
        for t, yt in pair:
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
    rs_dst = pl.ds(pl.multiple_of(dst_row0, K), K)
    for t in range(n_tiles):
        stage_ref[rs_dst, pl.ds(t * LANE, LANE)] = ysc_tiles[t] * nrm


def _build_combine_w_mat(
    wsel_ref,
    r_base,
    c: MKConfig,
    *,
    n_rows: int = 8,
    fold_2x: bool = False,
):
    """Build 2-term BF16 block-diagonal router-weight matrix ``[16, n_k]`` for MXU combine.

    Masks columns ``>= K`` to ``+0.0`` before a single strided lane roll
    (``pltpu.roll(..., stride=K, stride_axis=0)``) so trailing router columns
    (which may contain stale/NaN bits) never enter the diagonal or wrap across
    lanes, replacing ``K`` serialized ``vset.pattern.permute + vperm.lane`` XLU ops
    with one strided ``vrot.lane``.

    Args:
        wsel_ref: VMEM f32 ref ``[R, LANE]`` holding router top-k weights in columns ``0:K``.
        r_base: First global row index ``me * Rc + g_row0`` owned by this device for the group.
        c: Active MKConfig.
        n_rows: Number of rows in this group (``2, 4, 6, 8``).
        fold_2x: When True (BF16 collective only), fold ``n_rows == 4`` or ``n_rows == 2``
            to fill all 8 sublanes (``n_k == 64``).
    """
    He = c.expert_hidden
    K = c.top_k
    f32 = jnp.float32
    bf16 = jnp.bfloat16
    if n_rows == 8 and c.rows_per_dev % 8 == 0:
        w_v = wsel_ref[pl.ds(pl.multiple_of(r_base, 8), 8), :]  # [8, LANE] f32
    elif n_rows == 4 and c.rows_per_dev % 4 == 0:
        # r_base is 4-aligned (e.g. me * 4, me * 8 + {0, 4}, or me * 12 + 8): load
        # the enclosing 8-row tile and roll rows 4..7 down to 0..3 when (r_base & 4) != 0.
        w0 = pl.multiple_of(jnp.bitwise_and(r_base, -8), 8)
        w_blk = wsel_ref[pl.ds(w0, 8), :]
        w_v = jnp.where(
            jnp.bitwise_and(r_base, 4) != 0,
            pltpu.roll(w_blk, 4, axis=0),
            w_blk,
        )
    elif (
        n_rows == 6
        or (n_rows == 8 and c.rows_per_dev % 8 != 0)
        or (n_rows == 4 and c.rows_per_dev % 4 != 0)
    ):
        # r_base can straddle 8-row boundaries (me * 6, me * 10, or me * 12): load an
        # aligned 16-row window [w0, w0 + 16) containing [r_base, r_base + n_rows).
        # Since w_off = r_base - w0 is even in {0, 2, 4, 6, 10}, three static rolls
        # align w_off to 0.
        w0 = pl.multiple_of(jnp.minimum((r_base // 8) * 8, c.rows - 16), 8)
        w_off = r_base - w0
        w16 = wsel_ref[pl.ds(w0, 16), :]
        w16 = jnp.where(jnp.bitwise_and(w_off, 8) != 0, pltpu.roll(w16, 8, axis=0), w16)
        w16 = jnp.where(
            jnp.bitwise_and(w_off, 4) != 0, pltpu.roll(w16, 12, axis=0), w16
        )
        w16 = jnp.where(
            jnp.bitwise_and(w_off, 2) != 0, pltpu.roll(w16, 14, axis=0), w16
        )
        w_v = w16[:8, :]
    elif n_rows == 2:
        # r_base = me * 6 + 4 is even in {4, 10, 16, 22, 28, 34, 40, 46}, so
        # [r_base, r_base + 2) lies strictly inside one 8-row VMEM tile.
        w0 = pl.multiple_of(jnp.bitwise_and(r_base, -8), 8)
        w_off = r_base - w0
        w_blk = wsel_ref[pl.ds(w0, 8), :]
        w_blk = jnp.where(
            jnp.bitwise_and(w_off, 4) != 0, pltpu.roll(w_blk, 4, axis=0), w_blk
        )
        w_v = jnp.where(
            jnp.bitwise_and(w_off, 2) != 0, pltpu.roll(w_blk, 6, axis=0), w_blk
        )
    else:
        raise ValueError(
            f"Unsupported n_rows={n_rows} for MXU combine (expected 2, 4, 6, 8)"
        )

    use_int8 = bool(coll_fp8_mode(c) >= 1)
    dense_fold2 = (not use_int8) and n_rows == 2 and fold_2x and K == 8 and He == 4096
    dense_fold4 = (
        (not use_int8)
        and n_rows == 4
        and (fold_2x or tiled_u_fold4(c))
        and K == 8
        and He == 4096
    )
    if dense_fold2 or dense_fold4:
        r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
        if dense_fold2:
            w4 = jnp.where(r8 < 2, w_v, pltpu.roll(w_v, 2, axis=0))
            w_src = jnp.where(r8 < 4, w4, pltpu.roll(w4, 4, axis=0))
            n_k = 4 * (n_rows * K)  # 64
        else:
            w_src = jnp.where(r8 < 4, w_v, pltpu.roll(w_v, 4, axis=0))
            n_k = 2 * (n_rows * K)  # 64
    else:
        w_src = w_v
        n_k = n_rows * K  # 16, 32, 48, or 64

    if K * 8 <= LANE:
        lane = jax.lax.broadcasted_iota(jnp.int32, w_src.shape, 1)
        w_m = jnp.where(lane < K, w_src, f32(0.0))
        w_diag = pltpu.roll(w_m, 0, 1, stride=K, stride_axis=0)[:, :n_k]
    else:
        r_i = jax.lax.broadcasted_iota(jnp.int32, (8, n_k), 0)
        c_i = jax.lax.broadcasted_iota(jnp.int32, (8, n_k), 1)
        w_diag = jnp.zeros((8, n_k), f32)
        for kk in range(K):
            wk = w_src[:, kk : kk + 1]
            w_diag = jnp.where(c_i == (r_i * K + kk), wk, w_diag)
    w_hi = w_diag.astype(bf16)
    w_lo = (w_diag - w_hi.astype(f32)).astype(bf16)
    return jnp.concatenate([w_hi, w_lo], axis=0)  # [16, n_k] bf16


def _mxu_combine_group8_pack_u(
    stage_ref,
    wsel_ref,
    r_base,
    u_send_ref,
    u_row0,
    c: MKConfig,
    *,
    n_rows: int = 8,
    fold_2x: bool = False,
    w_mat=None,
):
    """Reduce ``n_rows`` staged ``yn [n_rows*K, He]`` rows via 2-term bf16 MXU dot and pack ``u_send``.

    Supports both scaled-INT8 (``coll_fp8_mode(c) >= 1``) and bit-exact BF16
    (``coll_fp8_mode(c) == 0``, i.e. ``bf16_collectives=True``) collective packing across
    ``n_rows in (2, 4, 6, 8)``. Only rows ``[0, n_rows * K)`` of ``stage_ref`` are read so
    unwritten trailing rows of aliased ``S["w2"][0]`` (which may contain stale FP4 bits
    that bitcast to NaN) are never multiplied by zero.

    Args:
        stage_ref: VMEM f32 ref ``[>= n_rows * K, He]`` holding post-expert RMSNorm outputs.
        wsel_ref: VMEM f32 ref ``[R, LANE]`` holding router top-k weights in columns ``0:K``.
        r_base: First global row index ``me * Rc + g_row0`` owned by this device for the group.
        u_send_ref: VMEM u32 ref receiving the packed combine output.
        u_row0: Row offset inside ``u_send_ref`` (multiple of 8 when ``n_rows == 8``, else 0).
        c: Active MKConfig.
        n_rows: Number of rows in this group (``2`` for streamed ``Rc == 6`` second half,
            ``4`` for ``Rc == 4`` or streamed first/second half, ``6`` for ``Rc == 6``,
            or ``8`` for ``Rc % 8 == 0``).
        fold_2x: When True (BF16 collective only), fold ``n_rows == 4`` into dense
            ``[8, 1024]`` u32 or ``n_rows == 2`` into dense ``[8, 512]`` u32 for 2-half
            streamed ``combine -> u_ag``.
        w_mat: Optional precomputed ``[16, n_k] bf16`` weight matrix from
            ``_build_combine_w_mat`` (used to hide XLU roll latency inside preceding
            row-unpack loops).
    """
    He = c.expert_hidden
    K = c.top_k
    f32 = jnp.float32
    bf16 = jnp.bfloat16
    use_int8 = bool(coll_fp8_mode(c) >= 1)
    dense_fold2 = (not use_int8) and n_rows == 2 and fold_2x and K == 8 and He == 4096
    dense_fold4 = (
        (not use_int8)
        and n_rows == 4
        and (fold_2x or tiled_u_fold4(c))
        and K == 8
        and He == 4096
    )
    if w_mat is None:
        w_mat = _build_combine_w_mat(
            wsel_ref, r_base, c, n_rows=n_rows, fold_2x=fold_2x
        )
    if dense_fold2 or dense_fold4:
        # Pack all 4 (n_rows==2) or 2 (n_rows==4) output column slices of each
        # He/2 half into a single full-8-row [16, 64] @ [64, 512|1024] MXU dot.
        # Eliminates 75%/50% dead MXU sublanes, halves/quarters MXU + pack ops,
        # and lands directly in the dense [8, 512] / [8, 1024] fold_2x layout.
        n_blk, blk_w = (4, He // 8) if dense_fold2 else (2, He // 4)
        n_k_sub = n_rows * K

        def _half_dot(col_start: int):
            yn_h = jnp.concatenate(
                [
                    stage_ref[pl.ds(0, n_k_sub), pl.ds(col_start + b * blk_w, blk_w)]
                    for b in range(n_blk)
                ],
                axis=0,
            ).astype(bf16)
            out_h = jax.lax.dot_general(
                w_mat,
                yn_h,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            return out_h[:8, :] + out_h[8:, :]

        u_lo = _half_dot(0)
        u_hi = _half_dot(He // 2)
        u_send_ref[...] = _pack_bf16_pair(u_lo, u_hi)
        return

    n_k = n_rows * K  # 16, 32, 48, or 64 (always a multiple of 16)
    q_cols = He // 4
    quarters = []
    u_amax = None
    for q_idx in range(4):
        yn_q = stage_ref[pl.ds(0, n_k), pl.ds(q_idx * q_cols, q_cols)].astype(bf16)
        out_q = jax.lax.dot_general(
            w_mat,
            yn_q,
            (((1,), (0,)), ((), ())),
            preferred_element_type=f32,
        )  # [16, He // 4] f32
        u_q = out_q[:8, :] + out_q[8:, :]  # [8, He // 4] f32
        quarters.append(u_q)
        if use_int8:
            qa = _lane_amax_tree(u_q)
            u_amax = qa if u_amax is None else jnp.maximum(u_amax, qa)
    if use_int8:
        packed = _pack_int8_scaled_tiles(quarters, u_amax)
        if n_rows == 8:
            u_send_ref[pl.ds(pl.multiple_of(u_row0, 8), 8), :] = packed
        else:
            u_send_ref[...] = packed[:n_rows, :]
    else:
        # Match _pack_bf16x2 layout: cols [0:2048] = [q0, q1] in low 16 bits,
        # cols [2048:4096] = [q2, q3] in high 16 bits.
        p0 = _pack_bf16_pair(quarters[0], quarters[2])
        p1 = _pack_bf16_pair(quarters[1], quarters[3])
        if n_rows == 2 and fold_2x:
            u_send_ref[...] = _fold_u2_to_8x512(p0, p1)
        elif n_rows == 4 and (fold_2x or tiled_u_fold4(c)):
            u_send_ref[...] = _fold_u4_to_8x1024(p0, p1)
        elif n_rows == 6 and tiled_u_fold6(c):
            u_send_ref[...] = jnp.concatenate(
                [_fold_u6_to_8x768(p0), _fold_u6_to_8x768(p1)], axis=-1
            )
        elif n_rows == 8:
            u_send_ref[pl.ds(pl.multiple_of(u_row0, 8), 8), :] = jnp.concatenate(
                [p0, p1], axis=-1
            )
        else:
            u_send_ref[...] = jnp.concatenate([p0, p1], axis=-1)[:n_rows, :]


def _fill_fold_lhs(lhs_ref, h_ref, fold_v_ref, R: int, H: int, Hl: int = 1024):
    """Fill bf16 ``lhs = (h_stream * fold_v[1]).astype(bf16)`` at VLOAD floor.

    Supports both 2D ``[R, H]`` / 3D ``[tp, R, Hl]`` ``lhs_ref`` and legacy
    ``[>=2, H]`` or packed ``[tp * 2 * (Hl // LANE), LANE]`` ``fold_v_ref``.
    Iterates column strips outer and 16-row blocks inner so each ``fold_v``
    strip is loaded and sublane-broadcast once.
    """
    lhs_3d = lhs_ref.ndim == 3
    fv_packed = fold_v_ref.shape[1] == LANE
    n_t = Hl // LANE

    def _fv1_row(d):
        if fv_packed:
            t8 = fold_v_ref[pl.ds(d * (2 * n_t) + n_t, n_t), :]
            return jnp.concatenate([t8[ti : ti + 1, :] for ti in range(n_t)], axis=1)
        return fold_v_ref[1:2, pl.ds(d * Hl, Hl)]

    if lhs_3d:
        for d in range(H // Hl):
            cs = pl.ds(d * Hl, Hl)
            fv_d = _fv1_row(d)
            fv8 = jnp.broadcast_to(fv_d, (8, Hl))

            def _row_pair_3d(t, carry_, d=d, cs=cs, fv8=fv8):
                r0 = pl.multiple_of(t * 16, 16)
                r1 = pl.multiple_of(r0 + 8, 8)
                h0 = h_ref[pl.ds(r0, 8), cs] * fv8
                h1 = h_ref[pl.ds(r1, 8), cs] * fv8
                lhs_ref[d, pl.ds(r0, 16)] = jnp.concatenate([h0, h1], axis=0).astype(
                    jnp.bfloat16
                )
                return carry_

            jax.lax.fori_loop(0, R // 16, _row_pair_3d, 0)
        return
    strip = 2048
    for c0 in range(0, H, strip):
        cs = pl.ds(c0, strip)
        if fv_packed:
            d0 = c0 // Hl
            fv_strip = jnp.concatenate(
                [_fv1_row(d) for d in range(d0, d0 + strip // Hl)],
                axis=1,
            )
        else:
            fv_strip = fold_v_ref[1:2, cs]
        fv8 = jnp.broadcast_to(fv_strip, (8, strip))

        def _row_pair(t, carry_, cs=cs, fv8=fv8):
            r0 = pl.multiple_of(t * 16, 16)
            r1 = pl.multiple_of(r0 + 8, 8)
            h0 = h_ref[pl.ds(r0, 8), cs] * fv8
            h1 = h_ref[pl.ds(r1, 8), cs] * fv8
            lhs_ref[pl.ds(r0, 16), cs] = jnp.concatenate([h0, h1], axis=0).astype(
                jnp.bfloat16
            )
            return carry_

        jax.lax.fori_loop(0, R // 16, _row_pair, 0)


def _finish_combine_row(
    ysum_tiles,
    is_live,
    smr,
    pw_row: int,
    wk_r,
    u_send_ref,
    r,
    c: MKConfig,
    *,
    stage_u_ref=None,
    stage_amax_slot0: int = 4,
):
    """Apply post-expert RMSNorm, weighted top-k combine, and u_send pack on tiled ``ysum_tiles``.

    When ``stage_u_ref`` is provided (f32 ``[>= 8, 8, He]``), stages the unquantized f32 row
    ``u`` into ``stage_u_ref[r, 0:1]`` and its per-lane ``amax`` into
    ``stage_u_ref[stage_amax_slot0 + r, 0:1, :LANE]`` (sublane-0 aligned for dynamic ``r``)
    so the caller can run one batched multi-row ``_pack_int8_scaled_tiles`` pass across all
    ``Rc`` rows instead of ``Rc`` single-row packs.
    """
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
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1:
        u_tiles = []
        u_amax = None
        for t in range(n_tiles):
            yn = (ysc_tiles[t] * nrm).astype(jnp.bfloat16).astype(jnp.float32)
            ut = jnp.sum(yn * wk_r, axis=0, keepdims=True)
            u_tiles.append(ut)
            ua = jnp.abs(ut)
            u_amax = ua if u_amax is None else jnp.maximum(u_amax, ua)
        if stage_u_ref is not None:
            for t in range(n_tiles):
                stage_u_ref[r, pl.ds(0, 1), pl.ds(t * LANE, LANE)] = u_tiles[t]
            stage_u_ref[stage_amax_slot0 + r, pl.ds(0, 1), pl.ds(0, LANE)] = u_amax
            return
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
        u_pack.append(_pack_bf16_pair(u_lo, u_hi))
    packed = jnp.concatenate(u_pack, axis=-1)
    if u_send_ref is None:
        return packed
    u_send_ref[pl.ds(r, 1), :] = packed


def untiled_u_fold(c: MKConfig) -> int:
    """Column chunks folded into the 8 VMEM sublanes for untiled ``u_send`` / ``pad_u``.

    On TPU (8x128 native VMEM tiling), an ``(Rc, He // 2)`` u32 buffer with ``Rc < 8``
    is padded to ``(8, He // 2)``, shipping ``8 // Rc``x empty padding sublanes over ICI.
    Folding ``8 // Rc`` chunks of width ``(He // 2) // (8 // Rc)`` into the 8 sublanes
    makes every remote DMA a dense 8-sublane tile with zero padding bloat.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    rc = c.rows_per_dev
    uw = c.expert_hidden // 2
    if c.row_tile == 0 and rc < 8 and 8 % rc == 0:
        f = 8 // rc
        if uw % (f * LANE) == 0:
            return f
    return 1


def untiled_few_fold(n_rows: int, half_w: int) -> tuple[int, int]:
    """``(fold, folded_width)`` packing ``(n_rows, half_w)`` u32 into 8 VMEM sublanes.

    Returns ``(1, half_w)`` when ``n_rows >= 8`` or ``half_w`` cannot split evenly into
    ``LANE``-aligned chunks.

    Args:
        n_rows: Number of live rows in the few-row collective buffer (e.g. ``few_rows(c)``).
        half_w: Width of the bf16x2-packed u32 row in uint32 words.
    """
    if n_rows < 8 and 8 % n_rows == 0 and half_w % LANE == 0:
        f = min(8 // n_rows, half_w // LANE)
        while f > 1 and half_w % (f * LANE) != 0:
            f -= 1
        if f > 1:
            return f, half_w // f
    return 1, half_w


def untiled_y_chip_perm(c: MKConfig) -> bool:
    """Whether untiled TP=8 interleaves logical row blocks across the 4 TPU7x chips.

    Assigning logical row blocks ``0..3`` to even cores ``(0, 2, 4, 6)`` (one per chip)
    and blocks ``4..7`` to odd cores ``(1, 3, 5, 7)`` ensures that for partial batches
    (e.g. ``q4-b1``, ``q6-b1``, ``q7-b1``), every chip owns a live row block: even cores
    process their local rows last and odd cores process their on-chip D2D partner last
    (~0.88 us), hiding all cross-chip ICI ``y_rs`` sends behind the expert loop.
    Only enabled when ``1 < n_req * rows_per_req < rows`` so full buckets keep the
    identity mapping with zero index arithmetic.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    max_live = c.n_req * c.rows_per_req
    return bool(
        c.row_tile == 0
        and c.tp == 8
        and c.coll_order == "xor"
        and 1 < max_live < c.rows
    )


def tiled_y_chip_perm(c: MKConfig) -> bool:
    """Whether row-tiled TP=8 interleaves logical Y row blocks across the 4 TPU7x chips.

    Mirrors ``untiled_y_chip_perm`` when logical row block 6 (which maps to chip 3's
    even core under identity ownership) is empty or partial
    (``rows_per_req < max_live < (tp - 1) * rows_per_dev``). Placing logical blocks
    ``0..3`` on even cores ``(0, 2, 4, 6)`` and ``4..7`` on odd cores ``(1, 3, 5, 7)``
    gives every chip a full live block on its even core, so dead/partial odd cores end
    their expert loop on an on-chip D2D partner send instead of exposing a 1-hop ICI
    ``y_rs`` transfer at the tail of MoE (e.g. ``bs=9`` at ``R=48`` where both cores
    of chip 3 were previously dead).

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    max_live = c.n_req * c.rows_per_req
    return bool(
        c.row_tile > 0
        and c.tp == 8
        and c.coll_order == "xor"
        and not c.tiled_pair_y
        and c.tiled_vmem_pads
        and c.tiled_vmem_y >= 2
        and c.rows < 256
        and c.rows_per_req < max_live < (c.tp - 1) * c.rows_per_dev
    )


def y_rank_of_block(b, chip_perm: bool):
    """Map logical row block ``b`` (0..7) to owning TP rank (0..7).

    Args:
        b: Logical row block index (Python int or int32 JAX array).
        chip_perm: Whether chip-interleaved block permutation is active.
    """
    if not chip_perm:
        return b
    if isinstance(b, int):
        return ((b & 3) << 1) | (b >> 2)
    return jnp.bitwise_or(
        jax.lax.shift_left(jnp.bitwise_and(b, 3), 1),
        jax.lax.shift_right_logical(b, 2),
    )


def y_block_of_rank(m, chip_perm: bool):
    """Inverse of ``y_rank_of_block``: owning TP rank ``m`` (0..7) -> logical row block.

    Args:
        m: Owning TP rank index (Python int or int32 JAX array).
        chip_perm: Whether chip-interleaved block permutation is active.
    """
    if not chip_perm:
        return m
    if isinstance(m, int):
        return ((m & 1) << 2) | (m >> 1)
    return jnp.bitwise_or(
        jax.lax.shift_left(jnp.bitwise_and(m, 1), 2),
        jax.lax.shift_right_logical(m, 1),
    )


def _pack_y(x, c: MKConfig, amax=None):
    if c.y_quant:
        return _pack_int8_scaled(x, amax=amax)
    return _pack_bf16x2(
        x if x.dtype in (jnp.float32, jnp.bfloat16) else x.astype(jnp.float32)
    )


def _unpack_y(w, c: MKConfig):
    return _unpack_int8_scaled(w) if c.y_quant else _unpack_bf16x2(w)


def coll_fp8_mode(c: MKConfig) -> int:
    """Use BF16 for residual and unpool exchanges, or scaled INT8 for all pads."""
    return 0 if c.bf16_collectives else 2


def hl_compact_tail_height(c: MKConfig) -> int:
    """Number of VMEM rows reserved for the byte-packed e8m0 scale tail.

    Each ``(8, 256)`` u32 tail band encodes up to 64 rows (two ``(8, 128)``
    words x 4 bytes/word x 8 sublanes). Steps with ``R <= 64`` need 8 rows;
    steps with ``64 < R <= 128`` need 16 rows (two bands).

    Args:
        c: Static MKConfig for the compiled step.
    """
    return 8 if c.rows <= 64 else 16


def hl_compact_e8m0(c: MKConfig, for_rs: bool = False) -> bool:
    """Whether ``hidden_local`` collectives use compact per-lane e8m0+INT8 aliased in ``w13``.

    Active on row-tiled TP=8 QBLOCK steps (``R <= 128``, 6-slot expert ring
    ``expert_depth + 1 >= 6``, ``kv_slots <= 4``):
    - When ``hl_compact_pad_rows(c) <= 128`` (all ``R <= 112`` including
      ``R = 32..96``), ``w13[4:6]`` reshaped to ``(8, 128, 1024)`` u32 holds
      every compact ``(pad_rows, 256)`` u32 residual pad at zero extra VMEM.
    - When ``hl_compact_pad_rows(c) > 128`` (``R = 128``, ``pad_rows = 144``),
      requires ``c.kv_ring_fp8`` (attention uses ``S["kv_chunk"]`` instead of
      ``S["w13"]``) so ``w13[2:6]`` reshaped to ``(8, 256, 1024)`` u32 holds
      every compact pad with intact 1024-col Mosaic tile strides and zero extra
      VMEM.

    Halves ``o_rs``/``o_ag``/``f_ag`` wire bytes vs BF16 while leaving ``pad_u``
    untouched so BF16 ``pad_u`` layouts stay active.

    Args:
        c: Static MKConfig for the compiled step.
        for_rs: Unused; kept for signature parity with ``hl_words``.
    """
    del for_rs
    if not c.compact_hl_e8m0:
        return False
    kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
    return bool(
        c.row_tile > 0
        and c.tiled_vmem_pads
        and c.vmem_trim
        and c.tile_loops
        and not c.pipe_ag
        and not c.dense_skip
        and c.expert_depth + 1 >= 6
        and kv_slots <= 4
        and c.rows <= 128
        and (hl_compact_pad_rows(c) <= 128 or c.kv_ring_fp8)
        and c.rows % 16 == 0
        and c.tp == 8
        and c.hidden_local == 1024
        and c.expert_hidden // FP4_PACK == 512
        and 2 * c.inter_local == c.hidden_local
    )


def hl_compact_tail_row(c: MKConfig) -> int:
    """Starting row of the byte-packed e8m0 scale tail (8 rows for R<=64, 16 for R>64).

    When row trimming is active (``coll_row_limit < rows`` on VMEM pads without
    ``pipe_ag`` or EP ``dense_skip``), placing the ``hl_compact_tail_height(c)``-row
    tail right after the 8-row-aligned live prefix ``ceil8(coll_row_limit)`` shrinks
    ``o_rs``, ``o_ag``, and ``f_ag`` remote transfers from ``R + tail_h`` down to
    ``tail_row + tail_h`` rows (e.g. ``56 -> 48`` at ``bs=9,10`` and ``72 -> 64`` at
    ``bs=13,14``). Scale bytes for dead rows ``>= tail_row`` are forced to
    ``0x00`` (exact ``+0.0``) by the sender so un-transferred payload rows
    ``[tail_row, R)`` always unpack to finite ``+0.0``.

    Args:
        c: Static MKConfig for the compiled step.
    """
    if (
        c.row_tile
        and c.tiled_vmem_pads
        and not c.pipe_ag
        and not c.dense_skip
        and c.coll_row_limit < c.rows
    ):
        return min(c.rows, -(-c.coll_row_limit // 8) * 8)
    return c.rows


def hl_compact_pad_rows(c: MKConfig) -> int:
    """Total VMEM rows allocated for a compact e8m0 collective pad.

    At least ``c.rows`` so full-``R`` readers (``qkvg_fold``,
    ``pool_router_fold``, ``_fold_h_stream_single_pass``) can read ``[0, R)``
    payload rows on 16-row-aligned bf16 tiles without masked stores, and at
    least ``tail_row + hl_compact_tail_height(c)`` to hold the 8-row (``R <= 64``)
    or 16-row (``64 < R <= 128``) scale tail.

    Args:
        c: Static MKConfig for the compiled step.
    """
    return max(c.rows, hl_compact_tail_row(c) + hl_compact_tail_height(c))


def hl_words(c: MKConfig, for_rs: bool = False) -> int:
    """u32 words per row of o_send / f_send / pad_o_ag / pad_f (and pad_o_rs when for_rs)."""
    if hl_compact_e8m0(c, for_rs=for_rs):
        return c.hidden_local // 4
    m = coll_fp8_mode(c)
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return c.hidden_local // 4 + LANE
    return c.hidden_local // 2


def _tiled_u_bf16_mxu_eligible(c: MKConfig) -> bool:
    """Common eligibility gate for BF16 MXU-combine tiled ``pad_u`` layouts.

    Gated on ``coll_fp8_mode(c) == 0`` and ``u_words(c) == c.expert_hidden // 2``
    so scaled-INT8/FP8 ``u_ag`` paths keep their native layouts, and requires the
    MXU combine conditions so writer and reader layouts always match.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(
        getattr(c, "row_tile", 0) > 0
        and getattr(c, "tiled_vmem_pads", False)
        and getattr(c, "tiled_vmem_y", 0) >= 2
        and getattr(c, "combine_loop", False)
        and getattr(c, "tp", 0) == 8
        and getattr(c, "pair_ag", 0) >= 1
        and not getattr(c, "pipe_ag", False)
        and getattr(c, "top_k", 0) == 8
        and getattr(c, "expert_hidden", 0) == 4096
        and getattr(c, "inter_local", 0) // FP4_PACK >= 8 * getattr(c, "top_k", 0)
        and coll_fp8_mode(c) == 0
        and u_words(c) == c.expert_hidden // 2
    )


def tiled_u_fold4(c: MKConfig) -> bool:
    """Whether row-tiled ``Rc == 4`` BF16 ``u_ag`` folds ``[4, 2048]`` into ``[8, 1024]``.

    On TPU7x VMEM, ``(4, 2048)`` u32 pads its sublane axis to 8, wasting 50% of
    ``pad_u`` VMEM (256 KiB across 8 ranks) and 50% of ``u_ag`` ICI bandwidth
    (64 KiB vs 32 KiB per rank). Stacking the two 1024-column halves of the 4 live
    rows into sublanes ``0:4`` and ``4:8`` yields a dense 8x128-aligned
    ``(8, 1024)`` u32 wire layout with zero extra VALU ops.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(_tiled_u_bf16_mxu_eligible(c) and getattr(c, "rows_per_dev", 0) == 4)


def tiled_u_fold6(c: MKConfig) -> bool:
    """Whether row-tiled ``Rc == 6`` BF16 ``u_ag`` folds ``[6, 2048]`` into ``[8, 1536]``.

    On TPU7x VMEM, ``(6, 2048)`` u32 pads its sublane axis to 8, wasting 25% of
    ``pad_u`` VMEM (128 KiB across 8 ranks) and 25% of ``u_ag`` ICI bandwidth
    (64 KiB vs 48 KiB per rank), giving an exact 8-sublane-aligned ``(8, 1536)``
    u32 wire layout.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(_tiled_u_bf16_mxu_eligible(c) and getattr(c, "rows_per_dev", 0) == 6)


def tiled_u_stream_halves(c: MKConfig) -> bool:
    """Whether row-tiled ``Rc in (4, 6, 8, 10, 12)`` BF16 ``u_ag`` streams combine in 2 halves.

    Splits ``Rc`` owned rows into two non-overlapping column halves of ``pad_u[me]``
    with an exact 8-sublane-aligned ``(8, (u_w * Rc) // 8)`` u32 wire layout:
    - ``Rc == 4``: two 2-row halves folded into ``[8, 512]`` u32 (16 KiB + 16 KiB,
      cols ``0:512`` and ``512:1024``).
    - ``Rc == 6``: 4-row Half 0 folded into ``[8, 1024]`` u32 (32 KiB, cols ``0:1024``)
      and 2-row Half 1 folded into ``[8, 512]`` u32 (16 KiB, cols ``1024:1536``).
    - ``Rc == 8``: two 4-row halves folded into ``[8, 1024]`` u32 (32 KiB + 32 KiB,
      cols ``0:1024`` and ``1024:2048``).
    - ``Rc == 10``: 8-row Half 0 unfolded ``[8, 2048]`` u32 (64 KiB, cols ``0:2048``)
      and 2-row Half 1 folded into ``[8, 512]`` u32 (16 KiB, cols ``2048:2560``),
      saving 384 KiB of VMEM vs sublane-padded ``(10 -> 16, 2048)``.
    - ``Rc == 12``: 8-row Half 0 unfolded ``[8, 2048]`` u32 (64 KiB, cols ``0:2048``)
      and 4-row Half 1 folded into ``[8, 1024]`` u32 (32 KiB, cols ``2048:3072``),
      saving 256 KiB of VMEM vs sublane-padded ``(12 -> 16, 2048)``.

    Launching Half 0's remote ``u_ag`` DMAs immediately after finishing Half 0 overlaps
    Half-0 ICI flight with Half-1 combine and overlaps Half-0 D2D relays with Half-1 ICI
    flight.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    return bool(
        _tiled_u_bf16_mxu_eligible(c)
        and getattr(c, "rows_per_dev", 0) in (4, 6, 8, 10, 12)
    )


def tiled_y_stripe_rows(c: MKConfig) -> int:
    """Row stripe height for stripe-pipelined ``y_rs -> combine`` (0 = monolithic).

    Returns a positive divisor of ``rows_per_dev`` in two regimes:
    - Large buckets (``Rc >= 32``, divisible by 8): 2-row (72 KiB) stripes at
      ``Rc == 32`` scaling to 4 / 8 rows on larger ``Rc`` so ``y_rs`` overlaps
      ``combine`` once ICI payload exceeds 1.15 MiB/peer.
    - Partial ``u_stream_h`` buckets with at least one dead rank (``Rc in (6, 8)``
      and ``n_req * rows_per_req <= (tp - 1) * Rc``, i.e. ``bs = 9, 10, 13, 14``
      at ``q = 4``): 2-row (128 KiB) stripes so a dead rank's final remote group
      (``g_ = 6``, its on-chip D2D partner) delivers stripe 0 in ~0.30 us instead
      of stalling partner ``combine`` (and all 7 peers in ``u_ag``) behind a
      monolithic 384-512 KiB D2D transfer.

    Args:
        c: MKConfig for the compiled decode/verify step.
    """
    vy = getattr(c, "tiled_vmem_y", 0)
    Rc = getattr(c, "rows_per_dev", 0)
    if not (
        vy >= 2
        and not getattr(c, "tiled_pair_y", 0)
        and getattr(c, "combine_loop", False)
        and getattr(c, "tp", 0) == 8
    ):
        return 0
    if Rc >= 32 and Rc % 8 == 0:
        return 2 if Rc <= 32 else (4 if Rc <= 64 else 8)
    max_live = c.n_req * c.rows_per_req
    if tiled_u_stream_halves(c) and Rc in (6, 8) and max_live <= (c.tp - 1) * Rc:
        return 2
    return 0


def _fold_u4_to_8x1024(p0, p1):
    """Fold live rows ``0..3`` of ``p0, p1 [8, 1024]`` u32 into dense ``[8, 1024]`` u32.

    Args:
        p0: ``[8, 1024]`` uint32 VREG holding columns ``0:1024`` (live in rows ``0..3``).
        p1: ``[8, 1024]`` uint32 VREG holding columns ``1024:2048`` (live in rows ``0..3``).
    """
    return jnp.concatenate([p0[:4, :], p1[:4, :]], axis=0)


def _fold_u2_to_8x512(p0, p1):
    """Fold live rows ``0..1`` of ``p0, p1 [8, 1024]`` u32 into dense ``[8, 512]`` u32.

    Args:
        p0: ``[8, 1024]`` uint32 VREG holding columns ``0:1024`` (live in rows ``0..1``).
        p1: ``[8, 1024]`` uint32 VREG holding columns ``1024:2048`` (live in rows ``0..1``).
    """
    return jnp.concatenate(
        [
            p0[:2, 0:512],
            p0[:2, 512:1024],
            p1[:2, 0:512],
            p1[:2, 512:1024],
        ],
        axis=0,
    )


def _unfold_u4_pair_col(h0, h1, col0: int):
    """Combine two folded ``[8, 1024]`` 4-row halves into one 8-row ``[8, 1024]`` tile.

    Args:
        h0: First ``[8, 1024]`` u32 block (sublanes ``0:4`` = ``col0=0``, ``4:8`` = ``col0=1024``).
        h1: Second ``[8, 1024]`` u32 block with the same layout.
        col0: Column-half selector (``0`` or ``1024``).
    """
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
    if col0 == 0:
        return jnp.where(r8 < 4, h0, pltpu.roll(h1, 4, axis=0))
    return jnp.where(r8 < 4, pltpu.roll(h0, 4, axis=0), h1)


def _unfold_u4_stream_col(h0_list, h1_list, col0: int):
    """Unfold 8 ranks of 2-half streamed ``Rc == 4`` ``pad_u`` -> ``[32, 1024]`` u32.

    Pairs adjacent ranks ``(2*p, 2*p+1)`` into 8-row VREGs using pure 8-sublane rolls
    and selects (zero sublane-padded 2-row slices).

    Args:
        h0_list: Sequence of 8 ``[8, 512]`` u32 Half-0 buffers (rows ``0..1`` per rank).
        h1_list: Sequence of 8 ``[8, 512]`` u32 Half-1 buffers (rows ``2..3`` per rank).
        col0: Column-half selector (``0`` or ``1024``).
    """
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
    pairs = []
    for p in range(len(h0_list) // 2):
        a0, a1 = h0_list[2 * p], h1_list[2 * p]
        b0, b1 = h0_list[2 * p + 1], h1_list[2 * p + 1]
        if col0 == 0:
            l_a = jnp.where(r8 < 2, a0, pltpu.roll(a1, 2, axis=0))
            l_b = jnp.where(
                r8 < 6, pltpu.roll(b0, 4, axis=0), pltpu.roll(b1, 6, axis=0)
            )
            r_a = jnp.where(r8 < 2, pltpu.roll(a0, 6, axis=0), a1)
            r_b = jnp.where(
                r8 < 6, pltpu.roll(b0, 2, axis=0), pltpu.roll(b1, 4, axis=0)
            )
        else:
            l_a = jnp.where(
                r8 < 2, pltpu.roll(a0, 4, axis=0), pltpu.roll(a1, 6, axis=0)
            )
            l_b = jnp.where(r8 < 6, b0, pltpu.roll(b1, 2, axis=0))
            r_a = jnp.where(
                r8 < 2, pltpu.roll(a0, 2, axis=0), pltpu.roll(a1, 4, axis=0)
            )
            r_b = jnp.where(r8 < 6, pltpu.roll(b0, 6, axis=0), b1)
        left = jnp.where(r8 < 4, l_a, l_b)
        right = jnp.where(r8 < 4, r_a, r_b)
        pairs.append(jnp.concatenate([left, right], axis=1))
    return jnp.concatenate(pairs, axis=0)


def _unfold_u6_stream_col(h0_list, h1_list, col0: int):
    """Unfold 8 ranks of 2-half streamed ``Rc == 6`` ``pad_u`` -> ``[48, 1024]`` u32.

    Args:
        h0_list: Sequence of 8 ``[8, 1024]`` u32 Half-0 buffers (rows ``0..3`` per rank).
        h1_list: Sequence of 8 ``[8, 512]`` u32 Half-1 buffers (rows ``4..5`` per rank).
        col0: Column-half selector (``0`` or ``1024``).
    """
    parts = []
    for h0, h1 in zip(h0_list, h1_list):
        if col0 == 0:
            parts.append(h0[0:4, :])
            parts.append(jnp.concatenate([h1[0:2, :], h1[2:4, :]], axis=1))
        else:
            parts.append(h0[4:8, :])
            parts.append(jnp.concatenate([h1[4:6, :], h1[6:8, :]], axis=1))
    return jnp.concatenate(parts, axis=0)


def _unfold_u10_stream_col(h0_list, h1_list, col0: int):
    """Unfold ``4*g`` ranks of 2-half streamed ``Rc == 10`` ``pad_u`` -> ``[10*len, 1024]`` u32.

    Groups 4 consecutive ranks (40 rows = 5 exact 8-sublane VREGs) using pure
    8-sublane rolls and selects with zero sublane-padded 2-row slices.

    Args:
        h0_list: Sequence of ``4*g`` ``[8, 1024]`` u32 Half-0 tiles at column ``col0``
            (rows ``0..7`` per rank).
        h1_list: Sequence of ``4*g`` ``[8, 512]`` u32 Half-1 buffers (rows ``8..9`` per
            rank folded by ``_fold_u2_to_8x512``).
        col0: Column-half selector (``0`` or ``1024``).
    """
    assert len(h0_list) == len(h1_list) and len(h0_list) % 4 == 0
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)

    def _tail2(h1):
        # Place rows 8..9 at col0 into sublanes 0..1 of an [8, 1024] u32 VREG.
        if col0 == 0:
            left = h1
            right = pltpu.roll(h1, 6, axis=0)
        else:
            left = pltpu.roll(h1, 4, axis=0)
            right = pltpu.roll(h1, 2, axis=0)
        return jnp.concatenate([left, right], axis=1)

    blocks = []
    for g in range(len(h0_list) // 4):
        a0, b0, c0, d0 = h0_list[4 * g : 4 * g + 4]
        ta, tb, tc, td = (_tail2(h1_list[4 * g + i]) for i in range(4))
        b0_r2 = pltpu.roll(b0, 2, axis=0)
        c0_r4 = pltpu.roll(c0, 4, axis=0)
        d0_r6 = pltpu.roll(d0, 6, axis=0)
        # V0: a[0..7]
        blocks.append(a0)
        # V1: a[8..9], b[0..5]
        blocks.append(jnp.where(r8 < 2, ta, b0_r2))
        # V2: b[6..7], b[8..9], c[0..3]
        blocks.append(
            jnp.where(
                r8 < 2, b0_r2, jnp.where(r8 < 4, pltpu.roll(tb, 2, axis=0), c0_r4)
            )
        )
        # V3: c[4..7], c[8..9], d[0..1]
        blocks.append(
            jnp.where(
                r8 < 4, c0_r4, jnp.where(r8 < 6, pltpu.roll(tc, 4, axis=0), d0_r6)
            )
        )
        # V4: d[2..7], d[8..9]
        blocks.append(jnp.where(r8 < 6, d0_r6, pltpu.roll(td, 6, axis=0)))
    return jnp.concatenate(blocks, axis=0)


def _unfold_u12_stream_col(h0_list, h1_list, col0: int):
    """Unfold ``2*p`` ranks of 2-half streamed ``Rc == 12`` ``pad_u`` -> ``[12*len, 1024]`` u32.

    Pairs adjacent ranks (24 rows = 3 exact 8-sublane VREGs) using pure 8-sublane
    rolls and selects with zero sublane-padded 4-row slices.

    Args:
        h0_list: Sequence of ``2*p`` ``[8, 1024]`` u32 Half-0 tiles at column ``col0``
            (rows ``0..7`` per rank).
        h1_list: Sequence of ``2*p`` ``[8, 1024]`` u32 Half-1 buffers (rows ``8..11`` per
            rank folded by ``_fold_u4_to_8x1024``).
        col0: Column-half selector (``0`` or ``1024``).
    """
    assert len(h0_list) == len(h1_list) and len(h0_list) % 2 == 0
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
    blocks = []
    for p in range(len(h0_list) // 2):
        a0, b0 = h0_list[2 * p], h0_list[2 * p + 1]
        a1, b1 = h1_list[2 * p], h1_list[2 * p + 1]
        b0_r4 = pltpu.roll(b0, 4, axis=0)
        # V0: a[0..7]
        blocks.append(a0)
        if col0 == 0:
            # V1: a[8..11], b[0..3]; V2: b[4..7], b[8..11]
            blocks.append(jnp.where(r8 < 4, a1, b0_r4))
            blocks.append(jnp.where(r8 < 4, b0_r4, pltpu.roll(b1, 4, axis=0)))
        else:
            blocks.append(jnp.where(r8 < 4, pltpu.roll(a1, 4, axis=0), b0_r4))
            blocks.append(jnp.where(r8 < 4, b0_r4, b1))
    return jnp.concatenate(blocks, axis=0)


def _fold_u6_to_8x768(p):
    """Fold live rows ``0..5`` of ``p [8, 1024]`` u32 into packed ``[8, 768]`` u32.

    Keeps rows ``0..5`` of columns ``0..768`` in place and places the three 2-row
    strips of columns ``768..1024`` (rows ``0:2``, ``2:4``, ``4:6``) into sublanes
    ``6:8`` of the three 256-column strips.

    Args:
        p: ``[8, 1024]`` uint32 VREG with live packed bf16x2 words in rows ``0..5``.
    """
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
    tail = p[:, 768:1024]
    s0 = jnp.where(r8 < 6, p[:, 0:256], pltpu.roll(tail, 6, axis=0))
    s1 = jnp.where(r8 < 6, p[:, 256:512], pltpu.roll(tail, 4, axis=0))
    s2 = jnp.where(r8 < 6, p[:, 512:768], pltpu.roll(tail, 2, axis=0))
    return jnp.concatenate([s0, s1, s2], axis=1)


def _unfold_u6_from_8x768_ranks(fs):
    """Inverse of ``_fold_u6_to_8x768`` across 8 TP ranks -> ``[48, 1024]`` u32.

    Args:
        fs: Sequence of 8 ``[8, 768]`` uint32 arrays in logical row-block order.
    """
    left = jnp.concatenate([f[:6, :] for f in fs], axis=0)
    right = jnp.concatenate(
        [s for f in fs for s in (f[6:8, 0:256], f[6:8, 256:512], f[6:8, 512:768])],
        axis=0,
    )
    return jnp.concatenate([left, right], axis=1)


def u_words(c: MKConfig) -> int:
    """u32 words per row of u_send / pad_u."""
    m = coll_fp8_mode(c)
    if c.row_tile and c.tiled_vmem_pads and m >= 1:
        return c.expert_hidden // 4 + LANE
    return c.expert_hidden // 2


def _pack_hl(x, c: MKConfig, for_rs: bool = False):
    m = coll_fp8_mode(c)
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return _pack_int8_scaled(x)
    return _pack_bf16x2(x)


def _unpack_hl(w, c: MKConfig, for_rs: bool = False):
    m = coll_fp8_mode(c)
    if c.row_tile and c.tiled_vmem_pads and ((m >= 2) if for_rs else (m >= 1)):
        return _unpack_int8_scaled(w)
    return _unpack_bf16x2(w)


def _for_hl_write_blocks(n_rows: int, fn):
    """Run ``fn(r0, m)`` over ``[0, n_rows)`` in 32-row blocks plus an 8/16/24-row tail.

    Matches the 32-row-per-u32-word packing of the compact e8m0 tail so each
    ``(8, 128)`` tail word is written once without read-modify-write.

    Args:
        n_rows: Number of 8-row-aligned live payload rows to pack (e.g. ``32..128``).
        fn: Callback ``(r0, m)`` packing ``m`` rows starting at ``r0``.
    """
    n_32 = n_rows // 32
    rem = n_rows - n_32 * 32
    if n_32 >= 2:
        jax.lax.fori_loop(
            0, n_32, lambda b, cr: (fn(pl.multiple_of(b * 32, 32), 32), cr)[1], 0
        )
        if rem > 0:
            fn(n_32 * 32, rem)
        return
    for r0 in range(0, n_rows, 32):
        fn(r0, min(32, n_rows - r0))


def _pack_hl_ref_strips(
    dst_ref,
    make_x_strip,
    r0,
    m: int,
    c: MKConfig,
    *,
    for_rs: bool = False,
    n_live=None,
    hw_pack: bool = True,
):
    """Stream 16-row (plus 8-row tail) strips from ``make_x_strip(rs)`` into compact e8m0 ``dst_ref``.

    Keeps peak VRF low (zero spills) while writing each ``(8, 128)`` byte-packed
    e8m0 tail word once per 32-row (or 8/16/24-row tail) block. Dead rows
    ``>= n_live`` are zeroed before ``amax`` and have their e8m0 scale byte
    forced to ``0x00`` (exact ``+0.0``) so trimmed dead rows always unpack finite.

    Args:
        dst_ref: Destination 2D VMEM ref ``(pad_rows, 256)`` u32.
        make_x_strip: Callback ``rs -> [s, Hl]`` float32/bfloat16 activation strip.
        r0: Starting row offset (multiple of 32).
        m: Block row count in ``(8, 16, 24, 32)``.
        c: Static MKConfig for the compiled step.
        for_rs: Unused; kept for parity with ``_pack_hl``.
        n_live: Optional dynamic/static live row count; rows ``>= n_live`` are zeroed.
        hw_pack: Use native ``pltpu.pack_elementwise`` (set ``False`` on CPU tests).
    """
    del for_rs
    assert m in (8, 16, 24, 32), f"unsupported compact e8m0 block rows: {m}"
    tail_row = hl_compact_tail_row(c)
    n = c.hidden_local // 4
    e_slices = []
    for sr in range(0, m, 16):
        s = min(16, m - sr)
        rs_s = pl.ds(r0 + sr if isinstance(r0, int) else pl.multiple_of(r0 + sr, s), s)
        xs = make_x_strip(rs_s)
        x32 = xs if xs.dtype == jnp.float32 else xs.astype(jnp.float32)
        row_ok = None
        if n_live is not None:
            row_ok = (r0 + sr + jax.lax.broadcasted_iota(jnp.int32, (s, 1), 0)) < n_live
            x32 = jnp.where(row_ok, x32, jnp.float32(0.0))
        amax = _lane_amax_tree(x32)
        e8, inv = _e8m0_quant_params(amax)
        if row_ok is not None:
            e8 = jnp.where(row_ok, e8, jnp.int32(0))
        for c0 in range(0, n, LANE):
            qs = []
            for b in range(4):
                xb = x32[:, b * n + c0 : b * n + c0 + LANE]
                qs.append(jnp.clip(jnp.rint(xb * inv), -127.0, 127.0).astype(jnp.int32))
            dst_ref[rs_s, pl.ds(c0, LANE)] = _pack_i8x4(
                qs[0], qs[1], qs[2], qs[3], hw_pack=hw_pack
            )
        e_slices.append(e8[0:8])
        if s == 16:
            e_slices.append(e8[8:16])
    if len(e_slices) < 4:
        z8 = jnp.zeros((8, LANE), jnp.int32)
        while len(e_slices) < 4:
            e_slices.append(z8)
    if isinstance(r0, int):
        tail_r = tail_row + (r0 // 64) * 8
        tail_col = ((r0 // 32) % 2) * LANE
    else:
        tail_r = (
            tail_row
            if c.rows <= 64
            else pl.multiple_of(tail_row + jax.lax.shift_right_logical(r0, 6) * 8, 8)
        )
        tail_col = (
            0
            if c.rows <= 32
            else pl.multiple_of(
                jnp.bitwise_and(jax.lax.shift_right_logical(r0, 5), 1) * LANE, LANE
            )
        )
    dst_ref[pl.ds(tail_r, 8), pl.ds(tail_col, LANE)] = _pack_u8x4(
        e_slices[0], e_slices[1], e_slices[2], e_slices[3], hw_pack=hw_pack
    )
    n_words_written = -(-tail_row // 32)
    n_words_needed = -(-c.rows // 32)
    if n_words_written < n_words_needed:
        # Upper tail words encode trimmed dead rows [tail_row, R); zero them
        # explicitly when live rows end in an earlier 32-row word so stale bits
        # in aliased w13 always unpack to exact +0.0.
        def _zero_upper_words():
            z_u32 = jnp.zeros((8, LANE), jnp.uint32)
            for w_idx in range(n_words_written, n_words_needed):
                dst_ref[
                    pl.ds(tail_row + (w_idx // 2) * 8, 8),
                    pl.ds((w_idx % 2) * LANE, LANE),
                ] = z_u32

        if isinstance(r0, int):
            if r0 == 0:
                _zero_upper_words()
        else:
            pl.when(r0 == 0)(_zero_upper_words)


def _read_e8m0_scale(src_ref, rs, c: MKConfig):
    """Read decoded f32 per-lane e8m0 scales ``[M, LANE]`` from ``src_ref``'s 8/16-row tail."""
    R = c.rows
    tail_row = hl_compact_tail_row(c)
    if rs is None or rs.size == R:
        r0, m = 0, R
    else:
        r0, m = rs.start, rs.size
    if isinstance(r0, int):
        assert r0 % 8 == 0 and m > 0 and m % 8 == 0, (
            f"unsupported compact e8m0 static slice: ({r0}, {m})"
        )
        parts = []
        w_cache = {}
        for g in range(r0 // 8, (r0 + m) // 8):
            w_idx = g // 4
            if w_idx not in w_cache:
                w_cache[w_idx] = src_ref[
                    pl.ds(tail_row + (w_idx // 2) * 8, 8),
                    pl.ds((w_idx % 2) * LANE, LANE),
                ]
            parts.append(_e8m0_byte_to_f32(w_cache[w_idx], g % 4))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
    tail_r = (
        tail_row
        if R <= 64
        else pl.multiple_of(tail_row + jax.lax.shift_right_logical(r0, 6) * 8, 8)
    )
    if m == 64:
        w0 = src_ref[pl.ds(tail_r, 8), pl.ds(0, LANE)]
        w1 = src_ref[pl.ds(tail_r, 8), pl.ds(LANE, LANE)]
        return jnp.concatenate(
            [_e8m0_byte_to_f32(w0, b) for b in range(4)]
            + [_e8m0_byte_to_f32(w1, b) for b in range(4)],
            axis=0,
        )
    col_off = (
        0
        if R <= 32
        else pl.multiple_of(
            jnp.bitwise_and(jax.lax.shift_right_logical(r0, 5), 1) * LANE, LANE
        )
    )
    w = src_ref[pl.ds(tail_r, 8), pl.ds(col_off, LANE)]
    if m == 32:
        return jnp.concatenate([_e8m0_byte_to_f32(w, b) for b in range(4)], axis=0)
    if m == 16:
        hi = jnp.bitwise_and(r0, 16) != 0
        w_lo = jnp.where(hi, w >> jnp.uint32(16), w)
        return jnp.concatenate(
            [_e8m0_byte_to_f32(w_lo, 0), _e8m0_byte_to_f32(w_lo, 1)], axis=0
        )
    if m == 8:
        sh = jnp.bitwise_and(r0, 24).astype(jnp.uint32)
        return _e8m0_byte_to_f32(w >> sh, 0)
    raise ValueError(f"unsupported dynamic compact e8m0 slice size: {m}")


def _unpack_hl_ref(src_ref, rs, c: MKConfig, *, for_rs: bool = False):
    """Unpack slice ``rs`` (or all ``R`` rows if ``None``) from 2D VMEM ref ``src_ref`` -> ``[M, Hl]`` f32."""
    if not hl_compact_e8m0(c, for_rs=for_rs):
        w = src_ref[...] if rs is None else src_ref[rs]
        return _unpack_hl(w, c, for_rs=for_rs)
    r_sl = pl.ds(0, c.rows) if rs is None else rs
    sc_tile = _read_e8m0_scale(src_ref, rs, c)
    n = c.hidden_local // 4
    q_tiles = n // LANE
    tiles = [None] * (c.hidden_local // LANE)
    for ti in range(q_tiles):
        wd = jax.lax.bitcast_convert_type(
            src_ref[r_sl, pl.ds(ti * LANE, LANE)], jnp.int32
        )
        for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
            qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(jnp.float32)
            tiles[b * q_tiles + ti] = qb * sc_tile
    return jnp.concatenate(tiles, axis=-1)


def _fold_h_stream_single_pass(
    pad_ref,
    h_ref,
    rs,
    s_scale,
    smr_ref,
    alpha_row: int,
    beta_row: int,
    post_w_row: int | None,
    c: MKConfig,
):
    """Single-pass tile-streamed residual fold: unpack ``pad_ref[:, rs]``, update ``h_ref[rs]``, return ``r_inv``.

    Unrolls across TP shards with static column offsets for full VLD/VALU/VST pipelining,
    pre-multiplies ``sc * s_scale`` once per shard, and broadcasts 1-row ``smr`` vectors to
    ``(8, LANE)`` once per 128-lane tile so ``RT = 16`` halves share one ``vld ss:$0``.
    """
    RT = rs.size
    Hl = c.hidden_local
    H = c.hidden
    f32 = jnp.float32
    bf16 = jnp.bfloat16
    use_compact = hl_compact_e8m0(c, for_rs=False)
    use_int8 = use_compact or bool(
        c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1
    )
    ss0 = jnp.zeros((RT, LANE), f32)
    ss1 = jnp.zeros((RT, LANE), f32)
    for d in range(c.tp):
        d_col0 = d * Hl
        if use_int8:
            n = Hl // 4
            q_tiles = n // LANE
            if use_compact:
                sc_s = _read_e8m0_scale(pad_ref.at[d], rs, c) * s_scale
            else:
                sc_s = (
                    jax.lax.bitcast_convert_type(pad_ref[d, rs, pl.ds(n, LANE)], f32)
                    * s_scale
                )
            for ti in range(q_tiles):
                wd = jax.lax.bitcast_convert_type(
                    pad_ref[d, rs, pl.ds(ti * LANE, LANE)], jnp.int32
                )
                for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
                    c_sl = pl.ds(d_col0 + (b * q_tiles + ti) * LANE, LANE)
                    qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(f32)
                    y_s = qb * sc_s
                    if post_w_row is not None:
                        y_s = y_s * smr_ref[post_w_row : post_w_row + 1, c_sl]
                    al_t = smr_ref[alpha_row : alpha_row + 1, c_sl]
                    be_t = smr_ref[beta_row : beta_row + 1, c_sl]
                    s_t = al_t * h_ref[rs, c_sl] + be_t * y_s.astype(bf16).astype(f32)
                    h_ref[rs, c_sl] = s_t
                    sq = s_t * s_t
                    if b & 1:
                        ss1 = ss1 + sq
                    else:
                        ss0 = ss0 + sq
        else:
            half = Hl // 2
            h_tiles = half // LANE
            for ti in range(h_tiles):
                wd = pad_ref[d, rs, pl.ds(ti * LANE, LANE)]
                lo = jax.lax.bitcast_convert_type(wd << 16, f32)
                hi = jax.lax.bitcast_convert_type(wd & jnp.uint32(0xFFFF0000), f32)
                for half_idx, y_t in ((0, lo), (1, hi)):
                    c_sl = pl.ds(d_col0 + (half_idx * h_tiles + ti) * LANE, LANE)
                    if RT == 16:
                        if post_w_row is not None:
                            pw_8 = jnp.broadcast_to(
                                smr_ref[post_w_row : post_w_row + 1, c_sl], (8, LANE)
                            )
                            y0 = (y_t[:8, :] * pw_8) * s_scale[:8, :]
                            y1 = (y_t[8:, :] * pw_8) * s_scale[8:, :]
                            y_bf = (
                                jnp.concatenate([y0, y1], axis=0)
                                .astype(bf16)
                                .astype(f32)
                            )
                        else:
                            y_bf = (y_t * s_scale).astype(bf16).astype(f32)
                        al_8 = jnp.broadcast_to(
                            smr_ref[alpha_row : alpha_row + 1, c_sl], (8, LANE)
                        )
                        be_8 = jnp.broadcast_to(
                            smr_ref[beta_row : beta_row + 1, c_sl], (8, LANE)
                        )
                        h_t = h_ref[rs, c_sl]
                        s0 = al_8 * h_t[:8, :] + be_8 * y_bf[:8, :]
                        s1 = al_8 * h_t[8:, :] + be_8 * y_bf[8:, :]
                        s_t = jnp.concatenate([s0, s1], axis=0)
                    else:
                        if post_w_row is not None:
                            y_t = y_t * smr_ref[post_w_row : post_w_row + 1, c_sl]
                        al_t = smr_ref[alpha_row : alpha_row + 1, c_sl]
                        be_t = smr_ref[beta_row : beta_row + 1, c_sl]
                        s_t = al_t * h_ref[rs, c_sl] + be_t * (y_t * s_scale).astype(
                            bf16
                        ).astype(f32)
                    h_ref[rs, c_sl] = s_t
                    sq = s_t * s_t
                    if half_idx:
                        ss1 = ss1 + sq
                    else:
                        ss0 = ss0 + sq
    return jax.lax.rsqrt(
        jnp.sum(ss0 + ss1, axis=1, keepdims=True) * jnp.float32(1.0 / H) + c.rms_eps
    )


def _pack_u(x, c: MKConfig):
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1:
        return _pack_int8_scaled(x)
    return _pack_bf16x2(x)


def _unpack_u(w, c: MKConfig):
    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1:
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

    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1:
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

    if c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1:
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
