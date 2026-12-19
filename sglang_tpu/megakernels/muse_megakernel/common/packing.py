# SPDX-License-Identifier: Apache-2.0
"""bf16 / fp8 / int8 row packing into u32 words and per-row fp8 scaling."""

import os

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


def _bf16_bits(x):
    """f32 -> its round-to-nearest-even bf16 bit pattern in the low 16 bits of a u32."""
    b = jax.lax.bitcast_convert_type(x, jnp.uint32)
    return (b + jnp.uint32(0x7FFF) + ((b >> 16) & jnp.uint32(1))) >> 16


def _pack_bf16x2(x):
    """f32 ``[..., 2n]`` -> u32 ``[..., n]``: bf16 of the first half low, of the second half high.

    Halves a collective payload without a 16-row bf16 tile on 8-row buffers.
    """
    n = x.shape[-1] // 2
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


def _pack_int8_scaled(x):
    """f32/bf16 [..., 4n] -> u32 [..., n + LANE]: 4 signed int8s per u32 + per-lane (block-32) f32 scales."""
    n = x.shape[-1] // 4
    quarters = [x[..., b * n : (b + 1) * n] for b in range(4)]
    return _pack_int8_scaled_tiles(quarters, _lane_amax_tree(x))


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


def _pack_y(x, c: MKConfig):
    if c.y_quant:
        return _pack_int8_scaled(x)
    return _pack_bf16x2(x if x.dtype == jnp.float32 else x.astype(jnp.float32))


def _unpack_y(w, c: MKConfig):
    return _unpack_int8_scaled(w) if c.y_quant else _unpack_bf16x2(w)


def coll_fp8_mode() -> int:
    return int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_COLL_FP8", "0"))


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
