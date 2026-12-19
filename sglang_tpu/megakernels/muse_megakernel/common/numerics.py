# SPDX-License-Identifier: Apache-2.0
"""Row norms, rope and router top-k shared by the megakernel programs."""

import os

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


# ----------------------------------------------------------------------------- small helpers
def _add_lane_sq(acc, x):
    """Accumulate sum of squares of ``x`` (width a multiple of ``LANE``) into ``acc`` ``[rows, LANE]``.

    Uses a balanced pairwise tree across lane tiles so the reduction chain is
    ``log2(width / LANE)`` deep instead of linear.
    """
    sq = x * x
    n = sq.shape[1] // LANE
    parts = [sq[:, kk * LANE : (kk + 1) * LANE] for kk in range(n)]
    while len(parts) > 1:
        nxt = [parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)]
        if len(parts) % 2:
            nxt.append(parts[-1])
        parts = nxt
    return acc + parts[0]


def _rms(x, eps, w=None):
    x32 = x.astype(jnp.float32)
    y = x32 * jax.lax.rsqrt(jnp.mean(jnp.square(x32), axis=-1, keepdims=True) + eps)
    return y if w is None else y * w


def _heads_rms(x, n_heads, d, eps, gain=1.0):
    parts = [_rms(x[:, h * d : (h + 1) * d], eps) * gain for h in range(n_heads)]
    return parts[0] if n_heads == 1 else jnp.concatenate(parts, axis=1)


def heads_rms_xla(x, n_heads, d, eps, gain=1.0):
    """_heads_rms for XLA programs: one rms over [rows, heads, d] instead of a slice, rms and
    concat per head (the per-head form suits Mosaic, where a 3-D reshape costs a relayout)."""
    y = _rms(x.reshape(x.shape[0], n_heads, d), eps) * gain
    return y.reshape(x.shape[0], n_heads * d)


def _rope_roll(x, n_heads, d, cos_x, sin_x):
    """Interleaved rotary with lane-expanded tables: the pair partner is one lane roll away."""
    w = n_heads * d
    xv = x.astype(jnp.float32)
    c = jnp.concatenate([cos_x] * n_heads, axis=1) if n_heads > 1 else cos_x
    s = jnp.concatenate([sin_x] * n_heads, axis=1) if n_heads > 1 else sin_x
    lane = jax.lax.broadcasted_iota(jnp.int32, xv.shape, 1)
    even = (lane % 2) == 0
    partner = jnp.where(
        even, pltpu.roll(xv, shift=w - 1, axis=1), pltpu.roll(xv, shift=1, axis=1)
    )
    return xv * c + jnp.where(even, -1.0, 1.0) * partner * s


def _topk_by_rank(scores, k, n_live, rank_ref):
    """Top-k by rank: ``rank[r, e]`` = number of experts beating ``e`` (higher score, ties to

    the lower id), so pick ``j`` is the expert of rank ``j`` -- the same picks as
    ``k`` argmax
    rounds, from one ``[E, E]`` comparison per live row instead of a dependent
    chain. Rows past
    ``n_live`` keep stale ranks.
    """
    R, E = scores.shape
    s_t = scores.T  # [E, R]: e' on sublanes
    lower = jax.lax.broadcasted_iota(jnp.int32, (E, E), 0) < jax.lax.broadcasted_iota(
        jnp.int32, (E, E), 1
    )
    for r in range(R):

        @pl.when(r < n_live)
        def _(r=r):
            col, row = s_t[:, r : r + 1], scores[r : r + 1, :]
            beats = (col > row) | ((col == row) & lower)
            rank_ref[r : r + 1, :] = jnp.sum(
                beats.astype(jnp.int32), axis=0, keepdims=True
            )

    rank = rank_ref[...]
    idx = jax.lax.broadcasted_iota(jnp.int32, (R, E), 1)
    picks = [rank == j for j in range(k)]
    return [jnp.sum(jnp.where(p, idx, 0), axis=1, keepdims=True) for p in picks], picks


def _topk_iter(scores, k):
    """Top-k as k rounds of a row max and its lowest index: the picks of _topk_by_rank (higher

    score first, ties to the lower id), a cost flat in the rows where the ranks
    pay one [E, E]
    comparison per row (faster from 16 rows, slower at 8).
    """
    R, E = scores.shape
    idx = jax.lax.broadcasted_iota(jnp.int32, (R, E), 1)
    ids, picks = [], []
    for _ in range(k):
        m = jnp.max(scores, axis=1, keepdims=True)
        sel = jnp.min(jnp.where(scores == m, idx, E), axis=1, keepdims=True)
        pick = idx == sel
        ids.append(sel)
        picks.append(pick)
        scores = jnp.where(pick, -jnp.inf, scores)
    return ids, picks


def _rope_swap_sublanes(y_t):
    """Swap adjacent sublane pairs (0<->1, 2<->3, ..., 6<->7) within each 8-row vreg.

    Every interleaved RoPE pair lies within a single 8-sublane vreg, so per-vreg
    ``take_along_axis(..., axis=0)`` lowers to a single ``vperm.slane`` instead of
    two cross-vreg ``pltpu.roll`` + ``vsel`` chains.
    """
    n_rows, n_cols = y_t.shape
    assert n_rows % 8 == 0
    perm8 = jax.lax.broadcasted_iota(jnp.int32, (8, n_cols), 0) ^ 1
    if n_rows == 8:
        return jnp.take_along_axis(y_t, perm8, axis=0)
    return jnp.concatenate(
        [
            jnp.take_along_axis(y_t[i : i + 8], perm8, axis=0)
            for i in range(0, n_rows, 8)
        ],
        axis=0,
    )


def _gather_bias(bias, ids_t):
    """Gather ``bias[0, ids_t]`` for ``bias`` ``[1, E]`` (``E % LANE == 0``) and ``ids_t`` ``[k, LANE]``."""
    k_rows = ids_t.shape[0]
    E = bias.shape[1]
    k8 = -(-k_rows // 8) * 8
    ids_p = (
        ids_t
        if k8 == k_rows
        else jnp.concatenate([ids_t, jnp.zeros((k8 - k_rows, LANE), jnp.int32)], axis=0)
    )
    lo = jnp.bitwise_and(ids_p, LANE - 1)
    b0 = jnp.broadcast_to(bias[:, :LANE], (k8, LANE))
    res = jnp.take_along_axis(b0, lo, axis=1)
    for blk in range(1, E // LANE):
        bk = jnp.broadcast_to(bias[:, blk * LANE : (blk + 1) * LANE], (k8, LANE))
        res = jnp.where(
            (ids_p >= blk * LANE) & (ids_p < (blk + 1) * LANE),
            jnp.take_along_axis(bk, lo, axis=1),
            res,
        )
    return res[:k_rows]


def _topk_xpose(sc, bias, k, router_eps, route_scale, loop_rounds: bool = False):
    """Transposed batched top-k for up to LANE rows (zero cross-lane XLU reductions).

    ``sc`` is ``[br, E]`` f32 (``1 <= br <= LANE``, ``E % LANE == 0``), ``bias`` is
    ``[1, E]`` f32. Transposes ``sc + bias`` to ``[E, LANE]`` once so all ``k`` max /
    tie-break rounds reduce vertically along sublanes with only ``s_t`` (32 vregs)
    live, recovers ``wsel = m - bias[ids]`` via lane gathers on 1 vreg, then
    transposes ``[2*k, LANE]`` back in a single 128x128 XLU op.
    """
    br, E = sc.shape
    assert 1 <= br <= LANE and E % LANE == 0
    fast = int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_TOPK", "1")) >= 1
    if fast and 2 * k <= LANE:
        s_pad = sc + bias
        if br < LANE:
            s_pad = jnp.concatenate(
                [s_pad, jnp.zeros((LANE - br, E), jnp.float32)], axis=0
            )
        s_t = jnp.transpose(s_pad)  # [E, LANE]: only 32 vregs live across k rounds
        idx_t = jax.lax.broadcasted_iota(jnp.int32, (E, LANE), 0)

        def _topk_round(r_i, carry):
            s_cur, ids_acc, m_acc = carry
            m = jnp.max(s_cur, axis=0, keepdims=True)
            sel = jnp.min(jnp.where(s_cur == m, idx_t, E), axis=0, keepdims=True)
            rmask = jax.lax.broadcasted_iota(jnp.int32, (k, LANE), 0) == r_i
            ids_acc = jnp.where(rmask, jnp.broadcast_to(sel, (k, LANE)), ids_acc)
            m_acc = jnp.where(rmask, jnp.broadcast_to(m, (k, LANE)), m_acc)
            s_next = jnp.where(idx_t == sel, -jnp.inf, s_cur)
            return s_next, ids_acc, m_acc

        if (
            loop_rounds
            and int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_TOPK_LOOP", "1")) >= 1
        ):
            _, ids_t, m_t = jax.lax.fori_loop(
                0,
                k,
                _topk_round,
                (
                    s_t,
                    jnp.zeros((k, LANE), jnp.int32),
                    jnp.zeros((k, LANE), jnp.float32),
                ),
            )
        else:
            ids_rows = []
            m_rows = []
            for _ in range(k):
                m = jnp.max(s_t, axis=0, keepdims=True)
                sel = jnp.min(jnp.where(s_t == m, idx_t, E), axis=0, keepdims=True)
                ids_rows.append(sel)
                m_rows.append(m)
                s_t = jnp.where(idx_t == sel, -jnp.inf, s_t)
            ids_t = jnp.concatenate(ids_rows, axis=0)  # [k, LANE]
            m_t = jnp.concatenate(m_rows, axis=0)  # [k, LANE]
        wsel_t = m_t - _gather_bias(bias, ids_t)
        wsel_t = (
            wsel_t / (jnp.sum(wsel_t, axis=0, keepdims=True) + router_eps) * route_scale
        )
        # Pack ids (rows 0..k-1) and bitcast wsel (rows k..2k-1) into ONE 128x128 transpose.
        wsel_i32 = jax.lax.bitcast_convert_type(wsel_t, jnp.int32)
        packed_t = jnp.concatenate(
            [
                ids_t,
                wsel_i32,
                jnp.zeros((LANE - 2 * k, LANE), jnp.int32),
            ],
            axis=0,
        )
        both_full = jnp.transpose(packed_t)  # [LANE, LANE] int32
        ids_full = both_full[:br]
        # Roll left by k so wsel lands in columns 0..k-1 of the [br, LANE] tile.
        wsel_full = jax.lax.bitcast_convert_type(
            pltpu.roll(both_full[:br], LANE - k, axis=1), jnp.float32
        )
        return ids_full, wsel_full
    sc_pad = (
        sc
        if br == LANE
        else jnp.concatenate([sc, jnp.zeros((LANE - br, E), jnp.float32)], axis=0)
    )
    s_t = jnp.transpose(sc_pad + bias)  # [E, LANE]
    idx_t = jax.lax.broadcasted_iota(jnp.int32, (E, LANE), 0)
    ids_rows = []
    for _ in range(k):
        m = jnp.max(s_t, axis=0, keepdims=True)
        sel = jnp.min(jnp.where(s_t == m, idx_t, E), axis=0, keepdims=True)
        ids_rows.append(sel)
        s_t = jnp.where(idx_t == sel, -jnp.inf, s_t)
    sc_t = jnp.transpose(sc_pad)  # [E, LANE]
    wsel_rows = [
        jnp.sum(jnp.where(idx_t == sel, sc_t, 0.0), axis=0, keepdims=True)
        for sel in ids_rows
    ]
    wsel_t = jnp.concatenate(wsel_rows, axis=0)  # [k, LANE]
    wsel_t = (
        wsel_t / (jnp.sum(wsel_t, axis=0, keepdims=True) + router_eps) * route_scale
    )
    ids_full = jnp.transpose(
        jnp.concatenate(
            [
                jnp.concatenate(ids_rows, axis=0),
                jnp.zeros((LANE - k, LANE), jnp.int32),
            ],
            axis=0,
        )
    )  # [LANE, LANE] int32
    wsel_full = jnp.transpose(
        jnp.concatenate([wsel_t, jnp.zeros((LANE - k, LANE), jnp.float32)], axis=0)
    )  # [LANE, LANE] f32
    return ids_full[:br], wsel_full[:br]
