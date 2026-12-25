# SPDX-License-Identifier: Apache-2.0
"""Row-tiled routing and attention of the decode megakernel (MKConfig.row_tile)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    LANE,
    SMALL,
)
from sglang_tpu.megakernels.muse_megakernel.common.hooks import (
    EPOProjStep,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _add_lane_sq,
    _gather_bias,
    _heads_rms,
    _rope_roll,
    _rope_swap_sublanes,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _fill_fold_lhs,
    _fold_h_stream_single_pass,
    _for_hl_write_blocks,
    _pack_bf16x2,
    _pack_hl,
    _pack_hl_ref_strips,
    _unpack_bf16x2,
    _unpack_hl,
    _unpack_hl_ref,
    coll_fp8_mode,
    hl_compact_e8m0,
    hl_compact_tail_height,
    hl_compact_tail_row,
    hl_words,
    tiled_y_chip_perm,
    y_rank_of_block,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    PAIR_WO_SEQ,
    _fold_g,
    split_rows8,
    split_rows16,
    tail_p8_enabled,
    tail_p16_enabled,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    _TS_LOCAL,
)
from sglang_tpu.megakernels.muse_megakernel.common.trace import (
    _scope,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp.ctx import KernelCtx


def route_tiled(
    k: KernelCtx,
    *,
    on_uniq_ready=None,
    async_dma=False,
):
    """_route_table from ids_v row tile by row tile: per-expert counts and keys, then

    each pair's slot in perm from a running per-expert count; temporaries stay
    [RT * top_k, n_experts] instead of [R * top_k, R * top_k].

    Args:
        k: Kernel build context with routing scratch buffers.
        on_uniq_ready: Optional callback ``(cp_early, nu_row)`` invoked before
            ``route_perm`` once rows ``0..7`` of ``route_v`` (containing sorted
            ``uniq[0..127]`` in row 0 and ``n_u`` in ``nu_row``) have started
            transferring into ``S["ids_s"]`` (SMEM). Lets the caller issue
            expert prologue DMAs ahead of ``route_perm``, ``pool_ag``, and
            ``ex_setup``.
        async_dma: When True, return the final ``route_v -> route_s`` async copy
            handle without waiting so the caller can overlap it with ``pool_ag``
            and ``ex_setup``.
    """
    K = k.K
    NBR = k.NBR
    NT = k.NT
    R = k.R
    RT = k.RT
    S = k.S
    bf16 = k.bf16
    c = k.c
    f32 = k.f32
    me = k.me
    n_live = k.n_live
    rows_of = k.rows_of
    stream_pair_y = k.stream_pair_y
    use_pair_y = k.use_pair_y
    y_block = k.y_block
    Ep, NB, Rc = c.n_experts_padded, NBR, c.rows_per_dev
    PT = RT * K
    big = float(c.tp + 1)
    i32 = jnp.int32
    # Direct-compare + _gather_bias + MXU perm scatter for R <= 64 (unrolled NT <= 4)
    # and R == 128 (2-stripe looped NT == 8, NB == 8): avoids [128, 256] onehot,
    # 11-dot-per-tile use_mxu_perm, horizontal axis=1 XLU reductions, and repeated
    # per-tile VMEM read-modify-writes on route_v.
    fast_perm_128 = bool(
        (PT == LANE)
        and (NT == 8)
        and (NB == 8)
        and (Ep % LANE == 0)
        and (R * K <= 16384)
        and (S["acc"].shape[0] >= 16)
        and (S["acc"].shape[1] >= Ep)
    )
    use_mxu_perm = (not fast_perm_128) and (NB >= 8) and (R * K <= 16384)
    fast_perm = bool(
        (not use_mxu_perm)
        and (not fast_perm_128)
        and (PT == LANE)
        and (NT <= 4)
        and (Ep % LANE == 0)
        and (R * K <= 16384)
        and (S["acc"].shape[0] >= 8)
        and (S["acc"].shape[1] >= Ep)
    )

    def tile_ids(t):
        ids = S["ids_v"][rows_of(t), pl.ds(0, K)]  # [RT, K]
        r = jax.lax.broadcasted_iota(i32, (RT, 1), 0) + t * RT
        return ids, r

    chip_perm = tiled_y_chip_perm(c)

    def key_of(r):
        if stream_pair_y:
            return (3 - jnp.bitwise_xor(r // (2 * Rc), me // 2)).astype(f32)
        if not y_block or use_pair_y:
            return jnp.zeros(r.shape, f32)
        return k.y_owner_key(y_rank_of_block(r // Rc, chip_perm)).astype(f32)

    R_ct = 64 if R % 64 == 0 else (48 if R == 48 else (32 if R % 32 == 0 else RT))

    def count_tile(t, carry):
        count, key = carry
        ids = S["ids_v"][pl.ds(pl.multiple_of(t * R_ct, R_ct), R_ct), pl.ds(0, K)]
        r = jax.lax.broadcasted_iota(i32, (R_ct, 1), 0) + t * R_ct
        live, kr = r < n_live, key_of(r)
        e_lane = jax.lax.broadcasted_iota(i32, (R_ct, Ep), 1)
        # Top-k selects K distinct experts per row, so per-slot hits are disjoint.
        hit_any = ids[:, 0:1] == e_lane
        for kk in range(1, K):
            hit_any = hit_any | (ids[:, kk : kk + 1] == e_lane)
        hit_any = hit_any & live
        count = count + jnp.sum(jnp.where(hit_any, 1.0, 0.0), axis=0, keepdims=True)
        key = jnp.minimum(
            key, jnp.min(jnp.where(hit_any, kr, big), axis=0, keepdims=True)
        )
        return count, key

    with _scope("route_count"):
        if fast_perm_128:
            e_lane_rt = jax.lax.broadcasted_iota(i32, (RT, Ep), 1)
            zeros_4_ep = jnp.zeros((4, Ep), f32)

            def _count_stripe_4(s, carry):
                count, key = carry
                stripe_cnts = []
                for u in range(4):
                    r0_t = pl.multiple_of((s * 4 + u) * RT, RT)
                    ids_t = S["ids_v"][pl.ds(r0_t, RT), pl.ds(0, K)]
                    r_t = jax.lax.broadcasted_iota(i32, (RT, 1), 0) + (s * 4 + u) * RT
                    live_t, kr_t = r_t < n_live, key_of(r_t)
                    hit_any = ids_t[:, 0:1] == e_lane_rt
                    for kk in range(1, K):
                        hit_any = hit_any | (ids_t[:, kk : kk + 1] == e_lane_rt)
                    hit_any = hit_any & live_t
                    cnt_t = jnp.sum(jnp.where(hit_any, 1.0, 0.0), axis=0, keepdims=True)
                    count = count + cnt_t
                    key = jnp.minimum(
                        key,
                        jnp.min(jnp.where(hit_any, kr_t, big), axis=0, keepdims=True),
                    )
                    stripe_cnts.append(cnt_t)
                # Stage 4 per-tile counts per stripe into 8-row-aligned dead S["acc"][8*s : 8*s+8].
                S["acc"][pl.ds(pl.multiple_of(s * 8, 8), 8), pl.ds(0, Ep)] = (
                    jnp.concatenate(stripe_cnts + [zeros_4_ep], axis=0)
                )
                return count, key

            count, key = jax.lax.fori_loop(
                0,
                2,
                _count_stripe_4,
                (jnp.zeros((1, Ep), f32), jnp.full((1, Ep), big, f32)),
            )
        elif fast_perm:
            count = jnp.zeros((1, Ep), f32)
            key = jnp.full((1, Ep), big, f32)
            e_lane_rt = jax.lax.broadcasted_iota(i32, (RT, Ep), 1)
            tile_cnts = []
            for t in range(NT):
                ids_t, r_t = tile_ids(t)
                live_t, kr_t = r_t < n_live, key_of(r_t)
                hit_any = ids_t[:, 0:1] == e_lane_rt
                for kk in range(1, K):
                    hit_any = hit_any | (ids_t[:, kk : kk + 1] == e_lane_rt)
                hit_any = hit_any & live_t
                cnt_t = jnp.sum(jnp.where(hit_any, 1.0, 0.0), axis=0, keepdims=True)
                count = count + cnt_t
                key = jnp.minimum(
                    key, jnp.min(jnp.where(hit_any, kr_t, big), axis=0, keepdims=True)
                )
                if t < NT - 1:
                    tile_cnts.append(cnt_t)
            if tile_cnts:
                # Stage per-tile counts [NT-1, Ep] into dead S["acc"] (0 VRF live across rank/scatter).
                S["acc"][0:8, pl.ds(0, Ep)] = jnp.concatenate(
                    tile_cnts + [jnp.zeros((8 - len(tile_cnts), Ep), f32)], axis=0
                )
        else:
            count, key = jax.lax.fori_loop(
                0,
                R // R_ct,
                count_tile,
                (jnp.zeros((1, Ep), f32), jnp.full((1, Ep), big, f32)),
            )
    present = count > 0
    split = c.split_rows
    split8 = split_rows8(c)
    split16 = split_rows16(c)
    subsort8 = tail_p8_enabled(c)
    # Software-pipelined ex_p16 (R >= 80) requires 9..16-row experts sorted strictly
    # before >16-row experts; at R == 64, body_post_p8 handles interleaved >8 experts
    # directly so keeping mult=3 preserves bit-exact R <= 64 routing and avoids
    # delaying >16 experts to the end of each owner group (+55..+118 us on bs=14..16).
    subsort16 = bool(tail_p16_enabled(c) and c.rows > 64)
    mult = (
        4
        if (split16 or subsort16)
        else (3 if (split8 or subsort8) else (2 if split else 1))
    )
    if split16 or subsort16:
        sub_hi8 = split8 or 8
        sub_hi16 = split16 or 16
        sub = jnp.where(
            count > sub_hi16,
            3.0,
            jnp.where(count > sub_hi8, 2.0, jnp.where(count > split, 1.0, 0.0)),
        )
        key = 4 * key + sub
    elif split8 or subsort8:
        sub_hi = split8 or 8
        sub = jnp.where(count > sub_hi, 2.0, jnp.where(count > split, 1.0, 0.0))
        key = 3 * key + sub
    elif split:
        key = 2 * key + jnp.where(count > split, 1.0, 0.0)
    e_row = jax.lax.broadcasted_iota(i32, (1, Ep), 1).astype(f32)
    cols = jnp.transpose(
        jnp.concatenate(
            [
                key,
                e_row,
                count,
                jnp.where(present, 1.0, 0.0),
                jnp.zeros((LANE - 4, Ep), f32),
            ],
            axis=0,
        )
    )  # [Ep, LANE]
    key_c, id_c, cnt_c, pres_c = (
        cols[:, 0:1],
        cols[:, 1:2],
        cols[:, 2:3],
        cols[:, 3:4],
    )
    rv = S["route_v"]
    rv[...] = jnp.zeros(rv.shape, i32)
    n_exp_blk = min(NB, Ep // LANE)
    # Exact bf16 MXU rank + scatter: bf16 represents every integer in [0, 256] bit-exactly
    # (and 7-bit split represents integers up to 16384 bit-exactly), replacing [256, 256]
    # and [256, 128] XLU reductions and VRF spills with [8, 128] @ [128, 128] MXU dots.
    # For R < 128, the chunked vertical-64 VALU path has lower latency than 8 MXU dots.
    use_mxu_route = (
        (R >= 128)
        and (R <= 256)
        and (Ep <= 256)
        and (Ep % LANE == 0)
        and (R * K <= 16384)
    )
    if use_mxu_route:
        # Pre-broadcast [Ep, 1] columns to [Ep, LANE] once so the 2x2 block loops reuse them
        # without re-issuing vperm.lane broadcasts on every chunk.
        key_c_w = jnp.broadcast_to(key_c, (Ep, LANE))
        id_c_w = jnp.broadcast_to(id_c, (Ep, LANE))
        pres_c_w = jnp.broadcast_to(pres_c > 0, (Ep, LANE))
        pos_parts, off_parts = [], []
        ones_1 = jnp.ones((1, LANE), bf16)
        zeros_6 = jnp.zeros((6, LANE), bf16)
        for i0 in range(0, Ep, LANE):
            key_i = key[:, i0 : i0 + LANE]
            erow_i = e_row[:, i0 : i0 + LANE]
            acc_i = None
            for j0 in range(0, Ep, LANE):
                kc_j = key_c_w[j0 : j0 + LANE]
                ic_j = id_c_w[j0 : j0 + LANE]
                pc_j = pres_c_w[j0 : j0 + LANE]
                ear_ji = jnp.where(
                    pc_j & ((kc_j < key_i) | ((kc_j == key_i) & (ic_j < erow_i))),
                    jnp.bfloat16(1.0),
                    jnp.bfloat16(0.0),
                )
                lhs_j = jnp.concatenate(
                    [ones_1, count[:, j0 : j0 + LANE].astype(bf16), zeros_6],
                    axis=0,
                )
                p_ji = jax.lax.dot_general(
                    lhs_j,
                    ear_ji,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=f32,
                )
                acc_i = p_ji if acc_i is None else (acc_i + p_ji)
            pos_parts.append(acc_i[0:1])
            off_parts.append(acc_i[1:2])
        pos_e = jnp.concatenate(pos_parts, axis=1)
        off_e = jnp.concatenate(off_parts, axis=1)
        pos_c = jnp.transpose(
            jnp.concatenate([pos_e, jnp.zeros((LANE - 1, Ep), f32)], axis=0)
        )[:, 0:1].astype(i32)
        pos_c_w = jnp.broadcast_to(pos_c, (Ep, LANE))
        off_i32 = off_e.astype(i32)
        vals_8 = jnp.concatenate(
            [
                e_row.astype(bf16),
                count.astype(bf16),
                jnp.bitwise_and(off_i32, 127).astype(bf16),
                jax.lax.shift_right_logical(off_i32, 7).astype(bf16),
                jnp.zeros((4, Ep), bf16),
            ],
            axis=0,
        )
        for b in range(n_exp_blk):
            u_lane = jax.lax.broadcasted_iota(i32, (LANE, LANE), 1) + b * LANE
            out_b = None
            for e0 in range(0, Ep, LANE):
                m_e = jnp.where(
                    pres_c_w[e0 : e0 + LANE] & (pos_c_w[e0 : e0 + LANE] == u_lane),
                    jnp.bfloat16(1.0),
                    jnp.bfloat16(0.0),
                )
                p_e = jax.lax.dot_general(
                    vals_8[:, e0 : e0 + LANE],
                    m_e,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=f32,
                )
                out_b = p_e if out_b is None else (out_b + p_e)
            rv[0 * NB + b : 0 * NB + b + 1, :] = out_b[0:1].astype(i32)
            rv[1 * NB + b : 1 * NB + b + 1, :] = out_b[1:2].astype(i32)
            rv[2 * NB + b : 2 * NB + b + 1, :] = (
                out_b[2:3] + out_b[3:4] * 128.0
            ).astype(i32)
        n_u = jnp.sum(jnp.where(present, 1, 0), axis=1, keepdims=True)
        rv[4 * NB : 4 * NB + 1, :] = jnp.broadcast_to(n_u, (1, LANE))
        cp_early = None
        nu_row = None
        if on_uniq_ready is not None and 4 * NB + 1 >= 8:
            # Stage n_u into an unused row inside rv[0:8] (3*NB before route_perm
            # for NB == 2, or padding row n_exp_blk for NB >= 4) and start the 4 KiB
            # VMEM->SMEM copy before blk_* reductions (which write rows >= 4*NB + 1 >= 9).
            if 3 * NB < 8:
                nu_row = 3 * NB
            elif n_exp_blk < NB and n_exp_blk < 8:
                nu_row = n_exp_blk
            if nu_row is not None:
                rv[nu_row : nu_row + 1, :] = rv[4 * NB : 4 * NB + 1, :]
                cp_early = pltpu.make_async_copy(
                    rv.at[pl.ds(0, 8)], S["ids_s"], S["route_sem"].at[0]
                )
                cp_early.start()
        b_lane = jax.lax.broadcasted_iota(i32, (LANE, LANE), 1).astype(f32)

        def _count_key_le(rhs_lim):
            acc = None
            for e0 in range(0, Ep, LANE):
                cnt = jnp.sum(
                    jnp.where(
                        pres_c_w[e0 : e0 + LANE] & (key_c_w[e0 : e0 + LANE] <= rhs_lim),
                        1,
                        0,
                    ),
                    axis=0,
                    keepdims=True,
                )
                acc = cnt if acc is None else (acc + cnt)
            return acc

        rv[4 * NB + 1 : 4 * NB + 2, :] = _count_key_le(mult * b_lane + mult - 1)
        if split:
            rv[4 * NB + 2 : 4 * NB + 3, :] = _count_key_le(mult * b_lane)
        if split8:
            rv[4 * NB + 3 : 4 * NB + 4, :] = _count_key_le(mult * b_lane + 1)
        if split16:
            rv[4 * NB + 4 : 4 * NB + 5, :] = _count_key_le(mult * b_lane + 2)
    else:
        # Flip comparison to [e', e] in 64-row chunks so pos_e and off_e reduce vertically
        # along axis=0 (pure VALU, zero cross-lane XLU reductions). Pre-broadcast each
        # 64-row chunk to [64, LANE] (8 vregs each) and reuse across both Ep//LANE halves
        # and across all n_exp_blk scatter blocks + key_le counts to eliminate redundant
        # vperm.lane broadcasts while staying well under 64 vregs (0 spills).
        ec_blk = 64 if Ep % 64 == 0 else Ep
        if Ep % LANE == 0 and ec_blk == 64:
            n_ep_halves = Ep // LANE
            pos_parts = [jnp.zeros((1, LANE), f32) for _ in range(n_ep_halves)]
            off_parts = [jnp.zeros((1, LANE), f32) for _ in range(n_ep_halves)]
            b_lane_64 = jax.lax.broadcasted_iota(i32, (64, LANE), 1).astype(f32)
            cnt_le0 = jnp.zeros((1, LANE), i32)
            cnt_le1 = jnp.zeros((1, LANE), i32) if split else None
            cnt_le2 = jnp.zeros((1, LANE), i32) if split8 else None
            cnt_le3 = jnp.zeros((1, LANE), i32) if split16 else None
            for e0 in range(0, Ep, 64):
                kc_w = jnp.broadcast_to(key_c[e0 : e0 + 64], (64, LANE))
                ic_w = jnp.broadcast_to(id_c[e0 : e0 + 64], (64, LANE))
                cc_w = jnp.broadcast_to(cnt_c[e0 : e0 + 64], (64, LANE))
                pc_w = jnp.broadcast_to(pres_c[e0 : e0 + 64] > 0, (64, LANE))
                for h_i in range(n_ep_halves):
                    key_h = key[:, h_i * LANE : (h_i + 1) * LANE]
                    erow_h = e_row[:, h_i * LANE : (h_i + 1) * LANE]
                    ear = pc_w & ((kc_w < key_h) | ((kc_w == key_h) & (ic_w < erow_h)))
                    pos_parts[h_i] = pos_parts[h_i] + jnp.sum(
                        jnp.where(ear, 1.0, 0.0), axis=0, keepdims=True
                    )
                    off_parts[h_i] = off_parts[h_i] + jnp.sum(
                        jnp.where(ear, cc_w, 0.0), axis=0, keepdims=True
                    )
                cnt_le0 = cnt_le0 + jnp.sum(
                    jnp.where(pc_w & (kc_w <= mult * b_lane_64 + mult - 1), 1, 0),
                    axis=0,
                    keepdims=True,
                )
                if split:
                    cnt_le1 = cnt_le1 + jnp.sum(
                        jnp.where(pc_w & (kc_w <= mult * b_lane_64), 1, 0),
                        axis=0,
                        keepdims=True,
                    )
                if split8:
                    cnt_le2 = cnt_le2 + jnp.sum(
                        jnp.where(pc_w & (kc_w <= mult * b_lane_64 + 1), 1, 0),
                        axis=0,
                        keepdims=True,
                    )
                if split16:
                    cnt_le3 = cnt_le3 + jnp.sum(
                        jnp.where(pc_w & (kc_w <= mult * b_lane_64 + 2), 1, 0),
                        axis=0,
                        keepdims=True,
                    )
            pos_e = jnp.concatenate(pos_parts, axis=1)
            off_e = jnp.concatenate(off_parts, axis=1)
            po_cols = jnp.transpose(
                jnp.concatenate([pos_e, off_e, jnp.zeros((LANE - 2, Ep), f32)], axis=0)
            )  # [Ep, LANE]
            pos_c = po_cols[:, 0:1].astype(i32)
            off_c = po_cols[:, 1:2]
            acc_ids = [jnp.zeros((1, LANE), f32) for _ in range(n_exp_blk)]
            acc_cnts = [jnp.zeros((1, LANE), f32) for _ in range(n_exp_blk)]
            acc_offs = [jnp.zeros((1, LANE), f32) for _ in range(n_exp_blk)]
            u_iota_64 = jax.lax.broadcasted_iota(i32, (64, LANE), 1)
            for e0 in range(0, Ep, 64):
                pc_w = jnp.broadcast_to(pres_c[e0 : e0 + 64] > 0, (64, LANE))
                pos_w = jnp.broadcast_to(pos_c[e0 : e0 + 64], (64, LANE))
                ic_w = jnp.broadcast_to(id_c[e0 : e0 + 64], (64, LANE))
                cc_w = jnp.broadcast_to(cnt_c[e0 : e0 + 64], (64, LANE))
                oc_w = jnp.broadcast_to(off_c[e0 : e0 + 64], (64, LANE))
                for b in range(n_exp_blk):
                    m = pc_w & (pos_w == (u_iota_64 + b * LANE))
                    acc_ids[b] = acc_ids[b] + jnp.sum(
                        jnp.where(m, ic_w, 0.0), axis=0, keepdims=True
                    )
                    acc_cnts[b] = acc_cnts[b] + jnp.sum(
                        jnp.where(m, cc_w, 0.0), axis=0, keepdims=True
                    )
                    acc_offs[b] = acc_offs[b] + jnp.sum(
                        jnp.where(m, oc_w, 0.0), axis=0, keepdims=True
                    )
            for b in range(n_exp_blk):
                rv[b : b + 1, :] = acc_ids[b].astype(i32)
                rv[NB + b : NB + b + 1, :] = acc_cnts[b].astype(i32)
                rv[2 * NB + b : 2 * NB + b + 1, :] = acc_offs[b].astype(i32)
            n_u = jnp.sum(jnp.where(present, 1, 0), axis=1, keepdims=True)
            rv[4 * NB : 4 * NB + 1, :] = jnp.broadcast_to(n_u, (1, LANE))
            cp_early = None
            nu_row = None
            if on_uniq_ready is not None and 4 * NB + 1 >= 8:
                if 3 * NB < 8:
                    nu_row = 3 * NB
                elif n_exp_blk < NB and n_exp_blk < 8:
                    nu_row = n_exp_blk
                if nu_row is not None:
                    rv[nu_row : nu_row + 1, :] = rv[4 * NB : 4 * NB + 1, :]
                    cp_early = pltpu.make_async_copy(
                        rv.at[pl.ds(0, 8)], S["ids_s"], S["route_sem"].at[0]
                    )
                    cp_early.start()
            rv[4 * NB + 1 : 4 * NB + 2, :] = cnt_le0
            if split:
                rv[4 * NB + 2 : 4 * NB + 3, :] = cnt_le1
            if split8:
                rv[4 * NB + 3 : 4 * NB + 4, :] = cnt_le2
            if split16:
                rv[4 * NB + 4 : 4 * NB + 5, :] = cnt_le3
        else:
            pos_e = jnp.zeros((1, Ep), f32)
            off_e = jnp.zeros((1, Ep), f32)
            for e0 in range(0, Ep, ec_blk):
                kc = key_c[e0 : e0 + ec_blk]
                ic = id_c[e0 : e0 + ec_blk]
                cc = cnt_c[e0 : e0 + ec_blk]
                pc = pres_c[e0 : e0 + ec_blk] > 0
                ear = pc & ((kc < key) | ((kc == key) & (ic < e_row)))
                pos_e = pos_e + jnp.sum(jnp.where(ear, 1.0, 0.0), axis=0, keepdims=True)
                off_e = off_e + jnp.sum(jnp.where(ear, cc, 0.0), axis=0, keepdims=True)
            po_cols = jnp.transpose(
                jnp.concatenate([pos_e, off_e, jnp.zeros((LANE - 2, Ep), f32)], axis=0)
            )  # [Ep, LANE]
            pos_c = po_cols[:, 0:1].astype(i32)
            off_c = po_cols[:, 1:2]
            ep_blk = LANE if Ep % LANE == 0 else Ep
            for b in range(n_exp_blk):
                u_lane = jax.lax.broadcasted_iota(i32, (ep_blk, LANE), 1) + b * LANE
                acc_id = jnp.zeros((1, LANE), f32)
                acc_cnt = jnp.zeros((1, LANE), f32)
                acc_off = jnp.zeros((1, LANE), f32)
                for e0 in range(0, Ep, ep_blk):
                    m = (pres_c[e0 : e0 + ep_blk] > 0) & (
                        pos_c[e0 : e0 + ep_blk] == u_lane
                    )
                    acc_id = acc_id + jnp.sum(
                        jnp.where(m, id_c[e0 : e0 + ep_blk], 0.0), axis=0, keepdims=True
                    )
                    acc_cnt = acc_cnt + jnp.sum(
                        jnp.where(m, cnt_c[e0 : e0 + ep_blk], 0.0),
                        axis=0,
                        keepdims=True,
                    )
                    acc_off = acc_off + jnp.sum(
                        jnp.where(m, off_c[e0 : e0 + ep_blk], 0.0),
                        axis=0,
                        keepdims=True,
                    )
                rv[b : b + 1, :] = acc_id.astype(i32)
                rv[NB + b : NB + b + 1, :] = acc_cnt.astype(i32)
                rv[2 * NB + b : 2 * NB + b + 1, :] = acc_off.astype(i32)
            n_u = jnp.sum(jnp.where(present, 1, 0), axis=1, keepdims=True)
            rv[4 * NB : 4 * NB + 1, :] = jnp.broadcast_to(n_u, (1, LANE))
            cp_early = None
            nu_row = None
            if on_uniq_ready is not None and 4 * NB + 1 >= 8:
                if 3 * NB < 8:
                    nu_row = 3 * NB
                elif n_exp_blk < NB and n_exp_blk < 8:
                    nu_row = n_exp_blk
                if nu_row is not None:
                    rv[nu_row : nu_row + 1, :] = rv[4 * NB : 4 * NB + 1, :]
                    cp_early = pltpu.make_async_copy(
                        rv.at[pl.ds(0, 8)], S["ids_s"], S["route_sem"].at[0]
                    )
                    cp_early.start()
            b_lane = jax.lax.broadcasted_iota(i32, (Ep, LANE), 1).astype(f32)
            rv[4 * NB + 1 : 4 * NB + 2, :] = jnp.sum(
                jnp.where((pres_c > 0) & (key_c <= mult * b_lane + mult - 1), 1, 0),
                axis=0,
                keepdims=True,
            )
            if split:
                rv[4 * NB + 2 : 4 * NB + 3, :] = jnp.sum(
                    jnp.where((pres_c > 0) & (key_c <= mult * b_lane), 1, 0),
                    axis=0,
                    keepdims=True,
                )
            if split8:
                rv[4 * NB + 3 : 4 * NB + 4, :] = jnp.sum(
                    jnp.where((pres_c > 0) & (key_c <= mult * b_lane + 1), 1, 0),
                    axis=0,
                    keepdims=True,
                )
            if split16:
                rv[4 * NB + 4 : 4 * NB + 5, :] = jnp.sum(
                    jnp.where((pres_c > 0) & (key_c <= mult * b_lane + 2), 1, 0),
                    axis=0,
                    keepdims=True,
                )
    if on_uniq_ready is not None:
        if cp_early is None and 4 * NB < 8:
            nu_row = 4 * NB
            cp_early = pltpu.make_async_copy(
                rv.at[pl.ds(0, 8)], S["ids_s"], S["route_sem"].at[0]
            )
            cp_early.start()
        if cp_early is not None:
            on_uniq_ready(cp_early, nu_row)
            if nu_row == 3 * NB:
                # Non-MXU route_perm accumulates into rv[3*NB : 4*NB]; restore zero.
                rv[nu_row : nu_row + 1, :] = jnp.zeros((1, LANE), i32)
    NB_p = ((NB + 7) // 8) * 8
    ones_pt = jnp.ones((PT, LANE), bf16)
    ones_ep = jnp.ones((Ep, LANE), bf16)
    ones_8 = jnp.ones((8, PT), bf16)
    q_row = jax.lax.broadcasted_iota(i32, (PT, PT), 0)
    q_col = jax.lax.broadcasted_iota(i32, (PT, PT), 1)

    def _tile_dest_and_run(t, state):
        ids, _ = tile_ids(t)
        col_e = jnp.concatenate([ids[:, kk : kk + 1] for kk in range(K)], axis=0)
        if use_mxu_perm:
            # state is base_e = off_e + running [1, Ep] f32 (2 vregs) in [0, R * K <= 16384].
            # All MXU dots output lane-replicated [PT, LANE] so perm_tile needs zero vperm.lane.
            live_ep = (
                jax.lax.broadcasted_iota(i32, (PT, Ep), 0) % RT + t * RT
            ) < n_live
            hit = (col_e == jax.lax.broadcasted_iota(i32, (PT, Ep), 1)) & live_ep
            base_i = state.astype(i32)
            base_lo = jnp.bitwise_and(base_i, 127).astype(bf16)
            base_hi = jax.lax.shift_right_logical(base_i, 7).astype(bf16)
            db_lo = jax.lax.dot_general(
                jnp.where(hit, base_lo, jnp.bfloat16(0.0)),
                ones_ep,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            db_hi = jax.lax.dot_general(
                jnp.where(hit, base_hi, jnp.bfloat16(0.0)),
                ones_ep,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            onehot_b = jnp.where(hit, jnp.bfloat16(1.0), jnp.bfloat16(0.0))
            delta_e = jax.lax.dot_general(
                ones_8,
                onehot_b,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )[0:1]
            same = jax.lax.dot_general(
                onehot_b,
                onehot_b,
                (((1,), (1,)), ((), ())),
                preferred_element_type=f32,
            )
            # live_col is redundant: hit already zeroes rows with ~live.
            rank_mat = jax.lax.dot_general(
                jnp.where(q_col < q_row, same, 0.0).astype(bf16),
                ones_pt,
                (((1,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            dest_mat = (db_lo + db_hi * 128.0 + rank_mat).astype(i32)
            return dest_mat, None, None, state + delta_e
        q_ = jax.lax.broadcasted_iota(i32, (PT, 1), 0)
        r_of = q_ % RT + t * RT
        enc = r_of * K + q_ // RT
        live = r_of < n_live
        hit = (col_e == jax.lax.broadcasted_iota(i32, (PT, Ep), 1)) & live
        onehot = jnp.where(hit, 1.0, 0.0)
        same = jax.lax.dot_general(
            onehot.astype(bf16),
            onehot.astype(bf16),
            (((1,), (1,)), ((), ())),
            preferred_element_type=f32,
        )  # [PT, PT]
        live_col = (q_col % RT + t * RT) < n_live
        rank = jnp.sum(
            jnp.where((q_col < q_row) & live_col, same, 0.0),
            axis=1,
            keepdims=True,
        )
        dest = (jnp.sum(onehot * (off_e + state), axis=1, keepdims=True) + rank).astype(
            i32
        )
        next_run = state + jnp.sum(onehot, axis=0, keepdims=True)
        return dest, enc, live, next_run

    def perm_tile(t, carry):
        running, perm_acc = carry if use_mxu_perm else (carry, None)
        dest, enc, live, next_run = _tile_dest_and_run(t, running)
        if use_mxu_perm:
            q_mat = jax.lax.broadcasted_iota(i32, (PT, LANE), 0)
            r_of_mat = q_mat % RT + t * RT
            enc_mat = r_of_mat * K + q_mat // RT
            live_mat = r_of_mat < n_live
            r_of_nb = jax.lax.broadcasted_iota(i32, (PT, NB_p), 0) % RT + t * RT
            live_nb = r_of_nb < n_live
            enc_lo = jnp.bitwise_and(enc_mat, 127).astype(bf16)
            enc_hi = jax.lax.shift_right_logical(enc_mat, 7).astype(bf16)
            blk = jax.lax.shift_right_logical(dest[:, :NB_p], 7)
            lan = jnp.bitwise_and(dest, 127)
            blk_oh = jnp.where(
                (blk == jax.lax.broadcasted_iota(i32, (PT, NB_p), 1)) & live_nb,
                jnp.bfloat16(1.0),
                jnp.bfloat16(0.0),
            )
            lan_hit = (lan == jax.lax.broadcasted_iota(i32, (PT, LANE), 1)) & live_mat
            val_lo = jnp.where(lan_hit, enc_lo, jnp.bfloat16(0.0))
            val_hi = jnp.where(lan_hit, enc_hi, jnp.bfloat16(0.0))
            lo_out = jax.lax.dot_general(
                blk_oh,
                val_lo,
                (((0,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            hi_out = jax.lax.dot_general(
                blk_oh,
                val_hi,
                (((0,), (0,)), ((), ())),
                preferred_element_type=f32,
            )
            return next_run, perm_acc + lo_out + hi_out * 128.0
        dest_live = jnp.where(live, dest, -1)
        enc_live = jnp.where(live, enc, 0)
        for b in range(NB):
            t_lane = jax.lax.broadcasted_iota(i32, (PT, LANE), 1) + b * LANE
            rv[3 * NB + b : 3 * NB + b + 1, :] = rv[
                3 * NB + b : 3 * NB + b + 1, :
            ] + jnp.sum(
                jnp.where(dest_live == t_lane, enc_live, 0),
                axis=0,
                keepdims=True,
            )
        return next_run

    with _scope("route_perm"):
        if fast_perm_128:
            # 2-stripe direct-compare + _gather_bias + MXU scatter for R == 128 (NT=8, NB=8):
            # 16 total [8, 128] MXU scatter dots instead of 88 dots in use_mxu_perm, keeping
            # code size equal to the 4-tile R=64 path via a 2-iteration stripe loop.
            q_col_1d = jax.lax.broadcasted_iota(i32, (LANE, 1), 0)
            enc_base = (q_row % RT) * K + (q_row // RT)
            blk_iota = jax.lax.broadcasted_iota(i32, (LANE, 8), 1)
            zeros_col_pad = jnp.zeros((LANE, LANE - 4), i32)
            zeros_row_pad = jnp.zeros((LANE - 4, LANE), i32)

            def _perm_stripe_4(s, carry):
                base0, perm_acc = carry
                cnts_s = S["acc"][pl.ds(pl.multiple_of(s * 8, 8), 8), pl.ds(0, Ep)]
                bases = [base0]
                for u in range(1, 4):
                    bases.append(bases[-1] + cnts_s[u - 1 : u, :])
                next_base = bases[-1] + cnts_s[3:4, :]
                col_e_list = []
                for u in range(4):
                    t = s * 4 + u
                    ids_t = S["ids_v"][
                        pl.ds(pl.multiple_of(t * RT, RT), RT), pl.ds(0, K)
                    ]
                    col_raw = jnp.concatenate(
                        [ids_t[:, kk : kk + 1] for kk in range(K)], axis=0
                    )
                    live_1d = (q_col_1d % RT + t * RT) < n_live
                    col_e_list.append(jnp.where(live_1d, col_raw, -1))
                e_rows = jnp.transpose(
                    jnp.concatenate(col_e_list + [zeros_col_pad], axis=1)
                )
                dest_rows = []
                for u in range(4):
                    col_e_w = jnp.broadcast_to(col_e_list[u], (LANE, LANE))
                    row_e_u = e_rows[u : u + 1, :]
                    live_row_u = row_e_u >= 0
                    same = (col_e_w == row_e_u) & live_row_u
                    rank_row_u = jnp.sum(
                        jnp.where(same & (q_row < q_col), 1.0, 0.0),
                        axis=0,
                        keepdims=True,
                    )
                    safe_e_u = jnp.where(live_row_u, row_e_u, 0)
                    base_row_u = _gather_bias(bases[u], safe_e_u)
                    dest_rows.append(
                        jnp.where(live_row_u, (base_row_u + rank_row_u).astype(i32), -1)
                    )
                dest_cols = jnp.transpose(
                    jnp.concatenate(dest_rows + [zeros_row_pad], axis=0)
                )
                for u in range(4):
                    t = s * 4 + u
                    d_w = jnp.broadcast_to(dest_cols[:, u : u + 1], (LANE, LANE))
                    live_m = d_w >= 0
                    d_nb = d_w[:, :8]
                    blk = jax.lax.shift_right_logical(d_nb, 7)
                    blk_oh = jnp.where(
                        (blk == blk_iota) & (d_nb >= 0),
                        jnp.bfloat16(1.0),
                        jnp.bfloat16(0.0),
                    )
                    lan_hit = (jnp.bitwise_and(d_w, 127) == q_col) & live_m
                    enc_mat = enc_base + t * (RT * K)
                    val_lo = jnp.where(
                        lan_hit,
                        jnp.bitwise_and(enc_mat, 127).astype(bf16),
                        jnp.bfloat16(0.0),
                    )
                    val_hi = jnp.where(
                        lan_hit,
                        jax.lax.shift_right_logical(enc_mat, 7).astype(bf16),
                        jnp.bfloat16(0.0),
                    )
                    lo_out = jax.lax.dot_general(
                        blk_oh,
                        val_lo,
                        (((0,), (0,)), ((), ())),
                        preferred_element_type=f32,
                    )
                    hi_out = jax.lax.dot_general(
                        blk_oh,
                        val_hi,
                        (((0,), (0,)), ((), ())),
                        preferred_element_type=f32,
                    )
                    perm_acc = perm_acc + lo_out + hi_out * 128.0
                return next_base, perm_acc

            _, perm_acc = jax.lax.fori_loop(
                0,
                2,
                _perm_stripe_4,
                (off_e, jnp.zeros((8, LANE), f32)),
            )
            rv[3 * NB : 4 * NB, :] = perm_acc.astype(i32)
        elif fast_perm:
            # Direct-compare rank + lane-gather base offset + single-transpose MXU scatter:
            # eliminates [128, 256] onehot, horizontal axis=1 XLU reductions, and per-tile
            # VMEM read-modify-writes on route_v.
            tile_cnts_8 = S["acc"][0:8, pl.ds(0, Ep)] if NT > 1 else None
            bases = [off_e]
            for t in range(1, NT):
                bases.append(bases[-1] + tile_cnts_8[t - 1 : t, :])
            col_e_list = []
            q_col_1d = jax.lax.broadcasted_iota(i32, (LANE, 1), 0)
            for t in range(NT):
                ids_t, _ = tile_ids(t)
                col_raw = jnp.concatenate(
                    [ids_t[:, kk : kk + 1] for kk in range(K)], axis=0
                )
                live_1d = (q_col_1d % RT + t * RT) < n_live
                col_e_list.append(jnp.where(live_1d, col_raw, -1))
            e_rows = jnp.transpose(
                jnp.concatenate(
                    col_e_list + [jnp.zeros((LANE, LANE - NT), i32)], axis=1
                )
            )
            dest_rows = []
            for t in range(NT):
                col_e_w = jnp.broadcast_to(col_e_list[t], (LANE, LANE))
                row_e_t = e_rows[t : t + 1, :]
                live_row_t = row_e_t >= 0
                same = (col_e_w == row_e_t) & live_row_t
                rank_row_t = jnp.sum(
                    jnp.where(same & (q_row < q_col), 1.0, 0.0),
                    axis=0,
                    keepdims=True,
                )
                safe_e_t = jnp.where(live_row_t, row_e_t, 0)
                base_row_t = _gather_bias(bases[t], safe_e_t)
                dest_rows.append(
                    jnp.where(live_row_t, (base_row_t + rank_row_t).astype(i32), -1)
                )
            dest_cols = jnp.transpose(
                jnp.concatenate(dest_rows + [jnp.zeros((LANE - NT, LANE), i32)], axis=0)
            )
            enc_base = (q_row % RT) * K + (q_row // RT)
            if NB <= 2:
                # For NB <= 2 (R=32), direct vertical VALU scatter with pre-broadcast d_w
                # avoids MXU push/pop latency and blk_oh padding overhead.
                perm_bs = [jnp.zeros((1, LANE), i32) for _ in range(NB)]
                for t in range(NT):
                    d_w = jnp.broadcast_to(dest_cols[:, t : t + 1], (LANE, LANE))
                    enc_mat = enc_base + t * (RT * K)
                    for b in range(NB):
                        perm_bs[b] = perm_bs[b] + jnp.sum(
                            jnp.where(d_w == (q_col + b * LANE), enc_mat, 0),
                            axis=0,
                            keepdims=True,
                        )
                for b in range(NB):
                    rv[3 * NB + b : 3 * NB + b + 1, :] = perm_bs[b]
            else:
                perm_acc = jnp.zeros((8, LANE), f32)
                blk_iota = jax.lax.broadcasted_iota(i32, (LANE, 8), 1)
                for t in range(NT):
                    d_w = jnp.broadcast_to(dest_cols[:, t : t + 1], (LANE, LANE))
                    live_m = d_w >= 0
                    d_nb = d_w[:, :8]
                    blk = jax.lax.shift_right_logical(d_nb, 7)
                    blk_oh = jnp.where(
                        (blk == blk_iota) & (d_nb >= 0),
                        jnp.bfloat16(1.0),
                        jnp.bfloat16(0.0),
                    )
                    lan_hit = (jnp.bitwise_and(d_w, 127) == q_col) & live_m
                    enc_mat = enc_base + t * (RT * K)
                    val_lo = jnp.where(
                        lan_hit,
                        jnp.bitwise_and(enc_mat, 127).astype(bf16),
                        jnp.bfloat16(0.0),
                    )
                    val_hi = jnp.where(
                        lan_hit,
                        jax.lax.shift_right_logical(enc_mat, 7).astype(bf16),
                        jnp.bfloat16(0.0),
                    )
                    lo_out = jax.lax.dot_general(
                        blk_oh,
                        val_lo,
                        (((0,), (0,)), ((), ())),
                        preferred_element_type=f32,
                    )
                    hi_out = jax.lax.dot_general(
                        blk_oh,
                        val_hi,
                        (((0,), (0,)), ((), ())),
                        preferred_element_type=f32,
                    )
                    perm_acc = perm_acc + lo_out + hi_out * 128.0
                perm_i32 = perm_acc.astype(i32)
                for b in range(NB):
                    rv[3 * NB + b : 3 * NB + b + 1, :] = perm_i32[b : b + 1, :]
        elif use_mxu_perm:
            _, perm_acc = jax.lax.fori_loop(
                0,
                NT,
                perm_tile,
                (off_e, jnp.zeros((NB_p, LANE), f32)),
            )
            perm_i32 = perm_acc.astype(i32)
            if NB % 8 == 0:
                rv[3 * NB : 4 * NB, :] = perm_i32[:NB, :]
            else:
                for b in range(NB):
                    rv[3 * NB + b : 3 * NB + b + 1, :] = perm_i32[b : b + 1, :]
        else:
            jax.lax.fori_loop(0, NT, perm_tile, jnp.zeros((1, Ep), f32))
    with _scope("route_dma"):
        cp = pltpu.make_async_copy(rv, S["route_s"], S["route_sem"].at[0])
        cp.start()
        if async_dma:
            return cp
        cp.wait()
    return S["route_s"][4 * NB, 0]


def attention_tiled(k: KernelCtx, l, use_rope, is_global, nxt, smr, pend=False):
    """Leaves the all-reduced o-proj output all-gathered in pad_o_ag (or in flight)."""
    H = k.H
    Hl = k.Hl
    R = k.R
    RT = k.RT
    S = k.S
    ag_tile_start = k.ag_tile_start
    bf16 = k.bf16
    c = k.c
    capture_tile = k.capture_tile
    coll = k.coll
    ep = k.ep
    f32 = k.f32
    f_blocks = k.f_blocks
    for_tiles = k.for_tiles
    hag_start = k.hag_start
    hd = k.hd
    hkv = k.hkv
    hq = k.hq
    lhs_3d = k.lhs_3d
    me = k.me
    mv_tiled = k.mv_tiled
    n_live = k.n_live
    newkv_out = k.newkv_out
    pad_view = k.pad_view
    pd = k.pd
    per_geom = k.per_geom
    q = k.q
    rcopy = k.rcopy
    run_attention_requests = k.run_attention_requests
    tile_pass = k.tile_pass
    tiled_fold_lhs = k.tiled_fold_lhs
    tsem = k.tsem
    use_pair_o_rs = k.use_pair_o_rs
    vpads_tiles = k.vpads_tiles
    ws = k.ws
    yw = k.yw
    k.kv_prologue_step(is_global, l)
    qd, kd = c.q_dim, c.kv_dim
    # Full [128, 128] packed XLU transpose path for R in {32, 48, 64}: stacks
    # 4x32 (100%), 2x48 + 32 pad (75%), or 2x64 (100%) 2-head tiles per transpose
    # inside a rolled fori_loop (zero IMEM bloat) and, when pend + use_vmem_acc1,
    # combines Q/K/V on the fly directly from (acc, ys_f32) instead of
    # round-tripping 1280 F32 columns through S["acc"] in _fold_q.
    packed_qkv_tiled = bool(
        c.kv_sal
        and hd == 64
        and hq % 2 == 0
        and hkv == 2
        and (R in (32, 48) or (R == 64 and c.bf16_collectives))
        and (hq // 2) % (LANE // R) == 0
    )
    qkv_xpose = bool(
        not packed_qkv_tiled
        and c.kv_sal
        and hd == 64
        and hq % 2 == 0
        and hkv == 2
        and R >= 48
        and R % 16 == 0
    )
    fuse_fold_qkv = False
    ys_f32 = None
    tn_q = 0
    f_finish = None
    if pend:
        psmr = S["smalls"].at[(l + 1) % 2]
        ss_buf = (
            S["fold_stage"].at[:, pl.ds(0, LANE)]
            if (c.tile_loops and "fold_stage" in S)
            else None
        )
        fv_packed = S["fold_v"].shape[1] == LANE
        fv_nt = Hl // LANE
        for d in range(c.tp):
            cs = pl.ds(d * Hl, Hl)
            g_d = smr[SMALL["pre_attn_w"] : SMALL["pre_attn_w"] + 1, cs]
            a_d = psmr[SMALL["ffn_alpha"] : SMALL["ffn_alpha"] + 1, cs]
            b_d = psmr[SMALL["ffn_beta"] : SMALL["ffn_beta"] + 1, cs]
            if ss_buf is not None:
                # tiled_fold_lhs multiplies unpacked pad_f by post_ffn_w first to compute ss_y,
                # so fold_v[0] only carries b_d * g_d (avoids keeping raw alive alongside yv).
                fv0 = b_d * g_d
            else:
                pf_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                fv0 = b_d * pf_d * g_d
            fv1 = a_d * g_d
            if fv_packed:
                S["fold_v"][pl.ds(d * (2 * fv_nt), fv_nt), :] = jnp.concatenate(
                    [fv0[:, ti * LANE : (ti + 1) * LANE] for ti in range(fv_nt)],
                    axis=0,
                )
                S["fold_v"][pl.ds(d * (2 * fv_nt) + fv_nt, fv_nt), :] = jnp.concatenate(
                    [fv1[:, ti * LANE : (ti + 1) * LANE] for ti in range(fv_nt)],
                    axis=0,
                )
            else:
                S["fold_v"][0:1, cs] = fv0
                S["fold_v"][1:2, cs] = fv1

        # For R <= 64 (row_chunk <= 64), fusing h_stream * fold_v[1] into mv_fold
        # fits cleanly in VRF; at R > 64 holding both computed [R, Hl] bf16
        # halves across N-tiles causes heavy spills, so fill S["lhs"] separately
        # at VLOAD floor instead.
        fuse_fold_lhs = bool(c.tile_loops and c.tiled_vmem_pads and R <= 64)
        if not fuse_fold_lhs:
            if c.tile_loops and c.tiled_vmem_pads and R % 16 == 0 and H % 2048 == 0:
                _fill_fold_lhs(S["lhs"], S["h_stream"], S["fold_v"], R, H, Hl)
            else:

                def _fold_lhs(rs, t):
                    for d in range(c.tp):
                        cs = pl.ds(d * Hl, Hl)
                        if fv_packed:
                            t8 = S["fold_v"][pl.ds(d * (2 * fv_nt) + fv_nt, fv_nt), :]
                            fv1_d = jnp.concatenate(
                                [t8[ti : ti + 1, :] for ti in range(fv_nt)], axis=1
                            )
                        else:
                            fv1_d = S["fold_v"][1:2, cs]
                        out_d = (fv1_d * S["h_stream"][rs, cs]).astype(bf16)
                        if lhs_3d:
                            S["lhs"][d, rs] = out_d
                        else:
                            S["lhs"][rs, cs] = out_d

                vpads_tiles(_fold_lhs)
        wait_block, f_finish = f_blocks()
        if c.tiled_vmem_pads and k.coll_r_zero < R and not hl_compact_e8m0(c):
            # Zero the 8-sublane-aligned dead suffix [coll_r_zero, R) of pad_f,
            # which is disjoint from incoming [0, coll_r_trim) f_ag remote DMAs
            # and clears stale aliased pad_y INT8 bytes before qkvg_fold reads R rows.
            z_dead_f = jnp.zeros(
                (R - k.coll_r_zero, S["pad_f"].shape[2]), S["pad_f"].dtype
            )
            dead_f_sl = pl.ds(k.coll_r_zero, R - k.coll_r_zero)
            for d_z in range(c.tp):
                S["pad_f"][d_z, dead_f_sl] = z_dead_f
        tn_q, nn_q = ws.ranges["wqkvg"][3], ws.ranges["wqkvg"][4]
        # ysend is dead during qkvg_fold (all prior-layer Y sends and pad_pool reads
        # completed before f_ag); staging the second fold half in ysend avoids keeping
        # [R, qkvg_dim] f32 accumulators live across mv_fold and for_tiles.
        use_vmem_acc1 = bool(
            c.tile_loops and c.tiled_vmem_y >= 1 and c.top_k >= nn_q and yw >= tn_q
        )
        with _scope("qkvg_fold"):
            if use_vmem_acc1:
                ys_f32 = S["ysend"].reshape(c.top_k, R, yw).bitcast(f32)
                ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    wait_block,
                    tiled_fold_lhs(
                        "pad_f",
                        ss_buf=ss_buf,
                        post_w_smr=psmr,
                        post_w_row=SMALL["post_ffn_w"],
                        from_h_stream=fuse_fold_lhs,
                    ),
                    acc0_refs={"wqkvg": S["acc"]},
                    acc1_refs={
                        "wqkvg": tuple(
                            ys_f32.at[ni, :, pl.ds(0, tn_q)] for ni in range(nn_q)
                        )
                    },
                    row_chunk=c.fold_row_chunk,
                )
            elif c.tile_loops:
                acc_q1 = ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    wait_block,
                    tiled_fold_lhs(
                        "pad_f",
                        split_pair=True,
                        ss_buf=ss_buf,
                        post_w_smr=psmr,
                        post_w_row=SMALL["post_ffn_w"],
                        from_h_stream=fuse_fold_lhs,
                    ),
                    acc0_refs={"wqkvg": S["acc"]},
                )["wqkvg"]
            else:
                acc_q = ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    wait_block,
                    tiled_fold_lhs("pad_f"),
                )["wqkvg"]

        def _stream_fold_q_scales(rs):
            ss_f = jnp.zeros((RT, LANE), f32)
            for d in range(c.tp):
                cs = pl.ds(d * Hl, Hl)
                pfw_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                y_d = _unpack_hl_ref(S["pad_f"].at[d], rs, c, for_rs=False) * pfw_d
                ss_f = _add_lane_sq(ss_f, y_d)
            s_f = jax.lax.rsqrt(
                jnp.sum(ss_f, axis=1, keepdims=True) * jnp.float32(1.0 / H) + c.post_eps
            )
            ss_s = jnp.zeros((RT, LANE), f32)
            for d in range(c.tp):
                cs = pl.ds(d * Hl, Hl)
                pfw_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                al_d = psmr[SMALL["ffn_alpha"] : SMALL["ffn_alpha"] + 1, cs]
                be_d = psmr[SMALL["ffn_beta"] : SMALL["ffn_beta"] + 1, cs]
                y_d = _unpack_hl_ref(S["pad_f"].at[d], rs, c, for_rs=False) * pfw_d
                s_d = al_d * S["h_stream"][rs, cs] + be_d * (y_d * s_f).astype(
                    bf16
                ).astype(f32)
                S["h_stream"][rs, cs] = s_d
                ss_s = _add_lane_sq(ss_s, s_d)
            capture_tile(l - 1, rs, None)
            r_inv = jax.lax.rsqrt(
                jnp.sum(ss_s, axis=1, keepdims=True) * jnp.float32(1.0 / H) + c.rms_eps
            )
            return s_f, r_inv

        if use_vmem_acc1:
            s_buf = (
                S["fold_stage"].at[:, pl.ds(LANE, LANE)] if ss_buf is not None else None
            )
            if s_buf is not None:
                s_all = jax.lax.rsqrt(
                    jnp.sum(ss_buf[...], axis=1, keepdims=True) * jnp.float32(1.0 / H)
                    + c.post_eps
                )
                s_buf[...] = jnp.broadcast_to(s_all, (R, LANE))
            fuse_fold_qkv = bool(
                s_buf is not None and packed_qkv_tiled and tn_q == qd + kd and nn_q == 2
            )

            def _fold_q(rs, t):
                if s_buf is not None:
                    s_f = s_buf[rs, :]
                    r_inv = _fold_h_stream_single_pass(
                        S["pad_f"],
                        S["h_stream"],
                        rs,
                        s_f,
                        psmr,
                        SMALL["ffn_alpha"],
                        SMALL["ffn_beta"],
                        SMALL["post_ffn_w"],
                        c,
                    )
                    s_f_n = (
                        jnp.concatenate([s_f] * (tn_q // LANE), axis=1)
                        if tn_q % LANE == 0
                        else s_f[:, :1]
                    )
                else:
                    ss_y = jnp.zeros((RT, LANE), f32)
                    for d in range(c.tp):
                        cs = pl.ds(d * Hl, Hl)
                        pf_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                        y_d = (
                            _unpack_hl_ref(S["pad_f"].at[d], rs, c, for_rs=False) * pf_d
                        )
                        ss_y = _add_lane_sq(ss_y, y_d)
                    s_f = jax.lax.rsqrt(
                        jnp.sum(ss_y, axis=1, keepdims=True) * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                    r_inv = _fold_h_stream_single_pass(
                        S["pad_f"],
                        S["h_stream"],
                        rs,
                        s_f,
                        psmr,
                        SMALL["ffn_alpha"],
                        SMALL["ffn_beta"],
                        SMALL["post_ffn_w"],
                        c,
                    )
                    s_f_n = s_f
                capture_tile(l - 1, rs, None)
                if fuse_fold_qkv:
                    # Stash r_inv and s_f into dead S["attn_buf"] cols [0:256]
                    # (disjoint from qn_s, kv_row, acc, ys_f32, and overwritten by
                    # attention / _zero_attn_buf); only combine OG into S["acc"].
                    # Q, K, V are combined directly inside packed_qkv_tiled
                    # (skips 56% of acc R/W).
                    r_inv_b = jnp.broadcast_to(r_inv, (RT, LANE))
                    S["attn_buf"][rs, pl.ds(0, LANE)] = r_inv_b
                    S["attn_buf"][rs, pl.ds(LANE, LANE)] = (
                        r_inv_b * s_f if R == 32 else s_f
                    )
                    c_og = pl.ds(qd + 2 * kd, qd)
                    sc_og = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_og]
                    s_f_og = jnp.concatenate([s_f] * (qd // LANE), axis=1)
                    S["acc"][rs, c_og] = (
                        r_inv
                        * (S["acc"][rs, c_og] + s_f_og * ys_f32[1, rs, pl.ds(kd, qd)])
                        * sc_og
                    )
                    return
                for ni in range(nn_q):
                    c_sl = pl.ds(ni * tn_q, tn_q)
                    sc_ni = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_sl]
                    S["acc"][rs, c_sl] = (
                        r_inv
                        * (S["acc"][rs, c_sl] + s_f_n * ys_f32[ni, rs, pl.ds(0, tn_q)])
                        * sc_ni
                    )

            for_tiles(_fold_q)
        elif c.tile_loops:
            # per-row scales from one loop; the partial sums combine as values after it
            def _fold_q(rs, t):
                if ss_buf is not None:
                    s_f = jax.lax.rsqrt(
                        jnp.sum(ss_buf[rs, :], axis=1, keepdims=True)
                        * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                else:
                    ss_y = jnp.zeros((RT, LANE), f32)
                    for d in range(c.tp):
                        cs = pl.ds(d * Hl, Hl)
                        pf_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                        y_d = (
                            _unpack_hl_ref(S["pad_f"].at[d], rs, c, for_rs=False) * pf_d
                        )
                        ss_y = _add_lane_sq(ss_y, y_d)
                    s_f = jax.lax.rsqrt(
                        jnp.sum(ss_y, axis=1, keepdims=True) * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                r_inv = _fold_h_stream_single_pass(
                    S["pad_f"],
                    S["h_stream"],
                    rs,
                    s_f,
                    psmr,
                    SMALL["ffn_alpha"],
                    SMALL["ffn_beta"],
                    SMALL["post_ffn_w"],
                    c,
                )
                capture_tile(l - 1, rs, None)
                S["fold_stage"][rs, pl.ds(0, LANE)] = jnp.broadcast_to(s_f, (RT, LANE))
                S["fold_stage"][rs, pl.ds(LANE, LANE)] = jnp.broadcast_to(
                    r_inv, (RT, LANE)
                )

            for_tiles(_fold_q)
            s_f_all = S["fold_stage"][:, pl.ds(0, 1)]
            r_inv_all = S["fold_stage"][:, pl.ds(LANE, 1)]
            for ni, a1 in enumerate(acc_q1):
                c_sl = pl.ds(ni * tn_q, tn_q)
                sc_ni = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_sl]
                S["acc"][:, c_sl] = (
                    r_inv_all * (S["acc"][:, c_sl] + s_f_all * a1) * sc_ni
                )
        else:
            wq_sc = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]
            for t in range(R // RT):
                r0, r1 = t * RT, (t + 1) * RT
                rs = pl.ds(r0, RT)
                s_f, r_inv = _stream_fold_q_scales(rs)
                S["acc"][rs, pl.ds(0, c.qkvg_dim)] = (
                    r_inv * (acc_q[r0:r1] + s_f * acc_q[R + r0 : R + r1]) * wq_sc
                )
        if k.defer_u_send:
            # Drain previous layer's u_ag send semaphores before qkv_xpose / qkv_tile
            # or attn_core can overwrite S["attn_buf"] (which aliases S["pad_u"]).
            k.u_drain_sends()
    elif c.fold_f:
        with _scope("qkvg_mv"):
            if c.tile_loops:
                ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    lambda k: None,
                    tiled_fold_lhs(None),
                    acc0_refs={"wqkvg": S["acc"]},
                    row_chunk=c.fold_row_chunk,
                )
            else:
                acc_q = ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    lambda k: None,
                    tiled_fold_lhs(None),
                )["wqkvg"]
        wq_sc = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]
        if c.tile_loops:

            def _scale_q(rs, t):
                S["acc"][rs, pl.ds(0, c.qkvg_dim)] = (
                    S["acc"][rs, pl.ds(0, c.qkvg_dim)] * wq_sc
                )

            for_tiles(_scale_q)
        else:
            S["acc"][:, pl.ds(0, c.qkvg_dim)] = acc_q * wq_sc
    else:
        with _scope("qkvg_mv"):
            mv_tiled(l, "wqkvg", nxt, smr)

    def qkv_tile(rows, t):
        qkvg = S["acc"][rows, pl.ds(0, c.qkvg_dim)]
        qv, kv_, vv = (
            qkvg[:, :qd],
            qkvg[:, qd : qd + kd],
            qkvg[:, qd + kd : qd + 2 * kd],
        )
        rt_ = S["rtab"][rows, :]
        cos_t, sin_t = rt_[:, :hd], rt_[:, hd:]
        qn = _heads_rms(qv, hq, hd, c.rms_eps, gain=c.scale_query_by)
        kn = _heads_rms(kv_, hkv, hd, c.rms_eps)
        qn = jnp.where(use_rope, _rope_roll(qn, hq, hd, cos_t, sin_t), qn)
        kn = jnp.where(use_rope, _rope_roll(kn, hkv, hd, cos_t, sin_t), kn)
        kb = kn.astype(c.kv_dtype).astype(bf16)
        vb = vv.astype(c.kv_dtype).astype(bf16)
        S["qn_s"][rows] = qn
        S["kb_s"][rows] = kb.astype(f32)
        S["vb_s"][rows] = vb.astype(f32)
        S["attn_buf"][rows] = jnp.zeros((RT, qd), f32)
        if c.kv_sal:
            return
        r0 = t * RT
        for r in range(RT):
            if c.kv_packed:
                S["kv_row"][r0 + r] = jnp.concatenate(
                    [kb[r : r + 1], vb[r : r + 1]], axis=0
                ).reshape(1, 2, pd)
                continue
            zp = jnp.zeros((1, pd - hd), bf16)
            parts = []
            for h in range(hkv):
                for x in (kb, vb):
                    parts.append(
                        jnp.concatenate(
                            [x[r : r + 1, h * hd : (h + 1) * hd], zp], axis=1
                        )
                    )
            S["kv_row"][r0 + r] = jnp.concatenate(parts, axis=0).reshape(hkv, 2, pd)

    if packed_qkv_tiled:
        pack_k = LANE // R  # 4 for R=32, 2 for R in {48, 64}
        q_pad_rows = LANE - pack_k * R  # 0 for R in {32, 64}; 32 for R=48
        n_grp = (hq // 2) // pack_k  # 2 for R=32, 4 for R in {48, 64}

        def _pack_to_128(blocks):
            """Concatenate ``pack_k`` ``[R, LANE]`` blocks and zero-pad to ``[LANE, LANE]``."""
            if q_pad_rows > 0:
                blocks = [*blocks, jnp.zeros((q_pad_rows, LANE), blocks[0].dtype)]
            return jnp.concatenate(blocks, axis=0)

        col = jax.lax.broadcasted_iota(jnp.int32, (1, LANE), 1)
        sgn_hd = jnp.where(
            (jax.lax.broadcasted_iota(jnp.int32, (hd, LANE), 0) % 2) == 0,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )
        # For R == 32 (4+4 vregs), keep fold scales resident in VRF; for R == 64
        # (8+8 vregs), reload per dual-XLU iteration from dead S["attn_buf"][:, 0:256]
        # so peak VRF stays <= 56 vregs with zero spills while saturating both XLUs.
        if fuse_fold_qkv and R == 32:
            r_inv_all = S["attn_buf"][:, pl.ds(0, LANE)]
            r_sf_all = S["attn_buf"][:, pl.ds(LANE, LANE)]
        else:
            r_inv_all = r_sf_all = None

        def _qkv_blk_static(col0: int, r_inv_c=None, r_sf_c=None):
            c_sl = pl.ds(col0, LANE)
            if not fuse_fold_qkv:
                return S["acc"][:, c_sl]
            sc_t = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_sl]
            if col0 < tn_q:
                ys_t = ys_f32[0, :, pl.ds(col0, LANE)]
            else:
                ys_t = ys_f32[1, :, pl.ds(col0 - tn_q, LANE)]
            ri = r_inv_all if r_inv_c is None else r_inv_c
            sf = r_sf_all if r_sf_c is None else r_sf_c
            if R == 32:
                return (ri * S["acc"][:, c_sl] + sf * ys_t) * sc_t
            return (ri * (S["acc"][:, c_sl] + sf * ys_t)) * sc_t

        def _q_blk_dyn(c_sl, r_inv_c=None, r_sf_c=None):
            if not fuse_fold_qkv:
                return S["acc"][:, c_sl]
            sc_t = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_sl]
            ri = r_inv_all if r_inv_c is None else r_inv_c
            sf = r_sf_all if r_sf_c is None else r_sf_c
            # All Q columns satisfy col < qd < tn_q, so acc1 always comes from ys_f32[0].
            if R == 32:
                return (ri * S["acc"][:, c_sl] + sf * ys_f32[0, :, c_sl]) * sc_t
            return (ri * (S["acc"][:, c_sl] + sf * ys_f32[0, :, c_sl])) * sc_t

        # For R == 64 inside the rolled layer loop (dynamic use_rope), fold the
        # NoPE arm via cos=1, sin=0 instead of emitting two copies of the packed
        # QKV kernel (~1,200 fewer IMEM bundles; y * 1.0 + swap(y) * 0.0 is bit-exact).
        merge_rope_packed = bool((not isinstance(use_rope, bool)) and 3 * R > LANE)

        def _run_packed_qkv_tiled(do_rope: bool):
            if fuse_fold_qkv and R != 32:
                ri_kv = S["attn_buf"][:, pl.ds(0, LANE)]
                rsf_kv = S["attn_buf"][:, pl.ds(LANE, LANE)]
            else:
                ri_kv = rsf_kv = None
            kv_b = _qkv_blk_static(qd, ri_kv, rsf_kv)
            vv_b = _qkv_blk_static(qd + kd, ri_kv, rsf_kv)
            if 3 * R <= LANE:
                kv_blocks = [kv_b, vv_b]
                if do_rope:
                    kv_blocks.append(S["rtab"][...])
                kv_pad = LANE - len(kv_blocks) * R
                if kv_pad > 0:
                    kv_blocks.append(jnp.zeros((kv_pad, LANE), f32))
                kvt = jnp.transpose(jnp.concatenate(kv_blocks, axis=0))
                if do_rope:
                    cs_idx = jnp.broadcast_to(
                        jnp.bitwise_and(col, R - 1) + 2 * R, (hd, LANE)
                    )
                    cos_all = jnp.take_along_axis(kvt[:hd], cs_idx, axis=1)
                    sin_all = sgn_hd * jnp.take_along_axis(kvt[hd:], cs_idx, axis=1)
                else:
                    cos_all = sin_all = None
            else:
                # R in {48, 64}: [kv_b, vv_b] packs 2xR rows (zero-padded to 128 when
                # R == 48); [rtab, rtab] aligns cos/sin across both R-row halves with
                # zero take_along_axis vperms.
                kvt = jnp.transpose(_pack_to_128([kv_b, vv_b]))
                if do_rope:
                    rt_all = S["rtab"][...]
                    cs_t = jnp.transpose(_pack_to_128([rt_all, rt_all]))
                    if merge_rope_packed:
                        cos_all = jnp.where(use_rope, cs_t[:hd], jnp.float32(1.0))
                        sin_all = jnp.where(
                            use_rope, sgn_hd * cs_t[hd:], jnp.float32(0.0)
                        )
                    else:
                        cos_all = cs_t[:hd]
                        sin_all = sgn_hd * cs_t[hd:]
                else:
                    cos_all = sin_all = None
            ksq = kvt * kvt
            ky0 = kvt[:hd] * jax.lax.rsqrt(
                jnp.mean(ksq[:hd], axis=0, keepdims=True) + c.rms_eps
            )
            ky1 = kvt[hd:] * jax.lax.rsqrt(
                jnp.mean(ksq[hd:], axis=0, keepdims=True) + c.rms_eps
            )
            if do_rope:
                ky0 = ky0 * cos_all + _rope_swap_sublanes(ky0) * sin_all
                ky1 = ky1 * cos_all + _rope_swap_sublanes(ky1) * sin_all
            kq0 = ky0.astype(c.kv_dtype)
            kq1 = ky1.astype(c.kv_dtype)
            vq0_u = pltpu.roll(
                pltpu.bitcast(kvt[:hd].astype(c.kv_dtype), jnp.uint32),
                LANE - R,
                axis=1,
            )[:, :R]
            vq1_u = pltpu.roll(
                pltpu.bitcast(kvt[hd:].astype(c.kv_dtype), jnp.uint32),
                LANE - R,
                axis=1,
            )[:, :R]
            S["kv_row"][...] = jnp.concatenate(
                [
                    pltpu.bitcast(kq0, jnp.uint32)[:, :R],
                    vq0_u,
                    pltpu.bitcast(kq1, jnp.uint32)[:, :R],
                    vq1_u,
                ],
                axis=0,
            )
            S["kb_s"][...] = jnp.transpose(
                jnp.concatenate(
                    [
                        kq0.astype(bf16).astype(f32),
                        kq1.astype(bf16).astype(f32),
                    ],
                    axis=0,
                )
            )[:R]
            S["vb_s"][...] = vv_b.astype(c.kv_dtype).astype(bf16).astype(f32)

            def _norm_rope_q(qt):
                qsq = qt * qt
                qs0 = jax.lax.rsqrt(
                    jnp.mean(qsq[:hd], axis=0, keepdims=True) + c.rms_eps
                ) * jnp.float32(c.scale_query_by)
                qs1 = jax.lax.rsqrt(
                    jnp.mean(qsq[hd:], axis=0, keepdims=True) + c.rms_eps
                ) * jnp.float32(c.scale_query_by)
                qy0 = qt[:hd] * qs0
                qy1 = qt[hd:] * qs1
                if do_rope:
                    qy0 = qy0 * cos_all + _rope_swap_sublanes(qy0) * sin_all
                    qy1 = qy1 * cos_all + _rope_swap_sublanes(qy1) * sin_all
                return jnp.transpose(jnp.concatenate([qy0, qy1], axis=0))

            if n_grp == 2:
                # R == 32: unrolling both groups keeps XLU0 and XLU1 busy concurrently.
                for g_i in range(2):
                    c0 = g_i * pack_k * LANE
                    qt = jnp.transpose(
                        _pack_to_128(
                            [_qkv_blk_static(c0 + u * LANE) for u in range(pack_k)]
                        )
                    )
                    qout = _norm_rope_q(qt)
                    for u in range(pack_k):
                        S["qn_s"][:, pl.ds(c0 + u * LANE, LANE)] = qout[
                            u * R : (u + 1) * R
                        ]
            elif n_grp % 2 == 0:
                # R in {48, 64} (n_grp == 4): 2 packed [128, 128] groups per rolled
                # iteration keep both XLU0 and XLU1 busy with zero IMEM bloat.
                def _q_grp2(g2, carry_):
                    c0 = pl.multiple_of(g2 * (2 * pack_k * LANE), LANE)
                    c1 = c0 + pack_k * LANE
                    if fuse_fold_qkv:
                        ri_g = S["attn_buf"][:, pl.ds(0, LANE)]
                        rsf_g = S["attn_buf"][:, pl.ds(LANE, LANE)]
                    else:
                        ri_g = rsf_g = None
                    qt0 = jnp.transpose(
                        _pack_to_128(
                            [
                                _q_blk_dyn(pl.ds(c0 + u * LANE, LANE), ri_g, rsf_g)
                                for u in range(pack_k)
                            ]
                        )
                    )
                    qt1 = jnp.transpose(
                        _pack_to_128(
                            [
                                _q_blk_dyn(pl.ds(c1 + u * LANE, LANE), ri_g, rsf_g)
                                for u in range(pack_k)
                            ]
                        )
                    )
                    qout0 = _norm_rope_q(qt0)
                    qout1 = _norm_rope_q(qt1)
                    for u in range(pack_k):
                        S["qn_s"][:, pl.ds(c0 + u * LANE, LANE)] = qout0[
                            u * R : (u + 1) * R
                        ]
                        S["qn_s"][:, pl.ds(c1 + u * LANE, LANE)] = qout1[
                            u * R : (u + 1) * R
                        ]
                    return carry_

                jax.lax.fori_loop(0, n_grp // 2, _q_grp2, 0)
            else:

                def _q_grp(g_i, carry_):
                    c0 = pl.multiple_of(g_i * (pack_k * LANE), LANE)
                    ri_g = S["attn_buf"][:, pl.ds(0, LANE)] if fuse_fold_qkv else None
                    rsf_g = (
                        S["attn_buf"][:, pl.ds(LANE, LANE)] if fuse_fold_qkv else None
                    )
                    qt = jnp.transpose(
                        _pack_to_128(
                            [
                                _q_blk_dyn(pl.ds(c0 + u * LANE, LANE), ri_g, rsf_g)
                                for u in range(pack_k)
                            ]
                        )
                    )
                    qout = _norm_rope_q(qt)
                    for u in range(pack_k):
                        S["qn_s"][:, pl.ds(c0 + u * LANE, LANE)] = qout[
                            u * R : (u + 1) * R
                        ]
                    return carry_

                jax.lax.fori_loop(0, n_grp, _q_grp, 0)

        if isinstance(use_rope, bool):
            _run_packed_qkv_tiled(use_rope)
        elif merge_rope_packed:
            _run_packed_qkv_tiled(True)
        else:
            jax.lax.cond(
                use_rope,
                lambda: _run_packed_qkv_tiled(True),
                lambda: _run_packed_qkv_tiled(False),
            )

        @pl.when(n_live < R)
        def _zero_attn_buf_p():
            # Live requests [0, n_req_live) overwrite every row r < (n_live // RT) * RT
            # <= n_live, so only tiles from n_live // RT onward need zeroing.
            t_start = jnp.clip(n_live // RT, 0, R // RT)

            def _z(t, carry_):
                S["attn_buf"][pl.ds(pl.multiple_of(t * RT, RT), RT)] = jnp.zeros(
                    (RT, qd), f32
                )
                return carry_

            jax.lax.fori_loop(t_start, R // RT, _z, 0)
    elif qkv_xpose:
        w_hd = hd // c.sal_pack
        sgn_hd = jnp.where(
            (jax.lax.broadcasted_iota(jnp.int32, (hd, LANE), 0) % 2) == 0,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )

        def _pad_rows(x, blk_rows):
            if blk_rows == LANE:
                return x
            return jnp.concatenate(
                [x, jnp.zeros((LANE - blk_rows, LANE), x.dtype)], axis=0
            )

        # Fold NoPE via cos=1, sin=0 inside the rolled layer loop to avoid emitting
        # two full copies of qkv_xpose (~1,500 fewer IMEM bundles; bit-exact).
        merge_rope_xpose = c.bf16_collectives and not isinstance(use_rope, bool)

        def _run_qkv_xpose(do_rope: bool):
            def _block_at(r0_off, blk_rows):
                def _rms_2h_t(x_b, cos_h, sin_hs, gain=1.0):
                    x_t = jnp.transpose(
                        _pad_rows(x_b, blk_rows)
                    )  # [128, 128]: 2 heads on sublanes, tokens on lanes
                    sq = x_t * x_t
                    s0 = jax.lax.rsqrt(
                        jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps
                    )
                    s1 = jax.lax.rsqrt(
                        jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps
                    )
                    if gain != 1.0:
                        s0 = s0 * gain
                        s1 = s1 * gain
                    y0 = x_t[:hd] * s0
                    y1 = x_t[hd:] * s1
                    if do_rope:
                        y0 = y0 * cos_h + _rope_swap_sublanes(y0) * sin_hs
                        y1 = y1 * cos_h + _rope_swap_sublanes(y1) * sin_hs
                    return jnp.concatenate([y0, y1], axis=0)

                rs_b = pl.ds(r0_off, blk_rows)
                if do_rope:
                    cs_t = jnp.transpose(_pad_rows(S["rtab"][rs_b, :], blk_rows))
                    if merge_rope_xpose:
                        cos_h = jnp.where(use_rope, cs_t[:hd], jnp.float32(1.0))
                        sin_hs = jnp.where(
                            use_rope, sgn_hd * cs_t[hd:], jnp.float32(0.0)
                        )
                    else:
                        cos_h = cs_t[:hd]
                        sin_hs = sgn_hd * cs_t[hd:]
                else:
                    cos_h = sin_hs = None

                if hq % 4 == 0:
                    # Two 2-head pairs per iteration keep both XLU0 and XLU1 busy
                    # while bounding peak VRF to <= 48 vregs (zero spills).
                    def _q_pair2(u, c_):
                        p0 = pl.multiple_of(u * (2 * LANE), LANE)
                        cs0 = pl.ds(p0, LANE)
                        cs1 = pl.ds(p0 + LANE, LANE)
                        qn0 = _rms_2h_t(
                            S["acc"][rs_b, cs0],
                            cos_h,
                            sin_hs,
                            gain=c.scale_query_by,
                        )
                        qn1 = _rms_2h_t(
                            S["acc"][rs_b, cs1],
                            cos_h,
                            sin_hs,
                            gain=c.scale_query_by,
                        )
                        S["qn_s"][rs_b, cs0] = jnp.transpose(qn0)[:blk_rows]
                        S["qn_s"][rs_b, cs1] = jnp.transpose(qn1)[:blk_rows]
                        return c_

                    jax.lax.fori_loop(0, hq // 4, _q_pair2, 0)
                else:

                    def _q_pair1(p, c_):
                        cs_p = pl.ds(pl.multiple_of(p * LANE, LANE), LANE)
                        qn_t = _rms_2h_t(
                            S["acc"][rs_b, cs_p],
                            cos_h,
                            sin_hs,
                            gain=c.scale_query_by,
                        )
                        S["qn_s"][rs_b, cs_p] = jnp.transpose(qn_t)[:blk_rows]
                        return c_

                    jax.lax.fori_loop(0, hq // 2, _q_pair1, 0)

                kn_t = _rms_2h_t(
                    S["acc"][rs_b, pl.ds(qd, LANE)],
                    cos_h,
                    sin_hs,
                    gain=1.0,
                )
                kq_t = kn_t.astype(c.kv_dtype)
                S["kv_row"][pl.ds(0, w_hd), rs_b] = pltpu.bitcast(
                    kq_t[:hd], jnp.uint32
                )[:, :blk_rows]
                S["kv_row"][pl.ds(2 * w_hd, w_hd), rs_b] = pltpu.bitcast(
                    kq_t[hd:], jnp.uint32
                )[:, :blk_rows]
                S["kb_s"][rs_b] = jnp.transpose(kq_t.astype(bf16).astype(f32))[
                    :blk_rows
                ]
                v_in = S["acc"][rs_b, pl.ds(qd + kd, LANE)]
                vq_t = jnp.transpose(_pad_rows(v_in, blk_rows)).astype(c.kv_dtype)
                S["kv_row"][pl.ds(w_hd, w_hd), rs_b] = pltpu.bitcast(
                    vq_t[:hd], jnp.uint32
                )[:, :blk_rows]
                S["kv_row"][pl.ds(3 * w_hd, w_hd), rs_b] = pltpu.bitcast(
                    vq_t[hd:], jnp.uint32
                )[:, :blk_rows]
                S["vb_s"][rs_b] = v_in.astype(c.kv_dtype).astype(bf16).astype(f32)

            # Process full LANE-row (128) blocks first, then any trailing 64-row block
            # at a LANE-aligned offset so every S["kv_row"] column slice is 128-aligned.
            n_full = R // LANE
            if n_full == 1:
                _block_at(0, LANE)
            elif n_full > 1:

                def _full_loop(rb_i, carry):
                    _block_at(pl.multiple_of(rb_i * LANE, LANE), LANE)
                    return carry

                jax.lax.fori_loop(0, n_full, _full_loop, 0)
            rem = R - n_full * LANE
            if rem > 0:
                _block_at(n_full * LANE, rem)

        if isinstance(use_rope, bool):
            _run_qkv_xpose(use_rope)
        elif merge_rope_xpose:
            _run_qkv_xpose(True)
        else:
            jax.lax.cond(
                use_rope,
                lambda: _run_qkv_xpose(True),
                lambda: _run_qkv_xpose(False),
            )

        @pl.when(n_live < R)
        def _zero_attn_buf():
            # Live requests [0, n_req_live) overwrite every row r < (n_live // RT) * RT
            # <= n_live, so only tiles from n_live // RT onward need zeroing.
            t_start = jnp.clip(n_live // RT, 0, R // RT)

            def _z(t, carry_):
                S["attn_buf"][pl.ds(pl.multiple_of(t * RT, RT), RT)] = jnp.zeros(
                    (RT, qd), f32
                )
                return carry_

            jax.lax.fori_loop(t_start, R // RT, _z, 0)
    else:
        if c.ex_opt and c.kv_sal and R <= c.untiled_max_rows:
            qkvg = S["acc"][:, pl.ds(0, c.qkvg_dim)]
            qv, kv_, vv = (
                qkvg[:, :qd],
                qkvg[:, qd : qd + kd],
                qkvg[:, qd + kd : qd + 2 * kd],
            )
            rt_ = S["rtab"][...]
            cos_t, sin_t = rt_[:, :hd], rt_[:, hd:]
            qn = _heads_rms(qv, hq, hd, c.rms_eps, gain=c.scale_query_by)
            kn = _heads_rms(kv_, hkv, hd, c.rms_eps)
            qn = jnp.where(use_rope, _rope_roll(qn, hq, hd, cos_t, sin_t), qn)
            kn = jnp.where(use_rope, _rope_roll(kn, hkv, hd, cos_t, sin_t), kn)
            kb = kn.astype(c.kv_dtype).astype(bf16)
            vb = vv.astype(c.kv_dtype).astype(bf16)
            S["qn_s"][...] = qn
            S["kb_s"][...] = kb.astype(f32)
            S["vb_s"][...] = vb.astype(f32)
            S["attn_buf"][...] = jnp.zeros((R, qd), f32)
        else:
            for_tiles(qkv_tile)
        if (
            c.kv_sal
        ):  # [slot * words + word, row]: an identity matmul transposes exactly
            if not (c.ex_opt and c.kv_sal and R <= c.untiled_max_rows):
                kb = S["kb_s"][...].astype(bf16)
                vb = S["vb_s"][...].astype(bf16)
            eye = (
                jax.lax.broadcasted_iota(jnp.int32, (hd, hd), 0)
                == jax.lax.broadcasted_iota(jnp.int32, (hd, hd), 1)
            ).astype(bf16)
            S["kv_row"][...] = jnp.concatenate(
                [
                    pltpu.bitcast(
                        jax.lax.dot_general(
                            eye,
                            x[:, h * hd : (h + 1) * hd],
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=f32,
                        ).astype(c.kv_dtype),
                        jnp.uint32,
                    )
                    for h in range(hkv)
                    for x in (kb, vb)
                ],
                axis=0,
            )
    kv_out_cp = pltpu.make_async_copy(
        S["kv_row"], newkv_out.at[l], S["kv_row_sem"].at[0]
    )
    kv_out_cp.start()
    with _scope("attn_core"):
        n_req_live = jnp.minimum((n_live + q - 1) // q, c.n_req)
        per_geom(
            is_global,
            lambda geo: run_attention_requests(geo, l, n_req_live),
        )
        kv_out_cp.wait()

    lhs_o = S["lhs"].at[0] if lhs_3d else S["lhs"]
    if packed_qkv_tiled:

        def _o_one(c0):
            at = jnp.transpose(
                _pack_to_128(
                    [
                        S["attn_buf"][:, pl.ds(c0 + u * LANE, LANE)]
                        for u in range(pack_k)
                    ]
                )
            )
            asq = at * at
            as0 = jax.lax.rsqrt(jnp.mean(asq[:hd], axis=0, keepdims=True) + c.rms_eps)
            as1 = jax.lax.rsqrt(jnp.mean(asq[hd:], axis=0, keepdims=True) + c.rms_eps)
            aout = jnp.transpose(
                jnp.concatenate([at[:hd] * as0, at[hd:] * as1], axis=0)
            )
            for u in range(pack_k):
                p0 = c0 + u * LANE
                attn_u = aout[u * R : (u + 1) * R].astype(bf16).astype(f32)
                og_u = S["acc"][:, pl.ds(qd + 2 * kd + p0, LANE)]
                lhs_o[:, pl.ds(p0, LANE)] = (
                    jax.nn.sigmoid(og_u.astype(bf16).astype(f32)) * attn_u
                ).astype(bf16)

        if n_grp == 2:
            for g_i in range(2):
                _o_one(g_i * pack_k * LANE)
        elif n_grp % 2 == 0:
            # Dual-XLU rolled loop for R in {48, 64} (2x [128, 128] transposes per iter).
            def _o_grp2(g2, carry_):
                c0 = pl.multiple_of(g2 * (2 * pack_k * LANE), LANE)
                c1 = c0 + pack_k * LANE
                at0 = jnp.transpose(
                    _pack_to_128(
                        [
                            S["attn_buf"][:, pl.ds(c0 + u * LANE, LANE)]
                            for u in range(pack_k)
                        ]
                    )
                )
                at1 = jnp.transpose(
                    _pack_to_128(
                        [
                            S["attn_buf"][:, pl.ds(c1 + u * LANE, LANE)]
                            for u in range(pack_k)
                        ]
                    )
                )
                asq0, asq1 = at0 * at0, at1 * at1
                aout0 = jnp.transpose(
                    jnp.concatenate(
                        [
                            at0[:hd]
                            * jax.lax.rsqrt(
                                jnp.mean(asq0[:hd], axis=0, keepdims=True) + c.rms_eps
                            ),
                            at0[hd:]
                            * jax.lax.rsqrt(
                                jnp.mean(asq0[hd:], axis=0, keepdims=True) + c.rms_eps
                            ),
                        ],
                        axis=0,
                    )
                )
                aout1 = jnp.transpose(
                    jnp.concatenate(
                        [
                            at1[:hd]
                            * jax.lax.rsqrt(
                                jnp.mean(asq1[:hd], axis=0, keepdims=True) + c.rms_eps
                            ),
                            at1[hd:]
                            * jax.lax.rsqrt(
                                jnp.mean(asq1[hd:], axis=0, keepdims=True) + c.rms_eps
                            ),
                        ],
                        axis=0,
                    )
                )
                for u in range(pack_k):
                    p0 = c0 + u * LANE
                    p1 = c1 + u * LANE
                    attn0 = aout0[u * R : (u + 1) * R].astype(bf16).astype(f32)
                    attn1 = aout1[u * R : (u + 1) * R].astype(bf16).astype(f32)
                    og0 = S["acc"][:, pl.ds(qd + 2 * kd + p0, LANE)]
                    og1 = S["acc"][:, pl.ds(qd + 2 * kd + p1, LANE)]
                    lhs_o[:, pl.ds(p0, LANE)] = (
                        jax.nn.sigmoid(og0.astype(bf16).astype(f32)) * attn0
                    ).astype(bf16)
                    lhs_o[:, pl.ds(p1, LANE)] = (
                        jax.nn.sigmoid(og1.astype(bf16).astype(f32)) * attn1
                    ).astype(bf16)
                return carry_

            jax.lax.fori_loop(0, n_grp // 2, _o_grp2, 0)
        else:

            def _o_grp(g_i, carry_):
                _o_one(pl.multiple_of(g_i * (pack_k * LANE), LANE))
                return carry_

            jax.lax.fori_loop(0, n_grp, _o_grp, 0)
    elif qkv_xpose:

        def _o_in_at(r0_off, blk_rows):
            rs_b = pl.ds(r0_off, blk_rows)
            if hq % 4 == 0:

                def _o_pair2(u, c_):
                    p0 = pl.multiple_of(u * (2 * LANE), LANE)
                    cs0 = pl.ds(p0, LANE)
                    cs1 = pl.ds(p0 + LANE, LANE)
                    a0 = jnp.transpose(_pad_rows(S["attn_buf"][rs_b, cs0], blk_rows))
                    a1 = jnp.transpose(_pad_rows(S["attn_buf"][rs_b, cs1], blk_rows))
                    sq0, sq1 = a0 * a0, a1 * a1
                    y0 = jnp.concatenate(
                        [
                            a0[:hd]
                            * jax.lax.rsqrt(
                                jnp.mean(sq0[:hd], axis=0, keepdims=True) + c.rms_eps
                            ),
                            a0[hd:]
                            * jax.lax.rsqrt(
                                jnp.mean(sq0[hd:], axis=0, keepdims=True) + c.rms_eps
                            ),
                        ],
                        axis=0,
                    )
                    y1 = jnp.concatenate(
                        [
                            a1[:hd]
                            * jax.lax.rsqrt(
                                jnp.mean(sq1[:hd], axis=0, keepdims=True) + c.rms_eps
                            ),
                            a1[hd:]
                            * jax.lax.rsqrt(
                                jnp.mean(sq1[hd:], axis=0, keepdims=True) + c.rms_eps
                            ),
                        ],
                        axis=0,
                    )
                    attn0 = jnp.transpose(y0)[:blk_rows].astype(bf16).astype(f32)
                    attn1 = jnp.transpose(y1)[:blk_rows].astype(bf16).astype(f32)
                    og0 = S["acc"][rs_b, pl.ds(qd + 2 * kd + p0, LANE)]
                    og1 = S["acc"][rs_b, pl.ds(qd + 2 * kd + p0 + LANE, LANE)]
                    lhs_o[rs_b, cs0] = (
                        jax.nn.sigmoid(og0.astype(bf16).astype(f32)) * attn0
                    ).astype(bf16)
                    lhs_o[rs_b, cs1] = (
                        jax.nn.sigmoid(og1.astype(bf16).astype(f32)) * attn1
                    ).astype(bf16)
                    return c_

                jax.lax.fori_loop(0, hq // 4, _o_pair2, 0)
            else:

                def _o_pair1(p, c_):
                    p0 = pl.multiple_of(p * LANE, LANE)
                    cs_p = pl.ds(p0, LANE)
                    a_t = jnp.transpose(_pad_rows(S["attn_buf"][rs_b, cs_p], blk_rows))
                    sq = a_t * a_t
                    s0 = jax.lax.rsqrt(
                        jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps
                    )
                    s1 = jax.lax.rsqrt(
                        jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps
                    )
                    y_t = jnp.concatenate([a_t[:hd] * s0, a_t[hd:] * s1], axis=0)
                    attn_p = jnp.transpose(y_t)[:blk_rows].astype(bf16).astype(f32)
                    og_p = S["acc"][rs_b, pl.ds(qd + 2 * kd + p0, LANE)]
                    lhs_o[rs_b, cs_p] = (
                        jax.nn.sigmoid(og_p.astype(bf16).astype(f32)) * attn_p
                    ).astype(bf16)
                    return c_

                jax.lax.fori_loop(0, hq // 2, _o_pair1, 0)

        n_full_o = R // LANE
        if n_full_o == 1:
            _o_in_at(0, LANE)
        elif n_full_o > 1:

            def _o_full_loop(rb_i, carry):
                _o_in_at(pl.multiple_of(rb_i * LANE, LANE), LANE)
                return carry

            jax.lax.fori_loop(0, n_full_o, _o_full_loop, 0)
        rem_o = R - n_full_o * LANE
        if rem_o > 0:
            _o_in_at(n_full_o * LANE, rem_o)
    elif (c.ex_opt or c.tiled_vmem_pads) and R <= c.untiled_max_rows:
        attn_all = (
            _heads_rms(S["attn_buf"][...], hq, hd, c.rms_eps).astype(bf16).astype(f32)
        )
        og_all = S["acc"][:, pl.ds(qd + 2 * kd, qd)]
        o_in = jax.nn.sigmoid(og_all.astype(bf16).astype(f32)) * attn_all
        lhs_o[:, pl.ds(0, qd)] = o_in.astype(bf16)
    else:

        def o_in_tile(rows, t):
            attn = (
                _heads_rms(S["attn_buf"][rows], hq, hd, c.rms_eps)
                .astype(bf16)
                .astype(f32)
            )
            og = S["acc"][rows, pl.ds(qd + 2 * kd, qd)]
            o_in = jax.nn.sigmoid(og.astype(bf16).astype(f32)) * attn
            lhs_o[rows, pl.ds(0, qd)] = o_in.astype(bf16)

        for_tiles(o_in_tile)
    if ep is not None:
        if f_finish is not None:
            f_finish()
        with _scope("o_mv"):
            ep.o_proj(
                EPOProjStep(
                    c=c,
                    S=S,
                    smr=smr,
                    layer=l,
                    me=me,
                    n_live=n_live,
                    mv=lambda on_col: mv_tiled(
                        l, "wo", nxt, smr, col_off=lambda ni: 0, on_col=on_col
                    ),
                    W=k.W,
                )
            )
        return
    # o-proj column tile m is reduce-scatter block m; two (or four) send buffers alternate
    assert all(t[4] == Hl for t in ws.tiles if t[0] == "wo")
    obuf = S["o_buf"]
    ors_kinds = ("o_rs", "o_rs1", "o_rs2", "o_rs3")
    nb_o = 4 if (c.tiled_o_rot or use_pair_o_rs) else 2

    def o_rc(b, peer):
        return rcopy(
            obuf.at[b],
            S["pad_o_rs"].at[me],
            peer,
            "o_rs",
            send_kind=ors_kinds[b],
        )

    def o_lc(b):
        return pltpu.make_async_copy(obuf.at[b], S["pad_o_rs"].at[me], tsem(_TS_LOCAL))

    def o_wait(m):
        pl.when(me != m)(lambda: o_rc(m % 2, m).wait_send())
        if not c.tiled_vmem_pads:
            pl.when(me == m)(lambda: o_lc(m % 2).wait())

    pipe_pair_o_rs = k.pipe_pair_o_rs
    d2d_bf16 = bool(pipe_pair_o_rs and "o_buf_d2d" in S and "pad_o_rs_d2d" in S)
    obuf_d2d = S["o_buf_d2d"] if d2d_bf16 else obuf
    pad_d2d = S["pad_o_rs_d2d"] if d2d_bf16 else S["pad_o_rs"]

    def _pack_d2d(x):
        return _pack_bf16x2(x) if d2d_bf16 else _pack_hl(x, c, for_rs=True)

    def _unpack_d2d(w):
        return _unpack_bf16x2(w) if d2d_bf16 else _unpack_hl(w, c, for_rs=True)

    def _unpack_d2d_ref(src_ref, rs):
        if d2d_bf16:
            return _unpack_bf16x2(src_ref[rs])
        return _unpack_hl_ref(src_ref, rs, c, for_rs=True)

    o_compact_rs = hl_compact_e8m0(c, for_rs=True)
    o_compact_ag = hl_compact_e8m0(c, for_rs=False)
    if o_compact_rs and pipe_pair_o_rs and c.tiled_vmem_pads:
        o_r8 = hl_compact_tail_row(c)
        o_tail_h = hl_compact_tail_height(c)
        o_r_cross_sl = (
            pl.ds(0, o_r8 + o_tail_h) if o_r8 + o_tail_h < obuf.shape[1] else None
        )
        o_r_d2d_sl = (
            (pl.ds(0, o_r8) if o_r8 < R else None) if d2d_bf16 else o_r_cross_sl
        )
    else:
        o_r_trim = k.coll_r_trim if (pipe_pair_o_rs and c.tiled_vmem_pads) else R
        o_r8 = k.coll_r_zero if (pipe_pair_o_rs and c.tiled_vmem_pads) else R
        o_r_cross_sl = pl.ds(0, o_r_trim) if o_r_trim < R else None
        o_r_d2d_sl = o_r_cross_sl
    o_r8_ag = hl_compact_tail_row(c) if o_compact_ag else o_r8

    def _for_o_row_blocks(n_rows, fn):
        """Run ``fn(rs)`` over ``[0, n_rows)`` in RT-row rolled tiles plus an 8-row tail."""
        n_rt = n_rows // RT
        if n_rt > 0:

            def _step(t, carry_):
                fn(pl.ds(pl.multiple_of(t * RT, RT), RT))
                return carry_

            jax.lax.fori_loop(0, n_rt, _step, 0)
        rem = n_rows - n_rt * RT
        if rem > 0:
            fn(pl.ds(pl.multiple_of(n_rt * RT, 8), rem))

    def o_pair_cp(b):
        src = obuf_d2d.at[b] if o_r_d2d_sl is None else obuf_d2d.at[b, o_r_d2d_sl]
        dst = pad_d2d.at[b] if o_r_d2d_sl is None else pad_d2d.at[b, o_r_d2d_sl]
        return pltpu.make_async_remote_copy(
            src_ref=src,
            dst_ref=dst,
            send_sem=S["pair_ssems"].at[6 + b],
            recv_sem=S["pair_rsems"].at[6 + b],
            device_id=(jnp.bitwise_xor(me, 1),),
        )

    core_o = me % 2
    chip_o = me // 2

    def o_pair_cross_rc(s, peer):
        # s in {0, 1, 2} uses symmetric chip XOR masks (3, d1(core), d2(core)) between
        # same-core peers, so each remote chip lands in a static slot pad_o_rs[4 + s].
        src = obuf.at[s] if o_r_cross_sl is None else obuf.at[s, o_r_cross_sl]
        dst = (
            S["pad_o_rs"].at[4 + s]
            if o_r_cross_sl is None
            else S["pad_o_rs"].at[4 + s, o_r_cross_sl]
        )
        return rcopy(
            src,
            dst,
            peer,
            "o_rs",
            send_kind=ors_kinds[s],
        )

    o_rs_w = hl_words(c, for_rs=True)
    tile_ors_pack = bool(
        c.combine_loop and (R > 64 or (R >= 32 and coll_fp8_mode(c) >= 2))
    )
    # Pass dot output directly into o_ship_val at R <= 32 (32 vregs -> zero spills
    # across o_pair_cp.wait() and 8-row pack/unpack strips; R >= 64 uses S["acc"]).
    direct_o_val = bool(
        pipe_pair_o_rs
        and R <= 32
        and R <= c.mv_rows
        and (ws.ranges["wo"][1] - ws.ranges["wo"][0]) == ws.ranges["wo"][4]
    )

    def o_ship_val(ni, m, val):
        s, is_partner = PAIR_WO_SEQ[ni]
        if is_partner:
            if d2d_bf16:
                if o_r8 < R:
                    obuf_d2d[s, pl.ds(0, o_r8)] = _pack_bf16x2(val[:o_r8])
                else:
                    obuf_d2d[s] = _pack_bf16x2(val)
            elif o_compact_rs:
                _for_hl_write_blocks(
                    o_r8,
                    lambda r0, m_b, s=s: _pack_hl_ref_strips(
                        obuf_d2d.at[s],
                        lambda rs_s: val[rs_s.start : rs_s.start + rs_s.size],
                        r0,
                        m_b,
                        c,
                        for_rs=True,
                        n_live=n_live,
                    ),
                )
            else:
                for r0 in range(0, o_r8, 8):
                    rs = pl.ds(r0, 8)
                    obuf_d2d.at[s][rs] = _pack_d2d(val[r0 : r0 + 8])
            o_pair_cp(s).start()
            return
        if s == 3:
            S["acc"][:, pl.ds(0, Hl)] = val
            return
        o_pair_cp(s).wait()
        dst_ref = obuf.at[s]
        if o_compact_rs:
            _for_hl_write_blocks(
                o_r8,
                lambda r0, m_b, s=s, dst_ref=dst_ref: _pack_hl_ref_strips(
                    dst_ref,
                    lambda rs_s: (
                        val[rs_s.start : rs_s.start + rs_s.size]
                        .astype(bf16)
                        .astype(f32)
                        + _unpack_d2d_ref(pad_d2d.at[s], rs_s)
                    ),
                    r0,
                    m_b,
                    c,
                    for_rs=True,
                    n_live=n_live,
                ),
            )
        else:
            for r0 in range(0, o_r8, 8):
                rs = pl.ds(r0, 8)
                mine = val[r0 : r0 + 8].astype(bf16).astype(f32)
                dst_ref[rs] = _pack_hl(
                    mine + _unpack_d2d(pad_d2d[s, rs]),
                    c,
                    for_rs=True,
                )
        o_pair_cross_rc(s, m).start()

    def o_ship(ni, m):
        if pipe_pair_o_rs:
            s, is_partner = PAIR_WO_SEQ[ni]
            ors_rt = 32 if (c.tile_loops and R >= 64 and R % 32 == 0) else RT
            if is_partner:
                if o_compact_rs and not d2d_bf16:
                    _for_hl_write_blocks(
                        o_r8,
                        lambda r0, m_b, s=s: _pack_hl_ref_strips(
                            obuf_d2d.at[s],
                            lambda rs_s: S["acc"][rs_s, pl.ds(0, Hl)],
                            r0,
                            m_b,
                            c,
                            for_rs=True,
                            n_live=n_live,
                        ),
                    )
                elif o_r8 < R:
                    _for_o_row_blocks(
                        o_r8,
                        lambda rs, s=s: obuf_d2d.at[s].__setitem__(
                            rs, _pack_d2d(S["acc"][rs, pl.ds(0, Hl)])
                        ),
                    )
                elif tile_ors_pack or (d2d_bf16 and R >= 64):
                    if ors_rt != RT:

                        def _pack_32(t, carry_, s=s):
                            rs = pl.ds(pl.multiple_of(t * ors_rt, ors_rt), ors_rt)
                            obuf_d2d.at[s][rs] = _pack_d2d(S["acc"][rs, pl.ds(0, Hl)])
                            return carry_

                        jax.lax.fori_loop(0, R // ors_rt, _pack_32, 0)
                    else:

                        def _pack_t(rs, t, s=s):
                            obuf_d2d.at[s][rs] = _pack_d2d(S["acc"][rs, pl.ds(0, Hl)])

                        vpads_tiles(_pack_t)
                else:
                    obuf_d2d[s] = _pack_d2d(S["acc"][:, pl.ds(0, Hl)])
                o_pair_cp(s).start()
            else:
                if s == 3:
                    # Own-chip pair sum is fused into o_allreduce._tile directly from
                    # S["acc"] + pad_d2d[3], avoiding a redundant pack/unpack round-trip.
                    return
                o_pair_cp(s).wait()
                dst_ref = obuf.at[s]
                if o_compact_rs:
                    _for_hl_write_blocks(
                        o_r8,
                        lambda r0, m_b, s=s, dst_ref=dst_ref: _pack_hl_ref_strips(
                            dst_ref,
                            lambda rs_s: (
                                S["acc"][rs_s, pl.ds(0, Hl)].astype(bf16).astype(f32)
                                + _unpack_d2d_ref(pad_d2d.at[s], rs_s)
                            ),
                            r0,
                            m_b,
                            c,
                            for_rs=True,
                            n_live=n_live,
                        ),
                    )
                elif o_r8 < R:

                    def _sum_trim(rs, s=s, dst_ref=dst_ref):
                        mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                        dst_ref[rs] = _pack_hl(
                            mine + _unpack_d2d(pad_d2d[s, rs]),
                            c,
                            for_rs=True,
                        )

                    _for_o_row_blocks(o_r8, _sum_trim)
                elif tile_ors_pack or (d2d_bf16 and R >= 64):
                    if ors_rt != RT:

                        def _sum_32(t, carry_, s=s, dst_ref=dst_ref):
                            rs = pl.ds(pl.multiple_of(t * ors_rt, ors_rt), ors_rt)
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                            dst_ref[rs] = _pack_hl(
                                mine + _unpack_d2d(pad_d2d[s, rs]),
                                c,
                                for_rs=True,
                            )
                            return carry_

                        jax.lax.fori_loop(0, R // ors_rt, _sum_32, 0)
                    else:

                        def _sum_t(rs, t, s=s, dst_ref=dst_ref):
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                            dst_ref[rs] = _pack_hl(
                                mine + _unpack_d2d(pad_d2d[s, rs]),
                                c,
                                for_rs=True,
                            )

                        vpads_tiles(_sum_t)
                else:
                    mine = S["acc"][:, pl.ds(0, Hl)].astype(bf16).astype(f32)
                    dst_ref[...] = _pack_hl(
                        mine + _unpack_d2d(pad_d2d[s]),
                        c,
                        for_rs=True,
                    )
                o_pair_cross_rc(s, m).start()
            return
        if use_pair_o_rs:
            b_p = ni // 2
            packed = _pack_hl(S["acc"][:, pl.ds(0, Hl)], c, for_rs=True)

            @pl.when((ni % 2) == (me % 2))
            def _():
                S["xfull"][:, pl.ds(b_p * o_rs_w, o_rs_w)] = packed

            @pl.when((ni % 2) != (me % 2))
            def _():
                obuf[b_p] = packed
                o_pair_cp(b_p).start()

            return

        b = ni % nb_o
        if c.tiled_o_rot:
            if ni >= nb_o and ni - nb_o < c.tp - 1:
                o_rc((ni - nb_o) % nb_o, ws.phys_col("wo", ni - nb_o)).wait_send()
        elif ni >= 2:
            o_wait(ni - 2)

        if c.tiled_o_rot or (
            (c.ex_opt or c.tiled_vmem_pads) and R <= c.untiled_max_rows
        ):
            obuf.at[b][...] = _pack_hl(S["acc"][:, pl.ds(0, Hl)], c, for_rs=True)
        else:

            def pack_tile(rows, t):
                obuf.at[b][rows] = _pack_hl(
                    S["acc"][rows, pl.ds(0, Hl)], c, for_rs=True
                )

            for_tiles(pack_tile)
        if c.tiled_o_rot:
            if ni < c.tp - 1:
                o_rc(b, m).start()
            elif c.tiled_vmem_pads:
                S["pad_o_rs"][me] = obuf[b]
            else:
                o_lc(b).start()
        else:
            pl.when(me != m)(lambda: o_rc(b, m).start())
            if c.tiled_vmem_pads:
                pl.when(me == m)(lambda: S["pad_o_rs"].__setitem__(me, obuf[b]))
            else:
                pl.when(me == m)(lambda: o_lc(b).start())

    with _scope("o_mv"):
        if direct_o_val:
            mv_tiled(l, "wo", nxt, smr, col_off=lambda ni: 0, on_col_val=o_ship_val)
        else:
            mv_tiled(l, "wo", nxt, smr, col_off=lambda ni: 0, on_col=o_ship)
    with _scope("o_allreduce"):
        if use_pair_o_rs:
            # Overlap own-chip pair sum (S["acc"] + pad_d2d[3]) with the tail
            # cross-chip o_rs copy on R <= 128 (keeps _o_ag_pack spill-free).
            ors_overlap = bool(pipe_pair_o_rs and R <= 128)
            if pipe_pair_o_rs:
                o_pair_cp(3).wait_recv()
                if ors_overlap:
                    if o_r8 < R:

                        def _own_pair_sum_trim(rs):
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                            S["acc"][rs, pl.ds(0, Hl)] = mine + _unpack_d2d_ref(
                                pad_d2d.at[3], rs
                            )

                        _for_o_row_blocks(o_r8, _own_pair_sum_trim)
                    else:

                        def _own_pair_sum(rs, t):
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                            S["acc"][rs, pl.ds(0, Hl)] = mine + _unpack_d2d_ref(
                                pad_d2d.at[3], rs
                            )

                        vpads_tiles(_own_pair_sum)
                if k.prep_o_fold_in_ors:
                    # Overlap pool_router_fold prep (fold_v + optional lhs) with the
                    # 3 cross-chip o_rs ICI waits while S["fold_v"]/S["lhs"] are dead.
                    fuse_fold_lhs_o = bool(
                        c.tile_loops and c.tiled_vmem_pads and R <= 64
                    )
                    k.fill_fold_v_pool_router(smr, prep_lhs=not fuse_fold_lhs_o)
                src_wait = (
                    obuf.at[0] if o_r_cross_sl is None else obuf.at[0, o_r_cross_sl]
                )
                dst_wait = (
                    S["pad_o_rs"].at[4]
                    if o_r_cross_sl is None
                    else S["pad_o_rs"].at[4, o_r_cross_sl]
                )
                for d in (1, 2, 3):
                    rcopy(
                        src_wait,
                        dst_wait,
                        2 * jnp.bitwise_xor(chip_o, d) + core_o,
                        "o_rs",
                    ).wait_recv()
            else:
                for b_p in range(4):
                    o_pair_cp(b_p).wait()
                if c.combine_loop and R > 64:
                    for b_p in range(4):

                        def _tile(rs, t, b_p=b_p):
                            obuf.at[b_p][rs] = _pack_hl(
                                _unpack_hl(
                                    S["xfull"][rs, pl.ds(b_p * o_rs_w, o_rs_w)],
                                    c,
                                    for_rs=True,
                                )
                                + _unpack_hl(S["pad_o_rs"][b_p, rs], c, for_rs=True),
                                c,
                                for_rs=True,
                            )

                        vpads_tiles(_tile)
                else:
                    for b_p in range(4):
                        obuf[b_p] = _pack_hl(
                            _unpack_hl(
                                S["xfull"][:, pl.ds(b_p * o_rs_w, o_rs_w)],
                                c,
                                for_rs=True,
                            )
                            + _unpack_hl(S["pad_o_rs"][b_p], c, for_rs=True),
                            c,
                            for_rs=True,
                        )
                S["pad_o_rs"][4 + chip_o] = obuf.at[chip_o][...]
                ors_cps = [
                    rcopy(
                        obuf.at[jnp.bitwise_xor(chip_o, d)],
                        S["pad_o_rs"].at[4 + chip_o],
                        2 * jnp.bitwise_xor(chip_o, d) + core_o,
                        "o_rs",
                    )
                    for d in (1, 2, 3)
                ]
                for cp in ors_cps:
                    cp.start()
                for cp in ors_cps:
                    cp.wait_recv()
                for cp in ors_cps:
                    cp.wait_send()

            if f_finish is not None:
                # Drain previous layer's f_ag sends before overwriting pad_o_ag (which
                # aliases pad_f); every peer already finished qkvg_fold before o_rs.
                f_finish()

            if (o_compact_ag or o_compact_rs) and pipe_pair_o_rs and not c.pipe_ag:

                def _o_ag_pack_e8m0(r0, m_b):
                    def _make_x16(rs16):
                        if ors_overlap:
                            mine = S["acc"][rs16, pl.ds(0, Hl)]
                        else:
                            mine = S["acc"][rs16, pl.ds(0, Hl)].astype(bf16).astype(
                                f32
                            ) + _unpack_d2d_ref(pad_d2d.at[3], rs16)
                        for slot_o in (4, 5, 6):
                            mine = mine + _unpack_hl_ref(
                                S["pad_o_rs"].at[slot_o], rs16, c, for_rs=True
                            )
                        return mine

                    _pack_hl_ref_strips(
                        S["pad_o_ag"].at[me],
                        _make_x16,
                        r0,
                        m_b,
                        c,
                        for_rs=False,
                        n_live=n_live,
                    )

                _for_hl_write_blocks(o_r8_ag, _o_ag_pack_e8m0)
            elif o_r8 < R and pipe_pair_o_rs and not c.pipe_ag:

                def _o_ag_pack_trim(rs):
                    if ors_overlap:
                        mine = S["acc"][rs, pl.ds(0, Hl)]
                    else:
                        mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(
                            f32
                        ) + _unpack_d2d(pad_d2d[3, rs])
                    for slot_o in (4, 5, 6):
                        mine = mine + _unpack_hl(
                            S["pad_o_rs"][slot_o, rs], c, for_rs=True
                        )
                    S["pad_o_ag"][me, rs] = _pack_hl(mine, c, for_rs=False)

                _for_o_row_blocks(o_r8, _o_ag_pack_trim)
            elif not c.pipe_ag and c.tile_loops and R >= 64 and R % 32 == 0:

                def _o_ag_pack_32(t, carry_):
                    rs = pl.ds(pl.multiple_of(t * 32, 32), 32)
                    if pipe_pair_o_rs:
                        if ors_overlap:
                            mine = S["acc"][rs, pl.ds(0, Hl)]
                        else:
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(
                                f32
                            ) + _unpack_d2d(pad_d2d[3, rs])
                        for slot_o in (4, 5, 6):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][slot_o, rs], c, for_rs=True
                            )
                    else:
                        mine = _unpack_hl(S["pad_o_rs"][4, rs], c, for_rs=True)
                        for d in range(5, 8):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][d, rs], c, for_rs=True
                            )
                    S["pad_o_ag"][me, rs] = _pack_hl(mine, c, for_rs=False)
                    return carry_

                jax.lax.fori_loop(0, R // 32, _o_ag_pack_32, 0)
            else:

                def _tile(rs, t):
                    if pipe_pair_o_rs:
                        if ors_overlap:
                            mine = S["acc"][rs, pl.ds(0, Hl)]
                        else:
                            mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(
                                f32
                            ) + _unpack_d2d(pad_d2d[3, rs])
                        for slot_o in (4, 5, 6):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][slot_o, rs], c, for_rs=True
                            )
                    else:
                        mine = _unpack_hl(S["pad_o_rs"][4, rs], c, for_rs=True)
                        for d in range(5, 8):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][d, rs], c, for_rs=True
                            )
                    packed = _pack_hl(mine, c, for_rs=False)
                    if c.pipe_ag:
                        S["o_send"][rs] = packed
                        hag_start("o_ag", S["o_send"], S["pad_o_ag"], t, S["oag_tsems"])
                    else:
                        S["pad_o_ag"][me, rs] = packed

                vpads_tiles(_tile)
            if c.pipe_ag:
                pass  # sent per tile above
            elif c.fold_o:
                coll.all_gather_blocks_start(
                    "o_ag", S["pad_o_ag"].at[me], me, S["o_rsems"], src_in_pad=True
                )
            else:
                with _scope("o_ag"):
                    coll.all_gather("o_ag", S["pad_o_ag"].at[me], me, src_in_pad=True)
            if pipe_pair_o_rs and not k.defer_o_rs_send:
                k.drain_o_rs_sends()
        else:
            if c.tiled_o_rot:
                for ni in range(max(0, c.tp - nb_o), c.tp - 1):
                    o_rc(ni % nb_o, ws.phys_col("wo", ni)).wait_send()
                if not c.tiled_vmem_pads:
                    o_lc((c.tp - 1) % nb_o).wait()
            else:
                for m in range(max(0, c.tp - 2), c.tp):
                    o_wait(m)
            for d in range(1, c.tp):
                o_rc(0, coll._peer(d)).wait_recv()

            if f_finish is not None:
                f_finish()

            if c.tiled_vmem_pads:
                if (o_compact_ag or o_compact_rs) and not c.pipe_ag:

                    def _o_ag_pack_e8m0_np(r0, m_b):
                        def _make_x16(rs16):
                            mine = _unpack_hl_ref(
                                S["pad_o_rs"].at[0], rs16, c, for_rs=True
                            )
                            for d in range(1, c.tp):
                                mine = mine + _unpack_hl_ref(
                                    S["pad_o_rs"].at[d], rs16, c, for_rs=True
                                )
                            return mine

                        _pack_hl_ref_strips(
                            S["pad_o_ag"].at[me],
                            _make_x16,
                            r0,
                            m_b,
                            c,
                            for_rs=False,
                            n_live=n_live,
                        )

                    _for_hl_write_blocks(o_r8_ag, _o_ag_pack_e8m0_np)
                elif not c.pipe_ag and c.tile_loops and R >= 64 and R % 32 == 0:

                    def _o_ag_pack_32(t, carry_):
                        rs = pl.ds(pl.multiple_of(t * 32, 32), 32)
                        mine = _unpack_hl(S["pad_o_rs"][0, rs], c, for_rs=True)
                        for d in range(1, c.tp):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][d, rs], c, for_rs=True
                            )
                        S["pad_o_ag"][me, rs] = _pack_hl(mine, c, for_rs=False)
                        return carry_

                    jax.lax.fori_loop(0, R // 32, _o_ag_pack_32, 0)
                else:

                    def _tile(rs, t):
                        mine = _unpack_hl(S["pad_o_rs"][0, rs], c, for_rs=True)
                        for d in range(1, c.tp):
                            mine = mine + _unpack_hl(
                                S["pad_o_rs"][d, rs], c, for_rs=True
                            )
                        packed = _pack_hl(mine, c, for_rs=False)
                        if c.pipe_ag:
                            S["o_send"][rs] = packed
                            hag_start(
                                "o_ag",
                                S["o_send"],
                                S["pad_o_ag"],
                                t,
                                S["oag_tsems"],
                            )
                        else:
                            S["pad_o_ag"][me, rs] = packed

                    vpads_tiles(_tile)
                if c.pipe_ag:
                    pass  # sent per tile above
                elif c.fold_o:
                    coll.all_gather_blocks_start(
                        "o_ag", S["pad_o_ag"].at[me], me, S["o_rsems"], src_in_pad=True
                    )
                else:
                    with _scope("o_ag"):
                        coll.all_gather(
                            "o_ag", S["pad_o_ag"].at[me], me, src_in_pad=True
                        )
            else:

                def o_sum_tile(rows, t, v):
                    mine = _unpack_bf16x2(v[0][0])
                    for d in range(1, c.tp):
                        mine = mine + _unpack_bf16x2(v[0][d])
                    S["o_send"][rows] = _pack_bf16x2(mine)
                    # pipelined all-gather: the post-attention pass waits per row tile
                    ag_tile_start(
                        "o_ag",
                        S["o_send"],
                        S["pad_o_ag"],
                        me,
                        t,
                        S["oag_tsems"],
                    )
                    return []

                tile_pass([(pad_view(S["pad_o_rs"]), S["ptile"])], o_sum_tile)
