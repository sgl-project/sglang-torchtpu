# SPDX-License-Identifier: Apache-2.0
"""Row-tiled routing and attention of the decode megakernel (MKConfig.row_tile)."""

from __future__ import annotations

import os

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
    _heads_rms,
    _rope_roll,
    _rope_swap_sublanes,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _pack_bf16x2,
    _pack_hl,
    _scale_fp8_range,
    _unpack_bf16x2,
    _unpack_hl,
    coll_fp8_mode,
    hl_words,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    _fold_g,
    split_rows8,
    split_rows16,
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
):
    """_route_table from ids_v row tile by row tile: per-expert counts and keys, then

    each pair's slot in perm from a running per-expert count; temporaries stay
    [RT * top_k, n_experts] instead of [R * top_k, R * top_k].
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
    big = float(c.tp + 1)
    i32 = jnp.int32

    def tile_ids(t):
        ids = S["ids_v"][rows_of(t), pl.ds(0, K)]  # [RT, K]
        r = jax.lax.broadcasted_iota(i32, (RT, 1), 0) + t * RT
        return ids, r

    def key_of(r):
        if stream_pair_y:
            return (3 - jnp.bitwise_xor(r // (2 * Rc), me // 2)).astype(f32)
        if not y_block or use_pair_y:
            return jnp.zeros(r.shape, f32)
        return k.y_owner_key(r // Rc).astype(f32)

    route_opt = int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_ROUTE", "3"))
    if route_opt >= 1:
        R_ct = 64 if R % 64 == 0 else (48 if R == 48 else (32 if R % 32 == 0 else RT))
    else:
        R_ct = (
            64
            if (c.topk_xpose and R % 64 == 0)
            else (32 if (c.topk_xpose and R % 32 == 0) else RT)
        )

    def count_tile(t, carry):
        count, key = carry
        ids = S["ids_v"][pl.ds(pl.multiple_of(t * R_ct, R_ct), R_ct), pl.ds(0, K)]
        r = jax.lax.broadcasted_iota(i32, (R_ct, 1), 0) + t * R_ct
        live, kr = r < n_live, key_of(r)
        e_lane = jax.lax.broadcasted_iota(i32, (R_ct, Ep), 1)
        if route_opt >= 1:
            # Top-k selects K distinct experts per row, so per-slot hits are disjoint.
            hit_any = ids[:, 0:1] == e_lane
            for kk in range(1, K):
                hit_any = hit_any | (ids[:, kk : kk + 1] == e_lane)
            hit_any = hit_any & live
            count = count + jnp.sum(jnp.where(hit_any, 1.0, 0.0), axis=0, keepdims=True)
            key = jnp.minimum(
                key, jnp.min(jnp.where(hit_any, kr, big), axis=0, keepdims=True)
            )
        else:
            for kk in range(K):
                hit = (ids[:, kk : kk + 1] == e_lane) & live
                count = count + jnp.sum(jnp.where(hit, 1.0, 0.0), axis=0, keepdims=True)
                key = jnp.minimum(
                    key, jnp.min(jnp.where(hit, kr, big), axis=0, keepdims=True)
                )
        return count, key

    with _scope("route_count"):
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
    mult = 4 if split16 else (3 if split8 else (2 if split else 1))
    if split16:
        sub = jnp.where(
            count > split16,
            3.0,
            jnp.where(count > split8, 2.0, jnp.where(count > split, 1.0, 0.0)),
        )
        key = 4 * key + sub
    elif split8:
        sub = jnp.where(count > split8, 2.0, jnp.where(count > split, 1.0, 0.0))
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
    # Flip comparison to [e', e] in 64-row chunks so pos_e and off_e reduce vertically
    # along axis=0 (pure VALU, zero cross-lane XLU reductions, <= 16 vregs peak -> zero spills).
    # For R >= 128 on the single-request-group regime (q >= 8), staging cols in S["acc"] and
    # iterating via fori_loop saves ~270 us; at q <= 4 (n_req >= 32), keep the unrolled 4-chunk
    # pass to avoid clobbering S["acc"] register/schedule locality across the SWA request loop.
    ec_blk = 64 if Ep % 64 == 0 else Ep
    acc_rows, acc_cols = S["acc"].shape
    use_route_loop = bool(
        ec_blk < Ep
        and R == LANE
        and k.q >= 8
        and acc_rows >= ec_blk
        and (Ep // acc_rows) * LANE <= acc_cols
        and int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_ROUTE_LOOP", "1")) >= 1
    )
    if use_route_loop:
        n_c = Ep // ec_blk
        cols_per_rowblk = acc_rows // ec_blk
        for c_i in range(n_c):
            r_slot = (c_i % cols_per_rowblk) * ec_blk
            c_slot = (c_i // cols_per_rowblk) * LANE
            S["acc"][pl.ds(r_slot, ec_blk), pl.ds(c_slot, LANE)] = cols[
                c_i * ec_blk : (c_i + 1) * ec_blk
            ]

        def _ear_chunk_ref(c_i, carry):
            p_acc, o_acc = carry
            if cols_per_rowblk == n_c:
                r_slot = pl.multiple_of(c_i * ec_blk, ec_blk)
                c_blk = S["acc"][pl.ds(r_slot, ec_blk), pl.ds(0, LANE)]
            elif cols_per_rowblk == 1:
                c_slot = pl.multiple_of(c_i * LANE, LANE)
                c_blk = S["acc"][pl.ds(0, ec_blk), pl.ds(c_slot, LANE)]
            else:
                r_slot = pl.multiple_of((c_i % cols_per_rowblk) * ec_blk, ec_blk)
                c_slot = pl.multiple_of((c_i // cols_per_rowblk) * LANE, LANE)
                c_blk = S["acc"][pl.ds(r_slot, ec_blk), pl.ds(c_slot, LANE)]
            kc, ic, cc, pc = (
                c_blk[:, 0:1],
                c_blk[:, 1:2],
                c_blk[:, 2:3],
                c_blk[:, 3:4] > 0,
            )
            ear = pc & ((kc < key) | ((kc == key) & (ic < e_row)))
            return (
                p_acc + jnp.sum(jnp.where(ear, 1.0, 0.0), axis=0, keepdims=True),
                o_acc + jnp.sum(jnp.where(ear, cc, 0.0), axis=0, keepdims=True),
            )

        pos_e, off_e = jax.lax.fori_loop(
            0,
            n_c,
            _ear_chunk_ref,
            (jnp.zeros((1, Ep), f32), jnp.zeros((1, Ep), f32)),
        )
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
    rv = S["route_v"]
    rv[...] = jnp.zeros(rv.shape, i32)
    n_exp_blk = min(NB, Ep // LANE) if route_opt >= 1 else NB
    ep_blk = LANE if Ep % LANE == 0 else Ep
    for b in range(n_exp_blk):
        u_lane = jax.lax.broadcasted_iota(i32, (ep_blk, LANE), 1) + b * LANE
        acc_id = jnp.zeros((1, LANE), f32)
        acc_cnt = jnp.zeros((1, LANE), f32)
        acc_off = jnp.zeros((1, LANE), f32)
        for e0 in range(0, Ep, ep_blk):
            m = (pres_c[e0 : e0 + ep_blk] > 0) & (pos_c[e0 : e0 + ep_blk] == u_lane)
            acc_id = acc_id + jnp.sum(
                jnp.where(m, id_c[e0 : e0 + ep_blk], 0.0), axis=0, keepdims=True
            )
            acc_cnt = acc_cnt + jnp.sum(
                jnp.where(m, cnt_c[e0 : e0 + ep_blk], 0.0), axis=0, keepdims=True
            )
            acc_off = acc_off + jnp.sum(
                jnp.where(m, off_c[e0 : e0 + ep_blk], 0.0), axis=0, keepdims=True
            )
        rv[b : b + 1, :] = acc_id.astype(i32)
        rv[NB + b : NB + b + 1, :] = acc_cnt.astype(i32)
        rv[2 * NB + b : 2 * NB + b + 1, :] = acc_off.astype(i32)
    n_u = jnp.sum(jnp.where(present, 1, 0), axis=1, keepdims=True)
    rv[4 * NB : 4 * NB + 1, :] = jnp.broadcast_to(n_u, (1, LANE))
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
    PT = RT * K

    def _tile_dest_and_run(t, running):
        ids, _ = tile_ids(t)
        col_e = jnp.concatenate([ids[:, kk : kk + 1] for kk in range(K)], axis=0)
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
        q_row = jax.lax.broadcasted_iota(i32, (PT, PT), 0)
        q_col = jax.lax.broadcasted_iota(i32, (PT, PT), 1)
        live_col = (q_col % RT + t * RT) < n_live
        rank = jnp.sum(
            jnp.where((q_col < q_row) & live_col, same, 0.0),
            axis=1,
            keepdims=True,
        )
        dest = (
            jnp.sum(onehot * (off_e + running), axis=1, keepdims=True) + rank
        ).astype(i32)
        next_run = running + jnp.sum(onehot, axis=0, keepdims=True)
        return dest, enc, live, next_run

    # Exact 7-bit bf16-split MXU scatter: bf16 represents all integers in [0, 256]
    # bit-exactly, so splitting enc in [0, 16383] into (enc & 127, enc >> 7) lets
    # two [NB_p, PT] @ [PT, 128] MXU dots replace NB VPU compare-and-reduce passes.
    use_mxu_perm = R * K <= 16384
    NB_p = ((NB + 7) // 8) * 8

    def perm_tile(t, carry):
        running, perm_acc = carry if use_mxu_perm else (carry, None)
        dest, enc, live, next_run = _tile_dest_and_run(t, running)
        if use_mxu_perm:
            enc_lo = jnp.bitwise_and(enc, 127).astype(bf16)
            enc_hi = jax.lax.shift_right_logical(enc, 7).astype(bf16)
            blk = jax.lax.shift_right_logical(dest, 7)
            lan = jnp.bitwise_and(dest, 127)
            blk_oh = jnp.where(
                (blk == jax.lax.broadcasted_iota(i32, (PT, NB_p), 1)) & live,
                1.0,
                0.0,
            ).astype(bf16)
            lan_hit = (lan == jax.lax.broadcasted_iota(i32, (PT, LANE), 1)) & live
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
        if route_opt >= 1:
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
        else:
            for b in range(NB):
                t_lane = jax.lax.broadcasted_iota(i32, (PT, LANE), 1) + b * LANE
                rv[3 * NB + b : 3 * NB + b + 1, :] = rv[
                    3 * NB + b : 3 * NB + b + 1, :
                ] + jnp.sum(
                    jnp.where((dest == t_lane) & live, enc, 0),
                    axis=0,
                    keepdims=True,
                )
        return next_run

    with _scope("route_perm"):
        if use_mxu_perm:
            _, perm_acc = jax.lax.fori_loop(
                0,
                NT,
                perm_tile,
                (jnp.zeros((1, Ep), f32), jnp.zeros((NB_p, LANE), f32)),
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
    if pend:
        psmr = S["smalls"].at[(l + 1) % 2]

        # Stream per-rank Hl slices so [1, H] weights and [RT, H] unpacked pad_f
        # never exceed the 64-vreg budget (avoids ~50% VSTORE:SPILL in _fold_q).
        def _fold_lhs(rs, t):
            for d in range(c.tp):
                cs = pl.ds(d * Hl, Hl)
                out_d = (
                    psmr[SMALL["ffn_alpha"] : SMALL["ffn_alpha"] + 1, cs]
                    * S["h_stream"][rs, cs]
                    * smr[SMALL["pre_attn_w"] : SMALL["pre_attn_w"] + 1, cs]
                ).astype(bf16)
                if lhs_3d:
                    S["lhs"][d, rs] = out_d
                else:
                    S["lhs"][rs, cs] = out_d

        vpads_tiles(_fold_lhs)
        for d in range(c.tp):
            cs = pl.ds(d * Hl, Hl)
            fv_d = (
                psmr[SMALL["ffn_beta"] : SMALL["ffn_beta"] + 1, cs]
                * psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                * smr[SMALL["pre_attn_w"] : SMALL["pre_attn_w"] + 1, cs]
            )
            if S["fold_v"].ndim == 3:
                S["fold_v"][d] = fv_d
            else:
                S["fold_v"][0:1, cs] = fv_d
        wait_block, finish = f_blocks()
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
                    tiled_fold_lhs("pad_f"),
                    acc0_refs={"wqkvg": S["acc"]},
                    acc1_refs={
                        "wqkvg": tuple(
                            ys_f32.at[ni, :, pl.ds(0, tn_q)] for ni in range(nn_q)
                        )
                    },
                    row_chunk=128 if R >= 256 else 0,
                )
            elif c.tile_loops:
                acc_q1 = ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    wait_block,
                    tiled_fold_lhs("pad_f", split_pair=True),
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
        finish()

        def _stream_fold_q_scales(rs):
            ss_f = jnp.zeros((RT, LANE), f32)
            for d in range(c.tp):
                cs = pl.ds(d * Hl, Hl)
                pfw_d = psmr[SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cs]
                y_d = _unpack_hl(S["pad_f"][d, rs], c, for_rs=False) * pfw_d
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
                y_d = _unpack_hl(S["pad_f"][d, rs], c, for_rs=False) * pfw_d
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

            def _fold_q(rs, t):
                s_f, r_inv = _stream_fold_q_scales(rs)
                for ni in range(nn_q):
                    c_sl = pl.ds(ni * tn_q, tn_q)
                    sc_ni = smr[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, c_sl]
                    S["acc"][rs, c_sl] = (
                        r_inv
                        * (S["acc"][rs, c_sl] + s_f * ys_f32[ni, rs, pl.ds(0, tn_q)])
                        * sc_ni
                    )

            for_tiles(_fold_q)
        elif c.tile_loops:
            # per-row scales from one loop; the partial sums combine as values after it
            def _fold_q(rs, t):
                s_f, r_inv = _stream_fold_q_scales(rs)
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
                    row_chunk=128 if R >= 256 else 0,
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

    qkv_xpose = bool(
        int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_QKV_XPOSE", "1")) >= 1
        and c.kv_sal
        and hd == 64
        and hq % 2 == 0
        and hkv == 2
        and R >= 64
        and R % 64 == 0
    )
    if qkv_xpose:
        B_qx = LANE if R % LANE == 0 else 64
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

        def _pad_b(x):
            return _pad_rows(x, B_qx)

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
                vv_b = S["acc"][rs_b, pl.ds(qd + kd, LANE)]
                vq_t = jnp.transpose(_pad_rows(vv_b, blk_rows)).astype(c.kv_dtype)
                S["kv_row"][pl.ds(w_hd, w_hd), rs_b] = pltpu.bitcast(
                    vq_t[:hd], jnp.uint32
                )[:, :blk_rows]
                S["kv_row"][pl.ds(3 * w_hd, w_hd), rs_b] = pltpu.bitcast(
                    vq_t[hd:], jnp.uint32
                )[:, :blk_rows]
                S["vb_s"][rs_b] = vv_b.astype(c.kv_dtype).astype(bf16).astype(f32)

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
        else:
            jax.lax.cond(
                use_rope,
                lambda: _run_qkv_xpose(True),
                lambda: _run_qkv_xpose(False),
            )

        @pl.when(n_live < R)
        def _zero_attn_buf():
            z_rt = jnp.zeros((RT, qd), f32)

            def _z(rows, t):
                S["attn_buf"][rows] = z_rt

            for_tiles(_z)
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

    mr_mv = min(R, c.mv_rows)
    use_tiled_fp8 = bool(
        ep is None
        and c.tiled_vmem_pads
        and int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_DENSE_FP8", "0")) >= 1
        and mr_mv >= 32
        and mr_mv % 32 == 0
    )
    lhs_o = S["lhs"].at[0] if lhs_3d else S["lhs"]
    if qkv_xpose:

        def _o_in_block(rb_i, carry):
            rs_b = pl.ds(pl.multiple_of(rb_i * B_qx, B_qx), B_qx)
            if use_tiled_fp8:
                am_b = jnp.zeros((B_qx, LANE), f32)
                for p in range(hq // 2):
                    cs_p = pl.ds(p * LANE, LANE)
                    a_t = jnp.transpose(_pad_b(S["attn_buf"][rs_b, cs_p]))
                    sq = a_t * a_t
                    s0 = jax.lax.rsqrt(
                        jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps
                    )
                    s1 = jax.lax.rsqrt(
                        jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps
                    )
                    y_t = jnp.concatenate([a_t[:hd] * s0, a_t[hd:] * s1], axis=0)
                    attn_p = jnp.transpose(y_t)[:B_qx].astype(bf16).astype(f32)
                    og_p = S["acc"][rs_b, pl.ds(qd + 2 * kd + p * LANE, LANE)]
                    o_p = jax.nn.sigmoid(og_p.astype(bf16).astype(f32)) * attn_p
                    S["attn_buf"][rs_b, cs_p] = o_p
                    am_b = jnp.maximum(am_b, jnp.abs(o_p))
                am = jnp.max(am_b, axis=1, keepdims=True)
                o_sc = jnp.where(
                    am == 0, jnp.zeros_like(am), am * jnp.float32(1.0 / 448.0)
                )
                o_inv = jnp.where(
                    am == 0,
                    jnp.zeros_like(am),
                    jnp.float32(448.0) / jnp.maximum(am, jnp.float32(1e-30)),
                )
                S["wsel_v"][rs_b] = jnp.broadcast_to(o_sc, (B_qx, LANE))
                for p in range(hq // 2):
                    cs_p = pl.ds(p * LANE, LANE)
                    lhs_o[rs_b, cs_p] = (S["attn_buf"][rs_b, cs_p] * o_inv).astype(bf16)
            elif hq % 4 == 0:

                def _o_pair2(u, c_):
                    p0 = pl.multiple_of(u * (2 * LANE), LANE)
                    cs0 = pl.ds(p0, LANE)
                    cs1 = pl.ds(p0 + LANE, LANE)
                    a0 = jnp.transpose(_pad_b(S["attn_buf"][rs_b, cs0]))
                    a1 = jnp.transpose(_pad_b(S["attn_buf"][rs_b, cs1]))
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
                    attn0 = jnp.transpose(y0)[:B_qx].astype(bf16).astype(f32)
                    attn1 = jnp.transpose(y1)[:B_qx].astype(bf16).astype(f32)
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
                    a_t = jnp.transpose(_pad_b(S["attn_buf"][rs_b, cs_p]))
                    sq = a_t * a_t
                    s0 = jax.lax.rsqrt(
                        jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps
                    )
                    s1 = jax.lax.rsqrt(
                        jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps
                    )
                    y_t = jnp.concatenate([a_t[:hd] * s0, a_t[hd:] * s1], axis=0)
                    attn_p = jnp.transpose(y_t)[:B_qx].astype(bf16).astype(f32)
                    og_p = S["acc"][rs_b, pl.ds(qd + 2 * kd + p0, LANE)]
                    lhs_o[rs_b, cs_p] = (
                        jax.nn.sigmoid(og_p.astype(bf16).astype(f32)) * attn_p
                    ).astype(bf16)
                    return c_

                jax.lax.fori_loop(0, hq // 2, _o_pair1, 0)
            return carry

        if R // B_qx == 1:
            _o_in_block(0, 0)
        else:
            jax.lax.fori_loop(0, R // B_qx, _o_in_block, 0)
    elif (c.ex_opt or c.tiled_vmem_pads) and R <= c.untiled_max_rows:
        attn_all = (
            _heads_rms(S["attn_buf"][...], hq, hd, c.rms_eps).astype(bf16).astype(f32)
        )
        og_all = S["acc"][:, pl.ds(qd + 2 * kd, qd)]
        o_in = jax.nn.sigmoid(og_all.astype(bf16).astype(f32)) * attn_all
        if use_tiled_fp8:
            o_sc_vals, o_sc = _scale_fp8_range(o_in)
            lhs_o[:, pl.ds(0, qd)] = o_sc_vals.astype(bf16)
            S["wsel_v"][...] = jnp.broadcast_to(o_sc, (R, LANE))
        else:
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
            if use_tiled_fp8:
                o_sc_vals, o_sc = _scale_fp8_range(o_in)
                lhs_o[rows, pl.ds(0, qd)] = o_sc_vals.astype(bf16)
                S["wsel_v"][rows] = jnp.broadcast_to(o_sc, (RT, LANE))
            else:
                lhs_o[rows, pl.ds(0, qd)] = o_in.astype(bf16)

        for_tiles(o_in_tile)
    if ep is not None:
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

    def o_pair_cp(b):
        return pltpu.make_async_remote_copy(
            src_ref=obuf.at[b],
            dst_ref=S["pad_o_rs"].at[b],
            send_sem=S["pair_ssems"].at[6],
            recv_sem=S["pair_rsems"].at[6],
            device_id=(jnp.bitwise_xor(me, 1),),
        )

    pipe_pair_o_rs = bool(
        use_pair_o_rs
        and int(os.environ.get("SGLANG_TPU_MUSE_MK_EXP_PIPE_ORS", "1")) >= 1
    )
    core_o = me % 2
    chip_o = me // 2

    def o_pair_cross_rc(s, peer):
        return rcopy(
            obuf.at[s],
            S["pad_o_rs"].at[4 + chip_o],
            peer,
            "o_rs",
            send_kind=ors_kinds[s],
        )

    o_rs_w = hl_words(c, for_rs=True)
    tile_ors_pack = bool(
        c.combine_loop and (R > 64 or (R == 64 and coll_fp8_mode() >= 2))
    )

    def o_ship(ni, m):
        if pipe_pair_o_rs:
            s = ni // 2
            if ni % 2 == 0:
                if tile_ors_pack:

                    def _pack_t(rs, t, s=s):
                        obuf.at[s][rs] = _pack_hl(
                            S["acc"][rs, pl.ds(0, Hl)], c, for_rs=True
                        )

                    vpads_tiles(_pack_t)
                else:
                    obuf[s] = _pack_hl(S["acc"][:, pl.ds(0, Hl)], c, for_rs=True)
                o_pair_cp(s).start()
            else:
                o_pair_cp(s).wait()
                dst_ref = S["pad_o_rs"].at[4 + chip_o] if s == 3 else obuf.at[s]
                if tile_ors_pack:

                    def _sum_t(rs, t, s=s, dst_ref=dst_ref):
                        mine = S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32)
                        dst_ref[rs] = _pack_hl(
                            mine + _unpack_hl(S["pad_o_rs"][s, rs], c, for_rs=True),
                            c,
                            for_rs=True,
                        )

                    vpads_tiles(_sum_t)
                else:
                    mine = S["acc"][:, pl.ds(0, Hl)].astype(bf16).astype(f32)
                    dst_ref[...] = _pack_hl(
                        mine + _unpack_hl(S["pad_o_rs"][s], c, for_rs=True),
                        c,
                        for_rs=True,
                    )
                if s < 3:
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
        mv_tiled(l, "wo", nxt, smr, col_off=lambda ni: 0, on_col=o_ship)
    with _scope("o_allreduce"):
        if use_pair_o_rs:
            if pipe_pair_o_rs:
                for s in range(3):
                    o_pair_cross_rc(s, ws.phys_col("wo", 2 * s + 1)).wait_send()
                for d in (1, 2, 3):
                    rcopy(
                        obuf.at[0],
                        S["pad_o_rs"].at[4 + chip_o],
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
                    cp.wait_send()
                for cp in ors_cps:
                    cp.wait_recv()

            def _tile(rs, t):
                mine = _unpack_hl(S["pad_o_rs"][4, rs], c, for_rs=True)
                for d in range(5, 8):
                    mine = mine + _unpack_hl(S["pad_o_rs"][d, rs], c, for_rs=True)
                S["o_send"][rs] = _pack_hl(mine, c, for_rs=False)
                if c.pipe_ag:
                    hag_start("o_ag", S["o_send"], S["pad_o_ag"], t, S["oag_tsems"])

            vpads_tiles(_tile)
            if c.pipe_ag:
                pass  # sent per tile above
            elif c.fold_o:
                coll.all_gather_blocks_start("o_ag", S["o_send"], me, S["o_rsems"])
            else:
                with _scope("o_ag"):
                    coll.all_gather("o_ag", S["o_send"], me)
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

            if c.tiled_vmem_pads:

                def _tile(rs, t):
                    mine = _unpack_hl(S["pad_o_rs"][0, rs], c, for_rs=True)
                    for d in range(1, c.tp):
                        mine = mine + _unpack_hl(S["pad_o_rs"][d, rs], c, for_rs=True)
                    S["o_send"][rs] = _pack_hl(mine, c, for_rs=False)
                    if c.pipe_ag:
                        hag_start(
                            "o_ag",
                            S["o_send"],
                            S["pad_o_ag"],
                            t,
                            S["oag_tsems"],
                        )

                vpads_tiles(_tile)
                if c.pipe_ag:
                    pass  # sent per tile above
                elif c.fold_o:
                    coll.all_gather_blocks_start("o_ag", S["o_send"], me, S["o_rsems"])
                else:
                    with _scope("o_ag"):
                        coll.all_gather("o_ag", S["o_send"], me)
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
