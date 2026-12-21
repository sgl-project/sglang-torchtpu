# SPDX-License-Identifier: Apache-2.0
"""Expert routing tables: distinct experts and their (row, slot) groups."""

import jax
import jax.numpy as jnp

from sglang_tpu.megakernels.muse_megakernel.common.consts import LANE


def _route_table(
    ids_list, n_live, K, Ep, NB, pair_key, n_keys, split=0, on_early_uniq=None
):
    """vec_route table ``[route_rows, LANE]`` int32 from per-slot expert ids ``K x [R, 1]``.

    Distinct experts are ordered by (the smallest ``pair_key`` [P, 1] of their
    pairs, id), pair
    q = k*R + r. Rows ``[f*NB, (f+1)*NB)`` hold field f: 0 experts, 1 their live
    (row, slot)
    counts, 2 offsets into field 3, 3 pairs as ``row * K + slot`` grouped by
    expert; row 4*NB
    the distinct count; row 4*NB+1 lane b the experts whose key is <= b. With
    ``split``, experts of more than ``split`` pairs sort after the others of their
    key, and row 4*NB+2 lane b counts the experts before key b's large ones.
    Prefix sums run on the MXU (0/1 and counts <= R*K are exact in bf16, summed in
    f32).
    """
    R = ids_list[0].shape[0]
    P = R * K
    f32 = jnp.float32
    if P <= LANE and NB == 1:
        # Small-batch path (R <= 16, P <= 128): deduplicate and sort directly over the
        # [P, P] active-pair matrix instead of [Ep, Ep], using pure vertical sublane
        # reductions (axis=0) and tile-aligned [LANE, LANE] transposes with zero MXU
        # or cross-lane XLU reductions.
        col_e = jnp.concatenate(ids_list, axis=0)  # [P, 1] int32
        q_iota = jax.lax.broadcasted_iota(jnp.int32, (P, 1), 0)
        r_of, k_of = q_iota % R, q_iota // R
        enc_col = (r_of * K + k_of).astype(f32)
        live_col = (r_of < n_live).astype(f32)
        pk_col = pair_key.astype(f32)
        in_cols = jnp.concatenate(
            [
                col_e.astype(f32),
                live_col,
                pk_col,
                enc_col,
                jnp.zeros((P, LANE - 4), f32),
            ],
            axis=1,
        )
        if P < LANE:
            in_cols = jnp.concatenate(
                [in_cols, jnp.zeros((LANE - P, LANE), f32)], axis=0
            )
        in_rows = jnp.transpose(in_cols)  # [LANE, LANE]
        row_e = in_rows[0:1, :P]
        live_row = in_rows[1:2, :P]

        same = (col_e.astype(f32) == row_e) & (live_col > 0) & (live_row > 0)  # [P, P]
        cnt_row = jnp.sum(jnp.where(same, 1.0, 0.0), axis=0, keepdims=True)
        q_row = jax.lax.broadcasted_iota(jnp.int32, (P, P), 0)
        q_col = jax.lax.broadcasted_iota(jnp.int32, (P, P), 1)
        rank_row = jnp.sum(
            jnp.where(same & (q_row < q_col), 1.0, 0.0), axis=0, keepdims=True
        )
        rep_row = (live_row > 0) & (rank_row == 0)
        big = float(n_keys + 1)
        key_row = jnp.min(jnp.where(same, pk_col, big), axis=0, keepdims=True)
        mult = 2 if split else 1
        if split:
            key_row = 2 * key_row + jnp.where(cnt_row > split, 1.0, 0.0)

        mid_rows = jnp.concatenate(
            [key_row, row_e, cnt_row, jnp.where(rep_row, 1.0, 0.0)], axis=0
        )
        if P < LANE:
            mid_rows = jnp.concatenate(
                [mid_rows, jnp.zeros((4, LANE - P), f32)], axis=1
            )
        mid_t = jnp.transpose(
            jnp.concatenate([mid_rows, jnp.zeros((LANE - 4, LANE), f32)], axis=0)
        )[:P]
        key_c, e_c, cnt_c, rep_c = (
            mid_t[:, 0:1],
            mid_t[:, 1:2],
            mid_t[:, 2:3],
            mid_t[:, 3:4],
        )

        earlier = (rep_c > 0) & (
            (key_c < key_row) | ((key_c == key_row) & (e_c < row_e))
        )
        pos_row = jnp.sum(jnp.where(earlier, 1.0, 0.0), axis=0, keepdims=True)
        off_row = jnp.sum(jnp.where(earlier, cnt_c, 0.0), axis=0, keepdims=True)
        dest_row = off_row + rank_row

        out_in = jnp.concatenate([pos_row, off_row, dest_row], axis=0)
        if P < LANE:
            out_in = jnp.concatenate([out_in, jnp.zeros((3, LANE - P), f32)], axis=1)
        out_t = jnp.transpose(
            jnp.concatenate([out_in, jnp.zeros((LANE - 3, LANE), f32)], axis=0)
        )[:P]
        pos_c = out_t[:, 0:1].astype(jnp.int32)
        off_c = out_t[:, 1:2]
        dest_c = out_t[:, 2:3].astype(jnp.int32)

        u_lane = jax.lax.broadcasted_iota(jnp.int32, (P, LANE), 1)
        m = (rep_c > 0) & (pos_c == u_lane)
        r0 = jnp.sum(jnp.where(m, e_c, 0.0), axis=0, keepdims=True).astype(jnp.int32)
        n_u = jnp.sum(jnp.where(rep_c > 0, 1, 0), axis=0, keepdims=True)
        if on_early_uniq is not None:
            # Fire early expert prologue DMAs once sorted unique IDs and n_u are ready,
            # overlapping them with r1..r3, blk_end/blk_mid, wk_s, pool_ag, and ex_setup.
            on_early_uniq(r0, jnp.broadcast_to(n_u, (1, LANE)))
        r1 = jnp.sum(jnp.where(m, cnt_c, 0.0), axis=0, keepdims=True).astype(jnp.int32)
        r2 = jnp.sum(jnp.where(m, off_c, 0.0), axis=0, keepdims=True).astype(jnp.int32)
        r3 = jnp.sum(
            jnp.where(
                (dest_c == u_lane) & (live_col > 0), enc_col.astype(jnp.int32), 0
            ),
            axis=0,
            keepdims=True,
        )
        b_lane = u_lane.astype(f32)
        blk_end = jnp.sum(
            jnp.where((rep_c > 0) & (key_c <= mult * b_lane + mult - 1), 1, 0),
            axis=0,
            keepdims=True,
        )
        tail = [jnp.broadcast_to(n_u, (1, LANE)), blk_end]
        if split:
            tail.append(
                jnp.sum(
                    jnp.where((rep_c > 0) & (key_c <= 2 * b_lane), 1, 0),
                    axis=0,
                    keepdims=True,
                )
            )
        n_rows = -(-(4 * NB + len(tail)) // 8) * 8
        return jnp.concatenate(
            [r0, r1, r2, r3]
            + tail
            + [jnp.zeros((n_rows - 4 * NB - len(tail), LANE), jnp.int32)],
            axis=0,
        )

    col_e = jnp.concatenate(ids_list, axis=0)  # [P, 1]
    q_iota = jax.lax.broadcasted_iota(jnp.int32, (P, 1), 0)
    r_of, k_of = q_iota % R, q_iota // R
    enc = r_of * K + k_of
    live = r_of < n_live
    e_lane = jax.lax.broadcasted_iota(jnp.int32, (P, Ep), 1)
    hit = (col_e == e_lane) & live  # [P, Ep]
    onehot = jnp.where(hit, 1.0, 0.0)
    count = jnp.sum(onehot, axis=0, keepdims=True)  # [1, Ep]
    present = count > 0
    big = float(n_keys + 1)
    key = jnp.min(
        jnp.where(hit, pair_key.astype(f32), big), axis=0, keepdims=True
    )  # [1, Ep]
    mult = 2 if split else 1
    if split:
        key = 2 * key + jnp.where(count > split, 1.0, 0.0)
    e_row = jax.lax.broadcasted_iota(jnp.int32, (1, Ep), 1).astype(f32)
    # per-expert values as columns, padded to a lane tile so the transpose is tile-aligned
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
    # along axis=0 (pure VALU, zero cross-lane XLU reductions, zero spills).
    ec_blk = 64 if Ep % 64 == 0 else Ep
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
    pos_c = po_cols[:, 0:1].astype(jnp.int32)
    off_c = po_cols[:, 1:2]
    # each pair's rank among the earlier live pairs of its expert
    same = jax.lax.dot_general(
        onehot.astype(jnp.bfloat16),
        onehot.astype(jnp.bfloat16),
        (((1,), (1,)), ((), ())),
        preferred_element_type=f32,
    )  # [P, P]
    q_row = jax.lax.broadcasted_iota(jnp.int32, (P, P), 0)
    q_col = jax.lax.broadcasted_iota(jnp.int32, (P, P), 1)
    live_col = (q_col % R) < n_live
    rank = jnp.sum(
        jnp.where((q_col < q_row) & live_col, same, 0.0), axis=1, keepdims=True
    )
    dest = (jnp.sum(onehot * off_e, axis=1, keepdims=True) + rank).astype(jnp.int32)
    rows = [None] * (4 * NB)
    ep_blk = LANE if Ep % LANE == 0 else Ep
    for b in range(NB):
        u_lane = jax.lax.broadcasted_iota(jnp.int32, (ep_blk, LANE), 1) + b * LANE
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
        rows[b] = acc_id.astype(jnp.int32)
        rows[NB + b] = acc_cnt.astype(jnp.int32)
        rows[2 * NB + b] = acc_off.astype(jnp.int32)
        t_lane = jax.lax.broadcasted_iota(jnp.int32, (P, LANE), 1) + b * LANE
        rows[3 * NB + b] = jnp.sum(
            jnp.where((dest == t_lane) & live, enc, 0), axis=0, keepdims=True
        )
    n_u = jnp.sum(jnp.where(pres_c > 0, 1, 0), axis=0, keepdims=True)
    b_lane = jax.lax.broadcasted_iota(jnp.int32, (Ep, LANE), 1).astype(f32)
    blk_end = jnp.sum(
        jnp.where((pres_c > 0) & (key_c <= mult * b_lane + mult - 1), 1, 0),
        axis=0,
        keepdims=True,
    )
    tail = [jnp.broadcast_to(n_u, (1, LANE)), blk_end]
    if split:
        tail.append(
            jnp.sum(
                jnp.where((pres_c > 0) & (key_c <= 2 * b_lane), 1, 0),
                axis=0,
                keepdims=True,
            )
        )
    n_rows = -(-(4 * NB + len(tail)) // 8) * 8
    return jnp.concatenate(
        rows + tail + [jnp.zeros((n_rows - 4 * NB - len(tail), LANE), jnp.int32)],
        axis=0,
    )
