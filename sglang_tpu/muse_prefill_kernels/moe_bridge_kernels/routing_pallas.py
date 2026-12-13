# SPDX-License-Identifier: Apache-2.0
"""Zero-sort Pallas VMEM+MXU routing kernels for Muse Spark prefill MoE."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANE = 128


def _compact_keys_cfg(
    *, t_global: int, topk: int, ep_size: int, num_local_experts: int
) -> dict:
    """Resolve static tiling config for compact local packed key extraction."""
    n_flat = t_global * topk
    n_macro = n_flat // (LANE * LANE)
    out_mid_rows = 512 if n_macro <= 16 else (1024 if n_macro <= 32 else 2048)
    r_keep1 = min(64, (out_mid_rows // n_macro) & ~7)
    assert r_keep1 >= 24 and r_keep1 % 8 == 0
    n_stage2_blks = out_mid_rows // LANE
    macros_per_blk = (
        n_macro // n_stage2_blks
        if (
            n_macro % n_stage2_blks == 0
            and (n_macro // n_stage2_blks) * r_keep1 <= LANE
        )
        else 0
    )
    out32_rows = (
        128
        if (n_flat // ep_size) <= 12288
        else (512 if (ep_size == 16 and n_macro == 32) else (256 if n_macro <= 32 else 1024))
    )
    if out32_rows == 128 and (n_macro * 32) <= 128:
        r_keep1 = 32
    if ep_size == 16 and n_macro == 8:
        out32_rows = 256
        r_keep1 = 32
    r_keep2 = out32_rows // n_stage2_blks
    assert r_keep2 % 8 == 0
    direct_out32 = (n_macro * r_keep1) <= out32_rows
    use_spiral_s2 = bool(out32_rows == 128 and not direct_out32)
    use_sc1d_s2 = bool(
        not use_spiral_s2
        and not direct_out32
        and ep_size >= 16
        and r_keep2 <= 120
        and (2 * n_macro * LANE <= ep_size * n_stage2_blks * r_keep2)
    )
    tok_bits = max(1, (t_global - 1).bit_length())
    chunk_size = t_global // ep_size
    sentinel_py = int(num_local_experts) << tok_bits
    return {
        "n_macro": n_macro,
        "out_mid_rows": out_mid_rows,
        "r_keep1": r_keep1,
        "n_stage2_blks": n_stage2_blks,
        "macros_per_blk": macros_per_blk,
        "out32_rows": out32_rows,
        "r_keep2": r_keep2,
        "direct_out32": direct_out32,
        "use_spiral_s2": use_spiral_s2,
        "use_sc1d_s2": use_sc1d_s2,
        "tok_bits": tok_bits,
        "chunk_size": chunk_size,
        "sentinel_py": sentinel_py,
    }


def _emit_compact_keys_kernel_body(
    *,
    go,
    me,
    g_ref,
    out32_ref,
    out_mid_ref,
    flag_out_ref,
    cfg: dict,
    ep_size: int,
    num_local_experts: int,
    rotate_rs: bool,
) -> None:
    """Compact active local packed keys from `g_ref` into `out32_ref` / `out_mid_ref`."""
    n_macro = cfg["n_macro"]
    out_mid_rows = cfg["out_mid_rows"]
    r_keep1 = cfg["r_keep1"]
    n_stage2_blks = cfg["n_stage2_blks"]
    macros_per_blk = cfg["macros_per_blk"]
    out32_rows = cfg["out32_rows"]
    r_keep2 = cfg["r_keep2"]
    direct_out32 = cfg["direct_out32"]
    use_spiral_s2 = cfg["use_spiral_s2"]
    use_sc1d_s2 = cfg["use_sc1d_s2"]
    tok_bits = cfg["tok_bits"]
    chunk_size = cfg["chunk_size"]
    sentinel_py = cfg["sentinel_py"]

    if ep_size in (8, 16):
        r8_c = lax.broadcasted_iota(jnp.int32, (8, LANE), 0)
        z8_c = jnp.zeros((8, LANE), dtype=jnp.int32)

        def _shift_up_tiles(tiles, sh: int):
            if sh < 8:
                rolled = [pltpu.roll(t, 8 - sh, axis=0) for t in tiles]
                in_tile = r8_c < jnp.int32(8 - sh)
                return [
                    jnp.where(in_tile, rolled[i], rolled[i + 1] if i < 15 else z8_c)
                    for i in range(16)
                ]
            k_t = sh // 8
            return [tiles[i + k_t] if (i + k_t) < 16 else z8_c for i in range(16)]

        def _compact_axis0(val, sentinel_v, row_128, l_128_fp8):
            is_act = val < sentinel_v
            dst_row = jnp.matmul(
                l_128_fp8,
                is_act.astype(jnp.float8_e4m3fn),
                preferred_element_type=jnp.float32,
            ).astype(jnp.int32)
            delta_r = jnp.where(is_act, row_128 - dst_row, jnp.int32(0))
            if sentinel_py < (1 << 24):
                state = lax.shift_left(delta_r, jnp.int32(24)) | val
                tiles = [state[pl.ds(i * 8, 8), :] for i in range(16)]
                for sh in (1, 2, 4, 8, 16, 32, 64):
                    mask_bit = jnp.int32(sh << 24)
                    r_tiles = _shift_up_tiles(tiles, sh)
                    nt = []
                    _k_t = (sh // 8) if sh >= 8 else 0
                    for i in range(16):
                        st = tiles[i]
                        mv = (st & mask_bit) != 0
                        if sh >= 8 and (i + _k_t) >= 16:
                            nt.append(jnp.where(mv, sentinel_v, st))
                        else:
                            rst = r_tiles[i]
                            rmv = (rst & mask_bit) != 0
                            nt.append(jnp.where(rmv, rst, jnp.where(mv, sentinel_v, st)))
                    tiles = nt
                return jnp.concatenate(tiles, axis=0) & jnp.int32(0xFFFFFF)
            v_tiles = [val[pl.ds(i * 8, 8), :] for i in range(16)]
            d_tiles = [delta_r[pl.ds(i * 8, 8), :] for i in range(16)]
            for sh in (1, 2, 4, 8, 16, 32, 64):
                rv_tiles = _shift_up_tiles(v_tiles, sh)
                rd_tiles = _shift_up_tiles(d_tiles, sh)
                nv = []
                nd = []
                for i in range(16):
                    v_i = v_tiles[i]
                    d_i = d_tiles[i]
                    rv_i = rv_tiles[i]
                    rd_i = rd_tiles[i]
                    mv = (d_i & sh) != 0
                    rmv = (rd_i & sh) != 0
                    nv.append(jnp.where(rmv, rv_i, jnp.where(mv, sentinel_v, v_i)))
                    if sh < 64:
                        nd.append(jnp.where(rmv, rd_i, jnp.where(mv, jnp.int32(0), d_i)))
                v_tiles = nv
                if sh < 64:
                    d_tiles = nd
            return jnp.concatenate(v_tiles, axis=0)
    else:
        def _compact_axis0(val, sentinel_v, row_128, l_128_fp8):
            is_act = val < sentinel_v
            dst_row = jnp.matmul(
                l_128_fp8,
                is_act.astype(jnp.float8_e4m3fn),
                preferred_element_type=jnp.float32,
            ).astype(jnp.int32)
            delta_r = jnp.where(is_act, row_128 - dst_row, jnp.int32(0))
            if sentinel_py < (1 << 24):
                state = lax.shift_left(delta_r, jnp.int32(24)) | val
                for sh in (1, 2, 4, 8, 16, 32, 64):
                    r_state = jnp.roll(state, -sh, axis=0)
                    mask_bit = jnp.int32(sh << 24)
                    move = (state & mask_bit) != 0
                    r_move = (r_state & mask_bit) != 0
                    state = jnp.where(r_move, r_state, jnp.where(move, sentinel_v, state))
                return state & jnp.int32(0xFFFFFF)
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_val = jnp.roll(val, -sh, axis=0)
                r_delta = jnp.roll(delta_r, -sh, axis=0)
                move = (delta_r & sh) != 0
                r_move = (r_delta & sh) != 0
                val = jnp.where(r_move, r_val, jnp.where(move, sentinel_v, val))
                if sh < 64:
                    delta_r = jnp.where(
                        r_move, r_delta, jnp.where(move, jnp.int32(0), delta_r)
                    )
            return val
    def _compact_128x128(val, sentinel_v, rot_idx, row_128, l_128_fp8):
        val = _compact_axis0(val.T, sentinel_v, row_128, l_128_fp8).T
        val = jnp.take_along_axis(val, rot_idx, axis=1)
        return _compact_axis0(val, sentinel_v, row_128, l_128_fp8)

    def _compact_128x128_spiral(
        val, sentinel_v, row_128, lane_128, l_128_fp8, u_128_bf16
    ):
        vt = val.T
        is_act_t = vt < sentinel_v
        dst_t = jnp.matmul(
            l_128_fp8,
            is_act_t.astype(jnp.float8_e4m3fn),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        row_cnt_1 = dst_t[LANE - 1 : LANE, :] + is_act_t[LANE - 1 : LANE, :].astype(
            jnp.int32
        )
        delta_t = jnp.where(is_act_t, row_128 - dst_t, jnp.int32(0))
        if sentinel_py < (1 << 24):
            state = lax.shift_left(delta_t, jnp.int32(24)) | vt
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_state = jnp.roll(state, -sh, axis=0)
                mask_bit = jnp.int32(sh << 24)
                move = (state & mask_bit) != 0
                r_move = (r_state & mask_bit) != 0
                state = jnp.where(
                    r_move, r_state, jnp.where(move, sentinel_v, state)
                )
            val = (state & jnp.int32(0xFFFFFF)).T
        else:
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_val = jnp.roll(vt, -sh, axis=0)
                r_delta = jnp.roll(delta_t, -sh, axis=0)
                move = (delta_t & sh) != 0
                r_move = (r_delta & sh) != 0
                vt = jnp.where(r_move, r_val, jnp.where(move, sentinel_v, vt))
                if sh < 64:
                    delta_t = jnp.where(
                        r_move, r_delta, jnp.where(move, jnp.int32(0), delta_t)
                    )
            val = vt.T
        start_c_8 = jnp.matmul(
            jnp.broadcast_to(row_cnt_1, (8, LANE)).astype(jnp.bfloat16),
            u_128_bf16,
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        start_c_col = jnp.broadcast_to(start_c_8[:1, :].T, (LANE, LANE))
        rot_spiral = (lane_128 - start_c_col) & jnp.int32(127)
        val = jnp.take_along_axis(val, rot_spiral, axis=1)
        return _compact_axis0(val, sentinel_v, row_128, l_128_fp8)

    sentinel = jnp.int32(sentinel_py)
    lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
    row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
    l_128_fp8 = (row_128 > lane_128).astype(jnp.float8_e4m3fn)
    u_128_bf16 = (row_128 < lane_128).astype(jnp.bfloat16) if use_spiral_s2 else None
    def _make_rot_idx():
        return (lane_128 - ((row_128 * jnp.int32(17)) & jnp.int32(127))) & jnp.int32(127)
    _j_slice = lax.shift_right_logical(row_128, jnp.int32(3))
    _in_macro_tok = (row_128 & jnp.int32(7)) * jnp.int32(
        16
    ) + lax.shift_right_logical(lane_128, jnp.int32(3))
    _fast_rot = bool(rotate_rs and ep_size in (8, 16) and (16 % ep_size == 0))
    if _fast_rot:
        _slices_per_chip = 16 // ep_size
        _sp_shift = _slices_per_chip.bit_length() - 1
        _orig_c = lax.shift_right_logical(_j_slice, jnp.int32(_sp_shift))
        _rot_c = (_orig_c + jnp.int32(ep_size - 1) - me) & jnp.int32(ep_size - 1)
        _sub_j = _j_slice & jnp.int32(_slices_per_chip - 1)
        chunk_base_tok = (
            _rot_c * jnp.int32(chunk_size)
            + _sub_j * jnp.int32(n_macro * 128)
            + _in_macro_tok
        )
    else:
        chunk_base_tok = _j_slice * jnp.int32(n_macro * 128) + _in_macro_tok

    if not direct_out32:
        if macros_per_blk > 0:
            used_per_blk = macros_per_blk * r_keep1
            if used_per_blk < LANE:
                sentinel_pad = jnp.full(
                    (LANE - used_per_blk, LANE), sentinel, dtype=jnp.int32
                )
                for b in range(n_stage2_blks):
                    out_mid_ref[
                        pl.ds(b * LANE + used_per_blk, LANE - used_per_blk), :
                    ] = sentinel_pad
        else:
            used_mid_rows = n_macro * r_keep1
            if used_mid_rows < out_mid_rows:
                out_mid_ref[
                    pl.ds(used_mid_rows, out_mid_rows - used_mid_rows), :
                ] = jnp.full(
                    (out_mid_rows - used_mid_rows, LANE),
                    sentinel,
                    dtype=jnp.int32,
                )

    def _stage1_body(m, ovf1):
        def _build_packed_blk():
            ids_blk = jnp.concatenate(
                [
                    g_ref[pl.ds(pl.multiple_of((j * n_macro + m) * 8, 8), 8), :]
                    for j in range(16)
                ],
                axis=0,
            )
            rel = ids_blk - go
            is_loc = (rel >= 0) & (rel < jnp.int32(num_local_experts))
            if _fast_rot or not rotate_rs:
                sort_tok = m * jnp.int32(128) + chunk_base_tok
            else:
                tok_id = m * jnp.int32(128) + chunk_base_tok
                chip_r = jnp.mod(
                    lax.div(tok_id, jnp.int32(chunk_size)) + (ep_size - 1) - me,
                    ep_size,
                )
                sort_tok = chip_r * jnp.int32(chunk_size) + lax.rem(
                    tok_id, jnp.int32(chunk_size)
                )
            return jnp.where(
                is_loc, lax.shift_left(rel, jnp.int32(tok_bits)) | sort_tok, sentinel
            )

        _pb_hot = _build_packed_blk()
        packed_rot = jnp.concatenate(
            [
                (
                    _pb_hot[pl.ds(j * 8, 8), :]
                    if (j & 7) == 0
                    else (pltpu.roll(_pb_hot[pl.ds(j * 8, 8), :], j & 7, axis=1) if n_macro in (8, 12, 16, 24) else jnp.roll(_pb_hot[pl.ds(j * 8, 8), :], j & 7, axis=1))
                )
                for j in range(16)
            ],
            axis=0,
        )
        comp1 = _compact_axis0(packed_rot, sentinel, row_128, l_128_fp8)
        ovf1_1d = jnp.any(comp1[r_keep1 : r_keep1 + 8, :] < sentinel)

        def _fallback_2d(_):
            pb_fb = _build_packed_blk()
            if use_spiral_s2:
                c2 = _compact_128x128_spiral(
                    pb_fb, sentinel, row_128, lane_128, l_128_fp8, u_128_bf16
                )
            else:
                c2 = _compact_128x128(
                    pb_fb, sentinel, _make_rot_idx(), row_128, l_128_fp8
                )
            return c2[:r_keep1, :], jnp.any(
                c2[r_keep1 : r_keep1 + 8, :] < sentinel
            ).astype(jnp.int32)

        kept_rows, hit_ovf = lax.cond(
            ovf1_1d,
            _fallback_2d,
            lambda _: (comp1[:r_keep1, :], jnp.int32(0)),
            operand=None,
        )
        if direct_out32:
            w32 = pl.multiple_of(m * r_keep1, 8)
            out32_ref[pl.ds(w32, r_keep1), :] = kept_rows
        else:
            if macros_per_blk > 0:
                w0 = pl.multiple_of(
                    lax.div(m, jnp.int32(macros_per_blk)) * jnp.int32(LANE)
                    + lax.rem(m, jnp.int32(macros_per_blk)) * jnp.int32(r_keep1),
                    8,
                )
            else:
                w0 = pl.multiple_of(m * r_keep1, 8)
            out_mid_ref[pl.ds(w0, r_keep1), :] = kept_rows
        return ovf1 | hit_ovf

    ovf1_any = lax.fori_loop(0, n_macro, _stage1_body, jnp.int32(0))
    if direct_out32:
        used_32 = n_macro * r_keep1
        if used_32 < out32_rows:
            out32_ref[pl.ds(used_32, out32_rows - used_32), :] = jnp.full(
                (out32_rows - used_32, LANE), sentinel, dtype=jnp.int32
            )
        ovf2_any = jnp.int32(0)
    else:

        def _stage2_body(b, ovf2):
            r0 = pl.multiple_of(b * LANE, LANE)
            blk = out_mid_ref[pl.ds(r0, LANE), :]
            if use_spiral_s2:
                comp2 = _compact_128x128_spiral(
                    blk, sentinel, row_128, lane_128, l_128_fp8, u_128_bf16
                )
                w0 = pl.multiple_of(b * r_keep2, 8)
                out32_ref[pl.ds(w0, r_keep2), :] = comp2[:r_keep2, :]
                hit_ovf2 = jnp.any(
                    comp2[r_keep2 : r_keep2 + 8, :] < sentinel
                ).astype(jnp.int32)
            elif use_sc1d_s2:
                comp1 = _compact_axis0(blk, sentinel, row_128, l_128_fp8)
                ovf2_1d = jnp.any(comp1[r_keep2 : r_keep2 + 8, :] < sentinel)

                def _fb2d(_):
                    blk_fb = out_mid_ref[pl.ds(r0, LANE), :]
                    c2 = _compact_128x128(
                        blk_fb, sentinel, _make_rot_idx(), row_128, l_128_fp8
                    )
                    return c2[:r_keep2, :], jnp.any(
                        c2[r_keep2 : r_keep2 + 8, :] < sentinel
                    ).astype(jnp.int32)

                kept2, hit_ovf2 = lax.cond(
                    ovf2_1d,
                    _fb2d,
                    lambda _: (comp1[:r_keep2, :], jnp.int32(0)),
                    operand=None,
                )
                w0 = pl.multiple_of(b * r_keep2, 8)
                out32_ref[pl.ds(w0, r_keep2), :] = kept2
            else:
                comp2 = _compact_128x128(
                    blk, sentinel, _make_rot_idx(), row_128, l_128_fp8
                )
                w0 = pl.multiple_of(b * r_keep2, 8)
                out32_ref[pl.ds(w0, r_keep2), :] = comp2[:r_keep2, :]
                hit_ovf2 = jnp.any(
                    comp2[r_keep2 : r_keep2 + 8, :] < sentinel
                ).astype(jnp.int32)
            return ovf2 | hit_ovf2

        ovf2_any = lax.fori_loop(0, n_stage2_blks, _stage2_body, jnp.int32(0))
    tier = jnp.where(
        ovf1_any != 0,
        jnp.int32(2),
        jnp.where(ovf2_any != 0, jnp.int32(1), jnp.int32(0)),
    )
    flag_out_ref[:, :] = jnp.broadcast_to(tier, (8, LANE))


def pallas_local_inv_perm_and_counts(
    local_topk_ids: jax.Array,
    global_topk_ids: jax.Array,
    go_val: jax.Array,
    my_id: jax.Array,
    *,
    ep_size: int,
    num_local_experts: int,
    total_id_buckets: int,
    has_pad_sentinel: bool = False,
    zero_local_start: bool = True,
    native_pack: bool | None = None,
    emit_compact_keys: bool = False,
    compact_rotate_rs: bool = False,
    skip_sentinel_bucket: bool = False,
    return_rank_cnts: bool = False,
    interpret: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    | tuple[
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array | tuple[jax.Array, jax.Array, jax.Array] | tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ]
):
    """Single-op Pallas VMEM+MXU kernel replacing local argsorts and 3D count broadcasts.

    Computes bit-exact:
      1. `inv_perm_c`: `int32[t_local, topk]` == `argsort(argsort(local_topk_ids.reshape(-1), stable=True))`
         (including duplicate sentinel IDs on padded rows).
      2. `group_sizes`: `int32[ep_size * num_local_experts]` (populated at `[go_val : go_val + num_local_experts]`).
      3. `group_start_arg`: `int32[2 + ep_size + num_local_experts * ep_size]` closed-form block-scatter header.
      4. `t_recv_val`: `int32[]` scalar incoming remote row count for this rank.
    """
    t_local, topk = local_topk_ids.shape
    t_global, g_topk = global_topk_ids.shape
    num_experts = ep_size * num_local_experts
    assert topk == g_topk and t_global == ep_size * t_local
    assert t_local % LANE == 0 and (t_local * topk) % LANE == 0
    assert num_local_experts <= LANE and ep_size <= LANE

    eff_id_buckets = (
        min(total_id_buckets, num_experts)
        if (skip_sentinel_bucket and has_pad_sentinel)
        else total_id_buckets
    )
    b_strips = (eff_id_buckets + LANE - 1) // LANE
    b_pad = b_strips * LANE
    n_tok_blks = t_local // LANE
    g_rows_per_chip = (t_local * topk) // LANE

    if native_pack is None:
        from sglang_tpu.envs import envs as _tpu_envs

        use_native_pack = bool(
            topk == 8
            and _tpu_envs.SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK.get()
        )
    else:
        use_native_pack = bool(native_pack and topk == 8)

    if use_native_pack:
        local_in = local_topk_ids.astype(jnp.int32).reshape(
            n_tok_blks * 8, LANE
        )
    else:
        local_in = jnp.pad(
            local_topk_ids.astype(jnp.int32), ((0, 0), (0, LANE - topk))
        )
    global_2d = global_topk_ids.astype(jnp.int32).reshape(
        ep_size * g_rows_per_chip, LANE
    )
    go_sp = go_val.reshape(-1)[0:1].astype(jnp.int32)
    me_sp = my_id.reshape(-1)[0:1].astype(jnp.int32)
    hdr_len = 2 + ep_size + num_local_experts * ep_size
    tot_hdr_need = hdr_len + (ep_size if return_rank_cnts else 0)
    hdr_strips = (tot_hdr_need + LANE - 1) // LANE
    hdr_pad_len = hdr_strips * LANE
    gs_strips = (num_experts + LANE - 1) // LANE
    gs_pad_len = gs_strips * LANE

    n_flat = t_global * topk
    do_ck = bool(
        emit_compact_keys
        and topk == 8
        and n_flat >= 65536
        and n_flat % (LANE * LANE) == 0
        and 0 < num_local_experts <= 120
    )
    ck_cfg = (
        _compact_keys_cfg(
            t_global=t_global,
            topk=topk,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
        )
        if do_ck
        else None
    )

    oh_dtype = jnp.float8_e4m3fn if topk <= 16 else jnp.bfloat16

    def _kernel(*k_refs):
        (
            go_ref,
            me_ref,
            local_pad_ref,
            global_ref,
            inv_pad_out_ref,
            gs_pad_out_ref,
            hdr_pad_out_ref,
        ) = k_refs[:7]
        if do_ck:
            assert ck_cfg is not None
            if ck_cfg["direct_out32"]:
                o32_out_ref, flag_out_ref, oh_vmem_ref = k_refs[7:10]
                o_mid_out_ref = None
            else:
                o32_out_ref, o_mid_out_ref, flag_out_ref, oh_vmem_ref = k_refs[7:11]
        else:
            o32_out_ref = o_mid_out_ref = flag_out_ref = None
            oh_vmem_ref = k_refs[7]
        go = go_ref[0]
        me = me_ref[0]
        lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
        row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        if use_native_pack:
            # Map row i = 8*t + r to token 16*r + t so concat([blk_8]*16) aligns directly
            # with 8-row VREG boundaries (0 cross-sublane broadcasts, 0 3D reshape in _pass2).
            _tok_r = (row_128 & jnp.int32(7)) * jnp.int32(16) + lax.shift_right_logical(
                row_128, jnp.int32(3)
            )
            _tok_c = (lane_128 & jnp.int32(7)) * jnp.int32(16) + lax.shift_right_logical(
                lane_128, jnp.int32(3)
            )
            l_128_oh = (_tok_r > _tok_c).astype(oh_dtype)
        else:
            l_128_oh = (row_128 > lane_128).astype(oh_dtype)
        u_128 = (row_128 < lane_128).astype(jnp.bfloat16)
        ones_128_128 = jnp.ones((LANE, LANE), dtype=jnp.bfloat16)
        if use_native_pack:
            lane_8_128 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
            tok_t_8 = lax.shift_right_logical(lane_8_128, jnp.int32(3))
            pack_mask_128 = lax.shift_right_logical(
                row_128, jnp.int32(3)
            ) == lax.shift_right_logical(lane_128, jnp.int32(3))
            _b0_m16 = (tok_t_8 & jnp.int32(1)) != 0
            _b1_m16 = (tok_t_8 & jnp.int32(2)) != 0
            _b2_m16 = (tok_t_8 & jnp.int32(4)) != 0
            _b3_m16 = (tok_t_8 & jnp.int32(8)) != 0

            def _load_cols_rows(b_idx: int):
                blk_8 = local_pad_ref[pl.ds(pl.multiple_of(b_idx * 8, 8), 8), :]
                rows_128 = jnp.concatenate([blk_8] * 16, axis=0)
                r_t = rows_128.T
                p0 = [
                    jnp.where(
                        _b0_m16,
                        r_t[pl.ds((2 * i + 1) * 8, 8), :],
                        r_t[pl.ds((2 * i) * 8, 8), :],
                    )
                    for i in range(8)
                ]
                p1 = [jnp.where(_b1_m16, p0[2 * i + 1], p0[2 * i]) for i in range(4)]
                p2 = [jnp.where(_b2_m16, p1[2 * i + 1], p1[2 * i]) for i in range(2)]
                return jnp.where(_b3_m16, p2[1], p2[0])

        # Part A: Exact VMEM+MXU counting-sort rank for `inv_perm_c` (unified FP8-MXU fori_loop).
        # Trim the trailing bucket strip to active 8-row multiples (e.g. 32 rows for 288 experts)
        # and accumulate counts in int32 before `.astype(oh_dtype).T` to eliminate fp8->i32 recasts.
        _last_rem = eff_id_buckets - (b_strips - 1) * LANE
        _last_r8 = ((_last_rem + 7) // 8) * 8
        _row_last = (
            (b_strips - 1) * LANE
            + lax.broadcasted_iota(jnp.int32, (_last_r8, LANE), 0)
            if _last_r8 < LANE
            else None
        )
        _zero_last_pad = (
            jnp.zeros((LANE - _last_r8, LANE), dtype=oh_dtype)
            if _last_r8 < LANE
            else None
        )
        init_cnts = tuple(
            jnp.zeros(
                (
                    _last_r8 if (s == b_strips - 1 and _last_r8 < LANE) else LANE,
                    LANE,
                ),
                dtype=jnp.int32,
            )
            for s in range(b_strips)
        )

        def _pass1(b, cnts_acc):
            r0 = pl.multiple_of(b * LANE, LANE)
            if use_native_pack:
                cols_src = _load_cols_rows(b)
            else:
                cols_src = local_pad_ref[pl.ds(r0, LANE), :].T
            cols_r = [cols_src[k : k + 1, :] for k in range(topk)]
            new_cnts = []
            for s in range(b_strips):
                if s == b_strips - 1 and _last_r8 < LANE:
                    oh_et = (cols_r[0] == _row_last).astype(jnp.int32)
                    for k in range(1, topk):
                        oh_et = oh_et + (cols_r[k] == _row_last).astype(jnp.int32)
                    new_cnts.append(cnts_acc[s] + oh_et)
                    oh_full = jnp.concatenate(
                        [oh_et.astype(oh_dtype), _zero_last_pad], axis=0
                    )
                    oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)] = oh_full.T
                else:
                    row_s_iota = s * LANE + row_128
                    oh_et = (cols_r[0] == row_s_iota).astype(jnp.int32)
                    for k in range(1, topk):
                        oh_et = oh_et + (cols_r[k] == row_s_iota).astype(jnp.int32)
                    # Integer counts in [0, topk] are exact in float8_e4m3fn for topk <= 16.
                    new_cnts.append(cnts_acc[s] + oh_et)
                    oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)] = oh_et.astype(
                        oh_dtype
                    ).T
            return tuple(new_cnts)

        tot_oh_et = lax.fori_loop(0, n_tok_blks, _pass1, init_cnts)
        starts_strips = []
        carry_total = jnp.zeros((8, 1), dtype=jnp.int32)
        for s in range(b_strips):
            t_et = tot_oh_et[s]
            if s == b_strips - 1 and _last_r8 < LANE:
                t_et = jnp.concatenate(
                    [t_et, jnp.zeros((LANE - _last_r8, LANE), dtype=jnp.int32)],
                    axis=0,
                )
            t_lo = (t_et & jnp.int32(127)).astype(jnp.bfloat16)
            t_hi = lax.shift_right_logical(t_et, jnp.int32(7)).astype(jnp.bfloat16)
            cnt_128 = (
                lax.shift_left(
                    jnp.matmul(
                        t_hi, ones_128_128, preferred_element_type=jnp.float32
                    ).astype(jnp.int32),
                    jnp.int32(7),
                )
                + jnp.matmul(
                    t_lo, ones_128_128, preferred_element_type=jnp.float32
                ).astype(jnp.int32)
            ).T
            cnt_s = cnt_128[:8, :]
            lo7 = (cnt_s & jnp.int32(127)).astype(jnp.bfloat16)
            hi7 = lax.shift_right_logical(cnt_s, jnp.int32(7)).astype(
                jnp.bfloat16
            )
            p_lo = jnp.matmul(
                lo7, u_128, preferred_element_type=jnp.float32
            ).astype(jnp.int32)
            p_hi = jnp.matmul(
                hi7, u_128, preferred_element_type=jnp.float32
            ).astype(jnp.int32)
            starts_strips.append(
                lax.shift_left(p_hi, jnp.int32(7)) + p_lo + carry_total
            )
            carry_total = carry_total + jnp.max(
                jnp.sum(cnt_s, axis=1, keepdims=True), axis=0, keepdims=True
            )

        if use_native_pack:
            k_mod8_8 = lane_8_128 & jnp.int32(7)

            def _pass2(b, run_strips):
                blk_8 = local_pad_ref[pl.ds(pl.multiple_of(b * 8, 8), 8), :]
                rows_128 = jnp.concatenate([blk_8] * 16, axis=0)
                r0 = pl.multiple_of(b * LANE, LANE)
                acc_128 = jnp.zeros((LANE, LANE), dtype=jnp.int32)
                next_run = []
                for s in range(b_strips):
                    oh_bs = oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)]
                    intra_s = jnp.matmul(
                        l_128_oh, oh_bs, preferred_element_type=jnp.float32
                    ).astype(jnp.int32)
                    run_s = run_strips[s]
                    rank_bs = (
                        intra_s.reshape(LANE // 8, 8, LANE) + run_s[None, :, :]
                    ).reshape(LANE, LANE)
                    rel_s = rows_128 - jnp.int32(s * LANE)
                    in_s = (rel_s >= 0) & (rel_s < LANE)
                    idx_s = jnp.where(in_s, rel_s, jnp.int32(0))
                    g_s = jnp.take_along_axis(rank_bs, idx_s, axis=1)
                    acc_128 = acc_128 + jnp.where(in_s, g_s, jnp.int32(0))
                    b_cnt_1 = intra_s[LANE - 1 : LANE, :] + oh_bs[
                        LANE - 1 : LANE, :
                    ].astype(jnp.int32)
                    next_run.append(run_s + jnp.broadcast_to(b_cnt_1, (8, LANE)))
                acc_m = jnp.where(pack_mask_128, acc_128, jnp.int32(0))
                out_8 = acc_m[pl.ds(0, 8), :]
                for _t in range(1, 16):
                    out_8 = out_8 + acc_m[pl.ds(_t * 8, 8), :]
                tie_8 = jnp.zeros((8, LANE), dtype=jnp.int32)
                for d in range(1, topk):
                    tie_8 = tie_8 + (
                        (blk_8 == jnp.roll(blk_8, d, axis=1)) & (k_mod8_8 >= d)
                    ).astype(jnp.int32)
                inv_pad_out_ref[pl.ds(pl.multiple_of(b * 8, 8), 8), :] = out_8 + tie_8
                return tuple(next_run)

        else:

            def _pass2(b, run_strips):
                r0 = pl.multiple_of(b * LANE, LANE)
                ids_blk = local_pad_ref[pl.ds(r0, LANE), :]
                acc_128 = jnp.zeros((LANE, LANE), dtype=jnp.int32)
                next_run = []
                for s in range(b_strips):
                    oh_bs = oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)]
                    intra_s = jnp.matmul(
                        l_128_oh, oh_bs, preferred_element_type=jnp.float32
                    ).astype(jnp.int32)
                    run_s = run_strips[s]
                    rank_bs = (
                        intra_s.reshape(LANE // 8, 8, LANE) + run_s[None, :, :]
                    ).reshape(LANE, LANE)
                    rel_s = ids_blk - jnp.int32(s * LANE)
                    in_s = (rel_s >= 0) & (rel_s < LANE)
                    idx_s = jnp.where(in_s, rel_s, jnp.int32(0))
                    g_s = jnp.take_along_axis(rank_bs, idx_s, axis=1)
                    acc_128 = acc_128 + jnp.where(in_s, g_s, jnp.int32(0))
                    b_cnt_1 = intra_s[LANE - 1 : LANE, :] + oh_bs[
                        LANE - 1 : LANE, :
                    ].astype(jnp.int32)
                    next_run.append(run_s + jnp.broadcast_to(b_cnt_1, (8, LANE)))
                tie_128 = jnp.zeros((LANE, LANE), dtype=jnp.int32)
                for d in range(1, topk):
                    tie_128 = tie_128 + (
                        (ids_blk == jnp.roll(ids_blk, d, axis=1)) & (lane_128 >= d)
                    ).astype(jnp.int32)
                inv_pad_out_ref[pl.ds(r0, LANE), :] = jnp.where(
                    lane_128 < topk, acc_128 + tie_128, jnp.int32(0)
                )
                return tuple(next_run)

        lax.fori_loop(0, n_tok_blks, _pass2, tuple(starts_strips))

        # Part B: Exact `chip_before_local`, `local_chip_counts`, `group_sizes`, `group_start_arg`.
        # Batch vertical counts per chip into one `(e_pad, LANE)` `axis=1` reduction (1 XLU sum per
        # chip instead of `num_local_experts` scalar reductions + header scatters inside the loop).
        lane_1d = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
        cb_hs_lo = 2 // LANE
        cb_hs_hi = (2 + ep_size - 1) // LANE
        e_rows_need = num_local_experts + (2 if has_pad_sentinel else 1)
        e_pad = ((e_rows_need + 7) // 8) * 8
        lane_e = lax.broadcasted_iota(jnp.int32, (e_pad, LANE), 1)
        row_e = lax.broadcasted_iota(jnp.int32, (e_pad, LANE), 0)
        _zero_pad_rows = [jnp.zeros((1, LANE), dtype=jnp.int32)] * (
            e_pad - e_rows_need
        )

        _use_swar8_b = bool(g_rows_per_chip % 8 == 0 and g_rows_per_chip >= 8)
        _n_g8 = (num_local_experts + 7) // 8
        _n_vreg_chip = g_rows_per_chip // 8
        _rem_e = num_local_experts % 8
        _extra_need = 2 if has_pad_sentinel else 1
        _fold_bef = bool(_rem_e > 0 and (_rem_e + _extra_need) <= 8)

        def _chip_step(c, carry):
            ce_mat, lgs_mat = carry
            r0_c = (
                pl.multiple_of(c * g_rows_per_chip, 8)
                if g_rows_per_chip % 8 == 0
                else c * g_rows_per_chip
            )
            g_chip = global_ref[pl.ds(r0_c, g_rows_per_chip), :]
            rel_c = g_chip - go
            if _use_swar8_b:
                # Hierarchical SWAR-8 (4-bit nibbles -> 8-bit bytes flushed every <=24 VREGs = 192
                # rows so nibble sums stay <=12<=15 and byte sums stay <=192<=255 for any T_global).
                q8 = lax.shift_right_arithmetic(rel_c, jnp.int32(3))
                nib_bit = lax.shift_left(
                    jnp.int32(1), lax.shift_left(rel_c & jnp.int32(7), jnp.int32(2))
                )
                rows = []
                for g in range(_n_g8):
                    if g == _n_g8 - 1 and _rem_e != 0:
                        cond_g = (q8 == jnp.int32(g)) & (
                            rel_c < jnp.int32(num_local_experts)
                        )
                    else:
                        cond_g = q8 == jnp.int32(g)
                    m_g = jnp.where(cond_g, nib_bit, jnp.int32(0))
                    if g == _n_g8 - 1 and _fold_bef:
                        m_g = m_g + jnp.where(
                            g_chip < go,
                            jnp.int32(1 << (4 * _rem_e)),
                            jnp.int32(0),
                        )
                        if has_pad_sentinel:
                            m_g = m_g + jnp.where(
                                g_chip < jnp.int32(num_experts),
                                jnp.int32(1 << (4 * (_rem_e + 1))),
                                jnp.int32(0),
                            )
                    if g < _n_g8 - 1:
                        _cnt_slots = 8
                    elif _fold_bef:
                        _cnt_slots = _rem_e + _extra_need
                    else:
                        _cnt_slots = num_local_experts - g * 8
                    g_acc = None
                    for sc0 in range(0, _n_vreg_chip, 24):
                        sc1 = min(_n_vreg_chip, sc0 + 24)
                        acc_lo = jnp.zeros((8, LANE), dtype=jnp.int32)
                        acc_hi = jnp.zeros((8, LANE), dtype=jnp.int32)
                        for c0 in range(sc0, sc1, 12):
                            c1 = min(sc1, c0 + 12)
                            v_sum = m_g[pl.ds(c0 * 8, 8), :]
                            for k in range(c0 + 1, c1):
                                v_sum = v_sum + m_g[pl.ds(k * 8, 8), :]
                            acc_lo = acc_lo + (v_sum & jnp.int32(0x0F0F0F0F))
                            acc_hi = acc_hi + (
                                lax.shift_right_logical(v_sum, jnp.int32(4))
                                & jnp.int32(0x0F0F0F0F)
                            )
                        s_lo = jnp.sum(acc_lo, axis=0, keepdims=True)
                        s_hi = jnp.sum(acc_hi, axis=0, keepdims=True)
                        unp = [
                            (
                                lax.shift_right_logical(
                                    s_lo if (j & 1) == 0 else s_hi,
                                    jnp.int32(8 * (j >> 1)),
                                )
                                & jnp.int32(255)
                            )
                            for j in range(_cnt_slots)
                        ]
                        g_acc = (
                            unp
                            if g_acc is None
                            else [a + b for a, b in zip(g_acc, unp)]
                        )
                    rows.extend(g_acc)
                if not _fold_bef:
                    rows.append(
                        jnp.sum(
                            (g_chip < go).astype(jnp.int32), axis=0, keepdims=True
                        )
                    )
                    if has_pad_sentinel:
                        rows.append(
                            jnp.sum(
                                (g_chip < jnp.int32(num_experts)).astype(jnp.int32),
                                axis=0,
                                keepdims=True,
                            )
                        )
            else:
                rows = [
                    jnp.sum((rel_c == e_loc).astype(jnp.int32), axis=0, keepdims=True)
                    for e_loc in range(num_local_experts)
                ]
                rows.append(
                    jnp.sum((g_chip < go).astype(jnp.int32), axis=0, keepdims=True)
                )
                if has_pad_sentinel:
                    rows.append(
                        jnp.sum(
                            (g_chip < jnp.int32(num_experts)).astype(jnp.int32),
                            axis=0,
                            keepdims=True,
                        )
                    )
            cnt_mat = jnp.concatenate(rows + _zero_pad_rows, axis=0)
            row_sums = jnp.broadcast_to(
                jnp.sum(cnt_mat, axis=1, keepdims=True), (e_pad, LANE)
            )
            ce_mat = jnp.where(lane_e == c, row_sums, ce_mat)
            lgs_mat = lgs_mat + row_sums
            return ce_mat, lgs_mat

        if return_rank_cnts:
            def _chip_step_wr(c, carry):
                ce_m, lgs_m, rk_m = carry
                ce_n, lgs_n = _chip_step(c, (ce_m, lgs_m))
                r0_c = (
                    pl.multiple_of(c * g_rows_per_chip, 8)
                    if g_rows_per_chip % 8 == 0
                    else c * g_rows_per_chip
                )
                g_chip = global_ref[pl.ds(r0_c, g_rows_per_chip), :]
                _rsum = _swar8_rank_hist(
                    g_chip, g_rows_per_chip, ep_size, num_local_experts
                )
                return ce_n, lgs_n, rk_m + _rsum

            ce_fin, lgs_fin, rk_fin = lax.fori_loop(
                0,
                ep_size,
                _chip_step_wr,
                (
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((ep_size, LANE), dtype=jnp.int32),
                ),
            )
        else:
            ce_fin, lgs_fin = lax.fori_loop(
                0,
                ep_size,
                _chip_step,
                (
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                ),
            )
            rk_fin = None
        bef_8 = jnp.broadcast_to(
            ce_fin[num_local_experts : num_local_experts + 1, :], (8, LANE)
        )
        bef_tot_fin = (
            jnp.int32(0)
            if zero_local_start
            else jnp.max(
                jnp.sum(jnp.where(lane_1d < ep_size, bef_8, 0), axis=1)
            )
        )
        if has_pad_sentinel:
            act_8 = jnp.broadcast_to(
                ce_fin[num_local_experts + 1 : num_local_experts + 2, :],
                (8, LANE),
            )
            active_my_slots = jnp.max(
                jnp.sum(jnp.where(lane_1d == me, act_8, 0), axis=1)
            )
        else:
            active_my_slots = jnp.int32(0)
        my_col = jnp.where(lane_e == me, ce_fin, 0)
        my_hits = jnp.sum(jnp.where(row_e < num_local_experts, my_col, 0))

        hs_l = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(hdr_strips)]
        for hs in range(cb_hs_lo, cb_hs_hi + 1):
            off = 2 - hs * LANE
            in_m = (lane_1d >= off) & (lane_1d < off + ep_size)
            hs_l[hs] = jnp.where(
                in_m, jnp.roll(bef_8, off % LANE, axis=1), hs_l[hs]
            )
        for e_loc in range(num_local_experts):
            f_base = 2 + ep_size + e_loc * ep_size
            e_row = jnp.broadcast_to(ce_fin[e_loc : e_loc + 1, :], (8, LANE))
            for hs in range(f_base // LANE, (f_base + ep_size - 1) // LANE + 1):
                off = f_base - hs * LANE
                in_m = (lane_1d >= off) & (lane_1d < off + ep_size)
                hs_l[hs] = jnp.where(
                    in_m, jnp.roll(e_row, off % LANE, axis=1), hs_l[hs]
                )
        hs_fin = tuple(hs_l)

        _lgs_row_8 = jnp.zeros((8, LANE), dtype=jnp.int32)
        for e_loc in range(num_local_experts):
            _lgs_row_8 = jnp.where(lane_1d == e_loc, lgs_fin[e_loc, 0], _lgs_row_8)
        for gs_s in range(gs_strips):
            rel_g = (gs_s * LANE + lane_1d) - go
            in_g = (rel_g >= 0) & (rel_g < jnp.int32(num_local_experts))
            idx_g = jnp.where(in_g, rel_g, jnp.int32(0))
            val_gs = jnp.where(
                in_g, jnp.take_along_axis(_lgs_row_8, idx_g, axis=1), jnp.int32(0)
            )
            gs_pad_out_ref[pl.ds(0, 8), pl.ds(gs_s * LANE, LANE)] = val_gs

        local_start = jnp.int32(0) if zero_local_start else bef_tot_fin
        t_recv = (
            (active_my_slots - my_hits)
            if has_pad_sentinel
            else (jnp.int32(t_local * topk) - my_hits)
        )
        h_strips = list(hs_fin)
        h_strips[0] = jnp.where(lane_1d == 0, local_start, h_strips[0])
        h_strips[0] = jnp.where(lane_1d == 1, t_recv, h_strips[0])
        if return_rank_cnts:
            _rk_row8 = jnp.zeros((8, LANE), dtype=jnp.int32)
            for _ri in range(ep_size):
                _rk_row8 = jnp.where(lane_1d == _ri, rk_fin[_ri, 0], _rk_row8)
            _rk_hs0 = hdr_len // LANE
            _rk_hs1 = (hdr_len + ep_size - 1) // LANE
            for _rhs in range(_rk_hs0, _rk_hs1 + 1):
                _roff = hdr_len - _rhs * LANE
                _rin = (lane_1d >= _roff) & (lane_1d < _roff + ep_size)
                h_strips[_rhs] = jnp.where(
                    _rin, jnp.roll(_rk_row8, _roff % LANE, axis=1), h_strips[_rhs]
                )
        for hs in range(hdr_strips):
            hdr_pad_out_ref[pl.ds(0, 8), pl.ds(hs * LANE, LANE)] = h_strips[hs]

        if do_ck:
            assert ck_cfg is not None
            _emit_compact_keys_kernel_body(
                go=go,
                me=me,
                g_ref=global_ref,
                out32_ref=o32_out_ref,
                out_mid_ref=o_mid_out_ref,
                flag_out_ref=flag_out_ref,
                cfg=ck_cfg,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                rotate_rs=compact_rotate_rs,
            )

    v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    inv_out_rows = (n_tok_blks * 8) if use_native_pack else t_local
    base_out_shapes = [
        jax.ShapeDtypeStruct((inv_out_rows, LANE), jnp.int32),
        jax.ShapeDtypeStruct((8, gs_pad_len), jnp.int32),
        jax.ShapeDtypeStruct((8, hdr_pad_len), jnp.int32),
    ]
    if do_ck:
        assert ck_cfg is not None
        base_out_shapes.append(
            jax.ShapeDtypeStruct((ck_cfg["out32_rows"], LANE), jnp.int32)
        )
        if not ck_cfg["direct_out32"]:
            base_out_shapes.append(
                jax.ShapeDtypeStruct((ck_cfg["out_mid_rows"], LANE), jnp.int32)
            )
        base_out_shapes.append(jax.ShapeDtypeStruct((8, LANE), jnp.int32))
    out_res = pl.pallas_call(
        _kernel,
        out_shape=tuple(base_out_shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[v_spec, v_spec],
            out_specs=[v_spec] * len(base_out_shapes),
            scratch_shapes=[
                pltpu.VMEM((t_local, b_pad), oh_dtype),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=(
                int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.94)
                if t_global > 16384
                else 32 * 1024 * 1024
            ),
        ),
        interpret=interpret,
        name=(
            f"pallas_moe_sortfree_route{'_np' if use_native_pack else ''}"
            f"{'_ck' if do_ck else ''}"
            f"{'_rrs' if (do_ck and compact_rotate_rs) else ''}"
            f"_tl{t_local}_el{num_local_experts}_b{b_pad}"
            f"{'_pad' if has_pad_sentinel else ''}"
        ),
    )(go_sp, me_sp, local_in, global_2d)

    inv_raw, gs_pad, hdr_pad = out_res[0], out_res[1], out_res[2]
    inv_perm_c = (
        inv_raw.reshape(t_local, topk) if use_native_pack else inv_raw[:, :topk]
    )
    group_sizes = gs_pad[0, :num_experts]
    group_start_arg = hdr_pad[0, :hdr_len]
    rank_cnts_out = (
        hdr_pad[0, hdr_len : hdr_len + ep_size] if return_rank_cnts else None
    )
    t_recv_val = group_start_arg[1]
    if not do_ck:
        if return_rank_cnts:
            return inv_perm_c, group_sizes, group_start_arg, t_recv_val, rank_cnts_out
        return inv_perm_c, group_sizes, group_start_arg, t_recv_val
    assert ck_cfg is not None
    if ck_cfg["direct_out32"]:
        o32_mat, flag_pad = out_res[3], out_res[4]
        o_mid_vec = jnp.broadcast_to(
            jnp.int32(ck_cfg["sentinel_py"]), (ck_cfg["out_mid_rows"] * LANE,)
        )
    else:
        o32_mat, o_mid_mat, flag_pad = out_res[3], out_res[4], out_res[5]
        o_mid_vec = o_mid_mat.reshape(-1)
    ck_tup = (
        (o32_mat.reshape(-1), o_mid_vec, flag_pad[0, 0], rank_cnts_out)
        if return_rank_cnts
        else (o32_mat.reshape(-1), o_mid_vec, flag_pad[0, 0])
    )
    return (
        inv_perm_c,
        group_sizes,
        group_start_arg,
        t_recv_val,
        ck_tup,
    )


def pallas_global_local_pos(
    global_topk_ids: jax.Array,
    go_val: jax.Array,
    *,
    num_local_experts: int,
    ep_size: int = 8,
    rotate_rs: bool = False,
    interpret: bool = False,
) -> jax.Array:
    """VMEM+MXU bucket-rank kernel computing sorted slot positions `[T_global, topk]` with 0 XLA sorts.

    Maps local experts `[go_val, go_val + num_local_experts)` to contiguous destination slots
    `[0, local_total)` in `(expert, token, slot)` order (or sender-rotated chip order when
    `rotate_rs=True`) and non-local entries to `n_flat`.
    """
    t_global, topk = global_topk_ids.shape
    n_flat = t_global * topk
    assert t_global % LANE == 0 and num_local_experts < LANE

    n_blks = t_global // LANE
    blks_per_chip = max(1, n_blks // ep_size)
    use_rot = bool(rotate_rs and ep_size > 1 and (n_blks % ep_size == 0))
    g_pad = jnp.pad(global_topk_ids.astype(jnp.int32), ((0, 0), (0, LANE - topk)))
    go_sp = go_val.reshape(1).astype(jnp.int32)

    def _pos_kernel(go_ref, g_pad_ref, pos_pad_out_ref, blk_sum_vmem_ref):
        go = go_ref[0]
        me = lax.div(go, jnp.int32(num_local_experts))
        lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
        row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        l_128 = (row_128 > lane_128).astype(jnp.bfloat16)
        u_128 = (row_128 < lane_128).astype(jnp.bfloat16)

        # Pass 1: per-128-token block counts across local buckets `0 .. num_local_experts - 1`
        # (non-local mapped to bucket `num_local_experts`).
        def _pass1(b, tot_acc):
            r_sl = pl.ds(b * LANE, LANE)
            ids_blk = g_pad_ref[r_sl, :] - go
            oh_b = jnp.zeros((LANE, LANE), dtype=jnp.bfloat16)
            for k in range(topk):
                ck = jnp.sum(jnp.where(lane_128 == k, ids_blk, 0), axis=1, keepdims=True)
                bkt_k = jnp.where(
                    (ck >= 0) & (ck < num_local_experts),
                    ck,
                    jnp.int32(num_local_experts),
                )
                oh_b = oh_b + (bkt_k == lane_128).astype(jnp.bfloat16)
            b_cnt = jnp.broadcast_to(
                jnp.sum(oh_b.astype(jnp.int32), axis=0, keepdims=True), (8, LANE)
            )
            blk_sum_vmem_ref[pl.ds(b * 8, 8), :] = b_cnt
            return tot_acc + b_cnt

        lane_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
        tot_cnt = lax.fori_loop(
            0, n_blks, _pass1, jnp.zeros((8, LANE), dtype=jnp.int32)
        )
        # Zero out non-local bucket before computing exclusive bucket starts.
        tot_local_only = jnp.where(lane_8 < num_local_experts, tot_cnt, 0)
        lo7 = (tot_local_only & jnp.int32(127)).astype(jnp.bfloat16)
        hi7 = lax.shift_right_logical(tot_local_only, jnp.int32(7)).astype(jnp.bfloat16)
        p_lo = jnp.matmul(lo7, u_128, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        p_hi = jnp.matmul(hi7, u_128, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        starts_init = lax.shift_left(p_hi, jnp.int32(7)) + p_lo

        # Pass 2: intra-block MXU prefix + slot output.
        def _pass2(b, running):
            phys_b = (
                jnp.mod(lax.div(b, jnp.int32(blks_per_chip)) + me + 1, ep_size)
                * jnp.int32(blks_per_chip)
                + lax.rem(b, jnp.int32(blks_per_chip))
                if use_rot
                else b
            )
            r_sl = pl.ds(phys_b * LANE, LANE)
            ids_blk = g_pad_ref[r_sl, :] - go
            bkts_k = []
            oh_b = jnp.zeros((LANE, LANE), dtype=jnp.bfloat16)
            for k in range(topk):
                ck = jnp.sum(jnp.where(lane_128 == k, ids_blk, 0), axis=1, keepdims=True)
                bkt_k = jnp.where(
                    (ck >= 0) & (ck < num_local_experts),
                    ck,
                    jnp.int32(num_local_experts),
                )
                bkts_k.append(bkt_k)
                oh_b = oh_b + (bkt_k == lane_128).astype(jnp.bfloat16)
            intra_b = jnp.matmul(
                l_128, oh_b, preferred_element_type=jnp.float32
            ).astype(jnp.int32)
            rank_b = (
                intra_b.reshape(LANE // 8, 8, LANE) + running[None, :, :]
            ).reshape(LANE, LANE)
            out_b = jnp.full((LANE, LANE), jnp.int32(n_flat), dtype=jnp.int32)
            for k in range(topk):
                bk = bkts_k[k]
                m_k = bk == lane_128
                pos_k = jnp.sum(jnp.where(m_k, rank_b, 0), axis=1, keepdims=True)
                pos_k = jnp.where(bk < num_local_experts, pos_k, jnp.int32(n_flat))
                rank_b = jnp.where(m_k, rank_b + 1, rank_b)
                out_b = jnp.where(
                    lane_128 == k, jnp.broadcast_to(pos_k, (LANE, LANE)), out_b
                )
            pos_pad_out_ref[r_sl, :] = out_b
            return running + blk_sum_vmem_ref[pl.ds(phys_b * 8, 8), :]

        lax.fori_loop(0, n_blks, _pass2, starts_init)

    v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    pos_pad = pl.pallas_call(
        _pos_kernel,
        out_shape=jax.ShapeDtypeStruct((t_global, LANE), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[v_spec],
            out_specs=v_spec,
            scratch_shapes=[pltpu.VMEM((n_blks * 8, LANE), jnp.int32)],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=(
                int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.94)
                if t_global > 16384
                else 32 * 1024 * 1024
            ),
        ),
        interpret=interpret,
        name=(
            f"pallas_moe_global_pos_tg{t_global}_el{num_local_experts}"
            f"{'_rrs' if use_rot else ''}"
        ),
    )(go_sp, g_pad)
    return pos_pad[:, :topk]


def _swar8_rank_hist(
    g_chip: jax.Array,
    g_rows_per_chip: int,
    ep_size: int,
    num_local_experts: int,
) -> jax.Array:
    """Compute `(ep_size, LANE)` SWAR-8 owner-rank histogram over one chip slice."""
    num_experts = ep_size * num_local_experts
    is_po2_nl = (num_local_experts & (num_local_experts - 1)) == 0
    nl_sh = num_local_experts.bit_length() - 1 if is_po2_nl else 0
    _nl_tz = (num_local_experts & -num_local_experts).bit_length() - 1
    _nl_odd = num_local_experts >> _nl_tz
    _nl_bar_m = ((1 << 17) + _nl_odd - 1) // _nl_odd
    _nl_bar_ok = (
        (not is_po2_nl)
        and (((num_experts >> _nl_tz) * _nl_bar_m) < (1 << 31))
        and (((num_experts >> _nl_tz) * (_nl_bar_m * _nl_odd - (1 << 17))) < (1 << 17))
    )
    is_v = (g_chip >= jnp.int32(0)) & (g_chip < jnp.int32(num_experts))
    if is_po2_nl:
        own = lax.shift_right_logical(g_chip, jnp.int32(nl_sh))
    elif _nl_bar_ok:
        _g_safe = jnp.where(is_v, g_chip, jnp.int32(0))
        own = lax.shift_right_logical(
            lax.shift_right_logical(_g_safe, jnp.int32(_nl_tz)) * jnp.int32(_nl_bar_m),
            jnp.int32(17),
        )
    else:
        rem = jnp.where(is_v, g_chip, jnp.int32(0))
        own = jnp.zeros_like(g_chip)
        bit = ep_size // 2
        while bit >= 1:
            thr = jnp.int32(bit * num_local_experts)
            tk = rem >= thr
            own = own | jnp.where(tk, jnp.int32(bit), jnp.int32(0))
            rem = jnp.where(tk, rem - thr, rem)
            bit //= 2
    nib = lax.shift_left(
        jnp.int32(1), lax.shift_left(own & jnp.int32(7), jnp.int32(2))
    )
    nv = g_rows_per_chip // 8
    orows = []
    for g in range(ep_size // 8):
        if ep_size == 8:
            mg = jnp.where(is_v, nib, jnp.int32(0))
        else:
            cg = is_v & ((own < jnp.int32(8)) if g == 0 else (own >= jnp.int32(8)))
            mg = jnp.where(cg, nib, jnp.int32(0))
        g_acc = None
        for sc0 in range(0, nv, 24):
            sc1 = min(nv, sc0 + 24)
            alo = jnp.zeros((8, LANE), dtype=jnp.int32)
            ahi = jnp.zeros((8, LANE), dtype=jnp.int32)
            for c0 in range(sc0, sc1, 12):
                c1 = min(sc1, c0 + 12)
                vs = mg[pl.ds(c0 * 8, 8), :]
                for kk in range(c0 + 1, c1):
                    vs = vs + mg[pl.ds(kk * 8, 8), :]
                alo = alo + (vs & jnp.int32(0x0F0F0F0F))
                ahi = ahi + (
                    lax.shift_right_logical(vs, jnp.int32(4)) & jnp.int32(0x0F0F0F0F)
                )
            slo = jnp.sum(alo, axis=0, keepdims=True)
            shi = jnp.sum(ahi, axis=0, keepdims=True)
            unp = [
                (
                    lax.shift_right_logical(
                        slo if (j & 1) == 0 else shi, jnp.int32(8 * (j >> 1))
                    )
                    & jnp.int32(255)
                )
                for j in range(8)
            ]
            g_acc = unp if g_acc is None else [a + b for a, b in zip(g_acc, unp)]
        orows.extend(g_acc)
    return jnp.broadcast_to(
        jnp.sum(jnp.concatenate(orows, axis=0), axis=1, keepdims=True), (ep_size, LANE)
    )


def _qblock_waterfill_lut(
    *,
    base_r: list[jax.Array],
    bcs_pair_fn,
    ep_size: int,
    num_replicas: int,
    num_local_experts: int,
    num_base_local: int,
    q_eff: int,
    use_two_halves: bool,
    u_128: jax.Array,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Run exact integer water-filling across `ep_size` ranks and emit per-block virtual IDs."""
    q_po2 = (q_eff & (q_eff - 1)) == 0
    q_shift = q_eff.bit_length() - 1

    def _div_q(v):
        return (
            lax.shift_right_logical(v, jnp.int32(q_shift))
            if q_po2
            else lax.div(v, jnp.int32(q_eff))
        )

    def _excl_prefix_128(vec):
        lo7 = (vec & jnp.int32(127)).astype(jnp.bfloat16)
        hi7 = lax.shift_right_logical(vec, jnp.int32(7)).astype(jnp.bfloat16)
        p_lo = jnp.matmul(lo7, u_128, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        p_hi = jnp.matmul(hi7, u_128, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        return lax.shift_left(p_hi, jnp.int32(7)) + p_lo

    cur_t = [_div_q(base_r[r] + jnp.int32(q_eff - 1)) for r in range(ep_size)]
    vk_vecs_lo: list[jax.Array] = []
    vk_vecs_hi: list[jax.Array] = []
    for k in range(num_replicas):
        bc_lo, bc_hi = bcs_pair_fn(k)
        if use_two_halves:
            tot_lo = jnp.max(jnp.sum(bc_lo, axis=1))
            tot_hi = jnp.max(jnp.sum(bc_hi, axis=1))
            cnt_k = tot_lo + tot_hi
        else:
            tot_lo = jnp.int32(0)
            cnt_k = jnp.max(jnp.sum(bc_lo, axis=1))
        n_blks_k = jnp.where(
            cnt_k > 0, _div_q(cnt_k + jnp.int32(q_eff - 1)), jnp.int32(0)
        )
        ord_r = [
            sum(
                (
                    (cur_t[j] < cur_t[i])
                    | ((cur_t[j] == cur_t[i]) & jnp.bool_(j < i))
                ).astype(jnp.int32)
                for j in range(ep_size)
            )
            for i in range(ep_size)
        ]
        s_r = [
            sum(
                jnp.where(ord_r[i] == pos, cur_t[i], jnp.int32(0))
                for i in range(ep_size)
            )
            for pos in range(ep_size)
        ]
        cs_r = []
        acc_s = jnp.int32(0)
        for pos in range(ep_size):
            acc_s = acc_s + s_r[pos]
            cs_r.append(acc_s)
        costs = [
            jnp.int32(pos + 1) * s_r[pos] - cs_r[pos] for pos in range(ep_size)
        ]
        k_act = sum((costs[pos] <= n_blks_k).astype(jnp.int32) for pos in range(ep_size))
        sub_sum = sum(
            jnp.where(k_act == jnp.int32(pos + 1), cs_r[pos], jnp.int32(0))
            for pos in range(ep_size)
        )
        tot_act = sub_sum + n_blks_k
        base_lvl = lax.div(tot_act, k_act)
        rem_t = tot_act - base_lvl * k_act
        is_act = [(n_blks_k > 0) & (ord_r[i] < k_act) for i in range(ep_size)]
        rq = [
            jnp.where(is_act[i], base_lvl - cur_t[i], jnp.int32(0))
            for i in range(ep_size)
        ]
        cum_tq = []
        acc_tq = jnp.int32(0)
        act_pref = jnp.int32(0)
        for i in range(ep_size):
            tq_i = rq[i] + (is_act[i] & (act_pref < rem_t)).astype(jnp.int32)
            act_pref = act_pref + is_act[i].astype(jnp.int32)
            acc_tq = acc_tq + tq_i
            cum_tq.append(acc_tq)
            cur_t[i] = cur_t[i] + tq_i

        def _route_blocks(bc_vec, cum_off):
            cum_blk = _excl_prefix_128(bc_vec) + cum_off
            mid_row = cum_blk + lax.shift_right_logical(bc_vec, jnp.int32(1))
            blk_tile = _div_q(mid_row)
            rk_vec = sum(
                (blk_tile >= cum_tq[r]).astype(jnp.int32) for r in range(ep_size - 1)
            )
            return rk_vec * jnp.int32(num_local_experts) + jnp.int32(
                num_base_local + k
            )

        vk_vecs_lo.append(_route_blocks(bc_lo, jnp.int32(0)))
        if use_two_halves:
            vk_vecs_hi.append(_route_blocks(bc_hi, tot_lo))
    return vk_vecs_lo, vk_vecs_hi


def _qblock_waterfill_lut_vreg(
    *,
    base_r: list[jax.Array] | None = None,
    own_tot: jax.Array | None = None,
    bcs_lo_mats: tuple[jax.Array, ...],
    bcs_hi_mats: tuple[jax.Array, ...] | None,
    ep_size: int,
    num_replicas: int,
    num_local_experts: int,
    num_base_local: int,
    q_eff: int,
    use_two_halves: bool,
    u_128: jax.Array,
    max_tiles: int = 8192,
) -> tuple[list[jax.Array], list[jax.Array]]:
    """Vectorized `(ep_size, LANE)` VREG waterfill + 17-bit Barrett div + batched MXU prefix."""
    q_po2 = (q_eff & (q_eff - 1)) == 0
    q_shift = q_eff.bit_length() - 1
    lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
    row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
    le_128 = (row_128 <= lane_128).astype(jnp.bfloat16)

    row_ep = lax.broadcasted_iota(jnp.int32, (ep_size, LANE), 0)
    col_ep = lax.broadcasted_iota(jnp.int32, (ep_size, LANE), 1)
    tie_ep = row_ep < col_ep
    row_1 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
    active_ep_1 = row_1 < jnp.int32(ep_size)
    pos1_1 = row_1 + jnp.int32(1)
    big_inf = jnp.int32(1 << 29)
    use_barrett = ep_size <= 16 and (max_tiles + ep_size) <= 10093
    if use_barrett:
        # Exact & int32-safe 17-bit Barrett table for k in 1..ep_size (n <= 10093).
        m_k_lut = jnp.zeros((8, LANE), dtype=jnp.int32)
        for k_d in range(1, ep_size + 1):
            m_val = ((1 << 17) + k_d - 1) // k_d
            m_k_lut = jnp.where(row_1 == jnp.int32(k_d), jnp.int32(m_val), m_k_lut)
    else:
        m_k_lut = None

    def _div_q(v):
        return (
            lax.shift_right_logical(v, jnp.int32(q_shift))
            if q_po2
            else lax.div(v, jnp.int32(q_eff))
        )

    def _prefix_8(mat_8x128, tri_mat):
        lo7 = (mat_8x128 & jnp.int32(127)).astype(jnp.bfloat16)
        hi7 = lax.shift_right_logical(mat_8x128, jnp.int32(7)).astype(jnp.bfloat16)
        p_lo = jnp.matmul(lo7, tri_mat, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        p_hi = jnp.matmul(hi7, tri_mat, preferred_element_type=jnp.float32).astype(
            jnp.int32
        )
        return lax.shift_left(p_hi, jnp.int32(7)) + p_lo

    incl_lo_mats = [_prefix_8(m, le_128) for m in bcs_lo_mats]
    pref_lo_mats = [inc - m for inc, m in zip(incl_lo_mats, bcs_lo_mats)]
    if use_two_halves:
        assert bcs_hi_mats is not None
        incl_hi_mats = [_prefix_8(m, le_128) for m in bcs_hi_mats]
        pref_hi_mats = [inc - m for inc, m in zip(incl_hi_mats, bcs_hi_mats)]
    else:
        incl_hi_mats = None
        pref_hi_mats = None

    if own_tot is not None:
        diag_own = jnp.sum(
            jnp.where(row_ep == col_ep, own_tot, jnp.int32(0)),
            axis=0,
            keepdims=True,
        )
        cur_t_1d = jnp.where(
            active_ep_1,
            _div_q(jnp.broadcast_to(diag_own, (8, LANE)) + jnp.int32(q_eff - 1)),
            big_inf,
        )
    else:
        assert base_r is not None
        cur_t_1d = jnp.full((8, LANE), big_inf, dtype=jnp.int32)
        for r in range(ep_size):
            cur_t_1d = jnp.where(
                row_1 == jnp.int32(r),
                _div_q(base_r[r] + jnp.int32(q_eff - 1)),
                cur_t_1d,
            )

    vk_vecs_lo: list[jax.Array] = []
    vk_vecs_hi: list[jax.Array] = []

    for k in range(num_replicas):
        rg, rk = k >> 3, k & 7
        bc_lo = jnp.broadcast_to(bcs_lo_mats[rg][rk : rk + 1, :], (8, LANE))
        pref_lo = jnp.broadcast_to(pref_lo_mats[rg][rk : rk + 1, :], (8, LANE))
        tot_lo = incl_lo_mats[rg][rk, LANE - 1]
        if use_two_halves:
            assert (
                incl_hi_mats is not None
                and bcs_hi_mats is not None
                and pref_hi_mats is not None
            )
            bc_hi = jnp.broadcast_to(bcs_hi_mats[rg][rk : rk + 1, :], (8, LANE))
            pref_hi = jnp.broadcast_to(pref_hi_mats[rg][rk : rk + 1, :], (8, LANE))
            cnt_k = tot_lo + incl_hi_mats[rg][rk, LANE - 1]
        else:
            bc_hi = pref_hi = None
            cnt_k = tot_lo

        n_blks_k = jnp.where(
            cnt_k > 0, _div_q(cnt_k + jnp.int32(q_eff - 1)), jnp.int32(0)
        )
        T_row = jnp.broadcast_to(cur_t_1d[:1, :], (ep_size, LANE))
        T_col = jnp.take_along_axis(T_row, row_ep, axis=1)
        if ep_size <= 16 and (max_tiles + ep_size) < (1 << 26):
            # Pack (T << 4) | rank so strict < matches (T_col < T_row) | ((T_col == T_row) & (row_ep < col_ep)).
            lt_mat = (
                (lax.shift_left(T_col, jnp.int32(4)) | row_ep)
                < (lax.shift_left(T_row, jnp.int32(4)) | col_ep)
            )
        else:
            lt_mat = (T_col < T_row) | ((T_col == T_row) & tie_ep)
        ord_row = jnp.sum(lt_mat.astype(jnp.int32), axis=0, keepdims=True)
        ord_col = jnp.take_along_axis(
            jnp.broadcast_to(ord_row, (ep_size, LANE)), row_ep, axis=1
        )
        s_row_8 = jnp.broadcast_to(
            jnp.sum(
                jnp.where(ord_col == col_ep, T_col, jnp.int32(0)),
                axis=0,
                keepdims=True,
            ),
            (8, LANE),
        )
        cs_row_8 = _prefix_8(jnp.where(active_ep_1, s_row_8, jnp.int32(0)), le_128)
        costs_8 = pos1_1 * s_row_8 - cs_row_8
        k_act_8 = jnp.broadcast_to(
            jnp.sum(
                ((costs_8 <= n_blks_k) & active_ep_1).astype(jnp.int32),
                axis=1,
                keepdims=True,
            ),
            (8, LANE),
        )
        sub_sum_8 = jnp.broadcast_to(
            jnp.sum(
                jnp.where(pos1_1 == k_act_8, cs_row_8, jnp.int32(0)),
                axis=1,
                keepdims=True,
            ),
            (8, LANE),
        )
        tot_act_8 = sub_sum_8 + n_blks_k
        if use_barrett:
            assert m_k_lut is not None
            m_k_8 = jnp.broadcast_to(
                jnp.sum(
                    jnp.where(row_1 == k_act_8, m_k_lut, jnp.int32(0)),
                    axis=1,
                    keepdims=True,
                ),
                (8, LANE),
            )
            base_lvl_8 = lax.shift_right_logical(tot_act_8 * m_k_8, jnp.int32(17))
        else:
            base_lvl_8 = lax.div(tot_act_8, k_act_8)
        rem_t_8 = tot_act_8 - base_lvl_8 * k_act_8

        ord_8 = jnp.broadcast_to(ord_row, (8, LANE))
        is_act_8 = (n_blks_k > 0) & active_ep_1 & (ord_8 < k_act_8)
        # 1-matmul bf16 exclusive prefix: sum <= ep_size <= 16 is exact in bfloat16.
        act_pref_8 = jnp.matmul(
            is_act_8.astype(jnp.bfloat16), u_128, preferred_element_type=jnp.float32
        ).astype(jnp.int32)
        tq_8 = jnp.where(
            is_act_8,
            (base_lvl_8 - cur_t_1d) + (act_pref_8 < rem_t_8).astype(jnp.int32),
            jnp.int32(0),
        )
        cur_t_1d = cur_t_1d + tq_8
        cum_tq_8 = _prefix_8(tq_8, le_128)
        cum_tq_col = jnp.take_along_axis(
            jnp.broadcast_to(cum_tq_8[:1, :], (ep_size, LANE)), row_ep, axis=1
        )
        valid_r_ep = row_ep < jnp.int32(ep_size - 1)

        def _route_blocks(bc_vec, pref_vec, cum_off):
            cum_blk = pref_vec + cum_off
            mid_row = cum_blk + lax.shift_right_logical(bc_vec, jnp.int32(1))
            blk_tile = _div_q(mid_row)
            rk_1 = jnp.sum(
                ((blk_tile[:1, :] >= cum_tq_col) & valid_r_ep).astype(jnp.int32),
                axis=0,
                keepdims=True,
            )
            rk_vec = jnp.broadcast_to(rk_1, (8, LANE))
            return rk_vec * jnp.int32(num_local_experts) + jnp.int32(
                num_base_local + k
            )

        vk_vecs_lo.append(_route_blocks(bc_lo, pref_lo, jnp.int32(0)))
        if use_two_halves:
            vk_vecs_hi.append(_route_blocks(bc_hi, pref_hi, tot_lo))
    return vk_vecs_lo, vk_vecs_hi


def _write_vk_lut_ref(
    vk_lut_ref,
    vk_vecs_lo: list[jax.Array],
    vk_vecs_hi: list[jax.Array],
    num_replicas: int,
    use_two_halves: bool,
) -> None:
    """Populate `(LANE, LANE)` or `(2*LANE, LANE)` VMEM block-to-virtual-ID LUT."""
    zero_pad = [jnp.zeros((LANE - num_replicas, LANE), dtype=jnp.int32)]
    vk_lo_128 = jnp.concatenate(
        [vk_vecs_lo[k][:1, :] for k in range(num_replicas)] + zero_pad,
        axis=0,
    )
    if use_two_halves:
        vk_hi_128 = jnp.concatenate(
            [vk_vecs_hi[k][:1, :] for k in range(num_replicas)] + zero_pad,
            axis=0,
        )
        vk_lut_ref[pl.ds(0, LANE), :] = vk_lo_128.T
        vk_lut_ref[pl.ds(LANE, LANE), :] = vk_hi_128.T
    else:
        vk_lut_ref[:, :] = vk_lo_128.T


def _lookup_vk_128(
    vk_lut_ref,
    m: jax.Array,
    blks_per_macro: int,
    rows_per_blk: int,
) -> jax.Array:
    """Gather `(128, 128)` per-row replica virtual-ID table for macro-tile `m`."""
    if blks_per_macro == 8:
        vk_8 = vk_lut_ref[pl.ds(pl.multiple_of(m * 8, 8), 8), :]
        return jnp.concatenate(
            [jnp.broadcast_to(vk_8[sb : sb + 1, :], (rows_per_blk, LANE)) for sb in range(8)],
            axis=0,
        )
    if blks_per_macro == 4:
        grp = lax.shift_right_logical(m, jnp.int32(1))
        vk_8 = vk_lut_ref[pl.ds(pl.multiple_of(grp * 8, 8), 8), :]
        half_sel = (m & jnp.int32(1)) != 0
        return jnp.concatenate(
            [
                jnp.broadcast_to(
                    jnp.where(half_sel, vk_8[sb + 4 : sb + 5, :], vk_8[sb : sb + 1, :]),
                    (rows_per_blk, LANE),
                )
                for sb in range(4)
            ],
            axis=0,
        )
    if blks_per_macro == 2:
        grp = lax.shift_right_logical(m, jnp.int32(2))
        vk_8 = vk_lut_ref[pl.ds(pl.multiple_of(grp * 8, 8), 8), :]
        b0 = (m & jnp.int32(1)) != 0
        b1 = (m & jnp.int32(2)) != 0
        r_ev = jnp.where(
            b1,
            jnp.where(b0, vk_8[6:7, :], vk_8[4:5, :]),
            jnp.where(b0, vk_8[2:3, :], vk_8[0:1, :]),
        )
        r_od = jnp.where(
            b1,
            jnp.where(b0, vk_8[7:8, :], vk_8[5:6, :]),
            jnp.where(b0, vk_8[3:4, :], vk_8[1:2, :]),
        )
        return jnp.concatenate(
            [jnp.broadcast_to(r_ev, (rows_per_blk, LANE)), jnp.broadcast_to(r_od, (rows_per_blk, LANE))],
            axis=0,
        )
    if blks_per_macro == 16:
        vk_16 = vk_lut_ref[pl.ds(pl.multiple_of(m * 16, 16), 16), :]
        return jnp.concatenate(
            [jnp.broadcast_to(vk_16[sb : sb + 1, :], (rows_per_blk, LANE)) for sb in range(16)],
            axis=0,
        )
    grp = lax.shift_right_logical(m, jnp.int32(3))
    vk_8 = vk_lut_ref[pl.ds(pl.multiple_of(grp * 8, 8), 8), :]
    b0 = (m & jnp.int32(1)) != 0
    b1 = (m & jnp.int32(2)) != 0
    b2 = (m & jnp.int32(4)) != 0
    s0 = jnp.where(b0, vk_8[1:2, :], vk_8[0:1, :])
    s1 = jnp.where(b0, vk_8[3:4, :], vk_8[2:3, :])
    s2 = jnp.where(b0, vk_8[5:6, :], vk_8[4:5, :])
    s3 = jnp.where(b0, vk_8[7:8, :], vk_8[6:7, :])
    q0 = jnp.where(b1, s1, s0)
    q1 = jnp.where(b1, s3, s2)
    return jnp.broadcast_to(jnp.where(b2, q1, q0), (LANE, LANE))


def resolve_qblock_params(
    total_elems: int, ep_size: int, quantum: int
) -> tuple[int, int]:
    """Return ``(n_blocks, eff_quantum)`` shared by Pallas and XLA ``q_block`` water-filling."""
    eff_q = min(128, int(quantum)) if int(quantum) > 128 else max(1, int(quantum))
    if total_elems >= 64 * 1024 and total_elems % 1024 == 0:
        chunks_8row = total_elems // 1024
        # Prefer coarse 48/64 macro-aligned blocks (e.g. T=24K: n_blocks=48, 4x32-row tiles
        # in each 128x128 macro-tile) when blks_per_macro is a power of 2 in [2, 16]:
        # cuts Pallas q_block steps 192->12 while improving gmm_v2 tile balance, without
        # altering non-macro shapes such as T=36K (chunks_8row=288 -> n_blocks=96).
        if total_elems % (LANE * LANE) == 0:
            n_macro = total_elems // (LANE * LANE)
            for cand in (48, 64):
                if (
                    chunks_8row % cand == 0
                    and cand % n_macro == 0
                    and (cand // n_macro) in (2, 4, 8, 16)
                ):
                    return cand, eff_q
        if chunks_8row <= 256:
            return chunks_8row, eff_q
        for cand in (256, 192, 128, 96, 64, 32):
            if chunks_8row % cand == 0:
                return cand, eff_q
    n_blocks = 64 if (total_elems >= 64 and total_elems % 64 == 0) else ep_size
    return n_blocks, eff_q


def pallas_qblock_remap_virtual_ids(
    global_topk_ids: jax.Array,
    my_id: jax.Array,
    *,
    ep_size: int = 8,
    num_local_experts: int,
    num_base_local: int = 32,
    topk: int = 8,
    quantum: int = 128,
    interpret: bool = False,
    global_mask_bytes: jax.Array | None = None,
    valid_tokens: jax.Array | None = None,
    tok_stride: int = 0,
    tok_chunk: int = 0,
    tok_off: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Single-op Pallas VMEM+MXU kernel for `q_block` Zero-Glue EPLB virtual-ID remapping.

    Eliminates ~45 unfused XLA HLO elementwise/reduction ops with 0-ULP bit-exact parity
    against `remap_zeroglue_virtual_ids(..., mode='q_block')`.
    Supports `EP=8/16` (`num_base_local in {16, 32}`), vectorizing `(128, 128)` macro-tiles
    (`12` steps at `T=24K` instead of `192` `8`-row steps) whenever macro-aligned.
    """
    num_replicas = num_local_experts - num_base_local
    t_global = global_topk_ids.shape[0]
    t_local = t_global // ep_size
    total_elems = t_global * topk
    n_blocks, q_eff = resolve_qblock_params(total_elems, ep_size, quantum)
    blk_elems = total_elems // n_blocks
    total_rows = total_elems // LANE
    assert ep_size in (8, 16) and num_base_local in (16, 32) and 1 <= num_replicas <= 16
    assert n_blocks <= 128 or num_replicas <= 12
    use_macro_vec = (
        total_rows % LANE == 0
        and n_blocks <= 256
        and n_blocks % (total_rows // LANE) == 0
        and (n_blocks // (total_rows // LANE)) in (2, 4, 8, 16, 32, 64)
    )
    if use_macro_vec:
        assert total_elems % (n_blocks * 256) == 0
    else:
        assert total_elems % (n_blocks * 512) == 0
    base_shift = num_base_local.bit_length() - 1
    base_mask = num_base_local - 1
    blks_per_step = 2 if blk_elems == 512 else 1
    if not use_macro_vec:
        assert (blks_per_step * blk_elems) % (8 * LANE) == 0
    assert not (blks_per_step == 2 and n_blocks > 128)
    use_two_halves = n_blocks > 128
    n_steps = n_blocks // blks_per_step
    rows_per_step = (blks_per_step * blk_elems) // LANE
    rows_per_rank = (t_local * topk) // LANE
    assert rows_per_rank % 8 == 0

    n_macro = total_rows // LANE if use_macro_vec else 0
    blks_per_macro = (n_blocks // n_macro) if use_macro_vec else 0
    rows_per_blk = (LANE // blks_per_macro) if use_macro_vec else 0
    row_shift = (rows_per_blk.bit_length() - 1) if use_macro_vec else 0
    blk_mask = (blks_per_macro - 1) if use_macro_vec else 0

    _fast_macro = bool(use_macro_vec and blks_per_macro <= 16 and rows_per_blk >= 8)
    _use_vmem_lut = bool(
        _fast_macro
        and blks_per_macro in (1, 2, 4, 8, 16)
        and not (ep_size == 8 and blks_per_macro == 1)
    )
    _fused_u8_mask = bool(
        _fast_macro
        and topk == 8
        and global_topk_ids.dtype == jnp.uint8
        and (total_rows % LANE == 0)
        and ((_use_vmem_lut or global_mask_bytes is None) or (rows_per_blk % 32 == 0))
        and (
            global_mask_bytes is not None
            or valid_tokens is not None
            or t_global >= 65536
        )
    )
    _use_mb_ref = bool(_fused_u8_mask and global_mask_bytes is not None)
    assert tok_stride == 0 or tok_chunk > 0
    _use_tok_stride = bool(tok_stride > 0 and tok_chunk > 0)
    _tc_po2 = bool(_use_tok_stride and (tok_chunk & (tok_chunk - 1)) == 0)
    _tc_sh = (tok_chunk.bit_length() - 1) if _tc_po2 else 0
    _tc_mask = (tok_chunk - 1) if _tc_po2 else 0
    if _fused_u8_mask:
        ids_2d = global_topk_ids.reshape(total_rows, LANE)
        mb_2d = (
            global_mask_bytes.reshape(total_rows // 8, LANE).astype(jnp.int32)
            if _use_mb_ref
            else None
        )
        vt_val = (
            valid_tokens.reshape(-1)[0].astype(jnp.int32)
            if valid_tokens is not None
            else jnp.int32((ep_size * tok_stride) if tok_stride > 0 else t_global)
        )
        meta_sp = jnp.stack([my_id.reshape(-1)[0].astype(jnp.int32), vt_val])
    else:
        ids_i32 = global_topk_ids.astype(jnp.int32)
        if global_mask_bytes is not None or valid_tokens is not None:
            _act = jnp.ones((t_global, topk), dtype=jnp.bool_)
            if global_mask_bytes is not None:
                _bits = (jnp.uint8(1) << jnp.arange(topk, dtype=jnp.uint8))[None, :]
                _act = _act & ((global_mask_bytes.reshape(t_global, 1).astype(jnp.uint8) & _bits) != 0)
            if valid_tokens is not None:
                _vt_s = valid_tokens.reshape(-1)[0].astype(jnp.int32)
                _act = _act & (jnp.arange(t_global, dtype=jnp.int32)[:, None] < _vt_s)
            ids_i32 = jnp.where(_act, ids_i32, jnp.int32(ep_size * num_base_local))
        ids_2d = ids_i32.reshape(total_rows, LANE)
        mb_2d = None
        meta_sp = jnp.asarray([my_id.reshape(-1)[0].astype(jnp.int32)], dtype=jnp.int32)

    def _qblock_kernel(*refs):
        if _use_mb_ref:
            if _use_vmem_lut:
                meta_ref, ids_ref, mb_ref, v_global_out_ref, v_local_out_ref, vk_lut_ref = refs
            else:
                meta_ref, ids_ref, mb_ref, v_global_out_ref, v_local_out_ref = refs
                vk_lut_ref = None
            vt_s = meta_ref[1]
        elif _fused_u8_mask:
            mb_ref = None
            if _use_vmem_lut:
                meta_ref, ids_ref, v_global_out_ref, v_local_out_ref, vk_lut_ref = refs
            else:
                meta_ref, ids_ref, v_global_out_ref, v_local_out_ref = refs
                vk_lut_ref = None
            vt_s = meta_ref[1]
        else:
            mb_ref = None
            vt_s = jnp.int32(t_global)
            if _use_vmem_lut:
                meta_ref, ids_ref, v_global_out_ref, v_local_out_ref, vk_lut_ref = refs
            else:
                meta_ref, ids_ref, v_global_out_ref, v_local_out_ref = refs
                vk_lut_ref = None
        me = meta_ref[0]
        _sent_base = jnp.int32(ep_size * num_base_local)
        _mb_idx8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 0) * jnp.int32(16) + lax.shift_right_logical(
            lax.broadcasted_iota(jnp.int32, (8, LANE), 1), jnp.int32(3)
        )
        _slot_bit8 = lax.shift_left(
            jnp.int32(1), lax.broadcasted_iota(jnp.int32, (8, LANE), 1) & jnp.int32(7)
        )

        def _load_x(r_st, n_r: int):
            if not _fused_u8_mask:
                return ids_ref[pl.ds(r_st, n_r), :]
            x_raw = ids_ref[pl.ds(r_st, n_r), :].astype(jnp.int32)
            if valid_tokens is None and not _use_mb_ref:
                return x_raw
            lin_t = (
                r_st + lax.broadcasted_iota(jnp.int32, (n_r, LANE), 0)
            ) * jnp.int32(16) + lax.shift_right_logical(
                lax.broadcasted_iota(jnp.int32, (n_r, LANE), 1), jnp.int32(3)
            )
            if _use_tok_stride:
                if _tc_po2:
                    rk_t = lax.shift_right_logical(lin_t, jnp.int32(_tc_sh))
                    rem_t = lin_t & jnp.int32(_tc_mask)
                else:
                    rk_t = lax.div(lin_t, jnp.int32(tok_chunk))
                    rem_t = lin_t - rk_t * jnp.int32(tok_chunk)
                tok_i = (
                    rk_t * jnp.int32(tok_stride)
                    + jnp.int32(tok_off)
                    + rem_t
                )
            else:
                tok_i = lin_t
            if not _use_mb_ref:
                return jnp.where(tok_i < vt_s, x_raw, _sent_base)
            n_g = n_r // 8
            mb_g = mb_ref[pl.ds(lax.shift_right_logical(r_st, jnp.int32(3)), n_g), :]
            mb_b = jnp.broadcast_to(mb_g[:, None, :], (n_g, 8, LANE)).reshape(n_r, LANE)
            idx_full = jnp.broadcast_to(_mb_idx8[None, :, :], (n_g, 8, LANE)).reshape(n_r, LANE)
            mb_exp = jnp.take_along_axis(mb_b, idx_full, axis=1)
            bit_full = jnp.broadcast_to(_slot_bit8[None, :, :], (n_g, 8, LANE)).reshape(n_r, LANE)
            act_i = ((mb_exp & bit_full) != jnp.int32(0)) & (tok_i < vt_s)
            return jnp.where(act_i, x_raw, _sent_base)
        lane_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
        row_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 0)
        lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
        row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        u_128 = (row_128 < lane_128).astype(jnp.bfloat16)

        _n_rep_g = (num_replicas + 7) // 8
        _use_swar_rep = bool(
            _fast_macro
            and rows_per_blk >= 8
            and rows_per_blk % 8 == 0
        )
        _n_bc = (
            ((2 * _n_rep_g) if use_two_halves else _n_rep_g)
            if _use_swar_rep
            else ((2 * num_replicas) if use_two_halves else num_replicas)
        )
        _init_base = jnp.zeros(
            (ep_size if _fast_macro else 8, LANE), dtype=jnp.int32
        )
        init_carry = (_init_base,) + tuple(
            jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_bc)
        )

        if _fast_macro:
            _bp_pad = max(8, blks_per_macro)
            _r_bp = lax.broadcasted_iota(jnp.int32, (_bp_pad, LANE), 0)
            _c_bp = lax.broadcasted_iota(jnp.int32, (_bp_pad, LANE), 1)
            p_left = (
                (_r_bp == lax.shift_right_logical(_c_bp, jnp.int32(row_shift)))
                & (_r_bp < jnp.int32(blks_per_macro))
            ).astype(jnp.float8_e4m3fn)

            def _pass1_fast(m, carry):
                own_acc = carry[0]
                r0 = pl.multiple_of(m * LANE, LANE)
                x = _load_x(r0, LANE)
                own = lax.shift_right_logical(x, jnp.int32(base_shift))
                is_nr = (x >= jnp.int32(num_replicas)) & (own < jnp.int32(ep_size))
                # SWAR-8 owner-rank histogram (1 group on EP=8, 2 groups on EP=16; 8x fewer
                # vertical reductions than per-rank comparisons, 0 nibble/byte overflow on 128 rows).
                nib_bit = lax.shift_left(
                    jnp.int32(1), lax.shift_left(own & jnp.int32(7), jnp.int32(2))
                )
                _orows = []
                for g in range(ep_size // 8):
                    if ep_size == 8:
                        m_g = jnp.where(is_nr, nib_bit, jnp.int32(0))
                    else:
                        cond_g = is_nr & (
                            (own < jnp.int32(8)) if g == 0 else (own >= jnp.int32(8))
                        )
                        m_g = jnp.where(cond_g, nib_bit, jnp.int32(0))
                    v0 = m_g[pl.ds(0, 8), :]
                    for kk in range(1, 8):
                        v0 = v0 + m_g[pl.ds(kk * 8, 8), :]
                    v1 = m_g[pl.ds(64, 8), :]
                    for kk in range(9, 16):
                        v1 = v1 + m_g[pl.ds(kk * 8, 8), :]
                    acc_lo = (v0 & jnp.int32(0x0F0F0F0F)) + (
                        v1 & jnp.int32(0x0F0F0F0F)
                    )
                    acc_hi = (
                        lax.shift_right_logical(v0, jnp.int32(4))
                        & jnp.int32(0x0F0F0F0F)
                    ) + (
                        lax.shift_right_logical(v1, jnp.int32(4))
                        & jnp.int32(0x0F0F0F0F)
                    )
                    s_lo = jnp.sum(acc_lo, axis=0, keepdims=True)
                    s_hi = jnp.sum(acc_hi, axis=0, keepdims=True)
                    for j in range(8):
                        src_s = s_lo if (j & 1) == 0 else s_hi
                        _orows.append(
                            lax.shift_right_logical(src_s, jnp.int32(8 * (j >> 1)))
                            & jnp.int32(255)
                        )
                own_acc = own_acc + jnp.concatenate(_orows, axis=0)
                blk_base = m * jnp.int32(blks_per_macro)
                if _use_swar_rep:
                    bcs_list = list(carry[1:])
                    _n_v_blk = rows_per_blk // 8
                    for rg in range(_n_rep_g):
                        r_lo = rg * 8
                        r_cnt_g = min(8, num_replicas - r_lo)
                        xr = x - jnp.int32(r_lo)
                        is_rg = (xr >= 0) & (xr < jnp.int32(r_cnt_g))
                        m_rep = jnp.where(
                            is_rg,
                            lax.shift_left(
                                jnp.int32(1),
                                lax.shift_left(xr & jnp.int32(7), jnp.int32(2)),
                            ),
                            jnp.int32(0),
                        )
                        for sb in range(blks_per_macro):
                            _b0 = sb * _n_v_blk
                            _r_tot = jnp.zeros((8, LANE), dtype=jnp.int32)
                            for c0 in range(0, _n_v_blk, 8):
                                c1 = min(_n_v_blk, c0 + 8)
                                v_sb = m_rep[pl.ds((_b0 + c0) * 8, 8), :]
                                for kk in range(c0 + 1, c1):
                                    v_sb = v_sb + m_rep[pl.ds((_b0 + kk) * 8, 8), :]
                                s_lo = jnp.sum(
                                    v_sb & jnp.int32(0x0F0F0F0F), axis=0, keepdims=True
                                )
                                s_hi = jnp.sum(
                                    lax.shift_right_logical(v_sb, jnp.int32(4))
                                    & jnp.int32(0x0F0F0F0F),
                                    axis=0,
                                    keepdims=True,
                                )
                                _r_cnt = jnp.concatenate(
                                    [
                                        (
                                            lax.shift_right_logical(
                                                s_lo if (j & 1) == 0 else s_hi,
                                                jnp.int32(8 * (j >> 1)),
                                            )
                                            & jnp.int32(255)
                                        )
                                        for j in range(8)
                                    ],
                                    axis=0,
                                )
                                _r_tot = _r_tot + jnp.broadcast_to(
                                    jnp.sum(_r_cnt, axis=1, keepdims=True), (8, LANE)
                                )
                            _bi = blk_base + jnp.int32(sb)
                            bcs_list[rg] = jnp.where(lane_8 == _bi, _r_tot, bcs_list[rg])
                            if use_two_halves:
                                bcs_list[_n_rep_g + rg] = jnp.where(
                                    (lane_8 + jnp.int32(128)) == _bi,
                                    _r_tot,
                                    bcs_list[_n_rep_g + rg],
                                )
                    return (own_acc, *bcs_list)
                if use_two_halves:
                    bcs_lo = list(carry[1 : 1 + num_replicas])
                    bcs_hi = list(carry[1 + num_replicas :])
                    for k in range(num_replicas):
                        _bc = jnp.matmul(
                            p_left,
                            (x == k).astype(jnp.float8_e4m3fn),
                            preferred_element_type=jnp.float32,
                        ).astype(jnp.int32)
                        _bt = jnp.broadcast_to(
                            jnp.sum(_bc, axis=1, keepdims=True), (_bp_pad, LANE)
                        )
                        for sb in range(blks_per_macro):
                            _bi = blk_base + jnp.int32(sb)
                            _v = _bt[sb, 0]
                            bcs_lo[k] = jnp.where(lane_8 == _bi, _v, bcs_lo[k])
                            bcs_hi[k] = jnp.where(
                                (lane_8 + jnp.int32(128)) == _bi, _v, bcs_hi[k]
                            )
                    return (own_acc, *bcs_lo, *bcs_hi)
                bcs = list(carry[1:])
                for k in range(num_replicas):
                    _bc = jnp.matmul(
                        p_left,
                        (x == k).astype(jnp.float8_e4m3fn),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.int32)
                    _bt = jnp.broadcast_to(
                        jnp.sum(_bc, axis=1, keepdims=True), (_bp_pad, LANE)
                    )
                    for sb in range(blks_per_macro):
                        bcs[k] = jnp.where(
                            lane_8 == (blk_base + jnp.int32(sb)),
                            _bt[sb, 0],
                            bcs[k],
                        )
                return (own_acc, *bcs)

            done_carry = lax.fori_loop(0, n_macro, _pass1_fast, init_carry)
        elif use_macro_vec:
            p_right = (
                lax.shift_right_logical(row_128, jnp.int32(row_shift))
                == (lane_128 & jnp.int32(blk_mask))
            ).astype(jnp.bfloat16)

            def _pass1(m, carry):
                base_acc = carry[0]
                r0 = pl.multiple_of(m * LANE, LANE)
                x = ids_ref[pl.ds(r0, LANE), :]
                own = lax.shift_right_logical(x, jnp.int32(base_shift))
                is_non_rep = x >= jnp.int32(num_replicas)
                _own_rows = [
                    jnp.sum(
                        (is_non_rep & (own == r)).astype(jnp.int32),
                        axis=0,
                        keepdims=True,
                    )
                    for r in range(ep_size)
                ]
                _own_sums = jnp.broadcast_to(
                    jnp.sum(jnp.concatenate(_own_rows, axis=0), axis=1, keepdims=True),
                    (ep_size, LANE),
                )
                for r in range(ep_size):
                    base_acc = jnp.where(
                        lane_8 == r, base_acc + _own_sums[r, 0], base_acc
                    )

                blk_base = m * jnp.int32(blks_per_macro)
                mask_lo = (lane_8 >= blk_base) & (
                    lane_8 < blk_base + jnp.int32(blks_per_macro)
                )
                _rep_rows = ((num_replicas + 7) // 8) * 8
                _rk_cols = [
                    jnp.sum((x == k).astype(jnp.int32), axis=1, keepdims=True).astype(
                        jnp.bfloat16
                    )
                    for k in range(num_replicas)
                ]
                _rk_cols.append(
                    jnp.zeros((LANE, LANE - num_replicas), dtype=jnp.bfloat16)
                )
                _rk_t = jnp.concatenate(_rk_cols, axis=1).T[:_rep_rows, :]
                _cnt_all = jnp.matmul(
                    _rk_t, p_right, preferred_element_type=jnp.float32
                ).astype(jnp.int32)
                if use_two_halves:
                    bcs_lo = list(carry[1 : 1 + num_replicas])
                    bcs_hi = list(carry[1 + num_replicas :])
                    mask_hi = ((lane_8 + jnp.int32(128)) >= blk_base) & (
                        (lane_8 + jnp.int32(128))
                        < blk_base + jnp.int32(blks_per_macro)
                    )
                    for k in range(num_replicas):
                        cnt_8 = jnp.broadcast_to(_cnt_all[k : k + 1, :], (8, LANE))
                        bcs_lo[k] = jnp.where(mask_lo, cnt_8, bcs_lo[k])
                        bcs_hi[k] = jnp.where(mask_hi, cnt_8, bcs_hi[k])
                    return (base_acc, *bcs_lo, *bcs_hi)

                bcs = list(carry[1:])
                for k in range(num_replicas):
                    cnt_8 = jnp.broadcast_to(_cnt_all[k : k + 1, :], (8, LANE))
                    bcs[k] = jnp.where(mask_lo, cnt_8, bcs[k])
                return (base_acc, *bcs)

            done_carry = lax.fori_loop(0, n_macro, _pass1, init_carry)
        else:

            def _pass1(st, carry):
                base_acc = carry[0]
                r0 = pl.multiple_of(st * rows_per_step, 8)
                x = ids_ref[pl.ds(r0, rows_per_step), :]
                own = lax.shift_right_logical(x, jnp.int32(base_shift))
                is_non_rep = x >= jnp.int32(num_replicas)
                for r in range(ep_size):
                    cnt_r = jnp.sum((is_non_rep & (own == r)).astype(jnp.int32))
                    base_acc = jnp.where(lane_8 == r, base_acc + cnt_r, base_acc)
                if use_two_halves:
                    bcs_lo = list(carry[1 : 1 + num_replicas])
                    bcs_hi = list(carry[1 + num_replicas :])
                    for k in range(num_replicas):
                        hk = jnp.sum((x == k).astype(jnp.int32))
                        bcs_lo[k] = jnp.where(lane_8 == st, hk, bcs_lo[k])
                        bcs_hi[k] = jnp.where(
                            (lane_8 + jnp.int32(128)) == st, hk, bcs_hi[k]
                        )
                    return (base_acc, *bcs_lo, *bcs_hi)
                bcs = list(carry[1:])
                for k in range(num_replicas):
                    mx = (x == k).astype(jnp.int32)
                    if blks_per_step == 1:
                        hk = jnp.sum(mx)
                        bcs[k] = jnp.where(lane_8 == st, hk, bcs[k])
                    else:
                        hk0 = jnp.sum(jnp.where(row_8 < 4, mx, 0))
                        hk1 = jnp.sum(jnp.where(row_8 >= 4, mx, 0))
                        bcs[k] = jnp.where(lane_8 == (2 * st), hk0, bcs[k])
                        bcs[k] = jnp.where(lane_8 == (2 * st + 1), hk1, bcs[k])
                return (base_acc, *bcs)

            done_carry = lax.fori_loop(0, n_steps, _pass1, init_carry)

        base_acc = done_carry[0]

        if _fast_macro:
            _own_tot = jnp.broadcast_to(
                jnp.sum(base_acc, axis=1, keepdims=True), (ep_size, LANE)
            )
            base_r = [_own_tot[r, 0] for r in range(ep_size)]
        else:
            base_r = [
                jnp.max(jnp.sum(jnp.where(lane_8 == r, base_acc, 0), axis=1))
                for r in range(ep_size)
            ]

        if _use_swar_rep and ep_size >= 16:
            vk_vecs_lo, vk_vecs_hi = _qblock_waterfill_lut_vreg(
                own_tot=_own_tot,
                bcs_lo_mats=tuple(done_carry[1 : 1 + _n_rep_g]),
                bcs_hi_mats=(
                    tuple(done_carry[1 + _n_rep_g :]) if use_two_halves else None
                ),
                ep_size=ep_size,
                num_replicas=num_replicas,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                q_eff=q_eff,
                use_two_halves=use_two_halves,
                u_128=u_128,
                max_tiles=total_elems // q_eff,
            )
        elif _use_swar_rep:

            def _bcs_pair_swar(k: int):
                rg, rk = k >> 3, k & 7
                bc_lo = jnp.broadcast_to(done_carry[1 + rg][rk : rk + 1, :], (8, LANE))
                bc_hi = (
                    jnp.broadcast_to(
                        done_carry[1 + _n_rep_g + rg][rk : rk + 1, :], (8, LANE)
                    )
                    if use_two_halves
                    else None
                )
                return bc_lo, bc_hi

            vk_vecs_lo, vk_vecs_hi = _qblock_waterfill_lut(
                base_r=base_r,
                bcs_pair_fn=_bcs_pair_swar,
                ep_size=ep_size,
                num_replicas=num_replicas,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                q_eff=q_eff,
                use_two_halves=use_two_halves,
                u_128=u_128,
            )
        else:

            def _bcs_pair(k: int):
                if use_two_halves:
                    return done_carry[1 + k], done_carry[1 + num_replicas + k]
                return done_carry[1 + k], None

            vk_vecs_lo, vk_vecs_hi = _qblock_waterfill_lut(
                base_r=base_r,
                bcs_pair_fn=_bcs_pair,
                ep_size=ep_size,
                num_replicas=num_replicas,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                q_eff=q_eff,
                use_two_halves=use_two_halves,
                u_128=u_128,
            )

        if _use_vmem_lut:
            _write_vk_lut_ref(
                vk_lut_ref, vk_vecs_lo, vk_vecs_hi, num_replicas, use_two_halves
            )

            def _pass2_fast(m, dummy):
                r0 = pl.multiple_of(m * LANE, LANE)
                x = _load_x(r0, LANE)
                v = lax.shift_right_logical(x, jnp.int32(base_shift)) * jnp.int32(
                    num_local_experts
                ) + (x & jnp.int32(base_mask))
                vk_128 = _lookup_vk_128(vk_lut_ref, m, blks_per_macro, rows_per_blk)
                is_rep = x < jnp.int32(num_replicas)
                rep_v = jnp.take_along_axis(
                    vk_128, jnp.where(is_rep, x, jnp.int32(0)), axis=1
                )
                v_global_out_ref[pl.ds(r0, LANE), :] = jnp.where(is_rep, rep_v, v)
                return dummy

            lax.fori_loop(0, n_macro, _pass2_fast, jnp.int32(0))
        elif _fast_macro:
            _rp8 = ((num_replicas + 7) // 8) * 8
            _pad_rows = [jnp.zeros((1, LANE), dtype=jnp.int32)] * (
                _rp8 - num_replicas
            )
            vk_lo_mat = jnp.concatenate(
                [vk_vecs_lo[k][:1, :] for k in range(num_replicas)] + _pad_rows,
                axis=0,
            )
            vk_hi_mat = (
                jnp.concatenate(
                    [vk_vecs_hi[k][:1, :] for k in range(num_replicas)]
                    + _pad_rows,
                    axis=0,
                )
                if use_two_halves
                else None
            )

            def _pass2_fast(m, dummy):
                r0 = pl.multiple_of(m * LANE, LANE)
                blk_base = m * jnp.int32(blks_per_macro)
                for sb in range(blks_per_macro):
                    _bi = blk_base + jnp.int32(sb)
                    _rs = pl.multiple_of(r0 + sb * rows_per_blk, 8)
                    x_s = _load_x(_rs, rows_per_blk)
                    v_s = lax.shift_right_logical(
                        x_s, jnp.int32(base_shift)
                    ) * jnp.int32(num_local_experts) + (
                        x_s & jnp.int32(base_mask)
                    )
                    if use_two_halves:
                        _bi_lo = jnp.broadcast_to(_bi & jnp.int32(127), (_rp8, LANE))
                        vk_vec = jnp.where(
                            _bi < jnp.int32(128),
                            jnp.take_along_axis(vk_lo_mat, _bi_lo, axis=1),
                            jnp.take_along_axis(vk_hi_mat, _bi_lo, axis=1),
                        )
                    else:
                        vk_vec = jnp.take_along_axis(
                            vk_lo_mat, jnp.broadcast_to(_bi, (_rp8, LANE)), axis=1
                        )
                    for k in range(num_replicas):
                        v_s = jnp.where(x_s == k, vk_vec[k, 0], v_s)
                    v_global_out_ref[pl.ds(_rs, rows_per_blk), :] = v_s
                return dummy

            lax.fori_loop(0, n_macro, _pass2_fast, jnp.int32(0))
        elif use_macro_vec:
            blk_sub = lax.shift_right_logical(row_128, jnp.int32(row_shift))

            def _pass2(m, dummy):
                r0 = pl.multiple_of(m * LANE, LANE)
                x = ids_ref[pl.ds(r0, LANE), :]
                v = lax.shift_right_logical(x, jnp.int32(base_shift)) * jnp.int32(
                    num_local_experts
                ) + (x & jnp.int32(base_mask))
                blk_of_row = m * jnp.int32(blks_per_macro) + blk_sub
                sel_lo = lane_128 == blk_of_row
                sel_hi = (
                    ((lane_128 + jnp.int32(128)) == blk_of_row)
                    if use_two_halves
                    else None
                )
                for k in range(num_replicas):
                    v_lo_128 = jnp.broadcast_to(vk_vecs_lo[k][:1, :], (LANE, LANE))
                    if use_two_halves:
                        v_hi_128 = jnp.broadcast_to(vk_vecs_hi[k][:1, :], (LANE, LANE))
                        vk_row = jnp.sum(
                            jnp.where(sel_lo, v_lo_128, 0)
                            + jnp.where(sel_hi, v_hi_128, 0),
                            axis=1,
                            keepdims=True,
                        )
                    else:
                        vk_row = jnp.sum(
                            jnp.where(sel_lo, v_lo_128, 0),
                            axis=1,
                            keepdims=True,
                        )
                    v = jnp.where(x == k, vk_row, v)
                v_global_out_ref[pl.ds(r0, LANE), :] = v
                return dummy

            lax.fori_loop(0, n_macro, _pass2, jnp.int32(0))
        else:

            def _pass2(st, dummy):
                r0 = pl.multiple_of(st * rows_per_step, 8)
                x = ids_ref[pl.ds(r0, rows_per_step), :]
                v = lax.shift_right_logical(x, jnp.int32(base_shift)) * jnp.int32(
                    num_local_experts
                ) + (x & jnp.int32(base_mask))
                for k in range(num_replicas):
                    if use_two_halves:
                        vk_b = jnp.max(
                            jnp.sum(
                                jnp.where(lane_8 == st, vk_vecs_lo[k], 0)
                                + jnp.where(
                                    (lane_8 + jnp.int32(128)) == st,
                                    vk_vecs_hi[k],
                                    0,
                                ),
                                axis=1,
                            )
                        )
                        v = jnp.where(x == k, vk_b, v)
                    elif blks_per_step == 1:
                        vk_b = jnp.max(
                            jnp.sum(jnp.where(lane_8 == st, vk_vecs_lo[k], 0), axis=1)
                        )
                        v = jnp.where(x == k, vk_b, v)
                    else:
                        vk_b0 = jnp.max(
                            jnp.sum(
                                jnp.where(lane_8 == (2 * st), vk_vecs_lo[k], 0), axis=1
                            )
                        )
                        vk_b1 = jnp.max(
                            jnp.sum(
                                jnp.where(lane_8 == (2 * st + 1), vk_vecs_lo[k], 0),
                                axis=1,
                            )
                        )
                        vk_row = jnp.where(row_8 < 4, vk_b0, vk_b1)
                        v = jnp.where(x == k, vk_row, v)
                v_global_out_ref[pl.ds(r0, rows_per_step), :] = v
                return dummy

            lax.fori_loop(0, n_steps, _pass2, jnp.int32(0))

        my_r0 = pl.multiple_of(me * rows_per_rank, 8)
        v_local_out_ref[:, :] = v_global_out_ref[pl.ds(my_r0, rows_per_rank), :]

    if t_global > 16384:
        try:
            vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.94)
        except Exception:
            vmem_limit_bytes = 60 * 1024 * 1024
    else:
        vmem_limit_bytes = 32 * 1024 * 1024

    v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    v_glob_2d, v_loc_2d = pl.pallas_call(
        _qblock_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((total_rows, LANE), jnp.int32),
            jax.ShapeDtypeStruct((rows_per_rank, LANE), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=([v_spec, v_spec] if _use_mb_ref else [v_spec]),
            out_specs=[v_spec, v_spec],
            scratch_shapes=(
                [pltpu.VMEM((2 * LANE if use_two_halves else LANE, LANE), jnp.int32)]
                if _use_vmem_lut
                else []
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        interpret=interpret,
        name=f"pallas_qblock_eplb_remap_tg{t_global}_ep{ep_size}_el{num_local_experts}_nb{n_blocks}_q{q_eff}{'_u8m' if _fused_u8_mask else ''}",
    )(*((meta_sp, ids_2d, mb_2d) if _use_mb_ref else (meta_sp, ids_2d)))

    return v_glob_2d.reshape(global_topk_ids.shape), v_loc_2d.reshape(t_local, topk)


def pallas_compact_local_packed_keys(
    global_topk_ids: jax.Array,
    go_val: jax.Array,
    my_id: jax.Array,
    *,
    num_local_experts: int,
    ep_size: int = 8,
    rotate_rs: bool = False,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """2D `(128, 128)` VMEM+MXU local-expert key compactor with lossless overflow tiering.

    Compacts active `(rel_expert << tok_bits) | sort_tok` keys (`rel_expert in [0, num_local_experts)`)
    from `global_topk_ids` (`[T_global, 8]`, `N_flat = T_global * 8`) into power-of-2 buffers:
      - `out32`: `int32[16384]` (`2^14` when `N_flat // ep_size <= 12288`) or `int32[32768]`
        (`2^15`, Tier 0 when `tier == 0`),
      - `out_mid`: `int32[65536]` (`2^16` for `T_global <= 24576`, else `int32[131072]` = `2^17`,
        Tier 1 when `tier == 1`),
      - `tier`: scalar `int32[]` in `{0, 1, 2}` (`2` triggers exact full-batch `jnp.sort` fallback
        so arbitrary worst-case skew up to `100%` single-expert load never drops a token).

    Inactive / padding slots are filled with `sentinel = num_local_experts << tok_bits`, which
    sorts strictly after all local keys while satisfying `(sentinel & tok_mask) == 0` so trailing
    decoded indices are always in-bounds (`0`).
    """
    t_global, topk = global_topk_ids.shape
    n_flat = t_global * topk
    assert topk == 8 and n_flat >= 65536 and n_flat % (LANE * LANE) == 0
    assert 0 < num_local_experts <= 120

    cfg = _compact_keys_cfg(
        t_global=t_global,
        topk=topk,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
    )
    n_macro = cfg["n_macro"]
    out_mid_rows = cfg["out_mid_rows"]
    r_keep1 = cfg["r_keep1"]
    n_stage2_blks = cfg["n_stage2_blks"]
    macros_per_blk = cfg["macros_per_blk"]
    out32_rows = cfg["out32_rows"]
    r_keep2 = cfg["r_keep2"]
    direct_out32 = cfg["direct_out32"]
    use_spiral_s2 = cfg["use_spiral_s2"]
    use_sc1d_s2 = cfg["use_sc1d_s2"]
    tok_bits = cfg["tok_bits"]
    chunk_size = cfg["chunk_size"]
    sentinel_py = cfg["sentinel_py"]

    g_2d = global_topk_ids.astype(jnp.int32).reshape(n_macro * LANE, LANE)
    go_sp = go_val.reshape(-1)[0:1].astype(jnp.int32)
    me_sp = my_id.reshape(-1)[0:1].astype(jnp.int32)

    def _compact_axis0(val, sentinel_v, row_128, l_128_fp8):
        is_act = val < sentinel_v
        dst_row = jnp.matmul(
            l_128_fp8,
            is_act.astype(jnp.float8_e4m3fn),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        delta_r = jnp.where(is_act, row_128 - dst_row, jnp.int32(0))
        if sentinel_py < (1 << 24):
            # Pack 7-bit delta_r (0..127) into unused bits 24..30 so all 7 shift stages
            # move 1 VREG matrix instead of 2 (-50% VALU/rolls, -82% VREG spills).
            state = lax.shift_left(delta_r, jnp.int32(24)) | val
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_state = jnp.roll(state, -sh, axis=0)
                mask_bit = jnp.int32(sh << 24)
                move = (state & mask_bit) != 0
                r_move = (r_state & mask_bit) != 0
                state = jnp.where(r_move, r_state, jnp.where(move, sentinel_v, state))
            return state & jnp.int32(0xFFFFFF)
        for sh in (1, 2, 4, 8, 16, 32, 64):
            r_val = jnp.roll(val, -sh, axis=0)
            r_delta = jnp.roll(delta_r, -sh, axis=0)
            move = (delta_r & sh) != 0
            # Inductive invariant: bit `sh` of remaining delta_r can only be set
            # for rows >= sh, so wrapped rows r >= 128 - sh always have (r_delta & sh) == 0.
            r_move = (r_delta & sh) != 0
            val = jnp.where(r_move, r_val, jnp.where(move, sentinel_v, val))
            if sh < 64:
                delta_r = jnp.where(
                    r_move, r_delta, jnp.where(move, jnp.int32(0), delta_r)
                )
        return val

    def _compact_128x128(val, sentinel_v, rot_idx, row_128, l_128_fp8):
        val = _compact_axis0(val.T, sentinel_v, row_128, l_128_fp8).T
        val = jnp.take_along_axis(val, rot_idx, axis=1)
        return _compact_axis0(val, sentinel_v, row_128, l_128_fp8)

    def _compact_128x128_spiral(
        val, sentinel_v, row_128, lane_128, l_128_fp8, u_128_bf16
    ):
        # Exact spiral 2D compaction: rotate row r by (sum_{i < r} row_cnt[i]) & 127 so
        # every column holds floor(S/128) or ceil(S/128) active keys (imbalance <= 1).
        vt = val.T
        is_act_t = vt < sentinel_v
        dst_t = jnp.matmul(
            l_128_fp8,
            is_act_t.astype(jnp.float8_e4m3fn),
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        row_cnt_1 = dst_t[LANE - 1 : LANE, :] + is_act_t[LANE - 1 : LANE, :].astype(
            jnp.int32
        )
        delta_t = jnp.where(is_act_t, row_128 - dst_t, jnp.int32(0))
        if sentinel_py < (1 << 24):
            state = lax.shift_left(delta_t, jnp.int32(24)) | vt
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_state = jnp.roll(state, -sh, axis=0)
                mask_bit = jnp.int32(sh << 24)
                move = (state & mask_bit) != 0
                r_move = (r_state & mask_bit) != 0
                state = jnp.where(
                    r_move, r_state, jnp.where(move, sentinel_v, state)
                )
            val = (state & jnp.int32(0xFFFFFF)).T
        else:
            for sh in (1, 2, 4, 8, 16, 32, 64):
                r_val = jnp.roll(vt, -sh, axis=0)
                r_delta = jnp.roll(delta_t, -sh, axis=0)
                move = (delta_t & sh) != 0
                r_move = (r_delta & sh) != 0
                vt = jnp.where(r_move, r_val, jnp.where(move, sentinel_v, vt))
                if sh < 64:
                    delta_t = jnp.where(
                        r_move, r_delta, jnp.where(move, jnp.int32(0), delta_t)
                    )
            val = vt.T
        start_c_8 = jnp.matmul(
            jnp.broadcast_to(row_cnt_1, (8, LANE)).astype(jnp.bfloat16),
            u_128_bf16,
            preferred_element_type=jnp.float32,
        ).astype(jnp.int32)
        start_c_col = jnp.broadcast_to(start_c_8[:1, :].T, (LANE, LANE))
        rot_spiral = (lane_128 - start_c_col) & jnp.int32(127)
        val = jnp.take_along_axis(val, rot_spiral, axis=1)
        return _compact_axis0(val, sentinel_v, row_128, l_128_fp8)

    def _kernel(*refs):
        if direct_out32:
            go_ref, me_ref, g_ref, out32_ref, flag_out_ref = refs
            out_mid_ref = None
        else:
            go_ref, me_ref, g_ref, out32_ref, out_mid_ref, flag_out_ref = refs
        sentinel = jnp.int32(sentinel_py)
        go = go_ref[0]
        me = me_ref[0]
        row_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 0)
        lane_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
        in_macro_tok_8 = row_8 * jnp.int32(16) + lax.shift_right_logical(
            lane_8, jnp.int32(3)
        )
        _fast_rot = bool(rotate_rs and ep_size in (8, 16) and (16 % ep_size == 0))
        _slices_per_chip = (16 // ep_size) if _fast_rot else 0
        _sp_shift = _slices_per_chip.bit_length() - 1 if _fast_rot else 0

        if not direct_out32:
            if macros_per_blk > 0:
                used_per_blk = macros_per_blk * r_keep1
                if used_per_blk < LANE:
                    sentinel_pad = jnp.full(
                        (LANE - used_per_blk, LANE),
                        sentinel,
                        dtype=jnp.int32,
                    )
                    for b in range(n_stage2_blks):
                        out_mid_ref[
                            pl.ds(b * LANE + used_per_blk, LANE - used_per_blk), :
                        ] = sentinel_pad
            else:
                used_mid_rows = n_macro * r_keep1
                if used_mid_rows < out_mid_rows:
                    out_mid_ref[
                        pl.ds(used_mid_rows, out_mid_rows - used_mid_rows), :
                    ] = jnp.full(
                        (out_mid_rows - used_mid_rows, LANE),
                        sentinel,
                        dtype=jnp.int32,
                    )

        def _build_packed_slices(m, rotate_slots: bool):
            slices = []
            for j in range(16):
                ids_s = g_ref[pl.ds(pl.multiple_of((j * n_macro + m) * 8, 8), 8), :]
                rel_s = ids_s - go
                is_loc_s = (rel_s >= 0) & (rel_s < jnp.int32(num_local_experts))
                if _fast_rot:
                    _orig_c = j >> _sp_shift
                    _rot_c = (jnp.int32(_orig_c + ep_size - 1) - me) & jnp.int32(
                        ep_size - 1
                    )
                    _sub_j = j & (_slices_per_chip - 1)
                    sort_tok_s = (
                        _rot_c * jnp.int32(chunk_size)
                        + jnp.int32(_sub_j * n_macro * 128)
                        + m * jnp.int32(128)
                        + in_macro_tok_8
                    )
                elif not rotate_rs:
                    sort_tok_s = (
                        jnp.int32(j * n_macro * 128) + m * jnp.int32(128) + in_macro_tok_8
                    )
                else:
                    tok_id_s = (
                        jnp.int32(j * n_macro * 128) + m * jnp.int32(128) + in_macro_tok_8
                    )
                    chip_r = jnp.mod(
                        lax.div(tok_id_s, jnp.int32(chunk_size)) + (ep_size - 1) - me,
                        ep_size,
                    )
                    sort_tok_s = chip_r * jnp.int32(chunk_size) + lax.rem(
                        tok_id_s, jnp.int32(chunk_size)
                    )
                p_s = jnp.where(
                    is_loc_s,
                    lax.shift_left(rel_s, jnp.int32(tok_bits)) | sort_tok_s,
                    sentinel,
                )
                if rotate_slots and (j & 7) != 0:
                    p_s = jnp.roll(p_s, j & 7, axis=1)
                slices.append(p_s)
            return jnp.concatenate(slices, axis=0)

        row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
        l_128_fp8 = (row_128 > lane_128).astype(jnp.float8_e4m3fn)
        u_128_bf16 = (row_128 < lane_128).astype(jnp.bfloat16) if use_spiral_s2 else None
        rot_amt = (row_128 * jnp.int32(17)) & jnp.int32(127)
        rot_idx = (lane_128 - rot_amt) & jnp.int32(127)

        def _stage1_body(m, ovf1):
            # Sample 16 strided 8-row slices across the global batch so replicated/hot
            # experts cannot cluster inside a single Stage-1 tile or Stage-2 quarter.
            # Fast Stage-1 path builds and rotates 8-row slices incrementally (halving VREG
            # pressure); exact 2D lax.cond fallback recomputes packed_blk only on overflow.
            packed_rot = _build_packed_slices(m, rotate_slots=True)
            comp1 = _compact_axis0(packed_rot, sentinel, row_128, l_128_fp8)
            ovf1_1d = jnp.any(comp1[r_keep1 : r_keep1 + 8, :] < sentinel)

            def _fallback_2d(_):
                packed_blk = _build_packed_slices(m, rotate_slots=False)
                if use_spiral_s2:
                    c2 = _compact_128x128_spiral(
                        packed_blk, sentinel, row_128, lane_128, l_128_fp8, u_128_bf16
                    )
                else:
                    c2 = _compact_128x128(
                        packed_blk, sentinel, rot_idx, row_128, l_128_fp8
                    )
                return c2[:r_keep1, :], jnp.any(
                    c2[r_keep1 : r_keep1 + 8, :] < sentinel
                ).astype(jnp.int32)

            kept_rows, hit_ovf = lax.cond(
                ovf1_1d,
                _fallback_2d,
                lambda _: (comp1[:r_keep1, :], jnp.int32(0)),
                operand=None,
            )
            if direct_out32:
                w32 = pl.multiple_of(m * r_keep1, 8)
                out32_ref[pl.ds(w32, r_keep1), :] = kept_rows
            else:
                if macros_per_blk > 0:
                    w0 = pl.multiple_of(
                        lax.div(m, jnp.int32(macros_per_blk)) * jnp.int32(LANE)
                        + lax.rem(m, jnp.int32(macros_per_blk)) * jnp.int32(r_keep1),
                        8,
                    )
                else:
                    w0 = pl.multiple_of(m * r_keep1, 8)
                out_mid_ref[pl.ds(w0, r_keep1), :] = kept_rows
            return ovf1 | hit_ovf

        ovf1_any = lax.fori_loop(0, n_macro, _stage1_body, jnp.int32(0))

        if direct_out32:
            used_32 = n_macro * r_keep1
            if used_32 < out32_rows:
                out32_ref[pl.ds(used_32, out32_rows - used_32), :] = jnp.full(
                    (out32_rows - used_32, LANE), sentinel, dtype=jnp.int32
                )
            ovf2_any = jnp.int32(0)
        else:

            def _stage2_body(b, ovf2):
                r0 = pl.multiple_of(b * LANE, LANE)
                blk = out_mid_ref[pl.ds(r0, LANE), :]
                if use_spiral_s2:
                    comp2 = _compact_128x128_spiral(
                        blk, sentinel, row_128, lane_128, l_128_fp8, u_128_bf16
                    )
                    w0 = pl.multiple_of(b * r_keep2, 8)
                    out32_ref[pl.ds(w0, r_keep2), :] = comp2[:r_keep2, :]
                    hit_ovf2 = jnp.any(
                        comp2[r_keep2 : r_keep2 + 8, :] < sentinel
                    ).astype(jnp.int32)
                elif use_sc1d_s2:
                    comp1 = _compact_axis0(blk, sentinel, row_128, l_128_fp8)
                    ovf2_1d = jnp.any(comp1[r_keep2 : r_keep2 + 8, :] < sentinel)

                    def _fb2d(_):
                        c2 = _compact_128x128(
                            blk, sentinel, rot_idx, row_128, l_128_fp8
                        )
                        return c2[:r_keep2, :], jnp.any(
                            c2[r_keep2 : r_keep2 + 8, :] < sentinel
                        ).astype(jnp.int32)

                    kept2, hit_ovf2 = lax.cond(
                        ovf2_1d,
                        _fb2d,
                        lambda _: (comp1[:r_keep2, :], jnp.int32(0)),
                        operand=None,
                    )
                    w0 = pl.multiple_of(b * r_keep2, 8)
                    out32_ref[pl.ds(w0, r_keep2), :] = kept2
                else:
                    comp2 = _compact_128x128(
                        blk, sentinel, rot_idx, row_128, l_128_fp8
                    )
                    w0 = pl.multiple_of(b * r_keep2, 8)
                    out32_ref[pl.ds(w0, r_keep2), :] = comp2[:r_keep2, :]
                    hit_ovf2 = jnp.any(
                        comp2[r_keep2 : r_keep2 + 8, :] < sentinel
                    ).astype(jnp.int32)
                return ovf2 | hit_ovf2

            ovf2_any = lax.fori_loop(0, n_stage2_blks, _stage2_body, jnp.int32(0))
        tier = jnp.where(
            ovf1_any != 0,
            jnp.int32(2),
            jnp.where(ovf2_any != 0, jnp.int32(1), jnp.int32(0)),
        )
        flag_out_ref[:, :] = jnp.broadcast_to(tier, (8, LANE))

    v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    out_shapes = (
        (
            jax.ShapeDtypeStruct((out32_rows, LANE), jnp.int32),
            jax.ShapeDtypeStruct((8, LANE), jnp.int32),
        )
        if direct_out32
        else (
            jax.ShapeDtypeStruct((out32_rows, LANE), jnp.int32),
            jax.ShapeDtypeStruct((out_mid_rows, LANE), jnp.int32),
            jax.ShapeDtypeStruct((8, LANE), jnp.int32),
        )
    )
    out_specs = [v_spec, v_spec] if direct_out32 else [v_spec, v_spec, v_spec]
    res = pl.pallas_call(
        _kernel,
        out_shape=out_shapes,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[v_spec],
            out_specs=out_specs,
            scratch_shapes=[],
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=16 * 1024 * 1024,
        ),
        interpret=interpret,
        name=(
            f"pallas_compact_local_keys_tg{t_global}_el{num_local_experts}"
            f"{'_rrs' if rotate_rs else ''}"
        ),
    )(go_sp, me_sp, g_2d)
    if direct_out32:
        out32, flag_pad = res
        out_mid = jnp.broadcast_to(
            jnp.int32(sentinel_py), (out_mid_rows * LANE,)
        )
    else:
        out32, out_mid, flag_pad = res
    return out32.reshape(-1), out_mid.reshape(-1), flag_pad[0, 0]


def pallas_bitonic_sort_decode_large_keys(
    x_1d: jax.Array,
    my_id: jax.Array,
    *,
    num_tokens: int,
    chunk_size: int,
    ep_size: int,
    num_local_experts: int,
    rotate_rs: bool,
    pad_out_len: int = 0,
    interpret: bool | object = False,
) -> jax.Array:
    """Pallas VMEM bitonic sort + fused token decode for Tier-1 compacted keys (`64K`/`128K`/`256K`).

    Sorts `M in {4, 8, 16}` contiguous `16,384`-key (`128x128`) blocks inside VMEM using
    low-VREG masks and fused 4/8-block merge stages, optionally emitting `pad_out_len`
    zero-padded output in-place to avoid a trailing HBM `jnp.pad` copy (0-ULP).
    """
    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        _bitonic_n_tiles,
        _bitonic_n_tiles_lowreg,
        _make_bitonic_pack_decode_fns,
    )

    n = int(x_1d.shape[0])
    if n not in (65536, 131072, 262144):
        raise ValueError(f"Expected 65536, 131072, or 262144 compacted keys, got {n}")
    n_blks = n // 16384  # 4 for 64K, 8 for 128K, 16 for 256K
    log2_m = n_blks.bit_length() - 1
    x_2d = x_1d.reshape(n // LANE, LANE)
    out_elems = pad_out_len if pad_out_len >= n else n
    assert out_elems % (LANE * LANE) == 0
    out_rows = out_elems // LANE
    sort_fn = (
        _bitonic_n_tiles_lowreg
        if (n == 65536 and out_elems <= 524288)
        else _bitonic_n_tiles
    )
    me_sp = my_id.reshape(-1)[0:1].astype(jnp.int32)
    _, _decode_tile = _make_bitonic_pack_decode_fns(
        num_tokens=num_tokens,
        chunk_size=chunk_size,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
        rotate_rs=rotate_rs,
        mask_sentinel=True,
    )

    n_rows = n // LANE
    use_hbm_stream = out_rows > n_rows

    def _run_sort_core(me_val, in_ref, out_ref):

        def _phase1_32k(p, asc_dir: bool):
            r0 = pl.multiple_of(p * 256, 8)
            r1 = pl.multiple_of(p * 256 + 128, 8)
            t0 = sort_fn(
                [in_ref[pl.ds(r0 + b * 8, 8), :] for b in range(16)], 16, True
            )
            for b in range(16):
                out_ref[pl.ds(r0 + b * 8, 8), :] = t0[b]
            t1 = sort_fn(
                [in_ref[pl.ds(r1 + b * 8, 8), :] for b in range(16)], 16, False
            )
            hi = []
            for b in range(16):
                a, c = out_ref[pl.ds(r0 + b * 8, 8), :], t1[b]
                if asc_dir:
                    out_ref[pl.ds(r0 + b * 8, 8), :] = jnp.minimum(a, c)
                    hi.append(jnp.maximum(a, c))
                else:
                    out_ref[pl.ds(r0 + b * 8, 8), :] = jnp.maximum(a, c)
                    hi.append(jnp.minimum(a, c))
            hi_s = sort_fn(hi, 16, asc_dir, start_k=13, end_k=14)
            for b in range(16):
                out_ref[pl.ds(r1 + b * 8, 8), :] = hi_s[b]
            lo_s = sort_fn(
                [out_ref[pl.ds(r0 + b * 8, 8), :] for b in range(16)],
                16,
                asc_dir,
                start_k=13,
                end_k=14,
            )
            for b in range(16):
                out_ref[pl.ds(r0 + b * 8, 8), :] = lo_s[b]

        def _phase1_quad(q, _):
            _phase1_32k(q * 2, True)
            _phase1_32k(q * 2 + 1, False)
            return _

        lax.fori_loop(0, n_blks // 4, _phase1_quad, 0)

        def _cmp_xchg_blocks(b0_idx: int, b1_idx: int, asc_dir: bool):
            r0 = pl.multiple_of(b0_idx * 128, 8)
            r1 = pl.multiple_of(b1_idx * 128, 8)

            def _tile_cx(t, _):
                off = pl.multiple_of(t * 8, 8)
                a = out_ref[pl.ds(r0 + off, 8), :]
                c = out_ref[pl.ds(r1 + off, 8), :]
                if asc_dir:
                    out_ref[pl.ds(r0 + off, 8), :] = jnp.minimum(a, c)
                    out_ref[pl.ds(r1 + off, 8), :] = jnp.maximum(a, c)
                else:
                    out_ref[pl.ds(r0 + off, 8), :] = jnp.maximum(a, c)
                    out_ref[pl.ds(r1 + off, 8), :] = jnp.minimum(a, c)
                return _

            lax.fori_loop(0, 16, _tile_cx, 0)

        def _cx(x, y, asc_d: bool):
            return (
                (jnp.minimum(x, y), jnp.maximum(x, y))
                if asc_d
                else (jnp.maximum(x, y), jnp.minimum(x, y))
            )

        def _fused_group4(base_b: int, asc_dir: bool):
            def _tile_g4(t, _):
                off = pl.multiple_of(t * 8, 8)
                v = [
                    out_ref[pl.ds(pl.multiple_of((base_b + i) * 128 + off, 8), 8), :]
                    for i in range(4)
                ]
                v[0], v[2] = _cx(v[0], v[2], asc_dir)
                v[1], v[3] = _cx(v[1], v[3], asc_dir)
                v[0], v[1] = _cx(v[0], v[1], asc_dir)
                v[2], v[3] = _cx(v[2], v[3], asc_dir)
                for i in range(4):
                    out_ref[pl.ds(pl.multiple_of((base_b + i) * 128 + off, 8), 8), :] = v[i]
                return _

            lax.fori_loop(0, 16, _tile_g4, 0)

        def _fused_group8(base_b: int, asc_dir: bool):
            def _tile_g8(t, _):
                off = pl.multiple_of(t * 8, 8)
                v = [
                    out_ref[pl.ds(pl.multiple_of((base_b + i) * 128 + off, 8), 8), :]
                    for i in range(8)
                ]
                for i in range(4):
                    v[i], v[i + 4] = _cx(v[i], v[i + 4], asc_dir)
                for i in (0, 1, 4, 5):
                    v[i], v[i + 2] = _cx(v[i], v[i + 2], asc_dir)
                for i in (0, 2, 4, 6):
                    v[i], v[i + 1] = _cx(v[i], v[i + 1], asc_dir)
                for i in range(8):
                    out_ref[pl.ds(pl.multiple_of((base_b + i) * 128 + off, 8), 8), :] = v[i]
                return _

            lax.fori_loop(0, 16, _tile_g8, 0)

        def _merge_blk(b_idx, asc_dir: bool, do_decode: bool):
            rb = pl.multiple_of(b_idx * 128, 8)
            tiles = [out_ref[pl.ds(rb + b * 8, 8), :] for b in range(16)]
            merged = sort_fn(tiles, 16, asc_dir, start_k=13, end_k=14)
            for b in range(16):
                out_ref[pl.ds(rb + b * 8, 8), :] = (
                    _decode_tile(merged[b], me_val) if do_decode else merged[b]
                )

        for k_blk in range(2, log2_m + 1):
            is_final = k_blk == log2_m
            grp = 1 << k_blk
            if k_blk == 2:
                for base_b in range(0, n_blks, 4):
                    _fused_group4(base_b, True if is_final else ((base_b & 4) == 0))
            elif k_blk == 3:
                for base_b in range(0, n_blks, 8):
                    _fused_group8(base_b, True if is_final else ((base_b & 8) == 0))
            else:
                for step_blk in range(k_blk - 1, -1, -1):
                    dist = 1 << step_blk
                    for b0 in range(n_blks):
                        if (b0 & dist) == 0:
                            b1 = b0 | dist
                            asc_dir = True if is_final else ((b0 & grp) == 0)
                            _cmp_xchg_blocks(b0, b1, asc_dir)
            if is_final:
                lax.fori_loop(
                    0, n_blks, lambda m, u: (_merge_blk(m, True, True), u)[1], 0
                )
            else:
                n_pairs_g = n_blks // (2 * grp)
                for pg in range(n_pairs_g):
                    base_even = pg * 2 * grp
                    base_odd = base_even + grp
                    lax.fori_loop(
                        0,
                        grp,
                        lambda j, u, be=base_even, bo=base_odd: (
                            _merge_blk(be + j, True, False),
                            _merge_blk(bo + j, False, False),
                            u,
                        )[2],
                        0,
                    )
    if use_hbm_stream and n == 65536:
        _rem_z = out_rows - n_rows
        z_blk_rows = 512 if (_rem_z % 512 == 0) else (256 if (_rem_z % 256 == 0) else LANE)
        n_tail_blks = _rem_z // z_blk_rows

        def _cx(x, y, asc_d: bool):
            return (
                (jnp.minimum(x, y), jnp.maximum(x, y))
                if asc_d
                else (jnp.maximum(x, y), jnp.minimum(x, y))
            )

        def _kern(me_ref, in_ref, out_hbm_ref, scr_ref, zero_ref, dma_sems):
            me_val = me_ref[0]
            zero_ref[:, :] = jnp.zeros((z_blk_rows, LANE), dtype=jnp.int32)
            inflight_z = []
            next_zb = 0

            def _drain_z():
                for cz in inflight_z:
                    cz.wait()
                inflight_z.clear()

            def _step_z():
                nonlocal next_zb
                _drain_z()
                for s_i in range(4):
                    if next_zb < n_tail_blks:
                        r_dst = pl.multiple_of(n_rows + next_zb * z_blk_rows, LANE)
                        cz = pltpu.make_async_copy(
                            zero_ref,
                            out_hbm_ref.at[pl.ds(r_dst, z_blk_rows), :],
                            dma_sems.at[4 + s_i],
                        )
                        cz.start()
                        inflight_z.append(cz)
                        next_zb += 1

            def _phase1_32k_ovz(p_idx: int, asc_dir: bool):
                r0 = pl.multiple_of(p_idx * 256, 8)
                r1 = pl.multiple_of(p_idx * 256 + 128, 8)
                t0 = sort_fn([in_ref[pl.ds(r0 + b * 8, 8), :] for b in range(16)], 16, True)
                for b in range(16):
                    scr_ref[pl.ds(r0 + b * 8, 8), :] = t0[b]
                t1 = sort_fn([in_ref[pl.ds(r1 + b * 8, 8), :] for b in range(16)], 16, False)
                hi = []
                for b in range(16):
                    a, c = scr_ref[pl.ds(r0 + b * 8, 8), :], t1[b]
                    if asc_dir:
                        scr_ref[pl.ds(r0 + b * 8, 8), :] = jnp.minimum(a, c)
                        hi.append(jnp.maximum(a, c))
                    else:
                        scr_ref[pl.ds(r0 + b * 8, 8), :] = jnp.maximum(a, c)
                        hi.append(jnp.minimum(a, c))
                hi_s = sort_fn(hi, 16, asc_dir, start_k=13, end_k=14)
                for b in range(16):
                    scr_ref[pl.ds(r1 + b * 8, 8), :] = hi_s[b]
                lo_s = sort_fn(
                    [scr_ref[pl.ds(r0 + b * 8, 8), :] for b in range(16)],
                    16, asc_dir, start_k=13, end_k=14,
                )
                for b in range(16):
                    scr_ref[pl.ds(r0 + b * 8, 8), :] = lo_s[b]

            _step_z()
            _phase1_32k_ovz(0, True)
            _step_z()
            _phase1_32k_ovz(1, False)
            _step_z()
            def _tile_g4_ovz(t, _):
                off = pl.multiple_of(t * 8, 8)
                v = [scr_ref[pl.ds(pl.multiple_of(i * 128 + off, 8), 8), :] for i in range(4)]
                v[0], v[2] = _cx(v[0], v[2], True)
                v[1], v[3] = _cx(v[1], v[3], True)
                v[0], v[1] = _cx(v[0], v[1], True)
                v[2], v[3] = _cx(v[2], v[3], True)
                for i in range(4):
                    scr_ref[pl.ds(pl.multiple_of(i * 128 + off, 8), 8), :] = v[i]
                return _

            lax.fori_loop(0, 16, _tile_g4_ovz, 0)
            _step_z()
            act_copies = []
            for m in range(4):
                rb = pl.multiple_of(m * 128, 8)
                merged = sort_fn(
                    [scr_ref[pl.ds(rb + b * 8, 8), :] for b in range(16)],
                    16, True, start_k=13, end_k=14,
                )
                for b in range(16):
                    scr_ref[pl.ds(rb + b * 8, 8), :] = _decode_tile(merged[b], me_val)
                ca = pltpu.make_async_copy(
                    scr_ref.at[pl.ds(m * LANE, LANE), :],
                    out_hbm_ref.at[pl.ds(m * LANE, LANE), :],
                    dma_sems.at[m],
                )
                ca.start()
                act_copies.append(ca)
                _step_z()
            while next_zb < n_tail_blks:
                _step_z()
            _drain_z()
            for ca in act_copies:
                ca.wait()

        out_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        scr_shapes = (
            pltpu.VMEM((n_rows, LANE), jnp.int32),
            pltpu.VMEM((z_blk_rows, LANE), jnp.int32),
            pltpu.SemaphoreType.DMA((8,)),
        )
    elif use_hbm_stream:
        n_tail_blks = (out_rows - n_rows) // LANE

        def _kern(me_ref, in_ref, out_hbm_ref, scr_ref, zero_ref, dma_sems):
            _run_sort_core(me_ref[0], in_ref, scr_ref)
            zero_ref[:, :] = jnp.zeros((LANE, LANE), dtype=jnp.int32)
            c_act = pltpu.make_async_copy(
                scr_ref,
                out_hbm_ref.at[pl.ds(0, n_rows), :],
                dma_sems.at[0],
            )
            c_act.start()

            def _z_body(zb, _):
                r_dst = pl.multiple_of(n_rows + zb * LANE, LANE)
                cz = pltpu.make_async_copy(
                    zero_ref,
                    out_hbm_ref.at[pl.ds(r_dst, LANE), :],
                    dma_sems.at[1],
                )
                cz.start()
                cz.wait()
                return _

            lax.fori_loop(0, n_tail_blks, _z_body, 0)
            c_act.wait()

        out_spec = pl.BlockSpec(memory_space=pltpu.HBM)
        scr_shapes = (
            pltpu.VMEM((n_rows, LANE), jnp.int32),
            pltpu.VMEM((LANE, LANE), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        )
    else:

        def _kern(me_ref, in_ref, out_ref):
            _run_sort_core(me_ref[0], in_ref, out_ref)

        out_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
        scr_shapes = ()

    call_kw = dict(
        out_shape=jax.ShapeDtypeStruct((out_rows, LANE), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
            out_specs=out_spec,
            scratch_shapes=scr_shapes,
        ),
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"pallas_bitonic_sort_decode_{n}{'_hbm' if use_hbm_stream else ''}{'_rot' if rotate_rs else ''}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_kern, **call_kw)(me_sp, x_2d).reshape(-1)


def pallas_count_experts_256(
    exp_masked: jax.Array,
    *,
    num_experts: int = 256,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Count active expert occurrences in ``0..num_experts-1`` via VMEM+MXU without HBM one-hot."""
    if num_experts != 256:
        raise ValueError(f"pallas_count_experts_256 requires num_experts=256, got {num_experts}")
    flat = exp_masked.reshape(-1).astype(jnp.int32)
    n_elem = int(flat.shape[0])
    pad = (-n_elem) % (8 * LANE)
    if pad > 0:
        flat = jnp.pad(flat, (0, pad), constant_values=jnp.int32(num_experts))
    n_rows = int(flat.shape[0]) // LANE
    x_2d = flat.reshape(n_rows, LANE)
    blk_rows = min(512, n_rows)
    while n_rows % blk_rows != 0:
        blk_rows //= 2
    n_blks = n_rows // blk_rows
    n_vregs = blk_rows // 8

    def _hist_kernel(x_ref, out_ref, acc0_ref, acc1_ref):
        row_iota_0 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        row_iota_1 = row_iota_0 + jnp.int32(LANE)

        @pl.when(pl.program_id(0) == 0)
        def _init():
            acc0_ref[:, :] = jnp.zeros((LANE, LANE), dtype=jnp.int32)
            acc1_ref[:, :] = jnp.zeros((LANE, LANE), dtype=jnp.int32)

        def _vreg_step(g, carry):
            a0_c, a1_c = carry
            x8 = x_ref[pl.ds(g * 8, 8), :]
            for k in range(8):
                v = x8[k : k + 1, :]
                a0_c = a0_c + (v == row_iota_0).astype(jnp.int32)
                a1_c = a1_c + (v == row_iota_1).astype(jnp.int32)
            return a0_c, a1_c

        a0, a1 = lax.fori_loop(
            0, n_vregs, _vreg_step, (acc0_ref[:, :], acc1_ref[:, :])
        )
        acc0_ref[:, :] = a0
        acc1_ref[:, :] = a1

        @pl.when(pl.program_id(0) == n_blks - 1)
        def _reduce():
            ones = jnp.ones((LANE, LANE), dtype=jnp.bfloat16)
            outs = []
            for a_mat in (a0, a1):
                lo = (a_mat & jnp.int32(127)).astype(jnp.bfloat16)
                hi = lax.shift_right_logical(a_mat, jnp.int32(7)).astype(jnp.bfloat16)
                cnt_col = (
                    lax.shift_left(
                        jnp.matmul(
                            hi, ones, preferred_element_type=jnp.float32
                        ).astype(jnp.int32),
                        jnp.int32(7),
                    )
                    + jnp.matmul(
                        lo, ones, preferred_element_type=jnp.float32
                    ).astype(jnp.int32)
                ).T
                outs.append(cnt_col[:8, :])
            out_ref[:, :] = jnp.concatenate(outs, axis=1)

    call_kw = dict(
        out_shape=jax.ShapeDtypeStruct((8, 256), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec((blk_rows, LANE), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((8, 256), lambda i: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((LANE, LANE), jnp.int32),
                pltpu.VMEM((LANE, LANE), jnp.int32),
            ],
            grid=(n_blks,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        name=f"pallas_hist256_n{n_rows}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_hist_kernel, **call_kw)(x_2d)[0, :]


def pallas_count_ranks(
    global_topk_ids: jax.Array,
    *,
    ep_size: int,
    num_local_experts: int,
    interpret: bool | pltpu.InterpretParams = False,
) -> jax.Array:
    """Count occurrences per EP rank ``[0, ep_size)`` via VMEM SWAR-8 without HBM temps.

    Entries ``x`` with ``0 <= x < ep_size * num_local_experts`` increment rank
    ``x // num_local_experts``; sentinel/padding IDs outside that range are ignored.
    """
    if ep_size not in (8, 16) or num_local_experts <= 0:
        raise ValueError(
            f"pallas_count_ranks requires ep_size in (8, 16) and num_local_experts > 0, "
            f"got ep_size={ep_size}, num_local_experts={num_local_experts}"
        )
    flat = global_topk_ids.reshape(-1).astype(jnp.int32)
    n_elem = int(flat.shape[0])
    pad = (-n_elem) % (LANE * LANE)
    if pad > 0:
        flat = jnp.pad(
            flat, (0, pad), constant_values=jnp.int32(ep_size * num_local_experts)
        )
    n_rows = int(flat.shape[0]) // LANE
    x_2d = flat.reshape(n_rows, LANE)
    blk_rows = 512 if n_rows % 512 == 0 else (256 if n_rows % 256 == 0 else LANE)
    n_blks = n_rows // blk_rows
    n_macro = blk_rows // LANE
    is_pow2_nloc = (num_local_experts & (num_local_experts - 1)) == 0
    nloc_shift = (num_local_experts.bit_length() - 1) if is_pow2_nloc else 0

    def _rank_hist_kernel(x_ref, out_ref, acc_ref):
        total_exp_i = jnp.int32(ep_size * num_local_experts)
        @pl.when(pl.program_id(0) == 0)
        def _init():
            acc_ref[:, :] = jnp.zeros((ep_size, LANE), dtype=jnp.int32)

        acc = acc_ref[:, :]
        for m in range(n_macro):
            x = x_ref[pl.ds(m * LANE, LANE), :]
            is_v = (x >= jnp.int32(0)) & (x < total_exp_i)
            if is_pow2_nloc:
                own = lax.shift_right_logical(x, jnp.int32(nloc_shift))
            else:
                rem = jnp.where(is_v, x, jnp.int32(0))
                own = jnp.zeros_like(x)
                bit = ep_size // 2
                while bit >= 1:
                    thresh = jnp.int32(bit * num_local_experts)
                    take = rem >= thresh
                    own = own | jnp.where(take, jnp.int32(bit), jnp.int32(0))
                    rem = jnp.where(take, rem - thresh, rem)
                    bit //= 2
            nib_bit = lax.shift_left(
                jnp.int32(1), lax.shift_left(own & jnp.int32(7), jnp.int32(2))
            )
            orows = []
            for g in range(ep_size // 8):
                if ep_size == 8:
                    m_g = jnp.where(is_v, nib_bit, jnp.int32(0))
                else:
                    cond_g = is_v & (
                        (own < jnp.int32(8)) if g == 0 else (own >= jnp.int32(8))
                    )
                    m_g = jnp.where(cond_g, nib_bit, jnp.int32(0))
                v0 = m_g[pl.ds(0, 8), :]
                for kk in range(1, 8):
                    v0 = v0 + m_g[pl.ds(kk * 8, 8), :]
                v1 = m_g[pl.ds(64, 8), :]
                for kk in range(9, 16):
                    v1 = v1 + m_g[pl.ds(kk * 8, 8), :]
                s_lo = jnp.sum(
                    v0 & jnp.int32(0x0F0F0F0F), axis=0, keepdims=True
                ) + jnp.sum(v1 & jnp.int32(0x0F0F0F0F), axis=0, keepdims=True)
                s_hi = jnp.sum(
                    lax.shift_right_logical(v0, jnp.int32(4)) & jnp.int32(0x0F0F0F0F),
                    axis=0,
                    keepdims=True,
                ) + jnp.sum(
                    lax.shift_right_logical(v1, jnp.int32(4)) & jnp.int32(0x0F0F0F0F),
                    axis=0,
                    keepdims=True,
                )
                for j in range(8):
                    src_s = s_lo if (j & 1) == 0 else s_hi
                    orows.append(
                        lax.shift_right_logical(src_s, jnp.int32(8 * (j >> 1)))
                        & jnp.int32(255)
                    )
            acc = acc + jnp.concatenate(orows, axis=0)
        acc_ref[:, :] = acc

        @pl.when(pl.program_id(0) == n_blks - 1)
        def _finish():
            out_ref[:, :] = jnp.broadcast_to(
                jnp.sum(acc, axis=1, keepdims=True), (ep_size, LANE)
            )

    call_kw = dict(
        out_shape=jax.ShapeDtypeStruct((ep_size, LANE), jnp.int32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            in_specs=[pl.BlockSpec((blk_rows, LANE), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((ep_size, LANE), lambda i: (0, 0)),
            scratch_shapes=[pltpu.VMEM((ep_size, LANE), jnp.int32)],
            grid=(n_blks,),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=32 * 1024 * 1024,
        ),
        name=f"pallas_count_ranks_ep{ep_size}_e{num_local_experts}_n{n_rows}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    return pl.pallas_call(_rank_hist_kernel, **call_kw)(x_2d)[:, 0]


def pallas_fused_qblock_sortfree_route(
    u8_global_topk_ids: jax.Array,
    u8_local_topk_ids: jax.Array,
    go_val: jax.Array,
    my_id: jax.Array,
    valid_tokens: jax.Array | None = None,
    *,
    ep_size: int,
    num_local_experts: int,
    num_base_local: int,
    topk: int = 8,
    quantum: int = 128,
    tok_stride: int = 0,
    tok_chunk: int = 0,
    tok_off: int = 0,
    has_pad_sentinel: bool = True,
    zero_local_start: bool = True,
    native_pack: bool = True,
    compact_rotate_rs: bool = True,
    skip_sentinel_bucket: bool = True,
    return_rank_cnts: bool = True,
    bitonic_stage_a: bool = False,
    fast_stage_b: bool = False,
    omit_omid_on_tier0: bool = False,
    interpret: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array, jax.Array],
]:
    """Single-kernel VMEM+MXU fusion of q_block remap + sortfree routing + rank counts + compact keys.

    Reads ``uint8`` routing IDs directly into VMEM (zero intermediate HBM roundtrips between
    ``q_block`` remapping, ``local_inv_perm_and_counts``, ``count_ranks``, and
    ``compact_local_packed_keys``). Supports both ``128``-block and ``256``-block
    two-half water-filling plus up to ``16`` EPLB replicas (0-ULP).
    """
    num_replicas = num_local_experts - num_base_local
    t_local = int(u8_local_topk_ids.shape[0])
    t_global = int(u8_global_topk_ids.shape[0])
    num_experts = ep_size * num_local_experts
    total_elems = t_global * topk
    total_rows = total_elems // LANE
    n_blocks, q_eff = resolve_qblock_params(total_elems, ep_size, quantum)
    n_macro = total_rows // LANE
    blks_per_macro = n_blocks // n_macro
    rows_per_blk = LANE // blks_per_macro
    use_two_halves = n_blocks > 128

    assert ep_size in (8, 16) and num_base_local in (16, 32) and topk == 8
    assert t_global == ep_size * t_local and total_rows % LANE == 0
    assert blks_per_macro in (1, 2, 4, 8, 16) and n_blocks <= 256
    assert 1 <= num_replicas <= 16 and rows_per_blk <= 128 and rows_per_blk % 8 == 0
    assert native_pack

    total_id_buckets = (
        num_experts if (skip_sentinel_bucket or not has_pad_sentinel) else (num_experts + 1)
    )
    b_strips = (total_id_buckets + LANE - 1) // LANE
    b_pad = b_strips * LANE
    n_tok_blks = t_local // LANE
    g_rows_per_chip = (t_local * topk) // LANE
    rows_per_rank = g_rows_per_chip

    ck_cfg = _compact_keys_cfg(
        t_global=t_global,
        topk=topk,
        ep_size=ep_size,
        num_local_experts=num_local_experts,
    )
    use_bitonic_a = (
        bitonic_stage_a
        and topk == 8
        and n_tok_blks in (4, 8, 12, 16, 24, 32)
        and num_experts
        < (
            1
            << (
                30
                - (
                    15
                    if n_tok_blks in (24, 32)
                    else (14 if n_tok_blks in (12, 16) else (13 if n_tok_blks == 8 else 12))
                )
            )
        )
    )
    hdr_len = 2 + ep_size + num_local_experts * ep_size
    tot_hdr_need = hdr_len + ep_size
    hdr_strips = (tot_hdr_need + LANE - 1) // LANE
    hdr_pad_len = hdr_strips * LANE
    gs_strips = (num_experts + LANE - 1) // LANE
    gs_pad_len = gs_strips * LANE

    u8_g_2d = u8_global_topk_ids.reshape(total_rows, LANE)
    vt_val = (
        valid_tokens.reshape(-1)[0].astype(jnp.int32)
        if valid_tokens is not None
        else jnp.int32((ep_size * tok_stride) if tok_stride > 0 else t_global)
    )
    meta_sp = jnp.stack(
        [
            go_val.reshape(-1)[0].astype(jnp.int32),
            my_id.reshape(-1)[0].astype(jnp.int32),
            vt_val,
        ]
    )
    assert tok_stride == 0 or tok_chunk > 0
    use_tok_stride = bool(tok_stride > 0 and tok_chunk > 0)
    tc_po2 = bool(use_tok_stride and (tok_chunk & (tok_chunk - 1)) == 0)
    tc_sh = (tok_chunk.bit_length() - 1) if tc_po2 else 0
    tc_mask = (tok_chunk - 1) if tc_po2 else 0
    tc_div3 = bool(
        use_tok_stride
        and not tc_po2
        and tok_chunk > 0
        and (tok_chunk % 3 == 0)
        and (((tok_chunk // 3) & ((tok_chunk // 3) - 1)) == 0)
        and (t_global // max(1, tok_chunk // 3)) < 65536
    )
    tc_d3_sh = ((tok_chunk // 3).bit_length() - 1) if tc_div3 else 0
    base_shift = num_base_local.bit_length() - 1
    base_mask = num_base_local - 1
    oh_dtype = jnp.float8_e4m3fn
    _omit_omid = bool(omit_omid_on_tier0 and not ck_cfg["direct_out32"])

    def _kern(*refs):
        if ck_cfg["direct_out32"]:
            (
                meta_ref,
                g_u8_ref,
                inv_out_ref,
                gs_out_ref,
                hdr_out_ref,
                o32_out_ref,
                flag_out_ref,
                oh_vmem_ref,
                vg_vmem_ref,
                vk_lut_ref,
            ) = refs
            o_mid_out_ref = None
        elif _omit_omid:
            (
                meta_ref,
                g_u8_ref,
                inv_out_ref,
                gs_out_ref,
                hdr_out_ref,
                o32_out_ref,
                o_mid_hbm_ref,
                flag_out_ref,
                oh_vmem_ref,
                vg_vmem_ref,
                vk_lut_ref,
                o_mid_out_ref,
                omid_dma_sem,
            ) = refs
        else:
            (
                meta_ref,
                g_u8_ref,
                inv_out_ref,
                gs_out_ref,
                hdr_out_ref,
                o32_out_ref,
                o_mid_out_ref,
                flag_out_ref,
                oh_vmem_ref,
                vg_vmem_ref,
                vk_lut_ref,
            ) = refs

        go = meta_ref[0]
        me = meta_ref[1]
        vt_s = meta_ref[2]
        sent_base = jnp.int32(ep_size * num_base_local)
        lane_8 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
        lane_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 1)
        row_128 = lax.broadcasted_iota(jnp.int32, (LANE, LANE), 0)
        u_128 = (row_128 < lane_128).astype(jnp.bfloat16)
        ones_128 = jnp.ones((LANE, LANE), dtype=jnp.bfloat16)

        def _load_g_u8(r_st, n_r: int):
            x_raw = g_u8_ref[pl.ds(r_st, n_r), :].astype(jnp.int32)
            if valid_tokens is None:
                return x_raw
            lin_t = (
                r_st + lax.broadcasted_iota(jnp.int32, (n_r, LANE), 0)
            ) * jnp.int32(16) + lax.shift_right_logical(
                lax.broadcasted_iota(jnp.int32, (n_r, LANE), 1), jnp.int32(3)
            )
            if use_tok_stride:
                if tc_po2:
                    rk_t = lax.shift_right_logical(lin_t, jnp.int32(tc_sh))
                    rem_t = lin_t & jnp.int32(tc_mask)
                elif tc_div3:
                    rk_t = lax.shift_right_logical(
                        lax.shift_right_logical(lin_t, jnp.int32(tc_d3_sh))
                        * jnp.int32(43691),
                        jnp.int32(17),
                    )
                    rem_t = lin_t - rk_t * jnp.int32(tok_chunk)
                else:
                    rk_t = lax.div(lin_t, jnp.int32(tok_chunk))
                    rem_t = lin_t - rk_t * jnp.int32(tok_chunk)
                tok_i = (
                    rk_t * jnp.int32(tok_stride)
                    + jnp.int32(tok_off)
                    + rem_t
                )
            else:
                tok_i = lin_t
            return jnp.where(tok_i < vt_s, x_raw, sent_base)

        # Stage Q1: q_block Pass 1 (SWAR-8 owner with hoisted unpack + replica).
        n_rep_g = (num_replicas + 7) // 8
        n_bcs_mats = (2 * n_rep_g) if use_two_halves else n_rep_g
        n_own_g = ep_size // 8
        n_own_pk = 4 * n_own_g
        batch_q1_swar16 = blks_per_macro <= 8

        def _qb_pass1(m, carry):
            own_pk = list(carry[:n_own_pk])
            bcs_list = list(carry[n_own_pk:])
            r0 = pl.multiple_of(m * LANE, LANE)
            x = _load_g_u8(r0, LANE)
            own = lax.shift_right_logical(x, jnp.int32(base_shift))
            nib_bit = lax.shift_left(
                jnp.int32(1), lax.shift_left(own & jnp.int32(7), jnp.int32(2))
            )
            _e8_x_hi = jnp.int32(8 * num_base_local)
            for g in range(n_own_g):
                if ep_size == 8:
                    cond_g = (x >= jnp.int32(num_replicas)) & (x < jnp.int32(ep_size * num_base_local))
                elif g == 0:
                    cond_g = (x >= jnp.int32(num_replicas)) & (x < _e8_x_hi)
                else:
                    cond_g = (x >= _e8_x_hi) & (x < jnp.int32(ep_size * num_base_local))
                m_g = jnp.where(cond_g, nib_bit, jnp.int32(0))
                v0 = m_g[pl.ds(0, 8), :]
                for kk in range(1, 8):
                    v0 = v0 + m_g[pl.ds(kk * 8, 8), :]
                v1 = m_g[pl.ds(64, 8), :]
                for kk in range(9, 16):
                    v1 = v1 + m_g[pl.ds(kk * 8, 8), :]
                acc_lo = (v0 & jnp.int32(0x0F0F0F0F)) + (v1 & jnp.int32(0x0F0F0F0F))
                acc_hi = (
                    lax.shift_right_logical(v0, jnp.int32(4)) & jnp.int32(0x0F0F0F0F)
                ) + (lax.shift_right_logical(v1, jnp.int32(4)) & jnp.int32(0x0F0F0F0F))
                own_pk[4 * g + 0] = own_pk[4 * g + 0] + (acc_lo & jnp.int32(0x00FF00FF))
                own_pk[4 * g + 1] = own_pk[4 * g + 1] + (
                    lax.shift_right_logical(acc_lo, jnp.int32(8)) & jnp.int32(0x00FF00FF)
                )
                own_pk[4 * g + 2] = own_pk[4 * g + 2] + (acc_hi & jnp.int32(0x00FF00FF))
                own_pk[4 * g + 3] = own_pk[4 * g + 3] + (
                    lax.shift_right_logical(acc_hi, jnp.int32(8)) & jnp.int32(0x00FF00FF)
                )
            blk_base = m * jnp.int32(blks_per_macro)
            n_v_blk = rows_per_blk // 8
            for rg in range(n_rep_g):
                r_lo = rg * 8
                r_cnt_g = min(8, num_replicas - r_lo)
                if r_lo == 0:
                    xr = x
                    is_rg = x < jnp.int32(r_cnt_g)
                else:
                    xr = x - jnp.int32(r_lo)
                    is_rg = (xr >= 0) & (xr < jnp.int32(r_cnt_g))
                m_rep = jnp.where(
                    is_rg,
                    lax.shift_left(
                        jnp.int32(1), lax.shift_left(xr & jnp.int32(7), jnp.int32(2))
                    ),
                    jnp.int32(0),
                )
                if batch_q1_swar16:
                    sb_rows_lh = []
                    for sb in range(blks_per_macro):
                        b0 = sb * n_v_blk
                        acc_lo_sb = jnp.zeros((8, LANE), dtype=jnp.int32)
                        acc_hi_sb = jnp.zeros((8, LANE), dtype=jnp.int32)
                        for c0 in range(0, n_v_blk, 8):
                            c1 = min(n_v_blk, c0 + 8)
                            v_sb = m_rep[pl.ds((b0 + c0) * 8, 8), :]
                            for kk in range(c0 + 1, c1):
                                v_sb = v_sb + m_rep[pl.ds((b0 + kk) * 8, 8), :]
                            acc_lo_sb = acc_lo_sb + (v_sb & jnp.int32(0x0F0F0F0F))
                            acc_hi_sb = acc_hi_sb + (
                                lax.shift_right_logical(v_sb, jnp.int32(4))
                                & jnp.int32(0x0F0F0F0F)
                            )
                        sb_rows_lh.append(jnp.sum(acc_lo_sb, axis=0, keepdims=True))
                        sb_rows_lh.append(jnp.sum(acc_hi_sb, axis=0, keepdims=True))
                    n_lh = 2 * blks_per_macro
                    lh_pad = ((n_lh + 7) // 8) * 8
                    if lh_pad > n_lh:
                        sb_rows_lh.extend(
                            [jnp.zeros((1, LANE), dtype=jnp.int32)] * (lh_pad - n_lh)
                        )
                    s_lh_mat = jnp.concatenate(sb_rows_lh, axis=0)
                    sum_ev = jnp.broadcast_to(
                        jnp.sum(
                            s_lh_mat & jnp.int32(0x00FF00FF), axis=1, keepdims=True
                        ),
                        (lh_pad, LANE),
                    )
                    sum_od = jnp.broadcast_to(
                        jnp.sum(
                            lax.shift_right_logical(s_lh_mat, jnp.int32(8))
                            & jnp.int32(0x00FF00FF),
                            axis=1,
                            keepdims=True,
                        ),
                        (lh_pad, LANE),
                    )
                    for sb in range(blks_per_macro):
                        ev_lo = sum_ev[2 * sb : 2 * sb + 1, :]
                        ev_hi = sum_ev[2 * sb + 1 : 2 * sb + 2, :]
                        od_lo = sum_od[2 * sb : 2 * sb + 1, :]
                        od_hi = sum_od[2 * sb + 1 : 2 * sb + 2, :]
                        r_tot = jnp.concatenate(
                            [
                                ev_lo & jnp.int32(0xFFFF),
                                ev_hi & jnp.int32(0xFFFF),
                                od_lo & jnp.int32(0xFFFF),
                                od_hi & jnp.int32(0xFFFF),
                                lax.shift_right_logical(ev_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                                lax.shift_right_logical(ev_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                                lax.shift_right_logical(od_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                                lax.shift_right_logical(od_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                            ],
                            axis=0,
                        )
                        bi = blk_base + jnp.int32(sb)
                        bcs_list[rg] = jnp.where(lane_8 == bi, r_tot, bcs_list[rg])
                        if use_two_halves:
                            bcs_list[n_rep_g + rg] = jnp.where(
                                (lane_8 + jnp.int32(128)) == bi,
                                r_tot,
                                bcs_list[n_rep_g + rg],
                            )
                else:
                    for sb in range(blks_per_macro):
                        b0 = sb * n_v_blk
                        r_tot = jnp.zeros((8, LANE), dtype=jnp.int32)
                        for c0 in range(0, n_v_blk, 8):
                            c1 = min(n_v_blk, c0 + 8)
                            v_sb = m_rep[pl.ds((b0 + c0) * 8, 8), :]
                            for kk in range(c0 + 1, c1):
                                v_sb = v_sb + m_rep[pl.ds((b0 + kk) * 8, 8), :]
                            s_lo = jnp.sum(
                                v_sb & jnp.int32(0x0F0F0F0F), axis=0, keepdims=True
                            )
                            s_hi = jnp.sum(
                                lax.shift_right_logical(v_sb, jnp.int32(4))
                                & jnp.int32(0x0F0F0F0F),
                                axis=0,
                                keepdims=True,
                            )
                            r_cnt = jnp.concatenate(
                                [
                                    (
                                        lax.shift_right_logical(
                                            s_lo if (j & 1) == 0 else s_hi,
                                            jnp.int32(8 * (j >> 1)),
                                        )
                                        & jnp.int32(255)
                                    )
                                    for j in range(8)
                                ],
                                axis=0,
                            )
                            r_tot = r_tot + jnp.broadcast_to(
                                jnp.sum(r_cnt, axis=1, keepdims=True), (8, LANE)
                            )
                        bi = blk_base + jnp.int32(sb)
                        bcs_list[rg] = jnp.where(lane_8 == bi, r_tot, bcs_list[rg])
                        if use_two_halves:
                            bcs_list[n_rep_g + rg] = jnp.where(
                                (lane_8 + jnp.int32(128)) == bi,
                                r_tot,
                                bcs_list[n_rep_g + rg],
                            )
            return (*own_pk, *bcs_list)

        done_q1 = lax.fori_loop(
            0,
            n_macro,
            _qb_pass1,
            tuple(jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(n_own_pk + n_bcs_mats)),
        )
        own_pk_fin = done_q1[:n_own_pk]
        orows_fin = []
        for g in range(n_own_g):
            p_lo0 = jnp.sum(own_pk_fin[4 * g + 0], axis=0, keepdims=True)
            p_lo1 = jnp.sum(own_pk_fin[4 * g + 1], axis=0, keepdims=True)
            p_hi0 = jnp.sum(own_pk_fin[4 * g + 2], axis=0, keepdims=True)
            p_hi1 = jnp.sum(own_pk_fin[4 * g + 3], axis=0, keepdims=True)
            orows_fin.extend([
                p_lo0 & jnp.int32(0xFFFF),
                p_hi0 & jnp.int32(0xFFFF),
                p_lo1 & jnp.int32(0xFFFF),
                p_hi1 & jnp.int32(0xFFFF),
                lax.shift_right_logical(p_lo0, jnp.int32(16)) & jnp.int32(0xFFFF),
                lax.shift_right_logical(p_hi0, jnp.int32(16)) & jnp.int32(0xFFFF),
                lax.shift_right_logical(p_lo1, jnp.int32(16)) & jnp.int32(0xFFFF),
                lax.shift_right_logical(p_hi1, jnp.int32(16)) & jnp.int32(0xFFFF),
            ])
        own_acc = jnp.concatenate(orows_fin, axis=0)
        bcs_lo_mats = done_q1[n_own_pk : n_own_pk + n_rep_g]
        bcs_hi_mats = done_q1[n_own_pk + n_rep_g :] if use_two_halves else None
        own_tot = jnp.broadcast_to(
            jnp.sum(own_acc, axis=1, keepdims=True), (ep_size, LANE)
        )
        base_r = [own_tot[r, 0] for r in range(ep_size)]

        if ep_size >= 16 or (ep_size == 8 and t_local >= 2048):
            vk_vecs_lo, vk_vecs_hi = _qblock_waterfill_lut_vreg(
                own_tot=own_tot,
                bcs_lo_mats=bcs_lo_mats,
                bcs_hi_mats=bcs_hi_mats,
                ep_size=ep_size,
                num_replicas=num_replicas,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                q_eff=q_eff,
                use_two_halves=use_two_halves,
                u_128=u_128,
                max_tiles=total_elems // q_eff,
            )
        else:

            def _bcs_pair_f(k: int):
                rg, rk = k >> 3, k & 7
                bc_lo = jnp.broadcast_to(bcs_lo_mats[rg][rk : rk + 1, :], (8, LANE))
                bc_hi = (
                    jnp.broadcast_to(bcs_hi_mats[rg][rk : rk + 1, :], (8, LANE))
                    if use_two_halves
                    else None
                )
                return bc_lo, bc_hi

            vk_vecs_lo, vk_vecs_hi = _qblock_waterfill_lut(
                base_r=base_r,
                bcs_pair_fn=_bcs_pair_f,
                ep_size=ep_size,
                num_replicas=num_replicas,
                num_local_experts=num_local_experts,
                num_base_local=num_base_local,
                q_eff=q_eff,
                use_two_halves=use_two_halves,
                u_128=u_128,
            )
        _write_vk_lut_ref(
            vk_lut_ref, vk_vecs_lo, vk_vecs_hi, num_replicas, use_two_halves
        )

        # Stage Q2 (+ fused Stage B when return_rank_cnts is False and chip/block aligned).
        _blks_per_chip = n_blocks // ep_size
        _vregs_per_blk = rows_per_blk // 8
        _n_vreg_chip_q2 = g_rows_per_chip // 8
        analytic_act = bool(
            has_pad_sentinel
            and (ep_size * num_base_local) >= 256
            and ((not use_tok_stride) or (tok_chunk == t_local))
        )
        need_act_row = bool(has_pad_sentinel and not analytic_act)
        _can_fuse_q2_sb = bool(
            (not need_act_row)
            and (g_rows_per_chip % 32 == 0)
            and (n_blocks % ep_size == 0)
            and (_n_vreg_chip_q2 == _blks_per_chip * _vregs_per_blk)
            and ((_blks_per_chip % 8 in (0, 4)) or (_blks_per_chip in (3, 6) and rows_per_blk <= 64 and n_blocks <= 48))
            and ((not use_tok_stride) or (tok_chunk == t_local))
            and ((t_local * topk) <= 65535)
        )
        _ce_fin_fused = None
        _rk_fin_fused = None
        if _can_fuse_q2_sb:
            _e_rows_q2 = num_local_experts + 1
            _e_pad_q2 = ((_e_rows_q2 + 7) // 8) * 8
            _lane_e_q2 = lax.broadcasted_iota(jnp.int32, (_e_pad_q2, LANE), 1)
            _n_g8_q2 = (num_local_experts + 7) // 8
            _rem_e_q2 = num_local_experts % 8
            _fold_bef_nib = _rem_e_q2 > 0
            _s_pad_q2 = ((2 * _n_g8_q2 + 7) // 8) * 8
            _fold_bef_row = (not _fold_bef_nib) and (_s_pad_q2 > 2 * _n_g8_q2)
            _intra_tok_32 = (
                lax.broadcasted_iota(jnp.int32, (32, LANE), 0) * jnp.int32(16)
                + lax.shift_right_logical(
                    lax.broadcasted_iota(jnp.int32, (32, LANE), 1), jnp.int32(3)
                )
            )
            _eff_stride_q2 = tok_stride if use_tok_stride else t_local
            _eff_off_q2 = tok_off if use_tok_stride else 0

            _n_rk_g_q2 = ep_size // 8
            _is_po2_nl_q2 = (num_local_experts & (num_local_experts - 1)) == 0
            _nl_sh_q2 = num_local_experts.bit_length() - 1 if _is_po2_nl_q2 else 0
            _nl_tz_q2 = (num_local_experts & -num_local_experts).bit_length() - 1
            _nl_odd_q2 = num_local_experts >> _nl_tz_q2
            _nl_bar_m_q2 = ((1 << 17) + _nl_odd_q2 - 1) // _nl_odd_q2
            _nl_bar_ok_q2 = (
                (not _is_po2_nl_q2)
                and (((num_experts >> _nl_tz_q2) * _nl_bar_m_q2) < (1 << 31))
                and (((num_experts >> _nl_tz_q2) * (_nl_bar_m_q2 * _nl_odd_q2 - (1 << 17))) < (1 << 17))
            )

            def _q2_sb_chip(c, carry_q2):
                if return_rank_cnts:
                    ce_mat, rk_mat = carry_q2
                else:
                    ce_mat = carry_q2
                    rk_mat = None
                r0_c = pl.multiple_of(c * g_rows_per_chip, 32)
                if _blks_per_chip % 8 == 0:
                    vk_chip = vk_lut_ref[
                        pl.ds(pl.multiple_of(c * _blks_per_chip, 8), _blks_per_chip), :
                    ]
                    vk_rows = [
                        jnp.broadcast_to(vk_chip[sb : sb + 1, :], (8, LANE))
                        for sb in range(_blks_per_chip)
                    ]
                elif _blks_per_chip % 8 == 4:
                    r_vk_base = pl.multiple_of(
                        (c * jnp.int32(_blks_per_chip)) & jnp.int32(-8), 8
                    )
                    vk_blk = vk_lut_ref[pl.ds(r_vk_base, _blks_per_chip + 4), :]
                    is_odd_c = (c & jnp.int32(1)) != 0
                    vk_rows = [
                        jnp.broadcast_to(
                            jnp.where(
                                is_odd_c,
                                vk_blk[sb + 4 : sb + 5, :],
                                vk_blk[sb : sb + 1, :],
                            ),
                            (8, LANE),
                        )
                        for sb in range(_blks_per_chip)
                    ]
                else:
                    # _blks_per_chip in (3, 6) with n_blocks <= 96: r_vk_base + 16 <= 112 <= 128 (in-bounds).
                    c_blk0 = c * jnp.int32(_blks_per_chip)
                    r_vk_base = pl.multiple_of(c_blk0 & jnp.int32(-8), 8)
                    rem_vk = c_blk0 & jnp.int32(7)
                    vk_blk = vk_lut_ref[pl.ds(r_vk_base, 16), :]
                    r16_vk = lax.broadcasted_iota(jnp.int32, (16, LANE), 0)
                    vk_rows = [
                        jnp.broadcast_to(
                            jnp.sum(
                                jnp.where(
                                    r16_vk == (rem_vk + jnp.int32(sb)),
                                    vk_blk,
                                    jnp.int32(0),
                                ),
                                axis=0,
                                keepdims=True,
                            ),
                            (8, LANE),
                        )
                        for sb in range(_blks_per_chip)
                    ]
                c_tok_base = c * jnp.int32(_eff_stride_q2) + jnp.int32(_eff_off_q2)
                tot_ev_vec = jnp.zeros((_s_pad_q2, LANE), dtype=jnp.int32)
                tot_od_vec = jnp.zeros((_s_pad_q2, LANE), dtype=jnp.int32)
                rk_chip_ev = jnp.zeros((8, LANE), dtype=jnp.int32) if return_rank_cnts else None
                rk_chip_od = jnp.zeros((8, LANE), dtype=jnp.int32) if return_rank_cnts else None
                bef_acc = (
                    None
                    if _fold_bef_nib
                    else jnp.zeros((8, LANE), dtype=jnp.int32)
                )
                for sc0 in range(0, _n_vreg_chip_q2, 24):
                    sc1 = min(_n_vreg_chip_q2, sc0 + 24)
                    alo = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_g8_q2)]
                    ahi = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_g8_q2)]
                    rk_alo = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_rk_g_q2)] if return_rank_cnts else None
                    rk_ahi = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_rk_g_q2)] if return_rank_cnts else None
                    for c0 in range(sc0, sc1, 12):
                        c1 = min(sc1, c0 + 12)
                        vsum = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_g8_q2)]
                        rk_vsum = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(_n_rk_g_q2)] if return_rank_cnts else None
                        for k4 in range(c0, c1, 4):
                            r32 = pl.multiple_of(r0_c + k4 * 8, 32)
                            x32_raw = g_u8_ref[pl.ds(r32, 32), :].astype(jnp.int32)
                            if valid_tokens is not None:
                                lim32 = vt_s - (c_tok_base + jnp.int32(k4 * 128))
                                x32 = jnp.where(_intra_tok_32 < lim32, x32_raw, sent_base)
                            else:
                                x32 = x32_raw
                            vg_sub = []
                            for sub4 in range(4):
                                k = k4 + sub4
                                x_k = x32[pl.ds(sub4 * 8, 8), :]
                                v_k = lax.shift_right_logical(
                                    x_k, jnp.int32(base_shift)
                                ) * jnp.int32(num_local_experts) + (
                                    x_k & jnp.int32(base_mask)
                                )
                                is_rep_k = x_k < jnp.int32(num_replicas)
                                vk_k = vk_rows[k // _vregs_per_blk]
                                rep_vk = jnp.take_along_axis(
                                    vk_k, jnp.where(is_rep_k, x_k, jnp.int32(0)), axis=1
                                )
                                vg_k = jnp.where(is_rep_k, rep_vk, v_k)
                                if _vregs_per_blk >= 4:
                                    vg_sub.append(vg_k)
                                else:
                                    vg_vmem_ref[pl.ds(pl.multiple_of(r0_c + k * 8, 8), 8), :] = vg_k
                                if not _fold_bef_nib:
                                    bef_acc = bef_acc + (vg_k < go).astype(jnp.int32)
                                rel_k = vg_k - go
                                q8_k = lax.shift_right_arithmetic(rel_k, jnp.int32(3))
                                nib_k = lax.shift_left(
                                    jnp.int32(1),
                                    lax.shift_left(rel_k & jnp.int32(7), jnp.int32(2)),
                                )
                                for g in range(_n_g8_q2):
                                    cg = (
                                        (q8_k == jnp.int32(g))
                                        & (rel_k < jnp.int32(num_local_experts))
                                        if (g == _n_g8_q2 - 1 and _rem_e_q2 != 0)
                                        else (q8_k == jnp.int32(g))
                                    )
                                    mg = jnp.where(cg, nib_k, jnp.int32(0))
                                    if g == _n_g8_q2 - 1 and _fold_bef_nib:
                                        mg = mg + jnp.where(
                                            vg_k < go,
                                            jnp.int32(1 << (4 * _rem_e_q2)),
                                            jnp.int32(0),
                                        )
                                    vsum[g] = vsum[g] + mg
                                if return_rank_cnts:
                                    _is_v_rk = vg_k < jnp.int32(num_experts)
                                    if _is_po2_nl_q2:
                                        _own_rk = lax.shift_right_logical(vg_k, jnp.int32(_nl_sh_q2))
                                    elif _nl_bar_ok_q2:
                                        _own_rk = lax.shift_right_logical(
                                            lax.shift_right_logical(vg_k, jnp.int32(_nl_tz_q2))
                                            * jnp.int32(_nl_bar_m_q2),
                                            jnp.int32(17),
                                        )
                                    else:
                                        _rem_rk = jnp.where(_is_v_rk, vg_k, jnp.int32(0))
                                        _own_rk = jnp.zeros_like(vg_k)
                                        _bit_rk = ep_size // 2
                                        while _bit_rk >= 1:
                                            _thr_rk = jnp.int32(_bit_rk * num_local_experts)
                                            _tk_rk = _rem_rk >= _thr_rk
                                            _own_rk = _own_rk | jnp.where(_tk_rk, jnp.int32(_bit_rk), jnp.int32(0))
                                            _rem_rk = jnp.where(_tk_rk, _rem_rk - _thr_rk, _rem_rk)
                                            _bit_rk //= 2
                                    _nib_rk = lax.shift_left(
                                        jnp.int32(1), lax.shift_left(_own_rk & jnp.int32(7), jnp.int32(2))
                                    )
                                    for _rg_rk in range(_n_rk_g_q2):
                                        if ep_size == 8:
                                            _mg_rk = jnp.where(_is_v_rk, _nib_rk, jnp.int32(0))
                                        else:
                                            _cg_rk = _is_v_rk & (
                                                (_own_rk < jnp.int32(8)) if _rg_rk == 0 else (_own_rk >= jnp.int32(8))
                                            )
                                            _mg_rk = jnp.where(_cg_rk, _nib_rk, jnp.int32(0))
                                        rk_vsum[_rg_rk] = rk_vsum[_rg_rk] + _mg_rk
                            if _vregs_per_blk >= 4:
                                vg_vmem_ref[pl.ds(r32, 32), :] = jnp.concatenate(vg_sub, axis=0)
                        for g in range(_n_g8_q2):
                            alo[g] = alo[g] + (vsum[g] & jnp.int32(0x0F0F0F0F))
                            ahi[g] = ahi[g] + (
                                lax.shift_right_logical(vsum[g], jnp.int32(4))
                                & jnp.int32(0x0F0F0F0F)
                            )
                        if return_rank_cnts:
                            for _rg_rk in range(_n_rk_g_q2):
                                rk_alo[_rg_rk] = rk_alo[_rg_rk] + (rk_vsum[_rg_rk] & jnp.int32(0x0F0F0F0F))
                                rk_ahi[_rg_rk] = rk_ahi[_rg_rk] + (
                                    lax.shift_right_logical(rk_vsum[_rg_rk], jnp.int32(4))
                                    & jnp.int32(0x0F0F0F0F)
                                )
                    s_rows = []
                    for g in range(_n_g8_q2):
                        s_rows.append(jnp.sum(alo[g], axis=0, keepdims=True))
                        s_rows.append(jnp.sum(ahi[g], axis=0, keepdims=True))
                    if _s_pad_q2 > 2 * _n_g8_q2:
                        s_rows.extend(
                            [jnp.zeros((1, LANE), dtype=jnp.int32)]
                            * (_s_pad_q2 - 2 * _n_g8_q2)
                        )
                    s_mat = jnp.concatenate(s_rows, axis=0)
                    tot_ev_vec = tot_ev_vec + (s_mat & jnp.int32(0x00FF00FF))
                    tot_od_vec = tot_od_vec + (
                        lax.shift_right_logical(s_mat, jnp.int32(8))
                        & jnp.int32(0x00FF00FF)
                    )
                    if return_rank_cnts:
                        _rk_s_rows = []
                        for _rg_rk in range(_n_rk_g_q2):
                            _rk_s_rows.append(jnp.sum(rk_alo[_rg_rk], axis=0, keepdims=True))
                            _rk_s_rows.append(jnp.sum(rk_ahi[_rg_rk], axis=0, keepdims=True))
                        _rk_pad_n = 8 - len(_rk_s_rows)
                        if _rk_pad_n > 0:
                            _rk_s_rows.extend([jnp.zeros((1, LANE), dtype=jnp.int32)] * _rk_pad_n)
                        _rk_s_mat = jnp.concatenate(_rk_s_rows, axis=0)
                        rk_chip_ev = rk_chip_ev + (_rk_s_mat & jnp.int32(0x00FF00FF))
                        rk_chip_od = rk_chip_od + (
                            lax.shift_right_logical(_rk_s_mat, jnp.int32(8))
                            & jnp.int32(0x00FF00FF)
                        )
                if _fold_bef_row:
                    _b_row = jnp.sum(bef_acc, axis=0, keepdims=True)
                    _row_idx_s = lax.broadcasted_iota(jnp.int32, (_s_pad_q2, LANE), 0)
                    tot_ev_vec = jnp.where(
                        _row_idx_s == jnp.int32(2 * _n_g8_q2),
                        jnp.broadcast_to(_b_row, (_s_pad_q2, LANE)),
                        tot_ev_vec,
                    )
                tot_ev = jnp.broadcast_to(
                    jnp.sum(tot_ev_vec, axis=1, keepdims=True), (_s_pad_q2, LANE)
                )
                tot_od = jnp.broadcast_to(
                    jnp.sum(tot_od_vec, axis=1, keepdims=True), (_s_pad_q2, LANE)
                )
                e_col = []
                for g in range(_n_g8_q2):
                    ev_lo = tot_ev[2 * g : 2 * g + 1, :]
                    ev_hi = tot_ev[2 * g + 1 : 2 * g + 2, :]
                    od_lo = tot_od[2 * g : 2 * g + 1, :]
                    od_hi = tot_od[2 * g + 1 : 2 * g + 2, :]
                    e_col.extend([
                        ev_lo & jnp.int32(0xFFFF),
                        ev_hi & jnp.int32(0xFFFF),
                        od_lo & jnp.int32(0xFFFF),
                        od_hi & jnp.int32(0xFFFF),
                        lax.shift_right_logical(ev_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                        lax.shift_right_logical(ev_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                        lax.shift_right_logical(od_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                        lax.shift_right_logical(od_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                    ])
                if _fold_bef_nib:
                    e_col = e_col[: num_local_experts + 1]
                else:
                    e_col = e_col[:num_local_experts]
                    if _fold_bef_row:
                        e_col.append(tot_ev[2 * _n_g8_q2 : 2 * _n_g8_q2 + 1, :])
                    else:
                        e_col.append(
                            jnp.broadcast_to(
                                jnp.sum(
                                    jnp.sum(bef_acc, axis=0, keepdims=True),
                                    axis=1,
                                    keepdims=True,
                                ),
                                (1, LANE),
                            )
                        )
                if _e_pad_q2 > _e_rows_q2:
                    e_col.extend(
                        [jnp.zeros((1, LANE), dtype=jnp.int32)] * (_e_pad_q2 - _e_rows_q2)
                    )
                col_mat = jnp.concatenate(e_col, axis=0)
                new_ce = jnp.where(_lane_e_q2 == c, col_mat, ce_mat)
                if return_rank_cnts:
                    _rk_ev = jnp.broadcast_to(jnp.sum(rk_chip_ev, axis=1, keepdims=True), (8, LANE))
                    _rk_od = jnp.broadcast_to(jnp.sum(rk_chip_od, axis=1, keepdims=True), (8, LANE))
                    _rk_col = []
                    for _rg_rk in range(_n_rk_g_q2):
                        _ev_lo = _rk_ev[2 * _rg_rk : 2 * _rg_rk + 1, :]
                        _ev_hi = _rk_ev[2 * _rg_rk + 1 : 2 * _rg_rk + 2, :]
                        _od_lo = _rk_od[2 * _rg_rk : 2 * _rg_rk + 1, :]
                        _od_hi = _rk_od[2 * _rg_rk + 1 : 2 * _rg_rk + 2, :]
                        _rk_col.extend([
                            _ev_lo & jnp.int32(0xFFFF),
                            _ev_hi & jnp.int32(0xFFFF),
                            _od_lo & jnp.int32(0xFFFF),
                            _od_hi & jnp.int32(0xFFFF),
                            lax.shift_right_logical(_ev_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                            lax.shift_right_logical(_ev_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                            lax.shift_right_logical(_od_lo, jnp.int32(16)) & jnp.int32(0xFFFF),
                            lax.shift_right_logical(_od_hi, jnp.int32(16)) & jnp.int32(0xFFFF),
                        ])
                    return new_ce, rk_mat + jnp.concatenate(_rk_col, axis=0)
                return new_ce

            if return_rank_cnts:
                _ce_fin_fused, _rk_fin_fused = lax.fori_loop(
                    0,
                    ep_size,
                    _q2_sb_chip,
                    (
                        jnp.zeros((_e_pad_q2, LANE), dtype=jnp.int32),
                        jnp.zeros((ep_size, LANE), dtype=jnp.int32),
                    ),
                )
            else:
                _ce_fin_fused = lax.fori_loop(
                    0,
                    ep_size,
                    _q2_sb_chip,
                    jnp.zeros((_e_pad_q2, LANE), dtype=jnp.int32),
                )
        else:

            def _qb_pass2(m, dummy):
                r0 = pl.multiple_of(m * LANE, LANE)
                x = _load_g_u8(r0, LANE)
                v = lax.shift_right_logical(x, jnp.int32(base_shift)) * jnp.int32(
                    num_local_experts
                ) + (x & jnp.int32(base_mask))
                vk_128 = _lookup_vk_128(vk_lut_ref, m, blks_per_macro, rows_per_blk)
                is_rep = x < jnp.int32(num_replicas)
                rep_v = jnp.take_along_axis(
                    vk_128, jnp.where(is_rep, x, jnp.int32(0)), axis=1
                )
                vg_vmem_ref[pl.ds(r0, LANE), :] = jnp.where(is_rep, rep_v, v)
                return dummy

            lax.fori_loop(0, n_macro, _qb_pass2, jnp.int32(0))

        # Stage A: Local `inv_perm_c` directly from VMEM `vg_vmem_ref[my_r0 : ...]`.
        my_r0 = pl.multiple_of(me * rows_per_rank, 8)
        if use_bitonic_a:
            from sglang_tpu.kernels.xor1_bridge_all_gather import (
                _bitonic_n_tiles,
                _bitonic_n_tiles_btf,
                _run_bitonic_32k_two_half,
            )

            _r8_a = lax.broadcasted_iota(jnp.int32, (8, LANE), 0)
            _l8_a = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
            if n_tok_blks in (24, 32):
                _slot_bits = 15
                _slot_mask = (1 << 15) - 1
                _sent_a = jnp.int32((num_experts + 1) << _slot_bits)

                def _load_k1_a(b0, b1):
                    out = []
                    for b in range(b0, b1):
                        _idx_b = jnp.int32(b * 1024) + _r8_a * jnp.int32(LANE) + _l8_a
                        if b < n_tok_blks:
                            _t = vg_vmem_ref[pl.ds(my_r0 + b * 8, 8), :]
                            out.append(lax.shift_left(_t, jnp.int32(_slot_bits)) | _idx_b)
                        else:
                            out.append(_sent_a | _idx_b)
                    return out

                _run_bitonic_32k_two_half(
                    lambda: _load_k1_a(0, 16),
                    lambda: _load_k1_a(16, 32),
                    lambda tile, _: tile,
                    oh_vmem_ref,
                    me,
                )

                def _load_k2_a(b0, b1):
                    out = []
                    for b in range(b0, b1):
                        _t = oh_vmem_ref[pl.ds(b * 8, 8), :]
                        _idx_b = jnp.int32(b * 1024) + _r8_a * jnp.int32(LANE) + _l8_a
                        out.append(
                            lax.shift_left(_t & jnp.int32(_slot_mask), jnp.int32(_slot_bits))
                            | _idx_b
                        )
                    return out

                _run_bitonic_32k_two_half(
                    lambda: _load_k2_a(0, 16),
                    lambda: _load_k2_a(16, 32),
                    lambda tile, _: tile & jnp.int32(_slot_mask),
                    oh_vmem_ref,
                    me,
                )
                for _b_a in range(n_tok_blks):
                    inv_out_ref[pl.ds(pl.multiple_of(_b_a * 8, 8), 8), :] = oh_vmem_ref[
                        pl.ds(_b_a * 8, 8), :
                    ]
            else:
                _n_sort_a = 16 if n_tok_blks in (12, 16) else n_tok_blks
                _slot_bits = 10 + (_n_sort_a.bit_length() - 1)
                _slot_mask = (1 << _slot_bits) - 1
                _sent_a = jnp.int32((num_experts + 1) << _slot_bits)
                _k1_a = []
                for _b_a in range(_n_sort_a):
                    _idx_b = jnp.int32(_b_a * 1024) + _r8_a * jnp.int32(LANE) + _l8_a
                    if _b_a < n_tok_blks:
                        _t = vg_vmem_ref[pl.ds(my_r0 + _b_a * 8, 8), :]
                        _k1_a.append(lax.shift_left(_t, jnp.int32(_slot_bits)) | _idx_b)
                    else:
                        _k1_a.append(_sent_a | _idx_b)
                _fn_a = _bitonic_n_tiles_btf if _n_sort_a == 16 else _bitonic_n_tiles
                _s1_a = _fn_a(_k1_a, _n_sort_a, True)
                _k2_a = [
                    lax.shift_left(
                        _s1_a[_b_a] & jnp.int32(_slot_mask), jnp.int32(_slot_bits)
                    )
                    | (jnp.int32(_b_a * 1024) + _r8_a * jnp.int32(LANE) + _l8_a)
                    for _b_a in range(_n_sort_a)
                ]
                _s2_a = _fn_a(_k2_a, _n_sort_a, True)
                for _b_a in range(n_tok_blks):
                    inv_out_ref[pl.ds(pl.multiple_of(_b_a * 8, 8), 8), :] = (
                        _s2_a[_b_a] & jnp.int32(_slot_mask)
                    )
        else:
            tok_r = (row_128 & jnp.int32(7)) * jnp.int32(16) + lax.shift_right_logical(
                row_128, jnp.int32(3)
            )
            tok_c = (lane_128 & jnp.int32(7)) * jnp.int32(16) + lax.shift_right_logical(
                lane_128, jnp.int32(3)
            )
            l_128_oh = (tok_r > tok_c).astype(oh_dtype)
            lane_8_128 = lax.broadcasted_iota(jnp.int32, (8, LANE), 1)
            tok_t_8 = lax.shift_right_logical(lane_8_128, jnp.int32(3))
            pack_mask_128 = lax.shift_right_logical(
                row_128, jnp.int32(3)
            ) == lax.shift_right_logical(lane_128, jnp.int32(3))
            b0_m16 = (tok_t_8 & jnp.int32(1)) != 0
            b1_m16 = (tok_t_8 & jnp.int32(2)) != 0
            b2_m16 = (tok_t_8 & jnp.int32(4)) != 0
            b3_m16 = (tok_t_8 & jnp.int32(8)) != 0

            last_rem = total_id_buckets - (b_strips - 1) * LANE
            last_r8 = ((last_rem + 7) // 8) * 8
            row_last = (
                (b_strips - 1) * LANE
                + lax.broadcasted_iota(jnp.int32, (last_r8, LANE), 0)
                if last_r8 < LANE
                else None
            )
            zero_last_pad = (
                jnp.zeros((LANE - last_r8, LANE), dtype=oh_dtype)
                if last_r8 < LANE
                else None
            )
            init_cnts = tuple(
                jnp.zeros(
                    (last_r8 if (s == b_strips - 1 and last_r8 < LANE) else LANE, LANE),
                    dtype=jnp.int32,
                )
                for s in range(b_strips)
            )

            def _a_pass1(b, cnts_acc):
                blk_8 = vg_vmem_ref[pl.ds(my_r0 + b * 8, 8), :]
                rows_128 = jnp.concatenate([blk_8] * 16, axis=0)
                r_t = rows_128.T
                p0 = [
                    jnp.where(
                        b0_m16,
                        r_t[pl.ds((2 * i + 1) * 8, 8), :],
                        r_t[pl.ds((2 * i) * 8, 8), :],
                    )
                    for i in range(8)
                ]
                p1 = [jnp.where(b1_m16, p0[2 * i + 1], p0[2 * i]) for i in range(4)]
                p2 = [jnp.where(b2_m16, p1[2 * i + 1], p1[2 * i]) for i in range(2)]
                cols_src = jnp.where(b3_m16, p2[1], p2[0])
                cols_r = [cols_src[k : k + 1, :] for k in range(topk)]
                r0 = pl.multiple_of(b * LANE, LANE)
                new_cnts = []
                for s in range(b_strips):
                    if s == b_strips - 1 and last_r8 < LANE:
                        oh_et = (cols_r[0] == row_last).astype(jnp.int32)
                        for k in range(1, topk):
                            oh_et = oh_et + (cols_r[k] == row_last).astype(jnp.int32)
                        new_cnts.append(cnts_acc[s] + oh_et)
                        oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)] = (
                            jnp.concatenate([oh_et.astype(oh_dtype), zero_last_pad], axis=0).T
                        )
                    else:
                        row_s_iota = s * LANE + row_128
                        oh_et = (cols_r[0] == row_s_iota).astype(jnp.int32)
                        for k in range(1, topk):
                            oh_et = oh_et + (cols_r[k] == row_s_iota).astype(jnp.int32)
                        new_cnts.append(cnts_acc[s] + oh_et)
                        oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)] = (
                            oh_et.astype(oh_dtype).T
                        )
                return tuple(new_cnts)

            tot_oh_et = lax.fori_loop(0, n_tok_blks, _a_pass1, init_cnts)
            starts_strips = []
            carry_total = jnp.zeros((8, 1), dtype=jnp.int32)
            for s in range(b_strips):
                t_et = tot_oh_et[s]
                if s == b_strips - 1 and last_r8 < LANE:
                    t_et = jnp.concatenate(
                        [t_et, jnp.zeros((LANE - last_r8, LANE), dtype=jnp.int32)], axis=0
                    )
                t_lo = (t_et & jnp.int32(127)).astype(jnp.bfloat16)
                t_hi = lax.shift_right_logical(t_et, jnp.int32(7)).astype(jnp.bfloat16)
                cnt_s = (
                    lax.shift_left(
                        jnp.matmul(t_hi, ones_128, preferred_element_type=jnp.float32).astype(
                            jnp.int32
                        ),
                        jnp.int32(7),
                    )
                    + jnp.matmul(t_lo, ones_128, preferred_element_type=jnp.float32).astype(
                        jnp.int32
                    )
                ).T[:8, :]
                lo7 = (cnt_s & jnp.int32(127)).astype(jnp.bfloat16)
                hi7 = lax.shift_right_logical(cnt_s, jnp.int32(7)).astype(jnp.bfloat16)
                starts_strips.append(
                    lax.shift_left(
                        jnp.matmul(hi7, u_128, preferred_element_type=jnp.float32).astype(
                            jnp.int32
                        ),
                        jnp.int32(7),
                    )
                    + jnp.matmul(lo7, u_128, preferred_element_type=jnp.float32).astype(
                        jnp.int32
                    )
                    + carry_total
                )
                carry_total = carry_total + jnp.max(
                    jnp.sum(cnt_s, axis=1, keepdims=True), axis=0, keepdims=True
                )

            k_mod8_8 = lane_8_128 & jnp.int32(7)

            def _a_pass2(b, run_strips):
                blk_8 = vg_vmem_ref[pl.ds(my_r0 + b * 8, 8), :]
                rows_128 = jnp.concatenate([blk_8] * 16, axis=0)
                r0 = pl.multiple_of(b * LANE, LANE)
                acc_128 = jnp.zeros((LANE, LANE), dtype=jnp.int32)
                next_run = []
                for s in range(b_strips):
                    oh_bs = oh_vmem_ref[pl.ds(r0, LANE), pl.ds(s * LANE, LANE)]
                    intra_s = jnp.matmul(
                        l_128_oh, oh_bs, preferred_element_type=jnp.float32
                    ).astype(jnp.int32)
                    run_s = run_strips[s]
                    rank_bs = (
                        intra_s.reshape(LANE // 8, 8, LANE) + run_s[None, :, :]
                    ).reshape(LANE, LANE)
                    rel_s = rows_128 - jnp.int32(s * LANE)
                    in_s = (rel_s >= 0) & (rel_s < LANE)
                    g_s = jnp.take_along_axis(
                        rank_bs, jnp.where(in_s, rel_s, jnp.int32(0)), axis=1
                    )
                    acc_128 = acc_128 + jnp.where(in_s, g_s, jnp.int32(0))
                    b_cnt_1 = intra_s[LANE - 1 : LANE, :] + oh_bs[LANE - 1 : LANE, :].astype(
                        jnp.int32
                    )
                    next_run.append(run_s + jnp.broadcast_to(b_cnt_1, (8, LANE)))
                acc_m = jnp.where(pack_mask_128, acc_128, jnp.int32(0))
                out_8 = acc_m[pl.ds(0, 8), :]
                for _t in range(1, 16):
                    out_8 = out_8 + acc_m[pl.ds(_t * 8, 8), :]
                tie_8 = jnp.zeros((8, LANE), dtype=jnp.int32)
                for d in range(1, topk):
                    tie_8 = tie_8 + (
                        (blk_8 == jnp.roll(blk_8, d, axis=1)) & (k_mod8_8 >= d)
                    ).astype(jnp.int32)
                inv_out_ref[pl.ds(pl.multiple_of(b * 8, 8), 8), :] = out_8 + tie_8
                return tuple(next_run)

            lax.fori_loop(0, n_tok_blks, _a_pass2, tuple(starts_strips))

        # Stage B: Expert counts + Rank counts directly from VMEM `vg_vmem_ref`.
        lane_1d = lane_8
        cb_hs_lo = 2 // LANE
        cb_hs_hi = (2 + ep_size - 1) // LANE
        e_rows_need = num_local_experts + (2 if need_act_row else 1)
        e_pad = ((e_rows_need + 7) // 8) * 8
        lane_e = lax.broadcasted_iota(jnp.int32, (e_pad, LANE), 1)
        row_e = lax.broadcasted_iota(jnp.int32, (e_pad, LANE), 0)
        zero_pad_rows = [jnp.zeros((1, LANE), dtype=jnp.int32)] * (e_pad - e_rows_need)
        n_g8 = (num_local_experts + 7) // 8
        n_vreg_chip = g_rows_per_chip // 8
        rem_e = num_local_experts % 8
        extra_need = 2 if need_act_row else 1
        fold_bef = bool(rem_e > 0 and (rem_e + extra_need) <= 8)

        def _chip_cnt_mat(c):
            r0_c = pl.multiple_of(c * g_rows_per_chip, 8)
            g_chip = vg_vmem_ref[pl.ds(r0_c, g_rows_per_chip), :]
            rel_c = g_chip - go
            q8 = lax.shift_right_arithmetic(rel_c, jnp.int32(3))
            nib_bit = lax.shift_left(
                jnp.int32(1), lax.shift_left(rel_c & jnp.int32(7), jnp.int32(2))
            )
            rows = []
            for g in range(n_g8):
                cond_g = (
                    (q8 == jnp.int32(g)) & (rel_c < jnp.int32(num_local_experts))
                    if (g == n_g8 - 1 and rem_e != 0)
                    else (q8 == jnp.int32(g))
                )
                m_g = jnp.where(cond_g, nib_bit, jnp.int32(0))
                if g == n_g8 - 1 and fold_bef:
                    m_g = m_g + jnp.where(
                        g_chip < go, jnp.int32(1 << (4 * rem_e)), jnp.int32(0)
                    )
                    if need_act_row and not fast_stage_b:
                        m_g = m_g + jnp.where(
                            g_chip < jnp.int32(num_experts),
                            jnp.int32(1 << (4 * (rem_e + 1))),
                            jnp.int32(0),
                        )
                cnt_slots = (
                    8
                    if g < n_g8 - 1
                    else ((rem_e + extra_need) if fold_bef else (num_local_experts - g * 8))
                )
                g_acc = None
                for sc0 in range(0, n_vreg_chip, 24):
                    sc1 = min(n_vreg_chip, sc0 + 24)
                    acc_lo = jnp.zeros((8, LANE), dtype=jnp.int32)
                    acc_hi = jnp.zeros((8, LANE), dtype=jnp.int32)
                    for c0 in range(sc0, sc1, 12):
                        c1 = min(sc1, c0 + 12)
                        v_sum = m_g[pl.ds(c0 * 8, 8), :]
                        for k in range(c0 + 1, c1):
                            v_sum = v_sum + m_g[pl.ds(k * 8, 8), :]
                        acc_lo = acc_lo + (v_sum & jnp.int32(0x0F0F0F0F))
                        acc_hi = acc_hi + (
                            lax.shift_right_logical(v_sum, jnp.int32(4))
                            & jnp.int32(0x0F0F0F0F)
                        )
                    s_lo = jnp.sum(acc_lo, axis=0, keepdims=True)
                    s_hi = jnp.sum(acc_hi, axis=0, keepdims=True)
                    unp = [
                        (
                            lax.shift_right_logical(
                                s_lo if (j & 1) == 0 else s_hi,
                                jnp.int32(8 * (j >> 1)),
                            )
                            & jnp.int32(255)
                        )
                        for j in range(cnt_slots)
                    ]
                    g_acc = unp if g_acc is None else [a + b for a, b in zip(g_acc, unp)]
                rows.extend(g_acc)
            if not fold_bef:
                if fast_stage_b:
                    bef_8_acc = jnp.zeros((8, LANE), dtype=jnp.int32)
                    for k in range(n_vreg_chip):
                        bef_8_acc = bef_8_acc + (
                            g_chip[pl.ds(k * 8, 8), :] < go
                        ).astype(jnp.int32)
                    rows.append(jnp.sum(bef_8_acc, axis=0, keepdims=True))
                else:
                    rows.append(
                        jnp.sum((g_chip < go).astype(jnp.int32), axis=0, keepdims=True)
                    )
                if need_act_row:
                    if fast_stage_b:
                        rows.append(jnp.zeros((1, LANE), dtype=jnp.int32))
                    else:
                        rows.append(
                            jnp.sum(
                                (g_chip < jnp.int32(num_experts)).astype(jnp.int32),
                                axis=0,
                                keepdims=True,
                            )
                        )
            return g_chip, jnp.concatenate(rows + zero_pad_rows, axis=0)

        if _can_fuse_q2_sb:
            ce_fin = _ce_fin_fused
            lgs_fin = jnp.broadcast_to(
                jnp.sum(
                    jnp.where(lane_e < jnp.int32(ep_size), ce_fin, jnp.int32(0)),
                    axis=1,
                    keepdims=True,
                ),
                (e_pad, LANE),
            )
            rk_fin = _rk_fin_fused if return_rank_cnts else jnp.zeros((ep_size, LANE), dtype=jnp.int32)
        elif fast_stage_b:
            def _b_chip_step_fast(c, carry):
                ce_mat, rk_mat = carry
                g_chip, cnt_mat = _chip_cnt_mat(c)
                row_sums = jnp.broadcast_to(
                    jnp.sum(cnt_mat, axis=1, keepdims=True), (e_pad, LANE)
                )
                ce_mat = jnp.where(lane_e == c, row_sums, ce_mat)
                if return_rank_cnts:
                    rsum = _swar8_rank_hist(
                        g_chip, g_rows_per_chip, ep_size, num_local_experts
                    )
                    return ce_mat, rk_mat + rsum
                return ce_mat, rk_mat

            ce_fin, rk_fin = lax.fori_loop(
                0,
                ep_size,
                _b_chip_step_fast,
                (
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((ep_size, LANE), dtype=jnp.int32),
                ),
            )
            lgs_fin = jnp.broadcast_to(
                jnp.sum(
                    jnp.where(lane_e < jnp.int32(ep_size), ce_fin, jnp.int32(0)),
                    axis=1,
                    keepdims=True,
                ),
                (e_pad, LANE),
            )
        else:
            def _b_chip_step(c, carry):
                ce_mat, lgs_mat, rk_mat = carry
                g_chip, cnt_mat = _chip_cnt_mat(c)
                row_sums = jnp.broadcast_to(
                    jnp.sum(cnt_mat, axis=1, keepdims=True), (e_pad, LANE)
                )
                ce_mat = jnp.where(lane_e == c, row_sums, ce_mat)
                lgs_mat = lgs_mat + row_sums
                if return_rank_cnts:
                    rsum = _swar8_rank_hist(
                        g_chip, g_rows_per_chip, ep_size, num_local_experts
                    )
                    return ce_mat, lgs_mat, rk_mat + rsum
                return ce_mat, lgs_mat, rk_mat

            ce_fin, lgs_fin, rk_fin = lax.fori_loop(
                0,
                ep_size,
                _b_chip_step,
                (
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((e_pad, LANE), dtype=jnp.int32),
                    jnp.zeros((ep_size, LANE), dtype=jnp.int32),
                ),
            )
        bef_8 = jnp.broadcast_to(
            ce_fin[num_local_experts : num_local_experts + 1, :], (8, LANE)
        )
        bef_tot_fin = (
            jnp.int32(0)
            if zero_local_start
            else jnp.max(
                jnp.sum(jnp.where(lane_1d < ep_size, bef_8, 0), axis=1)
            )
        )
        if analytic_act:
            if valid_tokens is None:
                active_my_slots = jnp.int32(t_local * topk)
            else:
                _my_tok0 = (
                    (me * jnp.int32(tok_stride) + jnp.int32(tok_off))
                    if use_tok_stride
                    else (me * jnp.int32(t_local))
                )
                active_my_slots = (
                    jnp.clip(vt_s - _my_tok0, jnp.int32(0), jnp.int32(t_local))
                    * jnp.int32(topk)
                )
        elif has_pad_sentinel:
            if fast_stage_b:
                _my_r0_act = pl.multiple_of(me * g_rows_per_chip, 8)
                _act_acc_8 = jnp.zeros((8, LANE), dtype=jnp.int32)
                for _k_a in range(n_vreg_chip):
                    _act_acc_8 = _act_acc_8 + (
                        vg_vmem_ref[pl.ds(_my_r0_act + _k_a * 8, 8), :]
                        < jnp.int32(num_experts)
                    ).astype(jnp.int32)
                active_my_slots = jnp.sum(_act_acc_8)
            else:
                act_8 = jnp.broadcast_to(
                    ce_fin[num_local_experts + 1 : num_local_experts + 2, :], (8, LANE)
                )
                active_my_slots = jnp.max(
                    jnp.sum(jnp.where(lane_1d == me, act_8, 0), axis=1)
                )
        else:
            active_my_slots = jnp.int32(0)
        my_col = jnp.where(lane_e == me, ce_fin, 0)
        my_hits = jnp.sum(jnp.where(row_e < num_local_experts, my_col, 0))

        hs_l = [jnp.zeros((8, LANE), dtype=jnp.int32) for _ in range(hdr_strips)]
        for hs in range(cb_hs_lo, cb_hs_hi + 1):
            off = 2 - hs * LANE
            in_m = (lane_1d >= off) & (lane_1d < off + ep_size)
            hs_l[hs] = jnp.where(in_m, jnp.roll(bef_8, off % LANE, axis=1), hs_l[hs])
        for e_loc in range(num_local_experts):
            f_base = 2 + ep_size + e_loc * ep_size
            e_row = jnp.broadcast_to(ce_fin[e_loc : e_loc + 1, :], (8, LANE))
            for hs in range(f_base // LANE, (f_base + ep_size - 1) // LANE + 1):
                off = f_base - hs * LANE
                in_m = (lane_1d >= off) & (lane_1d < off + ep_size)
                hs_l[hs] = jnp.where(
                    in_m, jnp.roll(e_row, off % LANE, axis=1), hs_l[hs]
                )
        lgs_row_8 = jnp.zeros((8, LANE), dtype=jnp.int32)
        for e_loc in range(num_local_experts):
            lgs_row_8 = jnp.where(lane_1d == e_loc, lgs_fin[e_loc, 0], lgs_row_8)
        for gs_s in range(gs_strips):
            rel_g = (gs_s * LANE + lane_1d) - go
            in_g = (rel_g >= 0) & (rel_g < jnp.int32(num_local_experts))
            gs_out_ref[pl.ds(0, 8), pl.ds(gs_s * LANE, LANE)] = jnp.where(
                in_g,
                jnp.take_along_axis(
                    lgs_row_8, jnp.where(in_g, rel_g, jnp.int32(0)), axis=1
                ),
                jnp.int32(0),
            )
        local_start = jnp.int32(0) if zero_local_start else bef_tot_fin
        t_recv = (
            (active_my_slots - my_hits)
            if has_pad_sentinel
            else (jnp.int32(t_local * topk) - my_hits)
        )
        h_strips = list(hs_l)
        h_strips[0] = jnp.where(lane_1d == 0, local_start, h_strips[0])
        h_strips[0] = jnp.where(lane_1d == 1, t_recv, h_strips[0])
        if return_rank_cnts:
            rk_row8 = jnp.zeros((8, LANE), dtype=jnp.int32)
            for ri in range(ep_size):
                rk_row8 = jnp.where(lane_1d == ri, rk_fin[ri, 0], rk_row8)
            for rhs in range(hdr_len // LANE, (hdr_len + ep_size - 1) // LANE + 1):
                roff = hdr_len - rhs * LANE
                rin = (lane_1d >= roff) & (lane_1d < roff + ep_size)
                h_strips[rhs] = jnp.where(
                    rin, jnp.roll(rk_row8, roff % LANE, axis=1), h_strips[rhs]
                )
        for hs in range(hdr_strips):
            hdr_out_ref[pl.ds(0, 8), pl.ds(hs * LANE, LANE)] = h_strips[hs]

        # Stage C: Compact local packed keys directly from VMEM `vg_vmem_ref`.
        _emit_compact_keys_kernel_body(
            go=go,
            me=me,
            g_ref=vg_vmem_ref,
            out32_ref=o32_out_ref,
            out_mid_ref=o_mid_out_ref,
            flag_out_ref=flag_out_ref,
            cfg=ck_cfg,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
            rotate_rs=compact_rotate_rs,
        )
        if _omit_omid:
            @pl.when(flag_out_ref[0, 0] == jnp.int32(1))
            def _flush_omid_on_tier1():
                c_om = pltpu.make_async_copy(o_mid_out_ref, o_mid_hbm_ref, omid_dma_sem)
                c_om.start()
                c_om.wait()

    v_spec = pl.BlockSpec(memory_space=pltpu.VMEM)
    inv_out_rows = n_tok_blks * 8
    out_shapes = [
        jax.ShapeDtypeStruct((inv_out_rows, LANE), jnp.int32),
        jax.ShapeDtypeStruct((8, gs_pad_len), jnp.int32),
        jax.ShapeDtypeStruct((8, hdr_pad_len), jnp.int32),
        jax.ShapeDtypeStruct((ck_cfg["out32_rows"], LANE), jnp.int32),
    ]
    if not ck_cfg["direct_out32"]:
        out_shapes.append(
            jax.ShapeDtypeStruct((ck_cfg["out_mid_rows"], LANE), jnp.int32)
        )
    out_shapes.append(jax.ShapeDtypeStruct((8, LANE), jnp.int32))
    if use_bitonic_a:
        _oh_scr = (
            pltpu.VMEM((256, LANE), jnp.int32)
            if n_tok_blks in (24, 32)
            else pltpu.VMEM((8, LANE), oh_dtype)
        )
    else:
        _oh_scr = pltpu.VMEM((t_local, b_pad), oh_dtype)
    scratch_shapes = [
        _oh_scr,
        pltpu.VMEM((total_rows, LANE), jnp.int32),
        pltpu.VMEM((2 * LANE if use_two_halves else LANE, LANE), jnp.int32),
    ]
    if _omit_omid:
        scratch_shapes.extend([
            pltpu.VMEM((ck_cfg["out_mid_rows"], LANE), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ])
    if t_global > 16384:
        try:
            vmem_limit_bytes = int(pltpu.get_tpu_info().vmem_capacity_bytes * 0.94)
        except Exception:
            vmem_limit_bytes = 60 * 1024 * 1024
    else:
        vmem_limit_bytes = 32 * 1024 * 1024
    call_kw = dict(
        out_shape=tuple(out_shapes),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[v_spec],
            out_specs=(
                [v_spec, v_spec, v_spec, v_spec, pl.BlockSpec(memory_space=pltpu.HBM), v_spec]
                if _omit_omid
                else [v_spec] * len(out_shapes)
            ),
            scratch_shapes=scratch_shapes,
        ),
        compiler_params=pltpu.CompilerParams(
            disable_bounds_checks=True,
            vmem_limit_bytes=vmem_limit_bytes,
        ),
        name=f"pallas_fused_qb_sf_tg{t_global}_ep{ep_size}_el{num_local_experts}_o32r{ck_cfg['out32_rows']}",
    )
    if interpret is not False:
        call_kw["interpret"] = interpret
    res = pl.pallas_call(_kern, **call_kw)(meta_sp, u8_g_2d)

    inv_raw, gs_pad, hdr_pad = res[0], res[1], res[2]
    inv_perm_c = inv_raw.reshape(t_local, topk)
    group_sizes = gs_pad[0, :num_experts]
    group_start_arg = hdr_pad[0, :hdr_len]
    rank_cnts = hdr_pad[0, hdr_len : hdr_len + ep_size]
    t_recv_val = group_start_arg[1]
    if ck_cfg["direct_out32"]:
        o32_mat, flag_pad = res[3], res[4]
        o_mid_vec = jnp.broadcast_to(
            jnp.int32(ck_cfg["sentinel_py"]), (ck_cfg["out_mid_rows"] * LANE,)
        )
    else:
        o32_mat, o_mid_mat, flag_pad = res[3], res[4], res[5]
        o_mid_vec = o_mid_mat.reshape(-1)
    return (
        inv_perm_c,
        group_sizes,
        group_start_arg,
        t_recv_val,
        rank_cnts,
        (o32_mat.reshape(-1), o_mid_vec, flag_pad[0, 0]),
    )
