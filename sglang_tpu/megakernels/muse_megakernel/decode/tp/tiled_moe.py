# SPDX-License-Identifier: Apache-2.0
"""Row-tiled MoE of the decode megakernel (MKConfig.row_tile)."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    FP4_GROUP,
    FP4_PACK,
    LANE,
    SMALL,
)
from sglang_tpu.megakernels.muse_megakernel.common.control import (
    _select,
    for_layer_experts,
    for_layer_experts_flat,
)
from sglang_tpu.megakernels.muse_megakernel.common.dots import (
    _fp4_blockdiag_dot,
    _fp4_dot,
    _fp4_qblock_ffn,
    _fp4_qblock_ffn_staged,
    _fp4_qblock_w2_stage_f32,
    _fp4_qblock_w2_stage_f32_8row,
    _fp4_qblock_w2_tiles,
    _fp4_qblock_w2_tiles_8row,
    _fp4_qblock_w13,
    _fp4_qblock_w13_packed,
    _fp8_dot,
    _nocomp_ffn,
    _qblock_scale_pair,
    _qblock_scale_row,
    qblock_dot,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _add_lane_sq,
    _rms,
    _topk_iter,
    _topk_xpose,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _add_unpacked_y_tiles,
    _build_combine_w_mat,
    _combine_row_to_yn_f32,
    _fill_fold_lhs,
    _finish_combine_row,
    _fold_h_stream_single_pass,
    _for_hl_write_blocks,
    _mxu_combine_group8_pack_u,
    _pack_bf16x2,
    _pack_hl,
    _pack_hl_ref_strips,
    _pack_int8_scaled_tiles,
    _pack_u,
    _pack_y,
    _pack_y_staged,
    _pack_y_staged_f32,
    _pack_y_staged_f32_pair,
    _pack_y_tiles,
    _pack_y_tiles_8row,
    _scale_fp8_range,
    _unfold_u4_pair_col,
    _unfold_u4_stream_col,
    _unfold_u6_from_8x768_ranks,
    _unfold_u6_stream_col,
    _unfold_u10_stream_col,
    _unfold_u12_stream_col,
    _unpack_bf16x2,
    _unpack_hl_ref,
    _unpack_u,
    _unpack_u_pair8_to_lhs,
    _unpack_u_to_lhs,
    _unpack_y,
    coll_fp8_mode,
    hl_compact_e8m0,
    hl_compact_pad_rows,
    hl_compact_tail_row,
    tiled_u_fold4,
    tiled_u_fold6,
    tiled_u_stream_halves,
    tiled_y_chip_perm,
    tiled_y_stripe_rows,
    u_words,
    y_block_of_rank,
    y_rank_of_block,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    _fold_g,
    compact_buckets,
    expert_units,
    owner_window_rows,
    split_rows8,
    split_rows16,
    tail_p8_enabled,
    tail_p16_enabled,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    _TC,
    _TS_LOCAL,
    Y_XFULL_ROW0,
    _alias_pads_into_w13,
    _alias_u_padu,
    tp_unstrided_scales,
    yrow_ring,
)
from sglang_tpu.megakernels.muse_megakernel.common.trace import (
    _scope,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp.ctx import KernelCtx


def _make_fast_rget(k: KernelCtx):
    """Return a 1D-indexed SMEM ``route_s`` reader avoiding per-lookup ``divmod_nn(i, LANE)``."""
    c = k.c
    if not c.vec_route:
        return k.rget
    rs_flat = k.S["route_s"].reshape((1, k.S["route_s"].shape[0] * LANE))
    k_rget = k.rget
    field_off = {
        "uniq": 0,
        "ex_cnt": k.NBR * LANE,
        "ex_off": 2 * k.NBR * LANE,
        "perm": 3 * k.NBR * LANE,
    }

    def _rget(name, i):
        off_f = field_off.get(name)
        if off_f is not None:
            return rs_flat[0, off_f + i]
        return k_rget(name, i)

    return _rget


def expert_io_tiled(k: KernelCtx, l, kind, n_u, *, uniq_early=None, before_slot4=None):
    """Expert slab ring of layer l for the row-tiled expert loop (the base program's

    kind_fns DMAs, stacked groups included): starts the first pdepth experts'
    DMAs.

    Args:
        k: Kernel build context holding VMEM ring refs and DMA semaphores.
        l: Static layer index (int) or traced layer index.
        kind: Expert precision group key (``"fp4"`` or ``"fp8"``).
        n_u: Traced number of distinct active experts in this layer.
        uniq_early: Optional callback ``t -> expert_id`` reading early SMEM
            ``S["ids_s"]`` during ``route_tiled`` before ``route_s`` lands.
    """
    He = k.He
    Il = k.Il
    S = k.S
    c = k.c
    group_lo = k.group_lo
    kind_layers = k.kind_layers
    layer_ex = k.layer_ex
    rget = _make_fast_rget(k)
    nslot_fp4 = c.expert_depth + 1
    if kind == "fp4":
        nslot, W13, W2 = nslot_fp4, S["w13"], S["w2"]
    else:
        nslot = nslot_fp4 // 2
        W13, W2 = S["w13"], S["w2"]
        if nslot_fp4 % 2:
            # an odd fp4 slot count: fp8 slot pairs leave the last slot out
            W13 = W13.at[pl.ds(0, 2 * nslot)]
            W2 = W2.at[pl.ds(0, 2 * nslot)]
        W13 = W13.reshape(nslot, He // 4, 2 * Il)
        W2 = W2.reshape(nslot, Il // 4, He)
    depth = nslot - 1
    S13, S2 = S["w13s"], S["w2s"]
    pack = FP4_PACK if kind == "fp4" else 4
    unstrided_s = tp_unstrided_scales(c)
    s13_rows = He // (c.qblock or FP4_GROUP) if kind == "fp4" else 2
    s2_rows = Il // (c.qblock or FP4_GROUP) if kind == "fp4" else 2
    # QBLOCK fp4: wait for all four slabs up front through a single DMA semaphore per slot
    # (1 wait per expert instead of 4; 2 per ex_pair instead of 8). FP8 layers keep split_w
    # so W13/W2 loads stay cleanly phased without mid-arm scheduler mixing.
    tot_fp4_u32 = (
        (He // FP4_PACK) * (2 * Il)
        + (Il // FP4_PACK) * He
        + (s13_rows * (2 * Il) + s2_rows * He) // 2
    )
    wait_cols = 512
    one_sem = bool(
        kind == "fp4"
        and c.qblock
        and tot_fp4_u32 % (8 * wait_cols) == 0
        and 2 * Il >= wait_cols
        and tot_fp4_u32 // wait_cols <= nslot_fp4 * (He // FP4_PACK)
    )
    parts = (
        (W13, S["w13_sems"], He // pack, 2 * Il, False),
        (
            S13,
            S["w13_sems"] if one_sem else S["w13s_sems"],
            s13_rows,
            2 * Il,
            True,
        ),
        (W2, S["w13_sems"] if one_sem else S["w2_sems"], Il // pack, He, False),
        (
            S2,
            S["w13_sems"] if one_sem else S["w2s_sems"],
            s2_rows,
            He,
            True,
        ),
    )

    def slab_copy(refs, off, e, slot, j):
        dst, sem, rows_, cols, is_scale = parts[j]
        src = refs[j] if off is None else refs[j].at[off]
        if not is_scale:
            src = src.bitcast(jnp.uint32)
            return pltpu.make_async_copy(
                src.at[e, pl.ds(0, rows_), pl.ds(0, cols)],
                dst.at[slot, pl.ds(0, rows_), pl.ds(0, cols)],
                sem.at[slot],
            )
        if unstrided_s and j == 1:
            if kind == "fp4":
                return pltpu.make_async_copy(
                    src.at[e].reshape(2, 8, cols),
                    dst.at[slot],
                    sem.at[slot],
                )
            return pltpu.make_async_copy(
                src.at[e, pl.ds(0, rows_), pl.ds(0, cols)],
                dst.at[slot, 0, pl.ds(0, rows_), pl.ds(0, cols)],
                sem.at[slot],
            )
        if unstrided_s and j == 3:
            return pltpu.make_async_copy(
                src.at[e].bitcast(jnp.uint32),
                dst.at[slot],
                sem.at[slot],
            )
        return pltpu.make_async_copy(
            src.at[e, pl.ds(0, rows_), pl.ds(0, cols)],
            dst.at[slot, pl.ds(0, rows_), pl.ds(0, cols)],
            sem.at[slot],
        )

    for_layer = functools.partial(
        for_layer_experts, l, kind, layer_ex, kind_layers, group_lo
    )

    def _slot_mod(x):
        if nslot & (nslot - 1) == 0:
            return jnp.bitwise_and(x, nslot - 1)
        return x % nslot

    def issue_experts(lo, hi, slot0=None, uniq_fn=None):
        s0 = _slot_mod(lo) if slot0 is None else slot0
        get_u = (lambda t: rget("uniq", t)) if uniq_fn is None else uniq_fn

        def leaf(refs, off):
            def one(t, sl):
                e = get_u(t)
                for j in range(4):
                    slab_copy(refs, off, e, sl, j).start()
                return jnp.where(sl + 1 == nslot, jnp.int32(0), sl + 1)

            jax.lax.fori_loop(lo, hi, one, s0)

        for_layer(leaf)

    pairs = c.ex_opt and nslot >= 4 and len(expert_units(c)) <= 8
    use_pair_cfg = bool(
        c.ex_pair
        and kind == "fp4"
        and c.compact_rows > 0
        and c.tiled_vmem_y >= 1
        and pairs
    )
    # Full-ring wait-then-end-refill for paired QBLOCK FP4 experts: prefilling all
    # nslot slots (6 FP4 experts = 19.2 MiB in flight vs 4 = 12.8 MiB) and issuing
    # the replacement expert(s) into the just-consumed slot(s) right after W2 (before
    # _pack_y_tiles + ysend scatter) eliminates the ~140-cycle top-of-loop DMA-vs-W13
    # alias bubble in pair_body and 75-98-cycle bubble in ebody while overlapping
    # predicated DMA issue with W2's tail and output packing inside one basic block.
    use_uniform_issue = bool(one_sem and use_pair_cfg)
    # At 128 rows, predicate the layer group's DMA in the same basic block as
    # W2 retirement so the next refill can overlap output packing. Larger plans
    # retain the compact tree to limit instruction-cache pressure.
    flat_layer = use_uniform_issue and (c.rows == 128 or not split_rows8(c))
    pdepth = nslot if use_uniform_issue else (nslot - 2 if pairs else depth)
    for_layer_flat = functools.partial(
        for_layer_experts_flat, l, kind, layer_ex, kind_layers, group_lo
    )

    def issue_one_direct(t, sl, cond=None):
        """Issue all four slabs of distinct expert ``t`` into ``sl`` when ``t < n_u`` (and ``cond``)."""
        e = rget("uniq", jnp.minimum(t, jnp.maximum(n_u - 1, 0)))
        t_ok = (t < n_u) if cond is None else ((t < n_u) & cond)

        def _leaf1(refs, off):
            for j in range(4):
                slab_copy(refs, off, e, sl, j).start()

        if flat_layer:
            for_layer_flat(t_ok, _leaf1)
        else:
            pl.when(t_ok)(lambda: for_layer(_leaf1))

    def issue_two_direct(t0, sl0, sl1):
        """Issue all four slabs of distinct experts ``(t0, t0 + 1)`` into ``(sl0, sl1)``."""
        n_clamp = jnp.maximum(n_u - 1, 0)
        e0 = rget("uniq", jnp.minimum(t0, n_clamp))
        e1 = rget("uniq", jnp.minimum(t0 + 1, n_clamp))
        t0_ok = t0 < n_u
        t1_ok = (t0 + 1) < n_u
        if flat_layer:

            def _leaf_e0(refs, off):
                for j in range(4):
                    slab_copy(refs, off, e0, sl0, j).start()

            def _leaf_e1(refs, off):
                for j in range(4):
                    slab_copy(refs, off, e1, sl1, j).start()

            for_layer_flat(t0_ok, _leaf_e0)
            for_layer_flat(t1_ok, _leaf_e1)
            return

        def _leaf(refs, off):
            for j in range(4):
                slab_copy(refs, off, e0, sl0, j).start()

            @pl.when(t1_ok)
            def _():
                for j in range(4):
                    slab_copy(refs, off, e1, sl1, j).start()

        pl.when(t0_ok)(lambda: for_layer(_leaf))

    def start_expert(i, slot=None):
        if pairs:
            s_iss = (
                None
                if slot is None
                else jnp.where(
                    slot + pdepth >= nslot, slot + pdepth - nslot, slot + pdepth
                )
            )
            pl.when((jnp.bitwise_and(i, 1) == 0) & (i + pdepth < n_u))(
                lambda: issue_experts(
                    i + pdepth, jnp.minimum(i + pdepth + 2, n_u), slot0=s_iss
                )
            )
        else:

            @pl.when(i + depth < n_u)
            def _():
                e = rget("uniq", i + depth)
                sl = (
                    _slot_mod(i + depth)
                    if slot is None
                    else jnp.where(
                        slot + depth >= nslot, slot + depth - nslot, slot + depth
                    )
                )
                for_layer(
                    lambda refs, off: [
                        slab_copy(refs, off, e, sl, j).start() for j in range(4)
                    ]
                )

    def issue_pair_direct(i, slot=None):
        """Issue the expert pair starting at i + pdepth when i is known even (ex_pair_odd)."""
        s_iss = (
            None
            if slot is None
            else jnp.where(slot + pdepth >= nslot, slot + pdepth - nslot, slot + pdepth)
        )
        pl.when(i + pdepth < n_u)(
            lambda: issue_experts(
                i + pdepth, jnp.minimum(i + pdepth + 2, n_u), slot0=s_iss
            )
        )

    def wait_expert(slot, j_parts=(0, 1, 2, 3)):
        if one_sem:
            if 0 not in j_parts:
                return
            wref = (
                S["w13"]
                .reshape(nslot_fp4 * (He // FP4_PACK), 2 * Il)
                .at[pl.ds(0, tot_fp4_u32 // wait_cols), pl.ds(0, wait_cols)]
            )
            pltpu.make_async_copy(wref, wref, S["w13_sems"].at[slot]).wait()
            return
        tl = l if isinstance(l, int) else kind_layers[kind][0]
        trefs, toff = layer_ex[tl]
        for j in j_parts:
            slab_copy(trefs, toff, 0, slot, j).wait()

    uniq_p = (lambda t: rget("uniq", t)) if uniq_early is None else uniq_early
    if before_slot4 is not None:
        # Explicit WAR ordering on w13 pad aliasing:
        # - Normally compact e8m0 pads live in w13[4:6] (o_rows_c <= 128), so
        #   FP4 slots [0, 4) or FP8 slots [0, 2) are disjoint and launch early.
        # - For R=128 (o_rows_c = 144 > 128), compact pads span w13[2:6], so
        #   only FP4 slots [0, 2) or FP8 slot [0, 1) (w13[0:2]) are disjoint.
        # - before_slot4() (= o_finish()) drains every pending o_ag send/relay
        #   before any DMA targeting aliased w13 slots is issued.
        wide_w13_pads = bool(hl_compact_e8m0(c) and hl_compact_pad_rows(c) > 128)
        if wide_w13_pads:
            safe_slots = min(2 if kind == "fp4" else 1, pdepth)
        else:
            safe_slots = min(4 if kind == "fp4" else 2, pdepth)
        if use_uniform_issue:

            def _issue_prologue_range(t_lo: int, t_hi: int):
                es_p = [uniq_p(jnp.minimum(t, n_u - 1)) for t in range(t_lo, t_hi)]

                def _prologue_unrolled(refs, off):
                    for idx, t in enumerate(range(t_lo, t_hi)):

                        @pl.when(t < n_u)
                        def _(e=es_p[idx], t=t):
                            for j in range(4):
                                slab_copy(refs, off, e, t, j).start()

                for_layer(_prologue_unrolled)

            if safe_slots > 0:
                pl.when(n_u > 0)(lambda: _issue_prologue_range(0, safe_slots))
            before_slot4()
            if pdepth > safe_slots:
                pl.when(n_u > safe_slots)(
                    lambda: _issue_prologue_range(safe_slots, pdepth)
                )
        else:
            if safe_slots > 0:
                issue_experts(
                    0,
                    jnp.minimum(safe_slots, n_u),
                    slot0=jnp.int32(0),
                    uniq_fn=uniq_p,
                )
            before_slot4()
            if pdepth > safe_slots:
                pl.when(n_u > safe_slots)(
                    lambda: issue_experts(
                        safe_slots,
                        jnp.minimum(pdepth, n_u),
                        slot0=jnp.int32(safe_slots),
                        uniq_fn=uniq_p,
                    )
                )
    elif use_uniform_issue:

        def _issue_prologue():
            es_p = [uniq_p(jnp.minimum(t, n_u - 1)) for t in range(pdepth)]

            def _prologue_unrolled(refs, off):
                for t in range(pdepth):

                    @pl.when(t < n_u)
                    def _(e=es_p[t], t=t):
                        for j in range(4):
                            slab_copy(refs, off, e, t, j).start()

            for_layer(_prologue_unrolled)

        pl.when(n_u > 0)(_issue_prologue)
    else:
        issue_experts(0, jnp.minimum(pdepth, n_u), slot0=jnp.int32(0), uniq_fn=uniq_p)
    return (
        nslot,
        W13,
        W2,
        S13,
        S2,
        start_expert,
        wait_expert,
        pairs,
        one_sem,
        issue_pair_direct,
        pdepth,
        use_uniform_issue,
        issue_one_direct,
        issue_two_direct,
    )


def fill_fold_v_pool_router(k: KernelCtx, smr, *, prep_lhs: bool = False):
    """Fill ``S['fold_v']`` (and optionally ``S['lhs']``) for a folded pool/router pass."""
    c, S, H, Hl, R = k.c, k.S, k.H, k.Hl, k.R
    bf16, lhs_3d, vpads_tiles = k.bf16, k.lhs_3d, k.vpads_tiles
    vpads = c.tiled_vmem_pads
    fv_packed = S["fold_v"].shape[1] == LANE
    fv_nt = Hl // LANE
    for d in range(c.tp):
        cs = pl.ds(d * Hl, Hl)
        g_d = smr[SMALL["pre_ffn_w"] : SMALL["pre_ffn_w"] + 1, cs]
        a_d = smr[SMALL["attn_alpha"] : SMALL["attn_alpha"] + 1, cs]
        b_d = smr[SMALL["attn_beta"] : SMALL["attn_beta"] + 1, cs]
        fv0 = b_d * g_d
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
    if not prep_lhs:
        return
    if c.tile_loops and vpads and R % 16 == 0 and H % 2048 == 0:
        _fill_fold_lhs(S["lhs"], S["h_stream"], S["fold_v"], R, H, Hl)
        return

    def _fold_lhs_o(rs, t):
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

    vpads_tiles(_fold_lhs_o)


def moe_tiled(k: KernelCtx, l, smr, kind, nxt):
    """Leaves the ffn branch all-gathered in pad_f (or in flight)."""
    H = k.H
    He = k.He
    Hel = k.Hel
    Hl = k.Hl
    Il = k.Il
    K = k.K
    NBR = k.NBR
    R = k.R
    RT = k.RT
    S = k.S
    ag_start = k.ag_start
    ag_tile_start = k.ag_tile_start
    bf16 = k.bf16
    blk_owner = k.blk_owner
    c = k.c
    coll = k.coll
    divmod_nn = k.divmod_nn
    expert_io_tiled = k.expert_io_tiled
    f32 = k.f32
    for_tiles = k.for_tiles
    gathered_tile = k.gathered_tile
    hag_start = k.hag_start
    lhs_3d = k.lhs_3d
    me = k.me
    mv_tiled = k.mv_tiled
    n_live = k.n_live
    o_blocks = k.o_blocks
    pad_view = k.pad_view
    pipe_u = k.pipe_u
    rcopy = k.rcopy
    rget = _make_fast_rget(k)
    stream_pair_y = k.stream_pair_y
    tc_rmap = k.tc_rmap
    tc_smap = k.tc_smap
    tile_live = k.tile_live
    tile_pass = k.tile_pass
    tiled_fold_lhs = k.tiled_fold_lhs
    tp_rank = k.tp_rank
    tsem = k.tsem
    u_finish = k.u_finish
    u_start = k.u_start
    unique_experts = k.unique_experts
    use_pair_y = k.use_pair_y
    vpads_tiles = k.vpads_tiles
    ws = k.ws
    y_block = k.y_block
    yw = k.yw
    Rc = c.rows_per_dev
    Ep = c.n_experts_padded
    vy = c.tiled_vmem_y
    vpads = c.tiled_vmem_pads
    chip_perm = tiled_y_chip_perm(c)
    bof = functools.partial(y_block_of_rank, chip_perm=chip_perm)
    rob = functools.partial(y_rank_of_block, chip_perm=chip_perm)
    my_row0 = bof(me) * Rc

    def owner_live(o):
        return bof(o) * Rc < n_live

    # Allow wunpool (2 tiles, 4 MiB) to prefetch during the idle HBM window of
    # pool_router_fold tail + topk + unique_experts before expert DMAs start; hold
    # next-layer wqkvg refills (>= ws.T) until after u_ag remote sends launch so
    # dense HBM refills neither contend with expert slabs nor head-of-line block u_ag.
    ws.hold = ws.T if k.can_fuse_u_unpool else ws.ranges["wunpool"][0]
    pool_direct_pad = bool(vpads)
    pool_slot = me if coll.pair_ag >= 1 else tp_rank
    o_finish = None
    if c.fold_o:
        fuse_fold_lhs_o = bool(c.tile_loops and vpads and R <= 64)
        if not k.prep_o_fold_in_ors:
            fill_fold_v_pool_router(k, smr, prep_lhs=not fuse_fold_lhs_o)
        if k.defer_o_rs_send:
            # Drain o_rs sends out of o_buf (aliased in ysend) before mv_fold writes
            # acc1_refs into ysend; peers already finished o_rs wait_recv before o_ag.
            k.drain_o_rs_sends()
        wait_block, o_finish = o_blocks()
        if c.tiled_vmem_pads and k.coll_r_zero < R and not hl_compact_e8m0(c):
            # Zero the 8-sublane-aligned dead suffix [coll_r_zero, R) of pad_o_ag,
            # which is disjoint from incoming [0, coll_r_trim) o_ag remote DMAs and
            # clears stale/uninitialized bytes before pool_router_fold reads R rows.
            z_dead_o = jnp.zeros(
                (R - k.coll_r_zero, S["pad_o_ag"].shape[2]), S["pad_o_ag"].dtype
            )
            dead_o_sl = pl.ds(k.coll_r_zero, R - k.coll_r_zero)
            for d_z in range(c.tp):
                S["pad_o_ag"][d_z, dead_o_sl] = z_dead_o
        names = ("wpool", "wrouter")
        # Stage the second fold half in ysend columns past pad_pool (0..Hel//2),
        # keeping it disjoint from early peer pool_ag writes under inter-rank skew.
        pool_off = Hel // 2
        use_vmem_acc1 = bool(
            c.tile_loops
            and c.tiled_vmem_y >= 1
            and c.top_k >= 2
            and pool_off % LANE == 0
            and Hel >= Ep
            and yw >= pool_off + max(Hel, Ep)
            and S["acc"].shape[1] >= Hel + Ep
        )
        ss_buf = (
            S["fold_stage"].at[:, pl.ds(0, LANE)]
            if (c.tile_loops and "fold_stage" in S)
            else None
        )
        with _scope("pool_router_fold"):
            if use_vmem_acc1:
                ys_f32 = S["ysend"].reshape(c.top_k, R, yw).bitcast(f32)
                ws.mv_fold(
                    l,
                    names,
                    nxt,
                    _fold_g(c, names),
                    Hl,
                    wait_block,
                    tiled_fold_lhs(
                        "pad_o_ag",
                        ss_buf=ss_buf,
                        from_h_stream=fuse_fold_lhs_o,
                    ),
                    acc0_refs={
                        "wpool": S["acc"].at[:, pl.ds(0, Hel)],
                        "wrouter": S["acc"].at[:, pl.ds(Hel, Ep)],
                    },
                    acc1_refs={
                        "wpool": ys_f32.at[0, :, pl.ds(pool_off, Hel)],
                        "wrouter": ys_f32.at[1, :, pl.ds(pool_off, Ep)],
                    },
                    row_chunk=c.fold_row_chunk,
                )
            else:
                acc_pr = ws.mv_fold(
                    l,
                    names,
                    nxt,
                    _fold_g(c, names),
                    Hl,
                    wait_block,
                    tiled_fold_lhs(
                        "pad_o_ag",
                        ss_buf=ss_buf,
                        from_h_stream=fuse_fold_lhs_o,
                    ),
                )

        def _stream_fold_pr_scales(rs):
            ss_a = jnp.zeros((RT, LANE), f32)
            for d in range(c.tp):
                a_d = _unpack_hl_ref(S["pad_o_ag"].at[d], rs, c, for_rs=False)
                ss_a = _add_lane_sq(ss_a, a_d)
            s_a = jax.lax.rsqrt(
                jnp.sum(ss_a, axis=1, keepdims=True) * jnp.float32(1.0 / H) + c.post_eps
            )
            ss_s = jnp.zeros((RT, LANE), f32)
            for d in range(c.tp):
                cs = pl.ds(d * Hl, Hl)
                al_d = smr[SMALL["attn_alpha"] : SMALL["attn_alpha"] + 1, cs]
                be_d = smr[SMALL["attn_beta"] : SMALL["attn_beta"] + 1, cs]
                a_d = _unpack_hl_ref(S["pad_o_ag"].at[d], rs, c, for_rs=False)
                s_d = al_d * S["h_stream"][rs, cs] + be_d * (a_d * s_a).astype(
                    bf16
                ).astype(f32)
                S["h_stream"][rs, cs] = s_d
                ss_s = _add_lane_sq(ss_s, s_d)
            r_inv = jax.lax.rsqrt(
                jnp.sum(ss_s, axis=1, keepdims=True) * jnp.float32(1.0 / H) + c.rms_eps
            )
            return s_a, r_inv

        pool_dst = S["pad_pool"].at[pool_slot] if pool_direct_pad else S["pool_send"]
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

            def _fold_pr(rs, t):
                if s_buf is not None:
                    s_a = s_buf[rs, :]
                    s_a_p = (
                        jnp.concatenate([s_a] * (Hel // LANE), axis=1)
                        if Hel % LANE == 0
                        else s_a[:, :1]
                    )
                    s_a_r = (
                        jnp.concatenate([s_a] * (Ep // LANE), axis=1)
                        if Ep % LANE == 0
                        else s_a[:, :1]
                    )
                else:
                    ss_a = jnp.zeros((RT, LANE), f32)
                    for d in range(c.tp):
                        a_d = _unpack_hl_ref(S["pad_o_ag"].at[d], rs, c, for_rs=False)
                        ss_a = _add_lane_sq(ss_a, a_d)
                    s_a = jax.lax.rsqrt(
                        jnp.sum(ss_a, axis=1, keepdims=True) * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                    s_a_p = s_a
                    s_a_r = s_a
                r_inv = _fold_h_stream_single_pass(
                    S["pad_o_ag"],
                    S["h_stream"],
                    rs,
                    s_a,
                    smr,
                    SMALL["attn_alpha"],
                    SMALL["attn_beta"],
                    None,
                    c,
                )
                wp_sc_t = smr[SMALL["wpool_s"] : SMALL["wpool_s"] + 1, :Hel]
                pooled = (
                    r_inv
                    * (
                        S["acc"][rs, pl.ds(0, Hel)]
                        + s_a_p * ys_f32[0, rs, pl.ds(pool_off, Hel)]
                    )
                    * wp_sc_t
                ).astype(bf16)
                pool_dst[rs] = _pack_bf16x2(pooled)
                r0 = S["acc"][rs, pl.ds(Hel, Ep)]
                r1 = ys_f32[1, rs, pl.ds(pool_off, Ep)]
                S["acc"][rs, pl.ds(0, Ep)] = r_inv * (r0 + s_a_r * r1)

            for_tiles(_fold_pr)
        elif c.tile_loops:
            # per-row scales from one loop; the partial sums combine as values after it
            def _fold_pr(rs, t):
                if ss_buf is not None:
                    s_a = jax.lax.rsqrt(
                        jnp.sum(ss_buf[rs, :], axis=1, keepdims=True)
                        * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                else:
                    ss_a = jnp.zeros((RT, LANE), f32)
                    for d in range(c.tp):
                        a_d = _unpack_hl_ref(S["pad_o_ag"].at[d], rs, c, for_rs=False)
                        ss_a = _add_lane_sq(ss_a, a_d)
                    s_a = jax.lax.rsqrt(
                        jnp.sum(ss_a, axis=1, keepdims=True) * jnp.float32(1.0 / H)
                        + c.post_eps
                    )
                r_inv = _fold_h_stream_single_pass(
                    S["pad_o_ag"],
                    S["h_stream"],
                    rs,
                    s_a,
                    smr,
                    SMALL["attn_alpha"],
                    SMALL["attn_beta"],
                    None,
                    c,
                )
                S["fold_stage"][rs, pl.ds(0, LANE)] = jnp.broadcast_to(s_a, (RT, LANE))
                S["fold_stage"][rs, pl.ds(LANE, LANE)] = jnp.broadcast_to(
                    r_inv, (RT, LANE)
                )

            for_tiles(_fold_pr)
            wp_sc = smr[SMALL["wpool_s"] : SMALL["wpool_s"] + 1, :Hel]
            s_a_all = S["fold_stage"][:, pl.ds(0, 1)]
            r_inv_all = S["fold_stage"][:, pl.ds(LANE, 1)]
            pooled = (
                (
                    r_inv_all
                    * (acc_pr["wpool"][:R] + s_a_all * acc_pr["wpool"][R:])
                    * wp_sc
                )
                .astype(bf16)
                .astype(f32)
            )
            pool_dst[...] = _pack_bf16x2(pooled)
            S["acc"][:, pl.ds(0, Ep)] = r_inv_all * (
                acc_pr["wrouter"][:R] + s_a_all * acc_pr["wrouter"][R:]
            )
        else:
            wp_sc = smr[SMALL["wpool_s"] : SMALL["wpool_s"] + 1, :Hel]
            for t in range(R // RT):
                r0, r1 = t * RT, (t + 1) * RT
                rs = pl.ds(r0, RT)
                s_a, r_inv = _stream_fold_pr_scales(rs)
                pooled_t = (
                    (
                        r_inv
                        * (
                            acc_pr["wpool"][r0:r1]
                            + s_a * acc_pr["wpool"][R + r0 : R + r1]
                        )
                        * wp_sc
                    )
                    .astype(bf16)
                    .astype(f32)
                )
                pool_dst[rs] = _pack_bf16x2(pooled_t)
                S["acc"][rs, pl.ds(0, Ep)] = r_inv * (
                    acc_pr["wrouter"][r0:r1] + s_a * acc_pr["wrouter"][R + r0 : R + r1]
                )
        pool_relay, pool_wait_recv, pool_wait_send = coll.all_gather_staged_start(
            "pool",
            pool_dst,
            tp_rank,
            src_in_pad=pool_direct_pad,
        )
    else:
        with _scope("pool_mv"):
            mv_tiled(l, "wpool", nxt, smr)
        pool_dst = S["pad_pool"].at[pool_slot] if pool_direct_pad else S["pool_send"]
        if (c.ex_opt or vpads) and R <= c.untiled_max_rows:
            pool_dst[...] = _pack_bf16x2(
                S["acc"][:, pl.ds(0, Hel)].astype(bf16).astype(f32)
            )
        else:

            def pool_tile(rows, t):
                pooled = S["acc"][rows, pl.ds(0, Hel)].astype(bf16).astype(f32)
                pool_dst[rows] = _pack_bf16x2(pooled)

            for_tiles(pool_tile)
        if vpads:
            pool_relay, pool_wait_recv, pool_wait_send = coll.all_gather_staged_start(
                "pool",
                pool_dst,
                tp_rank,
                src_in_pad=pool_direct_pad,
            )
        else:
            pool_wait_recv = ag_start("pool", S["pool_send"], S["pad_pool"].at[tp_rank])
            pool_relay = lambda: None
            pool_wait_send = lambda: None
        with _scope("router_mv"):
            mv_tiled(l, "wrouter", nxt, smr)
    bias = smr[SMALL["expert_bias"] : SMALL["expert_bias"] + 1, :Ep]

    def topk_rows(rows):
        sc = jax.nn.sigmoid(S["acc"][rows, pl.ds(0, Ep)] * c.router_mult)
        ids_list, picks = _topk_iter(sc + bias, K)
        wsel = jnp.concatenate(
            [jnp.sum(jnp.where(p, sc, 0.0), axis=1, keepdims=True) for p in picks],
            axis=1,
        )
        wsel = (
            wsel / (jnp.sum(wsel, axis=1, keepdims=True) + c.router_eps) * c.route_scale
        )
        S["ids_v"][rows, pl.ds(0, K)] = jnp.concatenate(ids_list, axis=1)
        S["wsel_v"][rows, pl.ds(0, K)] = wsel

    with _scope("topk"):
        if c.topk_xpose and R >= 32:
            # Roll _topk_xpose on cold static layers (L0, L61: 2/62 layers) as well as
            # R=128 q>=8 to reclaim ~1.25k cold IMEM bundles at 0 us steady-state cost.
            loop_tk = bool((R == LANE and k.q >= 8) or isinstance(l, int))
            if R <= LANE:
                ids_f, wsel_f = _topk_xpose(
                    jax.nn.sigmoid(S["acc"][:, pl.ds(0, Ep)] * c.router_mult),
                    bias,
                    K,
                    c.router_eps,
                    c.route_scale,
                    loop_rounds=loop_tk,
                )
                S["ids_v"][...] = ids_f
                S["wsel_v"][...] = wsel_f
            else:
                br_tk = (
                    LANE
                    if R % LANE == 0
                    else (64 if R % 64 == 0 else (32 if R % 32 == 0 else RT))
                )

                def topk_xpose_tile(t, carry_):
                    rs_tk = pl.ds(pl.multiple_of(t * br_tk, br_tk), br_tk)
                    ids_f, wsel_f = _topk_xpose(
                        jax.nn.sigmoid(S["acc"][rs_tk, pl.ds(0, Ep)] * c.router_mult),
                        bias,
                        K,
                        c.router_eps,
                        c.route_scale,
                        loop_rounds=False,
                    )
                    S["ids_v"][rs_tk] = ids_f
                    S["wsel_v"][rs_tk] = wsel_f
                    return carry_

                jax.lax.fori_loop(0, R // br_tk, topk_xpose_tile, 0)
        elif c.ex_opt and R <= c.untiled_max_rows:
            topk_rows(pl.ds(0, R))
        else:
            for_tiles(lambda rows, t: topk_rows(rows))
    early_prol = bool(c.vec_route and vpads)
    cp_route_async = None
    ex_before_slot4 = (
        o_finish if (_alias_pads_into_w13(c) and o_finish is not None) else None
    )
    if early_prol:
        # Start the expert prologue inside route_tiled right after sorted uniq IDs
        # land in SMEM (before route_perm) so the 6-expert (19.2 MiB) FP4 cold-start
        # HBM transfer overlaps with route_perm, route_dma, pool_ag, and ex_setup.
        n_u_box = [None]
        io_box = [None]

        def _on_uniq_ready(cp_early, nu_row):
            cp_early.wait()
            n_u_box[0] = S["ids_s"][nu_row, 0]
            io_box[0] = expert_io_tiled(
                l,
                kind,
                n_u_box[0],
                uniq_early=lambda t: S["ids_s"][0, t],
                before_slot4=ex_before_slot4,
            )

        with _scope("unique_experts"):
            cp_route_async = k.route_tiled(
                on_uniq_ready=_on_uniq_ready,
                async_dma=True,
            )
        if io_box[0] is not None:
            n_u = n_u_box[0]
            io_tuple = io_box[0]
        else:
            cp_route_async.wait()
            cp_route_async = None
            n_u = S["route_s"][4 * NBR, 0]
            io_tuple = expert_io_tiled(l, kind, n_u, before_slot4=ex_before_slot4)
    else:
        with _scope("unique_experts"):
            n_u = unique_experts(None, l)
        io_tuple = expert_io_tiled(l, kind, n_u, before_slot4=ex_before_slot4)
    if ex_before_slot4 is not None:
        o_finish = None
    (
        nslot,
        W13,
        W2,
        S13,
        S2,
        start_expert,
        wait_expert,
        issue_pairs,
        one_sem,
        issue_pair_direct,
        _pdepth,
        use_uniform_issue,
        issue_one_direct,
        issue_two_direct,
    ) = io_tuple
    unstrided_s = tp_unstrided_scales(c)
    pre_w = smr[SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, :He]
    prequant_x = bool(c.ex_lhs_fp8 >= 1 and (kind != "fp4"))
    xsc_ref = S["ids_v"].bitcast(f32)
    pool_split = bool(
        vpads and coll.pair_ag >= 1 and not prequant_x and c.tp == 8 and Hel % LANE == 0
    )
    with _scope("pool_ag"):
        pool_relay()
        if not pool_split:
            pool_wait_recv()

    with _scope("ex_setup"):
        if vpads:
            if pool_split:
                half_tp = c.tp // 2
                p_chip = me // 2
                p_core = me % 2
                p_other = 1 - p_core
                p_partner = 2 * p_chip + p_other

                # Overlap the 3 intra-chip D2D partner relays (far_pair_cps) with the
                # partial sum-of-squares over our 5 already-arrived slots (4 same-core
                # slots + own-chip partner, whose D2D copy finished in pool_relay()).
                def _ss_own(rs, t):
                    ss = jnp.zeros((RT, LANE), f32)
                    for ch in range(4):
                        ss = _add_lane_sq(
                            ss, _unpack_bf16x2(S["pad_pool"][2 * ch + p_core, rs])
                        )
                    ss = _add_lane_sq(ss, _unpack_bf16x2(S["pad_pool"][p_partner, rs]))
                    S["acc"][rs, pl.ds(0, LANE)] = ss

                vpads_tiles(_ss_own)
                pool_wait_recv()

                def _tile(rs, t):
                    ss = S["acc"][rs, pl.ds(0, LANE)]
                    for d_p in (1, 2, 3):
                        ss = _add_lane_sq(
                            ss,
                            _unpack_bf16x2(
                                S["pad_pool"][
                                    2 * jnp.bitwise_xor(p_chip, d_p) + p_other, rs
                                ]
                            ),
                        )
                    inv = jax.lax.rsqrt(
                        jnp.sum(ss, axis=1, keepdims=True) * jnp.float32(1.0 / He)
                        + c.rms_eps
                    )
                    for d in range(half_tp):
                        cs_lo = pl.ds(d * Hel, Hel)
                        cs_hi = pl.ds((d + half_tp) * Hel, Hel)
                        w_lo = smr[
                            SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, cs_lo
                        ]
                        w_hi = smr[
                            SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, cs_hi
                        ]
                        x_lo = (
                            _unpack_bf16x2(S["pad_pool"][d, rs]) * inv * w_lo
                        ).astype(bf16)
                        x_hi = (
                            _unpack_bf16x2(S["pad_pool"][d + half_tp, rs]) * inv * w_hi
                        ).astype(bf16)
                        b_lo = jax.lax.bitcast_convert_type(
                            x_lo.astype(f32), jnp.uint32
                        )
                        b_hi = jax.lax.bitcast_convert_type(
                            x_hi.astype(f32), jnp.uint32
                        )
                        S["xfull"][rs, cs_lo] = (b_lo >> 16) | (
                            b_hi & jnp.uint32(0xFFFF0000)
                        )

            elif not prequant_x and c.tp % 2 == 0 and Hel % LANE == 0:
                half_tp = c.tp // 2

                def _tile(rs, t):
                    ss = jnp.zeros((RT, LANE), f32)
                    for d in range(c.tp):
                        ss = _add_lane_sq(ss, _unpack_bf16x2(S["pad_pool"][d, rs]))
                    inv = jax.lax.rsqrt(
                        jnp.sum(ss, axis=1, keepdims=True) * jnp.float32(1.0 / He)
                        + c.rms_eps
                    )
                    # xfull_packed stores columns [0, He//2) in the low 16 bits and
                    # columns [He//2, He) in the high 16 bits of each u32 word, so pair
                    # rank d (in [0, tp//2)) with rank d + tp//2 per Hel-wide word slice.
                    for d in range(half_tp):
                        cs_lo = pl.ds(d * Hel, Hel)
                        cs_hi = pl.ds((d + half_tp) * Hel, Hel)
                        w_lo = smr[
                            SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, cs_lo
                        ]
                        w_hi = smr[
                            SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, cs_hi
                        ]
                        x_lo = (
                            _unpack_bf16x2(S["pad_pool"][d, rs]) * inv * w_lo
                        ).astype(bf16)
                        x_hi = (
                            _unpack_bf16x2(S["pad_pool"][d + half_tp, rs]) * inv * w_hi
                        ).astype(bf16)
                        b_lo = jax.lax.bitcast_convert_type(
                            x_lo.astype(f32), jnp.uint32
                        )
                        b_hi = jax.lax.bitcast_convert_type(
                            x_hi.astype(f32), jnp.uint32
                        )
                        S["xfull"][rs, cs_lo] = (b_lo >> 16) | (
                            b_hi & jnp.uint32(0xFFFF0000)
                        )

            else:

                def _tile(rs, t):
                    x = _rms(
                        gathered_tile(S["pad_pool"].at[:, rs]), c.rms_eps, pre_w
                    ).astype(bf16)
                    if prequant_x:
                        xs_f32, xsc = _scale_fp8_range(x)
                        S["xfull"][rs] = _pack_bf16x2(xs_f32)
                        xsc_ref[rs] = jnp.broadcast_to(xsc, (RT, LANE))
                    else:
                        S["xfull"][rs] = _pack_bf16x2(x)

            vpads_tiles(_tile)
        else:

            def xfull_tile(rows, t, v):
                x = _rms(gathered_tile(v[0]), c.rms_eps, pre_w).astype(bf16)
                if prequant_x:
                    xs_f32, xsc = _scale_fp8_range(x)
                    S["xfull"][rows] = _pack_bf16x2(xs_f32)
                    xsc_ref[rows] = jnp.broadcast_to(xsc, (RT, LANE))
                else:
                    S["xfull"][rows] = _pack_bf16x2(x)
                return []

            tile_pass([(pad_view(S["pad_pool"]), S["pltile"])], xfull_tile)
        # Drain pool_ag sends out of pad_pool (aliased in ysend) before zeroing or
        # writing ysend in experts.
        pool_wait_send()
        if vy >= 1:

            @pl.when(n_live < R)
            def _zero_ysend():
                # Every live row r < (n_live // RT) * RT <= n_live has all K distinct
                # experts overwritten in expert_run, so only tiles from n_live // RT
                # onward (covering every padded row [n_live, R)) need zeroing.
                if c.tile_loops and R >= RT:
                    z_rt = jnp.zeros((RT, K, yw), jnp.uint32)
                    t_start = jnp.clip(n_live // RT, 0, R // RT)

                    def _zero_step(t, carry_):
                        S["ysend"][pl.ds(pl.multiple_of(t * RT, RT), RT)] = z_rt
                        return carry_

                    jax.lax.fori_loop(t_start, R // RT, _zero_step, 0)
                else:
                    S["ysend"][...] = jnp.zeros((R, K, yw), jnp.uint32)

    if cp_route_async is not None:
        with _scope("route_dma"):
            cp_route_async.wait()

    # QBLOCK fp4: remote-self-copy in vy=0 yemit; divmod_nn applies to ALL vec_route layers (fp4 + fp8)
    q_idx = bool(c.qblock and kind == "fp4" and c.vec_route)
    use_divmod = bool(c.vec_route)

    def perm_at(i):
        return rget("perm", i)

    pad_y = S["pad_y"]
    # only the split expert loop has one group per owner / chip block
    group_end_send = bool(
        c.y_send_group_end
        and vy >= 1
        and y_block
        and not use_pair_y
        and c.split_rows
        and kind == "fp4"
    )
    group_end_send_py = bool(
        c.y_send_group_end and stream_pair_y and c.split_rows and kind == "fp4"
    )
    if vy == 0:
        y_rsem = S["tc_rsems"].at[tc_rmap["y"]]
        for b in range(3):
            S["ypend"][b] = 0
        ystage = S["ystage"]

        def ydrain(b):
            """Waits for the row DMAs out of ystage[b] (local or remote: same bytes)."""
            tmpl = pltpu.make_async_copy(
                ystage.at[0, pl.ds(0, 1)],
                pad_y.at[0, 0, pl.ds(0, 1)],
                S["ystage_sems"].at[b],
            )

            def w(i, carry):
                tmpl.wait()
                return carry

            jax.lax.fori_loop(0, S["ypend"][b], w, 0)
            S["ypend"][b] = 0

        def yemit(yp, first, n_valid):
            n = yp.shape[0]
            b = S["ypend"][2] % 2
            ydrain(b)
            ystage.at[b][pl.ds(0, n), :] = yp

            def issue(j, carry):
                p = perm_at(first + j)
                if use_divmod:
                    r, k = divmod_nn(p, K)
                    owner, rl = divmod_nn(r, Rc)
                else:
                    r, k = p // K, p % K
                    owner, rl = r // Rc, r % Rc
                src = ystage.at[b, pl.ds(j, 1)]
                dst = pad_y.at[me, rl, pl.ds(k, 1)]
                if q_idx:
                    # one remote copy per row, own rows too (y_rs counts them):
                    # a local/remote pair runs both copies' bounds checks
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst,
                        send_sem=S["ystage_sems"].at[b],
                        recv_sem=y_rsem,
                        device_id=(owner,),
                    ).start()
                    return carry

                @pl.when(owner == me)
                def _():
                    pltpu.make_async_copy(src, dst, S["ystage_sems"].at[b]).start()

                @pl.when(owner != me)
                def _():
                    pltpu.make_async_remote_copy(
                        src_ref=src,
                        dst_ref=dst,
                        send_sem=S["ystage_sems"].at[b],
                        recv_sem=y_rsem,
                        device_id=(owner,),
                    ).start()

                return carry

            jax.lax.fori_loop(0, n_valid, issue, 0)
            S["ypend"][b] = n_valid
            S["ypend"][2] = S["ypend"][2] + 1

    def y_block_cp(owner):
        return rcopy(
            S["ysend"].at[pl.ds(pl.multiple_of(bof(owner) * Rc, Rc), Rc)],
            pad_y.at[me],
            owner,
            "y",
        )

    # All expert DMAs for this layer complete before y_rs/combine, so S["w2"][0]
    # ([64, He] u32 = [8*K, He] f32, 8-row aligned) is free as yn staging for both
    # INT8 and BF16 collective packing across Rc in {4, 6} and multiples of 8.
    use_mxu_combine = bool(
        vy >= 2
        and c.combine_loop
        and R >= 32
        and (Rc in (4, 6) or (Rc >= 8 and Rc % 8 == 0) or tiled_u_stream_halves(c))
        and K == 8
        and He == 4096
        and S["w2"].shape[1] >= 8 * K
        and S["w2"].shape[2] >= He
        and c.row_tile
        and c.tiled_vmem_pads
    )
    # Stripe-pipelined y_rs -> combine:
    # - Large buckets (Rc >= 32, R >= 256): overlaps >= 1.15 MiB/peer ICI payload.
    # - Partial u_stream_h buckets with >= 1 dead rank (Rc in (6, 8), bs=9,10,13,14):
    #   2-row (128 KiB) stripes so a dead rank's final remote group (g_=6, D2D partner)
    #   delivers stripe 0 in ~0.30 us instead of stalling partner combine + all 7 peers' u_ag.
    y_r_str_cfg = tiled_y_stripe_rows(c)
    y_stripe_pipe = bool(
        y_r_str_cfg > 0
        and not use_pair_y
        and (Rc >= 32 or (k.can_fuse_u_unpool and use_mxu_combine))
    )
    y_r_str = y_r_str_cfg if y_stripe_pipe else Rc
    y_n_stripes = Rc // y_r_str if y_stripe_pipe else 1

    def y_stripe_cp(owner, s):
        return pltpu.make_async_remote_copy(
            src_ref=S["ysend"].at[pl.ds(bof(owner) * Rc + s * y_r_str, y_r_str)],
            dst_ref=pad_y.at[me, pl.ds(s * y_r_str, y_r_str)],
            send_sem=S["tc_ssems"].at[tc_smap["y"]],
            recv_sem=S["y_rsems"].at[s],
            device_id=(owner,),
        )

    def y_send_all_stripes(owner):
        for s_y in range(y_n_stripes):
            y_stripe_cp(owner, s_y).start()

    def y_stripe_wait_cp(s):
        return pltpu.make_async_remote_copy(
            src_ref=S["ysend"].at[pl.ds(0, y_r_str)],
            dst_ref=pad_y.at[me, pl.ds(0, y_r_str)],
            send_sem=S["tc_ssems"].at[tc_smap["y"]],
            recv_sem=S["y_rsems"].at[s],
            device_id=(me,),
        )

    if use_pair_y:
        core_y = me % 2
        chip_y = me // 2
        partner_y = jnp.bitwise_xor(me, 1)
        other_y = 1 - core_y

        def ysend_blk(rk):
            return S["ysend"].at[pl.ds(pl.multiple_of(rk * Rc, Rc), Rc)]

        yp_cps = [
            pltpu.make_async_remote_copy(
                src_ref=ysend_blk(2 * c_o + other_y),
                dst_ref=pad_y.at[c_o],
                send_sem=S["pair_ssems"].at[4],
                recv_sem=S["pair_rsems"].at[4],
                device_id=(partner_y,),
            )
            for c_o in range(4)
        ]

    def ystore(yp, pairs, first, n_valid):
        if vy >= 1:
            for j, p in enumerate(pairs):
                r, k = divmod_nn(p, K) if use_divmod else (p // K, p % K)
                S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]
        else:
            yemit(yp, first, n_valid)

    split_w = c.ex_opt and not one_sem
    # ex_pair: the few-row (or unsplit) loop keeps one compact bucket, so pair arms add
    # little code
    use_pair = c.ex_pair and kind == "fp4" and c.compact_rows > 0
    split8 = split_rows8(c) if use_pair else 0
    split16 = split_rows16(c) if use_pair else 0
    if use_pair and c.split_rows and c.split_rows not in compact_buckets(c):
        raise ValueError(f"ex_pair: split_rows {c.split_rows} is not a compact bucket")
    bd_kc = c.blockdiag_kc
    cw13_fp4 = 64 if c.ex_opt and c.fp4_chunk_words == 128 else c.fp4_chunk_words
    cw2_fp4 = min(Il // FP4_PACK, 64 if c.ex_opt else 16)
    cw2_fp8 = min(Il // 4, 128 if c.ex_opt else 32)

    def wait_w2_if_needed(slot, wait_w2):
        if split_w:
            with _scope("ex_wait"):
                if isinstance(wait_w2, bool):
                    if wait_w2:
                        wait_expert(slot, (2, 3))
                else:
                    pl.when(wait_w2)(lambda: wait_expert(slot, (2, 3)))

    def gather_x(pairs):
        rows_ = [divmod_nn(p, K)[0] if use_divmod else p // K for p in pairs]
        if c.ex_opt:
            packed = jnp.concatenate(
                [S["xfull"][pl.ds(r, 1), :] for r in rows_], axis=0
            )
            return _unpack_bf16x2(packed).astype(bf16)
        return jnp.concatenate(
            [_unpack_bf16x2(S["xfull"][pl.ds(r, 1), :]) for r in rows_],
            axis=0,
        ).astype(bf16)

    def pq_sc_of(pairs):
        rows_ = [divmod_nn(p, K)[0] if use_divmod else p // K for p in pairs]
        return jnp.concatenate(
            [xsc_ref[pl.ds(r, 1), :] for r in rows_],
            axis=0,
        )[:, 0:1]

    def s13_fp8_row(slot):
        if unstrided_s:
            return S13[slot, 0, 0:1, pl.ds(0, 2 * Il)].astype(f32)
        return S13[slot, 0:1, pl.ds(0, 2 * Il)].astype(f32)

    def s2_fp8_row(slot):
        if unstrided_s:
            return jax.lax.bitcast_convert_type(S2[slot, 0:1, :] << jnp.uint32(16), f32)
        return S2[slot, 0:1, :].astype(f32)

    def s13_fp8_slice(slot, n0, tn):
        if unstrided_s:
            # Load the full 8-row bf16 tile (T(8,128)(2,1)) before slicing row 0:
            # a dynamic-column [0:1, pl.ds(n0, 256)] bf16 load lowers with a
            # partial sublane mask that mis-unpacks sublane 0's high bf16 instead
            # of sublane 4's low bf16.
            return S13[slot, 0, :, pl.ds(n0, tn)].astype(f32)[0:1, :]
        if S13.dtype == bf16 and S13.shape[1] >= 8:
            return S13[slot, 0:8, pl.ds(n0, tn)].astype(f32)[0:1, :]
        return S13[slot, 0:1, pl.ds(n0, tn)].astype(f32)

    def s2_fp8_slice(slot, n0, tn):
        if unstrided_s:
            return jax.lax.bitcast_convert_type(
                S2[slot, 0:1, pl.ds(n0, tn)] << jnp.uint32(16), f32
            )
        if S2.dtype == bf16 and S2.shape[1] >= 8:
            return S2[slot, 0:8, pl.ds(n0, tn)].astype(f32)[0:1, :]
        return S2[slot, 0:1, pl.ds(n0, tn)].astype(f32)

    def run_ffn_and_store(
        nrows,
        pair_fn,
        slot,
        e,
        blockdiag,
        first,
        n_valid,
        wait_w2=True,
        on_weights_done=None,
        roll_fp8_n=False,
    ):
        if c.qblock and kind == "fp4":
            # w2 waited for up front: a mid-arm DMA wait is a scheduling barrier
            # that drains the MXU between w13 and w2
            wait_w2_if_needed(slot, wait_w2)

            def _pair_rk(p):
                return divmod_nn(p, K) if use_divmod else (p // K, p % K)

            def _pair_r(p):
                return divmod_nn(p, K)[0] if use_divmod else (p // K)

            use_staged = (
                not blockdiag
                and not c.ex_nocomp
                and nrows >= 16
                and nrows % 16 == 0
                and nrows <= R
                and He <= H
            )
            if use_staged:
                half = He // 2
                if lhs_3d:
                    # S["lhs"] aliases w13[4:6] (live during experts); stage busy-arm
                    # x/y halves and h in dead S["acc"] (f32 rows 0..96) and g_tmp / amax
                    # in disjoint f32 rows 128..192.
                    acc_bf16 = S["acc"].bitcast(bf16)
                    lo_ref = acc_bf16.at[pl.ds(0, nrows), pl.ds(0, half)]
                    hi_ref = acc_bf16.at[pl.ds(64, nrows), pl.ds(0, half)]
                    h_ref = acc_bf16.at[pl.ds(128, nrows), pl.ds(0, Il)]
                    stage_arg = (lo_ref, hi_ref, h_ref)
                    pack_ref = (lo_ref, hi_ref)
                    g_tmp_ref = (
                        S["acc"].at[pl.ds(128, nrows), pl.ds(0, c.qblock)]
                        if c.qblock <= 1024
                        else None
                    )
                    amax_ref = S["acc"].at[pl.ds(128, nrows), pl.ds(1024, LANE)]
                else:
                    lo_ref = S["lhs"].at[pl.ds(0, nrows), pl.ds(0, half)]
                    hi_ref = S["lhs"].at[pl.ds(0, nrows), pl.ds(half, half)]
                    stage_arg = S["lhs"]
                    pack_ref = S["lhs"]
                    g_tmp_ref = (
                        S["acc"].at[pl.ds(0, nrows), pl.ds(0, c.qblock)]
                        if c.qblock <= S["acc"].shape[1]
                        else None
                    )
                    amax_ref = S["acc"].at[pl.ds(0, nrows), pl.ds(0, LANE)]
                stream_gather = nrows <= 32 and half % c.qblock == 0
                if stream_gather:
                    # Keep only row indices live across w13 (nrows scalars vs 2*nrows for (r, k)),
                    # deferring (r, k) decode to scatter time to halve SMEM spills.
                    rs_all = [_pair_r(pair_fn(j)) for j in range(nrows)]

                    def gather_x_fn(kk, block):
                        if kk >= half:
                            return None
                        los = []
                        for s0 in range(0, nrows, 16):
                            w = jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                    for r in rs_all[s0 : s0 + 16]
                                ],
                                axis=0,
                            )
                            lo = jax.lax.bitcast_convert_type(w << 16, f32).astype(bf16)
                            hi = jax.lax.bitcast_convert_type(
                                w & jnp.uint32(0xFFFF0000), f32
                            ).astype(bf16)
                            lo_ref[pl.ds(s0, 16), pl.ds(kk, block)] = lo
                            hi_ref[pl.ds(s0, 16), pl.ds(kk, block)] = hi
                            los.append(lo)
                        return los[0] if len(los) == 1 else jnp.concatenate(los, axis=0)

                    y_stage_refs = (
                        (
                            S["acc"].at[pl.ds(0, nrows), pl.ds(0, half)],
                            S["acc"].at[pl.ds(nrows, nrows), pl.ds(0, half)],
                        )
                        if (
                            nrows in (16, 32)
                            and not lhs_3d
                            and S["acc"].shape[0] >= 2 * nrows
                            and S["acc"].shape[1] >= half
                        )
                        else None
                    )
                    amax = _fp4_qblock_ffn_staged(
                        stage_arg,
                        W13.at[slot],
                        S["w13s"].at[slot],
                        W2.at[slot],
                        S["w2s"].at[slot],
                        nrows,
                        He,
                        Il,
                        c.qblock,
                        compute_amax=bool(c.y_quant),
                        gather_x_fn=gather_x_fn,
                        y_stage_refs=y_stage_refs,
                    )
                else:
                    u_step = min(half, 512)

                    def gather_step(t, carry_):
                        s0 = pl.multiple_of(t * 16, 16)
                        rs16 = [_pair_r(pair_fn(s0 + j)) for j in range(16)]
                        for c0 in range(0, half, u_step):
                            w = jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(c0, u_step)]
                                    for r in rs16
                                ],
                                axis=0,
                            )
                            lo_ref[pl.ds(s0, 16), pl.ds(c0, u_step)] = (
                                jax.lax.bitcast_convert_type(w << 16, f32).astype(bf16)
                            )
                            hi_ref[pl.ds(s0, 16), pl.ds(c0, u_step)] = (
                                jax.lax.bitcast_convert_type(
                                    w & jnp.uint32(0xFFFF0000), f32
                                ).astype(bf16)
                            )
                        return carry_

                    jax.lax.fori_loop(0, nrows // 16, gather_step, 0)
                    amax = _fp4_qblock_ffn_staged(
                        stage_arg,
                        W13.at[slot],
                        S["w13s"].at[slot],
                        W2.at[slot],
                        S["w2s"].at[slot],
                        nrows,
                        He,
                        Il,
                        c.qblock,
                        compute_amax=bool(c.y_quant),
                        g_tmp_ref=g_tmp_ref,
                    )

                def pack_scatter_strip16(s0, amax16):
                    if vy >= 1:
                        if lhs_3d and not stream_gather:
                            # Dynamic s0 from fori_loop on (16, 128)(2, 1)-tiled bf16
                            # S["acc"].bitcast(bf16) requires 16-row aligned loads.
                            yp16 = _pack_y_staged(pack_ref, s0, 16, He, c, amax=amax16)
                            for j in range(16):
                                r, kk = _pair_rk(pair_fn(s0 + j))
                                S["ysend"].at[r][pl.ds(kk, 1), :] = yp16[j : j + 1]
                        else:
                            for s_off in (0, 8):
                                am8 = (
                                    amax16[s_off : s_off + 8]
                                    if amax16 is not None
                                    else None
                                )
                                yp8 = _pack_y_staged(
                                    pack_ref, s0 + s_off, 8, He, c, amax=am8
                                )
                                for j in range(8):
                                    r, kk = _pair_rk(pair_fn(s0 + s_off + j))
                                    S["ysend"].at[r][pl.ds(kk, 1), :] = yp8[j : j + 1]
                    else:
                        yp16 = _pack_y_staged(pack_ref, s0, 16, He, c, amax=amax16)
                        pl.when(s0 < n_valid)(
                            lambda: yemit(
                                yp16, first + s0, jnp.clip(n_valid - s0, 0, 16)
                            )
                        )

                if stream_gather:
                    if on_weights_done is not None:
                        on_weights_done()
                    for s0 in range(0, nrows, 16):
                        am16 = amax[s0 : s0 + 16] if amax is not None else None
                        pack_scatter_strip16(s0, am16)
                else:
                    if on_weights_done is not None:
                        on_weights_done()
                    if amax is not None:
                        amax_ref[...] = amax

                    def pack_step(t, carry_):
                        s0 = pl.multiple_of(t * 16, 16)
                        am16 = (
                            amax_ref[pl.ds(s0, 16), pl.ds(0, LANE)]
                            if amax is not None
                            else None
                        )
                        pack_scatter_strip16(s0, am16)
                        return carry_

                    jax.lax.fori_loop(0, nrows // 16, pack_step, 0)
                return

            pairs = [pair_fn(j) for j in range(nrows)]
            rk = [_pair_rk(p) for p in pairs]
            if not c.ex_nocomp and nrows in (4, 8) and (He // 2) % c.qblock == 0:

                def gather_compact(kk, block):
                    w = jnp.concatenate(
                        [S["xfull"][pl.ds(r, 1), pl.ds(kk, block)] for r, _ in rk],
                        axis=0,
                    )
                    lo = jax.lax.bitcast_convert_type(w << 16, f32).astype(bf16)
                    hi = jax.lax.bitcast_convert_type(
                        w & jnp.uint32(0xFFFF0000), f32
                    ).astype(bf16)
                    return lo, hi

                if blockdiag and nrows == 8:
                    y_tiles, y_amax = _fp4_qblock_ffn(
                        None,
                        W13.at[slot],
                        S["w13s"].at[slot],
                        W2.at[slot],
                        S["w2s"].at[slot],
                        He,
                        Il,
                        c.qblock,
                        gather_x_fn=gather_compact,
                        return_tiles=True,
                        compute_amax=bool(c.y_quant),
                    )
                    if on_weights_done is not None:
                        on_weights_done()
                    yp = _pack_y_tiles(y_tiles, y_amax, c)
                    if vy >= 1:
                        for j, (r, choice) in enumerate(rk):
                            S["ysend"].at[r][pl.ds(choice, 1), :] = yp[j : j + 1]
                    else:
                        yemit(yp, first, n_valid)
                    return
                y = _fp4_qblock_ffn(
                    None,
                    W13.at[slot],
                    S["w13s"].at[slot],
                    W2.at[slot],
                    S["w2s"].at[slot],
                    He,
                    Il,
                    c.qblock,
                    gather_x_fn=gather_compact,
                )
            else:
                xs = jnp.concatenate(
                    [S["xfull"][pl.ds(r, 1), :] for r, _ in rk], axis=0
                )
                ffn = _nocomp_ffn if c.ex_nocomp else _fp4_qblock_ffn
                y = ffn(
                    _unpack_bf16x2(xs).astype(bf16),
                    W13.at[slot],
                    S["w13s"].at[slot],
                    W2.at[slot],
                    S["w2s"].at[slot],
                    He,
                    Il,
                    c.qblock,
                )
            if on_weights_done is not None:
                on_weights_done()
            # full arms quantize bf16 y, as their VMEM-staged path did
            yp = _pack_y(y if blockdiag else y.astype(bf16), c)
            if vy >= 1:
                for j, (r, choice) in enumerate(rk):
                    S["ysend"].at[r][pl.ds(choice, 1), :] = yp[j : j + 1]
            else:
                yemit(yp, first, n_valid)
            return
        can_fp8_x = bool(
            prequant_x and not blockdiag and nrows >= 32 and nrows % 32 == 0
        )
        can_stage_ex = bool(
            c.ex_w2_stage
            and not blockdiag
            and nrows >= 16
            and nrows % 16 == 0
            and nrows <= R
            and He + Il <= H
            and 2 * Il <= S["acc"].shape[1]
        )
        if can_stage_ex:
            half_ex = He // 2
            if lhs_3d:
                acc_bf16 = S["acc"].bitcast(bf16)
                lo_ex = acc_bf16.at[pl.ds(0, nrows), pl.ds(0, half_ex)]
                hi_ex = acc_bf16.at[pl.ds(64, nrows), pl.ds(0, half_ex)]
                h_ex = acc_bf16.at[pl.ds(128, nrows), pl.ds(0, Il)]
                gu_stage = S["acc"].at[pl.ds(128, nrows), pl.ds(0, 2 * Il)]
            else:
                lo_ex = hi_ex = h_ex = None
                gu_stage = S["acc"].at[pl.ds(0, nrows), pl.ds(0, 2 * Il)]
            pq_chunks = []
            for s0 in range(0, nrows, 16):
                ps16 = [pair_fn(s0 + j) for j in range(16)]
                gx16 = gather_x(ps16)
                if lhs_3d:
                    lo_ex[pl.ds(s0, 16), :] = gx16[:, :half_ex]
                    hi_ex[pl.ds(s0, 16), :] = gx16[:, half_ex:]
                else:
                    S["lhs"][pl.ds(s0, 16), pl.ds(0, He)] = gx16
                if prequant_x:
                    pq_chunks.append(pq_sc_of(ps16))
            pq_sc = jnp.concatenate(pq_chunks, axis=0) if prequant_x else None
            w13_prequant_sc = pq_sc if can_fp8_x else None
            w13_post_sc = pq_sc if (prequant_x and not can_fp8_x) else None

            def x_stage_chunk_fn(c_w, cw_w, out_fp8):
                k0 = c_w * FP4_PACK
                kw = cw_w * FP4_PACK
                if lhs_3d:
                    if k0 < half_ex:
                        w_x = lo_ex[pl.ds(0, nrows), pl.ds(k0, kw)]
                    else:
                        w_x = hi_ex[pl.ds(0, nrows), pl.ds(k0 - half_ex, kw)]
                else:
                    w_x = S["lhs"][pl.ds(0, nrows), pl.ds(k0, kw)]
                return w_x.astype(jnp.float8_e4m3fn) if out_fp8 else w_x

            if kind == "fp4":
                _fp4_dot(
                    None,
                    W13.at[slot],
                    S["w13s"].at[slot],
                    He,
                    2 * Il,
                    cw13_fp4,
                    fast_bf16=c.ex_opt,
                    qblock=c.qblock,
                    via_fp8=c.ex_via_fp8,
                    n_tile=c.bd_n_tile,
                    lhs_chunk_fn=x_stage_chunk_fn,
                    prequant_sc=w13_prequant_sc,
                    out_stage_ref=gu_stage,
                    post_scale=w13_post_sc,
                    nrows=nrows,
                )
            else:
                _fp8_dot(
                    None,
                    W13.at[slot],
                    functools.partial(s13_fp8_slice, slot)
                    if roll_fp8_n
                    else s13_fp8_row(slot),
                    He,
                    2 * Il,
                    c.fp4_chunk_words,
                    fp8_lhs=False,
                    lhs_chunk_fn=x_stage_chunk_fn,
                    prequant_sc=w13_prequant_sc,
                    out_stage_ref=gu_stage,
                    post_scale=w13_post_sc,
                    nrows=nrows,
                    roll_n_loop=roll_fp8_n,
                )
            quant_h = bool(
                c.ex_lhs_fp8 >= 2
                and (kind != "fp4")
                and Il == 512
                and nrows >= 32
                and nrows % 32 == 0
            )
            if quant_h:
                gt0 = gu_stage[:, pl.ds(0, 256)]
                up0 = gu_stage[:, pl.ds(Il, 256)]
                h0 = gt0 * jax.nn.sigmoid(gt0) * up0
                m0 = jnp.maximum(jnp.abs(h0[:, :128]), jnp.abs(h0[:, 128:]))
                gu_stage[:, pl.ds(0, 256)] = h0
                gt1 = gu_stage[:, pl.ds(256, 256)]
                up1 = gu_stage[:, pl.ds(Il + 256, 256)]
                h1 = gt1 * jax.nn.sigmoid(gt1) * up1
                m1 = jnp.maximum(jnp.abs(h1[:, :128]), jnp.abs(h1[:, 128:]))
                amax = jnp.max(jnp.maximum(m0, m1), axis=1, keepdims=True)
                h_pq_sc = jnp.where(
                    amax == 0,
                    jnp.zeros_like(amax),
                    amax * jnp.float32(1.0 / 448.0),
                )
                inv_h = jnp.where(
                    amax == 0,
                    jnp.zeros_like(amax),
                    jnp.float32(448.0) / jnp.maximum(amax, jnp.float32(1e-30)),
                )
                h1_q = (h1 * inv_h).astype(bf16)
                h0_r = gu_stage[:, pl.ds(0, 256)]
                h0_q = (h0_r * inv_h).astype(bf16)
                if lhs_3d:
                    h_ex[:, pl.ds(256, 256)] = h1_q
                    h_ex[:, pl.ds(0, 256)] = h0_q
                else:
                    S["lhs"][pl.ds(0, nrows), pl.ds(He + 256, 256)] = h1_q
                    S["lhs"][pl.ds(0, nrows), pl.ds(He, 256)] = h0_q
            else:
                for c_h in range(0, Il, 256):
                    th = min(256, Il - c_h)
                    gt = gu_stage[:, pl.ds(c_h, th)]
                    up_ = gu_stage[:, pl.ds(Il + c_h, th)]
                    hb = (gt * jax.nn.sigmoid(gt) * up_).astype(bf16)
                    if lhs_3d:
                        h_ex[:, pl.ds(c_h, th)] = hb
                    else:
                        S["lhs"][pl.ds(0, nrows), pl.ds(He + c_h, th)] = hb
                h_pq_sc = None
            wait_w2_if_needed(slot, wait_w2)

            def h_chunk_fn(c_w, cw_w, out_fp8):
                if lhs_3d:
                    w_h = h_ex[:, pl.ds(c_w * FP4_PACK, cw_w * FP4_PACK)]
                else:
                    w_h = S["lhs"][
                        pl.ds(0, nrows),
                        pl.ds(He + c_w * FP4_PACK, cw_w * FP4_PACK),
                    ]
                return w_h.astype(jnp.float8_e4m3fn) if out_fp8 else w_h

            y_stage = (
                (lo_ex, hi_ex) if lhs_3d else S["lhs"].at[pl.ds(0, nrows), pl.ds(0, He)]
            )
            if kind == "fp4":
                _fp4_dot(
                    None,
                    W2.at[slot],
                    S["w2s"].at[slot],
                    Il,
                    He,
                    cw2_fp4,
                    fast_bf16=c.ex_opt,
                    qblock=c.qblock,
                    via_fp8=c.ex_via_fp8,
                    n_tile=c.bd_n_tile,
                    lhs_chunk_fn=h_chunk_fn,
                    prequant_sc=h_pq_sc,
                    out_stage_ref=y_stage,
                    post_scale=(None),
                    nrows=nrows,
                )
            else:
                _fp8_dot(
                    None,
                    W2.at[slot],
                    functools.partial(s2_fp8_slice, slot)
                    if roll_fp8_n
                    else s2_fp8_row(slot),
                    Il,
                    He,
                    cw2_fp8,
                    fp8_lhs=False,
                    lhs_chunk_fn=h_chunk_fn,
                    prequant_sc=h_pq_sc,
                    out_stage_ref=y_stage,
                    nrows=nrows,
                    roll_n_loop=roll_fp8_n,
                )
            for s0 in range(0, nrows, 16):
                if lhs_3d:
                    yp = _pack_y_staged((lo_ex, hi_ex), s0, 16, He, c)
                else:
                    yp = _pack_y(S["lhs"][pl.ds(s0, 16), pl.ds(0, He)], c)
                if vy >= 1:
                    for j in range(16):
                        p = pair_fn(s0 + j)
                        r, k = divmod_nn(p, K) if use_divmod else (p // K, p % K)
                        S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]
                else:
                    pl.when(s0 < n_valid)(
                        lambda s0=s0, yp=yp: yemit(
                            yp, first + s0, jnp.clip(n_valid - s0, 0, 16)
                        )
                    )
            return

        pairs = [pair_fn(j) for j in range(nrows)]
        pq_sc = pq_sc_of(pairs) if prequant_x else None
        w13_prequant_sc = pq_sc if can_fp8_x else None
        w13_post_sc = pq_sc if (prequant_x and not can_fp8_x) else None
        xc_raw = gather_x(pairs)
        xc = xc_raw.astype(jnp.float8_e4m3fn) if can_fp8_x else xc_raw
        if blockdiag:
            gu = _fp4_blockdiag_dot(
                xc,
                W13.at[slot],
                S["w13s"].at[slot],
                He,
                2 * Il,
                bd_kc,
                kperm=False,
                qblock=c.qblock,
                fp8_lhs=False,
                n_tile=c.bd_n_tile,
                prequant_sc=w13_prequant_sc,
                nrows=nrows,
                post_scale=w13_post_sc,
            )
        elif kind == "fp4":
            gu = _fp4_dot(
                xc,
                W13.at[slot],
                S["w13s"].at[slot],
                He,
                2 * Il,
                cw13_fp4,
                fast_bf16=c.ex_opt,
                qblock=c.qblock,
                via_fp8=c.ex_via_fp8,
                n_tile=c.bd_n_tile,
                prequant_sc=w13_prequant_sc,
                post_scale=w13_post_sc,
                nrows=nrows,
            )
        else:
            gu = _fp8_dot(
                xc,
                W13.at[slot],
                s13_fp8_row(slot),
                He,
                2 * Il,
                c.fp4_chunk_words,
                fp8_lhs=False,
                prequant_sc=w13_prequant_sc,
                post_scale=w13_post_sc,
                nrows=nrows,
            )
        gate, up = gu[:, :Il], gu[:, Il:]
        h = (gate * jax.nn.sigmoid(gate) * up).astype(bf16)
        wait_w2_if_needed(slot, wait_w2)
        h_pq = bool(
            c.ex_lhs_fp8 >= 2
            and (kind != "fp4")
            and not blockdiag
            and nrows >= 32
            and nrows % 32 == 0
        )
        if blockdiag:
            y = _fp4_blockdiag_dot(
                h,
                W2.at[slot],
                S["w2s"].at[slot],
                Il,
                He,
                bd_kc,
                kperm=False,
                qblock=c.qblock,
                fp8_lhs=(h_pq),
                n_tile=c.bd_n_tile,
            )
        elif kind == "fp4":
            y = _fp4_dot(
                h,
                W2.at[slot],
                S["w2s"].at[slot],
                Il,
                He,
                cw2_fp4,
                fast_bf16=c.ex_opt,
                qblock=c.qblock,
                via_fp8=c.ex_via_fp8,
                n_tile=c.bd_n_tile,
            )
        else:
            y = _fp8_dot(
                h,
                W2.at[slot],
                s2_fp8_row(slot),
                Il,
                He,
                cw2_fp8,
                fp8_lhs=(h_pq),
            )
        ystore(_pack_y(y, c), pairs, first, n_valid)

    def pick_tree(arms, cnt):
        if len(arms) == 1:
            arms[0][1]()
            return
        mid = len(arms) // 2
        jax.lax.cond(
            cnt <= arms[mid - 1][0],
            lambda: pick_tree(arms[:mid], cnt),
            lambda: pick_tree(arms[mid:], cnt),
        )

    def _slot_mod(x):
        if nslot & (nslot - 1) == 0:
            return jnp.bitwise_and(x, nslot - 1)
        return x % nslot

    def _slot_inc(sl, step=1):
        if nslot & (nslot - 1) == 0:
            return jnp.bitwise_and(sl + step, nslot - 1)
        nxt_sl = sl + step
        return jnp.where(nxt_sl >= nslot, nxt_sl - nslot, nxt_sl)

    use_tail_p8 = bool(
        use_pair and kind == "fp4" and tail_p8_enabled(c) and use_uniform_issue
    )
    use_tail_p16 = bool(use_tail_p8 and tail_p16_enabled(c) and vy >= 1)
    y_progress_noop = bool(
        (not stream_pair_y or group_end_send_py)
        and (not (vy >= 1 and y_block and not use_pair_y) or group_end_send)
    )
    pipe_p4_base = bool(
        use_tail_p8
        and c.split_rows == 4
        and not c.ex_nocomp
        and c.qblock > 0
        and kind == "fp4"
        and vy >= 1
        and He == 4096
        and Il == 512
        and Il == 2 * c.qblock
        and He % (4 * c.qblock) == 0
        and y_progress_noop
        and S["acc"].shape[0] >= 16
        and S["acc"].shape[1] >= He // 4
    )
    pipe_p4_bpack = bool(pipe_p4_base and S["acc"].shape[0] >= 32)
    pipe_p8_bpack = bool(pipe_p4_base and S["acc"].shape[1] >= He // 2)
    pipe_p16_bpack = bool(
        use_tail_p16
        and R == 128
        and pipe_p8_bpack
        and not lhs_3d
        and S["acc"].shape[0] >= 64
        and S["acc"].shape[1] >= He // 2
    )

    def ebody(i, carry, part=None, slot=None):
        sl = _slot_mod(i) if slot is None else slot
        e_on_done = None
        if use_uniform_issue:
            with _scope("ex_wait"):
                wait_expert(sl, (0, 1, 2, 3))
            # Refill sl with expert i + nslot once W2 finishes reading sl.
            e_on_done = lambda: issue_one_direct(i + nslot, sl)
        else:
            start_expert(i, slot=sl)
            with _scope("ex_wait"):
                wait_expert(sl, (0, 1) if split_w else (0, 1, 2, 3))
        e = rget("uniq", i)
        off, cnt = rget("ex_off", i), rget("ex_cnt", i)

        def compact(nrows):
            # bucket rows past the expert's count repeat its last pair (same write)
            with _scope(f"ex_c{nrows}"):
                run_ffn_and_store(
                    nrows,
                    lambda j: perm_at(off + jnp.minimum(j, cnt - 1)),
                    sl,
                    e,
                    True,
                    off,
                    cnt,
                    on_weights_done=e_on_done,
                )

        def full_one(nrows):
            with _scope(f"ex_f{nrows}"):
                run_ffn_and_store(
                    nrows,
                    lambda j: perm_at(off + jnp.minimum(j, cnt - 1)),
                    sl,
                    e,
                    False,
                    off,
                    cnt,
                    on_weights_done=e_on_done,
                )

        def full():
            can_bd = kind == "fp4"
            use_bd_chunk = c.ex_bd_all and can_bd
            # Avoid emitting a separate full-width arm that duplicates the
            # chunked fallback. Paired 16-row experts cover the common tail;
            # keep CH=32 on R >= 80 FP4 layers so 17..32-row experts finish in 1 chunk.
            compact_code = (
                c.bf16_collectives
                and (kind == "fp8" or (use_tail_p16 and R <= 64))
                and c.ex_w2_stage
                and 32 <= R <= 128
            )
            CH = 8 if use_bd_chunk else min(c.expert_chunk, R)
            if compact_code:
                CH = min(16, CH)

            def run_chunks():
                with _scope("ex_fch"):
                    n_ch = (cnt + CH - 1) // CH

                    def chunk(ch, carry_):
                        # Predicate replacement DMA flat on the final chunk so W2's tail
                        # and output pack/scatter overlap refill inside one basic block.
                        on_done_ch = (
                            (
                                lambda: issue_one_direct(
                                    i + nslot, sl, cond=(ch == n_ch - 1)
                                )
                            )
                            if use_uniform_issue and c.bf16_collectives
                            else None
                        )
                        run_ffn_and_store(
                            CH,
                            lambda j: perm_at(off + jnp.minimum(ch * CH + j, cnt - 1)),
                            sl,
                            e,
                            use_bd_chunk,
                            off + ch * CH,
                            jnp.minimum(CH, cnt - ch * CH),
                            wait_w2=(ch == 0),
                            on_weights_done=on_done_ch,
                            roll_fp8_n=(kind != "fp4"),
                        )
                        return carry_

                    jax.lax.fori_loop(0, n_ch, chunk, 0)
                    if not c.bf16_collectives and e_on_done is not None:
                        e_on_done()

            def bd_chunk_step(ch, carry_):
                run_ffn_and_store(
                    8,
                    lambda j: rget("perm", off + jnp.minimum(ch * 8 + j, cnt - 1)),
                    sl,
                    e,
                    True,
                    off + ch * 8,
                    jnp.minimum(8, cnt - ch * 8),
                    wait_w2=(ch == 0),
                )
                return carry_

            def run_bd_chunks():
                jax.lax.fori_loop(0, (cnt + 7) // 8, bd_chunk_step, 0)
                if e_on_done is not None:
                    e_on_done()

            with _scope("ex_full"):
                # qblock: streamed-Y plans bucket busy experts too (a pass
                # costs its rows, not CH)
                if (
                    c.ex_opt
                    and (vy >= 1 or (c.qblock and kind == "fp4"))
                    and not use_bd_chunk
                ):
                    lo_b = c.compact_rows if kind == "fp4" else 0
                    far = []
                    if lo_b < R:
                        raw_fb = (8, 16, 32) if c.ex_w2_stage else (16, 24)
                        # At R >= 128, ex_p16 already pairs >93% of 9..16-row
                        # experts; letting the rare odd 9..16 remainder fall
                        # through to ex_fch saves ~1.8k IMEM bundles inside the
                        # rolled layer loop to keep bs=32 inside the 64K I-cache.
                        if part == "tail16_rem" and R >= 128:
                            part_min_fb = 16
                        elif part in ("tail8", "tail16_rem"):
                            part_min_fb = 8
                        elif part == "many":
                            part_min_fb = split16
                        else:
                            part_min_fb = 0
                        min_fb = max(lo_b, part_min_fb)
                        max_fb = CH - 1 if CH < R and c.bf16_collectives else R
                        fb = tuple(b for b in raw_fb if min_fb < b <= max_fb)
                        for b in fb:
                            far.append((b, functools.partial(full_one, b)))
                        if fb and fb[-1] >= R:
                            far[-1] = (None, far[-1][1])
                        else:
                            far.append((None, run_chunks))
                    else:
                        far[-1] = (None, far[-1][1])
                    pick_tree(far, cnt)
                else:
                    run_chunks()

        if kind == "fp4" and c.compact_rows:
            buckets = compact_buckets(c)
            arms = [(b, functools.partial(compact, b)) for b in buckets]
            if buckets[-1] < R:
                arms.append((None, full))
            else:
                arms[-1] = (None, arms[-1][1])
            if part == "few" and use_pair:
                arms = [(None, functools.partial(compact, c.split_rows))]
            elif part == "mid8":
                arms = [(None, functools.partial(compact, split8))]
            elif part == "mid16":
                arms = [(None, functools.partial(full_one, split16))]
            elif part == "c8_only":
                arms = [(None, functools.partial(compact, 8))]
            elif part == "tail16_rem":
                arms = [(None, full)]
            elif part == "tail8":
                # Tail of an owner group with use_tail_p8: cnt <= 8 runs ex_c8 (covers
                # both an odd <=4 expert with no 5..8 partner and an odd 5..8 expert),
                # and cnt > 8 runs full. Eliminates the separate ex_c4 arm.
                arms = [a for a in arms if a[0] is None or a[0] >= 8]
                arms[0] = (arms[0][0], functools.partial(compact, 8))
            elif part is None and use_pair:
                # one compact bucket (the largest) before the busy path
                arms = [a for a in arms if a[0] is None or a[0] >= buckets[-1]]
                arms[0] = (arms[0][0], functools.partial(compact, buckets[-1]))
            elif part == "few":
                arms = [a for a in arms if a[0] is not None and a[0] <= c.split_rows]
                arms[-1] = (None, arms[-1][1])
            elif part == "many":
                hi_split = split16 or split8 or c.split_rows
                arms = [a for a in arms if a[0] is None or a[0] > hi_split]
            pick_tree(arms, cnt)
        else:
            full()
        return y_progress(i, 1, carry)

    def y_progress(i, n_new, carry):
        """Sends the y blocks whose experts all finished (through expert i + n_new - 1)."""
        if stream_pair_y and not group_end_send_py:

            def ready_py(nb):
                end = rget("blk_end", jnp.minimum(nb, 2))
                return (nb < 3) & (end <= i + n_new)

            def send_py(nb):
                c_o = jnp.bitwise_xor(chip_y, 3 - nb)
                _select(c_o, [0, 1, 2, 3], lambda co: yp_cps[co].start())
                return nb + 1

            return jax.lax.while_loop(ready_py, send_py, carry)
        if vy >= 1 and y_block and not use_pair_y and not group_end_send:

            def ready(nb):
                end = rget("blk_end", jnp.minimum(nb, c.tp - 2))
                return (nb < c.tp - 1) & (end <= i + n_new)

            def send_block(nb):
                owner = blk_owner(nb)
                if y_stripe_pipe:
                    pl.when(owner_live(owner))(lambda: y_send_all_stripes(owner))
                else:
                    pl.when(owner_live(owner))(y_block_cp(owner).start)
                return nb + 1

            return jax.lax.while_loop(ready, send_block, carry)
        return carry

    if use_pair and not (c.qblock and vy >= 1 and issue_pairs):
        raise ValueError(
            "MKConfig.ex_pair needs qblock fp4 experts, VMEM y and paired expert DMA issue "
            f"(qblock={c.qblock}, tiled_vmem_y={vy}, issue_pairs={issue_pairs})"
        )

    def pair_cap(part):
        if part == "tail16":
            return 16
        if part == "mid16":
            return split16
        if part == "mid8" or part == "tail8":
            return 8
        return c.split_rows if part == "few" else compact_buckets(c)[-1]

    def pair_body(i, carry, part, slot=None):
        """Experts i and i + 1 in one arm; paired DMA issue (experts i + pdepth and
        i + pdepth + 1) overwrites neither slot."""
        sl0 = _slot_mod(i) if slot is None else slot
        sl1 = _slot_inc(sl0, 1)
        if use_uniform_issue:
            with _scope("ex_wait"):
                wait_expert(sl0)
                wait_expert(sl1)
        else:
            start_expert(i, slot=sl0)
            with _scope("ex_wait"):
                wait_expert(sl0)
                wait_expert(sl1)

        def _issue_pair_end():
            if use_uniform_issue:
                # Both sl0 and sl1 are dead after B.w2; refill them in place so DMA
                # issue overlaps B.w2's tail and _pack_y_tiles + scatter.
                issue_two_direct(i + nslot, sl0, sl1)

        offs = [rget("ex_off", i + j) for j in range(2)]
        cnts = [rget("ex_cnt", i + j) for j in range(2)]
        slots = (sl0, sl1)

        def arm(nrows):
            with _scope(f"ex_p{nrows}"):
                if (
                    c.ex_nocomp
                    or nrows > 8
                    or not (c.qblock and kind == "fp4" and vy >= 1)
                ):
                    if (
                        not c.ex_nocomp
                        and nrows == 16
                        and c.qblock
                        and kind == "fp4"
                        and vy >= 1
                        and (He // 2) % c.qblock == 0
                        and He <= H
                    ):
                        half_p = He // 2
                        if lhs_3d:
                            acc_bf16 = S["acc"].bitcast(bf16)
                            lo_p = acc_bf16.at[pl.ds(0, 32), pl.ds(0, half_p)]
                            hi_p = acc_bf16.at[pl.ds(64, 32), pl.ds(0, half_p)]
                            pack_refs_p = [
                                (
                                    acc_bf16.at[pl.ds(16 * j, 16), pl.ds(0, half_p)],
                                    acc_bf16.at[
                                        pl.ds(64 + 16 * j, 16), pl.ds(0, half_p)
                                    ],
                                )
                                for j in range(2)
                            ]
                        else:
                            lo_p = S["lhs"].at[pl.ds(0, 32), pl.ds(0, half_p)]
                            hi_p = S["lhs"].at[pl.ds(0, 32), pl.ds(half_p, half_p)]
                            pack_refs_p = [S["lhs"], S["lhs"]]
                        hs_p = []
                        for j in range(2):
                            off_j, cnt_j = offs[j], cnts[j]
                            rs_j = [
                                (
                                    divmod_nn(
                                        perm_at(off_j + jnp.minimum(r, cnt_j - 1)), K
                                    )[0]
                                    if use_divmod
                                    else perm_at(off_j + jnp.minimum(r, cnt_j - 1)) // K
                                )
                                for r in range(16)
                            ]
                            if (
                                (use_tail_p16 or split16 == 16)
                                and He % (4 * c.qblock) == 0
                                and Il == 512
                            ):

                                def _gather_u32_16(u0, width, rs_=rs_j):
                                    return jnp.concatenate(
                                        [
                                            S["xfull"][pl.ds(r, 1), pl.ds(u0, width)]
                                            for r in rs_
                                        ],
                                        axis=0,
                                    )

                                hs_p.append(
                                    _fp4_qblock_w13_packed(
                                        _gather_u32_16,
                                        W13.at[slots[j]],
                                        S["w13s"].at[slots[j]],
                                        He,
                                        Il,
                                        c.qblock,
                                        16,
                                        split_gather=True,
                                    )
                                )
                                continue
                            r0_j = 16 * j

                            def gather_p16(kk, block, rs_j=rs_j, r0_j=r0_j):
                                if kk >= half_p:
                                    return None
                                w = jnp.concatenate(
                                    [
                                        S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                        for r in rs_j
                                    ],
                                    axis=0,
                                )
                                lo = jax.lax.bitcast_convert_type(w << 16, f32).astype(
                                    bf16
                                )
                                hi = jax.lax.bitcast_convert_type(
                                    w & jnp.uint32(0xFFFF0000), f32
                                ).astype(bf16)
                                lo_p[pl.ds(r0_j, 16), pl.ds(kk, block)] = lo
                                hi_p[pl.ds(r0_j, 16), pl.ds(kk, block)] = hi
                                return lo

                            hs_j = []
                            s13_j = S["w13s"].at[slots[j]]
                            for c0 in range(0, Il, c.qblock):
                                g_acc = u_acc = None
                                sg_blk = su_blk = None
                                for kk in range(0, He, c.qblock):
                                    xb = gather_p16(kk, c.qblock) if c0 == 0 else None
                                    if xb is None:
                                        xb = (
                                            lo_p[pl.ds(r0_j, 16), pl.ds(kk, c.qblock)]
                                            if kk < half_p
                                            else hi_p[
                                                pl.ds(r0_j, 16),
                                                pl.ds(kk - half_p, c.qblock),
                                            ]
                                        )
                                    wg = pltpu.bitcast(
                                        W13.at[slots[j]][
                                            pl.ds(kk // FP4_PACK, c.qblock // FP4_PACK),
                                            pl.ds(c0, c.qblock),
                                        ],
                                        jnp.float4_e2m1fn,
                                    ).astype(jnp.float8_e4m3fn)
                                    wu = pltpu.bitcast(
                                        W13.at[slots[j]][
                                            pl.ds(kk // FP4_PACK, c.qblock // FP4_PACK),
                                            pl.ds(Il + c0, c.qblock),
                                        ],
                                        jnp.float4_e2m1fn,
                                    ).astype(jnp.float8_e4m3fn)
                                    sg, sg_blk = _qblock_scale_row(
                                        s13_j, kk // c.qblock, c0, c.qblock, sg_blk
                                    )
                                    su, su_blk = _qblock_scale_row(
                                        s13_j, kk // c.qblock, Il + c0, c.qblock, su_blk
                                    )
                                    pg = (
                                        jnp.dot(
                                            xb,
                                            wg,
                                            preferred_element_type=jnp.float32,
                                        )
                                        * sg
                                    )
                                    pu = (
                                        jnp.dot(
                                            xb,
                                            wu,
                                            preferred_element_type=jnp.float32,
                                        )
                                        * su
                                    )
                                    g_acc = pg if g_acc is None else g_acc + pg
                                    u_acc = pu if u_acc is None else u_acc + pu
                                hs_j.append(
                                    (g_acc * jax.nn.sigmoid(g_acc) * u_acc).astype(bf16)
                                )
                            hs_p.append(hs_j)
                        tn_p = min(He, 512)
                        n_kb_p = Il // c.qblock
                        for j in range(2):
                            r0_j = 16 * j
                            amax_j = None
                            s2_j = S["w2s"].at[slots[j]]
                            for n0 in range(0, He, tn_p):
                                if n_kb_p == 2:
                                    s0_t, s1_t = _qblock_scale_pair(s2_j, n0, tn_p)
                                    acc_y = qblock_dot(
                                        hs_p[j][0],
                                        W2.at[slots[j]],
                                        s2_j,
                                        0,
                                        c.qblock,
                                        n0,
                                        tn_p,
                                        c.qblock,
                                        scale_override=s0_t,
                                    ) + qblock_dot(
                                        hs_p[j][1],
                                        W2.at[slots[j]],
                                        s2_j,
                                        c.qblock,
                                        c.qblock,
                                        n0,
                                        tn_p,
                                        c.qblock,
                                        scale_override=s1_t,
                                    )
                                else:
                                    acc_y = None
                                    for kb in range(n_kb_p):
                                        p_y = qblock_dot(
                                            hs_p[j][kb],
                                            W2.at[slots[j]],
                                            s2_j,
                                            kb * c.qblock,
                                            c.qblock,
                                            n0,
                                            tn_p,
                                            c.qblock,
                                        )
                                        acc_y = p_y if acc_y is None else acc_y + p_y
                                yb = acc_y.astype(bf16)
                                if n0 < half_p:
                                    lo_p[pl.ds(r0_j, 16), pl.ds(n0, tn_p)] = yb
                                else:
                                    hi_p[pl.ds(r0_j, 16), pl.ds(n0 - half_p, tn_p)] = yb
                                if c.y_quant:
                                    for k_c in range(0, tn_p, LANE):
                                        a_c = jnp.abs(yb[:, k_c : k_c + LANE]).astype(
                                            f32
                                        )
                                        amax_j = (
                                            a_c
                                            if amax_j is None
                                            else jnp.maximum(amax_j, a_c)
                                        )
                            if use_uniform_issue and (
                                c.rows == 128 or not split_rows8(c)
                            ):
                                # Retire each slot right after its last W2/scale read so
                                # expert A's replacement DMA overlaps A.pack + B.w2 and
                                # B's replacement DMA overlaps B.pack + scatter.
                                issue_one_direct(i + nslot + j, slots[j])
                            elif j == 1:
                                _issue_pair_end()
                            yp_j = _pack_y_staged(
                                pack_refs_p[j],
                                0 if lhs_3d else r0_j,
                                16,
                                He,
                                c,
                                amax=amax_j,
                            )
                            off_j, cnt_j = offs[j], cnts[j]
                            for r_i in range(16):
                                p = perm_at(off_j + jnp.minimum(r_i, cnt_j - 1))
                                r, kk = (
                                    divmod_nn(p, K) if use_divmod else (p // K, p % K)
                                )
                                S["ysend"].at[r][pl.ds(kk, 1), :] = yp_j[r_i : r_i + 1]
                        return
                    for j in range(2):
                        run_ffn_and_store(
                            nrows,
                            lambda r, off=offs[j], cnt=cnts[j]: perm_at(
                                off + jnp.minimum(r, cnt - 1)
                            ),
                            slots[j],
                            None,
                            nrows <= 8,
                            offs[j],
                            cnts[j],
                            wait_w2=False,
                        )
                    _issue_pair_end()
                    return
                # Interleaved A.w13 -> B.w13 -> A.w2+pack -> B.w2+pack:
                # for nrows <= 8 and Il == 512, stream K-outer 512-col gate/up dots
                # directly from packed u32 xfull strips (zero [nrows, He] live tensor,
                # half the MXU LHS preps) and defer (r, k) decode to scatter.
                half_w = He // 2
                u_step_p = min(half_w, 512)
                use_w13_packed = nrows <= 8 and He % (4 * c.qblock) == 0 and Il == 512
                hs_pair = []
                for j in range(2):
                    off_j, cnt_j = offs[j], cnts[j]
                    rs_j = [
                        (
                            divmod_nn(perm_at(off_j + jnp.minimum(r, cnt_j - 1)), K)[0]
                            if use_divmod
                            else perm_at(off_j + jnp.minimum(r, cnt_j - 1)) // K
                        )
                        for r in range(nrows)
                    ]
                    if use_w13_packed:

                        def _gather_u32(u0, width, rs_=rs_j):
                            return jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(u0, width)]
                                    for r in rs_
                                ],
                                axis=0,
                            )

                        hs_pair.append(
                            _fp4_qblock_w13_packed(
                                _gather_u32,
                                W13.at[slots[j]],
                                S["w13s"].at[slots[j]],
                                He,
                                Il,
                                c.qblock,
                                nrows,
                                fuse_gu=(nrows == 8),
                                split_gather=(nrows >= 8),
                            )
                        )
                    else:
                        lo_parts = []
                        hi_parts = []
                        for c0 in range(0, half_w, u_step_p):
                            w_c = jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(c0, u_step_p)]
                                    for r in rs_j
                                ],
                                axis=0,
                            )
                            lo_parts.append(
                                jax.lax.bitcast_convert_type(w_c << 16, f32).astype(
                                    bf16
                                )
                            )
                            hi_parts.append(
                                jax.lax.bitcast_convert_type(
                                    w_c & jnp.uint32(0xFFFF0000), f32
                                ).astype(bf16)
                            )
                        x_j = jnp.concatenate(lo_parts + hi_parts, axis=1)
                        hs_pair.append(
                            _fp4_qblock_w13(
                                x_j,
                                W13.at[slots[j]],
                                S["w13s"].at[slots[j]],
                                He,
                                Il,
                                c.qblock,
                            )
                        )
                use_w2_8row = (
                    nrows == 4 and use_w13_packed and He == 4096 and Il == 2 * c.qblock
                )
                for j in range(2):
                    if use_w2_8row:
                        y01_j, y23_j, amax_j = _fp4_qblock_w2_tiles_8row(
                            hs_pair[j],
                            W2.at[slots[j]],
                            S["w2s"].at[slots[j]],
                            He,
                            Il,
                            c.qblock,
                            compute_amax=bool(c.y_quant),
                        )
                    else:
                        y_tiles, amax_j = _fp4_qblock_w2_tiles(
                            hs_pair[j],
                            W2.at[slots[j]],
                            S["w2s"].at[slots[j]],
                            He,
                            Il,
                            c.qblock,
                            compute_amax=bool(c.y_quant),
                        )
                    if (
                        use_uniform_issue
                        and (c.rows == 128 or not split_rows8(c))
                        and use_w13_packed
                    ):
                        # Retire each slot immediately after its last W2/scale read:
                        # slots[0] != slots[1] and both semaphores were consumed at
                        # pair entry, so expert A's replacement DMA overlaps B.w2
                        # and A's output pack/scatter with zero extra VMEM or IMEM.
                        issue_one_direct(i + nslot + j, slots[j])
                    elif j == 1:
                        _issue_pair_end()
                    yp_j = (
                        _pack_y_tiles_8row(y01_j, y23_j, He, amax_j, c)
                        if use_w2_8row
                        else _pack_y_tiles(y_tiles, amax_j, c)
                    )
                    off_j, cnt_j = offs[j], cnts[j]
                    for r_i in range(nrows):
                        p = perm_at(off_j + jnp.minimum(r_i, cnt_j - 1))
                        r, kk = divmod_nn(p, K) if use_divmod else (p // K, p % K)
                        S["ysend"].at[r][pl.ds(kk, 1), :] = yp_j[r_i : r_i + 1]

        arm(pair_cap(part))
        if c.ex_pair_odd and not use_uniform_issue:
            # an odd pair's even partner issues after the arm: its DMA pair reuses slot i
            pl.when(jnp.bitwise_and(i, 1) == 1)(
                lambda: issue_pair_direct(i + 1, slot=sl1)
            )
        return y_progress(i, 2, carry)

    def _run_ebody_range(lo, hi, carry, part):
        if nslot & (nslot - 1) == 0:
            return jax.lax.fori_loop(lo, hi, functools.partial(ebody, part=part), carry)

        def step(i, st):
            cr, sl = st
            cr = ebody(i, cr, part=part, slot=sl)
            return cr, _slot_inc(sl, 1)

        return jax.lax.fori_loop(lo, hi, step, (carry, _slot_mod(lo)))[0]

    def expert_run(lo, hi, carry, part=None):
        if not use_pair or part == "many":
            return _run_ebody_range(lo, hi, carry, part)
        if part in ("few", "mid8", "mid16"):
            return static_pairs(lo, hi, carry, part)
        # unsplit loop: pair two adjacent experts when both fit the compact bucket
        cap = pair_cap(part)

        def body(st):
            i, cr, sl = st
            two = (
                (i + 1 < hi)
                if use_uniform_issue
                else ((jnp.bitwise_and(i, 1) == 0) & (i + 1 < hi))
            )
            nxt_cnt = rget("ex_cnt", jnp.minimum(i + 1, hi - 1))
            two = two & (jnp.maximum(rget("ex_cnt", i), nxt_cnt) <= cap)
            cr = jax.lax.cond(
                two,
                lambda: pair_body(i, cr, part, slot=sl),
                lambda: ebody(i, cr, part=part, slot=sl),
            )
            step = jnp.int32(1) + two.astype(jnp.int32)
            return i + step, cr, _slot_inc(sl, step)

        return jax.lax.while_loop(
            lambda st: st[0] < hi, body, (lo, carry, _slot_mod(lo))
        )[1]

    def static_pairs(lo, hi, carry, part):
        """Experts [lo, hi) of one compact bucket: with uniform issue pairs start at lo
        directly; else an odd lo runs alone first, then pairs, then a last odd expert."""
        p0 = lo
        if not (c.ex_pair_odd or use_uniform_issue):
            head = jnp.bitwise_and(lo, 1)
            p0 = jnp.minimum(lo + head, hi)
            carry = _run_ebody_range(lo, p0, carry, part)
        n_p = jax.lax.shift_right_logical(hi - p0, 1)
        if nslot & (nslot - 1) == 0:
            carry = jax.lax.fori_loop(
                0, n_p, lambda t, cr: pair_body(p0 + 2 * t, cr, part), carry
            )
            return _run_ebody_range(p0 + 2 * n_p, hi, carry, part)

        def pstep(t, st):
            cr, sl = st
            cr = pair_body(p0 + 2 * t, cr, part, slot=sl)
            return cr, _slot_inc(sl, 2)

        carry, sl_end = jax.lax.fori_loop(0, n_p, pstep, (carry, _slot_mod(p0)))
        tail_lo = p0 + 2 * n_p
        return jax.lax.fori_loop(
            tail_lo,
            hi,
            lambda i, st: (ebody(i, st[0], part=part, slot=st[1]), _slot_inc(st[1], 1)),
            (carry, sl_end),
        )[0]

    def _scatter_p8(yp, off_j, cnt_j):
        for r_i in range(8):
            p = perm_at(off_j + jnp.minimum(r_i, cnt_j - 1))
            r, kk = divmod_nn(p, K) if use_divmod else (p // K, p % K)
            S["ysend"].at[r][pl.ds(kk, 1), :] = yp[r_i : r_i + 1]

    def _run_pipelined_p8(lo, hi, sl0):
        """Isolated software-pipelined ``ex_p8`` prefix consuming all consecutive ``<=8`` pairs.

        Guarded by ``can_start_p8`` so at least one pair runs whenever entered; zeros
        ``b8_refs`` in ``S["acc"][0:16, :He//2]`` once on entry and drains ``last_B``
        immediately on exit before any ``ex_p16``/``ex_c8``/``ex_f16`` arm touches ``S["acc"]``.
        Because ``route_tiled`` sub-sorts ``<=8`` before ``>8`` when ``tail_p8_enabled``,
        no ``<=8`` pair can remain after exit.
        """
        q_w = He // 4
        n_max = jnp.maximum(hi - 1, 0)
        b8_refs = [
            S["acc"].at[pl.ds(0, 8), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(0, 8), pl.ds(q_w, q_w)],
            S["acc"].at[pl.ds(8, 8), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(8, 8), pl.ds(q_w, q_w)],
        ]
        for q in range(4):
            for c0 in range(0, q_w, 512):
                b8_refs[q][:, pl.ds(c0, 512)] = jnp.zeros((8, 512), f32)
        init_off = rget("ex_off", jnp.minimum(lo, n_max))
        init_cnt = jnp.int32(1)
        init_amax = jnp.zeros((8, LANE), f32) if c.y_quant else jnp.int32(0)

        def _w13_8(slot_j, off_j, cnt_j):
            rs_j = [
                (
                    divmod_nn(perm_at(off_j + jnp.minimum(r, cnt_j - 1)), K)[0]
                    if use_divmod
                    else perm_at(off_j + jnp.minimum(r, cnt_j - 1)) // K
                )
                for r in range(8)
            ]

            def _gather_u32(u0, width, rs_=rs_j):
                return jnp.concatenate(
                    [S["xfull"][pl.ds(r, 1), pl.ds(u0, width)] for r in rs_],
                    axis=0,
                )

            return _fp4_qblock_w13_packed(
                _gather_u32,
                W13.at[slot_j],
                S["w13s"].at[slot_j],
                He,
                Il,
                c.qblock,
                8,
                fuse_gu=True,
                split_gather=True,
            )

        def _p8_cond(st):
            i, _, _, _, _ = st
            has_nxt = i + 1 < hi
            nxt_i = jnp.minimum(i + 1, n_max)
            return has_nxt & (
                jnp.maximum(
                    rget("ex_cnt", jnp.minimum(i, n_max)), rget("ex_cnt", nxt_i)
                )
                <= 8
            )

        def _p8_step(st):
            i, sl_a, prev_off, prev_cnt, prev_amax = st
            sl_b = _slot_inc(sl_a, 1)
            with _scope("ex_wait"):
                wait_expert(sl_a)
                wait_expert(sl_b)
            off_a, cnt_a = rget("ex_off", i), rget("ex_cnt", i)
            off_b, cnt_b = rget("ex_off", i + 1), rget("ex_cnt", i + 1)
            with _scope("ex_p8"):
                yp_prev = _pack_y_staged_f32_pair(b8_refs, He, prev_amax, c)
                _scatter_p8(yp_prev, prev_off, prev_cnt)
                hs_a = _w13_8(sl_a, off_a, cnt_a)
                hs_b = _w13_8(sl_b, off_b, cnt_b)
                y_tiles_a, amax_a = _fp4_qblock_w2_tiles(
                    hs_a,
                    W2.at[sl_a],
                    S["w2s"].at[sl_a],
                    He,
                    Il,
                    c.qblock,
                    compute_amax=bool(c.y_quant),
                )
                issue_one_direct(i + nslot, sl_a)
                yp_a = _pack_y_tiles(y_tiles_a, amax_a, c)
                _scatter_p8(yp_a, off_a, cnt_a)
                amax_b = _fp4_qblock_w2_stage_f32_8row(
                    hs_b,
                    W2.at[sl_b],
                    S["w2s"].at[sl_b],
                    b8_refs,
                    He,
                    Il,
                    c.qblock,
                    compute_amax=bool(c.y_quant),
                )
                issue_one_direct(i + nslot + 1, sl_b)
            next_amax = amax_b if c.y_quant else jnp.int32(0)
            return i + 2, _slot_inc(sl_a, 2), off_b, cnt_b, next_amax

        i_end, sl_end, last_off, last_cnt, last_amax = jax.lax.while_loop(
            _p8_cond, _p8_step, (lo, sl0, init_off, init_cnt, init_amax)
        )
        with _scope("ex_p8"):
            yp_last = _pack_y_staged_f32_pair(b8_refs, He, last_amax, c)
            _scatter_p8(yp_last, last_off, last_cnt)
        return i_end, sl_end

    def _pack_and_scatter_p16(refs16, off_j, cnt_j, amax_j):
        """Pack and scatter 16 exact-f32 staged rows in two spill-free 8-row halves."""
        for h_off in (0, 8):
            h_refs = [ref.at[pl.ds(h_off, 8), :] for ref in refs16]
            am_h = amax_j[h_off : h_off + 8] if c.y_quant else None
            yp8 = _pack_y_staged_f32_pair(h_refs, He, am_h, c)
            for r_i in range(8):
                p = perm_at(off_j + jnp.minimum(h_off + r_i, cnt_j - 1))
                r, kk = divmod_nn(p, K) if use_divmod else (p // K, p % K)
                S["ysend"].at[r][pl.ds(kk, 1), :] = yp8[r_i : r_i + 1]

    def _run_pipelined_p16(lo, hi, sl0):
        """Isolated software-pipelined ``ex_p16`` loop consuming consecutive ``<=16`` pairs.

        Stages expert A's four ``[16, 1024]`` f32 W2 quarters in ``S["acc"][0:32, :He//2]``
        (retiring ``sl_a`` immediately and overlapping A's 8-row pack+scatter with B.w2)
        and expert B's four quarters in ``S["acc"][32:64, :He//2]`` (retiring ``sl_b``
        immediately and overlapping B's pack+scatter with the next pair's A.w13).
        Guarded by ``can_start_p16`` so >=1 pair runs; drains ``last_B`` before exit.
        """
        q_w = He // 4
        n_max = jnp.maximum(hi - 1, 0)
        a16_refs = [
            S["acc"].at[pl.ds(0, 16), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(0, 16), pl.ds(q_w, q_w)],
            S["acc"].at[pl.ds(16, 16), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(16, 16), pl.ds(q_w, q_w)],
        ]
        b16_refs = [
            S["acc"].at[pl.ds(32, 16), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(32, 16), pl.ds(q_w, q_w)],
            S["acc"].at[pl.ds(48, 16), pl.ds(0, q_w)],
            S["acc"].at[pl.ds(48, 16), pl.ds(q_w, q_w)],
        ]
        for q in range(4):
            for c0 in range(0, q_w, 512):
                b16_refs[q][:, pl.ds(c0, 512)] = jnp.zeros((16, 512), f32)
        init_off = rget("ex_off", jnp.minimum(lo, n_max))
        init_cnt = jnp.int32(1)
        init_amax = jnp.zeros((16, LANE), f32) if c.y_quant else jnp.int32(0)

        def _w13_16(slot_j, off_j, cnt_j):
            rs_j = [
                (
                    divmod_nn(perm_at(off_j + jnp.minimum(r, cnt_j - 1)), K)[0]
                    if use_divmod
                    else perm_at(off_j + jnp.minimum(r, cnt_j - 1)) // K
                )
                for r in range(16)
            ]

            def _gather_u32(u0, width, rs_=rs_j):
                return jnp.concatenate(
                    [S["xfull"][pl.ds(r, 1), pl.ds(u0, width)] for r in rs_],
                    axis=0,
                )

            return _fp4_qblock_w13_packed(
                _gather_u32,
                W13.at[slot_j],
                S["w13s"].at[slot_j],
                He,
                Il,
                c.qblock,
                16,
                split_gather=True,
            )

        def _p16_cond(st):
            i, _, _, _, _ = st
            has_nxt = i + 1 < hi
            nxt_i = jnp.minimum(i + 1, n_max)
            return has_nxt & (
                jnp.maximum(
                    rget("ex_cnt", jnp.minimum(i, n_max)), rget("ex_cnt", nxt_i)
                )
                <= 16
            )

        def _p16_step(st):
            i, sl_a, prev_off, prev_cnt, prev_amax = st
            sl_b = _slot_inc(sl_a, 1)
            with _scope("ex_wait"):
                wait_expert(sl_a)
                wait_expert(sl_b)
            off_a, cnt_a = rget("ex_off", i), rget("ex_cnt", i)
            off_b, cnt_b = rget("ex_off", i + 1), rget("ex_cnt", i + 1)
            with _scope("ex_p16"):
                _pack_and_scatter_p16(b16_refs, prev_off, prev_cnt, prev_amax)
                hs_a = _w13_16(sl_a, off_a, cnt_a)
                hs_b = _w13_16(sl_b, off_b, cnt_b)
                amax_a = _fp4_qblock_w2_stage_f32_8row(
                    hs_a,
                    W2.at[sl_a],
                    S["w2s"].at[sl_a],
                    a16_refs,
                    He,
                    Il,
                    c.qblock,
                    compute_amax=bool(c.y_quant),
                )
                issue_one_direct(i + nslot, sl_a)
                _pack_and_scatter_p16(a16_refs, off_a, cnt_a, amax_a)
                amax_b = _fp4_qblock_w2_stage_f32_8row(
                    hs_b,
                    W2.at[sl_b],
                    S["w2s"].at[sl_b],
                    b16_refs,
                    He,
                    Il,
                    c.qblock,
                    compute_amax=bool(c.y_quant),
                )
                issue_one_direct(i + nslot + 1, sl_b)
            next_amax = amax_b if c.y_quant else jnp.int32(0)
            return i + 2, _slot_inc(sl_a, 2), off_b, cnt_b, next_amax

        i_end, sl_end, last_off, last_cnt, last_amax = jax.lax.while_loop(
            _p16_cond, _p16_step, (lo, sl0, init_off, init_cnt, init_amax)
        )
        with _scope("ex_p16"):
            _pack_and_scatter_p16(b16_refs, last_off, last_cnt, last_amax)
        return i_end, sl_end

    def tail_p8_run(lo, hi, carry, sl0):
        """Run ``[lo, hi)`` (optional odd <=4 tail, then 5..8 experts, then >8 experts):
        pairs adjacent <=8-row experts in ``ex_p8`` (and 9..16-row experts in ``ex_p16``
        when ``use_tail_p16``). Never cross the owner boundary at ``hi``."""
        n_max = jnp.maximum(hi - 1, 0)
        if pipe_p8_bpack:
            can_start_p8 = (lo + 1 < hi) & (
                jnp.maximum(
                    rget("ex_cnt", jnp.minimum(lo, n_max)),
                    rget("ex_cnt", jnp.minimum(lo + 1, n_max)),
                )
                <= 8
            )
            lo, sl0 = jax.lax.cond(
                can_start_p8,
                lambda: _run_pipelined_p8(lo, hi, sl0),
                lambda: (lo, sl0),
            )
            if pipe_p16_bpack:
                cnt0 = rget("ex_cnt", jnp.minimum(lo, n_max))
                cnt1 = rget("ex_cnt", jnp.minimum(lo + 1, n_max))
                lone_16 = (lo + 2 >= hi) | (
                    rget("ex_cnt", jnp.minimum(lo + 2, n_max)) > 16
                )
                run_odd8_first = (
                    (lo < hi)
                    & (cnt0 <= 8)
                    & (~((lo + 1 < hi) & (cnt1 <= 16) & lone_16))
                )
                lo, carry, sl0 = jax.lax.cond(
                    run_odd8_first,
                    lambda: (
                        lo + 1,
                        ebody(lo, carry, part="c8_only", slot=sl0),
                        _slot_inc(sl0, 1),
                    ),
                    lambda: (lo, carry, sl0),
                )
                can_start_p16 = (lo + 1 < hi) & (
                    jnp.maximum(
                        rget("ex_cnt", jnp.minimum(lo, n_max)),
                        rget("ex_cnt", jnp.minimum(lo + 1, n_max)),
                    )
                    <= 16
                )
                lo, sl0 = jax.lax.cond(
                    can_start_p16,
                    lambda: _run_pipelined_p16(lo, hi, sl0),
                    lambda: (lo, sl0),
                )

                def body_rem16(i, st):
                    cr, sl = st
                    cr = ebody(i, cr, part="tail16_rem", slot=sl)
                    return cr, _slot_inc(sl, 1)

                return jax.lax.fori_loop(lo, hi, body_rem16, (carry, sl0))[0]
            if use_tail_p16:

                def body_post_p8(st):
                    i, cr, sl = st
                    has_nxt = i + 1 < hi
                    nxt_i = jnp.minimum(i + 1, n_max)
                    cnt0 = rget("ex_cnt", i)
                    cnt1 = rget("ex_cnt", nxt_i)
                    mx = jnp.maximum(cnt0, cnt1)
                    nxt2_i = jnp.minimum(i + 2, n_max)
                    lone_16 = (i + 2 >= hi) | (rget("ex_cnt", nxt2_i) > 16)
                    two16 = has_nxt & (mx <= 16) & ((cnt0 >= 9) | lone_16)
                    cr = jax.lax.cond(
                        two16,
                        lambda: pair_body(i, cr, "tail16", slot=sl),
                        lambda: ebody(i, cr, part="tail8", slot=sl),
                    )
                    step = jnp.int32(1) + two16.astype(jnp.int32)
                    return i + step, cr, _slot_inc(sl, step)

                return jax.lax.while_loop(
                    lambda st: st[0] < hi, body_post_p8, (lo, carry, sl0)
                )[1]

            def body_rem(i, st):
                cr, sl = st
                cr = ebody(i, cr, part="tail8", slot=sl)
                return cr, _slot_inc(sl, 1)

            return jax.lax.fori_loop(lo, hi, body_rem, (carry, sl0))[0]

        def body(st):
            i, cr, sl = st
            has_nxt = i + 1 < hi
            nxt_i = jnp.minimum(i + 1, n_max)
            cnt0 = rget("ex_cnt", i)
            cnt1 = rget("ex_cnt", nxt_i)
            mx = jnp.maximum(cnt0, cnt1)
            two8 = has_nxt & (mx <= 8)
            if use_tail_p16:
                nxt2_i = jnp.minimum(i + 2, n_max)
                lone_16 = (i + 2 >= hi) | (rget("ex_cnt", nxt2_i) > 16)
                two16 = (~two8) & has_nxt & (mx <= 16) & ((cnt0 >= 9) | lone_16)
                cr = jax.lax.cond(
                    two8,
                    lambda: pair_body(i, cr, "tail8", slot=sl),
                    lambda: jax.lax.cond(
                        two16,
                        lambda: pair_body(i, cr, "tail16", slot=sl),
                        lambda: ebody(i, cr, part="tail8", slot=sl),
                    ),
                )
                step = jnp.int32(1) + (two8 | two16).astype(jnp.int32)
            else:
                cr = jax.lax.cond(
                    two8,
                    lambda: pair_body(i, cr, "tail8", slot=sl),
                    lambda: ebody(i, cr, part="tail8", slot=sl),
                )
                step = jnp.int32(1) + two8.astype(jnp.int32)
            return i + step, cr, _slot_inc(sl, step)

        return jax.lax.while_loop(lambda st: st[0] < hi, body, (lo, carry, sl0))[1]

    def _scatter_p4(yp, off_j, cnt_j):
        for r_i in range(4):
            p = perm_at(off_j + jnp.minimum(r_i, cnt_j - 1))
            r, kk = divmod_nn(p, K) if use_divmod else (p // K, p % K)
            S["ysend"].at[r][pl.ds(kk, 1), :] = yp[r_i : r_i + 1]

    def _run_pipelined_p4(lo, n_p4):
        """Dual-staged sequential ``ex_p4`` loop with both waits at loop entry.

        Stages both ``A.w2`` and ``B.w2`` f32 outputs into disjoint ``S["acc"]`` slices
        (``[0:16]`` for ``A``, ``[16:32]`` for ``B``) sequentially (retiring ``sl0``
        immediately after ``A.w2`` and ``sl1`` immediately after ``B.w2``), and defers
        both ``pack + scatter`` stages into the next iteration's ``A.w13`` and ``B.w13``
        windows inside a single hot basic block (keeping both ``wait_expert`` calls
        together at loop entry so the compiler emits one 768-push chain and one MXU
        drain). At ``t == 0``, both sentinels write zeros to ``perm[ex_off[lo]]``, which
        ``A_0`` overwrites unconditionally at ``t == 1`` (or in the epilogue when ``n_p4 == 1``).
        """
        q_w = He // 4
        a_01 = S["acc"].at[pl.ds(0, 8), pl.ds(0, q_w)]
        a_23 = S["acc"].at[pl.ds(8, 8), pl.ds(0, q_w)]
        b_01 = S["acc"].at[pl.ds(16, 8), pl.ds(0, q_w)]
        b_23 = S["acc"].at[pl.ds(24, 8), pl.ds(0, q_w)]

        def _body():
            for c0 in range(0, q_w, 512):
                z = jnp.zeros((8, 512), f32)
                a_01[:, pl.ds(c0, 512)] = z
                a_23[:, pl.ds(c0, 512)] = z
                b_01[:, pl.ds(c0, 512)] = z
                b_23[:, pl.ds(c0, 512)] = z
            init_off = rget("ex_off", lo)
            init_cnt = jnp.int32(1)
            init_amax = jnp.zeros((4, LANE), f32) if c.y_quant else jnp.int32(0)
            init_sl = _slot_mod(lo)

            def _w13_4(slot_j, off_j, cnt_j):
                rs_j = [
                    (
                        divmod_nn(perm_at(off_j + jnp.minimum(r, cnt_j - 1)), K)[0]
                        if use_divmod
                        else perm_at(off_j + jnp.minimum(r, cnt_j - 1)) // K
                    )
                    for r in range(4)
                ]

                def _gather_u32(u0, width, rs_=rs_j):
                    return jnp.concatenate(
                        [S["xfull"][pl.ds(r, 1), pl.ds(u0, width)] for r in rs_],
                        axis=0,
                    )

                return _fp4_qblock_w13_packed(
                    _gather_u32,
                    W13.at[slot_j],
                    S["w13s"].at[slot_j],
                    He,
                    Il,
                    c.qblock,
                    4,
                )

            def p4_step(t, st):
                pa_off, pa_cnt, pa_amax, pb_off, pb_cnt, pb_amax, sl0 = st
                i = lo + 2 * t
                sl1 = _slot_inc(sl0, 1)
                with _scope("ex_wait"):
                    wait_expert(sl0)
                    wait_expert(sl1)
                off_a, cnt_a = rget("ex_off", i), rget("ex_cnt", i)
                off_b, cnt_b = rget("ex_off", i + 1), rget("ex_cnt", i + 1)
                with _scope("ex_p4"):
                    # 1. Overlap prev_A.pack+scatter with A.w13.
                    yp_pa = _pack_y_staged_f32(a_01, a_23, He, pa_amax, c)
                    _scatter_p4(yp_pa, pa_off, pa_cnt)
                    hs_a = _w13_4(sl0, off_a, cnt_a)
                    # 2. Overlap prev_B.pack+scatter with B.w13 (single BB).
                    yp_pb = _pack_y_staged_f32(b_01, b_23, He, pb_amax, c)
                    _scatter_p4(yp_pb, pb_off, pb_cnt)
                    hs_b = _w13_4(sl1, off_b, cnt_b)
                    # 3. Sequential A.w2 -> immediate sl0 retirement.
                    amax_a = _fp4_qblock_w2_stage_f32(
                        hs_a,
                        W2.at[sl0],
                        S["w2s"].at[sl0],
                        a_01,
                        a_23,
                        He,
                        Il,
                        c.qblock,
                        compute_amax=bool(c.y_quant),
                    )
                    issue_one_direct(i + nslot, sl0)
                    # 4. Sequential B.w2 -> immediate sl1 retirement.
                    amax_b = _fp4_qblock_w2_stage_f32(
                        hs_b,
                        W2.at[sl1],
                        S["w2s"].at[sl1],
                        b_01,
                        b_23,
                        He,
                        Il,
                        c.qblock,
                        compute_amax=bool(c.y_quant),
                    )
                    issue_one_direct(i + nslot + 1, sl1)
                next_amax_a = amax_a if c.y_quant else jnp.int32(0)
                next_amax_b = amax_b if c.y_quant else jnp.int32(0)
                return (
                    off_a,
                    cnt_a,
                    next_amax_a,
                    off_b,
                    cnt_b,
                    next_amax_b,
                    _slot_inc(sl0, 2),
                )

            la_off, la_cnt, la_amax, lb_off, lb_cnt, lb_amax, _ = jax.lax.fori_loop(
                0,
                n_p4,
                p4_step,
                (init_off, init_cnt, init_amax, init_off, init_cnt, init_amax, init_sl),
            )
            with _scope("ex_p4"):
                yp_la = _pack_y_staged_f32(a_01, a_23, He, la_amax, c)
                _scatter_p4(yp_la, la_off, la_cnt)
                yp_lb = _pack_y_staged_f32(b_01, b_23, He, lb_amax, c)
                _scatter_p4(yp_lb, lb_off, lb_cnt)

        pl.when(n_p4 > 0)(_body)

    if o_finish is not None:
        # Drain o_ag sends out of pad_o_ag (aliased in pad_y) before experts starts
        # y_rs writes into pad_y; every peer already finished pool_router_fold before
        # pool_ag, so all sends and relays have already landed.
        o_finish()
    with _scope("experts"):
        if c.split_rows and kind == "fp4":
            n_groups = (
                4 if stream_pair_y else (c.tp if (y_block and not use_pair_y) else 1)
            )

            def group(g_, carry):
                lo = jnp.where(g_ == 0, 0, rget("blk_end", jnp.maximum(g_ - 1, 0)))
                mid, hi = rget("blk_mid", g_), rget("blk_end", g_)
                if use_tail_p8:
                    # Pair <=4 experts in a tight ex_p4 fori_loop, then hand any odd <=4
                    # tail (mid - 1) together with [mid, hi) to tail_p8_run so an odd <=4
                    # expert pairs with the first 5..8 expert in ex_p8.
                    n_p4 = jax.lax.shift_right_logical(mid - lo, 1)
                    tail_lo = lo + 2 * n_p4
                    if pipe_p4_bpack:
                        _run_pipelined_p4(lo, n_p4)
                        sl_tail = _slot_mod(tail_lo)
                    elif nslot & (nslot - 1) == 0:
                        carry = jax.lax.fori_loop(
                            0,
                            n_p4,
                            lambda t, cr: pair_body(lo + 2 * t, cr, "few"),
                            carry,
                        )
                        sl_tail = _slot_mod(tail_lo)
                    else:

                        def pstep4(t, st):
                            cr, sl = st
                            cr = pair_body(lo + 2 * t, cr, "few", slot=sl)
                            return cr, _slot_inc(sl, 2)

                        carry, sl_tail = jax.lax.fori_loop(
                            0, n_p4, pstep4, (carry, _slot_mod(lo))
                        )
                    carry = tail_p8_run(tail_lo, hi, carry, sl_tail)
                else:
                    carry = expert_run(lo, mid, carry, part="few")
                    if split16:
                        mid8 = rget("blk_mid8", g_)
                        mid16 = rget("blk_mid16", g_)
                        carry = expert_run(mid, mid8, carry, part="mid8")
                        carry = expert_run(mid8, mid16, carry, part="mid16")
                        carry = expert_run(mid16, hi, carry, part="many")
                    elif split8:
                        mid8 = rget("blk_mid8", g_)
                        carry = expert_run(mid, mid8, carry, part="mid8")
                        carry = expert_run(mid8, hi, carry, part="many")
                    else:
                        carry = expert_run(mid, hi, carry, part="many")
                if group_end_send_py:
                    # group g_ closes chip block g_ (0..2 remote partner chips; 3 is own chip)
                    pl.when(g_ < 3)(
                        lambda: _select(
                            jnp.bitwise_xor(chip_y, 3 - g_),
                            [0, 1, 2, 3],
                            lambda co: yp_cps[co].start(),
                        )
                    )
                    return jnp.minimum(g_ + 1, 3)
                if not group_end_send:
                    return carry
                # group g_ closes owner block g_ (the last group is this device's own rows)
                owner = blk_owner(g_)
                if y_stripe_pipe:
                    pl.when((g_ < c.tp - 1) & owner_live(owner))(
                        lambda: y_send_all_stripes(owner)
                    )
                else:
                    pl.when((g_ < c.tp - 1) & owner_live(owner))(
                        y_block_cp(owner).start
                    )
                return jnp.minimum(g_ + 1, c.tp - 1)

            nb_sent = jax.lax.fori_loop(0, n_groups, group, jnp.int32(0))
        else:
            nb_sent = expert_run(0, n_u, jnp.int32(0))
    if vy == 0:
        ydrain(0)
        ydrain(1)
    can_fuse_u_unpool = k.can_fuse_u_unpool
    if not can_fuse_u_unpool:
        ws.flush()
    elif c.fold_f and nxt is not None and c.early_qkvg_flush > 0:
        # Start prefetching the first held next-layer QKVG tile(s) during the HBM-idle
        # y_rs + combine window (after expert DMAs have finished and before u_ag sends).
        ws.flush_prefix(c.early_qkvg_flush)
    my_live = my_row0 < n_live
    active_ycu = k.active_ycu
    t0_u, t1_u_end, _, _, _, dt_u = ws.ranges["wunpool"]
    nk_u = t1_u_end - t0_u
    t1_u = t0_u + 1
    defer_u_send = k.defer_u_send
    u_drain_sends = k.u_drain_sends
    u_in_pad = bool(vy >= 2 and vpads and not pipe_u)
    u_dst = S["pad_u"].at[me] if u_in_pad else S["u_send"]
    u_stream_h = bool(can_fuse_u_unpool and tiled_u_stream_halves(c))
    stream_u_in_combine = bool(
        can_fuse_u_unpool and not u_stream_h and vy >= 2 and c.combine_loop and Rc > 8
    )
    u_stripe_2sem = bool(stream_u_in_combine and Rc == 16 and S["u_rsems"].ndim == 2)
    u_gate = bool(c.u_live_gate and not use_pair_y)
    defer_y_send = bool(vy >= 1 and not use_pair_y)
    skip_own_y_copy = bool(active_ycu and vy >= 2 and not use_pair_y and c.combine_loop)

    if can_fuse_u_unpool:
        ik_u = coll.kinds["u"]
        core_u = me % 2
        chip_u = me // 2
        partner_u = jnp.bitwise_xor(me, 1)

        def _u_half_col_slice(h):
            if Rc in (4, 8):
                cw = 512 if Rc == 4 else 1024
                return pl.ds(pl.multiple_of(h * cw, LANE), cw)
            if Rc == 6:
                return pl.ds(0, 1024) if h == 0 else pl.ds(1024, 512)
            # Rc in (10, 12): Half 0 = unfolded [8, 2048], Half 1 = folded [8, 512|1024].
            if h == 0:
                return pl.ds(0, 2048)
            return pl.ds(2048, 512 if Rc == 10 else 1024)

        def u_stripe_start(s):
            rs_u = (
                pl.ds(s * 8, 8)
                if isinstance(s, int)
                else pl.ds(pl.multiple_of(s * 8, 8), 8)
            )
            rsem_me = S["u_rsems"].at[s, me] if u_stripe_2sem else S["u_rsems"].at[me]
            if not (u_in_pad or _alias_u_padu(c)):
                S["pad_u"][me, rs_u] = S["u_send"][rs_u]
            pltpu.make_async_remote_copy(
                src_ref=u_dst.at[rs_u],
                dst_ref=S["pad_u"].at[me, rs_u],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=rsem_me,
                device_id=(partner_u,),
            ).start()
            for d in coll._pair_far_order():
                pltpu.make_async_remote_copy(
                    src_ref=u_dst.at[rs_u],
                    dst_ref=S["pad_u"].at[me, rs_u],
                    send_sem=S["coll_ssems"].at[ik_u],
                    recv_sem=rsem_me,
                    device_id=(2 * jnp.bitwise_xor(chip_u, d) + core_u,),
                ).start()

        def u_half_start(h):
            # TPU DMA send semaphores accumulate byte counts, so splitting each
            # peer send into two non-overlapping column halves (half0_bytes +
            # half1_bytes == pad_u[me].nbytes) drains cleanly with k.u_drain_sends()
            # (3 * slot_bytes on coll_ssems[ik_u], 4 * slot_bytes on pair_ssems[ik_u]).
            cs_u = _u_half_col_slice(h)
            rsem_me = S["u_rsems"].at[h, me]
            if not (u_in_pad or _alias_u_padu(c)):
                S["pad_u"][me, :, cs_u] = S["u_send"][:, cs_u]
            pltpu.make_async_remote_copy(
                src_ref=u_dst.at[:, cs_u],
                dst_ref=S["pad_u"].at[me, :, cs_u],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=rsem_me,
                device_id=(partner_u,),
            ).start()
            for d in coll._pair_far_order():
                pltpu.make_async_remote_copy(
                    src_ref=u_dst.at[:, cs_u],
                    dst_ref=S["pad_u"].at[me, :, cs_u],
                    send_sem=S["coll_ssems"].at[ik_u],
                    recv_sem=rsem_me,
                    device_id=(2 * jnp.bitwise_xor(chip_u, d) + core_u,),
                ).start()

        def _u_rsem(idx):
            return (
                S["u_rsems"].at[0, idx]
                if S["u_rsems"].ndim == 2
                else S["u_rsems"].at[idx]
            )

        def u_whole_start():
            if not (u_in_pad or _alias_u_padu(c)):
                S["pad_u"][me] = S["u_send"][...]
            pltpu.make_async_remote_copy(
                src_ref=u_dst,
                dst_ref=S["pad_u"].at[me],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=_u_rsem(me),
                device_id=(partner_u,),
            ).start()
            for d in coll._pair_far_order():
                pltpu.make_async_remote_copy(
                    src_ref=u_dst,
                    dst_ref=S["pad_u"].at[me],
                    send_sem=S["coll_ssems"].at[ik_u],
                    recv_sem=_u_rsem(me),
                    device_id=(2 * jnp.bitwise_xor(chip_u, d) + core_u,),
                ).start()

    win = owner_window_rows(c)

    def _fill_wk_s(w0_row):
        if win <= LANE and K <= LANE:
            # One [LANE, LANE] transpose puts wsel_v[w0_row + r_i, k] at wt[k, r_i] (1 vreg),
            # replacing ~900 XLU ops and ~164 spills with ~win single-lane broadcasts.
            w_rows = S["wsel_v"][pl.ds(w0_row, win), :]
            w_pad = (
                w_rows
                if win == LANE
                else jnp.concatenate(
                    [w_rows, jnp.zeros((LANE - win, LANE), f32)], axis=0
                )
            )
            wt = jnp.transpose(w_pad)[:K, :]
            for r_i in range(win):
                S["wk_s"][r_i] = jnp.broadcast_to(wt[:, r_i : r_i + 1], (K, LANE))
        else:
            wmine = S["wsel_v"][pl.ds(w0_row, win), pl.ds(0, K)]
            wk = jnp.concatenate(
                [wmine[:, kk : kk + 1][:, :, None] for kk in range(K)], axis=1
            )
            S["wk_s"][...] = jnp.broadcast_to(wk, (win, K, LANE))

    if active_ycu and not use_mxu_combine:
        if win == Rc:
            w0, w_off = pl.multiple_of(my_row0, 8), 0
        else:
            w0 = pl.multiple_of(jnp.minimum(my_row0 // 8 * 8, R - win), 8)
            w_off = my_row0 - w0
        _fill_wk_s(w0)

    with _scope("y_rs"):
        if use_pair_y:
            if stream_pair_y:

                def send_rem_py(nb, carry_):
                    c_o = jnp.bitwise_xor(chip_y, 3 - nb)
                    _select(c_o, [0, 1, 2, 3], lambda co: yp_cps[co].start())
                    return carry_

                jax.lax.fori_loop(nb_sent, 4, send_rem_py, 0)
                for cp in yp_cps:
                    cp.wait()
            else:
                for cp in yp_cps:
                    cp.start()
                for cp in yp_cps:
                    cp.wait()
            if c.combine_loop:

                def pair_reduce_row(r, carry_):
                    for c_o in range(4):
                        r_same = 2 * c_o + core_y
                        S["ysend"].at[r_same * Rc + r][...] = _pack_y(
                            _unpack_y(S["ysend"].at[r_same * Rc + r][...], c)
                            + _unpack_y(pad_y.at[c_o, r][...], c),
                            c,
                        )
                    return carry_

                jax.lax.fori_loop(0, Rc, pair_reduce_row, 0)
            else:
                for c_o in range(4):
                    r_same = 2 * c_o + core_y
                    ysend_blk(r_same)[...] = _pack_y(
                        _unpack_y(ysend_blk(r_same)[...], c) + _unpack_y(pad_y[c_o], c),
                        c,
                    )
            if c.tiled_pair_y >= 2:
                m1_y = jnp.where(core_y == 0, 2, 1).astype(jnp.int32)
                m2_y = 3 - m1_y
                nb1_y = 2 * jnp.bitwise_xor(chip_y, m1_y) + core_y
                nb2_y = 2 * jnp.bitwise_xor(chip_y, m2_y) + core_y
                c2a = [
                    rcopy(ysend_blk(nb1_y), pad_y.at[4], nb1_y, "y"),
                    rcopy(
                        ysend_blk(2 * jnp.bitwise_xor(chip_y, 3) + core_y),
                        pad_y.at[5],
                        nb1_y,
                        "y",
                    ),
                ]
                for cp in c2a:
                    cp.start()
                for cp in c2a:
                    cp.wait_send()
                for cp in c2a:
                    cp.wait_recv()
                if c.combine_loop:

                    def pair_c2_row(r, carry_):
                        pad_y.at[7, r][...] = _pack_y(
                            _unpack_y(S["ysend"].at[nb2_y * Rc + r][...], c)
                            + _unpack_y(pad_y.at[5, r][...], c),
                            c,
                        )
                        return carry_

                    jax.lax.fori_loop(0, Rc, pair_c2_row, 0)
                else:
                    pad_y[7] = _pack_y(
                        _unpack_y(ysend_blk(nb2_y)[...], c) + _unpack_y(pad_y[5], c),
                        c,
                    )
                pad_y[5] = ysend_blk(me)[...]
                c2b = pltpu.make_async_remote_copy(
                    src_ref=pad_y.at[7],
                    dst_ref=pad_y.at[6],
                    send_sem=S["pair_ssems"].at[5],
                    recv_sem=S["pair_rsems"].at[5],
                    device_id=(nb2_y,),
                )
                c2b.start()
                c2b.wait()
            else:
                pad_y[4 + chip_y] = ysend_blk(me)[...]
                yc_cps = [
                    rcopy(
                        ysend_blk(2 * jnp.bitwise_xor(chip_y, d) + core_y),
                        pad_y.at[4 + chip_y],
                        2 * jnp.bitwise_xor(chip_y, d) + core_y,
                        "y",
                    )
                    for d in (1, 2, 3)
                ]
                for cp in yc_cps:
                    cp.start()
                for cp in yc_cps:
                    cp.wait_send()
                for cp in yc_cps:
                    cp.wait_recv()
        elif vy >= 1:
            own_slice = pl.ds(pl.multiple_of(my_row0, Rc), Rc)
            if vy >= 2:
                if not skip_own_y_copy:

                    @pl.when(my_live)
                    def _():
                        pad_y[me] = S["ysend"][own_slice]

            else:
                ly_cp = pltpu.make_async_copy(
                    S["ysend"].at[own_slice], pad_y.at[me], tsem(_TS_LOCAL)
                )
                pl.when(my_live)(ly_cp.start)
            if y_stripe_pipe:
                if y_block and not group_end_send:
                    for g_y in range(c.tp - 1):
                        owner = blk_owner(g_y)
                        pl.when((g_y >= nb_sent) & owner_live(owner))(
                            lambda owner=owner: y_send_all_stripes(owner)
                        )
                elif not y_block:
                    for s_y in range(y_n_stripes):
                        for d in range(1, c.tp):
                            peer = coll._peer(d)
                            pl.when(owner_live(peer))(y_stripe_cp(peer, s_y).start)
            else:
                if not y_block:
                    for d in range(1, c.tp):
                        peer = coll._peer(d)
                        pl.when(owner_live(peer))(y_block_cp(peer).start)
                if not defer_y_send:
                    for d in range(1, c.tp):
                        peer = coll._peer(d)
                        pl.when(owner_live(peer))(y_block_cp(peer).wait_send)
                if vy == 1:
                    pl.when(my_live)(ly_cp.wait)

                @pl.when(my_live)
                def _():
                    for d in range(1, c.tp):
                        y_block_cp(coll._peer(d)).wait_recv()

        else:
            # every peer's rows for this device's live rows: K slots of each, landed
            row_msg = pltpu.make_async_remote_copy(
                src_ref=pad_y.at[0, pl.ds(0, 1)],
                dst_ref=pad_y.at[me, pl.ds(0, 1)],
                send_sem=S["tc_ssems"].at[tc_smap["y"]],
                recv_sem=S["tc_rsems"].at[tc_rmap["y"]],
                device_id=(me,),
            )

            def recv_row(_, carry):
                row_msg.wait_recv()
                return carry

            jax.lax.fori_loop(
                0,
                (c.tp if q_idx else c.tp - 1) * jnp.clip(n_live - me * Rc, 0, Rc),
                recv_row,
                0,
            )

    with _scope("combine"):
        pw = smr[SMALL["post_expert_w"] : SMALL["post_expert_w"] + 1, :He]
        if not active_ycu and not use_mxu_combine:
            if win == Rc:
                w0, w_off = pl.multiple_of(my_row0, 8), 0
            else:
                w0 = pl.multiple_of(jnp.minimum(my_row0 // 8 * 8, R - win), 8)
                w_off = my_row0 - w0
            _fill_wk_s(w0)
        if vy >= 2:
            y_slabs = (
                (4, 5, 6)
                if (use_pair_y and c.tiled_pair_y >= 2)
                else ((4, 5, 6, 7) if use_pair_y else tuple(range(c.tp)))
            )

            def _combine_vy2():
                if use_mxu_combine:
                    pw_row = SMALL["post_expert_w"]
                    w2_stage = S["w2"].at[0].bitcast(f32)
                    y_peers = (
                        [coll._peer(d) for d in range(1, c.tp)]
                        if skip_own_y_copy
                        else None
                    )

                    def _combine_sub_row(g_row0, sub, sub_carry_):
                        r = g_row0 + sub
                        if skip_own_y_copy:
                            ysum_tiles = _add_unpacked_y_tiles(
                                None, S["ysend"].at[my_row0 + r], c
                            )
                            for pd_ in y_peers:
                                ysum_tiles = _add_unpacked_y_tiles(
                                    ysum_tiles, pad_y.at[pd_, r], c
                                )
                        else:
                            ysum_tiles = None
                            for d in y_slabs:
                                ysum_tiles = _add_unpacked_y_tiles(
                                    ysum_tiles, pad_y.at[d, r], c
                                )
                        _combine_row_to_yn_f32(
                            ysum_tiles,
                            my_row0 + r < n_live,
                            smr,
                            pw_row,
                            w2_stage,
                            sub * K,
                            c,
                        )
                        return sub_carry_

                    if u_stream_h:

                        def _combine_half_rows(g_row0, n_r, s0):
                            assert n_r % 2 == 0, f"expected even half rows, got {n_r}"
                            carry_wmat = bool(
                                n_r in (2, 4, 8)
                                and K == 8
                                and He == 4096
                                and coll_fp8_mode(c) == 0
                            )
                            fold_h = n_r < 8
                            if y_stripe_pipe:
                                n_sub = n_r // y_r_str

                                def _one_y_stripe(sub_s, sc_):
                                    s_y = s0 + sub_s

                                    @pl.when(my_live)
                                    def _():
                                        cp = y_stripe_wait_cp(s_y)
                                        for _ in range(c.tp - 1):
                                            cp.wait_recv()

                                    w_cur = (
                                        _build_combine_w_mat(
                                            S["wsel_v"],
                                            my_row0 + g_row0,
                                            c,
                                            n_rows=n_r,
                                            fold_2x=fold_h,
                                        )
                                        if (carry_wmat and n_sub > 1)
                                        else sc_
                                    )
                                    sub0 = sub_s * y_r_str
                                    # Unroll the y_r_str (2) sub-rows inside each
                                    # rolled stripe so consecutive rows overlap
                                    # VMEM/VPU work without an inner loop barrier
                                    # while emitting only one wait_recv block.
                                    for s_off in range(y_r_str):
                                        _combine_sub_row(g_row0, sub0 + s_off, 0)
                                    return w_cur

                                if n_sub == 1:
                                    _one_y_stripe(0, 0)
                                    return None
                                if carry_wmat:
                                    return jax.lax.fori_loop(
                                        0,
                                        n_sub,
                                        _one_y_stripe,
                                        jnp.zeros((16, 64), bf16),
                                    )
                                jax.lax.fori_loop(0, n_sub, _one_y_stripe, 0)
                                return None
                            # Unroll 2 sub-rows per iteration (matching y_stripe_pipe)
                            # so consecutive RMSNorm rsqrt/VPU chains overlap without
                            # inner loop-latch drains on bs=8, 11, 12, 15, 16, 20, 22.
                            n_pairs = n_r // 2

                            def _one_pair(p, sc_):
                                w_cur = (
                                    _build_combine_w_mat(
                                        S["wsel_v"],
                                        my_row0 + g_row0,
                                        c,
                                        n_rows=n_r,
                                        fold_2x=fold_h,
                                    )
                                    if (carry_wmat and n_pairs > 1)
                                    else sc_
                                )
                                sub0 = p * 2
                                _combine_sub_row(g_row0, sub0, 0)
                                _combine_sub_row(g_row0, sub0 + 1, 0)
                                return w_cur

                            if n_pairs == 1:
                                _one_pair(0, 0)
                                return None
                            if carry_wmat:
                                return jax.lax.fori_loop(
                                    0,
                                    n_pairs,
                                    _one_pair,
                                    jnp.zeros((16, 64), bf16),
                                )
                            jax.lax.fori_loop(0, n_pairs, _one_pair, 0)
                            return None

                        if Rc in (4, 8):
                            # Equal halves (2+2 rows -> 16+16 KiB for Rc==4; 4+4 rows ->
                            # 32+32 KiB for Rc==8): roll into one 2-iteration loop to avoid
                            # duplicating combine+pack bundles and VREG spills.
                            h_rows = Rc // 2
                            h_w = 512 if Rc == 4 else 1024
                            h_stripes = h_rows // y_r_str if y_stripe_pipe else 0

                            def _combine_half(h, carry_):
                                h_row0 = h * h_rows
                                cs_u = pl.ds(pl.multiple_of(h * h_w, LANE), h_w)
                                w_mat_h = _combine_half_rows(
                                    h_row0, h_rows, h * h_stripes
                                )
                                _mxu_combine_group8_pack_u(
                                    w2_stage,
                                    S["wsel_v"],
                                    my_row0 + h_row0,
                                    u_dst.at[:, cs_u],
                                    0,
                                    c,
                                    n_rows=h_rows,
                                    fold_2x=True,
                                    w_mat=w_mat_h,
                                )
                                u_half_start(h)
                                return carry_

                            jax.lax.fori_loop(0, 2, _combine_half, 0)
                        elif Rc == 6:
                            # Rc == 6: Half 0 (rows 0..3 -> 32 KiB) + Half 1 (rows 4..5 -> 16 KiB).
                            w_mat_0 = _combine_half_rows(0, 4, 0)
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0,
                                u_dst.at[:, pl.ds(0, 1024)],
                                0,
                                c,
                                n_rows=4,
                                fold_2x=True,
                                w_mat=w_mat_0,
                            )
                            u_half_start(0)
                            w_mat_1 = _combine_half_rows(
                                4, 2, 4 // y_r_str if y_stripe_pipe else 0
                            )
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0 + 4,
                                u_dst.at[:, pl.ds(1024, 512)],
                                0,
                                c,
                                n_rows=2,
                                fold_2x=True,
                                w_mat=w_mat_1,
                            )
                            u_half_start(1)
                        else:
                            # Rc in (10, 12): Half 0 (rows 0..7 -> unfolded [8, 2048], 64 KiB)
                            # + Half 1 (rows 8..Rc-1 -> dense-folded [8, 512|1024], 16|32 KiB).
                            h1_rows = Rc - 8
                            h1_w = 512 if Rc == 10 else 1024
                            w_mat_0 = _combine_half_rows(0, 8, 0)
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0,
                                u_dst.at[:, pl.ds(0, 2048)],
                                0,
                                c,
                                n_rows=8,
                                fold_2x=False,
                                w_mat=w_mat_0,
                            )
                            u_half_start(0)
                            w_mat_1 = _combine_half_rows(
                                8, h1_rows, 8 // y_r_str if y_stripe_pipe else 0
                            )
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0 + 8,
                                u_dst.at[:, pl.ds(2048, h1_w)],
                                0,
                                c,
                                n_rows=h1_rows,
                                fold_2x=True,
                                w_mat=w_mat_1,
                            )
                            u_half_start(1)
                    elif Rc < 8:
                        jax.lax.fori_loop(
                            0,
                            Rc,
                            lambda sub, sc: _combine_sub_row(0, sub, sc),
                            0,
                        )
                        _mxu_combine_group8_pack_u(
                            w2_stage,
                            S["wsel_v"],
                            my_row0,
                            u_dst,
                            0,
                            c,
                            n_rows=Rc,
                        )
                    elif y_stripe_pipe:
                        stripes_per_g = 8 // y_r_str

                        def combine_group8_striped(g, carry_):
                            g_row0 = pl.multiple_of(g * 8, 8)
                            for sub_s in range(stripes_per_g):
                                s_y = g * stripes_per_g + sub_s

                                @pl.when(my_live)
                                def _(s_y=s_y):
                                    cp = y_stripe_wait_cp(s_y)
                                    for _ in range(c.tp - 1):
                                        cp.wait_recv()

                                jax.lax.fori_loop(
                                    sub_s * y_r_str,
                                    (sub_s + 1) * y_r_str,
                                    lambda sub, sc: _combine_sub_row(g_row0, sub, sc),
                                    0,
                                )
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0 + g_row0,
                                u_dst,
                                g_row0,
                                c,
                            )
                            if stream_u_in_combine:
                                u_stripe_start(g)
                            return carry_

                        jax.lax.fori_loop(0, Rc // 8, combine_group8_striped, 0)
                    else:

                        def combine_group8(g, carry_):
                            g_row0 = pl.multiple_of(g * 8, 8)
                            jax.lax.fori_loop(
                                0,
                                8,
                                lambda sub, sc: _combine_sub_row(g_row0, sub, sc),
                                0,
                            )
                            _mxu_combine_group8_pack_u(
                                w2_stage,
                                S["wsel_v"],
                                my_row0 + g_row0,
                                u_dst,
                                g_row0,
                                c,
                            )
                            if stream_u_in_combine:
                                u_stripe_start(g)
                            return carry_

                        jax.lax.fori_loop(0, Rc // 8, combine_group8, 0)
                elif c.combine_loop:
                    pw_row = SMALL["post_expert_w"]
                    y_peers = (
                        [coll._peer(d) for d in range(1, c.tp)]
                        if skip_own_y_copy
                        else None
                    )

                    batch_pack_u4 = bool(
                        Rc == 4
                        and not y_stripe_pipe
                        and not stream_u_in_combine
                        and coll_fp8_mode(c) >= 1
                        and S["w2"].shape[1] >= 64
                        and S["w2"].shape[2] >= He
                    )
                    w2_u_stage = (
                        S["w2"].at[0].bitcast(f32).reshape(8, 8, He)
                        if batch_pack_u4
                        else None
                    )

                    def combine_vmem_row(r, carry_):
                        if skip_own_y_copy:
                            ysum_tiles = _add_unpacked_y_tiles(
                                None, S["ysend"].at[my_row0 + r], c
                            )
                            for pd_ in y_peers:
                                ysum_tiles = _add_unpacked_y_tiles(
                                    ysum_tiles, pad_y.at[pd_, r], c
                                )
                        else:
                            ysum_tiles = None
                            for d in y_slabs:
                                ysum_tiles = _add_unpacked_y_tiles(
                                    ysum_tiles, pad_y.at[d, r], c
                                )
                        _finish_combine_row(
                            ysum_tiles,
                            my_row0 + r < n_live,
                            smr,
                            pw_row,
                            S["wk_s"][w_off + r, :, 0:1],
                            u_dst,
                            r,
                            c,
                            stage_u_ref=w2_u_stage,
                        )
                        if stream_u_in_combine and (not y_stripe_pipe or y_r_str > 8):
                            pl.when(jnp.bitwise_and(r, 7) == 7)(
                                lambda: u_stripe_start(
                                    jax.lax.shift_right_logical(r, 3)
                                )
                            )
                        return carry_

                    if y_stripe_pipe:
                        for s_y in range(y_n_stripes):

                            @pl.when(my_live)
                            def _(s_y=s_y):
                                cp = y_stripe_wait_cp(s_y)
                                for _ in range(c.tp - 1):
                                    cp.wait_recv()

                            jax.lax.fori_loop(
                                s_y * y_r_str,
                                (s_y + 1) * y_r_str,
                                combine_vmem_row,
                                0,
                            )
                            if stream_u_in_combine and ((s_y + 1) * y_r_str) % 8 == 0:
                                u_stripe_start(((s_y + 1) * y_r_str) // 8 - 1)
                    elif batch_pack_u4:
                        # Stage 4 f32 rows in dead S["w2"][0] (reshaped [8, 8, He] so every
                        # row lands at sublane 0 for dynamic r) and run one 4-row INT8 pack
                        # (4x fewer vcvt / rounding ops than 4 separate single-row packs).
                        jax.lax.fori_loop(0, Rc, combine_vmem_row, 0)
                        q_cols = He // 4
                        quarters = [
                            jnp.concatenate(
                                [
                                    w2_u_stage[
                                        r_i, pl.ds(0, 1), pl.ds(q_i * q_cols, q_cols)
                                    ]
                                    for r_i in range(4)
                                ],
                                axis=0,
                            )
                            for q_i in range(4)
                        ]
                        u_amax4 = jnp.concatenate(
                            [
                                w2_u_stage[4 + r_i, pl.ds(0, 1), pl.ds(0, LANE)]
                                for r_i in range(4)
                            ],
                            axis=0,
                        )
                        u_dst[...] = _pack_int8_scaled_tiles(quarters, u_amax4)
                    else:
                        jax.lax.fori_loop(0, Rc, combine_vmem_row, 0)
                else:
                    ysum = _unpack_y(pad_y[y_slabs[0]], c)  # [Rc, K, He]
                    for d in y_slabs[1:]:
                        ysum = ysum + _unpack_y(pad_y[d], c)
                    r_live = (
                        my_row0 + jax.lax.broadcasted_iota(jnp.int32, (Rc, 1, 1), 0)
                    ) < n_live
                    ysum = jnp.where(r_live, ysum, 0.0).astype(bf16).astype(f32)
                    ysc = ysum * pw[None]
                    nrm = jax.lax.rsqrt(
                        jnp.mean(jnp.square(ysc), axis=-1, keepdims=True) + c.post_eps
                    )
                    ynorm = (ysc * nrm).astype(bf16).astype(f32)
                    wk_rc = (
                        S["wk_s"][:, :, 0:1]
                        if win == Rc
                        else jnp.concatenate(
                            [S["wk_s"][w_off + r, :, 0:1][None] for r in range(Rc)],
                            axis=0,
                        )
                    )
                    u = jnp.sum(ynorm * wk_rc, axis=1)  # [Rc, He]
                    u_dst[...] = _pack_u(u, c)

            if u_gate:
                pl.when(my_live)(_combine_vy2)
            else:
                _combine_vy2()
        else:
            # pad_y rows stream through a ring of NB buffers of YP parts per row (tp / YP
            # sources each), NB - 1 parts in flight: one row ahead left the DMA latency
            # exposed (y_row_wait 25.8 of combine's 40 us/layer at 256 rows of 8)
            YP, NB = yrow_ring(c)
            hs = c.tp // YP
            n_units = Rc * YP
            assert not c.vmem_trim or (
                Rc <= Y_XFULL_ROW0 and Y_XFULL_ROW0 + NB * hs * K <= R
            )

            def ybuf(b, d):
                """Source d's [K, yw] slot of ring buffer b: under vmem_trim in xfull rows
                past u_send (the expert inputs are dead during combine)."""
                if not c.vmem_trim:
                    return S["yrow"].at[b, d, 0]
                r0 = Y_XFULL_ROW0 + (b * hs + d) * K
                return S["xfull"].at[pl.ds(pl.multiple_of(r0, 8), K), pl.ds(0, yw)]

            def ycopies(u, b):
                r, part = u // YP, u % YP
                return [
                    pltpu.make_async_copy(
                        S["pad_y"].at[part * hs + d, r],
                        ybuf(b, d),
                        S["yrow_sems"].at[b],
                    )
                    for d in range(hs)
                ]

            def ystart(u):
                for cp in ycopies(u, u % NB):
                    cp.start()

            def ywait(u):
                with _scope("y_row_wait"):
                    for cp in ycopies(u, u % NB):
                        cp.wait()

            for u0 in range(NB - 1):
                pl.when(my_live & (u0 < n_units))(functools.partial(ystart, u0))

            pw_row = SMALL["post_expert_w"]

            def combine_row(r, carry):
                ysum_tiles = None
                for part in range(YP):
                    u = r * YP + part
                    pl.when(my_live)(functools.partial(ywait, u))
                    pl.when(my_live & (u + NB - 1 < n_units))(
                        functools.partial(ystart, u + NB - 1)
                    )
                    for d in range(hs):
                        ysum_tiles = _add_unpacked_y_tiles(
                            ysum_tiles, ybuf(u % NB, d), c
                        )
                _finish_combine_row(
                    ysum_tiles,
                    my_live & (me * Rc + r < n_live),
                    smr,
                    pw_row,
                    S["wk_s"][w_off + r, :, 0:1],
                    S["u_send"],
                    r,
                    c,
                )
                if pipe_u:
                    pl.when(r % 8 == 7)(functools.partial(u_start, r // 8))
                return carry

            with _scope("combine_rows"):
                jax.lax.fori_loop(0, Rc, combine_row, 0)

    if can_fuse_u_unpool:
        u_w = u_words(c)
        u_fold4 = tiled_u_fold4(c)
        u_fold6 = tiled_u_fold6(c)
        d1_m = jnp.where(core_u == 0, 2, 1)
        d2_m = jnp.where(core_u == 0, 1, 2)
        k1_u = 2 * jnp.bitwise_xor(chip_u, d1_m) + core_u
        k2_u = 2 * jnp.bitwise_xor(chip_u, d2_m) + core_u
        k3_u = 2 * jnp.bitwise_xor(chip_u, 3) + core_u

        def u_wait_recv(rk):
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk],
                dst_ref=S["pad_u"].at[rk],
                send_sem=S["coll_ssems"].at[ik_u],
                recv_sem=_u_rsem(rk),
                device_id=(me,),
            ).wait_recv()

        def u_relay_start(rk):
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk],
                dst_ref=S["pad_u"].at[rk],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=_u_rsem(rk),
                device_id=(partner_u,),
            ).start()

        def u_wait_recv_h(h: int, rk):
            cs_u = _u_half_col_slice(h)
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk, :, cs_u],
                dst_ref=S["pad_u"].at[rk, :, cs_u],
                send_sem=S["coll_ssems"].at[ik_u],
                recv_sem=S["u_rsems"].at[h, rk],
                device_id=(me,),
            ).wait_recv()

        def u_relay_start_h(h: int, rk):
            cs_u = _u_half_col_slice(h)
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk, :, cs_u],
                dst_ref=S["pad_u"].at[rk, :, cs_u],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=S["u_rsems"].at[h, rk],
                device_id=(partner_u,),
            ).start()

        def u_wait_recv_s(s: int, rk):
            rs_u = pl.ds(s * 8, 8)
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk, rs_u],
                dst_ref=S["pad_u"].at[rk, rs_u],
                send_sem=S["coll_ssems"].at[ik_u],
                recv_sem=S["u_rsems"].at[s, rk],
                device_id=(me,),
            ).wait_recv()

        def u_relay_start_s(s: int, rk):
            rs_u = pl.ds(s * 8, 8)
            pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[rk, rs_u],
                dst_ref=S["pad_u"].at[rk, rs_u],
                send_sem=S["pair_ssems"].at[ik_u],
                recv_sem=S["u_rsems"].at[s, rk],
                device_id=(partner_u,),
            ).start()

        if not (stream_u_in_combine or u_stream_h):
            if u_gate:
                pl.when(my_live)(u_whole_start)
            else:
                u_whole_start()
        # Release next-layer wqkvg refills now that u_ag remote sends are in flight,
        # overlapping them with u_ag receive waits + unpool_mv + f_ag.
        ws.flush()

        pad_u_flat = (
            S["pad_u"].reshape(R, u_w)
            if (Rc % 8 == 0 and not chip_perm and not u_stream_h)
            else None
        )
        wunpool_sc = smr[SMALL["wunpool_s"] : SMALL["wunpool_s"] + 1, pl.ds(0, Hl)]
        int8_u = bool(coll_fp8_mode(c) >= 1)
        # Half-pipelined u_ag -> unpool_mv only pays off when R//2 >= 128 (full MXU tile);
        # at R=128 (half_r=64), splitting w0/w1 reloads weights twice for half-width tiles.
        u_half_pipe = bool(
            int8_u
            and not hl_compact_e8m0(c)
            and not chip_perm
            and Rc % 8 == 0
            and R >= 256
            and Rc % RT == 0
            and ws.depth >= nk_u
        )

        def _u_recv_relay(rk):
            u_wait_recv(rk)
            u_relay_start(rk)

        def _u_recv_relay_h(h, rk):
            u_wait_recv_h(h, rk)
            u_relay_start_h(h, rk)

        def _u_recv_relay_s(s, rk):
            u_wait_recv_s(s, rk)
            u_relay_start_s(s, rk)

        with _scope("u_ag"):
            if u_gate:
                # Zero dead pad_u owner slots locally while live u_ag transfers are in
                # flight; dead slots receive no remote writes and unpool_mv reads all R rows.
                @pl.when(n_live < R)
                def _zero_dead_pad_u():
                    first_dead = (n_live + Rc - 1) // Rc
                    z_slot = jnp.zeros(S["pad_u"].shape[1:], S["pad_u"].dtype)

                    def _z_u(b, carry_):
                        S["pad_u"][rob(b)] = z_slot
                        return carry_

                    jax.lax.fori_loop(first_dead, c.tp, _z_u, 0)

                if u_stream_h:
                    for h in (0, 1):
                        for rk in (k1_u, k2_u, k3_u):
                            pl.when(owner_live(rk))(
                                functools.partial(_u_recv_relay_h, h, rk)
                            )
                    for h in (0, 1):
                        for rk_p in (
                            partner_u,
                            jnp.bitwise_xor(k1_u, 1),
                            jnp.bitwise_xor(k2_u, 1),
                            jnp.bitwise_xor(k3_u, 1),
                        ):
                            pl.when(owner_live(rk_p))(
                                functools.partial(u_wait_recv_h, h, rk_p)
                            )
                elif u_stripe_2sem:
                    # Receive & D2D-relay Stripe 0 (already in flight during Stripe-1
                    # combine) before waiting on Stripe 1, overlapping Stripe-0 D2D
                    # relays with Stripe-1 ICI flight.
                    for s in (0, 1):
                        for rk in (k1_u, k2_u, k3_u):
                            pl.when(owner_live(rk))(
                                functools.partial(_u_recv_relay_s, s, rk)
                            )
                    for s in (0, 1):
                        for rk_p in (
                            partner_u,
                            jnp.bitwise_xor(k1_u, 1),
                            jnp.bitwise_xor(k2_u, 1),
                            jnp.bitwise_xor(k3_u, 1),
                        ):
                            pl.when(owner_live(rk_p))(
                                functools.partial(u_wait_recv_s, s, rk_p)
                            )
                else:
                    for rk in (k1_u, k2_u, k3_u):
                        pl.when(owner_live(rk))(functools.partial(_u_recv_relay, rk))
                    if not u_half_pipe:
                        for rk_p in (
                            partner_u,
                            jnp.bitwise_xor(k1_u, 1),
                            jnp.bitwise_xor(k2_u, 1),
                            jnp.bitwise_xor(k3_u, 1),
                        ):
                            pl.when(owner_live(rk_p))(
                                functools.partial(u_wait_recv, rk_p)
                            )
            elif u_half_pipe:
                # Receive our 3 cross-chip peers in arrival order and launch the 3 D2D
                # relays; overlap those relays with the first half of unpool_mv on our
                # 4 already-ready same-core slots.
                u_wait_recv(k1_u)
                u_relay_start(k1_u)
                u_wait_recv(k2_u)
                u_relay_start(k2_u)
                u_wait_recv(k3_u)
                u_relay_start(k3_u)
            elif u_stream_h:
                # Receive & D2D-relay Half 0 (already in flight during Half-1 combine)
                # before waiting on Half 1, overlapping Half-0 D2D relays with Half-1 ICI.
                for h in (0, 1):
                    u_wait_recv_h(h, k1_u)
                    u_relay_start_h(h, k1_u)
                    u_wait_recv_h(h, k2_u)
                    u_relay_start_h(h, k2_u)
                    u_wait_recv_h(h, k3_u)
                    u_relay_start_h(h, k3_u)
                for h in (0, 1):
                    u_wait_recv_h(h, partner_u)
                    u_wait_recv_h(h, jnp.bitwise_xor(k1_u, 1))
                    u_wait_recv_h(h, jnp.bitwise_xor(k2_u, 1))
                    u_wait_recv_h(h, jnp.bitwise_xor(k3_u, 1))
            elif u_stripe_2sem:
                for s in (0, 1):
                    u_wait_recv_s(s, k1_u)
                    u_relay_start_s(s, k1_u)
                    u_wait_recv_s(s, k2_u)
                    u_relay_start_s(s, k2_u)
                    u_wait_recv_s(s, k3_u)
                    u_relay_start_s(s, k3_u)
                for s in (0, 1):
                    u_wait_recv_s(s, partner_u)
                    u_wait_recv_s(s, jnp.bitwise_xor(k1_u, 1))
                    u_wait_recv_s(s, jnp.bitwise_xor(k2_u, 1))
                    u_wait_recv_s(s, jnp.bitwise_xor(k3_u, 1))
            else:
                u_wait_recv(k1_u)
                u_relay_start(k1_u)
                u_wait_recv(k2_u)
                u_relay_start(k2_u)
                u_wait_recv(k3_u)
                u_relay_start(k3_u)
                u_wait_recv(partner_u)
                u_wait_recv(jnp.bitwise_xor(k1_u, 1))
                u_wait_recv(jnp.bitwise_xor(k2_u, 1))
                u_wait_recv(jnp.bitwise_xor(k3_u, 1))
        f_fold = bool(c.fold_f and nxt is not None)
        f_slot = (
            me if (coll.can_pair_fold if f_fold else coll.pair_ag >= 1) else tp_rank
        )
        with _scope("unpool_mv"):
            if u_half_pipe:
                # All wunpool tiles (2 x 2048 or 4 x 1024) are already prefetched in ws.buf.
                # Running all 4 K-chunks + pack_f on our 4 already-ready same-core slots
                # overlaps the entire first half of unpool_mv with the 3 D2D relays and
                # partner skew, while accumulating contiguously into S["acc"][:R//2].
                n_q = He // 4
                q_tiles = n_q // LANE
                half_r = R // 2
                other_u = 1 - core_u
                with _scope("ring_wait"):
                    for t_u in range(t0_u, t1_u_end):
                        ws._copy(l, t_u).wait()
                w_refs_u = [
                    ws.buf.at[ws._slot(l, t_u)].bitcast(dt_u)
                    for t_u in range(t0_u, t1_u_end)
                ]
                if nk_u == 4:
                    hp_steps = (
                        (w_refs_u[0], 0, 24),
                        (w_refs_u[1], 0, 16),
                        (w_refs_u[2], 0, 8),
                        (w_refs_u[3], 0, 0),
                    )
                else:
                    hp_steps = (
                        (w_refs_u[0], 0, 24),
                        (w_refs_u[0], 1024, 16),
                        (w_refs_u[1], 0, 8),
                        (w_refs_u[1], 1024, 0),
                    )

                def _unpool_half(c_parity):
                    # Chunk by 2 chips (64 rows at R=256) so unpacked [64, 1024] bf16
                    # and [64, 1024] f32 dot temporaries fit inside the ~2.7 MiB VMEM
                    # headroom left by ring=4 + depth-5 at 63 MiB.
                    ch_step = 2 if half_r > 64 else 4
                    for step_idx, (w_ref_u, k0, lsh) in enumerate(hp_steps):
                        for ch0 in range(0, 4, ch_step):
                            ms = pl.ds(ch0 * Rc, ch_step * Rc)
                            sc_h = jax.lax.bitcast_convert_type(
                                jnp.concatenate(
                                    [
                                        S["pad_u"][
                                            2 * ch + c_parity, :, pl.ds(n_q, LANE)
                                        ]
                                        for ch in range(ch0, ch0 + ch_step)
                                    ],
                                    axis=0,
                                ),
                                f32,
                            )
                            qb_tiles = []
                            for t in range(q_tiles):
                                wt = jax.lax.bitcast_convert_type(
                                    jnp.concatenate(
                                        [
                                            S["pad_u"][
                                                2 * ch + c_parity,
                                                :,
                                                pl.ds(t * LANE, LANE),
                                            ]
                                            for ch in range(ch0, ch0 + ch_step)
                                        ],
                                        axis=0,
                                    ),
                                    jnp.int32,
                                )
                                q_i8 = ((wt << lsh) >> 24) if lsh else (wt >> 24)
                                qb_tiles.append((q_i8.astype(f32) * sc_h).astype(bf16))
                            qb = jnp.concatenate(qb_tiles, axis=1)
                            w_k = w_ref_u[pl.ds(k0, 1024), pl.ds(0, Hl)]
                            part = jnp.dot(qb, w_k, preferred_element_type=f32)
                            if step_idx > 0:
                                part = S["acc"][ms, pl.ds(0, Hl)] + part
                            S["acc"][ms, pl.ds(0, Hl)] = part
                    for ch in range(4):
                        for sub in range(Rc // RT):
                            src_rs = pl.ds(ch * Rc + sub * RT, RT)
                            dst_rs = pl.ds(
                                pl.multiple_of((2 * ch + c_parity) * Rc + sub * RT, RT),
                                RT,
                            )
                            S["pad_f"][f_slot, dst_rs] = _pack_hl(
                                (S["acc"][src_rs, pl.ds(0, Hl)] * wunpool_sc)
                                .astype(bf16)
                                .astype(f32),
                                c,
                                for_rs=False,
                            )

                _unpool_half(core_u)
                for rk_p in (
                    partner_u,
                    jnp.bitwise_xor(k1_u, 1),
                    jnp.bitwise_xor(k2_u, 1),
                    jnp.bitwise_xor(k3_u, 1),
                ):
                    if u_gate:
                        pl.when(owner_live(rk_p))(functools.partial(u_wait_recv, rk_p))
                    else:
                        u_wait_recv(rk_p)
                _unpool_half(other_u)
                for t_u in range(t0_u, t1_u_end):
                    ws.refill(l, t_u, nxt)
            else:
                # Chunk rows at R >= 256 so [MR_u, 1024] unpacked bf16 / f32 dots stay
                # within the ~2.7 MiB VMEM headroom left by ring=4 + depth-5 at 63 MiB.
                MR_u = 64 if R >= 256 else R

                def _padu_col(m0, col0, width):
                    d0 = m0 // Rc
                    dn = MR_u // Rc
                    if u_stream_h:
                        if Rc == 4:
                            return _unfold_u4_stream_col(
                                [
                                    S["pad_u"][rob(d), :, pl.ds(0, 512)]
                                    for d in range(d0, d0 + dn)
                                ],
                                [
                                    S["pad_u"][rob(d), :, pl.ds(512, 512)]
                                    for d in range(d0, d0 + dn)
                                ],
                                col0,
                            )
                        if Rc == 8:
                            return jnp.concatenate(
                                [
                                    _unfold_u4_pair_col(
                                        S["pad_u"][rob(d), :, pl.ds(0, 1024)],
                                        S["pad_u"][rob(d), :, pl.ds(1024, 1024)],
                                        col0,
                                    )
                                    for d in range(d0, d0 + dn)
                                ],
                                axis=0,
                            )
                        if Rc == 10:
                            return _unfold_u10_stream_col(
                                [
                                    S["pad_u"][rob(d), :, pl.ds(col0, 1024)]
                                    for d in range(d0, d0 + dn)
                                ],
                                [
                                    S["pad_u"][rob(d), :, pl.ds(2048, 512)]
                                    for d in range(d0, d0 + dn)
                                ],
                                col0,
                            )
                        if Rc == 12:
                            return _unfold_u12_stream_col(
                                [
                                    S["pad_u"][rob(d), :, pl.ds(col0, 1024)]
                                    for d in range(d0, d0 + dn)
                                ],
                                [
                                    S["pad_u"][rob(d), :, pl.ds(2048, 1024)]
                                    for d in range(d0, d0 + dn)
                                ],
                                col0,
                            )
                        return _unfold_u6_stream_col(
                            [
                                S["pad_u"][rob(d), :, pl.ds(0, 1024)]
                                for d in range(d0, d0 + dn)
                            ],
                            [
                                S["pad_u"][rob(d), :, pl.ds(1024, 512)]
                                for d in range(d0, d0 + dn)
                            ],
                            col0,
                        )
                    if u_fold4:
                        return jnp.concatenate(
                            [
                                _unfold_u4_pair_col(
                                    S["pad_u"][rob(2 * p)],
                                    S["pad_u"][rob(2 * p + 1)],
                                    col0,
                                )
                                for p in range(c.tp // 2)
                            ],
                            axis=0,
                        )
                    if u_fold6:
                        off = (col0 // 1024) * 768
                        return _unfold_u6_from_8x768_ranks(
                            [
                                S["pad_u"][rob(d), :, pl.ds(off, 768)]
                                for d in range(c.tp)
                            ]
                        )
                    if pad_u_flat is not None:
                        return pad_u_flat[pl.ds(m0, MR_u), pl.ds(col0, width)]
                    assert m0 % Rc == 0 and MR_u % Rc == 0
                    return jnp.concatenate(
                        [
                            S["pad_u"][rob(d), :, pl.ds(col0, width)]
                            for d in range(d0, d0 + dn)
                        ],
                        axis=0,
                    )

                if nk_u == 4:
                    u_steps = (
                        (t0_u, 0, True, True),
                        (t0_u + 1, 0, True, True),
                        (t0_u + 2, 0, True, True),
                        (t0_u + 3, 0, True, True),
                    )
                else:
                    u_steps = (
                        (t0_u, 0, True, False),
                        (t0_u, 1024, False, True),
                        (t1_u, 0, True, False),
                        (t1_u, 1024, False, True),
                    )

                if int8_u:
                    # INT8 scaled pad_u layout: [R, He//4] packed 4x i8 bytes + [R, LANE] per-lane f32 scale.
                    n_q = He // 4
                    q_tiles = n_q // LANE
                    sc_u_all = (
                        jax.lax.bitcast_convert_type(_padu_col(0, n_q, LANE), f32)
                        if MR_u == R
                        else None
                    )
                    w_ref_cur = None
                    for step_idx, (t_u, w_k0, do_wait, do_refill) in enumerate(u_steps):
                        lsh = (24, 16, 8, 0)[step_idx]
                        if do_wait:
                            with _scope("ring_wait"):
                                ws._copy(l, t_u).wait()
                            w_ref_cur = ws.buf.at[ws._slot(l, t_u)].bitcast(dt_u)
                        for m0 in range(0, R, MR_u):
                            ms = pl.ds(m0, MR_u)
                            sc_u = (
                                sc_u_all
                                if sc_u_all is not None
                                else jax.lax.bitcast_convert_type(
                                    _padu_col(m0, n_q, LANE), f32
                                )
                            )
                            qb = jnp.concatenate(
                                [
                                    (
                                        (
                                            (
                                                jax.lax.bitcast_convert_type(
                                                    _padu_col(m0, t * LANE, LANE),
                                                    jnp.int32,
                                                )
                                                << lsh
                                            )
                                            >> 24
                                            if lsh
                                            else (
                                                jax.lax.bitcast_convert_type(
                                                    _padu_col(m0, t * LANE, LANE),
                                                    jnp.int32,
                                                )
                                                >> 24
                                            )
                                        ).astype(f32)
                                        * sc_u
                                    ).astype(bf16)
                                    for t in range(q_tiles)
                                ],
                                axis=1,
                            )
                            w_k = w_ref_cur[pl.ds(w_k0, 1024), pl.ds(0, Hl)]
                            part = jnp.dot(qb, w_k, preferred_element_type=f32)
                            if step_idx > 0:
                                part = S["acc"][ms, pl.ds(0, Hl)] + part
                            S["acc"][ms, pl.ds(0, Hl)] = part
                        if do_refill:
                            ws.refill(l, t_u, nxt)

                    if hl_compact_e8m0(c, for_rs=False):
                        _for_hl_write_blocks(
                            hl_compact_tail_row(c),
                            lambda r0, m_b: _pack_hl_ref_strips(
                                S["pad_f"].at[f_slot],
                                lambda rs_s: (
                                    (S["acc"][rs_s, pl.ds(0, Hl)] * wunpool_sc)
                                    .astype(bf16)
                                    .astype(f32)
                                ),
                                r0,
                                m_b,
                                c,
                                for_rs=False,
                                n_live=n_live,
                            ),
                        )
                    elif c.tile_loops and R == 32:
                        S["pad_f"][f_slot] = _pack_hl(
                            (S["acc"][:, pl.ds(0, Hl)] * wunpool_sc)
                            .astype(bf16)
                            .astype(f32),
                            c,
                            for_rs=False,
                        )
                    elif c.tile_loops and R >= 64 and R % 32 == 0:

                        def _pack_f_int8_32(t, carry_):
                            rs = pl.ds(pl.multiple_of(t * 32, 32), 32)
                            S["pad_f"][f_slot, rs] = _pack_hl(
                                (S["acc"][rs, pl.ds(0, Hl)] * wunpool_sc)
                                .astype(bf16)
                                .astype(f32),
                                c,
                                for_rs=False,
                            )
                            return carry_

                        jax.lax.fori_loop(0, R // 32, _pack_f_int8_32, 0)
                    else:

                        def _pack_f_int8(rs, t):
                            S["pad_f"][f_slot, rs] = _pack_hl(
                                (S["acc"][rs, pl.ds(0, Hl)] * wunpool_sc)
                                .astype(bf16)
                                .astype(f32),
                                c,
                                for_rs=False,
                            )

                        vpads_tiles(_pack_f_int8)
                else:
                    f_compact = hl_compact_e8m0(c, for_rs=False)
                    # Hoist all 4 distinct ring waits into one barrier on R <= 128
                    # compact-ring buckets (4 tiles already in flight when ws.depth >= 4)
                    # so the compiler schedules all 4 unpool MXU dots in one basic block.
                    hoist_u_waits = bool(nk_u == 4 and ws.depth >= 4 and R <= 128)
                    if hoist_u_waits:
                        with _scope("ring_wait"):
                            for t_u, _, _, _ in u_steps:
                                ws._copy(l, t_u).wait()
                    w_ref_cur = None
                    for step_idx, (t_u, w_k0, do_wait, do_refill) in enumerate(u_steps):
                        if do_wait:
                            if not hoist_u_waits:
                                with _scope("ring_wait"):
                                    ws._copy(l, t_u).wait()
                            w_ref_cur = ws.buf.at[ws._slot(l, t_u)].bitcast(dt_u)
                        col_k0 = (step_idx % 2) * 1024
                        is_hi = step_idx >= 2
                        for m0 in range(0, R, MR_u):
                            ms = pl.ds(m0, MR_u)
                            w_k = w_ref_cur[pl.ds(w_k0, 1024), pl.ds(0, Hl)]
                            wu = _padu_col(m0, col_k0, 1024)
                            if is_hi:
                                xb = jax.lax.bitcast_convert_type(
                                    wu & jnp.uint32(0xFFFF0000), f32
                                ).astype(bf16)
                            else:
                                xb = jax.lax.bitcast_convert_type(wu << 16, f32).astype(
                                    bf16
                                )
                            part = jnp.dot(xb, w_k, preferred_element_type=f32)
                            if step_idx > 0:
                                part = S["acc"][ms, pl.ds(0, Hl)] + part
                            if step_idx < 3 or f_compact:
                                S["acc"][ms, pl.ds(0, Hl)] = part
                            else:
                                pack_r = min(MR_u, 64)
                                for r0 in range(0, MR_u, pack_r):
                                    S["pad_f"][f_slot, pl.ds(m0 + r0, pack_r)] = (
                                        _pack_hl(
                                            (part[r0 : r0 + pack_r] * wunpool_sc)
                                            .astype(bf16)
                                            .astype(f32),
                                            c,
                                            for_rs=False,
                                        )
                                    )
                        if do_refill:
                            ws.refill(l, t_u, nxt)
                    if f_compact:
                        _for_hl_write_blocks(
                            hl_compact_tail_row(c),
                            lambda r0, m_b: _pack_hl_ref_strips(
                                S["pad_f"].at[f_slot],
                                lambda rs_s: (
                                    (S["acc"][rs_s, pl.ds(0, Hl)] * wunpool_sc)
                                    .astype(bf16)
                                    .astype(f32)
                                ),
                                r0,
                                m_b,
                                c,
                                for_rs=False,
                                n_live=n_live,
                            ),
                        )

        if f_fold:
            coll.all_gather_blocks_start(
                "f", S["pad_f"].at[f_slot], tp_rank, S["f_rsems"], src_in_pad=True
            )
        else:
            with _scope("f_ag"):
                coll.all_gather("f", S["pad_f"].at[f_slot], tp_rank, src_in_pad=True)
        if not (defer_u_send and nxt is not None):
            u_drain_sends()
    else:
        if vpads:
            u_w = u_words(c)
            u_fold4 = tiled_u_fold4(c)
            u_fold6 = tiled_u_fold6(c)
            u_wait_send = None
            with _scope("u_ag"):
                if pipe_u:
                    u_finish()
                    padu = S["pad_u"]
                else:
                    u_live_fn = (
                        (lambda m: owner_live(m))
                        if (not coll.pair_ag or u_gate)
                        else None
                    )
                    padu, u_wait_send = coll.all_gather(
                        "u",
                        u_dst,
                        me,
                        live=u_live_fn,
                        src_in_pad=bool(u_in_pad or _alias_u_padu(c)),
                        defer_send=True,
                    )
                if c.combine_loop and R % 16 == 0:

                    def _store_u16(r0, raw16):
                        r_ok16 = (
                            r0 + jax.lax.broadcasted_iota(jnp.int32, (16, 1), 0)
                        ) < n_live
                        u_out = jnp.where(r_ok16, _unpack_u(raw16, c), 0.0).astype(bf16)
                        if lhs_3d:
                            for d in range(He // Hl):
                                S["lhs"][d, pl.ds(r0, 16)] = u_out[
                                    :, d * Hl : (d + 1) * Hl
                                ]
                        else:
                            S["lhs"][pl.ds(r0, 16), pl.ds(0, He)] = u_out

                    if Rc % 16 == 0:

                        def u_ag_chunk16(ch, carry_):
                            r0 = pl.multiple_of(ch * 16, 16)
                            d = (ch * 16) // Rc
                            sub = pl.multiple_of((ch * 16) % Rc, 16)
                            r_ok16 = (
                                r0 + jax.lax.broadcasted_iota(jnp.int32, (16, 1), 0)
                            ) < n_live
                            _unpack_u_to_lhs(
                                padu.at[rob(d), pl.ds(sub, 16)],
                                S["lhs"],
                                r0,
                                r_ok16,
                                c,
                            )
                            return carry_

                        jax.lax.fori_loop(0, R // 16, u_ag_chunk16, 0)
                    elif Rc == 8:

                        def u_ag_pair8(ch, carry_):
                            r0 = pl.multiple_of(ch * 16, 16)
                            r_ok16 = (
                                r0 + jax.lax.broadcasted_iota(jnp.int32, (16, 1), 0)
                            ) < n_live
                            _unpack_u_pair8_to_lhs(
                                padu.at[rob(2 * ch)],
                                padu.at[rob(2 * ch + 1)],
                                S["lhs"],
                                r0,
                                r_ok16,
                                c,
                            )
                            return carry_

                        jax.lax.fori_loop(0, R // 16, u_ag_pair8, 0)
                    else:
                        if u_fold4:
                            S["xfull"][:, pl.ds(0, u_w)] = jnp.concatenate(
                                [
                                    jnp.concatenate(
                                        [
                                            padu[rob(d)][:4, :],
                                            padu[rob(d)][4:, :],
                                        ],
                                        axis=1,
                                    )
                                    for d in range(c.tp)
                                ],
                                axis=0,
                            )
                        elif u_fold6:
                            S["xfull"][:, pl.ds(0, u_w)] = jnp.concatenate(
                                [
                                    _unfold_u6_from_8x768_ranks(
                                        [
                                            padu[rob(d), :, pl.ds(off, 768)]
                                            for d in range(c.tp)
                                        ]
                                    )
                                    for off in (0, 768)
                                ],
                                axis=1,
                            )
                        else:
                            S["xfull"][:, pl.ds(0, u_w)] = jnp.concatenate(
                                [padu[rob(d)] for d in range(c.tp)], axis=0
                            )

                        def u_ag_xfull16(ch, carry_):
                            r0 = pl.multiple_of(ch * 16, 16)
                            _store_u16(r0, S["xfull"][pl.ds(r0, 16), pl.ds(0, u_w)])
                            return carry_

                        jax.lax.fori_loop(0, R // 16, u_ag_xfull16, 0)
                else:
                    if u_fold4:
                        upk = jnp.concatenate(
                            [
                                jnp.concatenate(
                                    [padu[rob(d)][:4, :], padu[rob(d)][4:, :]],
                                    axis=1,
                                )
                                for d in range(c.tp)
                            ],
                            axis=0,
                        )
                    elif u_fold6:
                        upk = jnp.concatenate(
                            [
                                _unfold_u6_from_8x768_ranks(
                                    [
                                        padu[rob(d), :, pl.ds(off, 768)]
                                        for d in range(c.tp)
                                    ]
                                )
                                for off in (0, 768)
                            ],
                            axis=1,
                        )
                    else:
                        upk = jnp.concatenate(
                            [padu[rob(d)] for d in range(c.tp)], axis=0
                        )
                    r_ok = jax.lax.broadcasted_iota(jnp.int32, (R, 1), 0) < n_live
                    u_out = jnp.where(r_ok, _unpack_u(upk, c), 0.0).astype(bf16)
                    if lhs_3d:
                        for d in range(He // Hl):
                            S["lhs"][d] = u_out[:, d * Hl : (d + 1) * Hl]
                    else:
                        S["lhs"][:, pl.ds(0, He)] = u_out
        else:
            # u all-gather, pipelined by owner: the unpool pass loads a row tile once
            # its owners' rows have landed (each owner signals its own semaphore)
            u_osems = S["uag_osems"]
            # an owner block off an 8-row boundary cannot be one HBM DMA window: send
            # it row by row (the waits below take one DMA each)
            if Rc % 8 == 0:
                u_parts = [
                    (
                        S["u_send"],
                        S["pad_u"].at[pl.ds(pl.multiple_of(me * Rc, 8), Rc)],
                    )
                ]
            else:
                u_parts = [
                    (
                        S["u_send"].at[pl.ds(r, 1)],
                        S["pad_u"].at[pl.ds(me * Rc + r, 1)],
                    )
                    for r in range(Rc)
                ]

            @pl.when(my_live)
            def _():
                for src, dst in u_parts:
                    pltpu.make_async_copy(src, dst, u_osems.at[me]).start()
                    for d in range(1, c.tp):
                        pltpu.make_async_remote_copy(
                            src_ref=src,
                            dst_ref=dst,
                            send_sem=S["tc_ssems"].at[_TC["u"]],
                            recv_sem=u_osems.at[me],
                            device_id=(coll._peer(d),),
                        ).start()

            def u_ready(t):

                def wait_owner(o):
                    def wait():
                        src, dst = u_parts[0]
                        for _ in u_parts:
                            pltpu.make_async_copy(src, dst, u_osems.at[o]).wait()

                    pl.when(o * Rc < n_live)(wait)

                if RT % Rc == 0:
                    for j in range(RT // Rc):
                        wait_owner(t * (RT // Rc) + j)
                elif Rc % RT == 0:
                    pl.when((t * RT) % Rc == 0)(lambda: wait_owner(t * RT // Rc))
                else:
                    # owners whose rows tile t is the first to touch
                    first = jnp.where(t == 0, 0, (t * RT - 1) // Rc + 1)
                    last = ((t + 1) * RT - 1) // Rc
                    for j in range(RT // Rc + 2):
                        pl.when(first + j <= last)(lambda j=j: wait_owner(first + j))

            def unpool_tile(rows, t, v):
                u = jnp.where(tile_live(t), _unpack_bf16x2(v[0][...]), 0.0)
                S["lhs"][rows, pl.ds(0, He)] = u.astype(bf16)
                return []

            with _scope("u_ag"):
                tile_pass(
                    [(lambda rows: S["pad_u"].at[rows], S["utile"])],
                    unpool_tile,
                    ready=[u_ready],
                )

            @pl.when(my_live)
            def _():
                for d in range(1, c.tp):
                    for src, dst in u_parts:
                        rcopy(src, dst, coll._peer(d), "u").wait_send()

        with _scope("unpool_mv"):
            mv_tiled(l, "wunpool", nxt, smr)

        if vpads:
            f_fold = bool(c.fold_f and nxt is not None)
            f_slot = (
                me if (coll.can_pair_fold if f_fold else coll.pair_ag >= 1) else tp_rank
            )
            if hl_compact_e8m0(c, for_rs=False):
                assert not c.pipe_ag
                _for_hl_write_blocks(
                    hl_compact_tail_row(c),
                    lambda r0, m_b: _pack_hl_ref_strips(
                        S["pad_f"].at[f_slot],
                        lambda rs_s: (
                            S["acc"][rs_s, pl.ds(0, Hl)].astype(bf16).astype(f32)
                        ),
                        r0,
                        m_b,
                        c,
                        for_rs=False,
                        n_live=n_live,
                    ),
                )
            elif c.combine_loop and (R > 64 or (R >= 32 and coll_fp8_mode(c) >= 1)):

                def _tile(rs, t):
                    packed = _pack_hl(
                        S["acc"][rs, pl.ds(0, Hl)].astype(bf16).astype(f32),
                        c,
                        for_rs=False,
                    )
                    if c.pipe_ag:
                        S["f_send"][rs] = packed
                        hag_start("f", S["f_send"], S["pad_f"], t, S["fag_tsems"])
                    else:
                        S["pad_f"][f_slot, rs] = packed

                vpads_tiles(_tile)
            else:
                assert not c.pipe_ag
                S["pad_f"][f_slot] = _pack_hl(
                    S["acc"][:, pl.ds(0, Hl)].astype(bf16).astype(f32),
                    c,
                    for_rs=False,
                )
            if c.pipe_ag:
                pass  # sent per tile above
            elif f_fold:
                coll.all_gather_blocks_start(
                    "f", S["pad_f"].at[f_slot], tp_rank, S["f_rsems"], src_in_pad=True
                )
            else:
                with _scope("f_ag"):
                    coll.all_gather(
                        "f", S["pad_f"].at[f_slot], tp_rank, src_in_pad=True
                    )
            if u_wait_send is not None:
                u_wait_send()
        else:

            def f_tile(rows, t):
                f = S["acc"][rows, pl.ds(0, Hl)].astype(bf16).astype(f32)
                S["f_send"][rows] = _pack_bf16x2(f)
                # pipelined all-gather: the ffn residual pass waits per row tile
                ag_tile_start("f", S["f_send"], S["pad_f"], tp_rank, t, S["fag_tsems"])

            for_tiles(f_tile)

    if defer_y_send:
        # Under y_stripe_pipe, y_n_stripes * y_r_str == Rc rows share tc_ssems["y"],
        # so one Rc-row y_block_cp wait_send per live peer drains all of its stripes.
        for d in range(1, c.tp):
            peer = coll._peer(d)
            pl.when(owner_live(peer))(y_block_cp(peer).wait_send)
