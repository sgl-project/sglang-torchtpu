# SPDX-License-Identifier: Apache-2.0
"""Untiled MoE of the decode megakernel: routing, the expert loop and the combine."""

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
    for_layer_experts,
    for_layer_experts_flat,
)
from sglang_tpu.megakernels.muse_megakernel.common.dots import (
    _fp4_blockdiag_dot,
    _fp4_dot,
    _fp4_qblock_ffn,
    _fp4_qblock_ffn_staged,
    _fp4_qblock_w2_tiles,
    _fp4_qblock_w13,
    _fp4_qblock_w13_packed,
    _fp8_dot,
    _nocomp_ffn,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _add_lane_sq,
    _rms,
    _topk_by_rank,
    _topk_iter,
    _topk_xpose,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _add_unpacked_y_tiles,
    _finish_combine_row,
    _pack_bf16x2,
    _pack_y,
    _pack_y_staged,
    _pack_y_tiles,
    _unpack_bf16x2,
    _unpack_y,
    untiled_few_fold,
    untiled_u_fold,
    untiled_y_chip_perm,
    y_block_of_rank,
    y_rank_of_block,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    compact_buckets,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    tp_unstrided_scales,
)
from sglang_tpu.megakernels.muse_megakernel.common.trace import (
    _scope,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp.ctx import KernelCtx


def unique_experts(k: KernelCtx, ids_list, l):
    """Distinct experts of the live rows' slots, in first-use order, into ``uniq`` (SMEM),

    with each expert's (row, slot) pairs grouped in ``perm``.
    """
    K = k.K
    Rc = k.Rc
    S = k.S
    blk_owner = k.blk_owner
    c = k.c
    n_live = k.n_live
    route_tiled = k.route_tiled
    unique_experts_vec = k.unique_experts_vec
    y_block = k.y_block
    if c.vec_route:
        # row-tiled steps route from ids_v, which their top-k fills tile by tile
        return route_tiled() if c.row_tile else unique_experts_vec(ids_list)
    S["ids_v"][:, 0:K] = jnp.concatenate(ids_list, axis=1)
    cp = pltpu.make_async_copy(S["ids_v"], S["ids_s"], S["ids_sem"].at[0])
    cp.start()
    cp.wait()
    stamp = l + 1  # "seen" is cleared once per call; one stamp per layer

    def count(slot, n):
        e = S["ids_s"][slot // K, slot % K]
        new = S["seen"][e] != stamp

        @pl.when(new)
        def _():
            S["seen"][e] = stamp
            S["uniq"][n] = e
            S["ex_of"][e] = n
            S["ex_cnt"][n] = 0

        u = S["ex_of"][e]
        S["ex_cnt"][u] = S["ex_cnt"][u] + 1
        return n + new.astype(jnp.int32)

    if y_block:
        # rows owner block by owner block (own rows last): uniq comes out grouped by
        # the block that first uses each expert, and blk_end[b] closes block b's group
        chip_perm = untiled_y_chip_perm(c)
        n_u = 0
        for b in range(c.tp):
            row0 = y_block_of_rank(blk_owner(b), chip_perm) * Rc
            n_u = jax.lax.fori_loop(
                row0 * K,
                (row0 + jnp.clip(n_live - row0, 0, Rc)) * K,
                count,
                n_u,
            )
            S["blk_end"][b] = n_u
    else:
        n_u = jax.lax.fori_loop(0, n_live * K, count, 0)

    def offsets(u, off):
        S["ex_off"][u] = off
        S["ex_pos"][u] = off
        return off + S["ex_cnt"][u]

    jax.lax.fori_loop(0, n_u, offsets, 0)

    def place(slot, carry):
        u = S["ex_of"][S["ids_s"][slot // K, slot % K]]
        p = S["ex_pos"][u]
        S["perm"][p] = slot
        S["ex_pos"][u] = p + 1
        return carry

    jax.lax.fori_loop(0, n_live * K, place, 0)
    return n_u


def moe(
    k: KernelCtx,
    l,
    ffn_in32,
    sm,
    kind,
    nxt,
    pool_router=None,
    on_u_ag_flight=None,
):
    """pool_router(): (pooled, logits) from a fold, instead of from ffn_in32.

    Returns the ffn branch, or with fold_f and a next layer None: its
    all-gather is in flight (the next layer's fold_qkvg consumes it).
    """
    F = k.F
    He = k.He
    Hl = k.Hl
    Il = k.Il
    K = k.K
    R = k.R
    Rc = k.Rc
    S = k.S
    blk_owner = k.blk_owner
    c = k.c
    coll = k.coll
    divmod_nn = k.divmod_nn
    group_lo = k.group_lo
    kind_layers = k.kind_layers
    layer_ex = k.layer_ex
    me = k.me
    n_live = k.n_live
    rget = k.rget
    row_live = k.row_live
    single_row = k.single_row
    tp_rank = k.tp_rank
    unique_experts = k.unique_experts
    unique_experts_start = k.unique_experts_start
    ws = k.ws
    y_1phase = k.y_1phase
    y_block = k.y_block
    yw = k.yw
    Ep = c.n_experts_padded
    chip_perm = untiled_y_chip_perm(c)
    bof = functools.partial(y_block_of_rank, chip_perm=chip_perm)
    rob = functools.partial(y_rank_of_block, chip_perm=chip_perm)
    # Allow wunpool (2 tiles) and the next layer's first 2 wqkvg tiles to prefetch during
    # pool_router_fold + routing while HBM is idle before expert DMAs; hold only later
    # refills until after u_ag's remote copies are started so local HBM DMAs neither
    # compete with expert slabs nor head-of-line block u_ag in the DMA queue.
    ws.hold = ws.T + 2
    pool_slot = me if coll.pair_ag >= 1 else tp_rank
    o_finish = None
    if pool_router is not None:
        pr = pool_router()
        if len(pr) == 3:
            pooled, logits, o_finish = pr
        else:
            pooled, logits = pr
        S["pad_pool"][pool_slot] = _pack_bf16x2(pooled)
        pool_relay, pool_wait_recv, pool_wait_send = coll.all_gather_staged_start(
            "pool", S["pad_pool"].at[pool_slot], tp_rank, src_in_pad=True
        )
    else:
        ffn_in = ffn_in32.astype(jnp.bfloat16)
        # pooler (column-parallel by TP rank) first: its gather flies during routing
        with _scope("pool_mv"):
            pooled = (
                ws.mv(ffn_in, l, "wpool", nxt, sm=sm)
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
        S["pad_pool"][pool_slot] = _pack_bf16x2(pooled)
        pool_relay, pool_wait_recv, pool_wait_send = coll.all_gather_staged_start(
            "pool", S["pad_pool"].at[pool_slot], tp_rank, src_in_pad=True
        )
        # router: one bf16 pass (as torch_tpu's DEFAULT-precision fp32 F.linear)
        with _scope("router_mv"):
            logits = ws.mv(ffn_in32, l, "wrouter", nxt) * c.router_mult
    with _scope("topk"):
        sc = jax.nn.sigmoid(logits)
        # padded lanes carry a -1e30 bias, so they are never selected
        bias = sm[SMALL["expert_bias"] : SMALL["expert_bias"] + 1, :Ep]
        if c.topk_xpose and c.topk_iter and 8 <= R <= LANE and R % 8 == 0:
            ids_full, wsel_full = _topk_xpose(sc, bias, K, c.router_eps, c.route_scale)
            ids_list = [ids_full[:, j : j + 1] for j in range(K)]
            wsel = wsel_full[:, :K]
        else:
            if c.topk_iter:
                ids_list, picks = _topk_iter(sc + bias, K)
            else:
                ids_list, picks = _topk_by_rank(sc + bias, K, n_live, S["rank"])
            wsel = jnp.concatenate(
                [jnp.sum(jnp.where(p, sc, 0.0), axis=1, keepdims=True) for p in picks],
                axis=1,
            )
            wsel = (
                wsel
                / (jnp.sum(wsel, axis=1, keepdims=True) + c.router_eps)
                * c.route_scale
            )  # [R, K]
    early_prol = bool(
        c.vec_route and not c.row_tile and R >= 8 and R * K <= LANE and k.NBR == 1
    )
    n_u_box = [None]

    def _emit_wk_and_zero():
        # Overlap wk_s broadcast and ysend zeroing behind the route_v -> route_s SMEM DMA
        # and pool_ag ICI flight instead of placing them on the critical path later.
        wk = jnp.concatenate(
            [wsel[:, k_ : k_ + 1][:, :, None] for k_ in range(K)], axis=1
        )  # [R, K, 1]
        S["wk_s"][...] = jnp.broadcast_to(wk, (R, K, LANE))

        @pl.when(n_live < R)
        def _zero_ysend():
            S["ysend"][...] = jnp.zeros((R, K, yw), jnp.uint32)

    finish_route = None
    if not early_prol:
        with _scope("unique_experts"):
            if c.vec_route and not c.row_tile:
                finish_route = unique_experts_start(ids_list)
            else:
                n_u_box[0] = unique_experts(ids_list, l)
        _emit_wk_and_zero()
        if finish_route is not None:
            with _scope("unique_experts"):
                n_u_box[0] = finish_route()
            finish_route = None

    def kind_fns(kind):
        """(issue the first expert DMAs, run the expert loop) for one expert kind."""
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
        # scale slabs: e4m3 block scales (fp4) or bf16 (fp4 folded, fp8 channel)
        S13 = S["w13s"]
        S2 = S["w2s"]
        pack = FP4_PACK if kind == "fp4" else 4
        kw13, kw2 = He // pack, Il // pack
        unstrided_s = tp_unstrided_scales(c)
        s13_rows = He // (c.qblock or FP4_GROUP) if kind == "fp4" else 2
        s2_rows = Il // (c.qblock or FP4_GROUP) if kind == "fp4" else 2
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
        parts_spec = (
            (W13, S["w13_sems"], kw13, 2 * Il, False),
            (
                S13,
                S["w13_sems"] if one_sem else S["w13s_sems"],
                s13_rows,
                2 * Il,
                True,
            ),
            (W2, S["w13_sems"] if one_sem else S["w2_sems"], kw2, He, False),
            (
                S2,
                S["w13_sems"] if one_sem else S["w2s_sems"],
                s2_rows,
                He,
                True,
            ),
        )

        def slab_copy(refs, off, e, slot, j):
            dst, sem, rows_, cols, is_scale = parts_spec[j]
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

        def expert_dmas(refs, i, slot, e=None, off=None):
            """The four slab DMAs of distinct expert ``i`` into ``slot``, from one layer's refs

            (``off``: the layer's index in stacked refs).
            """
            e = rget("uniq", i) if e is None else e
            for j in range(4):
                slab_copy(refs, off, e, slot, j).start()

        for_layer = functools.partial(
            for_layer_experts, l, kind, layer_ex, kind_layers, group_lo
        )
        for_layer_flat = functools.partial(
            for_layer_experts_flat, l, kind, layer_ex, kind_layers, group_lo
        )

        def start_expert(i, slot):
            # expert id read before the walk: one SMEM load instead of one per leaf
            e = rget("uniq", i)
            for_layer(lambda refs, off: expert_dmas(refs, i, slot, e, off))

        def wait_expert(slot, parts=(0, 1, 2, 3)):
            if one_sem:
                if 0 not in parts:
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
            for j in parts:
                slab_copy(trefs, toff, 0, slot, j).wait()

        def _slot_mod(x):
            if nslot & (nslot - 1) == 0:
                return jnp.bitwise_and(x, nslot - 1)
            return x % nslot

        def _slot_inc(sl, step=1):
            if nslot & (nslot - 1) == 0:
                return jnp.bitwise_and(sl + step, nslot - 1)
            nxt_sl = sl + step
            return jnp.where(nxt_sl >= nslot, nxt_sl - nslot, nxt_sl)

        def issue_experts(lo, hi, slot0=None, uniq_fn=None):
            """Distinct experts [lo, hi) in one walk; the leaf is a small loop (code size:

            one set of descriptors per leaf).
            """
            s0 = _slot_mod(lo) if slot0 is None else slot0
            get_u = (lambda t: rget("uniq", t)) if uniq_fn is None else uniq_fn

            def leaf(refs, off):
                def one(t, sl):
                    expert_dmas(refs, t, sl, e=get_u(t), off=off)
                    return _slot_inc(sl, 1)

                jax.lax.fori_loop(lo, hi, one, s0)

            for_layer(leaf)

        def s13_fp8_row(slot):
            if unstrided_s:
                return S13[slot, 0, 0:1, pl.ds(0, 2 * Il)].astype(jnp.float32)
            return S13[slot, 0:1, pl.ds(0, 2 * Il)].astype(jnp.float32)

        def s2_fp8_row(slot):
            if unstrided_s:
                return jax.lax.bitcast_convert_type(
                    S2[slot, 0:1, :] << jnp.uint32(16), jnp.float32
                )
            return S2[slot, 0:1, :].astype(jnp.float32)

        # pairs: even iterations issue two experts per layer walk (prefetch 1-2 deep, 2-3
        # right after the issue): half the walks
        pairs = c.ex_issue_pairs and nslot >= 4
        # ex_pair: the few-row (or unsplit) loop keeps one compact bucket, so pair arms add
        # little code
        use_pair = c.ex_pair and kind == "fp4" and c.compact_rows > 0
        # Full-ring wait-then-end-refill for paired QBLOCK FP4 experts: prefilling all
        # nslot slots (6 FP4 experts = 19.2 MiB in flight vs 4 = 12.8 MiB) and issuing
        # replacements right after W2 eliminates the top-of-loop DMA-vs-W13 alias bubble
        # while overlapping DMA issue with W2's tail and _pack_y_tiles + scatter.
        use_uniform_issue = bool(one_sem and use_pair and pairs)
        pdepth = nslot if use_uniform_issue else (nslot - 2 if pairs else depth)
        if use_pair and c.split_rows and c.split_rows not in compact_buckets(c):
            raise ValueError(
                f"ex_pair: split_rows {c.split_rows} is not a compact bucket"
            )

        def issue_one_direct(t, sl):
            n_u = n_u_box[0]
            e = rget("uniq", jnp.minimum(t, jnp.maximum(n_u - 1, 0)))

            def _leaf1(refs, off):
                for j in range(4):
                    slab_copy(refs, off, e, sl, j).start()

            for_layer_flat(t < n_u, _leaf1)

        def issue_two_direct(t0, sl0, sl1):
            n_u = n_u_box[0]
            n_clamp = jnp.maximum(n_u - 1, 0)
            e0 = rget("uniq", jnp.minimum(t0, n_clamp))
            e1 = rget("uniq", jnp.minimum(t0 + 1, n_clamp))

            def _leaf0(refs, off):
                for j in range(4):
                    slab_copy(refs, off, e0, sl0, j).start()

            def _leaf1(refs, off):
                for j in range(4):
                    slab_copy(refs, off, e1, sl1, j).start()

            for_layer_flat(t0 < n_u, _leaf0)
            for_layer_flat((t0 + 1) < n_u, _leaf1)

        def do_prologue(uniq_fn=None):
            n_u = n_u_box[0]
            get_u = (lambda t: rget("uniq", t)) if uniq_fn is None else uniq_fn
            if use_uniform_issue:

                def _issue_prologue():
                    es_p = [get_u(jnp.minimum(t, n_u - 1)) for t in range(pdepth)]

                    def _p_unrolled(refs, off):
                        for t in range(pdepth):

                            @pl.when(t < n_u)
                            def _(e=es_p[t], sl=t):
                                for j in range(4):
                                    slab_copy(refs, off, e, sl, j).start()

                    for_layer(_p_unrolled)

                pl.when(n_u > 0)(_issue_prologue)
                return
            issue_experts(
                0, jnp.minimum(pdepth, n_u), slot0=jnp.int32(0), uniq_fn=get_u
            )

        # only the split expert loop has one group per owner block
        group_end_send = bool(
            c.y_send_group_end and y_block and c.split_rows and kind == "fp4"
        )

        def ebody(i, carry, part=None, slot=None, cnt_in=None):
            n_u = n_u_box[0]
            sl = _slot_mod(i) if slot is None else slot
            if use_uniform_issue:
                with _scope("ex_wait"):
                    wait_expert(sl, (0, 1, 2, 3))
            else:
                if pairs:
                    s_iss = _slot_inc(sl, pdepth)
                    pl.when((jnp.bitwise_and(i, 1) == 0) & (i + pdepth < n_u))(
                        lambda: issue_experts(
                            i + pdepth, jnp.minimum(i + pdepth + 2, n_u), slot0=s_iss
                        )
                    )
                else:

                    @pl.when(i + depth < n_u)
                    def _():
                        start_expert(i + depth, _slot_inc(sl, depth))

                # split: the w2 slabs land behind w13 (FIFO), so bd_w13 starts before they do
                with _scope("ex_wait"):
                    wait_expert(sl, (0, 1, 2, 3) if one_sem else (0, 1))

            def w2_wait():
                if one_sem:
                    return
                with _scope("ex_wait"):
                    wait_expert(sl, (2, 3))

            # QBLOCK fp4 arms wait for w2 up front (a mid-arm DMA wait is a scheduling
            # barrier that drains the MXU) and run _fp4_qblock_ffn
            q_ffn = bool(c.qblock and kind == "fp4")

            def qb_ffn(xc):
                ffn = _nocomp_ffn if c.ex_nocomp else _fp4_qblock_ffn
                return ffn(
                    xc,
                    W13.at[sl],
                    S["w13s"].at[sl],
                    W2.at[sl],
                    S["w2s"].at[sl],
                    He,
                    Il,
                    c.qblock,
                )

            e = rget("uniq", i)

            def gather_x_base(ps_):
                rows_ = [divmod_nn(p, K)[0] for p in ps_]
                if c.xfull_packed:
                    packed = jnp.concatenate(
                        [S["xfull"][pl.ds(r, 1), :] for r in rows_], axis=0
                    )
                    return _unpack_bf16x2(packed).astype(jnp.bfloat16)
                return jnp.concatenate(
                    [S["xfull"][pl.ds(r, 1), :] for r in rows_], axis=0
                ).astype(jnp.bfloat16)

            def full_expert():
                with _scope("full_expert"):
                    full_expert_()

            def busy_bucket(nrows):
                off, cnt = rget("ex_off", i), rget("ex_cnt", i)
                use_staged = (
                    q_ffn
                    and not c.ex_nocomp
                    and nrows >= 16
                    and nrows % 16 == 0
                    and nrows <= 2 * R
                    and S["xpack"].shape[1] >= He
                )
                if use_staged:
                    w2_wait()
                    xstage = S["xpack"].bitcast(jnp.bfloat16)
                    half = He // 2

                    def pair_at(j):
                        return divmod_nn(rget("perm", off + jnp.minimum(j, cnt - 1)), K)

                    stream_gather = nrows <= 32 and (
                        (half % c.qblock == 0)
                        if c.xfull_packed
                        else (He % c.qblock == 0)
                    )
                    if stream_gather:
                        rk_all = [pair_at(j) for j in range(nrows)]

                        def gather_x_fn(kk, block):
                            if c.xfull_packed:
                                if kk >= half:
                                    return None
                                los = []
                                for s0 in range(0, nrows, 16):
                                    w = jnp.concatenate(
                                        [
                                            S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                            for r, _ in rk_all[s0 : s0 + 16]
                                        ],
                                        axis=0,
                                    )
                                    lo = jax.lax.bitcast_convert_type(
                                        w << 16, jnp.float32
                                    ).astype(jnp.bfloat16)
                                    hi = jax.lax.bitcast_convert_type(
                                        w & jnp.uint32(0xFFFF0000), jnp.float32
                                    ).astype(jnp.bfloat16)
                                    xstage[pl.ds(s0, 16), pl.ds(kk, block)] = lo
                                    xstage[pl.ds(s0, 16), pl.ds(half + kk, block)] = hi
                                    los.append(lo)
                                return (
                                    los[0]
                                    if len(los) == 1
                                    else jnp.concatenate(los, axis=0)
                                )
                            xs = []
                            for s0 in range(0, nrows, 16):
                                xb16 = jnp.concatenate(
                                    [
                                        S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                        for r, _ in rk_all[s0 : s0 + 16]
                                    ],
                                    axis=0,
                                ).astype(jnp.bfloat16)
                                xstage[pl.ds(s0, 16), pl.ds(kk, block)] = xb16
                                xs.append(xb16)
                            return (
                                xs[0] if len(xs) == 1 else jnp.concatenate(xs, axis=0)
                            )

                        amax = _fp4_qblock_ffn_staged(
                            xstage,
                            W13.at[sl],
                            S["w13s"].at[sl],
                            W2.at[sl],
                            S["w2s"].at[sl],
                            nrows,
                            He,
                            Il,
                            c.qblock,
                            compute_amax=bool(c.y_quant),
                            gather_x_fn=gather_x_fn,
                        )
                        with _scope("ex_scatter"):
                            for s0 in range(0, nrows, 16):
                                am16 = amax[s0 : s0 + 16] if amax is not None else None
                                yp16 = _pack_y_staged(xstage, s0, 16, He, c, amax=am16)
                                for j, (r, kk) in enumerate(rk_all[s0 : s0 + 16]):
                                    S["ysend"].at[r][pl.ds(kk, 1), :] = yp16[j : j + 1]
                        return

                    def gather_step(t, carry_):
                        s0 = pl.multiple_of(t * 16, 16)
                        rk16 = [pair_at(s0 + j) for j in range(16)]
                        if c.xfull_packed:
                            u_step = min(half, 1024)
                            for c0 in range(0, half, u_step):
                                w = jnp.concatenate(
                                    [
                                        S["xfull"][pl.ds(r, 1), pl.ds(c0, u_step)]
                                        for r, _ in rk16
                                    ],
                                    axis=0,
                                )
                                xstage[pl.ds(s0, 16), pl.ds(c0, u_step)] = (
                                    jax.lax.bitcast_convert_type(
                                        w << 16, jnp.float32
                                    ).astype(jnp.bfloat16)
                                )
                                xstage[pl.ds(s0, 16), pl.ds(half + c0, u_step)] = (
                                    jax.lax.bitcast_convert_type(
                                        w & jnp.uint32(0xFFFF0000), jnp.float32
                                    ).astype(jnp.bfloat16)
                                )
                        else:
                            u_step = min(He, 1024)
                            for c0 in range(0, He, u_step):
                                xstage[pl.ds(s0, 16), pl.ds(c0, u_step)] = (
                                    jnp.concatenate(
                                        [
                                            S["xfull"][pl.ds(r, 1), pl.ds(c0, u_step)]
                                            for r, _ in rk16
                                        ],
                                        axis=0,
                                    ).astype(jnp.bfloat16)
                                )
                        return carry_

                    with _scope("ex_gather"):
                        jax.lax.fori_loop(0, nrows // 16, gather_step, 0)
                    _fp4_qblock_ffn_staged(
                        xstage,
                        W13.at[sl],
                        S["w13s"].at[sl],
                        W2.at[sl],
                        S["w2s"].at[sl],
                        nrows,
                        He,
                        Il,
                        c.qblock,
                        compute_amax=False,
                    )
                    with _scope("ex_scatter"):

                        def pack_step(t, carry_):
                            s0 = pl.multiple_of(t * 16, 16)
                            yp16 = _pack_y_staged(xstage, s0, 16, He, c)
                            for j in range(16):
                                r, kk = pair_at(s0 + j)
                                S["ysend"].at[r][pl.ds(kk, 1), :] = yp16[j : j + 1]
                            return carry_

                        jax.lax.fori_loop(0, nrows // 16, pack_step, 0)
                    return

                ps_ = [
                    rget("perm", off + jnp.minimum(j, cnt - 1)) for j in range(nrows)
                ]
                rk = [divmod_nn(p, K) for p in ps_]
                if q_ffn:
                    w2_wait()
                    if (
                        not c.ex_nocomp
                        and nrows in (4, 8)
                        and (He // 2) % c.qblock == 0
                    ):

                        def gather_small(kk, block):
                            if c.xfull_packed:
                                w = jnp.concatenate(
                                    [
                                        S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                        for r, _ in rk
                                    ],
                                    axis=0,
                                )
                                lo = jax.lax.bitcast_convert_type(
                                    w << 16, jnp.float32
                                ).astype(jnp.bfloat16)
                                hi = jax.lax.bitcast_convert_type(
                                    w & jnp.uint32(0xFFFF0000), jnp.float32
                                ).astype(jnp.bfloat16)
                                return lo, hi
                            return jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(kk, block)]
                                    for r, _ in rk
                                ],
                                axis=0,
                            ).astype(jnp.bfloat16)

                        yp = _pack_y(
                            _fp4_qblock_ffn(
                                None,
                                W13.at[sl],
                                S["w13s"].at[sl],
                                W2.at[sl],
                                S["w2s"].at[sl],
                                He,
                                Il,
                                c.qblock,
                                gather_x_fn=gather_small,
                            ),
                            c,
                        )
                    else:
                        with _scope("ex_gather"):
                            xc = gather_x_base(ps_)
                        yp = _pack_y(qb_ffn(xc), c)
                else:
                    with _scope("ex_gather"):
                        xc = gather_x_base(ps_)
                    cw13 = (
                        64
                        if c.ex_opt and c.fp4_chunk_words == 128
                        else c.fp4_chunk_words
                    )
                    if kind == "fp4":
                        gu = _fp4_dot(
                            xc,
                            W13.at[sl],
                            S["w13s"].at[sl],
                            He,
                            2 * Il,
                            cw13,
                            fast_bf16=c.ex_opt,
                            qblock=c.qblock,
                            via_fp8=c.ex_via_fp8,
                            n_tile=c.bd_n_tile,
                        )
                    else:
                        gu = _fp8_dot(
                            xc,
                            W13.at[sl],
                            s13_fp8_row(sl),
                            He,
                            2 * Il,
                            c.fp4_chunk_words,
                            fp8_lhs=(c.ex_lhs_fp8 >= 1),
                        )
                    gate, up = gu[:, :Il], gu[:, Il:]
                    h = (gate * jax.nn.sigmoid(gate) * up).astype(jnp.bfloat16)
                    w2_wait()
                    if kind == "fp4":
                        y = _fp4_dot(
                            h,
                            W2.at[sl],
                            S["w2s"].at[sl],
                            Il,
                            He,
                            min(Il // FP4_PACK, 64 if c.ex_opt else 16),
                            fast_bf16=c.ex_opt,
                            qblock=c.qblock,
                            via_fp8=c.ex_via_fp8,
                            n_tile=c.bd_n_tile,
                        )
                    else:
                        y = _fp8_dot(
                            h,
                            W2.at[sl],
                            s2_fp8_row(sl),
                            Il,
                            He,
                            min(Il // 4, 128 if c.ex_opt else 32),
                            fp8_lhs=(c.ex_lhs_fp8 >= 2),
                        )
                    yp = _pack_y(y, c)
                with _scope("ex_scatter"):
                    for j, p in enumerate(ps_):
                        r, k = divmod_nn(p, K)
                        S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]

            def full_expert_():
                if q_ffn:
                    w2_wait()
                    y = qb_ffn(x_full)
                else:
                    cw13 = (
                        64
                        if c.ex_opt and c.fp4_chunk_words == 128
                        else c.fp4_chunk_words
                    )
                    if kind == "fp4":
                        gu = _fp4_dot(
                            x_full,
                            W13.at[sl],
                            S["w13s"].at[sl],
                            He,
                            2 * Il,
                            cw13,
                            fast_bf16=c.ex_opt,
                            qblock=c.qblock,
                            via_fp8=c.ex_via_fp8,
                            n_tile=c.bd_n_tile,
                        )
                    else:
                        gu = _fp8_dot(
                            x_full,
                            W13.at[sl],
                            s13_fp8_row(sl),
                            He,
                            2 * Il,
                            c.fp4_chunk_words,
                            fp8_lhs=(c.ex_lhs_fp8 >= 1),
                        )
                    gate, up = gu[:, :Il], gu[:, Il:]
                    h = (gate * jax.nn.sigmoid(gate) * up).astype(jnp.bfloat16)
                    w2_wait()
                    if kind == "fp4":
                        y = _fp4_dot(
                            h,
                            W2.at[sl],
                            S["w2s"].at[sl],
                            Il,
                            He,
                            min(Il // FP4_PACK, 64 if c.ex_opt else 16),
                            fast_bf16=c.ex_opt,
                            qblock=c.qblock,
                            via_fp8=c.ex_via_fp8,
                            n_tile=c.bd_n_tile,
                        )
                    else:
                        y = _fp8_dot(
                            h,
                            W2.at[sl],
                            s2_fp8_row(sl),
                            Il,
                            He,
                            min(Il // 4, 128 if c.ex_opt else 32),
                            fp8_lhs=(c.ex_lhs_fp8 >= 2),
                        )
                # slot space: row r, slot k gets y[r] where ids[r, k] == e
                with _scope("ex_accum"):
                    S["ysend"][...] = jnp.where(
                        ids3 == e, _pack_y(y, c)[:, None, :], S["ysend"][...]
                    )

            def compact_expert(nrows):
                # one variant per row bucket: the expanded input and the scale work scale
                # with the rows; bucket rows past the expert's count repeat its last pair
                with _scope(f"ex_c{nrows}"):
                    bd_kc = c.blockdiag_kc
                    off = rget("ex_off", i)
                    cnt = rget("ex_cnt", i) if cnt_in is None else cnt_in
                    use_packed_c = (
                        q_ffn
                        and not c.ex_nocomp
                        and c.xfull_packed
                        and nrows <= 8
                        and He % (4 * c.qblock) == 0
                        and Il == 512
                    )
                    if use_packed_c:
                        w2_wait()
                        rs_c = [
                            divmod_nn(rget("perm", off + jnp.minimum(j, cnt - 1)), K)[0]
                            for j in range(nrows)
                        ]

                        def _gather_u32_c(u0, width, rs_=rs_c):
                            return jnp.concatenate(
                                [
                                    S["xfull"][pl.ds(r, 1), pl.ds(u0, width)]
                                    for r in rs_
                                ],
                                axis=0,
                            )

                        hs_c = _fp4_qblock_w13_packed(
                            _gather_u32_c,
                            W13.at[sl],
                            S["w13s"].at[sl],
                            He,
                            Il,
                            c.qblock,
                            nrows,
                        )
                        y_tiles_c, amax_c = _fp4_qblock_w2_tiles(
                            hs_c,
                            W2.at[sl],
                            S["w2s"].at[sl],
                            He,
                            Il,
                            c.qblock,
                            compute_amax=bool(c.y_quant),
                        )
                        yp = _pack_y_tiles(y_tiles_c, amax_c, c)
                        with _scope("ex_scatter"):
                            for j in range(nrows):
                                p = rget("perm", off + jnp.minimum(j, cnt - 1))
                                r, k = divmod_nn(p, K)
                                S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]
                        return
                    ps_ = [
                        rget("perm", off + jnp.minimum(j, cnt - 1))
                        for j in range(nrows)
                    ]
                    with _scope("ex_gather"):
                        xc = gather_x_base(ps_)
                    if q_ffn:
                        w2_wait()
                        yp = _pack_y(qb_ffn(xc), c)
                    else:
                        with _scope("bd_w13"):
                            gu = _fp4_blockdiag_dot(
                                xc,
                                W13.at[sl],
                                S["w13s"].at[sl],
                                He,
                                2 * Il,
                                bd_kc,
                                kperm=False,
                                qblock=c.qblock,
                                fp8_lhs=False,
                                n_tile=c.bd_n_tile,
                            )
                            gate, up = gu[:, :Il], gu[:, Il:]
                            h = (gate * jax.nn.sigmoid(gate) * up).astype(jnp.bfloat16)
                        w2_wait()
                        with _scope("bd_w2"):
                            yc = _fp4_blockdiag_dot(
                                h,
                                W2.at[sl],
                                S["w2s"].at[sl],
                                Il,
                                He,
                                bd_kc,
                                kperm=False,
                                qblock=c.qblock,
                                fp8_lhs=False,
                                n_tile=c.bd_n_tile,
                            )
                            yp = _pack_y(yc, c)
                    with _scope("ex_scatter"):
                        # a padded row repeats the last pair's row, so its write repeats that
                        # pair's identical write: no branch per row
                        for j, p in enumerate(ps_):
                            r, k = divmod_nn(p, K)
                            S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]

            def bd_chunks():
                with _scope("ex_bd"):
                    bd_kc = c.blockdiag_kc
                    off = rget("ex_off", i)
                    cnt = rget("ex_cnt", i) if cnt_in is None else cnt_in
                    use_packed_bd = (
                        q_ffn
                        and not c.ex_nocomp
                        and c.xfull_packed
                        and He % (4 * c.qblock) == 0
                        and Il == 512
                    )

                    def bd_step(ch, carry_):
                        if use_packed_bd:
                            pl.when(ch == 0)(w2_wait)
                            rs_b = [
                                divmod_nn(
                                    rget(
                                        "perm", off + jnp.minimum(ch * 8 + j, cnt - 1)
                                    ),
                                    K,
                                )[0]
                                for j in range(8)
                            ]

                            def _gather_u32_b(u0, width, rs_=rs_b):
                                return jnp.concatenate(
                                    [
                                        S["xfull"][pl.ds(r, 1), pl.ds(u0, width)]
                                        for r in rs_
                                    ],
                                    axis=0,
                                )

                            hs_b = _fp4_qblock_w13_packed(
                                _gather_u32_b,
                                W13.at[sl],
                                S["w13s"].at[sl],
                                He,
                                Il,
                                c.qblock,
                                8,
                            )
                            y_tiles_b, amax_b = _fp4_qblock_w2_tiles(
                                hs_b,
                                W2.at[sl],
                                S["w2s"].at[sl],
                                He,
                                Il,
                                c.qblock,
                                compute_amax=bool(c.y_quant),
                            )
                            yp = _pack_y_tiles(y_tiles_b, amax_b, c)
                            with _scope("ex_scatter"):
                                for j in range(8):
                                    p = rget(
                                        "perm", off + jnp.minimum(ch * 8 + j, cnt - 1)
                                    )
                                    r, k = divmod_nn(p, K)
                                    S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]
                            return carry_
                        ps_ = [
                            rget("perm", off + jnp.minimum(ch * 8 + j, cnt - 1))
                            for j in range(8)
                        ]
                        with _scope("ex_gather"):
                            xc = gather_x_base(ps_)
                        if q_ffn:
                            pl.when(ch == 0)(w2_wait)
                            yp = _pack_y(qb_ffn(xc), c)
                        else:
                            with _scope("bd_w13"):
                                gu = _fp4_blockdiag_dot(
                                    xc,
                                    W13.at[sl],
                                    S["w13s"].at[sl],
                                    He,
                                    2 * Il,
                                    bd_kc,
                                    kperm=False,
                                    qblock=c.qblock,
                                    fp8_lhs=False,
                                    n_tile=c.bd_n_tile,
                                )
                                gate, up = gu[:, :Il], gu[:, Il:]
                                h = (gate * jax.nn.sigmoid(gate) * up).astype(
                                    jnp.bfloat16
                                )
                            pl.when(ch == 0)(w2_wait)
                            with _scope("bd_w2"):
                                yc = _fp4_blockdiag_dot(
                                    h,
                                    W2.at[sl],
                                    S["w2s"].at[sl],
                                    Il,
                                    He,
                                    bd_kc,
                                    kperm=False,
                                    qblock=c.qblock,
                                    fp8_lhs=False,
                                    n_tile=c.bd_n_tile,
                                )
                                yp = _pack_y(yc, c)
                        with _scope("ex_scatter"):
                            for j, p in enumerate(ps_):
                                r, k = divmod_nn(p, K)
                                S["ysend"].at[r][pl.ds(k, 1), :] = yp[j : j + 1]
                        return carry_

                    jax.lax.fori_loop(0, (cnt + 7) // 8, bd_step, 0)

            if kind == "fp4" and c.compact_rows:
                cnt = rget("ex_cnt", i) if cnt_in is None else cnt_in
                # (upper count bound, variant) per bucket, picked by a compare tree
                # an expert has at most one pair per row: a bucket of R rows covers all
                buckets = compact_buckets(c)
                arms = [(b, functools.partial(compact_expert, b)) for b in buckets]
                if buckets[-1] < R:
                    if c.ex_bd_all:
                        arms.append((None, bd_chunks))
                    else:
                        lo_arm = buckets[-1]
                        if lo_arm < R:
                            if c.ex_opt and R <= 48:
                                bb_list = (
                                    (8, 16, 32)
                                    if q_ffn
                                    else (
                                        (8, 16, 24, 32)
                                        if c.ex_w2_stage
                                        else (16, 24, 32)
                                    )
                                )
                                for bb in bb_list:
                                    if lo_arm < bb < R:
                                        arms.append(
                                            (
                                                bb,
                                                functools.partial(busy_bucket, bb),
                                            )
                                        )
                                arms.append((None, functools.partial(busy_bucket, R)))
                            else:
                                arms.append((None, full_expert))
                else:
                    arms[-1] = (None, arms[-1][1])
                if part == "few" and use_pair:
                    arms = [(None, functools.partial(compact_expert, c.split_rows))]
                elif part is None and use_pair:
                    if min(R, c.n_req * c.rows_per_req) <= buckets[-1]:
                        arms = [(None, functools.partial(compact_expert, buckets[-1]))]
                    else:
                        # one compact bucket (the largest) before the busy arms
                        arms = [a for a in arms if a[0] is None or a[0] >= buckets[-1]]
                        arms[0] = (
                            arms[0][0],
                            functools.partial(compact_expert, buckets[-1]),
                        )
                elif part == "few":
                    arms = [
                        a for a in arms if a[0] is not None and a[0] <= c.split_rows
                    ]
                    arms[-1] = (None, arms[-1][1])
                elif part == "many":
                    arms = [a for a in arms if a[0] is None or a[0] > c.split_rows]

                def pick(arms):
                    if len(arms) == 1:
                        arms[0][1]()
                        return
                    mid = len(arms) // 2
                    jax.lax.cond(
                        cnt <= arms[mid - 1][0],
                        lambda: pick(arms[:mid]),
                        lambda: pick(arms[mid:]),
                    )

                pick(arms)
            elif kind == "fp8" and c.ex_opt and c.vec_route and R >= 16:
                cnt = rget("ex_cnt", i)
                if R <= 16:
                    jax.lax.cond(
                        cnt <= 8,
                        functools.partial(busy_bucket, 8),
                        full_expert,
                    )
                else:
                    jax.lax.cond(
                        cnt <= 8,
                        functools.partial(busy_bucket, 8),
                        lambda: jax.lax.cond(
                            cnt <= 16,
                            functools.partial(busy_bucket, 16),
                            full_expert,
                        ),
                    )
            else:
                full_expert()
            if use_uniform_issue:
                issue_one_direct(i + nslot, sl)
            return y_progress(i, 1, carry)

        track_y_end = bool(y_block and not group_end_send)

        def y_progress(i, n_new, carry):
            if track_y_end:
                # carry: (next owner block nb, cached blk_end[nb]). Guarding the inner
                # while_loop behind a register-only check skips the SMEM load and loop
                # entry on the ~85% of expert iterations that do not close a block.
                nb, next_end = carry

                def _advance():
                    def ready(st):
                        nb_, end_ = st
                        return (nb_ < c.tp - 1) & (end_ <= i + n_new)

                    def send_block(st):
                        nb_, _ = st
                        owner = blk_owner(nb_)
                        src_blk = bof(owner)
                        pl.when(src_blk * Rc < n_live)(
                            coll.block_copy(
                                "y", S["ysend"], owner, Rc, src_blk=src_blk
                            ).start
                        )
                        nxt_nb = nb_ + 1
                        return nxt_nb, rget("blk_end", jnp.minimum(nxt_nb, c.tp - 2))

                    return jax.lax.while_loop(ready, send_block, (nb, next_end))

                return jax.lax.cond(
                    (nb < c.tp - 1) & (next_end <= i + n_new),
                    _advance,
                    lambda: (nb, next_end),
                )
            return carry

        if use_pair and not (c.qblock and pairs):
            raise ValueError(
                "MKConfig.ex_pair needs qblock fp4 experts and paired expert DMA issue "
                f"(qblock={c.qblock}, ex_issue_pairs={c.ex_issue_pairs}, nslot={nslot})"
            )

        def pair_cap(part):
            return c.split_rows if part == "few" else compact_buckets(c)[-1]

        def pair_body(i, carry, part, slot=None, cnts_in=None):
            """Experts i and i + 1 in one arm; paired DMA refill runs after B.w2 once
            both slots are dead."""
            n_u = n_u_box[0]
            sl0 = _slot_mod(i) if slot is None else slot
            sl1 = _slot_inc(sl0, 1)
            s_iss = _slot_inc(sl0, pdepth)
            if use_uniform_issue:
                with _scope("ex_wait"):
                    wait_expert(sl0)
                    wait_expert(sl1)
            else:
                pl.when(i + pdepth < n_u)(
                    lambda: issue_experts(
                        i + pdepth, jnp.minimum(i + pdepth + 2, n_u), slot0=s_iss
                    )
                )
                with _scope("ex_wait"):
                    wait_expert(sl0)
                    wait_expert(sl1)
            offs = [rget("ex_off", i + j) for j in range(2)]
            cnts = (
                [rget("ex_cnt", i + j) for j in range(2)]
                if cnts_in is None
                else cnts_in
            )
            slots = (sl0, sl1)

            def arm(nrows):
                with _scope(f"ex_p{nrows}"):
                    if c.ex_nocomp:
                        for j in range(2):
                            slot_j = slots[j]
                            ps_ = [
                                rget("perm", offs[j] + jnp.minimum(r, cnts[j] - 1))
                                for r in range(nrows)
                            ]
                            rk = [divmod_nn(p, K) for p in ps_]
                            xc = gather_x_pair(rk)
                            y = _nocomp_ffn(
                                xc,
                                W13.at[slot_j],
                                S["w13s"].at[slot_j],
                                W2.at[slot_j],
                                S["w2s"].at[slot_j],
                                He,
                                Il,
                                c.qblock,
                            )
                            yp = _pack_y(y, c)
                            for r_i, (row_, k_) in enumerate(rk):
                                S["ysend"].at[row_][pl.ds(k_, 1), :] = yp[r_i : r_i + 1]
                        if use_uniform_issue:
                            issue_two_direct(i + nslot, sl0, sl1)
                        return
                    use_w13_packed = (
                        c.xfull_packed
                        and nrows <= 8
                        and He % (4 * c.qblock) == 0
                        and Il == 512
                    )
                    if use_w13_packed:
                        # Interleaved A.w13 -> B.w13 -> A.w2+pack -> B.w2+pack from packed
                        # u32 xfull strips (zero [nrows, He] live tensor) with deferred
                        # (r, k) decode at scatter to halve live scalars across W13.
                        hs_pair = []
                        for j in range(2):
                            off_j, cnt_j = offs[j], cnts[j]
                            rs_j = [
                                divmod_nn(
                                    rget("perm", off_j + jnp.minimum(r, cnt_j - 1)), K
                                )[0]
                                for r in range(nrows)
                            ]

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
                                )
                            )
                        for j in range(2):
                            y_tiles, amax_j = _fp4_qblock_w2_tiles(
                                hs_pair[j],
                                W2.at[slots[j]],
                                S["w2s"].at[slots[j]],
                                He,
                                Il,
                                c.qblock,
                                compute_amax=bool(c.y_quant),
                            )
                            if j == 1 and use_uniform_issue:
                                issue_two_direct(i + nslot, sl0, sl1)
                            yp = _pack_y_tiles(y_tiles, amax_j, c)
                            off_j, cnt_j = offs[j], cnts[j]
                            for r_i in range(nrows):
                                p = rget("perm", off_j + jnp.minimum(r_i, cnt_j - 1))
                                row_, k_ = divmod_nn(p, K)
                                S["ysend"].at[row_][pl.ds(k_, 1), :] = yp[r_i : r_i + 1]
                        return
                    rks = []
                    hs_pair = []
                    for j in range(2):
                        slot_j = slots[j]
                        ps_ = [
                            rget("perm", offs[j] + jnp.minimum(r, cnts[j] - 1))
                            for r in range(nrows)
                        ]
                        rk = [divmod_nn(p, K) for p in ps_]
                        rks.append(rk)
                        hs_pair.append(
                            _fp4_qblock_w13(
                                gather_x_pair(rk),
                                W13.at[slot_j],
                                S["w13s"].at[slot_j],
                                He,
                                Il,
                                c.qblock,
                            )
                        )
                    for j in range(2):
                        slot_j = slots[j]
                        y_tiles, amax_j = _fp4_qblock_w2_tiles(
                            hs_pair[j],
                            W2.at[slot_j],
                            S["w2s"].at[slot_j],
                            He,
                            Il,
                            c.qblock,
                            compute_amax=bool(c.y_quant),
                        )
                        if j == 1 and use_uniform_issue:
                            issue_two_direct(i + nslot, sl0, sl1)
                        yp = _pack_y_tiles(y_tiles, amax_j, c)
                        for r_i, (row_, k_) in enumerate(rks[j]):
                            S["ysend"].at[row_][pl.ds(k_, 1), :] = yp[r_i : r_i + 1]

            arm(pair_cap(part))
            return y_progress(i, 2, carry)

        def gather_x_pair(rk):
            if c.xfull_packed:
                packed = jnp.concatenate(
                    [S["xfull"][pl.ds(r, 1), :] for r, _ in rk], axis=0
                )
                return _unpack_bf16x2(packed).astype(jnp.bfloat16)
            return jnp.concatenate(
                [S["xfull"][pl.ds(r, 1), :] for r, _ in rk], axis=0
            ).astype(jnp.bfloat16)

        def _run_ebody_range(lo, hi, carry, part):
            if nslot & (nslot - 1) == 0:
                return jax.lax.fori_loop(
                    lo, hi, functools.partial(ebody, part=part), carry
                )

            def step(i, st):
                cr, sl = st
                cr = ebody(i, cr, part=part, slot=sl)
                return cr, _slot_inc(sl, 1)

            return jax.lax.fori_loop(lo, hi, step, (carry, _slot_mod(lo)))[0]

        def static_pairs(lo, hi, carry, part="few"):
            """Few-row experts [lo, hi): with uniform issue pairs start at lo directly;
            else an odd lo runs alone first, then pairs, then a last odd expert."""
            if use_uniform_issue:
                p0 = lo
            elif isinstance(lo, int) and lo == 0:
                p0 = jnp.int32(0)
            else:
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
                lambda i, st: (
                    ebody(i, st[0], part=part, slot=st[1]),
                    _slot_inc(st[1], 1),
                ),
                (carry, sl_end),
            )[0]

        def expert_run(lo, hi, carry, part=None):
            if not use_pair or part == "many":
                return _run_ebody_range(lo, hi, carry, part)
            cap = pair_cap(part)
            # Top-k picks distinct experts per row, so every expert's count is bounded by
            # the bucket's maximum live row count. When that bound fits the pair arm cap,
            # every pair fits unconditionally (no while_loop or per-step lax.cond).
            max_live_rows = min(R, c.n_req * c.rows_per_req)
            if part == "few" or max_live_rows <= cap:
                return static_pairs(lo, hi, carry, part=part)
            # unsplit loop: pair two adjacent experts when both fit the compact bucket

            def body(st):
                i, cr, sl = st
                two = (
                    (i + 1 < hi)
                    if use_uniform_issue
                    else ((jnp.bitwise_and(i, 1) == 0) & (i + 1 < hi))
                )
                cnt0 = rget("ex_cnt", i)
                nxt_cnt = rget("ex_cnt", jnp.minimum(i + 1, hi - 1))
                two = two & (jnp.maximum(cnt0, nxt_cnt) <= cap)
                cr = jax.lax.cond(
                    two,
                    lambda: pair_body(i, cr, part, slot=sl, cnts_in=(cnt0, nxt_cnt)),
                    lambda: ebody(i, cr, part=part, slot=sl, cnt_in=cnt0),
                )
                step = jnp.int32(1) + two.astype(jnp.int32)
                return i + step, cr, _slot_inc(sl, step)

            return jax.lax.while_loop(
                lambda st: st[0] < hi, body, (lo, carry, _slot_mod(lo))
            )[1]

        def do_loop():
            n_u = n_u_box[0]
            init_carry = (
                (jnp.int32(0), rget("blk_end", 0)) if track_y_end else jnp.int32(0)
            )
            with _scope("experts"):
                if c.split_rows and kind == "fp4":

                    def group(g_, carry):
                        lo = jnp.where(
                            g_ == 0, 0, rget("blk_end", jnp.maximum(g_ - 1, 0))
                        )
                        mid, hi = rget("blk_mid", g_), rget("blk_end", g_)
                        carry = expert_run(lo, mid, carry, part="few")
                        carry = expert_run(mid, hi, carry, part="many")
                        if not group_end_send:
                            return carry
                        # group g_ closes owner block g_ (the last is this device's rows)
                        owner = blk_owner(g_)
                        src_blk = bof(owner)
                        pl.when((g_ < c.tp - 1) & (src_blk * Rc < n_live))(
                            coll.block_copy(
                                "y", S["ysend"], owner, Rc, src_blk=src_blk
                            ).start
                        )
                        return jnp.minimum(g_ + 1, c.tp - 1)

                    jax.lax.fori_loop(0, c.tp if y_block else 1, group, init_carry)
                else:
                    expert_run(0, n_u, init_carry)

        return do_prologue, do_loop

    kinds_here = (
        ([c.expert_kinds[l]] if isinstance(l, int) else sorted(kind_layers))
        if kind is None
        else [kind]
    )
    fns = {k_: kind_fns(k_) for k_ in kinds_here}

    def by_kind(j, *args):
        if len(kinds_here) == 1:
            fns[kinds_here[0]][j](*args)
            return
        is_fp8 = False
        for x in kind_layers["fp8"]:
            is_fp8 = jnp.logical_or(is_fp8, l == x)
        jax.lax.cond(
            is_fp8,
            lambda: fns["fp8"][j](*args),
            lambda: fns["fp4"][j](*args),
        )

    if early_prol:

        def _on_early_uniq(r0, nu_row):
            # Copy r0 (sorted unique IDs) and n_u to SMEM overlapped with wk_s/ysend
            # prep, then fire the expert prologue before r1..r3, blk_*, and pool_ag.
            S["route_v"][pl.ds(0, 8)] = jnp.concatenate(
                [r0, nu_row, jnp.zeros((6, LANE), jnp.int32)], axis=0
            )
            cp_early = pltpu.make_async_copy(
                S["route_v"].at[pl.ds(0, 8)],
                S["ids_s"].at[pl.ds(0, 8)],
                S["ids_sem"].at[0],
            )
            cp_early.start()
            _emit_wk_and_zero()
            cp_early.wait()
            n_u_box[0] = S["ids_s"][1, 0]
            by_kind(0, lambda t: S["ids_s"][0, t])

        with _scope("unique_experts"):
            finish_route = unique_experts_start(ids_list, on_early_uniq=_on_early_uniq)
    else:
        by_kind(0)

    pool_split_u = bool(coll.pair_ag >= 1 and c.tp == 8)
    with _scope("pool_ag"):
        pool_relay()
        if not pool_split_u:
            pad = pool_wait_recv()
    with _scope("ex_setup"):
        pew = sm[SMALL["pre_expert_w"] : SMALL["pre_expert_w"] + 1, :He]
        Hel = c.expert_hidden_local
        if pool_split_u and Hel % LANE == 0:
            # Overlap the 3 intra-chip D2D partner relays (far_pair_cps) with unpacking
            # and partial lane sum-of-squares over our 5 already-ready slots (4 same-core
            # slots + own-chip partner, whose D2D copy finished in pool_relay()).
            p_chip = me // 2
            p_core = me % 2
            p_other = 1 - p_core
            p_partner = 2 * p_chip + p_other
            pad_p = S["pad_pool"]
            x_sq = _add_lane_sq(
                jnp.zeros((R, LANE), jnp.float32), _unpack_bf16x2(pad_p[p_partner])
            )
            for ch in range(4):
                x_sq = _add_lane_sq(x_sq, _unpack_bf16x2(pad_p[2 * ch + p_core]))
            pad = pool_wait_recv()
            for d_p in (1, 2, 3):
                x_sq = _add_lane_sq(
                    x_sq,
                    _unpack_bf16x2(pad[2 * jnp.bitwise_xor(p_chip, d_p) + p_other]),
                )
            x_r = jax.lax.rsqrt(
                jnp.sum(x_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / He)
                + c.rms_eps
            )
            x_full = jnp.concatenate(
                [
                    (
                        _unpack_bf16x2(pad[d]) * x_r * pew[:, d * Hel : (d + 1) * Hel]
                    ).astype(jnp.bfloat16)
                    for d in range(c.tp)
                ],
                axis=1,
            )  # [R, He]
        elif pool_split_u:
            p_chip = me // 2
            p_core = me % 2
            p_other = 1 - p_core
            p_partner = 2 * p_chip + p_other
            pad_p = S["pad_pool"]
            ss = jnp.sum(
                jnp.square(_unpack_bf16x2(pad_p[p_partner])), axis=1, keepdims=True
            )
            for ch in range(4):
                ss = ss + jnp.sum(
                    jnp.square(_unpack_bf16x2(pad_p[2 * ch + p_core])),
                    axis=1,
                    keepdims=True,
                )
            pad = pool_wait_recv()
            for d_p in (1, 2, 3):
                ss = ss + jnp.sum(
                    jnp.square(
                        _unpack_bf16x2(pad[2 * jnp.bitwise_xor(p_chip, d_p) + p_other])
                    ),
                    axis=1,
                    keepdims=True,
                )
            inv = jax.lax.rsqrt(ss * jnp.float32(1.0 / He) + c.rms_eps)
            x_full = jnp.concatenate(
                [_unpack_bf16x2(pad[d]) for d in range(c.tp)], axis=1
            )
            x_full = (x_full * inv * pew).astype(jnp.bfloat16)
        elif Hel % LANE == 0:
            x_sq = jnp.zeros((R, LANE), jnp.float32)
            x_parts = []
            for d in range(c.tp):
                xd = _unpack_bf16x2(pad[d])
                x_parts.append(xd)
                x_sq = _add_lane_sq(x_sq, xd)
            x_r = jax.lax.rsqrt(
                jnp.sum(x_sq, axis=-1, keepdims=True) * (1.0 / He) + c.rms_eps
            )
            x_full = jnp.concatenate(
                [
                    (x_parts[d] * x_r * pew[:, d * Hel : (d + 1) * Hel]).astype(
                        jnp.bfloat16
                    )
                    for d in range(c.tp)
                ],
                axis=1,
            )  # [R, He]
        else:
            x_full = jnp.concatenate(
                [_unpack_bf16x2(pad[d]) for d in range(c.tp)], axis=1
            )  # [R, He]
            x_full = _rms(x_full, c.rms_eps, pew).astype(jnp.bfloat16)
        ids3 = jnp.concatenate([i_[:, :, None] for i_ in ids_list], axis=1)  # [R, K, 1]

        if c.xfull_packed:
            S["xfull"][...] = _pack_bf16x2(x_full)
        else:
            S["xfull"][...] = x_full.astype(jnp.float32)

    pool_wait_send()
    if k.o_rs_streamed:
        # Drain deferred o_rs sends out of S["xpack"] before experts can stage into it.
        coll.wait_o_rs_send(S["xpack"], Hl // 2)
    if o_finish is not None:
        # Drain deferred o_ag sends out of pad_o_ag (aliased in pad_y) before y_rs.
        o_finish()
    if finish_route is not None:
        with _scope("unique_experts"):
            finish_route()
    by_kind(1)
    y_wait_send = lambda: None
    u_wait_send = lambda: None
    if y_1phase:
        with _scope("y_rs"):
            y1_relay, y1_wait_recv, y_wait_send = coll.all_gather_staged_start(
                "y", S["ysend"].at[pl.ds(0, 1)], me
            )
            ws.flush()
            if on_u_ag_flight is not None:
                on_u_ag_flight()
            y1_relay()
            pad = y1_wait_recv()
        with _scope("combine"):
            smr = S["smalls"].at[l % 2]
            pw_row = SMALL["post_expert_w"]
            ysum_tiles = None
            for d in range(c.tp):
                ysum_tiles = _add_unpacked_y_tiles(ysum_tiles, pad.at[d, 0], c)
            u_row = _finish_combine_row(
                ysum_tiles,
                0 < n_live,
                smr,
                pw_row,
                S["wk_s"][0, :, 0:1],
                None,
                0,
                c,
            )
        u_full = jnp.where(
            row_live,
            jnp.concatenate(
                [
                    _unpack_bf16x2(u_row),
                    jnp.zeros((R - 1, He), jnp.float32),
                ],
                axis=0,
            ),
            0.0,
        )
    else:
        # ---- token-sharded reduce of the per-rank partials, then norm + combine
        with _scope("y_rs"):
            pad, y_wait_send = coll.reduce_scatter_rows(
                "y",
                S["ysend"],
                Rc,
                n_live,
                started=y_block,
                blk_of_rank=bof,
                defer_send=True,
            )
        u_fold = untiled_u_fold(c)
        u_fw = (He // 2) // u_fold
        with _scope("combine"):
            # this device's rows' routing weights
            my_blk = bof(me)
            r0 = pl.multiple_of(my_blk * Rc, Rc) if c.tp > 1 else 0

            @pl.when(my_blk * Rc < n_live)
            def _combine_live():
                if c.ex_opt:
                    smr = S["smalls"].at[l % 2]
                    pw_row = SMALL["post_expert_w"]

                    def combine_row_base(r, carry_):
                        ysum_tiles = None
                        for d in range(c.tp):
                            ysum_tiles = _add_unpacked_y_tiles(
                                ysum_tiles, pad.at[d, r], c
                            )
                        return _finish_combine_row(
                            ysum_tiles,
                            my_blk * Rc + r < n_live,
                            smr,
                            pw_row,
                            S["wk_s"][r0 + r, :, 0:1],
                            None if u_fold > 1 else S["pad_u"].at[me],
                            r,
                            c,
                        )

                    if u_fold > 1:
                        u_rows = [combine_row_base(r, 0) for r in range(Rc)]
                        u_all = (
                            u_rows[0] if Rc == 1 else jnp.concatenate(u_rows, axis=0)
                        )
                        S["pad_u"][me] = jnp.concatenate(
                            [
                                u_all[:, f * u_fw : (f + 1) * u_fw]
                                for f in range(u_fold)
                            ],
                            axis=0,
                        )
                    elif Rc <= 4:
                        for r in range(Rc):
                            combine_row_base(r, 0)
                    else:
                        jax.lax.fori_loop(
                            0, Rc, lambda r, cr: (combine_row_base(r, cr), cr)[1], 0
                        )
                else:
                    ysum = _unpack_y(pad[0], c)
                    for d in range(1, c.tp):
                        ysum = ysum + _unpack_y(pad[d], c)  # [Rc, K, He]
                    # rows past n_live received nothing: keep them finite
                    ysum = (
                        jnp.where(my_blk * Rc < n_live, ysum, 0.0)
                        .astype(jnp.bfloat16)
                        .astype(jnp.float32)
                    )
                    pw = sm[SMALL["post_expert_w"] : SMALL["post_expert_w"] + 1, :He]
                    ysc = ysum * pw[None]
                    nrm = jax.lax.rsqrt(
                        jnp.mean(jnp.square(ysc), axis=-1, keepdims=True) + c.post_eps
                    )
                    ynorm = (ysc * nrm).astype(jnp.bfloat16).astype(jnp.float32)
                    wmine = S["wk_s"][pl.ds(r0, Rc), :, 0:1]  # [Rc, K, 1]
                    u = jnp.sum(ynorm * wmine, axis=1)  # [Rc, He]
                    u_packed = _pack_bf16x2(u)
                    if u_fold > 1:
                        S["pad_u"][me] = jnp.concatenate(
                            [
                                u_packed[:, f * u_fw : (f + 1) * u_fw]
                                for f in range(u_fold)
                            ],
                            axis=0,
                        )
                    else:
                        S["pad_u"][me] = u_packed

        with _scope("u_ag"):
            u_relay, u_wait_recv, u_wait_send = coll.all_gather_staged_start(
                "u",
                S["pad_u"].at[me],
                me,
                live=lambda m: bof(m) * Rc < n_live,
                src_in_pad=True,
            )
            ws.flush()
            if on_u_ag_flight is not None:
                on_u_ag_flight()
            u_relay()
            padu = u_wait_recv()
        if u_fold > 1:
            w_all = [padu[rob(b)] for b in range(c.tp)]
            w_full = jnp.concatenate(
                [
                    jnp.concatenate(
                        [w_all[b][f * Rc : (f + 1) * Rc, :] for b in range(c.tp)],
                        axis=0,
                    )
                    for f in range(u_fold)
                ],
                axis=1,
            )
            u_full = _unpack_bf16x2(w_full)  # [R, He]
        else:
            u_full = jnp.concatenate(
                [_unpack_bf16x2(padu[rob(b)]) for b in range(c.tp)], axis=0
            )  # [R, He]
        u_full = jnp.where(row_live, u_full, 0.0)
    with _scope("unpool_mv"):
        f = (
            ws.mv(u_full, l, "wunpool", nxt, sm=sm)
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )

    def gather_rows(f):
        f_slot = me if coll.pair_ag >= 1 else tp_rank
        S["pad_f"][f_slot] = _pack_bf16x2(f)
        padf = coll.all_gather("f", S["pad_f"].at[f_slot], tp_rank, src_in_pad=True)
        return jnp.concatenate(
            [_unpack_bf16x2(padf[d]) for d in range(c.tp)], axis=1
        )  # [R, H]

    def gather_row(f):
        f1_fold, f1_w = untiled_few_fold(F, Hl // 2)
        if f1_fold > 1:
            fp = _pack_bf16x2(f[0:F, :])
            chunks = [fp[:, i * f1_w : (i + 1) * f1_w] for i in range(f1_fold)]
            if F * f1_fold < 8:
                chunks.append(jnp.zeros((8 - F * f1_fold, f1_w), jnp.uint32))
            S["row1_send"][:, 0:f1_w] = jnp.concatenate(chunks, axis=0)
            padf = coll.gather_few("f1", S["row1_send"].at[:, pl.ds(0, f1_w)], tp_rank)
            parts = []
            for d in range(c.tp):
                u_d = _unpack_bf16x2(padf[d])
                lo_d = jnp.concatenate(
                    [u_d[i * F : (i + 1) * F, :f1_w] for i in range(f1_fold)],
                    axis=1,
                )
                hi_d = jnp.concatenate(
                    [u_d[i * F : (i + 1) * F, f1_w:] for i in range(f1_fold)],
                    axis=1,
                )
                parts.append(jnp.concatenate([lo_d, hi_d], axis=1))
            return jnp.concatenate(parts, axis=1)  # [F, H]
        S["row1_send"][0:F, 0 : Hl // 2] = _pack_bf16x2(f[0:F, :])
        padf = coll.gather_few(
            "f1", S["row1_send"].at[pl.ds(0, F), pl.ds(0, Hl // 2)], tp_rank
        )
        return jnp.concatenate(
            [_unpack_bf16x2(padf[d]) for d in range(c.tp)], axis=1
        )  # [F, H]

    if c.fold_f and nxt is not None:
        f_slot = me if coll.can_pair_fold else tp_rank
        S["pad_f"][f_slot] = _pack_bf16x2(f)
        coll.all_gather_blocks_start(
            "f", S["pad_f"].at[f_slot], tp_rank, S["f_rsems"], src_in_pad=True
        )
        u_wait_send()
        y_wait_send()
        return None
    with _scope("f_ag"):
        out = single_row(f, gather_rows, gather_row)
    u_wait_send()
    y_wait_send()
    return out
