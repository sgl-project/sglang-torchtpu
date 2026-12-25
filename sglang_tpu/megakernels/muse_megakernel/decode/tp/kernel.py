# SPDX-License-Identifier: Apache-2.0
"""Whole-decoder Pallas megakernel for Muse Spark decode and DFlash verify on TPU.

One grid-less ``pallas_call`` per device per step takes the embedded rows and
runs all
decoder layers (paged attention, router, experts with the post-expert norm,
pooler/unpooler) and the final norm. Every tensor-parallel reduction is an
in-kernel
one-hop remote DMA. The LM head, logits and sampling stay in sglang.

It reads the weights sglang already loaded, in their serving layouts:

* experts: the fused-RS expert-TP layout (``w13 [E, H_e, 2*I_local]`` fp4 or
fp8,
    ``w2 [E, I_local, H_e]``); per-layer refs, addressed by a branch tree on the
    layer
    index so the layer loop can stay rolled;
* KV: the paged pools of the hybrid SWA allocator, one ref per layer, read in
place: fused
    ``[pages, page_size, kv_heads_x2/2, 2, 128]`` bf16, or SEQ_ALONG_LANE
    ``[pages, 2 * kv_heads, head_dim // pk, pk, page_size]`` bf16 / fp8 (tokens on
    lanes);
* attention / pooler / unpooler / router: stacked K-major copies made at load
time
    (``ops.MuseMegakernel.from_model``), because the matvec streams ``[K, N]``
    tiles faster
    than the checkpoint's ``[N, K]``; fp8 with per-output-channel scales, except
    the router.

Rows are ``num_requests * rows_per_request`` tokens padded to a multiple of the
TP size:
one per request at decode, a DFlash verify block per request at target-verify.
Each row
carries its own position. The step's own K/V rows join attention from VMEM,
causal within
a verify block, and come back as ``newkv`` for ``ops`` to scatter into the
pools.

The expert phase follows the fused-RS expert-TP contract: each rank evaluates
its
intermediate slice of every selected expert for all rows, the partial outputs
are
reduce-scattered by token, summed in f32, rounded to bf16, normalised by the
post-expert
norm, weighted and summed. Collective rounds per layer: o_proj reduce-scatter
and
all-gather, pooler all-gather, expert reduce-scatter, combined-output
all-gather, unpooler
all-gather.
"""

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.coll import (
    Coll,
)
from sglang_tpu.megakernels.muse_megakernel.common.config import (
    MKConfig,
)
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    _COLLECTIVE_ID,
    LANE,
    SMALL,
)
from sglang_tpu.megakernels.muse_megakernel.common.control import (
    _dispatch,
    _sel,
)
from sglang_tpu.megakernels.muse_megakernel.common.hooks import (
    EPHook,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _rms,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _pack_bf16x2,
    _read_e8m0_scale,
    _unpack_bf16x2,
    _unpack_hl,
    _unpack_hl_ref,
    coll_fp8_mode,
    hl_compact_e8m0,
    hl_compact_pad_rows,
    hl_compact_tail_height,
    hl_compact_tail_row,
    hl_words,
    tiled_u_stream_halves,
    tiled_y_chip_perm,
    u_words,
    untiled_few_fold,
    untiled_y_chip_perm,
    y_block_of_rank,
    y_rank_of_block,
    y_words,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    PAIR_WO_OWN_NI,
    PAIR_WO_SEQ,
    _fold_g,
    dense_tiles,
    expert_units,
    few_rows,
    fold_groups,
    n_expert_refs,
    owner_window_rows,
    route_blocks,
    route_rows,
)
from sglang_tpu.megakernels.muse_megakernel.common.route import (
    _route_table,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    _TC,
    _TC_VPADS_R,
    _TC_VPADS_S,
    _TS_AUX,
    _TS_LOCAL,
    WEIGHT_NAMES,
    _alias_btile_lhs,
    _alias_f_into_y,
    _alias_lhs_w13,
    _alias_oag_into_f,
    _alias_pads_into_w13,
    _alias_pads_into_y,
    _alias_pool_ysend,
    _alias_tiled_fold_stage_xfull,
    _alias_tiled_fold_v_xfull,
    _alias_tiled_ids_kv,
    _alias_tiled_kv_row_xfull,
    _alias_tiled_obuf_ysend,
    _alias_tiled_osend_xfull,
    _alias_tiled_padu_attn,
    _alias_tiled_route_attn_stage,
    _alias_tiled_xfull_attn,
    _alias_tiled_xfull_q,
    _alias_trim_small_scratch,
    _alias_u_padu,
    _alias_u_xfull,
    scratch_plan,
)
from sglang_tpu.megakernels.muse_megakernel.common.stream import (
    _dot_tile,
    _fold_square_sum,
    _stream_fold_square_step,
    _WeightStream,
)
from sglang_tpu.megakernels.muse_megakernel.common.tables import (
    TABLE_ALIGN,
    _AttnGeom,
    pad_table,
    swa_window_entries,
    table_entries_padded,
)
from sglang_tpu.megakernels.muse_megakernel.common.trace import (
    _scope,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp import attn as untiled_attn
from sglang_tpu.megakernels.muse_megakernel.decode.tp import moe as untiled_moe
from sglang_tpu.megakernels.muse_megakernel.decode.tp import (
    tiled_attn,
    tiled_layer,
    tiled_moe,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp.ctx import KernelCtx

_PIPE_AG = {"o_ag": 0, "f": 1, "u": 2}


def build_kernel(cfg: MKConfig, axis: str = "model", ep: EPHook | None = None):
    """Per-device body: ``f(meta, pos, pages_full, pages_swa, emb, *weights, *experts, *kv)``.

    ``meta`` int32 SMEM: [n_live_rows, tp_rank]. ``emb`` [R, H] bf16 is the token
    embedding (gathered and reduced by sglang). ``experts`` is 4 refs per layer
    (w13, w13_scale, w2, w2_scale) in layer order. Outputs: hidden ``[R, H]``
    bf16, aux
    ``[R, ncap*H]`` bf16 (or ``[R, 128]`` dummy), then the aliased KV refs.
    """
    c = cfg.validate()
    R, K, H = c.rows, c.top_k, c.hidden
    hd, hq, hkv, g = c.head_dim, c.q_heads, c.kv_heads, c.g
    ph = c.pool_kv_heads
    He, Il, Hel, Hl = (
        c.expert_hidden,
        c.inter_local,
        c.expert_hidden_local,
        c.hidden_local,
    )
    L = c.n_layers
    q = c.rows_per_req
    ps = c.page_size
    pd = c.pool_padded_head_dim
    # HBM scratch (row-tiled steps) is passed in as extra pallas_call outputs: Mosaic only
    # allocates VMEM, SMEM and semaphore scratch
    plan = scratch_plan(c, ep)
    hbm_scratch = [(n, s) for n, s in plan if _is_hbm(s)]
    scratch = [(n, s) for n, s in plan if not _is_hbm(s)]
    hnames = [n for n, _ in hbm_scratch]
    snames = [n for n, _ in scratch]
    nw = len(WEIGHT_NAMES)
    ncap = len(c.capture_layers)
    fp4_layers = [l for l in range(L) if c.expert_kinds[l] == "fp4"]
    # rolled range: the contiguous block of fp4 layers
    roll_lo = fp4_layers[0] if fp4_layers else None
    roll_hi = fp4_layers[-1] + 1 if fp4_layers else None
    if fp4_layers and fp4_layers != list(range(roll_lo, roll_hi)):
        raise NotImplementedError("fp4 expert layers must be one contiguous range")
    gl = tuple(sorted(c.global_layers))
    kind_layers = {}
    for _l, _k in enumerate(c.expert_kinds):
        kind_layers.setdefault(_k, []).append(_l)

    def kernel(meta_ref, pos_ref, pf_ref, psw_ref, emb_ref, *rest):
        k = KernelCtx()
        k.H = H
        k.He = He
        k.Hel = Hel
        k.Hl = Hl
        k.Il = Il
        k.K = K
        k.L = L
        k.R = R
        k.c = c
        k.ep = ep
        k.g = g
        k.hd = hd
        k.hkv = hkv
        k.hq = hq
        k.kind_layers = kind_layers
        k.ncap = ncap
        k.pd = pd
        k.ph = ph
        k.ps = ps
        k.q = q
        k.roll_hi = roll_hi
        k.roll_lo = roll_lo
        k.pos_ref = pos_ref
        k.pf_ref = pf_ref
        k.psw_ref = psw_ref
        k.emb_ref = emb_ref
        W = dict(zip(WEIGHT_NAMES, rest[:nw]))
        k.W = W
        rest = rest[nw:]
        NE = n_expert_refs(c)
        EX = rest[:NE]
        rest = rest[NE:]
        # layer -> (its 4 expert refs, its index in stacked refs or None)
        layer_ex = {}
        k.layer_ex = layer_ex
        for ui, unit in enumerate(expert_units(c)):
            refs = [EX[4 * ui + j] for j in range(4)]
            if unit[0] == "layer":
                layer_ex[unit[1]] = (refs, None)
            else:
                for li in range(unit[1], unit[2]):
                    layer_ex[li] = (refs, li - unit[1])
        group_lo = {lo: hi for lo, hi in c.expert_groups}
        k.group_lo = group_lo
        B = c.n_kv_buffers
        KV_BUFS = rest[:B]  # read-only here; see kv_write_call
        k.KV_BUFS = KV_BUFS
        KV = [KV_BUFS[c.layer_kv_buf(l)] for l in range(L)]
        k.KV = KV
        # TpuUnifiedSWAKVPool: SMEM [kv_buf_map..., swa_group_map...] for rolled layer bodies
        lmap_ref = rest[B] if c.kv_buf_map else None
        out0 = B + (1 if c.kv_buf_map else 0)
        hid_out, aux_out, newkv_out = rest[out0], rest[out0 + 1], rest[out0 + 2]
        k.aux_out = aux_out
        k.hid_out = hid_out
        k.newkv_out = newkv_out
        nh = len(hnames)
        S = dict(zip(hnames, rest[out0 + 3 : out0 + 3 + nh]))
        k.S = S
        S.update(zip(snames, rest[out0 + 3 + nh :]))
        yw = y_words(c)
        k.yw = yw
        o_rs_w = hl_words(c, for_rs=True)
        o_ag_w = hl_words(c, for_rs=False)
        u_w = u_words(c)
        o_rs_bf16_w = Hl // 2
        alias_w13_pads = _alias_pads_into_w13(c)
        pair_o_rs_d2d_bf16 = bool(
            c.row_tile
            and c.pair_o_rs
            and c.tp == 8
            and c.tiled_vmem_pads
            and o_rs_w != o_rs_bf16_w
            and _alias_tiled_obuf_ysend(c)
            and (
                alias_w13_pads or (_alias_pads_into_y(c) and yw >= o_rs_bf16_w + o_ag_w)
            )
        )
        o_rs_pad_stride = o_rs_bf16_w if pair_o_rs_d2d_bf16 else o_rs_w
        if alias_w13_pads:
            o_rows_c = hl_compact_pad_rows(c)
            if o_rows_c > 128:
                # R=128 needs 144 rows (128 payload + 16 e8m0 tail): reshape
                # w13[2:6] (8 MiB) to (tp, 256, Hl); kv_ring_fp8 + swa_chunk_pages
                # guarantees attention reads S["kv_chunk"] instead of S["w13"].
                assert (
                    c.kv_ring_fp8 and c.swa_chunk_pages > 0 and S["w13"].shape[0] >= 6
                )
                w13_tail = S["w13"].at[pl.ds(2, 4)].reshape(c.tp, 256, Hl)
            else:
                w13_tail = S["w13"].at[pl.ds(4, 2)].reshape(c.tp, 128, Hl)
            S["pad_o_rs"] = w13_tail.at[:, pl.ds(0, o_rows_c), pl.ds(0, o_rs_w)]
            if pair_o_rs_d2d_bf16:
                S["pad_o_rs_d2d"] = w13_tail.at[:, pl.ds(0, R), pl.ds(0, o_rs_bf16_w)]
            S["pad_o_ag"] = w13_tail.at[:, pl.ds(0, o_rows_c), pl.ds(512, o_ag_w)]
            S["pad_f"] = S["pad_o_ag"]
            S["o_send"] = w13_tail.at[0, pl.ds(0, o_rows_c), pl.ds(768, o_ag_w)]
        elif _alias_pads_into_y(c):
            py3 = S["pad_y"].reshape(c.tp, R, yw)
            S["pad_o_rs"] = py3.at[:, :, pl.ds(0, o_rs_w)]
            if pair_o_rs_d2d_bf16:
                S["pad_o_rs_d2d"] = py3.at[:, :, pl.ds(0, o_rs_bf16_w)]
            S["pad_o_ag"] = py3.at[:, :, pl.ds(o_rs_pad_stride, o_ag_w)]
            if _alias_f_into_y(c):
                S["pad_f"] = py3.at[:, :, pl.ds(o_rs_pad_stride, o_ag_w)]
        elif _alias_oag_into_f(c):
            S["pad_o_ag"] = S["pad_f"]
        if _alias_tiled_xfull_q(c):
            S["qn_s"] = S["xfull"].bitcast(jnp.float32).at[:, pl.ds(0, c.q_dim)]
        if _alias_tiled_padu_attn(c):
            S["attn_buf"] = (
                S["pad_u"].reshape(R, u_w).bitcast(jnp.float32).at[:, pl.ds(0, c.q_dim)]
            )
        if _alias_tiled_xfull_attn(c):
            S["attn_buf"] = (
                S["xfull"].bitcast(jnp.float32).at[:, pl.ds(c.q_dim, c.q_dim)]
            )
        if _alias_tiled_osend_xfull(c):
            S["o_send"] = S["xfull"].at[:, pl.ds(0, o_ag_w)]
        if _alias_tiled_fold_stage_xfull(c):
            S["fold_stage"] = (
                S["xfull"].bitcast(jnp.float32).at[:, pl.ds(o_ag_w, 2 * LANE)]
            )
        if _alias_tiled_fold_v_xfull(c):
            fv_rows = c.tp * 2 * (Hl // LANE)
            S["fold_v"] = (
                S["xfull"].bitcast(jnp.float32).at[pl.ds(0, fv_rows), pl.ds(1024, LANE)]
            )
        if _alias_tiled_kv_row_xfull(c):
            S["kv_row"] = S["xfull"].at[pl.ds(0, c.sal_words), pl.ds(1280, R)]
        if c.vmem_trim:
            S["final_norm"] = S["smalls"].at[1 - (c.n_layers - 1) % 2, pl.ds(0, 8)]
            S["f_send"] = S["o_send"]
            # lifetimes: o_ag, then the pool all-gather, then f_ag (u_send: after the experts)
            pl_w = c.expert_hidden_local // 2
            S["pool_send"] = (
                S["xfull"].at[:, pl.ds(0, pl_w)]
                if (_alias_tiled_osend_xfull(c) or alias_w13_pads)
                else S["o_send"].at[:, pl.ds(0, pl_w)]
            )
        if _alias_u_xfull(c):
            S["u_send"] = S["xfull"].at[pl.ds(0, c.rows_per_dev), pl.ds(0, u_w)]
        if _alias_tiled_ids_kv(c):
            S["kb_s"] = S["ids_v"].bitcast(jnp.float32)
            S["vb_s"] = S["wsel_v"]
        if _alias_tiled_route_attn_stage(c):
            S["route_v"] = (
                S["attn_stage"].bitcast(jnp.int32).at[pl.ds(0, route_rows(c))]
            )
        if _alias_tiled_obuf_ysend(c):
            ob_n = 4 if (c.tiled_o_rot or c.pair_o_rs) else 2
            ob_base = S["ysend"].reshape(ob_n, (R * K) // ob_n, yw)
            ob_rows = hl_compact_pad_rows(c) if hl_compact_e8m0(c, for_rs=True) else R
            S["o_buf"] = ob_base.at[:, pl.ds(0, ob_rows), pl.ds(0, o_rs_w)]
            if pair_o_rs_d2d_bf16:
                S["o_buf_d2d"] = ob_base.at[:, pl.ds(0, R), pl.ds(0, o_rs_bf16_w)]
        if _alias_pool_ysend(c):
            S["pad_pool"] = (
                S["ysend"]
                .reshape(c.tp, (R * K) // c.tp, yw)
                .at[:, pl.ds(0, R), pl.ds(0, c.expert_hidden_local // 2)]
            )
        lhs_3d = _alias_lhs_w13(c)
        k.lhs_3d = lhs_3d
        if lhs_3d:
            w13_lhs = (
                S["w13"].at[pl.ds(4, 2)].reshape(c.tp, 128, Hl).bitcast(jnp.bfloat16)
            )
            S["lhs"] = w13_lhs if R == 256 else w13_lhs.at[:, pl.ds(0, R), :]
        n_live = meta_ref[0]
        k.n_live = n_live
        tp_rank = meta_ref[1]
        k.tp_rank = tp_rank
        me = jax.lax.axis_index(axis) if c.tp > 1 else 0
        k.me = me
        if _alias_u_padu(c):
            S["u_send"] = S["pad_u"].at[me]
        if _alias_trim_small_scratch(c):
            S["rope_blk"] = (
                S["ids_v"]
                .bitcast(jnp.float32)
                .reshape(R // 8, 8, 2 * c.head_dim)
                .at[pl.ds(0, 8), :, :]
            )
            win_wk = owner_window_rows(c)
            S["wk_s"] = (
                S["ids_v"]
                .bitcast(jnp.float32)
                .reshape(R // K, K, LANE)
                .at[pl.ds(0, win_wk), :, :]
            )

        def kv_buf_of(l):
            if isinstance(l, int):
                return c.layer_kv_buf(l)
            return l if lmap_ref is None else lmap_ref[l]

        def swa_group_of(l):
            if c.n_swa_groups == 1:
                return 0
            if isinstance(l, int):
                return c.layer_swa_group(l)
            return lmap_ref[L + l]

        k.kv_buf_of = kv_buf_of
        k.swa_group_of = swa_group_of
        swa_cpt_meta = c.swa_chunk_pages * ps
        swa_meta_ok = bool(
            c.swa_chunk_pages > 0
            and c.kv_sal
            and (swa_cpt_meta & (swa_cpt_meta - 1)) == 0
        )
        k.swa_meta_ok = swa_meta_ok
        if c.swa_window_table or swa_meta_ok:
            # Compute layer-invariant per-request SWA geometry (and DMA each request's
            # sliding window of pages_swa into SMEM when swa_window_table is enabled)
            # once per step before layer 0 so all 46 SWA layers reuse it directly.
            wn = swa_window_entries(c) if c.swa_window_table else 0
            swa_cpt = (c.swa_chunk_pages or c.chunk_pages) * ps
            swa_cp = swa_cpt // ps
            swa_cpt_shift = swa_cpt.bit_length() - 1
            tp_pad = table_entries_padded(c) if c.swa_window_table else 0

            def swa_win_copy(sg, j):  # psw_base counts TABLE_ALIGN-entry units
                start = pl.multiple_of(
                    sg * tp_pad + S["psw_base"][j] * TABLE_ALIGN, TABLE_ALIGN
                )
                return pltpu.make_async_copy(
                    psw_ref.at[pl.ds(start, wn)],
                    S["psw_win"].at[pl.ds((sg * c.n_req + j) * wn, wn)],
                    S["psw_sem"].at[0],
                )

            def swa_win_start(j, carry):
                r_j = j * q
                p_lo = pos_ref[r_j]
                first_tok = jnp.maximum(p_lo - c.window + 1, 0)
                if swa_meta_ok:
                    first_ch = jax.lax.shift_right_logical(first_tok, swa_cpt_shift)
                    first_pg = first_ch * swa_cp
                else:
                    first_pg = first_tok // swa_cpt * swa_cp
                    first_ch = first_tok // swa_cpt
                max_fp = max(c.pages_per_seq - swa_cp, 0)
                fp_c = jnp.minimum(first_pg, max_fp)
                ent = j * c.pages_per_seq + (fp_c if swa_meta_ok else first_pg)
                if c.swa_window_table:
                    pb_j = jnp.minimum(ent // TABLE_ALIGN, (tp_pad - wn) // TABLE_ALIGN)
                    S["psw_base"][j] = pb_j
                    for sg in range(c.n_swa_groups):
                        swa_win_copy(sg, j).start()
                if swa_meta_ok:
                    last_ch = jax.lax.shift_right_logical(
                        jnp.maximum(p_lo - 1, 0), swa_cpt_shift
                    )
                    n_ch = jnp.where(
                        jnp.logical_and(r_j < n_live, p_lo > 0),
                        last_ch - first_ch + 1,
                        0,
                    )
                    mn = p_lo
                    mx = p_lo
                    for t in range(1, q):
                        pt = pos_ref[r_j + t]
                        mn = jnp.minimum(mn, pt)
                        mx = jnp.maximum(mx, pt)
                    cf = jax.lax.shift_right_logical(
                        jnp.maximum(mx - c.window + 1, 0) + (swa_cpt - 1),
                        swa_cpt_shift,
                    )
                    ce = jax.lax.shift_right_logical(
                        jnp.maximum(jnp.minimum(p_lo, mn), 0), swa_cpt_shift
                    )
                    clo = jnp.clip(cf - first_ch, 0, n_ch)
                    chi = jnp.clip(ce - first_ch, clo, n_ch)
                    # bit 0: exact 4-chunk fast path (paired SWA); bit 1: 4-chunk prefix (single SWA)
                    f4_flags = jnp.where(
                        (clo == 1) & (chi == 4),
                        jnp.where(n_ch == 4, jnp.int32(3), jnp.int32(2)),
                        jnp.int32(0),
                    )
                    max_u_pg = jnp.maximum(max_fp - fp_c, 0)
                    if c.swa_window_table:
                        pg_base = (
                            j * wn + (j * c.pages_per_seq - pb_j * TABLE_ALIGN) + fp_c
                        )
                    else:
                        pg_base = j * c.pages_per_seq + fp_c
                    S["swa_meta"][j] = first_ch
                    S["swa_meta"][c.n_req + j] = n_ch
                    S["swa_meta"][2 * c.n_req + j] = f4_flags
                    S["swa_meta"][3 * c.n_req + j] = pg_base
                    S["swa_meta"][4 * c.n_req + j] = max_u_pg
                return carry

            jax.lax.fori_loop(0, c.n_req, swa_win_start, 0)
            if c.swa_window_table:
                pltpu.make_async_copy(
                    S["psw_win"], S["psw_win"], S["psw_sem"].at[0]
                ).wait()

        def swa_page(sg, j, ent):
            """pages_swa[sg, ent], an entry of request j's window."""
            if not c.swa_window_table:
                return psw_ref[sg * c.n_pages_entries + ent]
            wn = swa_window_entries(c)
            base = S["psw_base"][j] * TABLE_ALIGN
            return S["psw_win"][
                (sg * c.n_req + j) * wn + jnp.clip(ent - base, 0, wn - 1)
            ]

        can_pair_fold = bool(
            c.pair_ag >= 1
            and c.tp == 8
            and all(_fold_g(c, g) in (1, 2) for g in fold_groups(c))
        )
        pair_fold_g1 = bool(
            can_pair_fold
            and bool(fold_groups(c))
            and all(_fold_g(c, g) == 1 for g in fold_groups(c))
        )
        if c.row_tile and c.tiled_vmem_pads and c.trim_sems:
            coll_pads = {
                "o_ag": S["pad_o_ag"],
                "pool": S["pad_pool"],
                "u": S["pad_u"],
                "f": S["pad_f"],
            }
        else:
            coll_pads = {
                "o_rs": S["pad_o_rs"],
                "o_ag": S["pad_o_ag"],
                "pool": S["pad_pool"],
                "y": S["pad_y"],
                "u": S["pad_u"],
                "f": S["pad_f"],
                # absent in row-tiled steps, which run their own collectives
                "o1": S.get("pad_o1"),
                "f1": S.get("pad_f1"),
            }
        per_src_rsems = {}
        if "u_rsems" in S:
            per_src_rsems["u"] = (
                S["u_rsems"].at[0] if S["u_rsems"].ndim == 2 else S["u_rsems"]
            )
        if "pool_per_src_rsems" in S:
            per_src_rsems["pool"] = S["pool_per_src_rsems"]
        coll_r_trim = (
            c.coll_row_limit
            if (c.row_tile and c.tiled_vmem_pads and not c.pipe_ag and ep is None)
            else R
        )
        coll_r_zero = min(R, -(-coll_r_trim // 8) * 8)
        k.coll_r_trim = coll_r_trim
        k.coll_r_zero = coll_r_zero
        if coll_r_trim < R:
            if hl_compact_e8m0(c):
                # Compact e8m0 pads place the 8/16-row scale tail at
                # [tail_row : tail_row + tail_h]. When tail_row + tail_h ==
                # hl_compact_pad_rows(c), the pad shape itself is already
                # trimmed; slice only when strictly smaller.
                compact_tx = hl_compact_tail_row(c) + hl_compact_tail_height(c)
                coll_row_limits = {"pool": coll_r_trim}
                if compact_tx < hl_compact_pad_rows(c):
                    coll_row_limits["o_ag"] = compact_tx
                    coll_row_limits["f"] = compact_tx
            else:
                coll_row_limits = {
                    "o_ag": coll_r_trim,
                    "f": coll_r_trim,
                    "pool": coll_r_trim,
                }
        else:
            coll_row_limits = None
        coll = Coll(
            c.tp,
            me,
            axis,
            coll_pads,
            S.get("coll_ssems"),
            S.get("coll_rsems"),
            order=c.coll_order,
            pair_ag=c.pair_ag,
            pair_ssems=S.get("pair_ssems"),
            pair_rsems=S.get("pair_rsems"),
            can_pair_fold=can_pair_fold,
            pair_fold_g1=pair_fold_g1,
            pair_ag_relay=bool(c.pair_ag_relay),
            pair_per_src_rsems=per_src_rsems or None,
            row_limits=coll_row_limits,
        )
        k.coll = coll
        # rotated o-proj columns: this device's own reduce-scatter block streams last
        F = few_rows(c)
        k.F = F
        few = c.single_row_coll and c.n_req * c.rows_per_req <= c.few_rows_max
        vmem_stream = bool(c.qblock and not c.row_tile and c.ex_opt)
        k.vmem_stream = vmem_stream
        # o-proj column tile m is reduce-scatter block m: ship each as it finishes
        o_rs_streamed = (
            c.o_rs_streamed
            and c.tp > 1
            and not few
            and all(tn == Hl for name, _, _, _, tn, _ in dense_tiles(c) if name == "wo")
        )
        k.o_rs_streamed = o_rs_streamed
        coll.defer_o_rs_send = bool(not c.row_tile and o_rs_streamed)
        untiled_pair_o_rs = bool(
            not c.row_tile
            and o_rs_streamed
            and c.pair_o_rs
            and c.tp == 8
            and S.get("pair_ssems") is not None
            and S.get("pair_rsems") is not None
        )
        coll.pair_o_rs = untiled_pair_o_rs
        use_pair_o_rs = bool(
            c.row_tile
            and c.pair_o_rs
            and c.tp == 8
            and c.tiled_vmem_pads
            and c.expert_hidden == 4 * c.hidden_local
        )
        k.use_pair_o_rs = use_pair_o_rs
        pipe_pair_o_rs = use_pair_o_rs
        k.pipe_pair_o_rs = pipe_pair_o_rs
        k.defer_o_rs_send = bool(pipe_pair_o_rs and c.fold_o and ep is None)
        # (row-tiled steps ship o-proj column tile m to device m themselves)
        o_rot = (
            o_rs_streamed
            and c.o_rs_rotate
            and (
                (not c.row_tile and not untiled_pair_o_rs)
                or (c.row_tile and c.tiled_o_rot and not use_pair_o_rs)
            )
        )
        wo_col_rot = None
        if pipe_pair_o_rs or untiled_pair_o_rs:
            # Visit wo columns in PAIR_WO_SEQ order so each D2D o_pair_cp(s) flies
            # across multiple wo tiles before its matching own tile waits on it.
            # Chip order: diagonal (chip^3) at s=0, then 1-hop X/Y with opposite
            # link parity per core at s=1..2, own chip last at s=3.
            def _pair_wo_col(ni):
                s, is_partner = PAIR_WO_SEQ[ni]
                tcore = (1 - (me % 2)) if is_partner else (me % 2)
                if s == 0:
                    dm = 3
                elif s == 3:
                    dm = 0
                elif s == 1:
                    dm = jnp.where(tcore == 0, 2, 1)
                else:
                    dm = jnp.where(tcore == 0, 1, 2)
                tc = jnp.bitwise_xor(me // 2, dm)
                return 2 * tc + tcore

            wo_col_rot = {"wo": _pair_wo_col}
        elif o_rot:
            if coll.order == "xor" and c.tp == 8:
                # Farthest-hop-first with opposite X/Y link parity per core, own last.
                def _direct_wo_col(ni):
                    is_c1 = jnp.bitwise_and(me, 1) != 0
                    if ni == 0:
                        dm = 6
                    elif ni == 1:
                        dm = 7
                    elif ni == 2:
                        dm = jnp.where(is_c1, 2, 4)
                    elif ni == 3:
                        dm = jnp.where(is_c1, 4, 2)
                    elif ni == 4:
                        dm = jnp.where(is_c1, 3, 5)
                    elif ni == 5:
                        dm = jnp.where(is_c1, 5, 3)
                    elif ni == 6:
                        dm = 1
                    else:
                        dm = 0
                    return jnp.bitwise_xor(me, dm)

                wo_col_rot = {"wo": _direct_wo_col}
            else:
                wo_col_rot = {"wo": me + 1}
        k_rot = {}
        for grp in fold_groups(c):
            # f blocks sit in pad slots by TP rank, o blocks by mesh index
            own = me if can_pair_fold else (tp_rank if grp == ("wqkvg",) else me)
            grp_g = _fold_g(c, grp)
            # Always XOR sub-block index with own % G when G == 2 so odd cores consume
            # their own already-local block at i=0 instead of stalling on partner's block.
            xor_sub = bool(grp_g == 2)
            pair_seq = bool(pair_fold_g1 and grp_g == 1)
            for name, _, _, tk, _, _ in dense_tiles(c):
                if name in grp:
                    k_rot[name] = (own, grp_g, grp_g * Hl // tk, xor_sub, pair_seq)
        ws = _WeightStream(
            W,
            S["ring"],
            S["ring_sems"],
            dense_tiles(c),
            c.stream_depth,
            col_rot=wo_col_rot,
            k_rot=k_rot,
        )
        k.ws = ws
        msem = S.get("misc_sems")

        def clear_seen(e, carry):
            S["seen"][e] = 0
            return carry

        if not c.vec_route:
            jax.lax.fori_loop(0, c.n_experts_padded, clear_seen, 0)
        # Entry barrier: no peer's remote write lands in this device's VMEM before it has
        # entered the kernel. The call aliases nothing, so its collective_id costs no copy.
        if c.tp > 1:
            barrier = pltpu.get_barrier_semaphore()
            for d in range(1, c.tp):
                pl.semaphore_signal(
                    barrier,
                    device_id=(jnp.mod(me + d, c.tp),),
                )
            pl.semaphore_wait(barrier, c.tp - 1)

        def single_row(x, multi, one):
            """``multi(x)`` -> [R, H], or in a step of at most few_rows_max rows ``one(x)``'s [F, H]

            rows (the rest zero).
            """
            if not few:
                return multi(x)
            y = one(x)
            if F == R:
                return y
            return jnp.concatenate([y, jnp.zeros((R - F, y.shape[1]), y.dtype)], axis=0)

        k.single_row = single_row

        def allreduce_row(x):
            o1_fold, o1_w = untiled_few_fold(F, H // 2)
            f1_fold, _ = untiled_few_fold(F, Hl // 2)
            if f1_fold == 1 and o1_fold > 1 and Hl // 2 > o1_w:
                o1_fold, o1_w = 1, H // 2
            xp = _pack_bf16x2(x[0:F, :])
            if o1_fold > 1:
                chunks = [xp[:, i * o1_w : (i + 1) * o1_w] for i in range(o1_fold)]
                if F * o1_fold < 8:
                    chunks.append(jnp.zeros((8 - F * o1_fold, o1_w), jnp.uint32))
                S["row1_send"][...] = jnp.concatenate(chunks, axis=0)
                pad = coll.gather_few("o1", S["row1_send"], me)
                tot = _unpack_bf16x2(pad[0])
                for d in range(1, c.tp):
                    tot = tot + _unpack_bf16x2(pad[d])
                tot = _unpack_bf16x2(_pack_bf16x2(tot))
                lo = jnp.concatenate(
                    [tot[i * F : (i + 1) * F, :o1_w] for i in range(o1_fold)],
                    axis=1,
                )
                hi = jnp.concatenate(
                    [tot[i * F : (i + 1) * F, o1_w:] for i in range(o1_fold)],
                    axis=1,
                )
                return jnp.concatenate([lo, hi], axis=1)
            S["row1_send"][...] = xp
            pad = coll.gather_few("o1", S["row1_send"], me)
            tot = _unpack_bf16x2(pad[0])
            for d in range(1, c.tp):
                tot = tot + _unpack_bf16x2(pad[d])
            return _unpack_bf16x2(_pack_bf16x2(tot))

        def allreduce(x):
            return single_row(x, allreduce_rows, allreduce_row)

        k.allreduce = allreduce

        def allreduce_rows(x):
            """f32 ``[R, H]`` partials -> bf16-exact totals: column reduce-scatter + all-gather.

            Partials travel as bf16 and are summed in f32, as the native bf16
            all-reduce.
            """
            for d in range(c.tp):
                S["xpack"][:, d * Hl // 2 : (d + 1) * Hl // 2] = _pack_bf16x2(
                    x[:, d * Hl : (d + 1) * Hl]
                )
            return allgather_sum(coll.reduce_scatter_cols("o_rs", S["xpack"], Hl // 2))

        def allgather_sum(pad):
            """Reduce-scattered column blocks in pad -> summed, all-gathered [R, H] (fold_o:

            the all-gather is only started).
            """
            if coll.pair_o_rs:
                mine = _unpack_bf16x2(pad[4])
                for d in (5, 6, 7):
                    mine = mine + _unpack_bf16x2(pad[d])
            else:
                mine = _unpack_bf16x2(pad[0])
                for d in range(1, c.tp):
                    mine = mine + _unpack_bf16x2(pad[d])
            S["pad_o_ag"][me] = _pack_bf16x2(mine)
            if c.fold_o:
                coll.all_gather_blocks_start(
                    "o_ag", S["pad_o_ag"].at[me], me, S["o_rsems"], src_in_pad=True
                )
                return None
            with _scope("o_ag"):
                pad2 = coll.all_gather(
                    "o_ag", S["pad_o_ag"].at[me], me, src_in_pad=True
                )
            return jnp.concatenate(
                [_unpack_bf16x2(pad2[d]) for d in range(c.tp)], axis=1
            )

        k.allgather_sum = allgather_sum

        def f_blocks():
            return coll.all_gather_blocks_wait(
                "f",
                S["f_send"],
                tp_rank,
                S["f_rsems"],
                src_in_pad=bool(
                    not c.pipe_ag and (not c.row_tile or c.tiled_vmem_pads)
                ),
            )

        k.f_blocks = f_blocks

        def o_blocks():
            return coll.all_gather_blocks_wait(
                "o_ag",
                S["o_send"],
                me,
                S["o_rsems"],
                src_in_pad=bool(
                    not c.pipe_ag and (not c.row_tile or c.tiled_vmem_pads)
                ),
            )

        k.o_blocks = o_blocks

        def fold_lhs(pad):
            """Per-block fold LHS: [stream part; arriving block * gains], bf16 [2R, Hl]."""

            def lhs(k):
                cols = pl.ds(pl.multiple_of(k * Hl, LANE), Hl)
                part = S["fold_x"][:, cols]
                if pad is None:
                    return part.astype(jnp.bfloat16)
                blk = _unpack_bf16x2(S[pad][k]) * S["fold_v"][0:1, cols]
                return jnp.concatenate([part, blk], axis=0).astype(jnp.bfloat16)

            return lhs

        def gathered(pad):
            return jnp.concatenate(
                [_unpack_bf16x2(S[pad][d]) for d in range(c.tp)], axis=1
            )

        def prep_fold_qkvg(pslot, sm):
            """Compute layer l's fold_x and fold_v into VMEM from h_stream and smalls."""
            g = sm[SMALL["pre_attn_w"] : SMALL["pre_attn_w"] + 1, :]
            p_alpha = S["smalls"][pslot, SMALL["ffn_alpha"] : SMALL["ffn_alpha"] + 1, :]
            p_beta = S["smalls"][pslot, SMALL["ffn_beta"] : SMALL["ffn_beta"] + 1, :]
            for d in range(c.tp):
                c_sl = pl.ds(d * Hl, Hl)
                c0, c1 = d * Hl, (d + 1) * Hl
                S["fold_x"][:, c_sl] = (
                    p_alpha[:, c0:c1] * S["h_stream"][:, c_sl] * g[:, c0:c1]
                )
            S["fold_v"][0:1, :] = p_beta * g

        def prep_fold_pool_router(sm):
            """Compute layer l's pool/router fold_x and fold_v into VMEM during o_rs flight."""
            g = sm[SMALL["pre_ffn_w"] : SMALL["pre_ffn_w"] + 1, :]
            alpha = sm[SMALL["attn_alpha"] : SMALL["attn_alpha"] + 1, :]
            beta = sm[SMALL["attn_beta"] : SMALL["attn_beta"] + 1, :]
            for d in range(c.tp):
                c_sl = pl.ds(d * Hl, Hl)
                c0, c1 = d * Hl, (d + 1) * Hl
                S["fold_x"][:, c_sl] = (
                    alpha[:, c0:c1] * S["h_stream"][:, c_sl] * g[:, c0:c1]
                )
            S["fold_v"][0:1, :] = beta * g

        def fold_qkvg(l, x, pslot, sm, nxt, prepped=False):
            """qkvg of layer l whose input stream is x plus layer l-1's ffn branch, its f still

            arriving; returns (qkvg, layer l's input stream, exact).
            """
            g = sm[SMALL["pre_attn_w"] : SMALL["pre_attn_w"] + 1, :]

            def prow(name):
                return S["smalls"][pslot, SMALL[name] : SMALL[name] + 1, :]

            if vmem_stream:
                if not prepped:
                    prep_fold_qkvg(pslot, sm)
                tn_q, nn_q = ws.ranges["wqkvg"][3], ws.ranges["wqkvg"][4]
                use_vmem_q_acc = bool(c.top_k >= 2 * nn_q and yw >= tn_q)
                sq_y_box = []

                def fold_lhs_qkvg(k_blk):
                    cols = pl.ds(pl.multiple_of(k_blk * Hl, LANE), Hl)
                    part = S["fold_x"][:, cols]
                    y_k = (
                        _unpack_bf16x2(S["pad_f"][k_blk])
                        * S["smalls"][
                            pslot, SMALL["post_ffn_w"] : SMALL["post_ffn_w"] + 1, cols
                        ]
                    )
                    S["fold_x"][:, cols] = y_k
                    sq_y_box.append(jnp.sum(jnp.square(y_k), axis=-1, keepdims=True))
                    blk = y_k * S["fold_v"][0:1, cols]
                    return jnp.concatenate([part, blk], axis=0).astype(jnp.bfloat16)

                wait_block, finish = f_blocks()
                if use_vmem_q_acc:
                    ys_f32 = S["ysend"].reshape(c.top_k, R, yw).bitcast(jnp.float32)
                    with _scope("qkvg_fold"):
                        ws.mv_fold(
                            l,
                            ("wqkvg",),
                            nxt,
                            _fold_g(c, ("wqkvg",)),
                            Hl,
                            wait_block,
                            fold_lhs_qkvg,
                            acc0_refs={
                                "wqkvg": tuple(
                                    ys_f32.at[ni, :, pl.ds(0, tn_q)]
                                    for ni in range(nn_q)
                                )
                            },
                            acc1_refs={
                                "wqkvg": tuple(
                                    ys_f32.at[nn_q + ni, :, pl.ds(0, tn_q)]
                                    for ni in range(nn_q)
                                )
                            },
                        )
                else:
                    with _scope("qkvg_fold"):
                        acc = ws.mv_fold(
                            l,
                            ("wqkvg",),
                            nxt,
                            _fold_g(c, ("wqkvg",)),
                            Hl,
                            wait_block,
                            fold_lhs_qkvg,
                        )["wqkvg"]
                p_alpha = prow("ffn_alpha")
                p_beta = prow("ffn_beta")
                s_f = jax.lax.rsqrt(_fold_square_sum(sq_y_box) * (1.0 / H) + c.post_eps)
                sq_s = jnp.zeros((R, 1), jnp.float32)
                for d in range(c.tp):
                    c_sl = pl.ds(d * Hl, Hl)
                    c0, c1 = d * Hl, (d + 1) * Hl
                    s_d = p_alpha[:, c0:c1] * S["h_stream"][:, c_sl] + p_beta[
                        :, c0:c1
                    ] * (S["fold_x"][:, c_sl] * s_f).astype(jnp.bfloat16).astype(
                        jnp.float32
                    )
                    S["h_stream"][:, c_sl] = s_d
                    sq_s = sq_s + jnp.sum(jnp.square(s_d), axis=-1, keepdims=True)
                r = jax.lax.rsqrt(sq_s * (1.0 / H) + c.rms_eps)
                sc = sm[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]
                if use_vmem_q_acc:
                    qkvg = jnp.concatenate(
                        [
                            r
                            * (
                                ys_f32[ni, :, pl.ds(0, tn_q)]
                                + s_f * ys_f32[nn_q + ni, :, pl.ds(0, tn_q)]
                            )
                            * sc[:, ni * tn_q : (ni + 1) * tn_q]
                            for ni in range(nn_q)
                        ],
                        axis=1,
                    )
                    return qkvg, None, finish
                return r * (acc[:R] + s_f * acc[R:]) * sc, None, finish

            S["fold_x"][...] = prow("ffn_alpha") * x * g
            S["fold_v"][0:1, :] = prow("ffn_beta") * prow("post_ffn_w") * g
            wait_block, finish = f_blocks()
            with _scope("qkvg_fold"):
                acc = ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    wait_block,
                    fold_lhs("pad_f"),
                )["wqkvg"]
            y = gathered("pad_f") * prow("post_ffn_w")
            s_f = jax.lax.rsqrt(
                jnp.mean(jnp.square(y), axis=-1, keepdims=True) + c.post_eps
            )
            stream = prow("ffn_alpha") * x + prow("ffn_beta") * (y * s_f).astype(
                jnp.bfloat16
            ).astype(jnp.float32)
            r = jax.lax.rsqrt(
                jnp.mean(jnp.square(stream), axis=-1, keepdims=True) + c.rms_eps
            )
            sc = sm[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]
            return r * (acc[:R] + s_f * acc[R:]) * sc, stream, finish

        def plain_qkvg(l, attn_in, sm, nxt):
            """qkvg through the fold tile order with nothing arriving (the first layer)."""
            S["fold_x"][...] = attn_in.astype(jnp.float32)
            tn_q, nn_q = ws.ranges["wqkvg"][3], ws.ranges["wqkvg"][4]
            if vmem_stream and c.top_k >= nn_q and yw >= tn_q:
                ys_f32 = S["ysend"].reshape(c.top_k, R, yw).bitcast(jnp.float32)
                ws.mv_fold(
                    l,
                    ("wqkvg",),
                    nxt,
                    _fold_g(c, ("wqkvg",)),
                    Hl,
                    lambda k: None,
                    fold_lhs(None),
                    acc0_refs={
                        "wqkvg": tuple(
                            ys_f32.at[ni, :, pl.ds(0, tn_q)] for ni in range(nn_q)
                        )
                    },
                )
                sc = sm[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]
                return jnp.concatenate(
                    [
                        ys_f32[ni, :, pl.ds(0, tn_q)]
                        * sc[:, ni * tn_q : (ni + 1) * tn_q]
                        for ni in range(nn_q)
                    ],
                    axis=1,
                )
            acc = ws.mv_fold(
                l,
                ("wqkvg",),
                nxt,
                _fold_g(c, ("wqkvg",)),
                Hl,
                lambda k: None,
                fold_lhs(None),
            )["wqkvg"]
            return acc * sm[SMALL["wqkvg_s"] : SMALL["wqkvg_s"] + 1, : c.qkvg_dim]

        def fold_pool_router(l, x, sm, nxt, prepped=False):
            """(pooled, router logits, the stream after the attention residual) of layer l, the

            o-proj all-gather still arriving; x is the layer's input stream.
            """
            g = sm[SMALL["pre_ffn_w"] : SMALL["pre_ffn_w"] + 1, :]
            alpha = sm[SMALL["attn_alpha"] : SMALL["attn_alpha"] + 1, :]
            beta = sm[SMALL["attn_beta"] : SMALL["attn_beta"] + 1, :]
            Ep = c.n_experts_padded
            if vmem_stream:
                if not prepped:
                    prep_fold_pool_router(sm)
                sq_a_box = []

                def fold_lhs_pr(k_blk):
                    cols = pl.ds(pl.multiple_of(k_blk * Hl, LANE), Hl)
                    part = S["fold_x"][:, cols]
                    a_k = _unpack_bf16x2(S["pad_o_ag"][k_blk])
                    sq_a_box.append(jnp.sum(jnp.square(a_k), axis=-1, keepdims=True))
                    blk = a_k * S["fold_v"][0:1, cols]
                    return jnp.concatenate([part, blk], axis=0).astype(jnp.bfloat16)

                wait_block, finish = o_blocks()
                names = ("wpool", "wrouter")
                use_vmem_pr_acc = bool(c.top_k >= 4 and yw >= max(Hel, Ep))
                if use_vmem_pr_acc:
                    ys_f32 = S["ysend"].reshape(c.top_k, R, yw).bitcast(jnp.float32)
                    with _scope("pool_router_fold"):
                        ws.mv_fold(
                            l,
                            names,
                            nxt,
                            _fold_g(c, names),
                            Hl,
                            wait_block,
                            fold_lhs_pr,
                            acc0_refs={
                                "wpool": ys_f32.at[0, :, pl.ds(0, Hel)],
                                "wrouter": ys_f32.at[1, :, pl.ds(0, Ep)],
                            },
                            acc1_refs={
                                "wpool": ys_f32.at[2, :, pl.ds(0, Hel)],
                                "wrouter": ys_f32.at[3, :, pl.ds(0, Ep)],
                            },
                        )
                else:
                    with _scope("pool_router_fold"):
                        acc = ws.mv_fold(
                            l,
                            names,
                            nxt,
                            _fold_g(c, names),
                            Hl,
                            wait_block,
                            fold_lhs_pr,
                        )
                s_a = jax.lax.rsqrt(_fold_square_sum(sq_a_box) * (1.0 / H) + c.post_eps)
                sq_s = jnp.zeros((R, 1), jnp.float32)
                for d in range(c.tp):
                    c_sl = pl.ds(d * Hl, Hl)
                    c0, c1 = d * Hl, (d + 1) * Hl
                    a_d = _unpack_bf16x2(S["pad_o_ag"][d])
                    s_d = alpha[:, c0:c1] * S["h_stream"][:, c_sl] + beta[:, c0:c1] * (
                        a_d * s_a
                    ).astype(jnp.bfloat16).astype(jnp.float32)
                    S["h_stream"][:, c_sl] = s_d
                    sq_s = sq_s + jnp.sum(jnp.square(s_d), axis=-1, keepdims=True)
                r = jax.lax.rsqrt(sq_s * (1.0 / H) + c.rms_eps)
                wp_sc = sm[SMALL["wpool_s"] : SMALL["wpool_s"] + 1, :Hel]
                if use_vmem_pr_acc:
                    pooled = (
                        r
                        * (
                            ys_f32[0, :, pl.ds(0, Hel)]
                            + s_a * ys_f32[2, :, pl.ds(0, Hel)]
                        )
                        * wp_sc
                    )
                    logits = (
                        r
                        * (
                            ys_f32[1, :, pl.ds(0, Ep)]
                            + s_a * ys_f32[3, :, pl.ds(0, Ep)]
                        )
                        * c.router_mult
                    )
                else:
                    pooled = r * (acc["wpool"][:R] + s_a * acc["wpool"][R:]) * wp_sc
                    logits = (
                        r
                        * (acc["wrouter"][:R] + s_a * acc["wrouter"][R:])
                        * c.router_mult
                    )
                return (
                    pooled.astype(jnp.bfloat16).astype(jnp.float32),
                    logits,
                    None,
                    finish,
                )

            S["fold_x"][...] = alpha * x * g
            S["fold_v"][0:1, :] = beta * g
            wait_block, finish = o_blocks()
            names = ("wpool", "wrouter")
            with _scope("pool_router_fold"):
                acc = ws.mv_fold(
                    l,
                    names,
                    nxt,
                    _fold_g(c, names),
                    Hl,
                    wait_block,
                    fold_lhs("pad_o_ag"),
                )
            a = gathered("pad_o_ag")
            s_a = jax.lax.rsqrt(
                jnp.mean(jnp.square(a), axis=-1, keepdims=True) + c.post_eps
            )
            stream = alpha * x + beta * (a * s_a).astype(jnp.bfloat16).astype(
                jnp.float32
            )
            r = jax.lax.rsqrt(
                jnp.mean(jnp.square(stream), axis=-1, keepdims=True) + c.rms_eps
            )

            def comb(v):
                return r * (v[:R] + s_a * v[R:])

            pooled = (
                comb(acc["wpool"]) * sm[SMALL["wpool_s"] : SMALL["wpool_s"] + 1, :Hel]
            )
            logits = comb(acc["wrouter"]) * c.router_mult
            return (
                pooled.astype(jnp.bfloat16).astype(jnp.float32),
                logits,
                stream,
                finish,
            )

        if not c.row_tile:  # the row-tiled program streams these from HBM
            # ---------------- embedding: weightless RMS norm of the bf16 rows, kept in bf16 precision
            emb_normed = (
                _rms(emb_ref[...].astype(jnp.float32), c.rms_eps)
                .astype(jnp.bfloat16)
                .astype(jnp.float32)
            )
            if vmem_stream:
                S["h_stream"][...] = emb_normed
                stream = jnp.int32(0)
            else:
                stream = emb_normed

            # ---------------- rotary rows for every row's position
            cps = []
            for b in range(R):
                p = jnp.clip(pos_ref[b], 0, c.max_position - 1)
                cp = pltpu.make_async_copy(
                    W["rope"].at[pl.ds(pl.multiple_of((p // 8) * 8, 8), 8)],
                    S["rope_blk"].at[b],
                    msem.at[b],
                )
                cp.start()
                cps.append(cp)
            rr = []
            for b in range(R):
                cps[b].wait()
                p = jnp.clip(pos_ref[b], 0, c.max_position - 1)
                sel = jax.lax.broadcasted_iota(jnp.int32, (8, 2 * hd), 0) == (
                    p - (p // 8) * 8
                )
                rr.append(
                    jnp.sum(
                        jnp.where(sel, S["rope_blk"][b], 0.0), axis=0, keepdims=True
                    )
                )
            rtab = jnp.concatenate(rr, axis=0)
            cos_x, sin_x = rtab[:, :hd], rtab[:, hd:]
            k.cos_x = cos_x
            k.sin_x = sin_x
            row_live = jax.lax.broadcasted_iota(jnp.int32, (R, 1), 0) < n_live
            k.row_live = row_live

        def flags(l):
            if isinstance(l, int):
                return (l not in gl), (l in gl)
            is_g = False
            for x in gl:
                is_g = jnp.logical_or(is_g, l == x)
            return jnp.logical_not(is_g), is_g

        k.flags = flags

        def smalls_copy(l, slot):
            return pltpu.make_async_copy(
                W["smalls"].at[l], S["smalls"].at[slot], S["small_sems"].at[slot]
            )

        k.smalls_copy = smalls_copy

        # ------------------------------------------------------------ attention
        attention = functools.partial(untiled_attn.attention, k)

        def req_geom(geo, j):
            """First cache chunk and chunk count of request j (cached keys: [first_tok, p_lo))."""
            cpt_g = geo.cp * ps
            r0 = j * q
            p_lo = pos_ref[r0]
            first_tok = _sel(geo.is_global, 0, jnp.maximum(p_lo - c.window + 1, 0))
            first_ch = first_tok // cpt_g
            n_ch = jnp.where(
                jnp.logical_and(r0 < n_live, p_lo > 0),
                (p_lo - 1) // cpt_g - first_ch + 1,
                0,
            )
            return p_lo, first_ch, n_ch

        k.req_geom = req_geom

        KR = c.kv_ring
        KG = KR // 2
        geo_global = _AttnGeom(c.chunk_pages, KG, KR, True)
        if c.swa_chunk_pages:
            geo_swa = _AttnGeom(
                c.swa_chunk_pages, c.swa_kv_group, 2 * c.swa_kv_group, False
            )

        def per_geom(is_global, fn):
            """``fn(geometry)`` for a layer: one shared body, or with swa_chunk_pages a body per layer type."""
            if not c.swa_chunk_pages:
                fn(_AttnGeom(c.chunk_pages, KG, KR, is_global))
            elif isinstance(is_global, bool):
                fn(geo_global if is_global else geo_swa)
            else:
                pl.when(is_global)(lambda: fn(geo_global))
                pl.when(jnp.logical_not(is_global))(lambda: fn(geo_swa))

        k.per_geom = per_geom

        def ring_at(geo, slot, pi):
            """Ring entry and page of page ``pi`` of chunk slot ``slot``."""
            f = c.chunk_pages // geo.cp
            if f == 1:
                return slot, pi
            if (f & (f - 1)) == 0:
                return (
                    jax.lax.shift_right_logical(slot, f.bit_length() - 1),
                    jnp.bitwise_and(slot, f - 1) * geo.cp + pi,
                )
            return slot // f, (slot % f) * geo.cp + pi

        def chunk_pages_of(geo, sg, j, ci):
            pages = []
            for pi in range(geo.cp):
                pg_no = ci * geo.cp + pi
                ent = jnp.minimum(
                    j * c.pages_per_seq + jnp.minimum(pg_no, c.pages_per_seq - 1),
                    c.n_pages_entries - 1,
                )
                pages.append(_sel(geo.is_global, pf_ref[ent], swa_page(sg, j, ent)))
            return pages

        def issue_range(geo, l, j, ci0, slot0, n):
            """Chunks ``ci0 ..

            ci0+n`` of request j into ring slots ``slot0 ..``: ONE layer branch-tree
            walk whose leaf is a small runtime loop, so the 62 leaves stay small
            (unrolled per-chunk code in every leaf bloats the kernel).
            """
            sg = 0 if geo.is_global is True else swa_group_of(l)
            kr_pow2 = (geo.kr & (geo.kr - 1)) == 0

            def leaf(ref):
                def one(u, carry):
                    slot = (
                        jnp.bitwise_and(slot0 + u, geo.kr - 1)
                        if kr_pow2
                        else (slot0 + u) % geo.kr
                    )
                    for pi, page in enumerate(chunk_pages_of(geo, sg, j, ci0 + u)):
                        start_page(ref, page, geo, slot, pi)
                    return carry

                jax.lax.fori_loop(0, n, one, 0)

            if c.kv_buf_map:
                _dispatch(kv_buf_of(l), KV_BUFS, leaf)
                return
            only = None
            if isinstance(geo.is_global, bool) and c.swa_chunk_pages:
                only = [x for x in range(c.n_layers) if (x in gl) == geo.is_global]
            _dispatch(l, KV, leaf, only)

        def ring_fp8(geo):
            return c.kv_ring_fp8 and isinstance(geo.is_global, bool)

        def kv_ring_ref(geo):
            """The KV chunk ring.

            SAL: the expert w13 slots, idle during attention (every expert DMA of the
            previous layer was waited, this layer's start after attention), as [chunk,
            sal_words, chunk tokens] u32 in the native tiling: the page DMA relayouts
            the pool's (pk, 128) tiles, so chunk loads are whole vregs.
            """
            if ring_fp8(geo):
                # [chunk, lane tile, word, LANE]: a lane tile's word rows are contiguous
                return (
                    S["kv_chunk"]
                    .bitcast(jnp.uint32)
                    .reshape(c.kv_ring, c.chunk_pages * ps // LANE, c.sal_words, LANE)
                )
            if c.kv_sal:
                # only the first kv_slots of w13 back the KV ring (slots [4:6] may alias lhs)
                kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
                w13_kv = (
                    S["w13"].at[pl.ds(0, kv_slots)]
                    if kv_slots < S["w13"].shape[0]
                    else S["w13"]
                )
                n_chunks = math.prod(w13_kv.shape) // (c.sal_words * c.chunk_pages * ps)
                return w13_kv.reshape(n_chunks, c.sal_words, c.chunk_pages * ps)
            return S["kv_chunk"]

        def ring_words(geo, slot, off=0, n=None):
            """u32 rows [off, off + n) of a ring chunk (n: sal_words) as a ref."""
            n = c.sal_words if n is None else n
            e, p = ring_at(geo, slot, 0)
            if ring_fp8(geo):
                return kv_ring_ref(geo).at[
                    e, pl.ds(p * ps // LANE, geo.cp * ps // LANE), pl.ds(off, n), :
                ]
            if geo.cp == c.chunk_pages:
                if off == 0 and n == c.sal_words:
                    return kv_ring_ref(geo).at[e]
                return kv_ring_ref(geo).at[e, pl.ds(off, n), :]
            if off == 0 and n == c.sal_words:
                return kv_ring_ref(geo).at[
                    e, :, pl.ds(pl.multiple_of(p * ps, LANE), geo.cp * ps)
                ]
            return kv_ring_ref(geo).at[
                e, pl.ds(off, n), pl.ds(pl.multiple_of(p * ps, LANE), geo.cp * ps)
            ]

        k.ring_words = ring_words

        def ring_load(geo, slot, off=0, n=None, l0=0, nl=None):
            """u32 rows [off, off + n) x tokens [l0, l0 + nl) of a ring chunk, as a value."""
            n = c.sal_words if n is None else n
            full = nl is None
            nl = geo.cp * ps if full else nl
            if not ring_fp8(geo):
                r = ring_words(geo, slot, off, n)
                return r[...] if full else r[:, pl.ds(l0, nl)]
            x = ring_words(geo, slot, off, n)
            x = (x if full else x.at[pl.ds(l0 // LANE, nl // LANE)])[...]
            return jnp.concatenate([x[t] for t in range(nl // LANE)], axis=1)

        k.ring_load = ring_load

        def chunk_dst(geo, slot, pi):
            if c.kv_sal:
                e, p = ring_at(geo, slot, pi)
                return kv_ring_ref(geo).at[e, :, pl.ds(p * ps, ps)]
            return S["kv_chunk"].at[slot, pi]

        k.chunk_dst = chunk_dst

        def page_src(ref, page):
            if c.kv_sal:  # [2 * kv_heads, hd // pk, pk, page] -> its 32-bit words, tokens on lanes
                return ref.at[page].bitcast(jnp.uint32).reshape(c.sal_words, ps)
            return ref.at[page]

        k.page_src = page_src

        def start_page(ref, page, geo, slot, pi):
            """Page pi of chunk slot: its DMA(s) into the ring, signalling the slot."""
            sem = S["kv_chunk_sems"].at[slot]
            if not ring_fp8(geo):
                pltpu.make_async_copy(
                    page_src(ref, page), chunk_dst(geo, slot, pi), sem
                ).start()
                return
            e, p = ring_at(geo, slot, pi)
            # one DMA per lane tile: pool tiles land unchanged, no stride descriptor
            for t in range(ps // LANE):
                pltpu.make_async_copy(
                    ref.at[page, :, :, :, pl.ds(t * LANE, LANE)],
                    S["kv_chunk"].at[e, p * ps // LANE + t],
                    sem,
                ).start()

        k.start_page = start_page

        def wait_chunk(geo, slot):
            if c.kv_sal:
                r = ring_words(geo, slot)
                pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()
                return
            ring = kv_ring_ref(geo)
            pltpu.make_async_copy(
                ring.at[slot], ring.at[slot], S["kv_chunk_sems"].at[slot]
            ).wait()

        k.wait_chunk = wait_chunk

        def kv_prologue(geo, l, j, slot0=0):
            # the request's first geo.kr chunks, into ring slots from slot0
            _, first_ch, n_ch = req_geom(geo, j)
            issue_range(geo, l, j, first_ch, slot0, jnp.minimum(n_ch, geo.kr))

        k.kv_prologue = kv_prologue

        def rows_at(ref, r0, n):
            """``n`` rows from a dynamic start: one-row accesses, as a multi-row dynamic sublane

            window must start at a multiple of 8.
            """
            if n % 8 == 0:  # callers' r0 is a multiple of n
                return ref[pl.ds(pl.multiple_of(r0, 8), n), :]
            return (
                jnp.concatenate([ref[pl.ds(r0 + t, 1), :] for t in range(n)], axis=0)
                if n > 1
                else ref[pl.ds(r0, 1), :]
            )

        k.rows_at = rows_at

        kv_prologue_step = functools.partial(untiled_attn.kv_prologue_step, k)
        k.kv_prologue_step = kv_prologue_step

        request_attention_body = functools.partial(
            untiled_attn.request_attention_body, k
        )
        k.request_attention_body = request_attention_body

        run_attention_requests = functools.partial(
            untiled_attn.run_attention_requests, k
        )
        k.run_attention_requests = run_attention_requests

        # ------------------------------------------------------------ MoE
        Rc = c.rows_per_dev
        k.Rc = Rc
        y_1phase = bool(vmem_stream and few and F == 1 and c.tp == 8)
        k.y_1phase = y_1phase
        y_block = c.y_block_send and c.tp > 1 and not y_1phase
        k.y_block = y_block
        use_xy_y_order = bool(
            coll.order == "xor" and c.tp == 8 and (c.row_tile == 0 or c.rows >= 32)
        )

        def y_owner_key(o):
            """Expert group index (0..tp-1, own rows last) for row owner ``o``.

            With ``use_xy_y_order`` on 2x2x1 TP=8, diagonal 2-hop owners go first (groups
            0..1), 1-hop X and Y owners alternate per group with opposite link parity on
            the two cores of each chip (groups 2..5) so both ICI links stay busy in
            parallel, partner D2D goes in group 6, and own rows stay in group 7.
            """
            if coll.order != "xor":
                return jax.lax.rem(o - me - 1 + c.tp, c.tp)
            d = jnp.bitwise_xor(o, me)
            if not use_xy_y_order:
                return (c.tp - 1) - d
            is_c1 = jnp.bitwise_and(me, 1) != 0
            in_mid = (d >= 2) & (d <= 5)
            d2 = jnp.where(is_c1 & in_mid, jnp.bitwise_xor(d, 6), d)
            return jnp.where(d2 == 3, 3, jnp.where(d2 == 4, 4, 7 - d2))

        k.y_owner_key = y_owner_key

        def blk_owner(b):
            """Owner of expert block b: peers in send order, own rows last."""
            if isinstance(b, int) and b == c.tp - 1:
                return me
            if coll.order == "xor":
                if not use_xy_y_order:
                    return jnp.bitwise_xor(me, c.tp - 1 - b)
                d2 = jnp.where(b == 3, 3, jnp.where(b == 4, 4, 7 - b))
                is_c1 = jnp.bitwise_and(me, 1) != 0
                in_mid = (d2 >= 2) & (d2 <= 5)
                d = jnp.where(is_c1 & in_mid, jnp.bitwise_xor(d2, 6), d2)
                return jnp.bitwise_xor(me, d)
            return jax.lax.rem(me + 1 + b, c.tp)

        k.blk_owner = blk_owner

        NBR = route_blocks(c)
        k.NBR = NBR

        def divmod_nn(i, d):
            """(i // d, i % d) for i >= 0: shift and mask when d is a power of two (signed //
            and % lower to ~10 scalar ops each)."""
            if d & (d - 1):
                return i // d, i % d
            return jax.lax.shift_right_logical(i, d.bit_length() - 1), jnp.bitwise_and(
                i, d - 1
            )

        k.divmod_nn = divmod_nn

        def route_get(field, i):
            """vec_route table entry (0 expert, 1 count, 2 offset, 3 pair, 5 blk_end, 6 blk_mid, 7 blk_mid8, 8 blk_mid16)."""
            if field >= 5:
                return S["route_s"][4 * NBR + 1 + (field - 5), i]
            hi, lo = divmod_nn(i, LANE)
            return S["route_s"][field * NBR + hi, lo]

        def rget(name, i):
            if not c.vec_route:
                return S[name][i]
            return route_get(
                {
                    "uniq": 0,
                    "ex_cnt": 1,
                    "ex_off": 2,
                    "perm": 3,
                    "blk_end": 5,
                    "blk_mid": 6,
                    "blk_mid8": 7,
                    "blk_mid16": 8,
                }[name],
                i,
            )

        k.rget = rget

        def unique_experts_start(ids_list, *, on_early_uniq=None):
            P = R * K
            r_of = jax.lax.broadcasted_iota(jnp.int32, (P, 1), 0) % R
            if y_block:
                # a pair's key: the y block of its row's owner (own rows last)
                o = y_rank_of_block(r_of // Rc, untiled_y_chip_perm(c))
                key = y_owner_key(o)
            else:
                key = jnp.zeros((P, 1), jnp.int32)
            S["route_v"][...] = _route_table(
                ids_list,
                n_live,
                K,
                c.n_experts_padded,
                NBR,
                key,
                c.tp,
                c.split_rows,
                on_early_uniq=on_early_uniq,
            )
            cp = pltpu.make_async_copy(S["route_v"], S["route_s"], S["route_sem"].at[0])
            cp.start()

            def finish_route():
                cp.wait()
                return S["route_s"][4 * NBR, 0]

            return finish_route

        k.unique_experts_start = unique_experts_start

        def unique_experts_vec(ids_list):
            return unique_experts_start(ids_list)()

        k.unique_experts_vec = unique_experts_vec

        unique_experts = functools.partial(untiled_moe.unique_experts, k)
        k.unique_experts = unique_experts

        moe = functools.partial(untiled_moe.moe, k)

        def prefetch_smalls(l, nxt):
            """The next layer's smalls into the slot layer l - 1 used."""
            if nxt is None:
                return
            if isinstance(l, int):
                smalls_copy(l + 1, (l + 1) % 2).start()
            else:
                pl.when(l + 1 < L)(smalls_copy(l + 1, (l + 1) % 2).start)

        k.prefetch_smalls = prefetch_smalls

        def capture(l, stream):
            for ci, cl in enumerate(c.capture_layers):
                if isinstance(l, int):
                    if l == cl:
                        src = S["h_stream"][...] if stream is None else stream
                        aux_out[:, ci * H : (ci + 1) * H] = src.astype(jnp.bfloat16)
                    continue

                @pl.when(l == cl)
                def _(ci=ci, stream=stream):
                    src = S["h_stream"][...] if stream is None else stream
                    aux_out[:, ci * H : (ci + 1) * H] = src.astype(jnp.bfloat16)

        u_ag_preps_next = bool(vmem_stream and c.fold_f)

        def layer(l, carry, kind, next_layer, prefetched, pend=False):
            """carry: the layer's input stream, or with pend (fold_f) the previous

            layer's stream before its ffn residual, whose f is still arriving. Returns
            the
            output stream, or with fold_f and a next layer the stream before the ffn
            residual.
            """
            nxt = l + 1 if next_layer else None
            slot = l % 2
            prepped = bool(u_ag_preps_next and pend)
            if not prefetched:
                smalls_copy(l, slot).start()
                ws.prologue(l)
            if not prepped:
                with _scope("smalls_wait"):
                    smalls_copy(l, slot).wait()
            sm = S["smalls"][slot]
            use_rope, is_global = flags(l)

            def row(name, n=H):
                return sm[SMALL[name] : SMALL[name] + 1, :n]

            hold = {}
            if pend:

                def qkvg_fn():
                    qkvg, hold["stream"], hold["f_finish"] = fold_qkvg(
                        l, carry, (l + 1) % 2, sm, nxt, prepped=prepped
                    )
                    return qkvg

            else:
                stream = None if vmem_stream else carry
                s_in = S["h_stream"][...] if vmem_stream else stream
                attn_in = _rms(s_in, c.rms_eps, row("pre_attn_w")).astype(jnp.bfloat16)
                if c.fold_f:
                    qkvg_fn = functools.partial(plain_qkvg, l, attn_in, sm, nxt)
                else:
                    qkvg_fn = functools.partial(ws.mv, attn_in, l, "wqkvg", nxt, sm=sm)
            o_rs_overlaps_pr = bool(vmem_stream and o_rs_streamed and c.fold_o)
            on_o_rs_flight = None
            if o_rs_overlaps_pr:

                def _prep_pr_in_o_rs():
                    prefetch_smalls(l, nxt)
                    if pend:
                        capture(l - 1, None)
                    prep_fold_pool_router(sm)

                on_o_rs_flight = _prep_pr_in_o_rs

            with _scope("attention"):
                a = attention(
                    l,
                    qkvg_fn,
                    use_rope,
                    is_global,
                    nxt,
                    sm,
                    skip_kv_prologue=prepped,
                    on_o_rs_flight=on_o_rs_flight,
                )
            if "f_finish" in hold:
                # pad_f is dedicated on untiled steps and untouched until moe's f_ag;
                # draining here hides all f_ag wait_send behind attention + o_allreduce.
                hold["f_finish"]()
            if not o_rs_overlaps_pr:
                prefetch_smalls(l, nxt)
                if pend:
                    stream = hold["stream"]
                    capture(l - 1, stream)
            elif pend:
                stream = hold["stream"]

            on_u_ag_flight = None
            if u_ag_preps_next and next_layer:

                def _prep_next_in_u_ag():
                    nslot = (l + 1) % 2
                    smalls_copy(l + 1, nslot).wait()
                    prep_fold_qkvg(slot, S["smalls"][nslot])
                    _, next_is_global = flags(l + 1)
                    k.kv_prologue_step(next_is_global, l + 1)

                on_u_ag_flight = _prep_next_in_u_ag

            if c.fold_o:

                def pool_router():
                    pooled, logits, hold["mid"], hold["o_finish"] = fold_pool_router(
                        l, stream, sm, nxt, prepped=o_rs_overlaps_pr
                    )
                    return pooled, logits, hold["o_finish"]

                with _scope("moe"):
                    f = moe(
                        l,
                        None,
                        sm,
                        kind,
                        nxt,
                        pool_router=pool_router,
                        on_u_ag_flight=on_u_ag_flight,
                    )
                stream = hold["mid"]
            else:
                a = a.astype(jnp.bfloat16).astype(jnp.float32)
                s_cur = S["h_stream"][...] if vmem_stream else stream
                s_mid = row("attn_alpha") * s_cur + row("attn_beta") * _rms(
                    a, c.post_eps
                ).astype(jnp.bfloat16).astype(jnp.float32)
                if vmem_stream:
                    S["h_stream"][...] = s_mid
                    stream = None
                else:
                    stream = s_mid
                ffn_in32 = _rms(s_mid, c.rms_eps, row("pre_ffn_w"))
                with _scope("moe"):
                    f = moe(
                        l,
                        ffn_in32,
                        sm,
                        kind,
                        nxt,
                        on_u_ag_flight=on_u_ag_flight,
                    )
            if f is None:  # fold_f: the next layer finishes the ffn residual
                return jnp.int32(0) if vmem_stream else stream
            s_cur = S["h_stream"][...] if vmem_stream else stream
            s_out = row("ffn_alpha") * s_cur + row("ffn_beta") * _rms(
                f * row("post_ffn_w"), c.post_eps
            ).astype(jnp.bfloat16).astype(jnp.float32)
            if vmem_stream:
                S["h_stream"][...] = s_out
                capture(l, None)
                return jnp.int32(0)
            capture(l, s_out)
            return s_out

        # ============================================================ row-tiled program
        # Phase by phase over the whole step: each dense weight tile and expert slab is read
        # from HBM once and applied to every row; per-row passes run RT rows at a time.
        RT = c.row_tile
        k.RT = RT
        NT = R // RT if RT else 0
        k.NT = NT
        f32, bf16 = jnp.float32, jnp.bfloat16
        k.bf16 = bf16
        k.f32 = f32

        def tsem(i):
            return S["tile_sems"].at[i]

        k.tsem = tsem

        def rows_of(t):
            return pl.ds(pl.multiple_of(t * RT, RT), RT)

        k.rows_of = rows_of

        def for_tiles(fn):
            """fn(rows, t) for every row tile in one runtime loop (one emitted body)."""

            def body(t, carry):
                fn(rows_of(t), t)
                return carry

            jax.lax.fori_loop(0, NT, body, 0)

        k.for_tiles = for_tiles

        def vpads_tiles(fn):
            """fn(rows, t) per row tile of a VMEM-pads pass: one runtime loop under
            tile_loops (unrolled tiles keep their own VMEM temporaries), else unrolled."""
            if c.tile_loops:
                for_tiles(fn)
                return
            for t in range(NT):
                fn(pl.ds(t * RT, RT), t)

        k.vpads_tiles = vpads_tiles

        def dma(src, dst, i):
            cp = pltpu.make_async_copy(src, dst, tsem(i))
            cp.start()
            cp.wait()

        k.dma = dma

        def tile_pass(loads, compute, stores=(), ready=None):
            """for_tiles with the HBM traffic double-buffered.

            Tile t + 1's loads and tile t - 1's stores fly while tile t computes.
            loads / stores: (hbm_view_of(rows), buf [2, ...]); compute(rows, t, loaded
            views) returns the values to store. ready[i](t), if given, waits until
            load i's rows of tile t have landed (a pipelined all-gather) before that
            load is issued.
            """
            nl = len(loads)
            ready = ready or [None] * nl

            def ld_start(i, t, s_):
                if ready[i] is not None:
                    ready[i](t)
                ld(i, t, s_).start()

            def ld(i, t, s_):
                src, buf = loads[i]
                return pltpu.make_async_copy(
                    src(rows_of(t)), buf.at[s_], S["pass_sems"].at[s_, i]
                )

            def st(j, t, s_):
                dst, buf = stores[j]
                return pltpu.make_async_copy(
                    buf.at[s_], dst(rows_of(t)), S["pass_sems"].at[s_, nl + j]
                )

            for i in range(nl):
                ld_start(i, 0, 0)

            def body(t, carry):
                s_ = t % 2
                for i in range(nl):
                    ld(i, t, s_).wait()

                @pl.when(t + 1 < NT)
                def _():
                    for i in range(nl):
                        ld_start(i, t + 1, 1 - s_)

                vals = compute(rows_of(t), t, [buf.at[s_] for _, buf in loads])
                for j, v in enumerate(vals):
                    pl.when(t >= 2)(lambda j=j: st(j, t - 2, s_).wait())
                    stores[j][1].at[s_][...] = v
                    st(j, t, s_).start()
                return carry

            jax.lax.fori_loop(0, NT, body, 0)
            for j in range(len(stores)):
                for t in range(max(0, NT - 2), NT):
                    st(j, t, t % 2).wait()

        k.tile_pass = tile_pass

        def stream_view(rows):
            return S["h_stream"].at[rows]

        k.stream_view = stream_view

        def tile_live(t):
            return jax.lax.broadcasted_iota(jnp.int32, (RT, 1), 0) + t * RT < n_live

        k.tile_live = tile_live

        def pad_view(pad):
            return lambda rows: pad.at[:, rows]

        k.pad_view = pad_view

        def gathered_tile(v, hl=False):
            """A row tile of an all-gathered [tp, R, w] pad -> f32 [RT, tp * width]."""
            if hl:
                return jnp.concatenate(
                    [_unpack_hl(v[d], c, for_rs=False) for d in range(c.tp)], axis=1
                )
            return jnp.concatenate([_unpack_bf16x2(v[d]) for d in range(c.tp)], axis=1)

        k.gathered_tile = gathered_tile

        tc_smap = _TC_VPADS_S if (c.tiled_vmem_pads and c.trim_sems) else _TC
        k.tc_smap = tc_smap
        tc_rmap = _TC_VPADS_R if (c.tiled_vmem_pads and c.trim_sems) else _TC
        k.tc_rmap = tc_rmap
        use_pair_y = bool(
            c.row_tile and c.tiled_pair_y >= 1 and c.tp == 8 and c.tiled_vmem_y >= 2
        )
        k.use_pair_y = use_pair_y
        stream_pair_y = bool(use_pair_y and y_block and c.pair_y_stream)
        k.stream_pair_y = stream_pair_y

        def rcopy(src, dst, peer, kind, send_kind=None):
            return pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=dst,
                send_sem=S["tc_ssems"].at[tc_smap[send_kind or kind]],
                recv_sem=S["tc_rsems"].at[tc_rmap[kind]],
                device_id=(peer,),
            )

        k.rcopy = rcopy

        def ag_tile_start(kind, src, pad, slot, t, sems):
            """Sends row tile t of src to pad[slot] on every device once it is written.

            src is VMEM [R, w] and pad HBM [tp, R, w]; the receivers' sems[t] count
            the copies.
            """
            rows = rows_of(t)
            pltpu.make_async_copy(src.at[rows], pad.at[slot, rows], sems.at[t]).start()
            for d in range(1, c.tp):
                pltpu.make_async_remote_copy(
                    src_ref=src.at[rows],
                    dst_ref=pad.at[slot, rows],
                    send_sem=S["tc_ssems"].at[_TC[kind]],
                    recv_sem=sems.at[t],
                    device_id=(coll._peer(d),),
                ).start()

        k.ag_tile_start = ag_tile_start

        def ag_tile_ready(src, pad, sems):
            """ready(t): every device's row tile t of a pipelined all-gather has landed."""

            def ready(t):
                tmpl = pltpu.make_async_copy(
                    src.at[pl.ds(0, RT)], pad.at[0, pl.ds(0, RT)], sems.at[t]
                )
                for _ in range(c.tp):
                    tmpl.wait()

            return ready

        k.ag_tile_ready = ag_tile_ready

        def ag_tile_sent(kind, src, pad):
            """Waits for this device's sends of a pipelined all-gather (before src is reused)."""
            for d in range(1, c.tp):
                rcopy(src, pad.at[0], coll._peer(d), kind).wait_send()

        k.ag_tile_sent = ag_tile_sent

        # pipe_ag: pair_ag's two-stage all-gather per row tile. A tile goes to the same core
        # of the three other chips as it is written; the consumer forwards each chip's tile to
        # its pair partner one tile ahead of its own use.
        p_core, p_chip = me % 2, me // 2
        p_partner = jnp.bitwise_xor(me, 1)

        def hag_cross(kind, src, pad, t, tsems, d):
            rows = rows_of(t)
            return pltpu.make_async_remote_copy(
                src_ref=src.at[rows],
                dst_ref=pad.at[me, rows],
                send_sem=S["tc_ssems"].at[_TC[kind]],
                recv_sem=tsems.at[t],
                device_id=(2 * jnp.bitwise_xor(p_chip, d) + p_core,),
            )

        def hag_fwd(kind, pad, t, ptsems, ck):
            rows = rows_of(t)
            return pltpu.make_async_remote_copy(
                src_ref=pad.at[2 * ck + p_core, rows],
                dst_ref=pad.at[2 * ck + p_core, rows],
                send_sem=S["ag_fwd_sems"].at[_PIPE_AG[kind]],
                recv_sem=ptsems.at[t],
                device_id=(p_partner,),
            )

        def hag_start(kind, src, pad, t, tsems):
            """Producer: row tile t of src into pad[me] here and on the other chips."""
            pad[me, rows_of(t)] = src[rows_of(t)]
            if c.pair_ag_relay:
                ptsems = S["oag_ptsems"] if kind == "o_ag" else S["fag_ptsems"]
                hag_fwd(kind, pad, t, ptsems, p_chip).start()
            for d in (1, 2, 3):
                hag_cross(kind, src, pad, t, tsems, d).start()

        k.hag_start = hag_start

        def hag_forward(kind, src, pad, tsems, t, ptsems):
            """Waits for tile t from the other chips, then forwards this core's slots to the partner."""
            for d in (1, 2, 3):
                hag_cross(kind, src, pad, t, tsems, d).wait_recv()
            if c.pair_ag_relay:
                for d in (1, 2, 3):
                    hag_fwd(kind, pad, t, ptsems, jnp.bitwise_xor(p_chip, d)).start()
            else:
                for ck in range(4):
                    hag_fwd(kind, pad, t, ptsems, ck).start()

        k.hag_forward = hag_forward

        def hag_ready(kind, pad, t, ptsems):
            for ck in range(4):
                hag_fwd(kind, pad, t, ptsems, ck).wait_recv()

        k.hag_ready = hag_ready

        # pipe_u: the u all-gather in 8-row tiles of each owner block, sent as combine writes
        # them; the forwards and waits come after the combine loop
        pipe_u = bool(c.pipe_ag and c.tiled_vmem_y < 2 and c.rows_per_dev % 8 == 0)
        k.pipe_u = pipe_u

        def drain_o_rs_sends():
            if not pipe_pair_o_rs:
                return
            obuf = S["o_buf"]
            obuf_d2d = S.get("o_buf_d2d", obuf)
            pad_d2d = S.get("pad_o_rs_d2d", S["pad_o_rs"])
            ors_kinds = ("o_rs", "o_rs1", "o_rs2", "o_rs3")
            if hl_compact_e8m0(c, for_rs=True):
                tail_r = hl_compact_tail_row(c)
                tail_h = hl_compact_tail_height(c)
                r_sl_cross = (
                    pl.ds(0, tail_r + tail_h)
                    if tail_r + tail_h < obuf.shape[1]
                    else None
                )
                r_sl_d2d = (
                    (pl.ds(0, tail_r) if tail_r < R else None)
                    if "o_buf_d2d" in S
                    else r_sl_cross
                )
            else:
                r_sl_cross = pl.ds(0, coll_r_trim) if coll_r_trim < R else None
                r_sl_d2d = r_sl_cross
            for s in range(3):
                src_s = obuf.at[s] if r_sl_cross is None else obuf.at[s, r_sl_cross]
                dst_s = (
                    S["pad_o_rs"].at[4 + s]
                    if r_sl_cross is None
                    else S["pad_o_rs"].at[4 + s, r_sl_cross]
                )
                rcopy(
                    src_s,
                    dst_s,
                    ws.phys_col("wo", PAIR_WO_OWN_NI[s]),
                    "o_rs",
                    send_kind=ors_kinds[s],
                ).wait_send()
            src_d2d = obuf_d2d.at[3] if r_sl_d2d is None else obuf_d2d.at[3, r_sl_d2d]
            dst_d2d = pad_d2d.at[3] if r_sl_d2d is None else pad_d2d.at[3, r_sl_d2d]
            pltpu.make_async_remote_copy(
                src_ref=src_d2d,
                dst_ref=dst_d2d,
                send_sem=S["pair_ssems"].at[6 + 3],
                recv_sem=S["pair_rsems"].at[6 + 3],
                device_id=(jnp.bitwise_xor(me, 1),),
            ).wait_send()

        k.drain_o_rs_sends = drain_o_rs_sends

        active_ycu = bool(c.row_tile and R >= 32)
        k.active_ycu = active_ycu
        if c.row_tile and "wunpool" in ws.ranges:
            t0_u_, t1_u_end_, tk_u_, tn_u_, nn_u_, dt_u_ = ws.ranges["wunpool"]
            nk_u_ = t1_u_end_ - t0_u_
            can_fuse_u_unpool = bool(
                active_ycu
                and c.tiled_vmem_pads
                and c.tp == 8
                and c.pair_ag >= 1
                and not c.pipe_ag
                and not pipe_u
                and (
                    Rc in (4, 6)
                    or (Rc >= 8 and Rc % 8 == 0)
                    or tiled_u_stream_halves(c)
                )
                and nk_u_ in (2, 4)
                and tk_u_ == He // nk_u_
                and nn_u_ == 1
                and tn_u_ == Hl
                and jnp.dtype(dt_u_) == jnp.dtype(jnp.float8_e4m3fn)
            )
        else:
            can_fuse_u_unpool = False
        k.can_fuse_u_unpool = can_fuse_u_unpool
        k.defer_u_send = bool(can_fuse_u_unpool and c.fold_f and c.tiled_vmem_y >= 2)

        def u_drain_sends():
            if not can_fuse_u_unpool:
                return
            ik_u = coll.kinds["u"]
            u_src = (
                S["pad_u"].at[me]
                if (c.tiled_vmem_y >= 2 or _alias_u_padu(c))
                else S["u_send"]
            )
            partner_u = jnp.bitwise_xor(me, 1)
            u_rsem_me = (
                S["u_rsems"].at[0, me]
                if S["u_rsems"].ndim == 2
                else S["u_rsems"].at[me]
            )
            if c.u_live_gate and not use_pair_y:
                chip_perm_u = tiled_y_chip_perm(c)

                def _u_owner_live(o):
                    return y_block_of_rank(o, chip_perm_u) * Rc < n_live

                def _drain_cross():
                    for _ in range(3):
                        pltpu.make_async_remote_copy(
                            src_ref=u_src,
                            dst_ref=S["pad_u"].at[me],
                            send_sem=S["coll_ssems"].at[ik_u],
                            recv_sem=u_rsem_me,
                            device_id=(me,),
                        ).wait_send()

                pl.when(_u_owner_live(me))(_drain_cross)
                core_u = me % 2
                pair_wait = pltpu.make_async_remote_copy(
                    src_ref=u_src,
                    dst_ref=S["pad_u"].at[me],
                    send_sem=S["pair_ssems"].at[ik_u],
                    recv_sem=u_rsem_me,
                    device_id=(partner_u,),
                ).wait_send
                for ch in range(4):
                    pl.when(_u_owner_live(2 * ch + core_u))(pair_wait)
                return
            for _ in range(3):
                pltpu.make_async_remote_copy(
                    src_ref=u_src,
                    dst_ref=S["pad_u"].at[me],
                    send_sem=S["coll_ssems"].at[ik_u],
                    recv_sem=u_rsem_me,
                    device_id=(me,),
                ).wait_send()
            for _ in range(4):
                pltpu.make_async_remote_copy(
                    src_ref=u_src,
                    dst_ref=S["pad_u"].at[me],
                    send_sem=S["pair_ssems"].at[ik_u],
                    recv_sem=u_rsem_me,
                    device_id=(partner_u,),
                ).wait_send()

        k.u_drain_sends = u_drain_sends
        n_ut = c.rows_per_dev // 8
        u_alias = _alias_u_padu(c)

        def u_rows(j):
            return pl.ds(pl.multiple_of(j * 8, 8), 8)

        def u_cross(j, d):
            src = S["pad_u"].at[me, u_rows(j)] if u_alias else S["u_send"].at[u_rows(j)]
            rsem = (
                S["uag_tsems"].at[j, p_chip]
                if c.pair_ag_relay
                else S["uag_tsems"].at[j]
            )
            return pltpu.make_async_remote_copy(
                src_ref=src,
                dst_ref=S["pad_u"].at[me, u_rows(j)],
                send_sem=S["tc_ssems"].at[_TC["u"]],
                recv_sem=rsem,
                device_id=(2 * jnp.bitwise_xor(p_chip, d) + p_core,),
            )

        def u_fwd(j, ck):
            return pltpu.make_async_remote_copy(
                src_ref=S["pad_u"].at[2 * ck + p_core, u_rows(j)],
                dst_ref=S["pad_u"].at[2 * ck + p_core, u_rows(j)],
                send_sem=S["ag_fwd_sems"].at[_PIPE_AG["u"]],
                recv_sem=S["uag_ptsems"].at[j],
                device_id=(p_partner,),
            )

        def u_start(j):
            if not u_alias:
                S["pad_u"][me, u_rows(j)] = S["u_send"][u_rows(j)]
            if c.pair_ag_relay:
                u_fwd(j, p_chip).start()
            for d in (1, 2, 3):
                u_cross(j, d).start()

        k.u_start = u_start

        def u_finish():
            """Every owner block's tiles here: cross arrivals forwarded, forwards received."""
            if c.pair_ag_relay:
                for j in range(n_ut):
                    tmpl = S["pad_u"].at[0, u_rows(j)]
                    for d in (1, 2, 3):
                        far_chip = jnp.bitwise_xor(p_chip, d)
                        pltpu.make_async_copy(
                            tmpl, tmpl, S["uag_tsems"].at[j, far_chip]
                        ).wait()
                        u_fwd(j, far_chip).start()
            else:
                for j in range(n_ut):
                    for d in (1, 2, 3):
                        u_cross(j, d).wait_recv()
                    for ck in range(4):
                        u_fwd(j, ck).start()
            for j in range(n_ut):
                for ck in range(4):
                    u_fwd(j, ck).wait_recv()
            for j in range(n_ut):
                for d in (1, 2, 3):
                    u_cross(j, d).wait_send()
                for ck in range(4):
                    u_fwd(j, ck).wait_send()

        k.u_finish = u_finish

        def hag_sent(kind, src, pad, tsems, ptsems):
            for t in range(NT):
                for d in (1, 2, 3):
                    hag_cross(kind, src, pad, t, tsems, d).wait_send()
                for ck in range(4):
                    hag_fwd(kind, pad, t, ptsems, ck).wait_send()

        k.hag_sent = hag_sent

        def ag_start(kind, src, dst, live=None):
            """src (VMEM) into dst, the same HBM region on every device; returns the wait.

            live(m): whether device m's part is needed (dead parts are neither sent
            nor waited).
            """
            local = pltpu.make_async_copy(src, dst, tsem(_TS_LOCAL))
            local.start()
            cps = [
                (coll._peer(d), rcopy(src, dst, coll._peer(d), kind))
                for d in range(1, c.tp)
            ]

            def start():
                for _, cp in cps:
                    cp.start()

            if live is None:
                start()
            else:
                pl.when(live(me))(start)

            def wait():
                local.wait()
                if live is None:
                    for _, cp in cps:
                        cp.wait()
                    return

                def wait_sends():
                    for _, cp in cps:
                        cp.wait_send()

                pl.when(live(me))(wait_sends)
                for peer, cp in cps:
                    pl.when(live(peer))(cp.wait_recv)

            return wait

        k.ag_start = ag_start

        route_tiled = functools.partial(tiled_attn.route_tiled, k)
        k.route_tiled = route_tiled

        def mv_tiled(l, name, nxt, smr, col_off=None, on_col=None, *, on_col_val=None):
            """S["lhs"] [R, K] @ W_l[name] -> S["acc"] columns (scaled fp8); on_col(ni, col) once

            column tile ni is final. One MXU pass per mv_rows rows per weight tile.
            When ``on_col_val`` is provided and ``nk == 1 and MR == R``, the scaled
            dot output is passed directly to ``on_col_val(ni, col, part)`` without
            an intermediate ``S["acc"]`` store/reload round-trip.
            """
            assert name not in ws.k_rot
            t0, t1, tk, tn, nn, dt = ws.ranges[name]
            nk = (t1 - t0) // nn
            is_fp8 = jnp.dtype(dt) == jnp.dtype(jnp.float8_e4m3fn)
            MR = min(R, c.mv_rows)
            assert R % MR == 0
            direct_val = bool(on_col_val is not None and nk == 1 and MR == R)
            for t in range(t0, t1):
                with _scope("ring_wait"):
                    ws._copy(l, t).wait()
                _, ki, ni, _, _, _ = ws.tiles[t]
                col = ws.phys_col(name, ni)
                c0 = ni * tn if col_off is None else col_off(ni)
                part_val = None
                if lhs_3d:
                    assert tk % Hl == 0
                    b0 = (ki * tk) // Hl
                    nb = tk // Hl
                    w_split = ws.tile_val(l, t) if nb == 1 else None
                    w_ref = None if w_split is not None else ws.tile_ref(l, t)
                    for m0 in range(0, R, MR):
                        part = None
                        for bi in range(nb):
                            lhs_b = S["lhs"][b0 + bi, pl.ds(m0, MR)]
                            if w_split is not None:
                                p_b = _dot_tile(lhs_b, w_split)
                            else:
                                w_b = w_ref[pl.ds(bi * Hl, Hl), pl.ds(0, tn)]
                                p_b = jnp.dot(lhs_b, w_b, preferred_element_type=f32)
                            part = p_b if part is None else part + p_b
                        if ki > 0:
                            part = S["acc"][pl.ds(m0, MR), pl.ds(c0, tn)] + part
                        if ki == nk - 1 and is_fp8:
                            r = SMALL[name + "_s"]
                            sc_col = (
                                smr[r : r + 1, pl.ds(ni * tn, tn)]
                                if isinstance(col, int)
                                else smr[
                                    r : r + 1,
                                    pl.ds(pl.multiple_of(col * tn, LANE), tn),
                                ]
                            )
                            part = part * sc_col
                        if direct_val:
                            part_val = part
                        else:
                            S["acc"][pl.ds(m0, MR), pl.ds(c0, tn)] = part
                else:
                    w = ws.tile_val(l, t)
                    for m0 in range(0, R, MR):
                        lhs_sub = S["lhs"][pl.ds(m0, MR), pl.ds(ki * tk, tk)]
                        part = _dot_tile(lhs_sub, w)
                        if ki > 0:
                            part = S["acc"][pl.ds(m0, MR), pl.ds(c0, tn)] + part
                        if ki == nk - 1 and is_fp8:
                            r = SMALL[name + "_s"]
                            sc_col = (
                                smr[r : r + 1, pl.ds(ni * tn, tn)]
                                if isinstance(col, int)
                                else smr[
                                    r : r + 1,
                                    pl.ds(pl.multiple_of(col * tn, LANE), tn),
                                ]
                            )
                            part = part * sc_col
                        if direct_val:
                            part_val = part
                        else:
                            S["acc"][pl.ds(m0, MR), pl.ds(c0, tn)] = part
                ws.refill(l, t, nxt)
                if direct_val:
                    on_col_val(ni, col, part_val)
                elif on_col is not None and ki == nk - 1:
                    on_col(ni, col)

        k.mv_tiled = mv_tiled

        def tiled_fold_lhs(
            pad,
            *,
            split_pair=False,
            ss_buf=None,
            post_w_smr=None,
            post_w_row=None,
            from_h_stream=False,
        ):
            partials = {}
            use_compact = hl_compact_e8m0(c, for_rs=False)
            use_int8 = use_compact or bool(
                c.row_tile and c.tiled_vmem_pads and coll_fp8_mode(c) >= 1
            )
            fv_packed = S["fold_v"].shape[1] == LANE
            fv_nt = Hl // LANE

            def lhs(k, rs=None):
                cols = pl.ds(pl.multiple_of(k * Hl, LANE), Hl)
                r_sl = pl.ds(0, R) if rs is None else rs
                fv0_sl = pl.ds(pl.multiple_of(k * (2 * fv_nt), 8), fv_nt)
                fv1_sl = pl.ds(pl.multiple_of(k * (2 * fv_nt) + fv_nt, 8), fv_nt)
                if pad is None:
                    if lhs_3d:
                        return S["lhs"][k] if rs is None else S["lhs"][k, rs]
                    return S["lhs"][r_sl, cols]
                if ss_buf is not None:
                    r_base = 0 if rs is None else rs.start
                    if use_int8:
                        # Stream 128-col strips from packed INT8 pad so only one f32 strip
                        # is live alongside sc_tile and ss_k (avoids [rc, Hl] f32 spills).
                        n = Hl // 4
                        q_tiles = n // LANE
                        if use_compact:
                            sc_tile = _read_e8m0_scale(S[pad].at[k], rs, c)
                        else:
                            sc_tile = jax.lax.bitcast_convert_type(
                                S[pad][k, r_sl, pl.ds(n, LANE)], f32
                            )
                        fv0_8 = S["fold_v"][fv0_sl, :] if fv_packed else None
                        ss_k = None
                        blk_tiles = [None] * (Hl // LANE)
                        for ti in range(q_tiles):
                            wd = jax.lax.bitcast_convert_type(
                                S[pad][k, r_sl, pl.ds(ti * LANE, LANE)], jnp.int32
                            )
                            for b, lsh in ((0, 24), (1, 16), (2, 8), (3, 0)):
                                col_idx = b * q_tiles + ti
                                c_t = pl.ds(
                                    pl.multiple_of(k * Hl + col_idx * LANE, LANE),
                                    LANE,
                                )
                                qb = ((wd << lsh) >> 24 if lsh else (wd >> 24)).astype(
                                    f32
                                )
                                yv = qb * sc_tile
                                if post_w_smr is not None:
                                    yv = (
                                        yv
                                        * post_w_smr[post_w_row : post_w_row + 1, c_t]
                                    )
                                sq = yv * yv
                                ss_k = sq if ss_k is None else (ss_k + sq)
                                fv_t = (
                                    fv0_8[col_idx : col_idx + 1, :]
                                    if fv_packed
                                    else S["fold_v"][0:1, c_t]
                                )
                                blk_tiles[col_idx] = (yv * fv_t).astype(bf16)
                        blk = jnp.concatenate(blk_tiles, axis=1)
                    else:
                        raw = _unpack_hl_ref(S[pad].at[k], rs, c, for_rs=False)
                        yv = (
                            raw * post_w_smr[post_w_row : post_w_row + 1, cols]
                            if post_w_smr is not None
                            else raw
                        )
                        ss_k = None
                        for kk in range(Hl // LANE):
                            tk = yv[:, kk * LANE : (kk + 1) * LANE]
                            sq = tk * tk
                            ss_k = sq if ss_k is None else (ss_k + sq)
                        if fv_packed:
                            fv0_8 = S["fold_v"][fv0_sl, :]
                            fv_row = jnp.concatenate(
                                [fv0_8[ti : ti + 1, :] for ti in range(fv_nt)], axis=1
                            )
                        else:
                            fv_row = S["fold_v"][0:1, cols]
                        blk = (yv * fv_row).astype(bf16)
                    if c.tp == 8 and "fold_stage" in S:
                        # Stream each shard's lane-squares into fold_stage (both halves:
                        # ss_buf = [:, 0:LANE], s_tmp = [:, LANE:2*LANE]) using the exact
                        # _fold_square_sum binary tree, cutting live chunk_sums VREGs
                        # from 32-64 down to 0-12 with zero extra VMEM.
                        s_tmp = S["fold_stage"].at[:, pl.ds(LANE, LANE)]
                        st = partials.setdefault(r_base, {"i": 0, "saved": []})
                        _stream_fold_square_step(
                            st, ss_k, ss_buf, s_tmp, r_sl, paired=pair_fold_g1
                        )
                    else:
                        chunk_sums = partials.setdefault(r_base, [])
                        chunk_sums.append(ss_k)
                        if R >= 256 and c.tp == 8 and not pair_fold_g1:
                            # Stage the left subtree in fold_stage so each row chunk
                            # needs only four live leaves (32 KiB each for 64 rows).
                            # XOR traversal makes these the two sibling halves.
                            if len(chunk_sums) == 4:
                                ss_buf[r_sl, :] = _fold_square_sum(chunk_sums)
                            elif len(chunk_sums) == 8:
                                ss_buf[r_sl, :] = ss_buf[r_sl, :] + _fold_square_sum(
                                    chunk_sums[4:]
                                )
                        elif len(chunk_sums) == c.tp:
                            ss_buf[r_sl, :] = _fold_square_sum(chunk_sums, pair_fold_g1)
                else:
                    raw = _unpack_hl_ref(S[pad].at[k], rs, c, for_rs=False)
                    if fv_packed:
                        fv0_8 = S["fold_v"][fv0_sl, :]
                        fv_row = jnp.concatenate(
                            [fv0_8[ti : ti + 1, :] for ti in range(fv_nt)], axis=1
                        )
                    else:
                        fv_row = S["fold_v"][0:1, cols]
                    blk = (raw * fv_row).astype(bf16)
                if from_h_stream:
                    # Fuse _fold_lhs / _fold_lhs_o directly into mv_fold so h_stream is read
                    # once overlapped with MXU execution (zero S["lhs"] VMEM round-trip).
                    fv1_8 = S["fold_v"][fv1_sl, :] if fv_packed else None
                    part_tiles = [
                        (
                            S["h_stream"][
                                r_sl,
                                pl.ds(pl.multiple_of(k * Hl + ti * LANE, LANE), LANE),
                            ]
                            * (
                                fv1_8[ti : ti + 1, :]
                                if fv_packed
                                else S["fold_v"][
                                    1:2,
                                    pl.ds(
                                        pl.multiple_of(k * Hl + ti * LANE, LANE), LANE
                                    ),
                                ]
                            )
                        ).astype(bf16)
                        for ti in range(Hl // LANE)
                    ]
                    part = jnp.concatenate(part_tiles, axis=1)
                elif lhs_3d:
                    part = S["lhs"][k] if rs is None else S["lhs"][k, rs]
                else:
                    part = S["lhs"][r_sl, cols]
                if split_pair:
                    return (part, blk)
                return jnp.concatenate([part, blk], axis=0)

            return lhs

        k.tiled_fold_lhs = tiled_fold_lhs

        attention_tiled = functools.partial(tiled_attn.attention_tiled, k)
        k.attention_tiled = attention_tiled
        k.fill_fold_v_pool_router = functools.partial(
            tiled_moe.fill_fold_v_pool_router, k
        )
        k.prep_o_fold_in_ors = bool(
            ep is None and c.fold_o and pipe_pair_o_rs and c.tiled_vmem_pads
        )

        expert_io_tiled = functools.partial(tiled_moe.expert_io_tiled, k)
        k.expert_io_tiled = expert_io_tiled

        moe_tiled = functools.partial(tiled_moe.moe_tiled, k)
        k.moe_tiled = moe_tiled

        def capture_tile(l, rows, s):
            for ci, cl in enumerate(c.capture_layers):

                def write(ci=ci):
                    val = S["h_stream"][rows] if s is None else s
                    if _alias_btile_lhs(c):
                        if lhs_3d:
                            for d in range(c.tp):
                                S["lhs"][d, rows] = val[
                                    :, d * Hl : (d + 1) * Hl
                                ].astype(bf16)
                                dma(
                                    S["lhs"].at[d, rows],
                                    aux_out.at[rows, pl.ds(ci * H + d * Hl, Hl)],
                                    _TS_AUX,
                                )
                        else:
                            S["lhs"][rows] = val.astype(bf16)
                            dma(
                                S["lhs"].at[rows],
                                aux_out.at[rows, pl.ds(ci * H, H)],
                                _TS_AUX,
                            )
                    else:
                        S["btile"][...] = val.astype(bf16)
                        dma(S["btile"], aux_out.at[rows, pl.ds(ci * H, H)], _TS_AUX)

                if isinstance(l, int):
                    if l == cl:
                        write()
                    continue
                pl.when(l == cl)(write)

        k.capture_tile = capture_tile

        layer_tiled = functools.partial(tiled_layer.layer_tiled, k)
        k.layer_tiled = layer_tiled

        tiled_main = functools.partial(tiled_layer.tiled_main, k)

        if c.row_tile:
            tiled_main()
            return

        # every layer but the last prefetches the next one's smalls and tiles
        state = {"pref": False, "pend": False}

        def emit(l, stream, kind, next_layer):
            stream = layer(l, stream, kind, next_layer, state["pref"], state["pend"])
            state["pref"] = next_layer
            state["pend"] = c.fold_f and next_layer
            return stream

        def rolled(i, v):
            # every rolled layer follows a layer that left its f in flight (with fold_f)
            assert state["pend"] == c.fold_f
            return layer(i, v, "fp4", True, True, c.fold_f)

        for l in range(L):
            if roll_lo is not None and l == roll_lo and l < roll_hi:
                lo, hi = l, roll_hi
                if not state["pref"]:
                    stream = emit(lo, stream, "fp4", next_layer=lo + 1 < L)
                    lo += 1
                if hi > lo:
                    if hi < L:
                        stream = jax.lax.fori_loop(lo, hi, rolled, stream)
                        state["pref"] = True
                    else:
                        if hi - 1 > lo:
                            stream = jax.lax.fori_loop(lo, hi - 1, rolled, stream)
                        state["pref"] = True
                        stream = emit(hi - 1, stream, "fp4", next_layer=False)
            elif roll_lo is None or not (roll_lo <= l < roll_hi):
                stream = emit(l, stream, c.expert_kinds[l], next_layer=l + 1 < L)
        # ---------------- final norm (on the bf16-cast stream, as the native path)
        PH_final = pltpu.make_async_copy(
            W["final_norm"], S["final_norm"], msem.at[R + 2]
        )
        PH_final.start()
        PH_final.wait()
        final_s = S["h_stream"][...] if vmem_stream else stream
        hidden = _rms(
            final_s.astype(jnp.bfloat16).astype(jnp.float32),
            c.rms_eps,
            S["final_norm"][0:1, :],
        )
        hid_out[...] = jnp.where(row_live, hidden, 0.0).astype(jnp.bfloat16)
        if ncap == 0:
            aux_out[...] = jnp.zeros(aux_out.shape, aux_out.dtype)

    return kernel, scratch, hbm_scratch


def _is_hbm(ref) -> bool:
    return getattr(ref, "memory_space", None) == pltpu.HBM


def megakernel_call(cfg: MKConfig, axis: str = "model", ep: EPHook | None = None):
    """``f(meta, pos, pages_full, pages_swa, emb, *weights, *experts, *kv) -> (hidden, aux, newkv)``

    for one device (call inside ``shard_map``).
    """
    kernel, scratch, hbm_scratch = build_kernel(cfg, axis, ep)
    B = cfg.n_kv_buffers
    nw = len(WEIGHT_NAMES)
    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    ncap = len(cfg.capture_layers)
    aux_w = ncap * cfg.hidden if ncap else LANE

    def call(meta, pos, pages_full, pages_swa, emb, *rest):
        weights = rest[:nw]
        ne = n_expert_refs(cfg)
        experts = rest[nw : nw + ne]
        kv = rest[nw + ne :]
        assert len(kv) == B
        out_shape = [
            jax.ShapeDtypeStruct((cfg.rows, cfg.hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((cfg.rows, aux_w), jnp.bfloat16),
            jax.ShapeDtypeStruct(
                newkv_shape(cfg), jnp.uint32 if cfg.kv_sal else jnp.bfloat16
            ),
        ] + [jax.ShapeDtypeStruct(r.shape, r.dtype) for _, r in hbm_scratch]
        has_lmap = bool(cfg.kv_buf_map)
        lmap_args = (
            (
                jnp.asarray(
                    [
                        *cfg.kv_buf_map,
                        *(cfg.swa_group_map or (0,) * cfg.n_layers),
                    ],
                    dtype=jnp.int32,
                ),
            )
            if has_lmap
            else ()
        )
        # The pools are read-only here. With any remote DMA in the kernel XLA treats the call
        # as a collective and copies every aliased operand: the in-place write is kv_write_call.
        f = pl.pallas_call(
            kernel,
            out_shape=out_shape,
            in_specs=[smem] * 3
            + [hbm if cfg.swa_window_table else smem]
            + [hbm if cfg.row_tile else vmem]
            + [hbm] * (nw + n_expert_refs(cfg) + B)
            + ([smem] if has_lmap else []),  # emb: bf16 rows, or the f32 stream
            out_specs=([hbm, hbm, hbm] if cfg.row_tile else [vmem, vmem, hbm])
            + [hbm] * len(hbm_scratch),
            scratch_shapes=[s for _, s in scratch],
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=cfg.vmem_limit_bytes,
                collective_id=_COLLECTIVE_ID if cfg.tp > 1 else None,
                # each checked DMA issue adds ~22 serial bundles (shalt.err chain)
                disable_bounds_checks=True,
            ),
            name=f"muse_{'ep_' if ep else ''}megakernel_r{cfg.rows}_q{cfg.rows_per_req}",
        )
        if cfg.swa_window_table:
            pages_swa = pad_table(cfg, pages_swa)
        out = f(
            meta, pos, pages_full, pages_swa, emb, *weights, *experts, *kv, *lmap_args
        )
        return tuple(out[:3])

    return call


def newkv_shape(cfg: MKConfig):
    if cfg.kv_sal:  # new token columns of a page block, [slot * words + word, row]
        return (cfg.n_layers, cfg.sal_words, cfg.rows)
    return (
        cfg.n_layers,
        cfg.rows,
        cfg.pool_kv_heads,
        2,
        cfg.pool_padded_head_dim,
    )


def _kv_write_sal_call(cfg: MKConfig):
    """SAL pools: vectorized, half-page (128-token), double-buffered SAL KV scatter."""
    return _kv_write_sal_call_fast(cfg)


def _kv_write_sal_call_fast(cfg: MKConfig):
    """Vectorized, half-page (128-token), 3-slot pipelined SAL KV scatter.

    Replaces the per-token O(q * R) cross-lane reduction with a single lane roll
    (`pltpu.roll`) over a 128-token lane-aligned half-page tile, groups layers into
    8-layer DMA read/write batches so the compiler schedules ``vld -> vrot -> vsel
    -> vst`` barrier-free across 8 layers per group (zero VRF spills, 3x faster),
    and uses a 3-slot ring so write drains target slot ``i - 2`` without stalling.
    """
    L, B, R, ps, q = (
        cfg.n_layers,
        cfg.n_kv_buffers,
        cfg.rows,
        cfg.page_size,
        cfg.rows_per_req,
    )
    gl = set(cfg.global_layers)
    nw = cfg.sal_words
    KVW = 2 * TABLE_ALIGN
    tp_pad = table_entries_padded(cfg)
    use_half = (ps > LANE) and (ps % LANE == 0)
    tile_w = LANE if use_half else ps
    halves_per_page = ps // tile_w
    tile_block = (*cfg.sal_block[:3], tile_w)
    max_items = max(2 * cfg.n_req, 8)
    # 3-slot ring eliminates write-drain stalls (draining writes issued 2 items ago);
    # 8-layer DMA groups eliminate per-layer DMA-wait barriers blocking XLU roll overlap.
    n_slots = 3
    layer_group = 8
    groups = [(g0, min(g0 + layer_group, L)) for g0 in range(0, L, layer_group)]
    n_grps = len(groups)

    def kernel(meta_ref, pos_ref, pf_ref, psw_ref, newkv, *rest):
        kv_out = rest[B : 2 * B]
        blk, new_v, rsem, wsem, nsem, item_req, item_half = rest[2 * B : 2 * B + 7]
        if cfg.swa_window_table:
            swin, sbase, ssem = rest[2 * B + 7 : 2 * B + 10]
        n_live = meta_ref[0]
        # Start newkv -> VMEM copy early; overlaps item-list build and item 0 HBM reads.
        nv_cp = pltpu.make_async_copy(newkv, new_v, nsem.at[0])
        nv_cp.start()

        lane_tile = jax.lax.broadcasted_iota(jnp.int32, (1, tile_w), 1)
        col = jax.lax.broadcasted_iota(jnp.int32, (1, R), 1)
        n_req_live = jnp.minimum((n_live + q - 1) // q, cfg.n_req)

        # Build flat list of (req_j, half_no) items in SMEM (at most 2 per request).
        def build_items(j, cnt):
            first_h = pos_ref[j * q] // tile_w
            last_h = pos_ref[jnp.minimum(j * q + q - 1, n_live - 1)] // tile_w
            item_req[cnt] = j
            item_half[cnt] = first_h
            cnt1 = cnt + 1

            @pl.when(last_h != first_h)
            def _():
                item_req[cnt1] = j
                item_half[cnt1] = last_h

            return cnt1 + (last_h != first_h).astype(jnp.int32)

        n_items = jax.lax.fori_loop(0, n_req_live, build_items, jnp.int32(0))

        def kv_slice(b, pg, h_off):
            if use_half:
                return kv_out[b].at[pg, :, :, :, pl.ds(h_off, tile_w)]
            return kv_out[b].at[pg]

        tmpl_kv = kv_slice(0, 0, 0)

        def page_of(s, l, j, pg_no):
            ent = jnp.minimum(j * cfg.pages_per_seq + pg_no, cfg.n_pages_entries - 1)
            if l in gl:
                return pf_ref[ent]
            sg = cfg.layer_swa_group(l)
            if not cfg.swa_window_table:
                return psw_ref[sg * cfg.n_pages_entries + ent]
            return swin[
                s, sg * KVW + jnp.clip(ent - sbase[s] * TABLE_ALIGN, 0, KVW - 1)
            ]

        def load_swa(s, j, pg_no):
            unit = jnp.minimum(
                (j * cfg.pages_per_seq + pg_no) // TABLE_ALIGN,
                (tp_pad - KVW) // TABLE_ALIGN,
            )
            sbase[s] = unit
            for sg in range(cfg.n_swa_groups):
                start = pl.multiple_of(sg * tp_pad + unit * TABLE_ALIGN, TABLE_ALIGN)
                pltpu.make_async_copy(
                    psw_ref.at[pl.ds(start, KVW)],
                    swin.at[s, pl.ds(sg * KVW, KVW)],
                    ssem.at[s],
                ).start()
            pltpu.make_async_copy(swin.at[s], swin.at[s], ssem.at[s]).wait()

        def half_coords(half_no):
            if not use_half:
                return half_no, 0
            pg_no = half_no // halves_per_page
            h_in = half_no - pg_no * halves_per_page
            return pg_no, pl.multiple_of(h_in * tile_w, LANE)

        def start_reads(s, j, half_no):
            pg_no, h_off = half_coords(half_no)
            if cfg.swa_window_table:
                load_swa(s, j, pg_no)
            for gi, (g0, g1) in enumerate(groups):
                sem = rsem.at[s, gi]
                for l in range(g0, g1):
                    b = cfg.layer_kv_buf(l)
                    pg = page_of(s, l, j, pg_no)
                    pltpu.make_async_copy(
                        kv_slice(b, pg, h_off), blk.at[s, l], sem
                    ).start()

        def wait_group_reads(s, gi, g0, g1):
            cnt = g1 - g0
            if cnt == 1:
                pltpu.make_async_copy(tmpl_kv, blk.at[s, g0], rsem.at[s, gi]).wait()
            else:
                grp_ref = blk.at[s, pl.ds(g0, cnt)]
                pltpu.make_async_copy(grp_ref, grp_ref, rsem.at[s, gi]).wait()

        def drain_writes(s):
            slot_ref = blk.at[s]
            pltpu.make_async_copy(slot_ref, slot_ref, wsem.at[s]).wait()

        def load_nv_tile(l, r0):
            if R == LANE:
                return new_v[l]
            if R < LANE:
                return jnp.concatenate(
                    [new_v[l], jnp.zeros((nw, LANE - R), jnp.uint32)], axis=1
                )
            n_full = R // LANE
            tail = R % LANE

            def get_chunk(ci):
                if tail == 0:
                    return new_v[l, :, pl.ds(pl.multiple_of(ci * LANE, LANE), LANE)]
                c_full = new_v[
                    l,
                    :,
                    pl.ds(
                        pl.multiple_of(jnp.minimum(ci, n_full - 1) * LANE, LANE), LANE
                    ),
                ]
                c_tail = jnp.concatenate(
                    [
                        new_v[l, :, pl.ds(n_full * LANE, tail)],
                        jnp.zeros((nw, LANE - tail), jnp.uint32),
                    ],
                    axis=1,
                )
                return jnp.where(ci < n_full, c_full, c_tail)

            t0 = r0 // LANE
            if LANE % q == 0:
                return get_chunk(t0)
            t1 = jnp.minimum((r0 + q - 1) // LANE, (R - 1) // LANE)
            lo = get_chunk(t0)
            hi = get_chunk(t1)
            r0_mod = jnp.bitwise_and(r0, LANE - 1)
            return jnp.where((t1 == t0) | (lane_tile >= r0_mod), lo, hi)

        def merge_and_write(s, j, half_no):
            pg_no, h_off = half_coords(half_no)
            r0 = j * q
            n_tok = jnp.minimum(q, n_live - r0)
            p0 = pos_ref[r0]
            is_consec = jnp.bool_(True)
            for t in range(1, q):
                r_t = jnp.minimum(r0 + t, R - 1)
                is_consec = is_consec & ((r0 + t >= n_live) | (pos_ref[r_t] == p0 + t))
            sh = jnp.bitwise_and(p0 - r0, LANE - 1)
            tok_pos = half_no * tile_w + lane_tile
            hit_mask = (tok_pos >= p0) & (tok_pos < p0 + n_tok)

            def fast_all_layers():
                for gi, (g0, g1) in enumerate(groups):
                    wait_group_reads(s, gi, g0, g1)
                    # Barrier-free merge across all layers in group [g0, g1)
                    for l in range(g0, g1):
                        words = blk.at[s, l].bitcast(jnp.uint32).reshape(nw, tile_w)
                        nv_i32 = jax.lax.bitcast_convert_type(
                            load_nv_tile(l, r0), jnp.int32
                        )
                        rot = jax.lax.bitcast_convert_type(
                            pltpu.roll(nv_i32, sh, axis=1), jnp.uint32
                        )
                        words[...] = jnp.where(hit_mask, rot, words[...])
                    for l in range(g0, g1):
                        b = cfg.layer_kv_buf(l)
                        pg = page_of(s, l, j, pg_no)
                        dst = kv_slice(b, pg, h_off)
                        pltpu.make_async_copy(blk.at[s, l], dst, wsem.at[s]).start()

            def slow_all_layers():
                for gi, (g0, g1) in enumerate(groups):
                    wait_group_reads(s, gi, g0, g1)

                def merge_l(l, carry):
                    words = blk.at[s, l].bitcast(jnp.uint32).reshape(nw, tile_w)
                    w = words[...]
                    nv = jax.lax.bitcast_convert_type(new_v[l], jnp.int32)
                    for t in range(q):
                        r = r0 + t
                        p = pos_ref[jnp.minimum(r, R - 1)]
                        newcol = jax.lax.bitcast_convert_type(
                            jnp.sum(jnp.where(col == r, nv, 0), axis=1, keepdims=True),
                            jnp.uint32,
                        )
                        hit = (
                            (lane_tile == p % tile_w)
                            & (p // tile_w == half_no)
                            & (r < n_live)
                        )
                        w = jnp.where(hit, newcol, w)
                    words[...] = w
                    return carry

                jax.lax.fori_loop(0, L, merge_l, 0)
                for l in range(L):
                    b = cfg.layer_kv_buf(l)
                    pg = page_of(s, l, j, pg_no)
                    dst = kv_slice(b, pg, h_off)
                    pltpu.make_async_copy(blk.at[s, l], dst, wsem.at[s]).start()

            jax.lax.cond(is_consec, fast_all_layers, slow_all_layers)

        @pl.when(n_items > 0)
        def _():
            start_reads(jnp.int32(0), item_req[0], item_half[0])

        nv_cp.wait()

        def step_item(i, carry):
            s, ns = carry

            @pl.when(i + 1 < n_items)
            def _():
                pl.when(i + 1 >= n_slots)(lambda: drain_writes(ns))
                start_reads(ns, item_req[i + 1], item_half[i + 1])

            merge_and_write(s, item_req[i], item_half[i])
            ns_next = jnp.where(ns == n_slots - 1, jnp.int32(0), ns + 1)
            return (ns, ns_next)

        jax.lax.fori_loop(0, n_items, step_item, (jnp.int32(0), jnp.int32(1)))
        for k_rem in range(n_slots, 0, -1):

            @pl.when(n_items >= k_rem)
            def _(k_rem=k_rem):
                drain_writes((n_items - k_rem) % n_slots)

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    blk_bytes = n_slots * L * math.prod(tile_block) * jnp.dtype(cfg.kv_dtype).itemsize

    def call(meta, pos, pages_full, pages_swa, newkv, *kv):
        if cfg.swa_window_table:
            pages_swa = pad_table(cfg, pages_swa)
        return pl.pallas_call(
            kernel,
            out_shape=[jax.ShapeDtypeStruct(k.shape, k.dtype) for k in kv],
            in_specs=[smem] * 3
            + [hbm if cfg.swa_window_table else smem]
            + [hbm] * (1 + B),
            out_specs=[hbm] * B,
            scratch_shapes=[
                pltpu.VMEM((n_slots, L, *tile_block), cfg.kv_dtype),
                pltpu.VMEM((L, nw, R), jnp.uint32),
                pltpu.SemaphoreType.DMA((n_slots, n_grps)),
                pltpu.SemaphoreType.DMA((n_slots,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((max_items,), jnp.int32),
                pltpu.SMEM((max_items,), jnp.int32),
            ]
            + (
                [
                    pltpu.SMEM((n_slots, cfg.n_swa_groups * KVW), jnp.int32),
                    pltpu.SMEM((n_slots,), jnp.int32),
                    pltpu.SemaphoreType.DMA((n_slots,)),
                ]
                if cfg.swa_window_table
                else []
            ),
            input_output_aliases={5 + i: i for i in range(B)},
            compiler_params=pltpu.CompilerParams(
                vmem_limit_bytes=blk_bytes + 16 * 2**20,
                disable_bounds_checks=True,
            ),
            name=f"muse_kv_write_sal_r{R}",
        )(meta, pos, pages_full, pages_swa, newkv, *kv)

    return call


def kv_write_call(cfg: MKConfig):
    """``f(meta, pos, pages_full, pages_swa, newkv, *kv) -> kv``: scatter this step's K/V rows

    into every layer's pool in place (no remote DMA, so XLA aliases the pools
    without a copy).
    """
    if cfg.kv_sal:
        return _kv_write_sal_call(cfg)
    L, B, R, ps, q = (
        cfg.n_layers,
        cfg.n_kv_buffers,
        cfg.rows,
        cfg.page_size,
        cfg.rows_per_req,
    )
    gl = set(cfg.global_layers)

    def kernel(meta_ref, pos_ref, pf_ref, psw_ref, newkv, *rest):
        kv_out = rest[B : 2 * B]
        sems = rest[2 * B]
        n_live = meta_ref[0]
        cps = []
        for l in range(L):
            b = cfg.layer_kv_buf(l)
            sg = cfg.layer_swa_group(l)
            flat = kv_out[b].reshape(kv_out[b].shape[0] * ps, *kv_out[b].shape[2:])
            for r in range(R):
                p = pos_ref[r]
                ent = jnp.minimum(
                    (r // q) * cfg.pages_per_seq + p // ps, cfg.n_pages_entries - 1
                )
                page = (
                    pf_ref[ent] if l in gl else psw_ref[sg * cfg.n_pages_entries + ent]
                )
                tok = page * ps + p % ps
                cp = pltpu.make_async_copy(
                    newkv.at[l, pl.ds(r, 1)], flat.at[pl.ds(tok, 1)], sems.at[l * R + r]
                )

                @pl.when(r < n_live)
                def _(cp=cp):
                    cp.start()

                cps.append((r, cp))
        for r, cp in cps:

            @pl.when(r < n_live)
            def _(cp=cp):
                cp.wait()

    smem = pl.BlockSpec(memory_space=pltpu.SMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def call(meta, pos, pages_full, pages_swa, newkv, *kv):
        return pl.pallas_call(
            kernel,
            out_shape=[jax.ShapeDtypeStruct(k.shape, k.dtype) for k in kv],
            in_specs=[smem] * 4 + [hbm] * (1 + B),
            out_specs=[hbm] * B,
            scratch_shapes=[pltpu.SemaphoreType.DMA((L * R,))],
            input_output_aliases={5 + i: i for i in range(B)},
            compiler_params=pltpu.CompilerParams(),
            name=f"muse_kv_write_r{R}",
        )(meta, pos, pages_full, pages_swa, newkv, *kv)

    return call
