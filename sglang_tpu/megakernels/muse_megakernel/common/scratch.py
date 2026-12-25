# SPDX-License-Identifier: Apache-2.0
"""Scratch plans (VMEM / SMEM / HBM buffers) and their byte budget."""

import math

import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    FP4_GROUP,
    FP4_PACK,
    LANE,
    SMALL_ROWS,
)
from sglang_tpu.megakernels.muse_megakernel.common.hooks import EPHook
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    hl_compact_e8m0,
    hl_compact_pad_rows,
    hl_words,
    tiled_u_fold4,
    tiled_u_fold6,
    tiled_u_stream_halves,
    tiled_y_stripe_rows,
    u_words,
    untiled_few_fold,
    untiled_u_fold,
    y_words,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    few_rows,
    owner_window_rows,
    ring_slot_shape,
    route_rows,
)
from sglang_tpu.megakernels.muse_megakernel.common.tables import swa_window_entries


# ----------------------------------------------------------------------------- scratch
def scratch_vmem_bytes(cfg: MKConfig) -> int:
    """VMEM bytes the scratch plan declares (Mosaic's own temporaries come on top)."""
    total = 0
    for _, ref in scratch_plan(cfg):
        if getattr(ref, "memory_space", None) == pltpu.VMEM:
            total += math.prod(ref.shape) * jnp.dtype(ref.dtype).itemsize
    return total


# row-tiled program: semaphores of tile_sems
_TS_AUX, _TS_OUT, _TS_LOCAL, _TS_ROPE = 0, 1, 2, 3
_TS_N = 3 + 8
# row-tiled collectives: (send, receive) semaphore index of each kind; o_rs sends alternate
# between two (or four, with tiled_o_rot) buffers, each with its own send semaphore
_TC = {
    "o_rs": 0,
    "o_rs1": 1,
    "o_ag": 2,
    "pool": 3,
    "y": 4,
    "u": 5,
    "f": 6,
    "o_rs2": 7,
    "o_rs3": 8,
}
_TC_VPADS_S = {"o_rs": 0, "o_rs1": 1, "o_rs2": 2, "o_rs3": 3, "y": 4}
_TC_VPADS_R = {"o_rs": 0, "y": 1}
# the weight rings, small slabs and attention buffers, the same in both programs
_SHARED_SCRATCH = (
    "ring",
    "ring_sems",
    "w13",
    "w13s",
    "w2",
    "w2s",
    "w13_sems",
    "w13s_sems",
    "w2_sems",
    "w2s_sems",
    "smalls",
    "small_sems",
    "final_norm",
    "kv_chunk",
    "kv_chunk_sems",
    "attn_p",
    "attn_psc",
    "kv_row",
    "kv_row_sem",
)


def _can_w2_attn_scratch(c: MKConfig) -> bool:
    return bool(
        c.attn_head_fp8 >= 1
        and c.attn_pipe
        and c.attn_opt in (3, 4, 5)
        and c.kv_sal
        and c.kv_sal_fp8
        and (c.sal_fp8_dot >= 2)
        and c.attn_exp2
        and (c.kv_heads == 2)
        and (c.head_dim == 64)
        and (2 * c.kv_heads * c.rows_per_req * c.g > LANE)
        and (c.rows_per_req * c.g <= 64)
        and (c.chunk_pages * c.page_size == 1024)
        and (c.expert_depth + 1) * (c.inter_local // FP4_PACK) >= 192
        and (c.expert_hidden >= 4 * c.attn_streams * LANE)
    )


def _use_attn_p_fp8(c: MKConfig) -> bool:
    return bool(
        (c.attn_head_fp8 >= 2 and _can_w2_attn_scratch(c))
        and c.attn_pipe
        and c.attn_opt in (3, 4, 5)
        and c.kv_sal
        and c.kv_sal_fp8
        and (c.sal_fp8_dot >= 2)
    )


def _attn_p_rows(c: MKConfig) -> int:
    m_raw = c.kv_heads * c.rows_per_req * c.g
    if _use_attn_p_fp8(c):
        return -(-m_raw // 32) * 32
    return m_raw


def _attn_p_buffers(c: MKConfig) -> int:
    """Single-buffered P for interleaved loops (stack2 or joint-head w2 scratch), else 2."""
    if not (c.attn_pipe and c.attn_opt in (3, 4, 5) and c.kv_sal):
        return 2
    m_raw = c.kv_heads * c.rows_per_req * c.g
    if (m_raw <= 64 and c.attn_streams % 2 == 0) or _can_w2_attn_scratch(c):
        return 1
    return 2


def _attn_p_ysend_streams(c: MKConfig) -> int:
    """How many piped-attention streams can borrow ysend (disjoint lifetimes)."""
    cpt = c.chunk_pages * c.page_size
    yw = y_words(c)
    if not (
        c.alias_p
        and (c.row_tile == 0 or c.tiled_vmem_y >= 1)
        and c.attn_pipe
        and c.kv_sal
        and cpt <= yw
        and cpt % LANE == 0
        and c.kv_heads * c.g == 2 * c.top_k
    ):
        return 0
    m_pad = _attn_p_rows(c)
    nbuf = _attn_p_buffers(c)
    if _use_attn_p_fp8(c):
        cap = (4 * c.top_k * c.rows) // m_pad
        return min(c.attn_streams, cap if (nbuf == 1 or 2 * cpt <= yw) else cap // 2)
    cap = (2 * c.top_k * c.rows) // m_pad
    return min(c.attn_streams, cap if (nbuf == 1 or 2 * cpt <= yw) else cap // 2)


def _alias_attn_p_ysend(c: MKConfig) -> bool:
    """Whether all piped-attention probabilities borrow ysend."""
    return c.attn_pipe and _attn_p_ysend_streams(c) == c.attn_streams


def _alias_pads_into_w13(c: MKConfig) -> bool:
    """Temporal-alias compact e8m0+INT8 residual pads onto expert w13 slots.

    When ``hl_compact_e8m0(c)`` is active on ``R <= 128`` with 6 FP4 expert
    slots (``kv_slots <= 4``), ``w13[4:6]`` reshaped to ``(tp, 128, 1024)`` u32
    (or ``w13[2:6]`` -> ``(tp, 256, 1024)`` u32 when ``pad_rows > 128`` with
    ``kv_ring_fp8``) holds ``pad_o_rs_d2d``, ``pad_o_rs``, ``pad_o_ag``/``pad_f``,
    and ``o_send``/``f_send`` at zero extra VMEM.
    """
    return bool(hl_compact_e8m0(c) and not _alias_lhs_w13(c))


def _alias_pads_into_y(c: MKConfig) -> bool:
    """Whether pad_o_rs and pad_o_ag can borrow pad_y (pool_ag + f_ag separate lifetimes)."""
    return (
        c.alias_oy
        and not hl_compact_e8m0(c)
        and not _alias_pads_into_w13(c)
        and (
            (c.row_tile == 0 and c.ex_opt)
            or (c.row_tile > 0 and c.tiled_vmem_pads and c.tiled_vmem_y >= 2)
        )
        and c.rows_per_dev * c.top_k == c.rows
        and c.top_k == 8
        and y_words(c) >= hl_words(c, for_rs=True) + hl_words(c, for_rs=False)
    )


def _alias_f_into_y(c: MKConfig) -> bool:
    """Whether pad_f can borrow pad_y's upper columns (disjoint from pad_o_rs).

    Lifetime separation: u_ag (full all-rank barrier under pair_ag >= 1) separates
    combine's last pad_y read from f_ag's pad_f write; pad_o_rs uses columns
    [0, o_rs_w) while pad_f uses [o_rs_w, o_rs_w + o_ag_w); o_rs separates
    qkvg_fold's last pad_f read from o_ag's pad_o_ag write.
    """
    return bool(
        _alias_pads_into_y(c) and c.row_tile > 0 and c.pair_ag >= 1 and not c.pipe_ag
    )


def _alias_oag_into_f(c: MKConfig) -> bool:
    """Whether pad_o_ag can borrow pad_f when pad_y is in HBM (vy < 2)."""
    return bool(
        c.alias_oag_f
        and c.alias_oy
        and c.row_tile > 0
        and c.tiled_vmem_pads
        and not _alias_pads_into_y(c)
        and not _alias_pads_into_w13(c)
    )


def _alias_tiled_xfull_q(c: MKConfig) -> bool:
    return bool(c.row_tile and c.alias_tiled_temps and c.q_dim <= c.expert_hidden // 2)


def _alias_tiled_padu_attn(c: MKConfig) -> bool:
    return bool(
        c.row_tile
        and c.alias_tiled_temps
        and c.tiled_vmem_pads
        and c.rows_per_dev % 8 == 0
        and c.tp * c.rows_per_dev == c.rows
        and c.q_dim <= u_words(c)
    )


def _alias_tiled_xfull_attn(c: MKConfig) -> bool:
    """vmem_trim: attn_buf in the xfull columns past qn_s (dead before o_proj writes xfull)."""
    return bool(
        c.vmem_trim
        and _alias_tiled_xfull_q(c)
        and not _alias_tiled_padu_attn(c)
        and 2 * c.q_dim <= c.expert_hidden // 2
    )


def _alias_pool_ysend(c: MKConfig) -> bool:
    """vmem_trim: pad_pool in ysend. Peers write it only after this device's o all-gather
    (past attn_p and o_buf) and ex_setup reads it before zeroing ysend."""
    return bool(
        c.vmem_trim
        and c.row_tile
        and c.tiled_vmem_pads
        and c.tiled_vmem_y >= 1
        and (c.rows * c.top_k) % c.tp == 0
        and (c.rows * c.top_k) // c.tp >= c.rows
        and y_words(c) >= c.expert_hidden_local // 2
    )


def _alias_u_padu(c: MKConfig) -> bool:
    """Write combine directly into pad_u[me] when pad_u is in VMEM under tile_loops
    (drops u_send and avoids the local VMEM copy inside u_ag)."""
    return bool(
        c.row_tile > 0 and c.tiled_vmem_pads and c.tile_loops and c.alias_u_padu
    )


def _alias_u_xfull(c: MKConfig) -> bool:
    """vmem_trim: u_send in xfull's first rows (an 8-row-aligned slice)."""
    return bool(c.vmem_trim and c.rows_per_dev % 8 == 0 and not _alias_u_padu(c))


def _alias_lhs_w13(c: MKConfig) -> bool:
    """Temporal-alias dense S['lhs'] onto expert w13 slots [4:6] (4.0 MiB).

    When expert_depth >= 5 (6 fp4 slots) and kv_ring_depth <= 3 (attention only
    touches w13[0:4]), w13[4:6] (u32[2, 512, 1024] == bf16[8, 256, 1024]) is
    free during all dense ops and attention. During the expert loop, busy-arm
    staging uses dead S['acc'] (split lo/hi halves + h) instead of S['lhs'].
    """
    kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
    return bool(
        c.row_tile > 0
        and c.tiled_vmem_pads
        and c.vmem_trim
        and c.tile_loops
        and not c.dense_skip
        and c.expert_depth + 1 >= 6
        and kv_slots <= 4
        and 192 <= c.rows <= 256
        and c.rows % 16 == 0
        and c.tp == 8
        and c.hidden == 8 * c.hidden_local
        and c.expert_hidden == 4 * c.hidden_local
        and c.hidden_local == 1024
        and c.q_dim == c.hidden_local
        and c.expert_hidden // FP4_PACK == 512
        and 2 * c.inter_local == c.hidden_local
        and c.expert_chunk <= 64
        and c.qkvg_dim >= c.expert_hidden // 2
    )


def _alias_btile_lhs(c: MKConfig) -> bool:
    """Reuse dead S['lhs'] for capture_tile / final_tile staging under tile_loops + vmem_trim."""
    return bool(
        c.row_tile > 0
        and c.tiled_vmem_pads
        and c.vmem_trim
        and c.tile_loops
        and not c.dense_skip
    )


def _alias_trim_small_scratch(c: MKConfig) -> bool:
    """Alias prologue-only rope_blk and combine-only wk_s into dead ids_v."""
    return bool(
        c.row_tile > 0
        and c.tiled_vmem_pads
        and c.vmem_trim
        and c.tile_loops
        and not c.dense_skip
        and c.rows >= 64
        and 2 * c.head_dim == LANE
        and c.rows >= owner_window_rows(c) * c.top_k
    )


def _alias_tiled_osend_xfull(c: MKConfig) -> bool:
    """vmem_trim: o_send (and pool_send, f_send) in xfull's first columns."""
    return bool(
        c.vmem_trim
        and not _alias_pads_into_w13(c)
        and not hl_compact_e8m0(c)
        and c.row_tile > 0
        and c.tiled_vmem_pads
        and max(hl_words(c, for_rs=False), c.expert_hidden_local // 2)
        <= c.expert_hidden // 2
    )


def _alias_tiled_fold_stage_xfull(c: MKConfig) -> bool:
    """vmem_trim: fold_stage in xfull columns past o_send (dead after fold finish)."""
    return bool(
        c.vmem_trim
        and c.row_tile > 0
        and c.tiled_vmem_pads
        and c.tile_loops
        and (c.fold_f or c.fold_o)
        and hl_words(c, for_rs=False) + 2 * LANE <= c.expert_hidden // 2
    )


def _alias_tiled_fold_v_xfull(c: MKConfig) -> bool:
    """vmem_trim: fold_v [tp * 2 * (Hl // LANE), LANE] f32 in xfull cols [1024, 1152).

    Lifetime separation: xfull pooled activations are dead from MoE completion through
    pool_fold; o_send/f_send and fold_stage stay below col 1024; vy >= 2 drops yrow,
    _alias_u_padu moves u_send into pad_u, and _alias_tiled_padu_attn moves attn_buf
    into pad_u.
    """
    return bool(
        c.vmem_trim
        and c.row_tile > 0
        and c.tiled_vmem_pads
        and c.tiled_vmem_y >= 2
        and c.tile_loops
        and (c.fold_f or c.fold_o)
        and _alias_u_padu(c)
        and _alias_tiled_padu_attn(c)
        and c.hidden_local % LANE == 0
        and c.rows >= c.tp * 2 * (c.hidden_local // LANE)
        and hl_words(c, for_rs=False) + 2 * LANE <= 1024
        and 1024 + LANE <= c.expert_hidden // 2
    )


def _alias_tiled_kv_row_xfull(c: MKConfig) -> bool:
    """vmem_trim: SAL kv_row [sal_words, R] u32 in xfull cols [1280, 1280 + R).

    Lifetime separation: kv_row is written in qkv_xpose and its HBM DMA completes at
    the end of attn_core, strictly inside the dead window of xfull pooled activations
    and disjoint from qn_s ([0, 1024)), o_send/f_send, fold_stage, and fold_v ([1024, 1152)).
    """
    return bool(
        c.vmem_trim
        and c.row_tile > 0
        and c.tiled_vmem_pads
        and c.tiled_vmem_y >= 2
        and _alias_u_padu(c)
        and _alias_tiled_padu_attn(c)
        and c.kv_sal
        and c.rows % LANE == 0
        and c.sal_words % 8 == 0
        and c.sal_words <= c.rows
        and 1280 + c.rows <= c.expert_hidden // 2
    )


def yrow_ring(c: MKConfig) -> tuple[int, int]:
    """Combine's pad_y row ring (parts per row, buffers): under tile_loops two rows of bytes
    in half rows (vmem_trim) or three rows; otherwise two rows."""
    if not c.tile_loops:
        return (1, 2)
    return (2, 4) if c.vmem_trim else (1, 3)


def _alias_tiled_ids_kv(c: MKConfig) -> bool:
    return bool(c.row_tile and c.alias_tiled_temps and c.kv_dim == LANE)


def _alias_tiled_route_attn_stage(c: MKConfig) -> bool:
    """vmem_trim: route_v [route_rows, LANE] i32 in attn_stage (dead after attention)."""
    return bool(
        c.vmem_trim
        and c.row_tile > 0
        and c.rows_per_req % 8 == 0
        and route_rows(c) <= c.kv_heads * c.rows_per_req * c.g
    )


def _alias_tiled_obuf_ysend(c: MKConfig) -> bool:
    ob_n = 4 if (c.tiled_o_rot or c.pair_o_rs) else 2
    ob_rows = hl_compact_pad_rows(c) if hl_compact_e8m0(c, for_rs=True) else c.rows
    return bool(
        c.row_tile
        and c.alias_tiled_temps
        and c.tiled_vmem_y >= 1
        and (c.rows * c.top_k) % (ob_n * 8) == 0
        and (c.rows * c.top_k) // ob_n >= ob_rows
        and y_words(c) >= hl_words(c, for_rs=True)
    )


def scratch_plan(cfg: MKConfig, ep: EPHook | None = None):
    plan = _scratch_plan_tiled(cfg) if cfg.row_tile else _scratch_plan_base(cfg)
    if ep is not None:
        assert cfg.row_tile, "the expert-section hook is row-tiled only"
        plan = ep.scratch_plan(cfg, plan)
    if cfg.swa_window_table:
        plan = plan + [
            (
                "psw_win",
                pltpu.SMEM(
                    (cfg.n_swa_groups * cfg.n_req * swa_window_entries(cfg),), jnp.int32
                ),
            ),
            ("psw_base", pltpu.SMEM((cfg.n_req,), jnp.int32)),
            ("psw_sem", pltpu.SemaphoreType.DMA((1,))),
        ]
    swa_cpt = cfg.swa_chunk_pages * cfg.page_size
    if cfg.swa_chunk_pages > 0 and cfg.kv_sal and (swa_cpt & (swa_cpt - 1)) == 0:
        # Per-request layer-invariant SWA metadata computed once per step before layer 0:
        # 5 rows of length n_req: [first_ch, n_ch, fast4_flags, pg_base, max_u_pg].
        plan = plan + [("swa_meta", pltpu.SMEM((5 * cfg.n_req,), jnp.int32))]
    return plan


def _scratch_plan_tiled(c: MKConfig) -> list:
    """Row-tiled scratch: per-row VMEM is the matmul LHS, accumulators and small per-row

    vectors; everything [R, H]-sized or [R, top_k, He]-sized lives in HBM unless
    tiled_vmem_pads / tiled_vmem_y keep them in VMEM.
    """
    R, K, H, RT = c.rows, c.top_k, c.hidden, c.row_tile
    He, Hl, Hel, tp, Rc = (
        c.expert_hidden,
        c.hidden_local,
        c.expert_hidden_local,
        c.tp,
        c.rows_per_dev,
    )
    yw = y_words(c)
    hbm, vmem, smem = pltpu.HBM, pltpu.VMEM, pltpu.SMEM
    u32, f32 = jnp.uint32, jnp.float32
    nsc = R * K + 8 if not c.vec_route else 8
    base = dict(_scratch_plan_base(c))
    use_p_fp8 = _use_attn_p_fp8(c)
    if c.vmem_trim:
        base["final_norm"] = vmem((8, LANE), f32)
    if _alias_attn_p_ysend(c):
        base["attn_p"] = vmem(
            (1, 1, 32 if use_p_fp8 else 8, LANE),
            jnp.float8_e4m3fn if use_p_fp8 else jnp.bfloat16,
        )
    vpads = c.tiled_vmem_pads
    vy = c.tiled_vmem_y
    alias_oy = _alias_pads_into_y(c)
    alias_w13_pads = _alias_pads_into_w13(c)
    o_rs_rows = hl_compact_pad_rows(c) if hl_compact_e8m0(c, for_rs=True) else R
    o_ag_rows = hl_compact_pad_rows(c) if hl_compact_e8m0(c, for_rs=False) else R
    pmem = vmem if vpads else hbm
    ob_n = 4 if (c.tiled_o_rot or c.pair_o_rs) else 2
    alias_kv_row = _alias_tiled_kv_row_xfull(c)
    items = [
        (n, base[n]) for n in _SHARED_SCRATCH if not (alias_kv_row and n == "kv_row")
    ] + [
        ("rtab", vmem((R, 2 * c.head_dim), f32)),
        # a request's attention output rows (h, t, gi), re-read strided per (head, group)
        *(
            [("attn_stage", vmem((c.kv_heads * c.rows_per_req * c.g, LANE), f32))]
            if c.rows_per_req % 8 == 0
            else []
        ),
        *(
            []
            if _alias_trim_small_scratch(c)
            else [("rope_blk", vmem((8, 8, 2 * c.head_dim), f32))]
        ),
        *([] if _alias_lhs_w13(c) else [("lhs", vmem((R, H), jnp.bfloat16))]),
        ("acc", vmem((R, max(c.qkvg_dim, Hl, Hel, c.n_experts_padded)), f32)),
    ]
    if not _alias_tiled_xfull_q(c):
        items += [("qn_s", vmem((R, c.q_dim), f32))]
    if not (_alias_tiled_padu_attn(c) or _alias_tiled_xfull_attn(c)):
        items += [("attn_buf", vmem((R, c.q_dim), f32))]
    if not _alias_tiled_ids_kv(c):
        items += [
            ("kb_s", vmem((R, c.kv_dim), f32)),
            ("vb_s", vmem((R, c.kv_dim), f32)),
        ]
    items += [
        ("ids_v", vmem((R, LANE), jnp.int32)),
        ("wsel_v", vmem((R, LANE), f32)),
        *(
            []
            if _alias_trim_small_scratch(c)
            else [("wk_s", vmem((owner_window_rows(c), K, LANE), f32))]
        ),
        ("xfull", vmem((R, He // 2), u32)),
        # vmem_trim: pool_send is o_send's first columns
        *([] if c.vmem_trim else [("pool_send", vmem((R, Hel // 2), u32))]),
    ]
    o_rs_w = hl_words(c, for_rs=True)
    o_ag_w = hl_words(c, for_rs=False)
    u_w = u_words(c)
    u_fold4 = tiled_u_fold4(c)
    u_fold6 = tiled_u_fold6(c)
    u_stream_h = tiled_u_stream_halves(c)
    u_r_buf = 8 if (u_fold4 or u_fold6 or u_stream_h) else Rc
    if u_fold4:
        u_w_buf = u_w // 2
    elif u_fold6:
        u_w_buf = (u_w * 3) // 4
    elif u_stream_h and Rc != 8:
        # Rc in (10, 12): pack Rc rows into 8 exact sublanes (2560 / 3072 u32 words),
        # saving 384 / 256 KiB of VMEM vs sublane-padded (10/12 -> 16, 2048).
        u_w_buf = (u_w * Rc) // 8
    else:
        u_w_buf = u_w
    if not _alias_tiled_obuf_ysend(c):
        items += [("o_buf", vmem((ob_n, o_rs_rows, o_rs_w), u32))]
    items += [
        *(
            []
            if (_alias_tiled_osend_xfull(c) or alias_w13_pads)
            else [("o_send", vmem((o_ag_rows, o_ag_w), u32))]
        ),
        # vmem_trim: f_send is o_send (both all-gathers wait for their sends)
        *(
            []
            if (c.vmem_trim or alias_w13_pads)
            else [("f_send", vmem((o_ag_rows, o_ag_w), u32))]
        ),
        *(
            []
            if (_alias_u_xfull(c) or _alias_u_padu(c))
            else [("u_send", vmem((u_r_buf, u_w_buf), u32))]
        ),
    ]
    if not vpads:
        items += [("bin", vmem((2, RT, H), jnp.bfloat16))]
    items += [
        *([] if _alias_btile_lhs(c) else [("btile", vmem((RT, H), jnp.bfloat16))]),
        ("tile_sems", pltpu.SemaphoreType.DMA((_TS_N,))),
        # outstanding expert-output row DMAs per staging buffer, then the emit count
        ("ypend", smem((8,), jnp.int32)),
        # the scalar routing tables (vec_route builds route_s instead)
        ("uniq", smem((nsc,), jnp.int32)),
        ("ex_cnt", smem((nsc,), jnp.int32)),
        ("ex_off", smem((nsc,), jnp.int32)),
        ("ex_pos", smem((nsc,), jnp.int32)),
        ("perm", smem((nsc,), jnp.int32)),
        ("ex_of", smem((c.n_experts_padded,), jnp.int32)),
        ("ids_s", smem((8 if c.vec_route else R, LANE), jnp.int32)),
        ("seen", smem((c.n_experts_padded,), jnp.int32)),
        ("blk_end", smem((max(c.tp, 8),), jnp.int32)),
        *(
            []
            if _alias_tiled_route_attn_stage(c)
            else [("route_v", vmem((route_rows(c), LANE), jnp.int32))]
        ),
        ("route_s", smem((route_rows(c), LANE), jnp.int32)),
        ("route_sem", pltpu.SemaphoreType.DMA((1,))),
        ("h_stream", pmem((R, H), f32)),
    ]
    if not (c.vec_route and c.trim_sems):
        items += [("ids_sem", pltpu.SemaphoreType.DMA((1,)))]
    if not (alias_oy or alias_w13_pads):
        items += [("pad_o_rs", pmem((tp, o_rs_rows, o_rs_w), u32))]
        if not _alias_oag_into_f(c):
            items += [("pad_o_ag", pmem((tp, o_ag_rows, o_ag_w), u32))]
    n_tc_s = len(_TC_VPADS_S) if (vpads and c.trim_sems) else len(_TC)
    n_tc_r = len(_TC_VPADS_R) if (vpads and c.trim_sems) else len(_TC)
    items += [
        *([] if _alias_pool_ysend(c) else [("pad_pool", pmem((tp, R, Hel // 2), u32))]),
        (
            "pad_y",
            (vmem if vy >= 2 else hbm)((tp, Rc, K, yw), u32),
        ),
        (
            "pad_u",
            vmem((tp, u_r_buf, u_w_buf), u32) if vpads else hbm((R, He // 2), u32),
        ),
        *(
            []
            if (_alias_f_into_y(c) or alias_w13_pads)
            else [("pad_f", pmem((tp, o_ag_rows, o_ag_w), u32))]
        ),
        ("tc_ssems", pltpu.SemaphoreType.DMA((n_tc_s,))),
        ("tc_rsems", pltpu.SemaphoreType.DMA((n_tc_r,))),
    ]
    if not (vpads and c.trim_sems):
        items += [
            ("pass_sems", pltpu.SemaphoreType.DMA((2, 4))),
            # pipelined o / f all-gathers: per row tile, each sender's copy signals it
            ("oag_tsems", pltpu.SemaphoreType.DMA((R // RT,))),
            ("fag_tsems", pltpu.SemaphoreType.DMA((R // RT,))),
            # pipe_ag: the pair-forward stage's receive and send semaphores
            *(
                [
                    ("oag_ptsems", pltpu.SemaphoreType.DMA((R // RT,))),
                    ("fag_ptsems", pltpu.SemaphoreType.DMA((R // RT,))),
                    ("ag_fwd_sems", pltpu.SemaphoreType.DMA((3,))),
                    (
                        "uag_tsems",
                        pltpu.SemaphoreType.DMA(
                            (max(Rc // 8, 1), 4)
                            if c.pair_ag_relay
                            else (max(Rc // 8, 1),)
                        ),
                    ),
                    ("uag_ptsems", pltpu.SemaphoreType.DMA((max(Rc // 8, 1),))),
                ]
                if c.pipe_ag
                else []
            ),
            # pipelined u all-gather: per owner
            ("uag_osems", pltpu.SemaphoreType.DMA((tp,))),
        ]
    if not vpads:
        items += [
            ("sin", vmem((2, RT, H), f32)),
            ("sout", vmem((2, RT, H), f32)),
            ("ptile", vmem((2, tp, RT, Hl // 2), u32)),
            ("utile", vmem((2, RT, He // 2), u32)),
            ("pltile", vmem((2, tp, RT, Hel // 2), u32)),
        ]
    else:
        n_coll_sems = 4 if c.trim_sems else 8
        items += [
            ("coll_ssems", pltpu.SemaphoreType.DMA((n_coll_sems,))),
            ("coll_rsems", pltpu.SemaphoreType.DMA((n_coll_sems,))),
        ]
        if tp > 1 and c.rows >= 32:
            can_rc16_2sem = (
                vy >= 2
                and c.combine_loop
                and Rc == 16
                and not c.pipe_ag
                and c.pair_ag >= 1
                and c.top_k == 8
                and c.expert_hidden == 4096
            )
            if tiled_u_stream_halves(c) or can_rc16_2sem:
                items += [("u_rsems", pltpu.SemaphoreType.DMA((2, tp)))]
            else:
                items += [("u_rsems", pltpu.SemaphoreType.DMA((tp,)))]
        y_r_str = tiled_y_stripe_rows(c)
        if tp > 1 and vy >= 2 and (y_r_str > 0 or (Rc >= 32 and Rc % 8 == 0)):
            if y_r_str == 0:
                # 2-row (72 KiB) y_rs stripes for Rc == 32, scaling to 4 / 8 rows on
                # larger Rc so stripe count stays <= 16 and aligns with 8-row u_ag.
                y_r_str = 2 if Rc <= 32 else (4 if Rc <= 64 else 8)
            items += [("y_rsems", pltpu.SemaphoreType.DMA((Rc // y_r_str,)))]
        if c.tiled_pair_y or c.pair_ag or c.pair_o_rs:
            # Slots 0..3: coll pair_ag (o_ag, pool, u, f); 4..5: pair_y;
            # 6..9: per-chip o_pair_cp(0..3) so partner D2D sends overlap wo tiles.
            items += [
                ("pair_ssems", pltpu.SemaphoreType.DMA((10,))),
                ("pair_rsems", pltpu.SemaphoreType.DMA((10,))),
            ]
        if c.pair_ag >= 1 and c.pair_ag_relay >= 2:
            items += [("pool_per_src_rsems", pltpu.SemaphoreType.DMA((tp,)))]
    if c.fold_f or c.fold_o:
        items += [
            *(
                []
                if _alias_tiled_fold_v_xfull(c)
                else [
                    (
                        "fold_v",
                        vmem((tp * 2 * (Hl // LANE), LANE), f32),
                    )
                ]
                if (_alias_trim_small_scratch(c) and Hl % LANE == 0)
                else [("fold_v", vmem((8, H), f32))]
            ),
            # tile_loops: the fold passes' per-row scales (s, r_inv)
            *(
                [("fold_stage", vmem((R, 2 * LANE), f32))]
                if c.tile_loops and not _alias_tiled_fold_stage_xfull(c)
                else []
            ),
            ("o_rsems", pltpu.SemaphoreType.DMA((tp,))),
            ("f_rsems", pltpu.SemaphoreType.DMA((tp,))),
        ]
    if vy >= 1:
        items += [("ysend", vmem((R, K, yw), u32))]
    else:
        items += [
            ("ystage", vmem((2, c.expert_chunk, yw), u32)),
            ("ystage_sems", pltpu.SemaphoreType.DMA((2,))),
        ]
    if vy < 2:
        items += [
            # vmem_trim: the ring lives in xfull (Y_XFULL_ROW0)
            *(
                []
                if c.vmem_trim
                else [
                    (
                        "yrow",
                        vmem((yrow_ring(c)[1], tp // yrow_ring(c)[0], 1, K, yw), u32),
                    )
                ]
            ),
            ("yrow_sems", pltpu.SemaphoreType.DMA((yrow_ring(c)[1],))),
        ]
    return items


def tp_unstrided_scales(c: MKConfig) -> bool:
    """Whether TP QBLOCK scale VMEM buffers match HBM tiling for 1D contiguous DMAs.

    In HBM, QBLOCK fp4 w13 scales are bf16[16, 1024] tiled T(8,128)(2,1) and w2 scales
    (fp4 and fp8) are bf16[2, 4096] tiled T(2,128)(2,1). Allocating w13s as
    bf16[nslot, 2, 8, 2*Il] (T(8,128)(2,1)) and w2s as u32[nslot, 1, He] (bitcast of
    T(2,128)(2,1)) eliminates both S13's 2D strided dma.general relayout and S2's
    strided 16->128 scatter while cutting w2s VMEM 8x (128 KiB -> 16 KiB per slot).
    """
    return bool(
        c.qblock
        and not c.dense_skip
        and c.expert_hidden // c.qblock == 16
        and c.inter_local // c.qblock == 2
    )


def _scratch_plan_base(cfg: MKConfig):
    c = cfg
    R, K, H = c.rows, c.top_k, c.hidden
    He, Il = c.expert_hidden, c.inter_local
    yw = y_words(c)
    u_fold = untiled_u_fold(c)
    u_rows_buf = 8 if u_fold > 1 else c.rows_per_dev
    u_w_buf = (He // 2) // u_fold
    f_few = few_rows(c)
    o1_fold, o1_w = untiled_few_fold(f_few, H // 2)
    f1_fold, f1_w = untiled_few_fold(f_few, c.hidden_local // 2)
    if f1_fold == 1 and o1_fold > 1 and c.hidden_local // 2 > o1_w:
        o1_fold, o1_w = 1, H // 2
    o1_rows_buf = 8 if o1_fold > 1 else f_few
    f1_rows_buf = 8 if f1_fold > 1 else f_few
    use_p_fp8 = _use_attn_p_fp8(c)
    p_dt = jnp.float8_e4m3fn if use_p_fp8 else jnp.bfloat16
    p_rows = _attn_p_rows(c)
    nslot = c.expert_depth + 1
    # expert rings in u32 words sized for fp4 (8 K-rows per word); an fp8 slab (4 per word)
    # takes two adjacent slots
    w13_words = He // FP4_PACK
    w2_words = Il // FP4_PACK
    cpt = c.chunk_pages * c.page_size
    sdt = jnp.bfloat16
    # QBLOCK slots hold only the K / qblock scale rows the dots read (fp8 uses 2 rows).
    slim = bool(c.qblock)
    unstrided_s = tp_unstrided_scales(c)
    s13_rows = max(He // c.qblock, 16) if slim else He // FP4_GROUP
    s2_rows = max(Il // c.qblock, 16) if slim else max(Il // FP4_GROUP, 16)
    items = [
        (
            "ring",
            pltpu.VMEM((c.ring_slots, *ring_slot_shape(c)), jnp.uint32),
        ),  # dense weight stream
        ("ring_sems", pltpu.SemaphoreType.DMA((c.ring_slots,))),
        ("w13", pltpu.VMEM((nslot, w13_words, 2 * Il), jnp.uint32)),
        (
            "w13s",
            pltpu.VMEM((nslot, 2, 8, 2 * Il), sdt)
            if unstrided_s
            else pltpu.VMEM((nslot, s13_rows, 2 * Il), sdt),
        ),
        ("w2", pltpu.VMEM((nslot, w2_words, He), jnp.uint32)),
        (
            "w2s",
            pltpu.VMEM((nslot, 1, He), jnp.uint32)
            if unstrided_s
            else pltpu.VMEM((nslot, s2_rows, He), sdt),
        ),
        ("w13_sems", pltpu.SemaphoreType.DMA((nslot,))),
        ("w13s_sems", pltpu.SemaphoreType.DMA((nslot,))),
        ("w2_sems", pltpu.SemaphoreType.DMA((nslot,))),
        ("w2s_sems", pltpu.SemaphoreType.DMA((nslot,))),
        ("smalls", pltpu.VMEM((2, SMALL_ROWS, H), jnp.float32)),
        ("small_sems", pltpu.SemaphoreType.DMA((2,))),
        ("final_norm", pltpu.VMEM((8, H), jnp.float32)),
        ("rope_blk", pltpu.VMEM((R, 8, 2 * c.head_dim), jnp.float32)),
        ("misc_sems", pltpu.SemaphoreType.DMA((R + 4,))),
        ("xpack", pltpu.VMEM((R, H // 2), jnp.uint32)),
        ("o_send", pltpu.VMEM((R, c.hidden_local // 2), jnp.uint32)),
        ("ysend", pltpu.VMEM((R, K, yw), jnp.uint32)),
        ("attn_buf", pltpu.VMEM((R, c.q_dim), jnp.float32)),
        ("qn_s", pltpu.VMEM((R, c.q_dim), jnp.float32)),
        ("kb_s", pltpu.VMEM((R, c.kv_dim), jnp.float32)),
        ("vb_s", pltpu.VMEM((R, c.kv_dim), jnp.float32)),
        ("wk_s", pltpu.VMEM((R, K, LANE), jnp.float32)),
        ("u_send", pltpu.VMEM((u_rows_buf, u_w_buf), jnp.uint32)),
        ("pool_send", pltpu.VMEM((R, c.expert_hidden_local // 2), jnp.uint32)),
        ("f_send", pltpu.VMEM((R, c.hidden_local // 2), jnp.uint32)),
        (
            "kv_chunk",
            # SAL chunks live in the expert w13 slots (sal_kv_view)
            pltpu.VMEM(
                (
                    c.kv_ring,
                    c.chunk_pages * c.page_size // LANE,
                    *c.sal_block[:3],
                    LANE,
                ),
                c.kv_dtype,
            )
            if c.kv_ring_fp8
            else pltpu.VMEM((1, 8, LANE), jnp.uint32)
            if c.kv_sal
            else pltpu.VMEM(
                (
                    c.kv_ring,
                    c.chunk_pages,
                    c.page_size,
                    c.pool_kv_heads,
                    2,
                    c.pool_padded_head_dim,
                ),
                jnp.bfloat16,
            ),
        ),
        # one per (sub-)slot: a chunk's page copies all signal it, one wait takes the chunk
        (
            "kv_chunk_sems",
            pltpu.SemaphoreType.DMA(
                (
                    max(c.kv_ring, 2 * c.swa_kv_group)
                    if c.swa_chunk_pages
                    else c.kv_ring,
                )
            ),
        ),
        # attn_pipe: probabilities of the chunks in flight (1 buffer for interleaved loops)
        (
            "attn_p",
            pltpu.VMEM((1, 1, 32 if use_p_fp8 else 8, LANE), p_dt)
            if _alias_attn_p_ysend(c)
            else pltpu.VMEM(
                (
                    _attn_p_buffers(c),
                    (c.attn_streams - _attn_p_ysend_streams(c)) if c.attn_pipe else 1,
                    p_rows,
                    cpt if c.attn_pipe else LANE,
                ),
                p_dt,
            ),
        ),
        (
            "attn_psc",
            pltpu.VMEM(
                (
                    _attn_p_buffers(c),
                    c.attn_streams,
                    -(-(c.kv_heads * c.rows_per_req * c.g) // 8) * 8,
                    LANE,
                ),
                jnp.float32,
            )
            if use_p_fp8
            else pltpu.VMEM((1, 1, 8, LANE), jnp.float32),
        ),
        (
            "kv_row",
            pltpu.VMEM((c.sal_words, R), jnp.uint32)
            if c.kv_sal
            else pltpu.VMEM(
                (R, c.pool_kv_heads, 2, c.pool_padded_head_dim), jnp.bfloat16
            ),
        ),
        ("kv_row_sem", pltpu.SemaphoreType.DMA((1,))),
        ("uniq", pltpu.SMEM((R * K + 8,), jnp.int32)),
        # per distinct expert u: live (row, slot) count; its pairs, encoded row * K + slot, are
        # perm[ex_off[u] : ex_off[u] + ex_cnt[u]] (ex_pos is the fill cursor)
        ("ex_cnt", pltpu.SMEM((R * K + 8,), jnp.int32)),
        ("ex_off", pltpu.SMEM((R * K + 8,), jnp.int32)),
        ("ex_pos", pltpu.SMEM((R * K + 8,), jnp.int32)),
        ("perm", pltpu.SMEM((R * K + 8,), jnp.int32)),
        ("ex_of", pltpu.SMEM((c.n_experts_padded,), jnp.int32)),
        (
            "xfull",
            pltpu.VMEM((R, He // 2), jnp.uint32)
            if c.xfull_packed
            else pltpu.VMEM((R, He), jnp.float32),
        ),
        ("ids_v", pltpu.VMEM((R, LANE), jnp.int32)),
        ("ids_s", pltpu.SMEM((R, LANE), jnp.int32)),
        ("ids_sem", pltpu.SemaphoreType.DMA((1,))),
        ("seen", pltpu.SMEM((c.n_experts_padded,), jnp.int32)),
        # y_block_send: uniq index past the last expert first used by owner block b
        ("blk_end", pltpu.SMEM((max(c.tp, 8),), jnp.int32)),
        ("route_v", pltpu.VMEM((route_rows(c), LANE), jnp.int32)),
        ("route_s", pltpu.SMEM((route_rows(c), LANE), jnp.int32)),
        ("route_sem", pltpu.SemaphoreType.DMA((1,))),
        # collective pads: bf16 pairs packed into u32 (_pack_bf16x2)
        (
            "pad_pool",
            pltpu.VMEM((c.tp, R, c.expert_hidden_local // 2), jnp.uint32),
        ),
        ("pad_y", pltpu.VMEM((c.tp, c.rows_per_dev, K, yw), jnp.uint32)),
        ("pad_u", pltpu.VMEM((c.tp, u_rows_buf, u_w_buf), jnp.uint32)),
        ("pad_f", pltpu.VMEM((c.tp, R, c.hidden_local // 2), jnp.uint32)),
        ("coll_ssems", pltpu.SemaphoreType.DMA((8,))),
        ("coll_rsems", pltpu.SemaphoreType.DMA((8,))),
    ]
    if not (c.ex_opt and c.topk_iter):
        items += [("rank", pltpu.VMEM((R, c.n_experts_padded), jnp.int32))]
    if not _alias_pads_into_y(c):
        items += [
            ("pad_o_rs", pltpu.VMEM((c.tp, R, c.hidden_local // 2), jnp.uint32)),
            ("pad_o_ag", pltpu.VMEM((c.tp, R, c.hidden_local // 2), jnp.uint32)),
        ]
    if not (
        c.ex_opt
        and not (c.single_row_coll and c.n_req * c.rows_per_req <= c.few_rows_max)
    ):
        items += [
            ("row1_send", pltpu.VMEM((o1_rows_buf, o1_w), jnp.uint32)),
            ("pad_o1", pltpu.VMEM((c.tp, o1_rows_buf, o1_w), jnp.uint32)),
            (
                "pad_f1",
                pltpu.VMEM((c.tp, f1_rows_buf, f1_w), jnp.uint32),
            ),
        ]
    if c.pair_ag >= 1 or (c.pair_o_rs and c.tp == 8):
        # Slots 0..7: coll kinds; 8..11: per-chip untiled pair_o_rs D2D (0..3).
        items += [
            ("pair_ssems", pltpu.SemaphoreType.DMA((12,))),
            ("pair_rsems", pltpu.SemaphoreType.DMA((12,))),
        ]
    if c.qblock and not c.row_tile and c.ex_opt:
        items += [("h_stream", pltpu.VMEM((R, H), jnp.float32))]
    if c.fold_f or c.fold_o:
        items += [
            # fold LHS: the stream part [R, H] and per-column gains (row 0)
            ("fold_x", pltpu.VMEM((R, H), jnp.float32)),
            ("fold_v", pltpu.VMEM((8, H), jnp.float32)),
            # one receive semaphore per sender of the folded all-gathers
            ("o_rsems", pltpu.SemaphoreType.DMA((c.tp,))),
            ("f_rsems", pltpu.SemaphoreType.DMA((c.tp,))),
        ]
    return items


# ----------------------------------------------------------------------------- the program
# vmem_trim: the combine ring's first xfull row (u_send holds rows [0, rows per device <= 32))
Y_XFULL_ROW0 = 32

WEIGHT_NAMES = (
    "rope",
    "final_norm",
    "smalls",
    "wqkvg",
    "wo",
    "wpool",
    "wrouter",
    "wunpool",
)
