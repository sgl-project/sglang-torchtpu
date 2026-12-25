# SPDX-License-Identifier: Apache-2.0
"""Untiled attention of the decode megakernel: per-request paged attention and the o-proj."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    FP4_PACK,
    LANE,
    LOG2E,
    NEG,
)
from sglang_tpu.megakernels.muse_megakernel.common.control import (
    _dispatch,
    _in_window,
    _sel,
)
from sglang_tpu.megakernels.muse_megakernel.common.numerics import (
    _heads_rms,
    _rope_roll,
    _rope_swap_sublanes,
)
from sglang_tpu.megakernels.muse_megakernel.common.packing import (
    _pack_bf16x2,
    _quant_fp8_rows,
    _scale_fp8_range,
)
from sglang_tpu.megakernels.muse_megakernel.common.scratch import (
    _attn_p_ysend_streams,
    _can_w2_attn_scratch,
    _use_attn_p_fp8,
)
from sglang_tpu.megakernels.muse_megakernel.common.tables import (
    TABLE_ALIGN,
    swa_window_entries,
)
from sglang_tpu.megakernels.muse_megakernel.common.trace import (
    _scope,
)
from sglang_tpu.megakernels.muse_megakernel.decode.tp.ctx import KernelCtx


def attention(
    k: KernelCtx,
    l,
    qkvg_fn,
    use_rope,
    is_global,
    nxt,
    sm,
    skip_kv_prologue=False,
    on_o_rs_flight=None,
):
    """Returns the all-reduced o-proj output, or with fold_o None: its all-gather is

    in flight (fold_pool_router consumes it).
    """
    Hl = k.Hl
    R = k.R
    S = k.S
    allgather_sum = k.allgather_sum
    allreduce = k.allreduce
    c = k.c
    coll = k.coll
    cos_x = k.cos_x
    hd = k.hd
    hkv = k.hkv
    hq = k.hq
    n_live = k.n_live
    newkv_out = k.newkv_out
    o_rs_streamed = k.o_rs_streamed
    pd = k.pd
    per_geom = k.per_geom
    q = k.q
    run_attention_requests = k.run_attention_requests
    sin_x = k.sin_x
    ws = k.ws
    if not skip_kv_prologue:
        k.kv_prologue_step(is_global, l)
    with _scope("qkvg_mv"):
        qkvg = qkvg_fn()
    qd, kd = c.q_dim, c.kv_dim
    qv, kv_, vv, og = (
        qkvg[:, :qd],
        qkvg[:, qd : qd + kd],
        qkvg[:, qd + kd : qd + 2 * kd],
        qkvg[:, qd + 2 * kd :],
    )
    packed_qkv_xpose = bool(
        c.kv_sal
        and hd == 64
        and hq % 2 == 0
        and hkv == 2
        and R == 8
        and (hq // 2 + 3) * R <= LANE
    )
    untiled_qkv_xpose = bool(
        not packed_qkv_xpose
        and c.kv_sal
        and hd == 64
        and hq % 2 == 0
        and hkv == 2
        and 32 <= R <= LANE
        and R % 8 == 0
    )
    if packed_qkv_xpose:
        # Pack K, V, all hq//2 Q 2-head tiles, and (when RoPE runs) cos/sin into one
        # [128, 128] tile so Q/K norm, RoPE, and kv_row packing take 2 XLU transposes
        # total instead of 2*(hq//2) + 3.
        n_qblk = hq // 2
        cs_col0 = (n_qblk + 2) * R
        col = jax.lax.broadcasted_iota(jnp.int32, (1, LANE), 1)
        is_k = col < R
        gain_vec = jnp.where(
            col >= 2 * R, jnp.float32(c.scale_query_by), jnp.float32(1.0)
        )
        sgn_hd = jnp.where(
            (jax.lax.broadcasted_iota(jnp.int32, (hd, LANE), 0) % 2) == 0,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )
        cs_idx = jnp.broadcast_to(jnp.bitwise_and(col, R - 1) + cs_col0, (hd, LANE))

        def _run_packed_qkv(do_rope: bool):
            blocks = [kv_, vv] + [
                qv[:, p * LANE : (p + 1) * LANE] for p in range(n_qblk)
            ]
            if do_rope:
                blocks.append(jnp.concatenate([cos_x, sin_x], axis=1))
            pad_rows = LANE - len(blocks) * R
            if pad_rows > 0:
                blocks.append(jnp.zeros((pad_rows, LANE), jnp.float32))
            pt = jnp.transpose(jnp.concatenate(blocks, axis=0))
            sq = pt * pt
            s0 = (
                jax.lax.rsqrt(jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps)
                * gain_vec
            )
            s1 = (
                jax.lax.rsqrt(jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps)
                * gain_vec
            )
            y0 = pt[:hd] * s0
            y1 = pt[hd:] * s1
            if do_rope:
                cos_all = jnp.take_along_axis(pt[:hd], cs_idx, axis=1)
                sin_all = sgn_hd * jnp.take_along_axis(pt[hd:], cs_idx, axis=1)
                y0 = y0 * cos_all + _rope_swap_sublanes(y0) * sin_all
                y1 = y1 * cos_all + _rope_swap_sublanes(y1) * sin_all
            kq0 = y0.astype(c.kv_dtype)
            kq1 = y1.astype(c.kv_dtype)
            vq0_u = pltpu.roll(
                pltpu.bitcast(pt[:hd].astype(c.kv_dtype), jnp.uint32),
                LANE - R,
                axis=1,
            )[:, :R]
            vq1_u = pltpu.roll(
                pltpu.bitcast(pt[hd:].astype(c.kv_dtype), jnp.uint32),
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
            z0 = jnp.where(is_k, kq0.astype(jnp.bfloat16).astype(jnp.float32), y0)
            z1 = jnp.where(is_k, kq1.astype(jnp.bfloat16).astype(jnp.float32), y1)
            out = jnp.transpose(jnp.concatenate([z0, z1], axis=0))
            S["kb_s"][...] = out[:R]
            S["vb_s"][...] = (
                vv.astype(c.kv_dtype).astype(jnp.bfloat16).astype(jnp.float32)
            )
            S["qn_s"][...] = jnp.concatenate(
                [out[(2 + p) * R : (3 + p) * R] for p in range(n_qblk)],
                axis=1,
            )

        if isinstance(use_rope, bool):
            _run_packed_qkv(use_rope)
        else:
            jax.lax.cond(
                use_rope,
                lambda: _run_packed_qkv(True),
                lambda: _run_packed_qkv(False),
            )
        kv_out_cp = pltpu.make_async_copy(
            S["kv_row"], newkv_out.at[l], S["kv_row_sem"].at[0]
        )
        kv_out_cp.start()

        @pl.when((n_live == 0) if c.n_req == 1 else (n_live < R))
        def _zero_attn_buf():
            S["attn_buf"][...] = jnp.zeros((R, c.q_dim), jnp.float32)
    elif untiled_qkv_xpose:
        sgn_hd = jnp.where(
            (jax.lax.broadcasted_iota(jnp.int32, (hd, LANE), 0) % 2) == 0,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )

        def _pad_r(x):
            if R == LANE:
                return x
            return jnp.concatenate([x, jnp.zeros((LANE - R, LANE), x.dtype)], axis=0)

        def _rms_2h_u(x_b, cos_h, sin_hs, do_rope, gain=1.0):
            x_t = jnp.transpose(_pad_r(x_b))
            sq = x_t * x_t
            s0 = jax.lax.rsqrt(jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps)
            s1 = jax.lax.rsqrt(jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps)
            if gain != 1.0:
                s0 = s0 * gain
                s1 = s1 * gain
            y0 = x_t[:hd] * s0
            y1 = x_t[hd:] * s1
            if do_rope:
                y0 = y0 * cos_h + _rope_swap_sublanes(y0) * sin_hs
                y1 = y1 * cos_h + _rope_swap_sublanes(y1) * sin_hs
            return jnp.concatenate([y0, y1], axis=0)

        def _run_u_qkv(do_rope: bool):
            if do_rope:
                cs_t = jnp.transpose(_pad_r(jnp.concatenate([cos_x, sin_x], axis=1)))
                cos_h = cs_t[:hd]
                sin_hs = sgn_hd * cs_t[hd:]
            else:
                cos_h = sin_hs = None
            for p in range(hq // 2):
                qn_t = _rms_2h_u(
                    qv[:, p * LANE : (p + 1) * LANE],
                    cos_h,
                    sin_hs,
                    do_rope,
                    gain=c.scale_query_by,
                )
                S["qn_s"][:, pl.ds(p * LANE, LANE)] = jnp.transpose(qn_t)[:R]
            kn_t = _rms_2h_u(kv_, cos_h, sin_hs, do_rope, gain=1.0)
            kq_t = kn_t.astype(c.kv_dtype)
            S["kb_s"][...] = jnp.transpose(
                kq_t.astype(jnp.bfloat16).astype(jnp.float32)
            )[:R]
            vq_t = jnp.transpose(_pad_r(vv)).astype(c.kv_dtype)
            S["vb_s"][...] = (
                vv.astype(c.kv_dtype).astype(jnp.bfloat16).astype(jnp.float32)
            )
            S["kv_row"][...] = jnp.concatenate(
                [
                    pltpu.bitcast(kq_t[:hd], jnp.uint32)[:, :R],
                    pltpu.bitcast(vq_t[:hd], jnp.uint32)[:, :R],
                    pltpu.bitcast(kq_t[hd:], jnp.uint32)[:, :R],
                    pltpu.bitcast(vq_t[hd:], jnp.uint32)[:, :R],
                ],
                axis=0,
            )

        if isinstance(use_rope, bool):
            _run_u_qkv(use_rope)
        else:
            jax.lax.cond(
                use_rope,
                lambda: _run_u_qkv(True),
                lambda: _run_u_qkv(False),
            )
        kv_out_cp = pltpu.make_async_copy(
            S["kv_row"], newkv_out.at[l], S["kv_row_sem"].at[0]
        )
        kv_out_cp.start()

        @pl.when(n_live < R)
        def _zero_attn_buf():
            S["attn_buf"][...] = jnp.zeros((R, c.q_dim), jnp.float32)
    else:
        qn = _heads_rms(qv, hq, hd, c.rms_eps, gain=c.scale_query_by)
        kn = _heads_rms(kv_, hkv, hd, c.rms_eps)
        qn = jnp.where(use_rope, _rope_roll(qn, hq, hd, cos_x, sin_x), qn)
        kn = jnp.where(use_rope, _rope_roll(kn, hkv, hd, cos_x, sin_x), kn)
        # the pool's bf16 rounding of K/V, as in the native path (K after norm+rope)
        own_dt = c.kv_dtype
        kb = kn.astype(own_dt).astype(jnp.bfloat16)
        vb = vv.astype(own_dt).astype(jnp.bfloat16)
        zpad = jnp.zeros((R, pd - hd), jnp.bfloat16)
        # ---- this step's K/V rows go out to newkv (scattered into the pools by kv_write_call);
        # attention reads them from VMEM, the cache only for positions before them.
        if (
            c.kv_sal
        ):  # [slot * words + word, row]: an identity matmul transposes exactly
            eye = (
                jax.lax.broadcasted_iota(jnp.int32, (hd, hd), 0)
                == jax.lax.broadcasted_iota(jnp.int32, (hd, hd), 1)
            ).astype(jnp.bfloat16)
            S["kv_row"][...] = jnp.concatenate(
                [
                    pltpu.bitcast(
                        jax.lax.dot_general(
                            eye,
                            x[:, h * hd : (h + 1) * hd],
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        ).astype(c.kv_dtype),
                        jnp.uint32,
                    )
                    for h in range(hkv)
                    for x in (kb, vb)
                ],
                axis=0,
            )
        for r in range(0 if c.kv_sal else R):
            if c.kv_packed:  # the projection row already holds the heads side by side
                S["kv_row"][r] = jnp.concatenate(
                    [kb[r : r + 1], vb[r : r + 1]], axis=0
                ).reshape(1, 2, pd)
                continue
            parts = []
            for h in range(hkv):
                parts.append(
                    jnp.concatenate(
                        [kb[r : r + 1, h * hd : (h + 1) * hd], zpad[r : r + 1]],
                        axis=1,
                    )
                )
                parts.append(
                    jnp.concatenate(
                        [vb[r : r + 1, h * hd : (h + 1) * hd], zpad[r : r + 1]],
                        axis=1,
                    )
                )
            S["kv_row"][r] = jnp.concatenate(parts, axis=0).reshape(hkv, 2, pd)
        kv_out_cp = pltpu.make_async_copy(
            S["kv_row"], newkv_out.at[l], S["kv_row_sem"].at[0]
        )
        kv_out_cp.start()

        # ---- attention per live request (rows of one request share their page fetches), in a
        # runtime loop: the body is emitted once, not once per bucket slot
        S["qn_s"][...] = qn
        S["kb_s"][...] = kb.astype(jnp.float32)
        S["vb_s"][...] = vb.astype(jnp.float32)
        S["attn_buf"][...] = jnp.zeros((R, c.q_dim), jnp.float32)
    with _scope("attn_core"):
        n_req_live = jnp.minimum((n_live + q - 1) // q, c.n_req)
        per_geom(
            is_global,
            lambda geo: run_attention_requests(geo, l, n_req_live),
        )
        kv_out_cp.wait()
    if packed_qkv_xpose:
        ab = S["attn_buf"][...]
        n_qblk = hq // 2
        pad_post = LANE - n_qblk * R
        a_blocks = [ab[:, p * LANE : (p + 1) * LANE] for p in range(n_qblk)]
        if pad_post > 0:
            a_blocks.append(jnp.zeros((pad_post, LANE), jnp.float32))
        a_t = jnp.transpose(jnp.concatenate(a_blocks, axis=0))
        sq = a_t * a_t
        s0 = jax.lax.rsqrt(jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps)
        s1 = jax.lax.rsqrt(jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps)
        a_out = jnp.transpose(jnp.concatenate([a_t[:hd] * s0, a_t[hd:] * s1], axis=0))
        attn_n = (
            jnp.concatenate(
                [a_out[p * R : (p + 1) * R] for p in range(n_qblk)],
                axis=1,
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        attn = (
            jax.nn.sigmoid(og.astype(jnp.bfloat16).astype(jnp.float32)) * attn_n
        ).astype(jnp.bfloat16)
    elif untiled_qkv_xpose:
        o_parts = []
        for p in range(hq // 2):
            a_t = jnp.transpose(_pad_r(S["attn_buf"][:, pl.ds(p * LANE, LANE)]))
            sq = a_t * a_t
            s0 = jax.lax.rsqrt(jnp.mean(sq[:hd], axis=0, keepdims=True) + c.rms_eps)
            s1 = jax.lax.rsqrt(jnp.mean(sq[hd:], axis=0, keepdims=True) + c.rms_eps)
            y_t = jnp.concatenate([a_t[:hd] * s0, a_t[hd:] * s1], axis=0)
            attn_p = jnp.transpose(y_t)[:R].astype(jnp.bfloat16).astype(jnp.float32)
            og_p = og[:, p * LANE : (p + 1) * LANE]
            o_parts.append(
                (
                    jax.nn.sigmoid(og_p.astype(jnp.bfloat16).astype(jnp.float32))
                    * attn_p
                ).astype(jnp.bfloat16)
            )
        attn = o_parts[0] if len(o_parts) == 1 else jnp.concatenate(o_parts, axis=1)
    else:
        attn = S["attn_buf"][...]
        attn = (
            _heads_rms(attn, hq, hd, c.rms_eps).astype(jnp.bfloat16).astype(jnp.float32)
        )
        attn = (
            jax.nn.sigmoid(og.astype(jnp.bfloat16).astype(jnp.float32)) * attn
        ).astype(jnp.bfloat16)
    if o_rs_streamed:
        with _scope("o_mv"):
            send, finish = coll.reduce_scatter_cols_streamed(
                "o_rs", S["xpack"], Hl // 2
            )

            def ship(m, col):
                w2 = Hl // 2
                c0 = m * w2 if isinstance(m, int) else pl.multiple_of(m * w2, LANE)
                S["xpack"][:, pl.ds(c0, w2)] = _pack_bf16x2(col)
                send(m)

            ws.mv(
                attn,
                l,
                "wo",
                nxt,
                sm=sm,
                on_col=ship,
                sm_ref=S["smalls"].at[l % 2],
            )
        if on_o_rs_flight is not None:
            on_o_rs_flight()
        with _scope("o_allreduce"):
            with _scope("o_rs_wait"):
                pad = finish()
            return allgather_sum(pad)
    with _scope("o_mv"):
        o = ws.mv(attn, l, "wo", nxt, sm=sm)
    with _scope("o_allreduce"):
        return allreduce(o)


def swa_prefetch_slots(window: int, q: int, chunk_tokens: int, kr: int) -> int:
    """Ring slots per request of the SWA window prefetch, 0 if the ring cannot hold two windows.

    0 keeps the base schedule (next request's prologue after the chunk loop), which needs one.
    """
    w = (window + q + chunk_tokens - 3) // chunk_tokens + 1
    return w if 2 * w <= kr else 0


def _use_swa_2req(k: KernelCtx, geo) -> bool:
    """Whether SWA batches adjacent requests (quads for ``q == 4``, pairs for ``q == 8``)."""
    c = k.c
    cpt_g = geo.cp * k.ps
    f_sub = c.chunk_pages // geo.cp
    W = swa_prefetch_slots(c.window, k.q, cpt_g, geo.kr)
    return bool(
        geo.is_global is False
        and c.kv_sal
        and c.kv_sal_fp8
        and c.sal_fp8_dot >= 2
        and c.attn_unshifted
        and c.attn_exp2
        and k.hd == 64
        and k.hkv == 2
        and k.q in (4, 8)
        and k.g == 8
        and c.n_req >= 4
        and c.packed_attn
        and cpt_g == 512
        and f_sub == 2
        and (geo.kr & (geo.kr - 1)) == 0
        and W > 0
        and W % 2 == 0
        and 4 * W <= geo.kr
        and k.S["w2"].shape[0] >= 2
        and k.S["w2"].shape[1] >= 64
        and k.S["w2"].shape[2] >= 1792
    )


def _use_swa_4req(k: KernelCtx, geo) -> bool:
    """Whether ``q == 4`` SWA batches 4 adjacent requests into one barrier-free quad."""
    if not (_use_swa_2req(k, geo) and k.q == 4):
        return False
    W = swa_prefetch_slots(k.c.window, k.q, geo.cp * k.ps, geo.kr)
    return 8 * W <= geo.kr


def _swa_ring_stride(k: KernelCtx, geo) -> int:
    """Ring slots reserved per request on SWA layers.

    ``_use_swa_4req`` with ``c.kv_ring_fp8`` addresses each 512-token SWA chunk
    directly on a flat ``[geo.kr, 4, 64, 128]`` view of ``S["kv_chunk"]`` without
    requiring even-slot parity alignment. Because cached SWA keys span
    ``[max(p_lo - window + 1, 0), p_lo)`` (own rows live in VMEM), a request uses
    at most ``(window + cpt_g - 3) // cpt_g + 1`` chunks (= 5 for ``window=2048,
    cpt_g=512``), expanding ring capacity from ``64 // 6 = 10`` to ``64 // 5 = 12``
    requests (zero mid-loop prefetch for ``bs <= 12``, one for ``bs = 13..16``).
    """
    c = k.c
    cpt_g = geo.cp * k.ps
    if (
        _use_swa_4req(k, geo)
        and c.kv_ring_fp8
        and c.chunk_pages % geo.cp == 0
        and geo.kr == c.kv_ring * (c.chunk_pages // geo.cp)
    ):
        w_tight = (c.window + cpt_g - 3) // cpt_g + 1
        if 2 * w_tight <= geo.kr:
            return w_tight
    return swa_prefetch_slots(c.window, k.q, cpt_g, geo.kr)


def _swa_issue_requests(k: KernelCtx, geo, l, j_lo, j_hi):
    """Issue SWA window DMAs for requests ``[j_lo, j_hi)`` in one 46-way layer dispatch.

    Reads layer-invariant per-request bounds and page-table bases from SMEM ``swa_meta``
    (computed once per step before layer 0) and targets ``S["kv_chunk"]`` with contiguous
    per-lane-tile ``dma.hbm_to_vmem`` copies whenever ``c.kv_ring_fp8`` is active, else
    ``S["w13"]``.
    """
    S = k.S
    c = k.c
    ps = k.ps
    q = k.q
    KR_g, cpt_g = geo.kr, geo.cp * ps
    cpt_shift = cpt_g.bit_length() - 1
    kr_pow2 = (KR_g & (KR_g - 1)) == 0
    kr_mask = KR_g - 1
    f_sub = c.chunk_pages // geo.cp
    W = _swa_ring_stride(k, geo)
    if not (k.swa_meta_ok and f_sub == 2 and kr_pow2 and geo.cp == 2):

        def _fb(jj, carry):
            sl = jnp.bitwise_and(jj * W, kr_mask) if kr_pow2 else (jj * W) % KR_g
            k.kv_prologue(geo, l, jj, sl)
            return carry

        jax.lax.fori_loop(j_lo, j_hi, _fb, 0)
        return
    use_kv_fp8 = c.kv_ring_fp8
    flat_swa_dst = bool(use_kv_fp8 and KR_g == c.kv_ring * f_sub)
    kv_swa_dst = (
        S["kv_chunk"].reshape(KR_g, 2 * (ps // LANE), *c.sal_block[:3], LANE)
        if flat_swa_dst
        else None
    )
    if not use_kv_fp8:
        kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
        w13_kv = (
            S["w13"].at[pl.ds(0, kv_slots)]
            if kv_slots < S["w13"].shape[0]
            else S["w13"]
        )
        n_ring_chunks = math.prod(w13_kv.shape) // (c.sal_words * c.chunk_pages * ps)
        kv_ring_swa = w13_kv.reshape(n_ring_chunks, c.sal_words, c.chunk_pages * ps)
    wn = swa_window_entries(c) if c.swa_window_table else 0
    fast_idx = bool(
        c.pages_per_seq >= 2
        and c.pages_per_seq % 2 == 0
        and c.n_pages_entries == c.n_req * c.pages_per_seq
        and (
            (not c.swa_window_table)
            or wn >= TABLE_ALIGN + 2 * ((c.window + cpt_g - 2) // cpt_g + 1)
        )
    )
    swa_table = S["psw_win"] if c.swa_window_table else k.psw_ref
    sg = k.swa_group_of(l)
    sg_off = sg * (c.n_req * wn if c.swa_window_table else c.n_pages_entries)
    max_pg = c.pages_per_seq - 1
    max_ent = c.n_pages_entries - 1
    n_lt_pg = ps // LANE
    only_swa = None
    if not c.kv_buf_map and c.swa_chunk_pages:
        gl = set(c.global_layers)
        all_swa = [x for x in range(c.n_layers) if x not in gl]
        if not isinstance(l, int) and k.roll_lo is not None and k.roll_hi is not None:
            lo_eff = k.roll_lo + (1 if k.roll_lo == 0 else 0)
            hi_eff = k.roll_hi - (1 if k.roll_hi == c.n_layers else 0)
            only_swa = [x for x in all_swa if lo_eff <= x < hi_eff] or all_swa
        else:
            only_swa = all_swa

    def leaf(ref):
        def one_req(jj, _c):
            slot0 = jnp.bitwise_and(jj * W, kr_mask)
            n_iss = jnp.minimum(S["swa_meta"][c.n_req + jj], KR_g)
            if fast_idx:
                bidx = sg_off + S["swa_meta"][3 * c.n_req + jj]
                max_u2 = S["swa_meta"][4 * c.n_req + jj]
            else:
                ci0 = S["swa_meta"][jj]
                seq_base = jj * c.pages_per_seq
                if c.swa_window_table:
                    win_off = (sg * c.n_req + jj) * wn
                    base = S["psw_base"][jj] * TABLE_ALIGN
                else:
                    win_off = sg * c.n_pages_entries

            def one_chunk(u, carry):
                slot = jnp.bitwise_and(slot0 + u, kr_mask)
                if fast_idx:
                    idx0 = bidx + jnp.minimum(jax.lax.shift_left(u, 1), max_u2)
                    page0 = swa_table[idx0]
                    page1 = swa_table[idx0 + 1]
                else:
                    pg0_no = jax.lax.shift_left(ci0 + u, 1)
                    ent0 = jnp.minimum(seq_base + jnp.minimum(pg0_no, max_pg), max_ent)
                    ent1 = jnp.minimum(
                        seq_base + jnp.minimum(pg0_no + 1, max_pg), max_ent
                    )
                    if c.swa_window_table:
                        page0 = swa_table[win_off + jnp.clip(ent0 - base, 0, wn - 1)]
                        page1 = swa_table[win_off + jnp.clip(ent1 - base, 0, wn - 1)]
                    else:
                        page0 = swa_table[win_off + ent0]
                        page1 = swa_table[win_off + ent1]
                sem = S["kv_chunk_sems"].at[slot]
                if flat_swa_dst:
                    for t in range(n_lt_pg):
                        pltpu.make_async_copy(
                            ref.at[page0, :, :, :, pl.ds(t * LANE, LANE)],
                            kv_swa_dst.at[slot, t],
                            sem,
                        ).start()
                    for t in range(n_lt_pg):
                        pltpu.make_async_copy(
                            ref.at[page1, :, :, :, pl.ds(t * LANE, LANE)],
                            kv_swa_dst.at[slot, n_lt_pg + t],
                            sem,
                        ).start()
                elif use_kv_fp8:
                    e = jax.lax.shift_right_logical(slot, 1)
                    lt0 = jnp.bitwise_and(slot, 1) * (2 * n_lt_pg)
                    for t in range(n_lt_pg):
                        pltpu.make_async_copy(
                            ref.at[page0, :, :, :, pl.ds(t * LANE, LANE)],
                            S["kv_chunk"].at[e, lt0 + t],
                            sem,
                        ).start()
                    for t in range(n_lt_pg):
                        pltpu.make_async_copy(
                            ref.at[page1, :, :, :, pl.ds(t * LANE, LANE)],
                            S["kv_chunk"].at[e, lt0 + n_lt_pg + t],
                            sem,
                        ).start()
                else:
                    e = jax.lax.shift_right_logical(slot, 1)
                    p0_off = jax.lax.shift_left(jnp.bitwise_and(slot, 1), cpt_shift)
                    pltpu.make_async_copy(
                        k.page_src(ref, page0),
                        kv_ring_swa.at[e, :, pl.ds(pl.multiple_of(p0_off, LANE), ps)],
                        sem,
                    ).start()
                    pltpu.make_async_copy(
                        k.page_src(ref, page1),
                        kv_ring_swa.at[
                            e, :, pl.ds(pl.multiple_of(p0_off + ps, LANE), ps)
                        ],
                        sem,
                    ).start()
                return carry

            jax.lax.fori_loop(0, n_iss, one_chunk, 0)
            return _c

        jax.lax.fori_loop(j_lo, j_hi, one_req, 0)

    if c.kv_buf_map:
        _dispatch(k.kv_buf_of(l), k.KV_BUFS, leaf)
    else:
        _dispatch(l, k.KV, leaf, only_swa)


_GLOBAL_SHALLOW_STRIP_TOKENS = (
    256  # score strip width (2 lane tiles, avoids full 1024-col F32 scores)
)
_GLOBAL_SHALLOW_P_SLOTS = (
    4  # static BF16 P slots in S["w2"][0] (cols 0, 1024, 2048, 3072)
)
_GLOBAL_U6_UNROLL = 6  # chunks per dispatched G15 main-loop iteration
_GLOBAL_U6_BMAP6 = (0, 1, 2, 3, 4, 5, 0, 1)  # 6-bank exact 2-chunk-lag P-slot map


def _pos_while_count(n_iters, body_fn):
    """Positive-trip ``while_loop`` invoking ``body_fn(idx)`` for ``idx = 0..n_iters - 1``.

    Args:
        n_iters: Strictly positive runtime iteration count (caller guarantees ``> 0``).
        body_fn: Side-effecting body receiving the ``int32`` loop index.
    """

    def _step(state):
        _, idx = state
        body_fn(idx)
        nxt = idx + 1
        return (nxt < n_iters, nxt)

    jax.lax.while_loop(
        lambda st: st[0],
        _step,
        (jnp.bool_(True), jnp.int32(0)),
    )


def _pos_while_step(n_end, step: int, body_fn, init_acc):
    """Positive-trip ``while_loop`` stepping ``idx = 0, step, ... < n_end`` with carry.

    Args:
        n_end: Strictly positive loop upper bound (multiple of ``step``).
        step: Positive compile-time stride per iteration.
        body_fn: Pure step ``(idx, acc) -> acc``.
        init_acc: Initial carry value.
    """

    def _step(state):
        _, idx, ac = state
        ac = body_fn(idx, ac)
        nxt = idx + step
        return (nxt < n_end, nxt, ac)

    _, _, ac_out = jax.lax.while_loop(
        lambda st: st[0],
        _step,
        (jnp.bool_(True), jnp.int32(0), init_acc),
    )
    return ac_out


def _global_refill_bounds_flags(
    pages_per_seq: int,
    n_pages_entries: int,
    n_req: int,
    max_position: int,
    cp: int,
    cpt_g: int,
    ring_depth: int,
) -> tuple[bool, bool, bool]:
    """Compute static page-table clamping flags for shallow global KV refills.

    Args:
        pages_per_seq: Page-table stride in pages allocated per request slot.
        n_pages_entries: Total flattened entries in ``pf_ref``.
        n_req: Static request-bucket capacity ``c.n_req``.
        max_position: Maximum valid token position ``c.max_position``.
        cp: Pages per global KV chunk (4 for 256-token pages, 1024-token chunks).
        cpt_g: Tokens per global KV chunk (``cp * page_size``).
        ring_depth: Global KV ring capacity in chunks (``D = geo.kr``).

    Returns:
        ``(need_ent_clamp, chunk_clamp_ok, direct_refill_ok)`` static booleans.
    """
    need_ent_clamp = n_pages_entries < n_req * pages_per_seq
    # Single per-chunk clamp is exact whenever either pages_per_seq is a
    # multiple of cp or the whole-chunk prefix covers all valid positions
    # [0, max_position) (e.g. Muse Spark pages_per_seq=4098, cp=4,
    # cpt_g=1024 -> 1024*1024 = 1,048,576 == max_position, so the 2 spare
    # tail pages are unreachable by live requests).
    chunk_clamp_ok = bool(
        pages_per_seq >= cp
        and (
            pages_per_seq % cp == 0
            or (max_position > 0 and (pages_per_seq // cp) * cpt_g >= max_position)
        )
    )
    # Direct unclamped page-table addressing is provably in-bounds for every
    # live chunk (v < n_ch <= max_fast) and every next/dead-tail refill chunk
    # (0 <= v - n_ch < D <= max_fast) when multi_req holds and pages_per_seq
    # covers both all valid positions [0, max_position) and a full D-chunk ring.
    direct_refill_ok = bool(
        n_req > 1
        and chunk_clamp_ok
        and not need_ent_clamp
        and pages_per_seq >= ring_depth * cp
        and max_position > 0
        and (pages_per_seq // cp) * cpt_g >= max_position
    )
    return need_ent_clamp, chunk_clamp_ok, direct_refill_ok


def _global_refill_totals(
    n_ch,
    n_pro_nxt,
    ring_depth: int,
    *,
    multi_req: bool,
    single_kv_ref: bool,
):
    """Compute early next-request prologue chunks and total steady-state refill chunks.

    Args:
        n_ch: Cached chunk count for the active request ``j``.
        n_pro_nxt: Prologue chunk count for request ``j + 1`` (``0`` if no next request).
        ring_depth: Global KV ring capacity in chunks (``D``).
        multi_req: Whether ``c.n_req > 1``.
        single_kv_ref: Whether the layer uses a single KV buffer ref (L61 / unified KV)
            instead of a 15-way dispatched rolled global switch.
    """
    if multi_req:
        if not single_kv_ref:
            n_early = jnp.int32(0)
            n_ref_total = jnp.where(
                n_ch >= ring_depth,
                jnp.clip(n_ch - ring_depth + n_pro_nxt, jnp.int32(0), n_ch),
                jnp.int32(0),
            )
        else:
            n_early = jnp.minimum(
                n_pro_nxt, jnp.maximum(ring_depth - n_ch, jnp.int32(0))
            )
            n_ref_total = jnp.clip(n_ch - ring_depth + n_pro_nxt, jnp.int32(0), n_ch)
    else:
        n_early = jnp.int32(0)
        n_ref_total = jnp.maximum(n_ch - ring_depth, jnp.int32(0))
    return n_early, n_ref_total


def _global_u6_chunk_plan(n_ch, p_lo, cpt_shift: int, u_main: int = _GLOBAL_U6_UNROLL):
    """Compute full-chunk count and unmasked ``u6`` trip count for dispatched G15 layers.

    Args:
        n_ch: Total cached chunks ``ceil(p_lo / cpt_g)`` for request ``j``.
        p_lo: Exclusive cached token bound (``pos[r0]``).
        cpt_shift: ``log2(cpt_g)`` (10 for 1024-token chunks).
        u_main: Unroll factor (6 for the 6-bank G15 loop).

    Returns:
        ``(n_full, k_main, n_main_end)`` where ``n_main_end = k_main * u_main`` and
        every chunk in ``[0, n_main_end + 2)`` is strictly full (``< p_lo``).
    """
    n_full = jnp.minimum(
        n_ch,
        jax.lax.shift_right_logical(jnp.maximum(p_lo, jnp.int32(0)), cpt_shift),
    )
    k_main = jnp.maximum(n_full - 2, jnp.int32(0)) // u_main
    n_main_end = k_main * u_main
    return n_full, k_main, n_main_end


def _global_refill_page_entries(
    v_r,
    n_ch,
    j_ent_base,
    nxt_ent_base,
    nxt_ent_off,
    cp: int,
    cp_shift: int,
    max_pg: int,
    max_ch_pg: int,
    max_ent: int,
    *,
    multi_req: bool,
    direct_refill_ok: bool,
    chunk_clamp_ok: bool,
    need_ent_clamp: bool,
    v_base_pg=None,
    t_i: int = 0,
):
    """Compute the ``cp`` flattened ``pf_ref`` entry indices for refill chunk ``v_r``.

    Args:
        v_r: Virtual chunk index ``n_pv0 + D + t_i`` across request ``j`` and ``j + 1``.
        n_ch: Cached chunk count of request ``j``.
        j_ent_base: Flattened ``pf_ref`` start index for request ``j``.
        nxt_ent_base: Flattened ``pf_ref`` start index for request ``j + 1``.
        nxt_ent_off: Precomputed ``nxt_ent_base - (n_ch << cp_shift)`` offset.
        cp: Pages per chunk.
        cp_shift: ``log2(cp)``.
        max_pg: ``pages_per_seq - 1``.
        max_ch_pg: ``pages_per_seq // cp - 1``.
        max_ent: ``n_pages_entries - 1``.
        multi_req: Whether ``c.n_req > 1``.
        direct_refill_ok: Whether unclamped direct addressing is statically in-bounds.
        chunk_clamp_ok: Whether a single per-chunk clamp is exact.
        need_ent_clamp: Whether ``n_pages_entries < n_req * pages_per_seq``.
        v_base_pg: Optional pre-shifted ``(n_pv0 + D) << cp_shift`` base for direct path.
        t_i: Static chunk offset in ``[0, u_main)`` paired with ``v_base_pg``.
    """
    if direct_refill_ok:
        base_off = (
            jnp.where(v_r < n_ch, j_ent_base, nxt_ent_off) if multi_req else j_ent_base
        )
        if v_base_pg is not None:
            ent_base = v_base_pg + base_off
            pg_off = t_i * cp
            return [ent_base + (pg_off + pi) for pi in range(cp)]
        ent0 = jax.lax.shift_left(v_r, cp_shift) + base_off
        return [ent0 + pi for pi in range(cp)]
    if multi_req:
        in_self = v_r < n_ch
        v_rel = jnp.where(in_self, v_r, v_r - n_ch)
        base_e = jnp.where(in_self, j_ent_base, nxt_ent_base)
    else:
        v_rel = v_r
        base_e = j_ent_base
    if chunk_clamp_ok:
        ent0 = base_e + jax.lax.shift_left(jnp.minimum(v_rel, max_ch_pg), cp_shift)
        return [
            jnp.minimum(ent0 + pi, max_ent) if need_ent_clamp else (ent0 + pi)
            for pi in range(cp)
        ]
    pg_base = jax.lax.shift_left(v_rel, cp_shift)
    return [
        jnp.minimum(base_e + jnp.minimum(pg_base + pi, max_pg), max_ent)
        if need_ent_clamp
        else (base_e + jnp.minimum(pg_base + pi, max_pg))
        for pi in range(cp)
    ]


def _global_tail_next_plan(
    n_ch,
    n_ref_done,
    n_ref_total,
    n_pro_nxt,
    slot_base,
    slot_base_nxt,
    ring_depth: int,
    *,
    single_kv_ref: bool,
):
    """Compute the hoisted post-compute tail-next prologue range for request ``j + 1``.

    Args:
        n_ch: Cached chunk count of request ``j``.
        n_ref_done: Refill chunks already issued during request ``j``'s main loop.
        n_ref_total: Total steady-state refills scheduled for request ``j``.
        n_pro_nxt: Target prologue chunks for request ``j + 1``.
        slot_base: Starting KV ring slot of request ``j``.
        slot_base_nxt: Starting KV ring slot of request ``j + 1``.
        ring_depth: Global KV ring depth ``D`` (power of two).
        single_kv_ref: Whether ``j`` used the single-ref early-next prologue path.

    Returns:
        ``(n_tail_nxt, v_nxt0_tail, slot0_tail)`` for ``_issue_next_range``.
    """
    d_mask = ring_depth - 1
    c_nxt_lo = jnp.maximum(n_ref_done, n_ch - ring_depth)
    if not single_kv_ref:
        ge_d = n_ch >= ring_depth
        n_tail_nxt = jnp.where(
            ge_d,
            jnp.maximum(n_ref_total - c_nxt_lo, jnp.int32(0)),
            n_pro_nxt,
        )
        v_nxt0_tail = jnp.where(ge_d, c_nxt_lo + ring_depth - n_ch, jnp.int32(0))
        slot0_tail = jnp.where(
            ge_d, jnp.bitwise_and(slot_base + c_nxt_lo, d_mask), slot_base_nxt
        )
    else:
        n_tail_nxt = jnp.maximum(n_ref_total - c_nxt_lo, jnp.int32(0))
        v_nxt0_tail = c_nxt_lo + ring_depth - n_ch
        slot0_tail = jnp.bitwise_and(slot_base + c_nxt_lo, d_mask)
    return n_tail_nxt, v_nxt0_tail, slot0_tail


def _global_tn_page_step(
    slot0_pg,
    ent0_pg,
    v_nxt0_pg,
    nxt_ent_base,
    p0,
    pg_ring_mask: int,
    cp_shift: int,
    max_pg: int,
    max_ent: int,
    *,
    direct_refill_ok: bool,
    need_ent_clamp: bool,
    pair: bool,
):
    """Compute ring page slot(s), chunk semaphore slot, and ``pf_ref`` entry index(es) for one TN step.

    Args:
        slot0_pg: Starting ring page index ``slot0 << cp_shift``.
        ent0_pg: Starting flattened page-table entry ``nxt_ent_base + v_nxt0_pg``.
        v_nxt0_pg: Starting relative page index ``v_nxt0 << cp_shift`` in request ``j + 1``.
        nxt_ent_base: Flattened ``pf_ref`` base for request ``j + 1``.
        p0: Relative page offset within the tail-next range (even when ``pair=True``).
        pg_ring_mask: ``D * cp - 1`` page-ring wrap mask.
        cp_shift: ``log2(cp)``.
        max_pg: ``pages_per_seq - 1``.
        max_ent: ``n_pages_entries - 1``.
        direct_refill_ok: Whether direct unclamped entry addressing is valid.
        need_ent_clamp: Whether ``n_pages_entries < n_req * pages_per_seq``.
        pair: When True, compute a 2-page pair sharing one chunk slot ``sl``.

    Returns:
        ``(pg_slots, sl, ent_indices)`` tuples of length 2 (``pair=True``) or 1.
    """
    pg0 = jnp.bitwise_and(slot0_pg + p0, pg_ring_mask)
    sl = jax.lax.shift_right_logical(pg0, cp_shift)
    if pair:
        if direct_refill_ok:
            e0 = ent0_pg + p0
            return (pg0, pg0 + 1), sl, (e0, e0 + 1)
        e0 = nxt_ent_base + jnp.minimum(v_nxt0_pg + p0, max_pg)
        e1 = nxt_ent_base + jnp.minimum(v_nxt0_pg + p0 + 1, max_pg)
        if need_ent_clamp:
            e0 = jnp.minimum(e0, max_ent)
            e1 = jnp.minimum(e1, max_ent)
        return (pg0, pg0 + 1), sl, (e0, e1)
    if direct_refill_ok:
        return (pg0,), sl, (ent0_pg + p0,)
    ent = nxt_ent_base + jnp.minimum(v_nxt0_pg + p0, max_pg)
    if need_ent_clamp:
        ent = jnp.minimum(ent, max_ent)
    return (pg0,), sl, (ent,)


def _use_global_shallow(k: KernelCtx, geo) -> bool:
    """Whether global layers use the shallow Depth-2 BF16-Q/BF16-P single-loop pipeline.

    Supports ``4 <= c.n_req <= 32`` (covering ``q=4`` up to ``bs=32, R=128`` and
    ``q=8`` up to ``bs=16, R=128``; ``q=8, bs=32`` is excluded by ``c.kv_ring_fp8``).
    Requires ``geo.kr == 32`` (32 chunks on serving TPU7x) so steady-state
    KV refills maintain an 18-chunk prefetch distance over HBM3e, and ``S["w2"]``
    shape ``>= (3, 64, 4096)`` (u32) to host 4 static 1024-token BF16 P slots
    (``[128, 4096]`` bf16), per-row anchor/denominator scratch, and chunk-0 F32 prologue
    scores with zero extra VMEM.
    """
    if tpu_envs.SGLANG_TPU_MUSE_MK_DEV_GLOBAL_SHALLOW.get() == 0:
        return False
    c = k.c
    cpt_g = geo.cp * k.ps
    return bool(
        geo.is_global is True
        and c.kv_sal
        and c.kv_sal_fp8
        and c.sal_fp8_dot >= 2
        and c.attn_unshifted
        and c.attn_exp2
        and c.attn_col_mask
        and c.packed_attn
        and k.hd == 64
        and k.hkv == 2
        and k.g == 8
        and (k.q == 8 or (k.q == 4 and k.R >= 32))
        and 4 <= c.n_req <= 32
        and c.bf16_collectives
        and c.kv_ring_fp8
        and cpt_g == 1024
        and (geo.cp & (geo.cp - 1)) == 0
        and geo.kr == 32
        and (geo.kr & (geo.kr - 1)) == 0
        and c.n_pages_entries >= c.n_req * c.pages_per_seq
        and k.S["w2"].shape[0] >= 3
        and k.S["w2"].shape[1] >= 64
        and k.S["w2"].shape[2] >= 4096
        and bool(c.global_layers)
    )


def kv_prologue_step(k: KernelCtx, is_global, l):
    """Issue initial KV prologue before ``qkvg`` (up to 8 requests under ``_use_swa_2req``).

    When ``8 * W <= geo.kr`` (48 <= 64 on TPU7x SWA), issuing requests ``[0, min(n, 8))``
    before ``qkvg`` hides all first-8 SWA window DMAs behind ``qkvg_mv``: ``b == 8`` needs
    zero KV dispatch walks inside ``attn_core``, and ``b >= 16`` saves one 46-way walk per
    SWA layer (requests ``[4k+4, 4k+8)`` are issued at ``j0 = 4k >= 4`` once ``[0, 4k)``
    have been consumed, keeping at most 8 contiguous requests = 48 <= 64 slots live).
    """

    def _pro(geo):
        if _use_swa_4req(k, geo):
            n_req_live = jnp.minimum((k.n_live + k.q - 1) // k.q, k.c.n_req)
            W = _swa_ring_stride(k, geo)
            pre_g = geo.kr // W
            _swa_issue_requests(k, geo, l, jnp.int32(0), jnp.minimum(n_req_live, pre_g))
            return
        if _use_swa_2req(k, geo):
            n_req_live = jnp.minimum((k.n_live + k.q - 1) // k.q, k.c.n_req)
            W = _swa_ring_stride(k, geo)
            pre_g = 8 if 8 * W <= geo.kr else 2
            _swa_issue_requests(k, geo, l, jnp.int32(0), jnp.minimum(n_req_live, pre_g))
            return
        k.kv_prologue(geo, l, 0)

    k.per_geom(is_global, _pro)


def _run_swa_4req_schedule(
    n_req_cap: int,
    n_req_live,
    pre_g: int,
    *,
    issue_fn,
    quad_fn,
    pair_fn,
    single_fn,
):
    """Run the unified SWA quad -> pair -> single request schedule with lookahead prefetch.

    Args:
        n_req_cap: Static bucket capacity ``c.n_req``.
        n_req_live: Runtime live request count in ``[0, n_req_cap]``.
        pre_g: Maximum concurrently prefetched requests ``geo.kr // W``.
        issue_fn: Callback ``(lo, hi)`` issuing KV prologue DMAs for requests ``[lo, hi)``.
        quad_fn: Callback ``(j_even) -> bool`` attempting a 4-request (or 3-request masked) quad.
        pair_fn: Optional callback ``(j_even) -> bool`` attempting a 2-request pair,
            or ``None`` to omit the pair arm (saving IMEM at ``rows >= 128``).
        single_fn: Callback ``(j)`` running the single-request fallback for request ``j``.
    """

    def _swa_cond(state):
        j, _ = state
        return j < n_req_live

    def _swa_step(state):
        j, prefetched_hi = state
        if n_req_cap > pre_g:
            need_pre = (prefetched_hi - j <= pre_g - 4) & (prefetched_hi < n_req_live)

            def _do_pre():
                nxt_hi = jnp.minimum(j + pre_g, n_req_live)
                issue_fn(prefetched_hi, nxt_hi)
                return nxt_hi

            prefetched_hi = jax.lax.cond(need_pre, _do_pre, lambda: prefetched_hi)

        even_j = jnp.bitwise_and(j, 1) == 0
        j_even = jnp.bitwise_and(j, -2)
        # For remainder 3 (e.g., bs=11, 15), one masked 4-request quad is faster
        # than pair + odd-tail (~0.5 us/layer faster, zero extra KV DMA because
        # the 4th lane reuses request j+2's prefetched slot and zeroes its output).
        can_quad = even_j & (j + 3 <= n_req_live)

        def _try_quad():
            ok = quad_fn(j_even)
            return jnp.where(
                ok, jnp.minimum(jnp.int32(4), n_req_live - j_even), jnp.int32(0)
            )

        step = jax.lax.cond(can_quad, _try_quad, lambda: jnp.int32(0))
        if pair_fn is not None:
            can_pair = even_j & (j + 2 <= n_req_live)

            def _try_pair():
                ok = pair_fn(j_even)
                return jnp.where(ok, jnp.int32(2), jnp.int32(0))

            step = jax.lax.cond((step == 0) & can_pair, _try_pair, lambda: step)

        @pl.when(step == 0)
        def _do_single():
            single_fn(j)

        step = jnp.where(step == 0, jnp.int32(1), step)
        return j + step, prefetched_hi

    init_pre = (
        jnp.minimum(n_req_live, jnp.int32(pre_g)) if n_req_cap > pre_g else n_req_live
    )
    jax.lax.while_loop(_swa_cond, _swa_step, (jnp.int32(0), init_pre))


def run_attention_requests(k: KernelCtx, geo, l, n_req_live):
    """Run ``geo``'s per-request attention loop (single-req, quads for ``q=4``, pairs for ``q=8``)."""
    if _use_global_shallow(k, geo):
        use_fp8_q = bool(k.c.attn_fp8_qk)
        q_tmp = _global_q_tmp_ref(k, fp8=use_fp8_q)
        if q_tmp is not None:

            @pl.when(n_req_live > 0)
            def _init_global_q0():
                if use_fp8_q:
                    q_tmp[:, :] = pltpu.bitcast(
                        _build_global_q_fp8(k, jnp.int32(0)), jnp.uint32
                    )
                else:
                    q_tmp[:, :] = _build_global_q_bf16(k, jnp.int32(0))

        def global_req_loop(j, slot_base):
            return _request_global_shallow_body(k, geo, l, j, n_req_live, slot_base)

        jax.lax.fori_loop(0, n_req_live, global_req_loop, jnp.int32(0))
        return
    if k.c.n_req == 1:

        @pl.when(n_req_live > 0)
        def _():
            k.request_attention_body(geo, l, jnp.int32(0), n_req_live)

        return
    if _use_swa_4req(k, geo):
        # Single unified request loop (quad -> pair -> single) with one hoisted
        # lookahead prefetch and one single-request fallback body. Using the tight
        # ring stride W = _swa_ring_stride(k, geo) (= 5 on kv_ring_fp8 TPU7x) gives
        # pre_g = geo.kr // W = 12 requests (60 <= 64 slots), eliminating mid-loop
        # _swa_issue_requests completely for bs <= 12 and cutting bs=13..16 to one.
        W = _swa_ring_stride(k, geo)
        pre_g = geo.kr // W

        def _issue_swa_pre(lo, hi):
            with _scope("kv_prologue"):
                _swa_issue_requests(k, geo, l, lo, hi)

        # At rows >= 128 (bs=32, 8 full quads), omitting the secondary 2-req
        # pair arm saves ~1.9k IMEM bundles inside the rolled layer loop
        # (keeping the loop inside the 64K TPU7x I-cache); partial batches
        # with n_req_live % 4 == 2 cleanly use the single-request fallback.
        swa_pair_fn = (
            (
                lambda j_even: _request_swa_pair_body(
                    k,
                    geo,
                    l,
                    j_even,
                    n_req_live,
                    skip_prefetch=True,
                    return_handled=True,
                )
            )
            if k.c.rows < 128
            else None
        )
        _run_swa_4req_schedule(
            k.c.n_req,
            n_req_live,
            pre_g,
            issue_fn=_issue_swa_pre,
            quad_fn=lambda j_even: _request_swa_quad_body(
                k, geo, l, j_even, n_req_live, skip_prefetch=True, return_handled=True
            ),
            pair_fn=swa_pair_fn,
            single_fn=lambda j: _request_swa_attention_body(
                k, geo, l, j, n_req_live, skip_prefetch=True
            ),
        )
        return
    if _use_swa_2req(k, geo):
        n_pairs = jax.lax.shift_right_logical(n_req_live, 1)

        def pair_loop(p_idx, carry):
            _request_swa_pair_body(k, geo, l, 2 * p_idx, n_req_live)
            return carry

        jax.lax.fori_loop(0, n_pairs, pair_loop, 0)

        # Odd tail request j = n_req_live - 1 is already prefetched and has no j + 1:
        # skip_prefetch=True eliminates ~4,400 dead static bundles from the odd tail.
        @pl.when(jnp.bitwise_and(n_req_live, 1) != 0)
        def _():
            _request_swa_attention_body(
                k,
                geo,
                l,
                jax.lax.shift_left(n_pairs, 1),
                n_req_live,
                skip_prefetch=True,
            )

        return

    def req_loop(j, carry):
        k.request_attention_body(geo, l, j, n_req_live)
        return carry

    jax.lax.fori_loop(0, n_req_live, req_loop, 0)


def request_attention_body(k: KernelCtx, geo, l, j, n_req_live):
    """Both local KV heads in one MXU op per step: the query rows of all heads are

    stacked ``[hkv*q*g, .]`` (rows ``(h, t, gi)``). Padded pools: scored
    against the
    chunk's interleaved key rows ``(token, h)``, scores of the other head
    masked. Packed
    pools (kv_packed): a token's one row holds every head side by side and a
    query row
    carries its q in its head's lanes, zeros elsewhere, so the op scores only
    same-head
    pairs: one key row per token and no head mask.
    """
    He = k.He
    KV = k.KV
    R = k.R
    S = k.S
    c = k.c
    g = k.g
    hd = k.hd
    hkv = k.hkv
    kv_prologue = k.kv_prologue
    pd = k.pd
    pf_ref = k.pf_ref
    ph = k.ph
    pos_ref = k.pos_ref
    ps = k.ps
    q = k.q
    req_geom = k.req_geom
    ring_load = k.ring_load
    rows_at = k.rows_at
    start_page = k.start_page
    wait_chunk = k.wait_chunk
    yw = k.yw
    is_global, KR_g, cpt_g = geo.is_global, geo.kr, geo.cp * ps
    if (
        is_global is False
        and c.kv_sal
        and c.kv_sal_fp8
        and c.sal_fp8_dot >= 2
        and c.attn_unshifted
        and c.attn_exp2
        and hd == 64
        and hkv == 2
        and c.packed_attn
        and cpt_g >= 256
        and cpt_g % 256 == 0
    ):
        _request_swa_attention_body(k, geo, l, j, n_req_live)
        return
    r0 = pl.multiple_of(j * q, q)
    qg = q * g
    # SWA window prefetch: request j's chunks take ring slots from (j * W) % KR, W slots apart,
    # so request j + 1's window can be in flight during request j's chunk loop
    W = swa_prefetch_slots(c.window, q, cpt_g, KR_g) if is_global is False else 0
    swa_pre = W > 0
    if swa_pre:
        sbase = (j * W) % KR_g

    kr_pow2_g = bool(is_global is True and (KR_g & (KR_g - 1)) == 0)
    kr_mask_g = KR_g - 1

    def g_slot(idx):
        if kr_pow2_g:
            if isinstance(idx, int):
                return idx & kr_mask_g
            return jnp.bitwise_and(idx, kr_mask_g)
        return idx % KR_g

    def ring_slot(i):
        return (i + sbase) % KR_g if swa_pre else g_slot(i)

    p_lo, first_ch, n_ch = req_geom(geo, j)
    if c.n_req == 1 and R == 8:
        qrows = S["qn_s"][...][:q]  # [q, q_dim]
    else:
        qrows = rows_at(S["qn_s"], r0, q)  # [q, q_dim]

    def qrow(h, t, gi):
        x = qrows[t : t + 1, (h * g + gi) * hd : (h * g + gi + 1) * hd]
        if not c.packed_attn:
            return x
        z = jnp.zeros((1, hd), x.dtype)
        return jnp.concatenate([x if hh == h else z for hh in range(hkv)], axis=1)

    q2_raw = jnp.concatenate(
        [qrow(h, t, gi) for h in range(hkv) for t in range(q) for gi in range(g)],
        axis=0,
    )  # [hkv*qg, hd or pd] f32
    if c.attn_exp2:  # scores in log2 units: p = exp2(score)
        q2, sc = (q2_raw * (c.attn_scale * LOG2E)).astype(jnp.bfloat16), 1.0
    elif c.attn_unshifted or c.fold_attn_scale:  # power-of-two scale: exact
        q2 = q2_raw.astype(jnp.bfloat16) * jnp.asarray(c.attn_scale, jnp.bfloat16)
        sc = 1.0
    else:
        q2, sc = q2_raw.astype(jnp.bfloat16), c.attn_scale
    use_fp8_q = bool(
        (c.attn_opt == 4 or c.attn_fp8_qk)
        and c.attn_exp2
        and c.kv_sal
        and c.kv_sal_fp8
        and c.sal_fp8_dot >= 1
        and is_global is not False
    )
    if use_fp8_q:
        q_f32, q_sc = _scale_fp8_range(q2_raw * (c.attn_scale * LOG2E))
        q_lhs = q_f32.astype(jnp.float8_e4m3fn)
    else:
        q_f32, q_lhs, q_sc = None, q2, sc
    rowpos = jnp.concatenate(
        [jnp.broadcast_to(pos_ref[r0 + t], (g, 1)) for t in range(q)] * hkv,
        axis=0,
    )  # [hkv*qg, 1]
    rowhead = jax.lax.broadcasted_iota(jnp.int32, (hkv * qg, 1), 0) // qg

    # unshifted: m is unused and the chunk loops keep [rows, LANE] lane partials of the
    # row sums (reduced across lanes once, before the request's own rows)
    init = (
        jnp.full((hkv * qg, 1), NEG, jnp.float32),
        jnp.zeros((hkv * qg, LANE if c.attn_unshifted else 1), jnp.float32),
        jnp.zeros((hkv * qg, c.attn_width), jnp.float32),
    )
    col = jax.lax.broadcasted_iota(jnp.int32, (1, cpt_g * ph), 1)
    colhead = col % ph
    coltok = col // ph
    kdim = pd if c.packed_attn else hd

    def pv(pexp, v, v_t):
        """P @ V; ``v_t``: v is [kv_dim, tokens] (SAL chunks), else [tokens, dim]."""
        lhs = (
            pexp
            if pexp.dtype in (jnp.bfloat16, jnp.float8_e4m3fn)
            else pexp.astype(jnp.bfloat16)
        )
        return jax.lax.dot_general(
            lhs,
            v,
            (((1,), (1 if v_t else 0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def online(carry, s_, v, v_t=False):
        m, lsum, acc = carry
        if c.attn_unshifted:
            with _scope("softmax"):
                pexp = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                if lsum.shape[1] == LANE:
                    for lt in range(pexp.shape[1] // LANE):
                        lsum = lsum + pexp[:, lt * LANE : (lt + 1) * LANE]
                else:
                    lsum = lsum + jnp.sum(pexp, axis=1, keepdims=True)
            with _scope("pv"):
                acc = acc[:, : v.shape[0 if v_t else 1]] + pv(pexp, v, v_t)
            return m, lsum, acc
        with _scope("softmax"):
            m_new = jnp.maximum(m, jnp.max(s_, axis=1, keepdims=True))
            corr = jnp.exp(m - m_new)
            pexp = jnp.exp(s_ - m_new)
            lsum = lsum * corr + jnp.sum(pexp, axis=1, keepdims=True)
        with _scope("pv"):
            acc = acc[:, : v.shape[0 if v_t else 1]] * corr + pv(pexp, v, v_t)
        return m_new, lsum, acc

    def sal_unpack(slot):
        """A ring chunk -> K, V as [kv_dim, cpt_g], rows h * hd + dim, tokens on lanes."""
        fp8_k = c.kv_sal_fp8 and c.sal_fp8_dot >= 1
        fp8_v = c.kv_sal_fp8 and c.sal_fp8_dot >= 2
        x8 = pltpu.bitcast(
            ring_load(geo, slot), c.kv_dtype
        )  # [2 * kv_heads * hd, cpt_g]
        xb = None if (fp8_k and fp8_v) else x8.astype(jnp.bfloat16)
        xk, xv = (x8 if fp8_k else xb), (x8 if fp8_v else xb)
        kk = jnp.concatenate([xk[2 * h * hd : (2 * h + 1) * hd] for h in range(hkv)], 0)
        vk = jnp.concatenate(
            [xv[(2 * h + 1) * hd : (2 * h + 2) * hd] for h in range(hkv)], 0
        )
        return kk, vk

    def sal_unpack_k(slot):
        w_hd = hd // c.sal_pack
        fp8_k = c.kv_sal_fp8 and c.sal_fp8_dot >= 1
        parts = []
        for h in range(hkv):
            xh = pltpu.bitcast(ring_load(geo, slot, 2 * h * w_hd, w_hd), c.kv_dtype)
            parts.append(xh if fp8_k else xh.astype(jnp.bfloat16))
        return jnp.concatenate(parts, axis=0)

    def sal_unpack_v(slot):
        w_hd = hd // c.sal_pack
        fp8_v = c.kv_sal_fp8 and c.sal_fp8_dot >= 2
        parts = []
        for h in range(hkv):
            xh = pltpu.bitcast(
                ring_load(geo, slot, (2 * h + 1) * w_hd, w_hd), c.kv_dtype
            )
            parts.append(xh if fp8_v else xh.astype(jnp.bfloat16))
        return jnp.concatenate(parts, axis=0)

    def chunk_kv(slot):
        with _scope("kv_unpack"):
            if c.kv_sal:
                return sal_unpack(slot)
            u = (
                S["kv_chunk"].at[slot].bitcast(jnp.uint32).reshape(cpt_g * ph, pd)[...]
            )  # rows (token, h)
            # u32 -> u16 truncation keeps the low half
            kk = pltpu.bitcast(u.astype(jnp.uint16), jnp.bfloat16)
            vk = pltpu.bitcast((u >> 16).astype(jnp.uint16), jnp.bfloat16)
            return kk, vk

    def chunk_k(slot):
        if c.kv_sal and c.sal_kv_split:
            with _scope("kv_unpack"):
                return sal_unpack_k(slot)
        kk, _ = chunk_kv(slot)
        return kk

    def chunk_v(slot):
        if c.kv_sal and c.sal_kv_split:
            with _scope("kv_unpack"):
                return sal_unpack_v(slot)
        _, vk = chunk_kv(slot)
        return vk

    def qk(kk):
        if use_fp8_q and c.kv_sal:
            s_ = jax.lax.dot_general(
                q_lhs,
                kk,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            return s_ * q_sc
        s_ = jax.lax.dot_general(
            q2,
            kk if c.kv_sal else kk[:, :kdim],
            (((1,), (0 if c.kv_sal else 1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        return s_ * sc if sc != 1.0 else s_

    def chunk_scores(i, valid, clean=False):
        """Masked scores and V of chunk i; ``clean`` chunks lie wholly in the past of

        every row and skip the position and window masks.
        """
        slot = ring_slot(i)
        ci = first_ch + i
        kk, vk = chunk_kv(slot)
        live = None if c.packed_attn else colhead == rowhead
        if not clean:
            keypos = coltok + ci * cpt_g
            if c.attn_col_mask and is_global is True:
                pos_live = (keypos < p_lo) & valid
            else:
                pos_live = (keypos < p_lo) & (keypos <= rowpos) & valid
                in_win = _in_window(is_global, rowpos - keypos < c.window)
                if in_win is not None:
                    pos_live = pos_live & in_win
            live = pos_live if live is None else live & pos_live
        with _scope("qk"):
            s_ = qk(kk)
        return (s_ if live is None else jnp.where(live, s_, NEG)), vk

    def refill(ref, v):
        """Chunk v (clamped to the last one) into ring slot v % KR_g."""
        slot = v % KR_g
        ci = first_ch + jnp.minimum(v, n_ch - 1)
        for pi in range(geo.cp):
            pg_no = ci * geo.cp + pi
            ent = jnp.minimum(
                j * c.pages_per_seq + jnp.minimum(pg_no, c.pages_per_seq - 1),
                c.n_pages_entries - 1,
            )
            page = pf_ref[ent]  # a global layer's table
            start_page(ref, page, geo, slot, pi)

    def body(k, carry2, ref=None, clean=False):
        """Chunks 2k, 2k+1 as two independent online-softmax streams (two dependency

        chains for the scheduler). With ref, the two slots just read take chunks
        2k + KR_g, 2k + 1 + KR_g, issued straight-line so the copies' scalar
        work
        overlaps the vector work.
        """
        i0, i1 = 2 * k, 2 * k + 1
        valid_b = i1 < n_ch
        with _scope("kv_wait"):
            wait_chunk(geo, ring_slot(i0))

            @pl.when(valid_b)  # an odd tail re-reads chunk i0, already waited for
            def _():
                wait_chunk(geo, ring_slot(i1))

        s_a, v_a = chunk_scores(i0, True, clean)
        # stream b is always computed (masked past n_ch): a cond around it splits the body
        # into serial blocks and exposes MXU latency (SWA +28%)
        s_b, v_b = chunk_scores(
            i1 if clean else jnp.minimum(i1, n_ch - 1), valid_b, clean
        )
        out = (
            online(carry2[0], s_a, v_a, c.kv_sal),
            online(carry2[1], s_b, v_b, c.kv_sal),
        )
        if ref is not None:
            refill(ref, i0 + KR_g)
            refill(ref, i1 + KR_g)
        return out

    # Global-layer chunks before a request's last one lie wholly in the past of every
    # verify row: chunks [0, n_clean) need only the cross-head mask.
    if swa_pre and c.n_req > 1:

        @pl.when(j + 1 < n_req_live)
        def _():
            with _scope("kv_prologue"):
                kv_prologue(geo, l, j + 1, ((j + 1) * W) % KR_g)

    n_clean = _sel(is_global, jnp.maximum(n_ch - 1, 0), 0)
    NS = c.attn_streams
    all_gls = sorted(c.global_layers)
    if not isinstance(l, int) and k.roll_lo is not None and k.roll_hi is not None:
        lo_eff = k.roll_lo + (1 if k.roll_lo == 0 else 0)
        hi_eff = k.roll_hi - (1 if k.roll_hi == c.n_layers else 0)
        gls = [li for li in all_gls if lo_eff <= li < hi_eff] or all_gls
    else:
        gls = all_gls
    gls_bufs = sorted({c.layer_kv_buf(li) for li in gls}) if c.kv_buf_map else gls
    if isinstance(l, int):
        single_kv_ref = KV[l]
    elif c.kv_buf_map and len(gls_bufs) == 1:
        single_kv_ref = k.KV_BUFS[gls_bufs[0]]
    else:
        single_kv_ref = None
    hoist_rows = tpu_envs.SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS.get()
    hoist_kv = (R <= 128 or c.attn_opt == 5) if hoist_rows is None else R <= hoist_rows
    n_alias_p = _attn_p_ysend_streams(c)

    if not isinstance(n_clean, int):
        # The first KR_g chunks come from kv_prologue. Global pairs [0, k_ref) refill the
        # rest: all real chunks but the very last refill when n_ch - KR_g is odd (a copy of
        # the last chunk, drained after the loops). Sliding-window layers never refill.
        k_ref = jnp.clip((n_ch - KR_g + 1) // 2, 0, n_clean // 2)
        extra = (k_ref > 0) & (2 * k_ref - 1 + KR_g >= n_ch)

        def refill_loop(ref):
            return jax.lax.fori_loop(
                0,
                k_ref,
                functools.partial(body, ref=ref, clean=True),
                (init, init),
            )

        def branch_layers(ids, fns):
            """fns[i]() for l == ids[i], through a balanced tree of two-way branches."""
            if len(fns) == 1:
                return fns[0]()
            mid = len(fns) // 2
            return jax.lax.cond(
                l < ids[mid],
                lambda: branch_layers(ids[:mid], fns[:mid]),
                lambda: branch_layers(ids[mid:], fns[mid:]),
            )

        def hoisted(step, k_full, init0):
            """(carry, steps done) of the pipelined loop's first k_full steps, run in layer l's leaf."""
            return branch_layers(
                gls,
                [
                    lambda r=KV[x]: jax.lax.fori_loop(
                        0, k_full, functools.partial(step, ref=r), init0
                    )
                    for x in gls
                ],
            ), k_full

        M_p = hkv * qg
        M_p_fp8 = -(-M_p // 32) * 32
        w2_rows_all = (c.expert_depth + 1) * (c.inter_local // FP4_PACK)
        base_shift_bf16_ok = bool(
            is_global is True
            and c.kv_sal
            and c.kv_sal_fp8
            and c.sal_fp8_dot >= 2
            and c.attn_exp2
            and c.attn_pipe
            and c.attn_tail
            and c.attn_opt in (3, 4, 5)
            and cpt_g == 1024
            and He >= 30 * LANE
        )
        p_fp8_dt = jnp.float8_e4m3fn
        use_p_fp8 = _use_attn_p_fp8(c)

        def _prologue_bf16_scale(m_col):
            """Synthesize exact integer score shift and power-of-two unscale for BF16 exp2.

            Shifting F32 scores by ``neg_sh = -ceil(max(m_col, -100))`` before casting to
            ``bfloat16`` places the prologue peak in ``(-1, 0]`` (bfloat16 ULP <= 0.004,
            ~0.28% exp2 error) while keeping full bfloat16 exponent range so post-prologue
            score spikes never overflow or require clamping. ``sc_ref = 2^mi`` is exact
            via IEEE-754 exponent bitcast with zero EUP ops.

            Args:
                m_col: ``[M, 1]`` float32 row-wise score maximum across prologue chunks.

            Returns:
                Tuple ``(neg_sh, sc_ref)`` of ``[M, 1]`` float32 tensors satisfying
                ``2^(s + neg_sh) * sc_ref == 2^s`` exactly.
            """
            mf = jnp.ceil(jnp.maximum(m_col, jnp.float32(-100.0)))
            mi = mf.astype(jnp.int32)
            sc_ref = jax.lax.bitcast_convert_type(
                (mi + jnp.int32(127)) << jnp.int32(23),
                jnp.float32,
            )
            return -mf, sc_ref

        def _lane_max_tree(x):
            n_ln = x.shape[1] // LANE
            tiles = [x[:, lt * LANE : (lt + 1) * LANE] for lt in range(n_ln)]
            while len(tiles) > 1:
                tiles = [
                    jnp.maximum(tiles[2 * u_i], tiles[2 * u_i + 1])
                    if 2 * u_i + 1 < len(tiles)
                    else tiles[2 * u_i]
                    for u_i in range((len(tiles) + 1) // 2)
                ]
            return tiles[0]

        def _lane_sum_tree(x):
            n_ln = x.shape[1] // LANE
            tiles = [x[:, lt * LANE : (lt + 1) * LANE] for lt in range(n_ln)]
            while len(tiles) > 1:
                tiles = [
                    tiles[2 * u_i] + tiles[2 * u_i + 1]
                    if 2 * u_i + 1 < len(tiles)
                    else tiles[2 * u_i]
                    for u_i in range((len(tiles) + 1) // 2)
                ]
            return tiles[0]

        def psc_get(par, t):
            v = S["attn_psc"][par, t]
            return v[:M_p] if v.shape[0] > M_p else v

        def psc_put(par, t, psc):
            m_sc = -(-M_p // 8) * 8
            v = jnp.broadcast_to(psc, (M_p, LANE))
            if m_sc > M_p:
                v = jnp.concatenate(
                    [v, jnp.zeros((m_sc - M_p, LANE), jnp.float32)], axis=0
                )
            S["attn_psc"][par, t] = v

        def p_get(par, t, l0=0, nl=None):
            """Load probability slice ``[M_p, nl]`` for stream ``t`` at token offset ``l0``.

            Args:
                par: Buffer parity index (``0`` for single-buffered pipelines, ``0`` or ``1``).
                t: Stream slot index in ``[0, NS)``.
                l0: Starting token column within the chunk (multiple of ``LANE`` = 128).
                nl: Number of token columns to load (defaults to ``cpt_g``).
            """
            nl_e = cpt_g if nl is None else nl
            static_pt = isinstance(par, int) and isinstance(t, int)
            if use_p_fp8:
                if n_alias_p < NS and t >= n_alias_p:
                    raw_p = S["attn_p"][par, t - n_alias_p, :, pl.ds(l0, nl_e)]
                else:
                    ys_fp8 = S["ysend"].bitcast(p_fp8_dt).reshape(R * 4 * c.top_k, yw)
                    if 2 * cpt_g <= yw:
                        c0 = (
                            par * cpt_g + l0
                            if isinstance(par, int)
                            else pl.multiple_of(par * cpt_g + l0, LANE)
                        )
                        r_p = (
                            t * M_p_fp8
                            if isinstance(t, int)
                            else pl.multiple_of(t * M_p_fp8, 32)
                        )
                        raw_p = ys_fp8[pl.ds(r_p, M_p_fp8), pl.ds(c0, nl_e)]
                    else:
                        r_p = (
                            (par * n_alias_p + t) * M_p_fp8
                            if static_pt
                            else pl.multiple_of((par * n_alias_p + t) * M_p_fp8, 32)
                        )
                        raw_p = ys_fp8[pl.ds(r_p, M_p_fp8), pl.ds(l0, nl_e)]
                return raw_p[:M_p] if M_p_fp8 > M_p else raw_p
            if n_alias_p < NS and t >= n_alias_p:
                return S["attn_p"][par, t - n_alias_p, :, pl.ds(l0, nl_e)]
            if 2 * cpt_g <= yw:
                c0 = (
                    par * cpt_g + l0
                    if isinstance(par, int)
                    else pl.multiple_of(par * cpt_g + l0, LANE)
                )
                r_q = t * q if isinstance(t, int) else pl.multiple_of(t * q, q)
                return (
                    S["ysend"]
                    .bitcast(jnp.bfloat16)[pl.ds(r_q, q), :, pl.ds(c0, nl_e)]
                    .reshape(hkv * qg, nl_e)
                )
            ys_bf16 = S["ysend"].bitcast(jnp.bfloat16).reshape(R * 2 * c.top_k, yw)
            r_p = (
                (par * n_alias_p + t) * M_p
                if static_pt
                else pl.multiple_of((par * n_alias_p + t) * M_p, 8)
            )
            return ys_bf16[pl.ds(r_p, M_p), pl.ds(l0, nl_e)]

        def p_put(par, t, pb, l0=0):
            """Store probability slice ``pb`` (``[M_p, nl]``) for stream ``t`` at offset ``l0``."""
            nl_e = pb.shape[1]
            static_pt = isinstance(par, int) and isinstance(t, int)
            if use_p_fp8:
                pb_pad = (
                    jnp.concatenate(
                        [pb, jnp.zeros((M_p_fp8 - M_p, nl_e), pb.dtype)],
                        axis=0,
                    )
                    if M_p_fp8 > M_p
                    else pb
                )
                if n_alias_p < NS and t >= n_alias_p:
                    S["attn_p"][par, t - n_alias_p, :, pl.ds(l0, nl_e)] = pb_pad
                    return
                ys_fp8 = S["ysend"].bitcast(p_fp8_dt).reshape(R * 4 * c.top_k, yw)
                if 2 * cpt_g <= yw:
                    c0 = (
                        par * cpt_g + l0
                        if isinstance(par, int)
                        else pl.multiple_of(par * cpt_g + l0, LANE)
                    )
                    r_p = (
                        t * M_p_fp8
                        if isinstance(t, int)
                        else pl.multiple_of(t * M_p_fp8, 32)
                    )
                    ys_fp8[pl.ds(r_p, M_p_fp8), pl.ds(c0, nl_e)] = pb_pad
                else:
                    r_p = (
                        (par * n_alias_p + t) * M_p_fp8
                        if static_pt
                        else pl.multiple_of((par * n_alias_p + t) * M_p_fp8, 32)
                    )
                    ys_fp8[pl.ds(r_p, M_p_fp8), pl.ds(l0, nl_e)] = pb_pad
                return
            if n_alias_p < NS and t >= n_alias_p:
                S["attn_p"][par, t - n_alias_p, :, pl.ds(l0, nl_e)] = pb
                return
            if 2 * cpt_g <= yw:
                c0 = (
                    par * cpt_g + l0
                    if isinstance(par, int)
                    else pl.multiple_of(par * cpt_g + l0, LANE)
                )
                r_q = t * q if isinstance(t, int) else pl.multiple_of(t * q, q)
                S["ysend"].bitcast(jnp.bfloat16)[pl.ds(r_q, q), :, pl.ds(c0, nl_e)] = (
                    pb.reshape(q, 2 * c.top_k, nl_e)
                )
                return
            ys_bf16 = S["ysend"].bitcast(jnp.bfloat16).reshape(R * 2 * c.top_k, yw)
            r_p = (
                (par * n_alias_p + t) * M_p
                if static_pt
                else pl.multiple_of((par * n_alias_p + t) * M_p, 8)
            )
            ys_bf16[pl.ds(r_p, M_p), pl.ds(l0, nl_e)] = pb

        def qk_exp(i, lsum):
            """Probabilities (bf16) of clean chunk i and the lane partials of their row sums."""
            kk = chunk_k(i % KR_g)
            with _scope("qk"):
                s_ = qk(kk)
            with _scope("softmax"):
                pexp = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                for lt in range(cpt_g // LANE):
                    lsum = lsum + pexp[:, lt * LANE : (lt + 1) * LANE]
            return pexp.astype(jnp.bfloat16), lsum

        def pv_chunk(i, pb):
            vk = chunk_v(i % KR_g)
            with _scope("pv"):
                return pv(pb, vk, c.kv_sal)

        def refill_global(v0, count=NS, aligned_ns=False):
            """Refill chunks ``[v0, v0 + count)`` that lie within ``n_ch`` into their ring slots.

            Args:
                v0: Starting chunk offset within request ``j``.
                count: Maximum number of chunks to issue in this refill window.
                aligned_ns: True when ``v0`` is a multiple of ``count`` so ``s0 + u`` cannot
                    wrap across ``KR_g`` when ``KR_g % count == 0``.
            """
            n = jnp.clip(n_ch - v0, 0, count)
            if kr_pow2_g:
                j_ent_base = j * c.pages_per_seq
                pg_base = (first_ch + v0) * geo.cp
                max_pg = c.pages_per_seq - 1
                max_ent = c.n_pages_entries - 1
                no_wrap = aligned_ns and (KR_g % count == 0)
                s0_ref = g_slot(v0) if no_wrap else None

                def leaf(ref):
                    def one(u, carry):
                        slot = (s0_ref + u) if no_wrap else g_slot(v0 + u)
                        pg_u = pg_base + u * geo.cp
                        for pi in range(geo.cp):
                            ent = jnp.minimum(
                                j_ent_base + jnp.minimum(pg_u + pi, max_pg),
                                max_ent,
                            )
                            start_page(ref, pf_ref[ent], geo, slot, pi)
                        return carry

                    jax.lax.fori_loop(0, n, one, 0)

                with _scope("kv_refill"):

                    @pl.when(n > 0)
                    def _():
                        _dispatch(l, KV, leaf, only=gls)

                return

            def leaf(ref):
                def one(u, carry):
                    v = v0 + u
                    for pi in range(geo.cp):
                        ent = jnp.minimum(
                            j * c.pages_per_seq
                            + jnp.minimum(
                                (first_ch + v) * geo.cp + pi,
                                c.pages_per_seq - 1,
                            ),
                            c.n_pages_entries - 1,
                        )
                        start_page(ref, pf_ref[ent], geo, v % KR_g, pi)
                    return carry

                jax.lax.fori_loop(0, n, one, 0)

            with _scope("kv_refill"):

                @pl.when(n > 0)
                def _():
                    _dispatch(l, KV, leaf, only=gls)

        def refill_slot(ref, v, slot_override=None):
            """Chunk ``v`` (known ``< n_ch``) into ring slot ``v % KR_g``, straight-line."""
            slot = g_slot(v) if slot_override is None else slot_override
            ci = first_ch + v
            for pi in range(geo.cp):
                pg_no = ci * geo.cp + pi
                ent = jnp.minimum(
                    j * c.pages_per_seq + jnp.minimum(pg_no, c.pages_per_seq - 1),
                    c.n_pages_entries - 1,
                )
                start_page(ref, pf_ref[ent], geo, slot, pi)

        def refill_slots(ref, v0):
            """Chunks [v0, v0 + NS) straight-line, after the compute."""
            with _scope("kv_refill"):
                for t in range(NS):
                    refill_slot(ref, v0 + t)

        def pipelined_opt(n_it):
            """Hoisted straight-line KV refill + 2-acc PV/QK pipeline (stack2 for q<=4)."""
            M = hkv * qg
            use_fp8_p = use_p_fp8

            def _scale_pv(dpv, psc_v):
                return (
                    dpv * psc_v
                    if psc_v.shape[1] == dpv.shape[1]
                    else dpv * psc_v[:, 0:1]
                )

            use_stack2 = M <= 64 and NS % 2 == 0
            if use_stack2:
                # fp8: built in f32 and cast once (the zero halves keep each row's scale)
                q_src = q_lhs if q_f32 is None else q_f32
                zq = jnp.zeros((M, q_src.shape[1]), q_src.dtype)
                q2_blk = jnp.concatenate(
                    [
                        jnp.concatenate([q_src, zq], axis=1),
                        jnp.concatenate([zq, q_src], axis=1),
                    ],
                    axis=0,
                )
                if q_f32 is not None:
                    q2_blk = q2_blk.astype(q_lhs.dtype)

            def qk_exp_opt(i, lsum):
                kk = chunk_k(i % KR_g)
                with _scope("qk"):
                    s_ = jax.lax.dot_general(
                        q_lhs,
                        kk,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if use_fp8_q or q_sc != 1.0:
                        s_ = s_ * q_sc
                with _scope("softmax"):
                    pexp = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                    for lt in range(cpt_g // LANE):
                        lsum = lsum + pexp[:, lt * LANE : (lt + 1) * LANE]
                    if use_fp8_p:
                        pq, psc = _quant_fp8_rows(pexp, nonneg=True)
                        return (pq, psc), lsum
                return pexp.astype(jnp.bfloat16), lsum

            tail = c.attn_tail
            can_w2_h = (not use_stack2) and _can_w2_attn_scratch(c)
            if tail and not ((use_stack2 or can_w2_h) and is_global is True):
                raise NotImplementedError(
                    "attn_tail needs the stack2 or joint-head global-layer loop"
                )

            def live_slot(i):
                # chunks past the request's last read its slot, masked: never a stale slot
                return g_slot(jnp.minimum(i, n_ch - 1))

            def col_mask(s_, i):
                return jnp.where(col[:, :cpt_g] + i * cpt_g < p_lo, s_, NEG)

            def col_mask_slice(s_, i, l0, nl):
                return jnp.where(col[:, l0 : l0 + nl] + i * cpt_g < p_lo, s_, NEG)

            use_fast_global = bool(
                is_global is True
                and c.kv_sal
                and c.sal_kv_split
                and c.attn_exp2
                and cpt_g == 1024
            )
            use_shift_bf16 = bool(
                use_fast_global
                and base_shift_bf16_ok
                and not use_p_fp8
                and w2_rows_all >= 3 * M
            )
            ring_cursor_ok = bool(kr_pow2_g and (KR_g % NS == 0))
            w2_f32_all = S["w2"].bitcast(jnp.float32).reshape(w2_rows_all, He)

            def sal_k_slice(slot, l0, nl):
                w_hd = hd // c.sal_pack
                fp8_k = c.kv_sal_fp8 and c.sal_fp8_dot >= 1
                with _scope("kv_unpack"):
                    parts = []
                    for h in range(hkv):
                        xh = pltpu.bitcast(
                            ring_load(geo, slot, 2 * h * w_hd, w_hd, l0, nl),
                            c.kv_dtype,
                        )
                        parts.append(xh if fp8_k else xh.astype(jnp.bfloat16))
                    return jnp.concatenate(parts, axis=0)

            def psc_w2_put(col_idx, sc_col):
                w2_f32_all[pl.ds(0, M), pl.ds(col_idx * LANE, LANE)] = jnp.broadcast_to(
                    sc_col, (M, LANE)
                )

            def psc_w2_get(col_idx):
                return w2_f32_all[pl.ds(0, M), pl.ds(col_idx * LANE, LANE)]

            def qk_pair(i_a, i_b, ls0, ls1, masked=False, s_base_pair=None):
                slot_a = (
                    s_base_pair
                    if s_base_pair is not None
                    else (live_slot(i_a) if masked else g_slot(i_a))
                )
                slot_b = (
                    (s_base_pair + 1)
                    if s_base_pair is not None
                    else (live_slot(i_b) if masked else g_slot(i_b))
                )
                ka = chunk_k(slot_a)
                kb_ = chunk_k(slot_b)
                k_cat = jnp.concatenate([ka, kb_], axis=0)
                with _scope("qk"):
                    sb = jax.lax.dot_general(
                        q2_blk,
                        k_cat,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    sa, sb_ = sb[:M], sb[M:]
                    if use_fp8_q or q_sc != 1.0:
                        sa, sb_ = sa * q_sc, sb_ * q_sc
                    if masked:
                        sa, sb_ = col_mask(sa, i_a), col_mask(sb_, i_b)
                with _scope("softmax"):
                    pa = jnp.exp2(sa) if c.attn_exp2 else jnp.exp(sa)
                    pb = jnp.exp2(sb_) if c.attn_exp2 else jnp.exp(sb_)
                    if use_fp8_p:
                        pab_q, psc_ab = _quant_fp8_rows(
                            jnp.concatenate([pa, pb], axis=1), nonneg=True
                        )
                        pab_f = pab_q.astype(jnp.float32)
                        pa_f, pb_f = pab_f[:, :cpt_g], pab_f[:, cpt_g:]
                        da = (
                            (pa_f[:, 0:128] + pa_f[:, 128:256])
                            + (pa_f[:, 256:384] + pa_f[:, 384:512])
                        ) + (
                            (pa_f[:, 512:640] + pa_f[:, 640:768])
                            + (pa_f[:, 768:896] + pa_f[:, 896:1024])
                        )
                        db = (
                            (pb_f[:, 0:128] + pb_f[:, 128:256])
                            + (pb_f[:, 256:384] + pb_f[:, 384:512])
                        ) + (
                            (pb_f[:, 512:640] + pb_f[:, 640:768])
                            + (pb_f[:, 768:896] + pb_f[:, 896:1024])
                        )
                        return (
                            pab_q[:, :cpt_g],
                            pab_q[:, cpt_g:],
                            psc_ab,
                            ls0 + da * psc_ab,
                            ls1 + db * psc_ab,
                        )
                    for lt in range(cpt_g // LANE):
                        ls0 = ls0 + pa[:, lt * LANE : (lt + 1) * LANE]
                        ls1 = ls1 + pb[:, lt * LANE : (lt + 1) * LANE]
                return (
                    pa.astype(jnp.bfloat16),
                    pb.astype(jnp.bfloat16),
                    None,
                    ls0,
                    ls1,
                )

            def pv_pair(i_a, i_b, pa_b, pb_b, masked=False, s_base_pair=None):
                slot_a = (
                    s_base_pair
                    if s_base_pair is not None
                    else (live_slot(i_a) if masked else g_slot(i_a))
                )
                slot_b = (
                    (s_base_pair + 1)
                    if s_base_pair is not None
                    else (live_slot(i_b) if masked else g_slot(i_b))
                )
                va = chunk_v(slot_a)
                vb_ = chunk_v(slot_b)
                p_cat = jnp.concatenate([pa_b, pb_b], axis=1)
                v_cat = jnp.concatenate([va, vb_], axis=1)
                with _scope("pv"):
                    return jax.lax.dot_general(
                        p_cat,
                        v_cat,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )

            zl = jnp.zeros((M, LANE), jnp.float32)
            za = jnp.zeros((M, c.attn_width), jnp.float32)

            def wait_range(base, count, masked=False, s_base=None):
                with _scope("kv_wait"):
                    for s_t in range(count):
                        if masked:
                            pl.when(base + s_t < n_ch)(
                                functools.partial(wait_chunk, geo, g_slot(base + s_t))
                            )
                        elif s_base is not None:
                            wait_chunk(geo, s_base + s_t)
                        else:
                            wait_chunk(geo, g_slot(base + s_t))

            if can_w2_h:
                # Joint-head [M, 128] @ [128, 1024] FP8 QK + FP8/BF16 PV backed by idle w2
                # scratch: rows [0:M] cols 0..3 hold (ac0, ac1, ls0, ls1), cols 4..5 hold
                # (neg_sh, sc_ref), col 28 holds broadcast q_sc, and bf16 rows [2*M:4*M]
                # stage the 8-chunk prologue scores during Pass 1 without VRF spills.
                w2_f32 = w2_f32_all
                qsc_in_w2 = bool(
                    use_fast_global and use_fp8_q and not isinstance(q_sc, (int, float))
                )
                if qsc_in_w2:
                    w2_f32[pl.ds(0, M), pl.ds(28 * LANE, LANE)] = jnp.broadcast_to(
                        q_sc, (M, LANE)
                    )

                def pv_joint(i, t, refill=None, masked=False, slot_override=None):
                    slot = (
                        slot_override
                        if slot_override is not None
                        else (live_slot(i) if masked else g_slot(i))
                    )
                    a_idx = t % 2
                    pb = p_get(0, t)
                    vk = chunk_v(slot)
                    if refill is not None:
                        refill()
                    with _scope("pv"):
                        dpv = jax.lax.dot_general(
                            pb,
                            vk,
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                    acc_cur = w2_f32[pl.ds(0, M), pl.ds(a_idx * LANE, LANE)]
                    w2_f32[pl.ds(0, M), pl.ds(a_idx * LANE, LANE)] = acc_cur + dpv

                def qk_joint(i, t, masked=False, slot_override=None):
                    slot = (
                        slot_override
                        if slot_override is not None
                        else (live_slot(i) if masked else g_slot(i))
                    )
                    l_idx = 2 + (t % 2)
                    if use_shift_bf16:
                        # 4x256 sub-tiles keep F32 scores at 32 vregs (zero VRF spills),
                        # apply F32 prologue shift before BF16 cast + unclamped BF16 exp2
                        # (2x EUP), store BF16 P, and accumulate lsum in F32.
                        neg_sh_f = psc_w2_get(4)
                        ls_f = None
                        for sub_h in range(4):
                            l0_s = sub_h * 256
                            k_sub = sal_k_slice(slot, l0_s, 256)
                            with _scope("qk"):
                                s_raw = jax.lax.dot_general(
                                    q_lhs,
                                    k_sub,
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                if qsc_in_w2:
                                    qsc_b = w2_f32[pl.ds(0, M), pl.ds(28 * LANE, LANE)]
                                    s_lo = s_raw[:, :LANE] * qsc_b
                                    s_hi = s_raw[:, LANE:] * qsc_b
                                elif use_fp8_q or q_sc != 1.0:
                                    s_lo = s_raw[:, :LANE] * q_sc
                                    s_hi = s_raw[:, LANE:] * q_sc
                                else:
                                    s_lo, s_hi = s_raw[:, :LANE], s_raw[:, LANE:]
                                if masked:
                                    s_lo = col_mask_slice(s_lo, i, l0_s, LANE)
                                    s_hi = col_mask_slice(s_hi, i, l0_s + LANE, LANE)
                            with _scope("softmax"):
                                e_bf = jnp.concatenate(
                                    [
                                        (s_lo + neg_sh_f).astype(jnp.bfloat16),
                                        (s_hi + neg_sh_f).astype(jnp.bfloat16),
                                    ],
                                    axis=1,
                                )
                                pe_b = jnp.exp2(e_bf)
                                p_put(0, t, pe_b, l0=l0_s)
                                part_f = pe_b[:, :LANE].astype(jnp.float32) + pe_b[
                                    :, LANE:
                                ].astype(jnp.float32)
                                ls_f = part_f if ls_f is None else (ls_f + part_f)
                        ls_cur = w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)]
                        w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)] = ls_cur + ls_f
                        return
                    if use_fast_global:
                        # Small-batch fallback (when ysend cannot fit NS FP8 streams): 4x256
                        # sub-tiles keep f32 scores at 32 vregs (zero spills) with BF16 P.
                        ls_chunk = None
                        for sub_h in range(4):
                            l0_s = sub_h * 256
                            k_sub = sal_k_slice(slot, l0_s, 256)
                            with _scope("qk"):
                                s_raw = jax.lax.dot_general(
                                    q_lhs,
                                    k_sub,
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                if qsc_in_w2:
                                    qsc_b = w2_f32[pl.ds(0, M), pl.ds(28 * LANE, LANE)]
                                    s_lo = s_raw[:, :LANE] * qsc_b
                                    s_hi = s_raw[:, LANE:] * qsc_b
                                elif use_fp8_q or q_sc != 1.0:
                                    s_lo = s_raw[:, :LANE] * q_sc
                                    s_hi = s_raw[:, LANE:] * q_sc
                                else:
                                    s_lo, s_hi = s_raw[:, :LANE], s_raw[:, LANE:]
                                if masked:
                                    s_lo = col_mask_slice(s_lo, i, l0_s, LANE)
                                    s_hi = col_mask_slice(s_hi, i, l0_s + LANE, LANE)
                            with _scope("softmax"):
                                pe_lo = jnp.exp2(s_lo)
                                pe_hi = jnp.exp2(s_hi)
                                ls_sub = pe_lo + pe_hi
                                pb_sub = jnp.concatenate(
                                    [
                                        pe_lo.astype(jnp.bfloat16),
                                        pe_hi.astype(jnp.bfloat16),
                                    ],
                                    axis=1,
                                )
                            p_put(0, t, pb_sub, l0=l0_s)
                            ls_chunk = (
                                ls_sub if ls_chunk is None else (ls_chunk + ls_sub)
                            )
                        ls_cur = w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)]
                        w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)] = (
                            ls_cur + ls_chunk
                        )
                        return
                    kk = chunk_k(slot)
                    with _scope("qk"):
                        s_ = jax.lax.dot_general(
                            q_lhs,
                            kk,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        if use_fp8_q or q_sc != 1.0:
                            s_ = s_ * q_sc
                        if masked:
                            s_ = col_mask(s_, i)
                    with _scope("softmax"):
                        pe = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                        pb = pe.astype(jnp.bfloat16)
                        parts = [
                            pe[:, lt * LANE : (lt + 1) * LANE]
                            for lt in range(cpt_g // LANE)
                        ]
                        while len(parts) > 1:
                            parts = [
                                parts[j_p] + parts[j_p + 1]
                                for j_p in range(0, len(parts), 2)
                            ]
                        ls_chunk = parts[0]
                    p_put(0, t, pb)
                    ls_cur = w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)]
                    w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)] = ls_cur + ls_chunk

                zm = jnp.zeros((M, LANE), jnp.float32)
                for b_i in range(4):
                    w2_f32[pl.ds(0, M), pl.ds(b_i * LANE, LANE)] = zm

                # When n_it >= 2, n_ch >= NS + 1, so every token in prologue chunks
                # [0, NS) lies strictly before p_lo: skip col_mask to avoid spilling
                # mask vectors across the prologue.
                if use_shift_bf16:

                    def _run_pro_j_shift(masked_pro: bool):
                        # Stage 8 prologue chunks in F32 inside w2_f32_all[M : 3*M]
                        # (4x256 sub-tiles keep VRF at 32 vregs) so shifting happens in F32
                        # before casting to BF16 for unclamped 2x-EUP BF16 exp2 + BF16 P.
                        wait_range(
                            0,
                            NS,
                            masked=masked_pro,
                            s_base=(0 if (ring_cursor_ok and not masked_pro) else None),
                        )
                        m_all = None
                        for t in range(NS):
                            slot_p = (
                                t
                                if (ring_cursor_ok and not masked_pro)
                                else (live_slot(t) if masked_pro else g_slot(t))
                            )
                            r_f32 = (1 + (t // 4)) * M
                            c_base = (t % 4) * cpt_g
                            for sub_h in range(4):
                                l0_s = sub_h * 256
                                k_sub = sal_k_slice(slot_p, l0_s, 256)
                                with _scope("qk"):
                                    s_raw = jax.lax.dot_general(
                                        q_lhs,
                                        k_sub,
                                        (((1,), (0,)), ((), ())),
                                        preferred_element_type=jnp.float32,
                                    )
                                    if use_fp8_q or q_sc != 1.0:
                                        s_raw = s_raw * q_sc
                                    if masked_pro:
                                        s_raw = col_mask_slice(s_raw, t, l0_s, 256)
                                w2_f32_all[
                                    pl.ds(r_f32, M), pl.ds(c_base + l0_s, 256)
                                ] = s_raw
                                mp = jnp.maximum(s_raw[:, :LANE], s_raw[:, LANE:])
                                m_all = mp if m_all is None else jnp.maximum(m_all, mp)
                        m_pro = jnp.max(m_all, axis=1, keepdims=True)
                        neg_sh, sc_ref = _prologue_bf16_scale(m_pro)
                        psc_w2_put(4, neg_sh)
                        psc_w2_put(5, sc_ref)
                        neg_sh_f = jnp.broadcast_to(neg_sh, (M, LANE))
                        for t in range(NS):
                            r_f32 = (1 + (t // 4)) * M
                            c_base = (t % 4) * cpt_g
                            l_idx = 2 + (t % 2)
                            ls_f = None
                            for sub_h in range(4):
                                l0_s = sub_h * 256
                                s_sub = w2_f32_all[
                                    pl.ds(r_f32, M), pl.ds(c_base + l0_s, 256)
                                ]
                                e_bf = jnp.concatenate(
                                    [
                                        (s_sub[:, :LANE] + neg_sh_f).astype(
                                            jnp.bfloat16
                                        ),
                                        (s_sub[:, LANE:] + neg_sh_f).astype(
                                            jnp.bfloat16
                                        ),
                                    ],
                                    axis=1,
                                )
                                pe_b = jnp.exp2(e_bf)
                                p_put(0, t, pe_b, l0=l0_s)
                                part_f = pe_b[:, :LANE].astype(jnp.float32) + pe_b[
                                    :, LANE:
                                ].astype(jnp.float32)
                                ls_f = part_f if ls_f is None else (ls_f + part_f)
                            ls_cur = w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)]
                            w2_f32[pl.ds(0, M), pl.ds(l_idx * LANE, LANE)] = (
                                ls_cur + ls_f
                            )

                    if tail:
                        jax.lax.cond(
                            n_it >= 2,
                            lambda: _run_pro_j_shift(False),
                            lambda: _run_pro_j_shift(True),
                        )
                    else:
                        _run_pro_j_shift(False)
                elif tail:

                    def _pro_j_clean():
                        wait_range(
                            0, NS, masked=False, s_base=0 if ring_cursor_ok else None
                        )
                        for t in range(NS):
                            qk_joint(
                                t,
                                t,
                                masked=False,
                                slot_override=t if ring_cursor_ok else None,
                            )

                    def _pro_j_masked():
                        wait_range(0, NS, masked=True)
                        for t in range(NS):
                            qk_joint(t, t, masked=True)

                    jax.lax.cond(n_it >= 2, _pro_j_clean, _pro_j_masked)
                else:
                    wait_range(
                        0, NS, masked=False, s_base=0 if ring_cursor_ok else None
                    )
                    for t in range(NS):
                        qk_joint(
                            t,
                            t,
                            masked=False,
                            slot_override=t if ring_cursor_ok else None,
                        )

                def step_j(k, dummy, ref=None, masked=False):
                    i0 = NS * k
                    use_cur = ring_cursor_ok and not masked
                    s_cur = jnp.bitwise_and(i0, kr_mask_g) if use_cur else None
                    s_nxt = jnp.bitwise_and(i0 + NS, kr_mask_g) if use_cur else None
                    wait_range(i0 + NS, NS, masked=masked, s_base=s_nxt)
                    if ref is not None:
                        hns = NS // 2
                        for h in range(2):
                            t0 = h * hns
                            for t in range(t0, t0 + hns):

                                def _refill_half(t0_=t0):
                                    with _scope("kv_refill_inline"):
                                        for s_t in range(hns):
                                            refill_slot(
                                                ref,
                                                i0 + KR_g + t0_ + s_t,
                                                slot_override=(
                                                    (s_cur + t0_ + s_t)
                                                    if use_cur
                                                    else None
                                                ),
                                            )

                                pv_joint(
                                    i0 + t,
                                    t,
                                    refill=_refill_half if t == t0 + hns - 1 else None,
                                    slot_override=(s_cur + t) if use_cur else None,
                                )
                                qk_joint(
                                    i0 + NS + t,
                                    t,
                                    masked=masked,
                                    slot_override=(s_nxt + t) if use_cur else None,
                                )
                        return dummy
                    # Non-hoisted: single uninterrupted 8-chunk interleaved PV -> QK
                    # loop (avoids 16x IMEM overlay bloat on 32k) followed by one
                    # refill_global (KR_g = 32 hides 3 full iterations of HBM latency).
                    for t in range(NS):
                        pv_joint(
                            i0 + t,
                            t,
                            slot_override=(s_cur + t) if use_cur else None,
                        )
                        qk_joint(
                            i0 + NS + t,
                            t,
                            masked=masked,
                            slot_override=(s_nxt + t) if use_cur else None,
                        )
                    refill_global(i0 + KR_g, aligned_ns=ring_cursor_ok)
                    return dummy

                def n_steps_j():
                    return jnp.maximum(n_it - 2, 0) if tail else n_it - 1

                k_full = jnp.clip((n_ch - KR_g) // NS, 0, n_steps_j())
                if isinstance(l, int):
                    jax.lax.fori_loop(
                        0,
                        k_full,
                        functools.partial(step_j, ref=KV[l]),
                        jnp.int32(0),
                    )
                elif hoist_kv:
                    _, k_full = hoisted(step_j, k_full, jnp.int32(0))
                else:
                    k_full = 0
                jax.lax.fori_loop(k_full, n_steps_j(), step_j, jnp.int32(0))
                if tail:

                    @pl.when(n_it >= 2)
                    def _():
                        step_j(n_it - 2, jnp.int32(0), masked=True)

                i0 = NS * (n_it - 1)
                for t in range(NS):
                    pv_joint(i0 + t, t, masked=tail)
                refill_global(i0 + KR_g, aligned_ns=ring_cursor_ok)
                acc_out = (
                    w2_f32[pl.ds(0, M), pl.ds(0, LANE)]
                    + w2_f32[pl.ds(0, M), pl.ds(LANE, LANE)]
                )
                ls_out = (
                    w2_f32[pl.ds(0, M), pl.ds(2 * LANE, LANE)]
                    + w2_f32[pl.ds(0, M), pl.ds(3 * LANE, LANE)]
                )
                if use_shift_bf16:
                    sc_ref = psc_w2_get(5)
                    acc_out = acc_out * sc_ref
                    ls_out = ls_out * sc_ref
                return (init[0], ls_out, acc_out), init
            if not use_stack2:
                wait_range(0, NS, masked=tail)
            if not use_stack2 and c.attn_carry:
                n_acc = 1 if c.attn_carry == 1 else 2

                def qk_tree(i):
                    kk = chunk_k(i % KR_g)
                    with _scope("qk"):
                        s_ = jax.lax.dot_general(
                            q_lhs,
                            kk,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        if use_fp8_q or q_sc != 1.0:
                            s_ = s_ * q_sc
                    with _scope("softmax"):
                        if c.attn_carry == 3:
                            pb = jnp.exp2(s_.astype(jnp.bfloat16))
                            parts = [
                                pb[:, lt * LANE : (lt + 1) * LANE]
                                for lt in range(cpt_g // LANE)
                            ]
                            while len(parts) > 1:
                                parts = [
                                    parts[j] + parts[j + 1]
                                    for j in range(0, len(parts), 2)
                                ]
                            return pb, parts[0].astype(jnp.float32)
                        pexp = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                        parts = [
                            pexp[:, lt * LANE : (lt + 1) * LANE]
                            for lt in range(cpt_g // LANE)
                        ]
                        while len(parts) > 1:
                            parts = [
                                parts[j] + parts[j + 1] for j in range(0, len(parts), 2)
                            ]
                        if use_fp8_p:
                            pf, psc = _quant_fp8_rows(pexp, nonneg=True)
                            return (pf, psc), parts[0]
                    return pexp.astype(jnp.bfloat16), parts[0]

                pair = c.attn_carry == 4
                if pair:
                    zq_p = jnp.zeros((M, q_lhs.shape[1]), q_lhs.dtype)
                    q_blk_p = jnp.concatenate(
                        [
                            jnp.concatenate([q_lhs, zq_p], axis=1),
                            jnp.concatenate([zq_p, q_lhs], axis=1),
                        ],
                        axis=0,
                    )

                def lane_tree(x):
                    parts = [
                        x[:, lt * LANE : (lt + 1) * LANE] for lt in range(cpt_g // LANE)
                    ]
                    while len(parts) > 1:
                        parts = [
                            parts[j] + parts[j + 1] for j in range(0, len(parts), 2)
                        ]
                    return parts[0]

                def qk_all(i_start, par):
                    d = zl
                    if not pair:
                        for t in range(NS):
                            pb, dd = qk_tree(i_start + t)
                            if use_fp8_p:
                                p_put(par, t, pb[0])
                                psc_put(par, t, pb[1])
                            else:
                                p_put(par, t, pb)
                            d = d + dd
                        return d
                    for u in range(NS // 2):
                        ka = chunk_k((i_start + 2 * u) % KR_g)
                        kb2 = chunk_k((i_start + 2 * u + 1) % KR_g)
                        with _scope("qk"):
                            s2 = jax.lax.dot_general(
                                q_blk_p,
                                jnp.concatenate([ka, kb2], axis=0),
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                        for h, s_ in enumerate((s2[:M], s2[M:])):
                            if use_fp8_q or q_sc != 1.0:
                                s_ = s_ * q_sc
                            with _scope("softmax"):
                                pe = jnp.exp2(s_) if c.attn_exp2 else jnp.exp(s_)
                                d = d + lane_tree(pe)
                                if use_fp8_p:
                                    pf, psc = _quant_fp8_rows(pe, nonneg=True)
                                    p_put(par, 2 * u + h, pf)
                                    psc_put(par, 2 * u + h, psc)
                                else:
                                    p_put(par, 2 * u + h, pe.astype(jnp.bfloat16))
                    return d

                ls = qk_all(0, 0)

                def pv_all(i0, par, accs):
                    accs = list(accs)
                    if pair:
                        for u in range(NS // 2):
                            va = chunk_v((i0 + 2 * u) % KR_g)
                            vb2 = chunk_v((i0 + 2 * u + 1) % KR_g)
                            pst = jnp.concatenate(
                                [p_get(par, 2 * u), p_get(par, 2 * u + 1)],
                                axis=0,
                            )
                            with _scope("pv"):
                                o2 = jax.lax.dot_general(
                                    pst,
                                    jnp.concatenate([va, vb2], axis=0),
                                    (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                            W = c.attn_width
                            if use_fp8_p:
                                part_pv = _scale_pv(
                                    o2[:M, :W], psc_get(par, 2 * u)
                                ) + _scale_pv(
                                    o2[M:, W : 2 * W], psc_get(par, 2 * u + 1)
                                )
                            else:
                                part_pv = o2[:M, :W] + o2[M:, W : 2 * W]
                            accs[u % n_acc] = accs[u % n_acc] + part_pv
                        return accs
                    for t in range(NS):
                        pv_t = pv_chunk(i0 + t, p_get(par, t))
                        if use_fp8_p:
                            pv_t = _scale_pv(pv_t, psc_get(par, t))
                        accs[t % n_acc] = accs[t % n_acc] + pv_t
                    return accs

                def step_c(k, carry, ref=None):
                    ls, accs = carry
                    i0 = NS * k
                    par, npar = k % 2, (k + 1) % 2
                    with _scope("kv_wait"):
                        for t in range(NS):
                            wait_chunk(geo, (i0 + NS + t) % KR_g)
                    accs = pv_all(i0, par, accs)
                    ls = ls + qk_all(i0 + NS, npar)
                    if ref is not None:
                        refill_slots(ref, i0 + KR_g)
                    else:
                        refill_global(i0 + KR_g)
                    return ls, accs

                k_full = jnp.clip((n_ch - KR_g) // NS, 0, n_it - 1)
                init_c = (ls, [za] * n_acc)
                if isinstance(l, int):
                    carry_c = jax.lax.fori_loop(
                        0, k_full, functools.partial(step_c, ref=KV[l]), init_c
                    )
                elif hoist_kv:
                    carry_c, k_full = hoisted(step_c, k_full, init_c)
                else:
                    carry_c, k_full = init_c, 0
                ls, accs = jax.lax.fori_loop(k_full, n_it - 1, step_c, carry_c)
                accs = pv_all(NS * (n_it - 1), (n_it - 1) % 2, accs)
                refill_global(NS * (n_it - 1) + KR_g)
                return (init[0], ls, sum(accs[1:], accs[0])), init
            if not use_stack2:
                lsums = []
                for t in range(NS):
                    pb, ls_ = qk_exp_opt(t, zl)
                    if use_fp8_p:
                        p_put(0, t, pb[0])
                        psc_put(0, t, pb[1])
                    else:
                        p_put(0, t, pb)
                    lsums.append(ls_)

                use_acc2 = R > 64

                def step_ns(k, carry, ref=None):
                    lsums, accs = carry
                    i0 = NS * k
                    par, npar = k % 2, (k + 1) % 2
                    with _scope("kv_wait"):
                        for t in range(NS):
                            wait_chunk(geo, (i0 + NS + t) % KR_g)
                    pbs = [p_get(par, t) for t in range(NS)]
                    if use_acc2:
                        ac0, ac1 = accs
                        for t, pb in enumerate(pbs):
                            dpv = pv_chunk(i0 + t, pb)
                            if use_fp8_p:
                                dpv = _scale_pv(dpv, psc_get(par, t))
                            if t % 2 == 0:
                                ac0 = ac0 + dpv
                            else:
                                ac1 = ac1 + dpv
                        accs = [ac0, ac1]
                    else:
                        new_accs = []
                        for t, (a, pb) in enumerate(zip(accs, pbs)):
                            dpv = pv_chunk(i0 + t, pb)
                            if use_fp8_p:
                                dpv = _scale_pv(dpv, psc_get(par, t))
                            new_accs.append(a + dpv)
                        accs = new_accs
                    nxt = [qk_exp_opt(i0 + NS + t, lsums[t]) for t in range(NS)]
                    for t in range(NS):
                        if use_fp8_p:
                            p_put(npar, t, nxt[t][0][0])
                            psc_put(npar, t, nxt[t][0][1])
                        else:
                            p_put(npar, t, nxt[t][0])
                    if ref is not None:
                        refill_slots(ref, i0 + KR_g)
                    else:
                        refill_global(i0 + KR_g)
                    return [x[1] for x in nxt], accs

                k_full = jnp.clip((n_ch - KR_g) // NS, 0, n_it - 1)
                init_ns = (lsums, [za, za] if use_acc2 else [za] * NS)
                hoist_ns = hoist_kv
                if isinstance(l, int):
                    carry_ns = jax.lax.fori_loop(
                        0,
                        k_full,
                        functools.partial(step_ns, ref=KV[l]),
                        init_ns,
                    )
                elif hoist_ns:
                    carry_ns, k_full = hoisted(step_ns, k_full, init_ns)
                else:
                    carry_ns = init_ns
                    k_full = 0
                lsums, accs = jax.lax.fori_loop(k_full, n_it - 1, step_ns, carry_ns)
                i0 = NS * (n_it - 1)
                last_par = (n_it - 1) % 2
                if use_acc2:
                    ac0, ac1 = accs
                    for t in range(NS):
                        dpv = pv_chunk(i0 + t, p_get(last_par, t))
                        if use_fp8_p:
                            dpv = _scale_pv(dpv, psc_get(last_par, t))
                        if t % 2 == 0:
                            ac0 = ac0 + dpv
                        else:
                            ac1 = ac1 + dpv
                    accs = [ac0, ac1]
                else:
                    new_accs = []
                    for t, a in enumerate(accs):
                        dpv = pv_chunk(i0 + t, p_get(last_par, t))
                        if use_fp8_p:
                            dpv = _scale_pv(dpv, psc_get(last_par, t))
                        new_accs.append(a + dpv)
                    accs = new_accs
                refill_global(i0 + KR_g)
                return (
                    init[0],
                    sum(lsums[1:], lsums[0]),
                    sum(accs[1:], accs[0]),
                ), init

            # pair index whose QK issues pair u's refill (when hoisted): one pair later
            # (the last keeps its own); at its own pair the DMA chain fences the next
            # pair's loads, starving the MXU.
            refill_at = [min(u + 1, NS // 2 - 1) for u in range(NS // 2)]

            def pv_u(i0, par, u, ac0, ac1, masked=False, s_base=None):
                s_pair = (s_base + 2 * u) if s_base is not None else None
                dpv = pv_pair(
                    i0 + 2 * u,
                    i0 + 2 * u + 1,
                    p_get(par, 2 * u),
                    p_get(par, 2 * u + 1),
                    masked,
                    s_base_pair=s_pair,
                )
                if use_fp8_p:
                    dpv = _scale_pv(dpv, psc_get(par, 2 * u))
                if u % 2 == 0:
                    return ac0 + dpv, ac1
                return ac0, ac1 + dpv

            def qk_u(i0, par, u, ls0, ls1, refill=None, masked=False, s_base=None):
                i_a, i_b = i0 + 2 * u, i0 + 2 * u + 1
                s_pair = (s_base + 2 * u) if s_base is not None else None
                if use_shift_bf16:
                    slot_a = (
                        s_pair
                        if s_pair is not None
                        else (live_slot(i_a) if masked else g_slot(i_a))
                    )
                    slot_b = (
                        (s_pair + 1)
                        if s_pair is not None
                        else (live_slot(i_b) if masked else g_slot(i_b))
                    )
                    neg_sh_f = psc_w2_get(4)
                    # 2x512 sub-tiles halve [128, 1024] F32 score live state (128 -> 64 vregs)
                    # and apply F32 shift before BF16 cast + unclamped BF16 exp2 + BF16 P.
                    for sub_h in range(2):
                        l0_s = sub_h * 512
                        k_cat = jnp.concatenate(
                            [
                                sal_k_slice(slot_a, l0_s, 512),
                                sal_k_slice(slot_b, l0_s, 512),
                            ],
                            axis=0,
                        )
                        if sub_h == 1 and refill is not None:
                            refill()
                        with _scope("qk"):
                            sb = jax.lax.dot_general(
                                q2_blk,
                                k_cat,
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            sa, sb_ = sb[:M], sb[M:]
                            if use_fp8_q or q_sc != 1.0:
                                sa, sb_ = sa * q_sc, sb_ * q_sc
                            if masked:
                                sa = col_mask_slice(sa, i_a, l0_s, 512)
                                sb_ = col_mask_slice(sb_, i_b, l0_s, 512)
                        with _scope("softmax"):
                            ea_bf = jnp.concatenate(
                                [
                                    (
                                        sa[:, c_i * LANE : (c_i + 1) * LANE] + neg_sh_f
                                    ).astype(jnp.bfloat16)
                                    for c_i in range(4)
                                ],
                                axis=1,
                            )
                            eb_bf = jnp.concatenate(
                                [
                                    (
                                        sb_[:, c_i * LANE : (c_i + 1) * LANE] + neg_sh_f
                                    ).astype(jnp.bfloat16)
                                    for c_i in range(4)
                                ],
                                axis=1,
                            )
                            pa_b = jnp.exp2(ea_bf)
                            pb_b = jnp.exp2(eb_bf)
                            p_put(par, 2 * u, pa_b, l0=l0_s)
                            p_put(par, 2 * u + 1, pb_b, l0=l0_s)
                            ls0 = ls0 + _lane_sum_tree(pa_b.astype(jnp.float32))
                            ls1 = ls1 + _lane_sum_tree(pb_b.astype(jnp.float32))
                    return ls0, ls1
                pa, pb, psc_ab, ls0, ls1 = qk_pair(
                    i_a,
                    i_b,
                    ls0,
                    ls1,
                    masked=masked,
                    s_base_pair=s_pair,
                )
                if refill is not None:
                    # DMA starts order against vector loads and stores only: after the K
                    # loads, before the P stores, the issue overlaps the pops and exp2.
                    refill()
                p_put(par, 2 * u, pa)
                p_put(par, 2 * u + 1, pb)
                if use_fp8_p:
                    psc_put(par, 2 * u, psc_ab)
                return ls0, ls1

            # When n_it >= 2, n_ch >= NS + 1, so prologue chunks [0, NS) are 100% live:
            # skip col_mask to avoid spilling mask vectors across the prologue.
            if use_shift_bf16:

                def _run_pro_s_shift(masked_pro: bool):
                    wait_range(
                        0,
                        NS,
                        masked=masked_pro,
                        s_base=(0 if (ring_cursor_ok and not masked_pro) else None),
                    )
                    m_all = None
                    for u in range(NS // 2):
                        i_a, i_b = 2 * u, 2 * u + 1
                        slot_a = (
                            i_a
                            if (ring_cursor_ok and not masked_pro)
                            else (live_slot(i_a) if masked_pro else g_slot(i_a))
                        )
                        slot_b = (
                            i_b
                            if (ring_cursor_ok and not masked_pro)
                            else (live_slot(i_b) if masked_pro else g_slot(i_b))
                        )
                        r_f32 = (1 + (u // 2)) * M
                        c_f32 = (u % 2) * (2 * cpt_g)
                        for sub_h in range(2):
                            l0_s = sub_h * 512
                            k_cat = jnp.concatenate(
                                [
                                    sal_k_slice(slot_a, l0_s, 512),
                                    sal_k_slice(slot_b, l0_s, 512),
                                ],
                                axis=0,
                            )
                            with _scope("qk"):
                                sb = jax.lax.dot_general(
                                    q2_blk,
                                    k_cat,
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                sa, sb_ = sb[:M], sb[M:]
                                if use_fp8_q or q_sc != 1.0:
                                    sa, sb_ = sa * q_sc, sb_ * q_sc
                                if masked_pro:
                                    sa = col_mask_slice(sa, i_a, l0_s, 512)
                                    sb_ = col_mask_slice(sb_, i_b, l0_s, 512)
                            w2_f32_all[pl.ds(r_f32, M), pl.ds(c_f32 + l0_s, 512)] = sa
                            w2_f32_all[
                                pl.ds(r_f32, M), pl.ds(c_f32 + cpt_g + l0_s, 512)
                            ] = sb_
                            mp = jnp.maximum(_lane_max_tree(sa), _lane_max_tree(sb_))
                            m_all = mp if m_all is None else jnp.maximum(m_all, mp)
                    m_pro = jnp.max(m_all, axis=1, keepdims=True)
                    neg_sh, sc_ref = _prologue_bf16_scale(m_pro)
                    psc_w2_put(4, neg_sh)
                    psc_w2_put(5, sc_ref)
                    neg_sh_f = jnp.broadcast_to(neg_sh, (M, LANE))
                    l0_c, l1_c = zl, zl
                    for u in range(NS // 2):
                        r_f32 = (1 + (u // 2)) * M
                        c_f32 = (u % 2) * (2 * cpt_g)
                        for sub_h in range(2):
                            l0_s = sub_h * 512
                            sa = w2_f32_all[pl.ds(r_f32, M), pl.ds(c_f32 + l0_s, 512)]
                            sb_ = w2_f32_all[
                                pl.ds(r_f32, M), pl.ds(c_f32 + cpt_g + l0_s, 512)
                            ]
                            ea_bf = jnp.concatenate(
                                [
                                    (
                                        sa[:, c_i * LANE : (c_i + 1) * LANE] + neg_sh_f
                                    ).astype(jnp.bfloat16)
                                    for c_i in range(4)
                                ],
                                axis=1,
                            )
                            eb_bf = jnp.concatenate(
                                [
                                    (
                                        sb_[:, c_i * LANE : (c_i + 1) * LANE] + neg_sh_f
                                    ).astype(jnp.bfloat16)
                                    for c_i in range(4)
                                ],
                                axis=1,
                            )
                            pa_b = jnp.exp2(ea_bf)
                            pb_b = jnp.exp2(eb_bf)
                            p_put(0, 2 * u, pa_b, l0=l0_s)
                            p_put(0, 2 * u + 1, pb_b, l0=l0_s)
                            l0_c = l0_c + _lane_sum_tree(pa_b.astype(jnp.float32))
                            l1_c = l1_c + _lane_sum_tree(pb_b.astype(jnp.float32))
                    return l0_c, l1_c

                if tail:
                    ls0, ls1 = jax.lax.cond(
                        n_it >= 2,
                        lambda: _run_pro_s_shift(False),
                        lambda: _run_pro_s_shift(True),
                    )
                else:
                    ls0, ls1 = _run_pro_s_shift(False)
            elif tail:

                def _pro_s_clean():
                    wait_range(
                        0, NS, masked=False, s_base=0 if ring_cursor_ok else None
                    )
                    l0, l1 = zl, zl
                    for u in range(NS // 2):
                        l0, l1 = qk_u(
                            0,
                            0,
                            u,
                            l0,
                            l1,
                            masked=False,
                            s_base=0 if ring_cursor_ok else None,
                        )
                    return l0, l1

                def _pro_s_masked():
                    wait_range(0, NS, masked=True)
                    l0, l1 = zl, zl
                    for u in range(NS // 2):
                        l0, l1 = qk_u(0, 0, u, l0, l1, masked=True)
                    return l0, l1

                ls0, ls1 = jax.lax.cond(n_it >= 2, _pro_s_clean, _pro_s_masked)
            else:
                wait_range(0, NS, masked=False, s_base=0 if ring_cursor_ok else None)
                ls0, ls1 = zl, zl
                for u in range(NS // 2):
                    ls0, ls1 = qk_u(
                        0,
                        0,
                        u,
                        ls0,
                        ls1,
                        masked=False,
                        s_base=0 if ring_cursor_ok else None,
                    )

            unclamped_hoist = bool(
                ring_cursor_ok and c.n_pages_entries >= c.n_req * c.pages_per_seq
            )

            def step_body_hoist_fast(k, carry5, ref):
                """Hoisted clean step with ring cursor + unclamped page-table pointer."""
                ls0, ls1, ac0, ac1, ent_ptr = carry5
                i0 = NS * k
                s_cur = jnp.bitwise_and(i0, kr_mask_g)
                s_nxt = jnp.bitwise_and(i0 + NS, kr_mask_g)
                wait_range(i0 + NS, NS, masked=False, s_base=s_nxt)

                def refill_pair_fast(u):
                    srcs = [w for w in range(NS // 2) if refill_at[w] == u]
                    if not srcs:
                        return None

                    def issue():
                        with _scope("kv_refill_inline"):
                            for w in srcs:
                                for t in range(2):
                                    ch_off = 2 * w + t
                                    slot_r = s_cur + ch_off
                                    for pi in range(geo.cp):
                                        start_page(
                                            ref,
                                            pf_ref[ent_ptr + (ch_off * geo.cp + pi)],
                                            geo,
                                            slot_r,
                                            pi,
                                        )

                    return issue

                for u in range(NS // 2):
                    ac0, ac1 = pv_u(i0, 0, u, ac0, ac1, s_base=s_cur)
                    ls0, ls1 = qk_u(
                        i0 + NS,
                        0,
                        u,
                        ls0,
                        ls1,
                        refill_pair_fast(u),
                        masked=False,
                        s_base=s_nxt,
                    )
                return ls0, ls1, ac0, ac1, ent_ptr + (NS * geo.cp)

            def step_body(k, carry, ref=None, masked=False):
                ls0, ls1, ac0, ac1 = carry
                i0 = NS * k
                # one P buffer: pair u's P is read by its PV before its QK overwrites it, so
                # QK(u)'s exp tail overlaps PV(u + 1)
                par = npar = 0
                use_cur = ring_cursor_ok and not masked
                s_cur = jnp.bitwise_and(i0, kr_mask_g) if use_cur else None
                s_nxt = jnp.bitwise_and(i0 + NS, kr_mask_g) if use_cur else None
                if ref is not None:
                    wait_range(i0 + NS, NS, masked=masked, s_base=s_nxt)

                    def refill_pair(u):
                        srcs = [w for w in range(NS // 2) if refill_at[w] == u]
                        if not srcs:
                            return None

                        def issue():
                            with _scope("kv_refill_inline"):
                                for w in srcs:
                                    for t in range(2):
                                        ch_off = 2 * w + t
                                        refill_slot(
                                            ref,
                                            i0 + KR_g + ch_off,
                                            slot_override=(
                                                (s_cur + ch_off) if use_cur else None
                                            ),
                                        )

                        return issue

                    for u in range(NS // 2):
                        ac0, ac1 = pv_u(i0, par, u, ac0, ac1, s_base=s_cur)
                        ls0, ls1 = qk_u(
                            i0 + NS,
                            npar,
                            u,
                            ls0,
                            ls1,
                            refill_pair(u),
                            masked=masked,
                            s_base=s_nxt,
                        )
                    return ls0, ls1, ac0, ac1
                wait_range(i0 + NS, NS, masked=masked, s_base=s_nxt)
                for u in range(NS // 2):
                    ac0, ac1 = pv_u(i0, par, u, ac0, ac1, s_base=s_cur)
                    ls0, ls1 = qk_u(
                        i0 + NS, npar, u, ls0, ls1, masked=masked, s_base=s_nxt
                    )
                refill_global(i0 + KR_g, aligned_ns=ring_cursor_ok)
                return ls0, ls1, ac0, ac1

            # tail: the last step scores the request's last chunks, masked, in this loop
            def n_steps():
                return jnp.maximum(n_it - 2, 0) if tail else n_it - 1

            raw_rem_ch = (
                (n_ch - KR_g)
                if (not unclamped_hoist or c.pages_per_seq % geo.cp == 0)
                else (n_ch - 1 - KR_g)
            )
            k_full = jnp.clip(raw_rem_ch // NS, 0, n_steps())
            init4 = (ls0, ls1, za, za)
            if isinstance(l, int):
                if unclamped_hoist:
                    ent0 = j * c.pages_per_seq + (first_ch + KR_g) * geo.cp
                    c5 = jax.lax.fori_loop(
                        0,
                        k_full,
                        functools.partial(step_body_hoist_fast, ref=KV[l]),
                        (*init4, ent0),
                    )
                    carry4 = c5[:4]
                else:
                    carry4 = jax.lax.fori_loop(
                        0, k_full, functools.partial(step_body, ref=KV[l]), init4
                    )
            elif hoist_kv or (tail and c.kv_ring_depth > 0):
                # inline refill needs the layer's pool without a branch: a loop per layer
                if unclamped_hoist:
                    ent0 = j * c.pages_per_seq + (first_ch + KR_g) * geo.cp
                    c5, k_full = hoisted(step_body_hoist_fast, k_full, (*init4, ent0))
                    carry4 = c5[:4]
                else:
                    carry4, k_full = hoisted(step_body, k_full, init4)
            else:
                carry4, k_full = init4, 0
            carry4 = jax.lax.fori_loop(k_full, n_steps(), step_body, carry4)
            if tail:
                carry4 = jax.lax.cond(
                    n_it >= 2,
                    lambda: step_body(n_it - 2, carry4, masked=True),
                    lambda: carry4,
                )
            ls0, ls1, ac0, ac1 = carry4
            i0 = NS * (n_it - 1)
            for u in range(NS // 2):
                ac0, ac1 = pv_u(i0, 0, u, ac0, ac1, masked=tail)
            refill_global(i0 + KR_g, aligned_ns=ring_cursor_ok)
            ls_tot4 = ls0 + ls1
            ac_tot4 = ac0 + ac1
            if use_shift_bf16:
                sc_ref4 = psc_w2_get(5)
                ls_tot4 = ls_tot4 * sc_ref4
                ac_tot4 = ac_tot4 * sc_ref4
            return (init[0], ls_tot4, ac_tot4), init

        def pipelined(n_it):
            """Clean chunks [0, NS * n_it), n_it >= 1."""
            zl = jnp.zeros((hkv * qg, LANE), jnp.float32)
            for t in range(NS):
                wait_chunk(geo, t % KR_g)
            lsums = []
            for t in range(NS):
                pb, ls_ = qk_exp(t, zl)
                p_put(0, t, pb)
                lsums.append(ls_)

            def it(k, carry):
                lsums, accs = carry
                i0 = NS * k
                with _scope("kv_wait"):
                    for t in range(NS):
                        wait_chunk(geo, (i0 + NS + t) % KR_g)
                pbs = [p_get(k % 2, t) for t in range(NS)]
                accs = [
                    a + pv_chunk(i0 + t, pb) for t, (a, pb) in enumerate(zip(accs, pbs))
                ]
                nxt = [qk_exp(i0 + NS + t, lsums[t]) for t in range(NS)]
                for t in range(NS):
                    p_put((k + 1) % 2, t, nxt[t][0])
                refill_global(i0 + KR_g)
                return [x[1] for x in nxt], accs

            za = jnp.zeros((hkv * qg, c.attn_width), jnp.float32)
            lsums, accs = jax.lax.fori_loop(0, n_it - 1, it, (lsums, [za] * NS))
            i0 = NS * (n_it - 1)
            accs = [
                a + pv_chunk(i0 + t, p_get((n_it - 1) % 2, t))
                for t, a in enumerate(accs)
            ]
            refill_global(i0 + KR_g)
            return (
                init[0],
                sum(lsums[1:], lsums[0]),
                sum(accs[1:], accs[0]),
            ), init

    with _scope("chunk_loop"):
        if isinstance(n_clean, int):
            (m_a, l_a, acc_a), (m_b, l_b, acc_b) = jax.lax.fori_loop(
                0, (n_ch + 1) // 2, body, (init, init)
            )
        else:
            if (
                c.attn_pipe
                and c.attn_opt in (3, 4, 5)
                and c.kv_sal
                and (
                    c.row_tile > 0
                    or hkv * qg <= 64
                    or c.attn_carry > 0
                    or (c.attn_head_fp8 > 0)
                )
            ):
                if not gls or (isinstance(l, int) and l not in gls):
                    carry2, k0 = (init, init), 0
                elif c.attn_tail:
                    n_it = (n_ch + NS - 1) // NS
                    carry2 = jax.lax.cond(
                        n_it > 0,
                        lambda: pipelined_opt(n_it),
                        lambda: (init, init),
                    )
                    k0 = None
                else:
                    n_it = n_clean // NS
                    carry2 = jax.lax.cond(
                        n_it > 0,
                        lambda: pipelined_opt(n_it),
                        lambda: (init, init),
                    )
                    k0 = n_it * NS // 2
            elif c.attn_pipe:
                # global chunks before the last one are clean; SWA layers have none
                n_it = n_clean // NS
                carry2 = jax.lax.cond(
                    n_it > 0, lambda: pipelined(n_it), lambda: (init, init)
                )
                k0 = n_it * NS // 2
            elif isinstance(l, int):
                carry2 = refill_loop(KV[l]) if l in gls else (init, init)
                k0 = k_ref if l in gls else 0
            else:
                carry2 = jax.lax.cond(
                    is_global,
                    lambda: branch_layers(
                        gls,
                        [functools.partial(refill_loop, KV[x]) for x in gls],
                    ),
                    lambda: (init, init),
                )
                k0 = _sel(is_global, k_ref, 0)
            if k0 is None:  # attn_tail: the pipelined loop took every chunk
                (m_a, l_a, acc_a), (m_b, l_b, acc_b) = carry2
            elif c.attn_tail and is_global is not False:
                raise NotImplementedError(
                    "attn_tail needs the pipelined_opt global loop"
                )
            else:
                carry2 = jax.lax.fori_loop(
                    k0, n_clean // 2, functools.partial(body, clean=True), carry2
                )
                (m_a, l_a, acc_a), (m_b, l_b, acc_b) = jax.lax.fori_loop(
                    n_clean // 2, (n_ch + 1) // 2, body, carry2
                )

            if not c.attn_pipe:

                @pl.when(extra & is_global)
                def _():
                    wait_chunk(geo, (2 * k_ref - 1 + KR_g) % KR_g)

        if c.attn_unshifted:  # the streams just add
            carry = (
                m_a,
                jnp.sum(l_a + l_b, axis=1, keepdims=True),
                acc_a + acc_b,
            )
        else:
            # a stream that saw no live key keeps m = NEG: weight exp(NEG - m) = 0
            m_ab = jnp.maximum(m_a, m_b)
            w_a, w_b = jnp.exp(m_a - m_ab), jnp.exp(m_b - m_ab)
            carry = (m_ab, l_a * w_a + l_b * w_b, acc_a * w_a + acc_b * w_b)

    # every ring slot is read and every copy waited for: the next request's first
    # chunks fly during this request's own-row attention (request 0's were requested
    # before the qkv matvec)
    if not swa_pre and c.n_req > 1:

        @pl.when(j + 1 < n_req_live)
        def _():
            with _scope("kv_prologue"):
                kv_prologue(geo, l, j + 1)

    # the request's own new rows (causal within a verify block), padded to a sublane
    # tile (a 1-row operand does not lower), filler keys masked. Padded pools: key rows
    # (h, t); packed: the projection rows as they are, heads side by side.
    with _scope("own_rows"):
        q8 = -(-q // 8) * 8
        if c.n_req == 1 and R == 8:
            krows = S["kb_s"][...][:q].astype(jnp.bfloat16)
            vrows = S["vb_s"][...][:q].astype(jnp.bfloat16)
        else:
            krows = rows_at(S["kb_s"], r0, q).astype(jnp.bfloat16)
            vrows = rows_at(S["vb_s"], r0, q).astype(jnp.bfloat16)
        if c.packed_attn:
            zrows = (
                jnp.zeros((q8 - q, c.kv_dim), jnp.bfloat16) if q8 > q else None
            )  # Mosaic has no 0-row vectors
            kn = jnp.concatenate([krows, zrows], axis=0) if q8 > q else krows
            vn = jnp.concatenate([vrows, zrows], axis=0) if q8 > q else vrows
            nt = jax.lax.broadcasted_iota(jnp.int32, (1, q8), 1)
            head_ok = True
        else:
            zrows = jnp.zeros((q8 - q, hd), jnp.bfloat16) if q8 > q else None
            kn = jnp.concatenate(
                [
                    x
                    for h in range(hkv)
                    for x in [krows[:, h * hd : (h + 1) * hd]]
                    + ([zrows] if q8 > q else [])
                ],
                axis=0,
            )
            vn = jnp.concatenate(
                [
                    x
                    for h in range(hkv)
                    for x in [vrows[:, h * hd : (h + 1) * hd]]
                    + ([zrows] if q8 > q else [])
                ],
                axis=0,
            )
            ncol = jax.lax.broadcasted_iota(jnp.int32, (1, hkv * q8), 1)
            nt = ncol % q8
            head_ok = ncol // q8 == rowhead
        newpos = jnp.zeros(nt.shape, jnp.int32) + 2**30
        for t in range(q):
            newpos = jnp.where(nt == t, pos_ref[r0 + t], newpos)
        live_new = head_ok & (newpos <= rowpos)
        in_win = _in_window(is_global, rowpos - newpos < c.window)
        if in_win is not None:
            live_new = live_new & in_win
        s_ = jax.lax.dot_general(
            q2, kn, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        if sc != 1.0:
            s_ = s_ * sc
        _, lsum, acc = online(carry, jnp.where(live_new, s_, NEG), vn)
        res = acc / jnp.maximum(lsum, 1e-30)  # [hkv*qg, hd or pd]
        lanes = (
            (lambda h: slice(h * hd, (h + 1) * hd))
            if c.packed_attn
            else (lambda h: slice(0, hd))
        )
        if "attn_stage" in S and res.shape[1] == LANE:
            # rows (t, gi) of each head: one strided [q, hd] load and store per
            # (head, group) instead of q row-by-row concatenations
            stage = S["attn_stage"]
            stage[...] = res
            for h in range(hkv):
                for gi in range(g):
                    S["attn_buf"][
                        pl.ds(pl.multiple_of(r0, 8), q),
                        pl.ds((h * g + gi) * hd, hd),
                    ] = stage[pl.ds(h * qg + gi, q, stride=g), :][:, lanes(h)]
        elif c.n_req == 1 and R == 8:
            out_rows = [
                jnp.concatenate(
                    [
                        res[
                            h * qg + t * g + gi : h * qg + t * g + gi + 1,
                            lanes(h),
                        ]
                        for h in range(hkv)
                        for gi in range(g)
                    ],
                    axis=1,
                )
                for t in range(q)
            ]
            out_all = out_rows[0] if q == 1 else jnp.concatenate(out_rows, axis=0)
            S["attn_buf"][...] = (
                out_all
                if q == 8
                else jnp.concatenate(
                    [out_all, jnp.zeros((8 - q, c.q_dim), jnp.float32)], axis=0
                )
            )
        else:
            for t in range(q):
                S["attn_buf"][pl.ds(r0 + t, 1), :] = jnp.concatenate(
                    [
                        res[
                            h * qg + t * g + gi : h * qg + t * g + gi + 1,
                            lanes(h),
                        ]
                        for h in range(hkv)
                        for gi in range(g)
                    ],
                    axis=1,
                )


def _request_swa_attention_body(
    k: KernelCtx, geo, l, j, n_req_live, *, skip_prefetch: bool = False
):
    """Fast SAL-FP8 sliding-window attention for one request.

    Uses ``(h, gi, t)`` query row order so query setup and ``attn_buf`` scatter
    operate on contiguous ``[q, hd]`` tiles without per-row slicing or
    ``attn_stage`` round-trips. Uses unsigned bitwise ring/chunk arithmetic for
    geometry and next-request SWA DMA prefetching (inside a single layer
    dispatch tree), splits cached chunks into clean interior chunks (zero
    per-token masks) and boundary chunks, waits all 4 prefetched window chunks
    upfront so the compiler schedules the entire 2048-token ``fast_4`` pipeline
    as one barrier-free block (~2 spills), uses constant power-of-two FP8 Q
    when ``c.attn_fp8_qk`` is enabled, and packs both local KV heads' useful
    output halves into a single ``[q * g, LANE]`` accumulator.
    """
    S = k.S
    c = k.c
    g = k.g
    hd = k.hd
    hkv = k.hkv
    kv_prologue = k.kv_prologue
    pos_ref = k.pos_ref
    ps = k.ps
    q = k.q
    ring_load = k.ring_load
    rows_at = k.rows_at
    wait_chunk = k.wait_chunk
    KR_g, cpt_g = geo.kr, geo.cp * ps
    r0 = pl.multiple_of(j * q, q)
    qg = q * g
    M = hkv * qg
    w_hd = hd // c.sal_pack
    cpt_shift = cpt_g.bit_length() - 1

    # Unsigned power-of-two ring helpers (signed // and % emit ~12 scalar ops each).
    kr_pow2 = (KR_g & (KR_g - 1)) == 0
    kr_mask = KR_g - 1
    f_sub = c.chunk_pages // geo.cp  # 2 when swa_chunk_pages=2, chunk_pages=4
    use_kv_fp8 = c.kv_ring_fp8
    flat_swa_ring = bool(
        use_kv_fp8
        and cpt_g == 512
        and f_sub == 2
        and kr_pow2
        and c.chunk_pages % geo.cp == 0
        and KR_g == c.kv_ring * f_sub
    )
    if use_kv_fp8:
        kv_chunk_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(c.kv_ring, c.chunk_pages * ps // LANE, c.sal_words, LANE)
        )
        kv_swa_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(KR_g, cpt_g // LANE, c.sal_words, LANE)
            if flat_swa_ring
            else None
        )
    else:
        kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
        w13_kv = (
            S["w13"].at[pl.ds(0, kv_slots)]
            if kv_slots < S["w13"].shape[0]
            else S["w13"]
        )
        n_ring_chunks = math.prod(w13_kv.shape) // (c.sal_words * c.chunk_pages * ps)
        kv_ring_swa = w13_kv.reshape(n_ring_chunks, c.sal_words, c.chunk_pages * ps)
        kv_swa_u32 = None

    # Preserve SWA window prefetch so request j + 1's window DMAs overlap request j.
    # For single-request steps (n_req == 1), there is no next request and slot0 == 0
    # is always even (unlocking even_pair_ring even when W is odd, e.g. q == 1).
    W = _swa_ring_stride(k, geo)
    swa_pre = W > 0 and c.n_req > 1
    if swa_pre:
        sbase = jnp.bitwise_and(j * W, kr_mask) if kr_pow2 else (j * W) % KR_g
    else:
        sbase = jnp.int32(0)

    def ring_slot(i):
        x = i + sbase if swa_pre else i
        return jnp.bitwise_and(x, kr_mask) if kr_pow2 else x % KR_g

    def swa_req_geom(jj):
        """Unsigned shift version of req_geom for power-of-two SWA chunk_tokens."""
        r_jj = jj * q
        p_lo_jj = pos_ref[r_jj]
        if k.swa_meta_ok:
            return p_lo_jj, S["swa_meta"][jj], S["swa_meta"][c.n_req + jj]
        first_tok_jj = jnp.maximum(p_lo_jj - c.window + 1, 0)
        first_ch_jj = jax.lax.shift_right_logical(first_tok_jj, cpt_shift)
        last_ch_jj = jax.lax.shift_right_logical(jnp.maximum(p_lo_jj - 1, 0), cpt_shift)
        n_ch_jj = jnp.where(
            jnp.logical_and(r_jj < k.n_live, p_lo_jj > 0),
            last_ch_jj - first_ch_jj + 1,
            0,
        )
        return p_lo_jj, first_ch_jj, n_ch_jj

    # Batch prefetch across G=4 requests per 46-way layer dispatch walk when 5*W <= KR_g.
    swa_fast_issue = bool(k.swa_meta_ok and f_sub == 2 and kr_pow2 and geo.cp == 2)
    swa_batch_g = (
        4 if (swa_pre and swa_fast_issue and c.n_req >= 32 and 5 * W <= KR_g) else 1
    )

    p_lo, first_ch, n_ch = swa_req_geom(j)
    if swa_pre and not skip_prefetch:
        if swa_batch_g > 1:

            @pl.when((jnp.bitwise_and(j, swa_batch_g - 1) == 0) & (j + 1 < n_req_live))
            def _():
                with _scope("kv_prologue"):
                    _swa_issue_requests(
                        k, geo, l, j + 1, jnp.minimum(j + 1 + swa_batch_g, n_req_live)
                    )

        else:

            @pl.when(j + 1 < n_req_live)
            def _():
                with _scope("kv_prologue"):
                    _swa_issue_requests(k, geo, l, j + 1, j + 2)

    # Query layout (h, gi, t): scale before splitting so only q rows are multiplied.
    # For n_req == 1 (R == 8) or q == 4, load one 8-row aligned VMEM block instead of
    # strided 1-row loads.
    if c.n_req == 1 and k.R == 8:
        qrows_raw = S["qn_s"][...][:q]
    elif q == 4:
        r8 = pl.multiple_of(jnp.bitwise_and(r0, jnp.int32(-8)), 8)
        is_hi4 = jnp.bitwise_and(j, 1) != 0
        qblk = S["qn_s"][pl.ds(r8, 8), :]
        qrows_raw = jnp.where(is_hi4, qblk[4:8], qblk[0:4])
    else:
        qrows_raw = rows_at(S["qn_s"], r0, q)
    qrows = qrows_raw * jnp.float32(c.attn_scale * LOG2E)
    q_h0 = jnp.concatenate(
        [qrows[:, gi * hd : (gi + 1) * hd] for gi in range(g)], axis=0
    )  # [qg, hd]
    q_h1 = jnp.concatenate(
        [qrows[:, (g + gi) * hd : (g + gi + 1) * hd] for gi in range(g)], axis=0
    )  # [qg, hd]
    z_qg = jnp.zeros((qg, hd), q_h0.dtype)
    q_128_f32 = jnp.concatenate(
        [
            jnp.concatenate([q_h0, z_qg], axis=1),
            jnp.concatenate([z_qg, q_h1], axis=1),
        ],
        axis=0,
    )  # [M, LANE] f32
    q_bf16 = q_128_f32.astype(jnp.bfloat16)
    q_lhs = q_bf16

    even_pair_ring = (
        cpt_g == 512 and f_sub == 2 and kr_pow2 and ((not swa_pre) or (W % 2 == 0))
    )
    pos_list = [pos_ref[r0 + t] for t in range(q)]
    # Exact clean-interior chunk bounds [clean_lo, clean_hi) (reused from swa_meta on fast_4).
    if k.swa_meta_ok and (cpt_g == 512 and (M <= 64 or even_pair_ring)):
        fast_4_pre = jnp.bitwise_and(S["swa_meta"][2 * c.n_req + j], 2) != 0
        clean_lo = jnp.int32(0)
        clean_hi = jnp.int32(0)
    else:
        min_pos = pos_list[0]
        max_pos = pos_list[0]
        for pt in pos_list[1:]:
            min_pos = jnp.minimum(min_pos, pt)
            max_pos = jnp.maximum(max_pos, pt)
        clean_first_ch = jax.lax.shift_right_logical(
            jnp.maximum(max_pos - c.window + 1, 0) + (cpt_g - 1), cpt_shift
        )
        clean_end_ch = jax.lax.shift_right_logical(
            jnp.maximum(jnp.minimum(p_lo, min_pos), 0), cpt_shift
        )
        clean_lo = jnp.clip(clean_first_ch - first_ch, 0, n_ch)
        clean_hi = jnp.clip(clean_end_ch - first_ch, clean_lo, n_ch)
        fast_4_pre = (clean_lo == 1) & (clean_hi == 4)

    def make_rowpos_h():
        pos_q = (
            jnp.concatenate([jnp.broadcast_to(pt, (1, 1)) for pt in pos_list], axis=0)
            if q > 1
            else jnp.broadcast_to(pos_list[0], (1, 1))
        )  # [q, 1]
        return jnp.concatenate([pos_q] * g, axis=0)  # [qg, 1]

    def make_rowpos():
        rh = make_rowpos_h()
        return jnp.concatenate([rh, rh], axis=0)  # [M, 1]

    col_qg = jax.lax.broadcasted_iota(jnp.int32, (qg, LANE), 1)
    head0_mask = col_qg < hd

    def pack_heads(x):
        """Pack head-0 rows [:qg] into lanes [0, 64) and head-1 rows [qg:] into [64, 128)."""
        return jnp.where(head0_mask, x[:qg], x[qg:])

    # Fast unsigned ring access directly on kv_chunk [kv_ring, 8, 64, 128] or w13 [n, 64, 1024].
    def sal_k_entry(e, l0=0, nl=cpt_g):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds(2 * h * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds(2 * h * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_entry(e, l0=0, nl=cpt_g):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds((2 * h + 1) * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds((2 * h + 1) * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_k_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds(2 * h * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds((2 * h + 1) * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def wait_flat_slot(slot):
        r = kv_swa_u32.at[slot]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def wait_entry_half(e, half_off, slot):
        if use_kv_fp8:
            r = kv_chunk_u32.at[e, pl.ds(half_off // LANE, cpt_g // LANE)]
        else:
            r = kv_ring_swa.at[e, :, pl.ds(half_off, cpt_g)]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def sal_k(slot, l0=0, nl=None):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                return jnp.concatenate(
                    [
                        pltpu.bitcast(
                            ring_load(geo, slot, 2 * h * w_hd, w_hd, l0, nl),
                            c.kv_dtype,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            if f_sub == 2:
                e = jax.lax.shift_right_logical(slot, 1)
                base_off = pl.multiple_of(
                    jax.lax.shift_left(jnp.bitwise_and(slot, 1), cpt_shift) + l0,
                    LANE,
                )
                n_tok = cpt_g if nl is None else nl
                return jnp.concatenate(
                    [
                        pltpu.bitcast(
                            kv_ring_swa[
                                e, pl.ds(2 * h * w_hd, w_hd), pl.ds(base_off, n_tok)
                            ],
                            c.kv_dtype,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        ring_load(geo, slot, 2 * h * w_hd, w_hd, l0, nl),
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v(slot, l0=0, nl=None):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                return jnp.concatenate(
                    [
                        pltpu.bitcast(
                            ring_load(geo, slot, (2 * h + 1) * w_hd, w_hd, l0, nl),
                            c.kv_dtype,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            if f_sub == 2:
                e = jax.lax.shift_right_logical(slot, 1)
                base_off = pl.multiple_of(
                    jax.lax.shift_left(jnp.bitwise_and(slot, 1), cpt_shift) + l0,
                    LANE,
                )
                n_tok = cpt_g if nl is None else nl
                return jnp.concatenate(
                    [
                        pltpu.bitcast(
                            kv_ring_swa[
                                e,
                                pl.ds((2 * h + 1) * w_hd, w_hd),
                                pl.ds(base_off, n_tok),
                            ],
                            c.kv_dtype,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        ring_load(geo, slot, (2 * h + 1) * w_hd, w_hd, l0, nl),
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def wait_swa_slot(slot):
        if use_kv_fp8:
            wait_chunk(geo, slot)
            return
        if f_sub == 2:
            e = jax.lax.shift_right_logical(slot, 1)
            base_off = pl.multiple_of(
                jax.lax.shift_left(jnp.bitwise_and(slot, 1), cpt_shift), LANE
            )
            r = kv_ring_swa.at[e, :, pl.ds(base_off, cpt_g)]
            pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()
            return
        wait_chunk(geo, slot)

    def add_lane_partials(lsum, pexp):
        parts = [
            pexp[:, lt * LANE : (lt + 1) * LANE] for lt in range(pexp.shape[1] // LANE)
        ]
        while len(parts) > 1:
            parts = [parts[u] + parts[u + 1] for u in range(0, len(parts), 2)]
        return lsum + parts[0]

    zl = jnp.zeros((M, LANE), jnp.float32)
    za = jnp.zeros((qg, LANE), jnp.float32)

    with _scope("chunk_loop"):
        if M <= 64:
            col_c = jax.lax.broadcasted_iota(jnp.int32, (1, cpt_g), 1)

            def pair_slots(i_a, i_b, mask_a_win_only, lsum, acc_pk):
                sa_slot, sb_slot = ring_slot(i_a), ring_slot(i_b)
                zq_blk = jnp.zeros((M, LANE), q_lhs.dtype)
                q2_blk = jnp.concatenate(
                    [
                        jnp.concatenate([q_lhs, zq_blk], axis=1),
                        jnp.concatenate([zq_blk, q_lhs], axis=1),
                    ],
                    axis=0,
                )
                k_stack = jnp.concatenate([sal_k(sa_slot), sal_k(sb_slot)], axis=0)
                with _scope("qk"):
                    sb = jax.lax.dot_general(
                        q2_blk,
                        k_stack,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    sa, sb_ = sb[:M], sb[M:]
                    if mask_a_win_only:
                        win_lo = make_rowpos() - (c.window - 1)
                        sa = jnp.where(
                            col_c + (first_ch + i_a) * cpt_g >= win_lo, sa, NEG
                        )
                with _scope("softmax"):
                    pab = jnp.concatenate([jnp.exp2(sa), jnp.exp2(sb_)], axis=1)
                    lsum = add_lane_partials(lsum, pab)
                    pab_b = pab.astype(jnp.bfloat16)
                v_cat = jnp.concatenate([sal_v(sa_slot), sal_v(sb_slot)], axis=1)
                with _scope("pv"):
                    dpv = jax.lax.dot_general(
                        pab_b,
                        v_cat,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                acc_pk = acc_pk + pack_heads(dpv)
                return lsum, acc_pk

            def single_chunk(i, carry, clean=False):
                lsum, acc_pk = carry
                slot = ring_slot(i)
                with _scope("kv_wait"):
                    wait_swa_slot(slot)
                kk = sal_k(slot)
                with _scope("qk"):
                    s_ = jax.lax.dot_general(
                        q_bf16,
                        kk,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if not clean:
                        rp = make_rowpos()
                        kp = col_c + (first_ch + i) * cpt_g
                        live = (kp < p_lo) & (kp <= rp) & (kp >= rp - (c.window - 1))
                        s_ = jnp.where(live, s_, NEG)
                with _scope("softmax"):
                    pe = jnp.exp2(s_)
                    lsum = add_lane_partials(lsum, pe)
                    pb = pe.astype(jnp.bfloat16)
                vk = sal_v(slot)
                with _scope("pv"):
                    dpv = jax.lax.dot_general(
                        pb,
                        vk,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                acc_pk = acc_pk + pack_heads(dpv)
                return lsum, acc_pk

            if cpt_g == 512:
                fast_4 = fast_4_pre
                use_w2_pb = bool(
                    (even_pair_ring or flat_swa_ring)
                    and S["w2"].shape[0] >= 1
                    and S["w2"].shape[1] >= 64
                    and S["w2"].shape[2] >= 1536
                )
                q8_s = -(-q // 8) * 8

                def _compute_own_rows_single():
                    with _scope("own_rows"):
                        if c.n_req == 1 and k.R == 8:
                            krows = S["kb_s"][...][:q].astype(jnp.bfloat16)
                            vrows = S["vb_s"][...][:q].astype(jnp.bfloat16)
                        elif q == 4:
                            kblk = S["kb_s"][pl.ds(r8, 8), :]
                            vblk = S["vb_s"][pl.ds(r8, 8), :]
                            krows = jnp.where(is_hi4, kblk[4:8], kblk[0:4]).astype(
                                jnp.bfloat16
                            )
                            vrows = jnp.where(is_hi4, vblk[4:8], vblk[0:4]).astype(
                                jnp.bfloat16
                            )
                        else:
                            krows = rows_at(S["kb_s"], r0, q).astype(jnp.bfloat16)
                            vrows = rows_at(S["vb_s"], r0, q).astype(jnp.bfloat16)
                        zrows = (
                            jnp.zeros((q8_s - q, c.kv_dim), jnp.bfloat16)
                            if q8_s > q
                            else None
                        )
                        kn = (
                            jnp.concatenate([krows, zrows], axis=0)
                            if q8_s > q
                            else krows
                        )
                        vn = (
                            jnp.concatenate([vrows, zrows], axis=0)
                            if q8_s > q
                            else vrows
                        )
                        nt = jax.lax.broadcasted_iota(jnp.int32, (1, q8_s), 1)
                        newpos = jnp.full((1, q8_s), 2**30, jnp.int32)
                        for t, pt in enumerate(pos_list):
                            newpos = jnp.where(nt == t, pt, newpos)
                        rowpos_h = make_rowpos_h()
                        live_new_h = (newpos <= rowpos_h) & (
                            rowpos_h - newpos < c.window
                        )
                        live_new = jnp.concatenate([live_new_h, live_new_h], axis=0)
                        s_own = jax.lax.dot_general(
                            q_bf16,
                            kn,
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        p_own = jnp.exp2(jnp.where(live_new, s_own, NEG))
                        dpv_own = jax.lax.dot_general(
                            p_own.astype(jnp.bfloat16),
                            vn,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        return p_own, pack_heads(dpv_own)

                def _run_fast_w2_45():
                    # Unified 4-or-5-chunk Depth-2 w2_pb SWA path: eliminates a duplicate
                    # ~481-bundle _run_fast_w2(4) emission per SWA call site (~962 bundles
                    # across L0 + rolled SWA). When n_ch == 4 (p_lo % 512 == 0), chunk 4
                    # was not prefetched; skip waiting slot 4 and redirect loc == 4 to the
                    # already-waited finite slot 3 (all 512 cols satisfy kp >= p_lo, so
                    # s_ = NEG -> exp2(NEG) = 0.0 -> bit-exact 0.0 PV contribution).
                    has_ch4 = n_ch >= 5
                    if flat_swa_ring:
                        slots_raw = tuple(
                            jnp.bitwise_and(sbase + loc, kr_mask) for loc in range(5)
                        )
                        with _scope("kv_wait"):
                            for loc in range(4):
                                wait_flat_slot(slots_raw[loc])

                            @pl.when(has_ch4)
                            def _wait_ch4_flat():
                                wait_flat_slot(slots_raw[4])

                        slot4 = jnp.where(has_ch4, slots_raw[4], slots_raw[3])
                        chunks_n = (
                            (slots_raw[0], 0, 0),
                            (slots_raw[1], 0, 1),
                            (slots_raw[2], 0, 2),
                            (slots_raw[3], 0, 3),
                            (slot4, 0, 4),
                        )
                    else:
                        er_mask = (KR_g // 2) - 1
                        e0 = jax.lax.shift_right_logical(sbase, 1)
                        e1 = jnp.bitwise_and(e0 + 1, er_mask)
                        s2 = jax.lax.shift_left(e1, 1)
                        e2_raw = jnp.bitwise_and(e0 + 2, er_mask)
                        s4 = jax.lax.shift_left(e2_raw, 1)
                        with _scope("kv_wait"):
                            wait_entry_half(e0, 0, sbase)
                            wait_entry_half(e0, 512, sbase + 1)
                            wait_entry_half(e1, 0, s2)
                            wait_entry_half(e1, 512, s2 + 1)

                            @pl.when(has_ch4)
                            def _wait_ch4_eh():
                                wait_entry_half(e2_raw, 0, s4)

                        e2 = jnp.where(has_ch4, e2_raw, e1)
                        chunks_n = (
                            (e0, 0, 0),
                            (e0, 512, 1),
                            (e1, 0, 2),
                            (e1, 512, 3),
                            (e2, 0, 4),
                        )
                    rp_all = make_rowpos()
                    win_lo = rp_all - (c.window - 1)
                    c0_base = first_ch * cpt_g
                    w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
                    col_512 = jax.lax.broadcasted_iota(jnp.int32, (1, 512), 1)

                    def qk_512_w2(idx, lsum):
                        entry, l0, loc = chunks_n[idx]
                        k_sub = (
                            sal_k_slot(entry)
                            if flat_swa_ring
                            else sal_k_entry(entry, l0, 512)
                        )
                        with _scope("qk"):
                            s_ = jax.lax.dot_general(
                                q_lhs,
                                k_sub,
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            if loc == 0:
                                s_ = jnp.where(col_512 + c0_base >= win_lo, s_, NEG)
                            elif loc == 4:
                                # clean_lo == 1 guarantees every key in chunk 4 is strictly
                                # inside the lower window bound for all rows; when n_ch == 4,
                                # kp >= p_lo for all 512 cols so every lane masks to NEG.
                                kp = col_512 + (c0_base + 4 * cpt_g)
                                s_ = jnp.where(
                                    kp <= jnp.minimum(p_lo - 1, rp_all), s_, NEG
                                )
                        with _scope("softmax"):
                            pe = jnp.exp2(s_)
                            lp = (pe[:, :LANE] + pe[:, LANE : 2 * LANE]) + (
                                pe[:, 2 * LANE : 3 * LANE] + pe[:, 3 * LANE :]
                            )
                            lsum = lp if lsum is None else lsum + lp
                            w2_pb[pl.ds(0, M), pl.ds((idx % 3) * 512, 512)] = pe.astype(
                                jnp.bfloat16
                            )
                        return lsum

                    def pv_512_w2(idx, ac):
                        entry, l0, _ = chunks_n[idx]
                        pb_ = w2_pb[pl.ds(0, M), pl.ds((idx % 3) * 512, 512)]
                        v_sub = (
                            sal_v_slot(entry)
                            if flat_swa_ring
                            else sal_v_entry(entry, l0, 512)
                        )
                        with _scope("pv"):
                            dpv = jax.lax.dot_general(
                                pb_,
                                v_sub,
                                (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                        pk = pack_heads(dpv)
                        return pk if ac is None else ac + pk

                    ls = qk_512_w2(0, None)
                    ls = qk_512_w2(1, ls)
                    ac = pv_512_w2(0, None)
                    for idx in range(2, 5):
                        ls = qk_512_w2(idx, ls)
                        ac = pv_512_w2(idx - 1, ac)
                    # Overlap own_rows (2 small MXU dots + exp2) with the final 512-token
                    # PV chunk while QK is idle; keeps odd-tail bs=9,11,13,15 monotone.
                    p_own, dpv_own_pk = _compute_own_rows_single()
                    ac = pv_512_w2(4, ac)
                    ls = ls + jnp.pad(p_own, ((0, 0), (0, LANE - q8_s)))
                    ac = ac + dpv_own_pk
                    return ls, ac

                def run_fast_4():
                    if even_pair_ring:
                        e0 = jax.lax.shift_right_logical(sbase, 1)
                        e1 = jnp.bitwise_and(e0 + 1, (KR_g // 2) - 1)
                        s2 = jax.lax.shift_left(e1, 1)
                        with _scope("kv_wait"):
                            wait_entry_half(e0, 0, sbase)
                            wait_entry_half(e0, 512, sbase + 1)
                            wait_entry_half(e1, 0, s2)
                            wait_entry_half(e1, 512, s2 + 1)
                        win_lo = make_rowpos() - (c.window - 1)
                        c0_base = first_ch * cpt_g
                        col_256 = jax.lax.broadcasted_iota(jnp.int32, (1, 256), 1)

                        def qk_exp_256(entry, l0, lsum, win_mask=False):
                            k_sub = sal_k_entry(entry, l0, 256)
                            with _scope("qk"):
                                s_ = jax.lax.dot_general(
                                    q_lhs,
                                    k_sub,
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                                if win_mask:
                                    s_ = jnp.where(
                                        col_256 + (c0_base + l0) >= win_lo, s_, NEG
                                    )
                            with _scope("softmax"):
                                pe = jnp.exp2(s_)
                                lsum = lsum + (pe[:, :LANE] + pe[:, LANE:])
                            return pe.astype(jnp.bfloat16), lsum

                        def pv_256(entry, l0, pb_, ac):
                            v_sub = sal_v_entry(entry, l0, 256)
                            with _scope("pv"):
                                dpv = jax.lax.dot_general(
                                    pb_,
                                    v_sub,
                                    (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                            return (
                                pack_heads(dpv) if ac is None else ac + pack_heads(dpv)
                            )

                        subs = (
                            (e0, 0, True),
                            (e0, 256, True),
                            (e0, 512, False),
                            (e0, 768, False),
                            (e1, 0, False),
                            (e1, 256, False),
                            (e1, 512, False),
                            (e1, 768, False),
                        )
                        pb, ls = qk_exp_256(subs[0][0], subs[0][1], zl, win_mask=True)
                        ac_e = None
                        ac_o = None
                        for idx in range(1, 8):
                            pe_e, pe_l0, _ = subs[idx - 1]
                            ne_e, ne_l0, ne_m = subs[idx]
                            if (idx - 1) % 2 == 0:
                                ac_e = pv_256(pe_e, pe_l0, pb, ac_e)
                            else:
                                ac_o = pv_256(pe_e, pe_l0, pb, ac_o)
                            pb, ls = qk_exp_256(ne_e, ne_l0, ls, win_mask=ne_m)
                        ac_o = pv_256(subs[7][0], subs[7][1], pb, ac_o)
                        return ls, ac_e + ac_o
                    with _scope("kv_wait"):
                        for u in range(4):
                            wait_swa_slot(ring_slot(u))
                    ls, ac = pair_slots(0, 1, True, zl, za)
                    return pair_slots(2, 3, False, ls, ac)

                if use_w2_pb:
                    lsum, acc_pk = jax.lax.cond(
                        fast_4, _run_fast_w2_45, lambda: (zl, za)
                    )
                    i_start = jnp.where(
                        fast_4, jnp.minimum(n_ch, jnp.int32(5)), jnp.int32(0)
                    )
                else:
                    lsum, acc_pk = jax.lax.cond(fast_4, run_fast_4, lambda: (zl, za))
                    i_start = jnp.where(fast_4, 4, 0)
                lsum, acc_pk = jax.lax.fori_loop(
                    i_start,
                    n_ch,
                    functools.partial(single_chunk, clean=False),
                    (lsum, acc_pk),
                )
            else:
                n_lead = clean_lo
                n_bound = n_lead + (n_ch - clean_hi)

                def bound_step(b, carry):
                    i = jnp.where(b < n_lead, b, clean_hi + (b - n_lead))
                    return single_chunk(i, carry, clean=False)

                lsum, acc_pk = jax.lax.fori_loop(0, n_bound, bound_step, (zl, za))
                lsum, acc_pk = jax.lax.fori_loop(
                    clean_lo,
                    clean_hi,
                    functools.partial(single_chunk, clean=True),
                    (lsum, acc_pk),
                )
        else:
            # M > 64 (e.g. q=8, M=128): software-pipelined 8-stage 256-token sub-tiles
            # on fast_4 overlap PV(t-1) on mxu1 with QK(t) on mxu0 and vexp2 on EUP
            # with zero loop backedges, delayed per-chunk DMA waits, and ~2 spills.
            col_256 = jax.lax.broadcasted_iota(jnp.int32, (1, 256), 1)

            def sub_256_masked(slot, s0, ci, lsum, acc_pk, rp):
                k_sub = sal_k(slot, s0, 256)
                with _scope("qk"):
                    s_ = jax.lax.dot_general(
                        q_bf16,
                        k_sub,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    kp = col_256 + (ci * cpt_g + s0)
                    live = (kp < p_lo) & (kp <= rp) & (kp >= rp - (c.window - 1))
                    s_ = jnp.where(live, s_, NEG)
                with _scope("softmax"):
                    pe = jnp.exp2(s_)
                    lsum = lsum + (pe[:, :LANE] + pe[:, LANE:])
                    pb = pe.astype(jnp.bfloat16)
                v_sub = sal_v(slot, s0, 256)
                with _scope("pv"):
                    dpv = jax.lax.dot_general(
                        pb,
                        v_sub,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                acc_pk = acc_pk + pack_heads(dpv)
                return lsum, acc_pk

            def chunk_step_masked(i, carry):
                lsum, acc_pk = carry
                slot = ring_slot(i)
                with _scope("kv_wait"):
                    wait_swa_slot(slot)
                ci = first_ch + i
                rp = make_rowpos()
                for s0 in range(0, cpt_g, 256):
                    lsum, acc_pk = sub_256_masked(slot, s0, ci, lsum, acc_pk, rp)
                return lsum, acc_pk

            if even_pair_ring:
                fast_4 = fast_4_pre

                def run_fast_4_large():
                    e0 = jax.lax.shift_right_logical(sbase, 1)
                    e1 = jnp.bitwise_and(e0 + 1, (KR_g // 2) - 1)
                    s2 = jax.lax.shift_left(e1, 1)
                    # Wait all 4 prefetched window chunks upfront so the 8-stage
                    # pipeline forms one barrier-free scheduling region (mid-pipeline
                    # dma.done.wait forces MXU drain bubbles at each chunk boundary).
                    with _scope("kv_wait"):
                        wait_entry_half(e0, 0, sbase)
                        wait_entry_half(e0, 512, sbase + 1)
                        wait_entry_half(e1, 0, s2)
                        wait_entry_half(e1, 512, s2 + 1)
                    win_lo = make_rowpos() - (c.window - 1)
                    c0_base = first_ch * cpt_g

                    def qk_exp_e(entry, l0, lsum, win_mask=False):
                        k_sub = sal_k_entry(entry, l0, 256)
                        with _scope("qk"):
                            s_ = jax.lax.dot_general(
                                q_lhs,
                                k_sub,
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                            if win_mask:
                                s_ = jnp.where(
                                    col_256 + (c0_base + l0) >= win_lo, s_, NEG
                                )
                        with _scope("softmax"):
                            pe = jnp.exp2(s_)
                            lsum = lsum + (pe[:, :LANE] + pe[:, LANE:])
                            pb = pe.astype(jnp.bfloat16)
                        return pb, lsum

                    def pv_e(entry, l0, pb, acc_pk):
                        v_sub = sal_v_entry(entry, l0, 256)
                        with _scope("pv"):
                            dpv = jax.lax.dot_general(
                                pb,
                                v_sub,
                                (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32,
                            )
                        return acc_pk + pack_heads(dpv)

                    subs = (
                        (e0, 0, True),
                        (e0, 256, True),
                        (e0, 512, False),
                        (e0, 768, False),
                        (e1, 0, False),
                        (e1, 256, False),
                        (e1, 512, False),
                        (e1, 768, False),
                    )
                    if (
                        S["w2"].shape[0] >= 2
                        and S["w2"].shape[1] >= 64
                        and S["w2"].shape[2] >= 1536
                        and M <= 128
                        and qg == 64
                    ):
                        # Depth-2 3-slot 512-token PV + 256-token QK pipeline on two
                        # single-slot w2 refs: slot 0 holds 3 non-overlapping [128, 512]
                        # bf16 P slots (zero RAW/WAR between pv(t-2) and qk(t)), slot 1
                        # holds head-split f32 lsum, and a single [64, 128] f32 PV acc
                        # stays in registers (50% fewer PV pops/pack_heads, ~0 spills).
                        w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
                        w2_ls = S["w2"].at[1].bitcast(jnp.float32)
                        chunks4 = (
                            (e0, 0, True),
                            (e0, 512, False),
                            (e1, 0, False),
                            (e1, 512, False),
                        )

                        def qk_512_w2(t):
                            entry, l0_chunk, win_mask = chunks4[t]
                            pb_base = (t % 3) * 512
                            for half in (0, 1):
                                l0 = l0_chunk + half * 256
                                k_sub = sal_k_entry(entry, l0, 256)
                                with _scope("qk"):
                                    s_ = jax.lax.dot_general(
                                        q_lhs,
                                        k_sub,
                                        (((1,), (0,)), ((), ())),
                                        preferred_element_type=jnp.float32,
                                    )
                                    if win_mask:
                                        s_ = jnp.where(
                                            col_256 + (c0_base + l0) >= win_lo, s_, NEG
                                        )
                                with _scope("softmax"):
                                    for h_i, row_off in ((0, 0), (1, qg)):
                                        pe_h = jnp.exp2(s_[row_off : row_off + qg, :])
                                        lp_h = pe_h[:, :LANE] + pe_h[:, LANE:]
                                        w2_pb[
                                            pl.ds(row_off, qg),
                                            pl.ds(pb_base + half * 256, 256),
                                        ] = pe_h.astype(jnp.bfloat16)
                                        ls_c = h_i * LANE
                                        if t == 0 and half == 0:
                                            w2_ls[:, pl.ds(ls_c, LANE)] = lp_h
                                        else:
                                            w2_ls[:, pl.ds(ls_c, LANE)] = (
                                                w2_ls[:, pl.ds(ls_c, LANE)] + lp_h
                                            )

                        def pv_512_w2(t, ac):
                            entry, l0_chunk, _ = chunks4[t]
                            pb_ = w2_pb[pl.ds(0, M), pl.ds((t % 3) * 512, 512)]
                            v_sub = sal_v_entry(entry, l0_chunk, 512)
                            with _scope("pv"):
                                dpv = jax.lax.dot_general(
                                    pb_,
                                    v_sub,
                                    (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32,
                                )
                            pk = pack_heads(dpv)
                            return pk if ac is None else ac + pk

                        qk_512_w2(0)
                        qk_512_w2(1)
                        ac = pv_512_w2(0, None)
                        qk_512_w2(2)
                        ac = pv_512_w2(1, ac)
                        qk_512_w2(3)
                        ac = pv_512_w2(2, ac)
                        ac = pv_512_w2(3, ac)
                        return (
                            jnp.concatenate(
                                [
                                    w2_ls[:, pl.ds(0, LANE)],
                                    w2_ls[:, pl.ds(LANE, LANE)],
                                ],
                                axis=0,
                            ),
                            ac,
                        )
                    pb, ls = qk_exp_e(subs[0][0], subs[0][1], zl, win_mask=True)
                    ac = za
                    for idx in range(1, 8):
                        pe_e, pe_l0, _ = subs[idx - 1]
                        ne_e, ne_l0, ne_m = subs[idx]
                        ac = pv_e(pe_e, pe_l0, pb, ac)
                        pb, ls = qk_exp_e(ne_e, ne_l0, ls, win_mask=ne_m)
                    ac = pv_e(subs[7][0], subs[7][1], pb, ac)
                    return ls, ac

                lsum, acc_pk = jax.lax.cond(fast_4, run_fast_4_large, lambda: (zl, za))
                lsum, acc_pk = jax.lax.fori_loop(
                    jnp.where(fast_4, 4, 0),
                    n_ch,
                    chunk_step_masked,
                    (lsum, acc_pk),
                )
            else:

                def chunk_step_clean(i, carry):
                    lsum, acc_pk = carry
                    slot = ring_slot(i)
                    with _scope("kv_wait"):
                        wait_swa_slot(slot)
                    for s0 in range(0, cpt_g, 256):
                        k_sub = sal_k(slot, s0, 256)
                        s_ = jax.lax.dot_general(
                            q_bf16,
                            k_sub,
                            (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        pe = jnp.exp2(s_)
                        lsum = lsum + (pe[:, :LANE] + pe[:, LANE:])
                        dpv = jax.lax.dot_general(
                            pe.astype(jnp.bfloat16),
                            sal_v(slot, s0, 256),
                            (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )
                        acc_pk = acc_pk + pack_heads(dpv)
                    return lsum, acc_pk

                n_lead = clean_lo
                n_bound = n_lead + (n_ch - clean_hi)

                def bound_step(b, carry):
                    i = jnp.where(b < n_lead, b, clean_hi + (b - n_lead))
                    return chunk_step_masked(i, carry)

                lsum, acc_pk = jax.lax.fori_loop(0, n_bound, bound_step, (zl, za))
                lsum, acc_pk = jax.lax.fori_loop(
                    clean_lo, clean_hi, chunk_step_clean, (lsum, acc_pk)
                )

    fuse_own_xlu = (-(-q // 8) * 8) <= LANE
    own_precomputed = bool(
        M <= 64
        and cpt_g == 512
        and (even_pair_ring or flat_swa_ring)
        and S["w2"].shape[0] >= 1
        and S["w2"].shape[1] >= 64
        and S["w2"].shape[2] >= 1536
        and fuse_own_xlu
    )
    if not fuse_own_xlu:
        lsum_f = jnp.sum(lsum, axis=1, keepdims=True)  # [M, 1]

    if (not swa_pre) and (not skip_prefetch) and c.n_req > 1:

        @pl.when(j + 1 < n_req_live)
        def _():
            with _scope("kv_prologue"):
                kv_prologue(geo, l, j + 1)

    with _scope("own_rows"):
        if own_precomputed:

            def _own_fallback_single():
                p_own, dpv_own_pk = _compute_own_rows_single()
                lt = jnp.sum(
                    lsum + jnp.pad(p_own, ((0, 0), (0, LANE - q8_s))),
                    axis=1,
                    keepdims=True,
                )
                return lt, acc_pk + dpv_own_pk

            lsum_tot, acc_pk = jax.lax.cond(
                fast_4_pre,
                lambda: (jnp.sum(lsum, axis=1, keepdims=True), acc_pk),
                _own_fallback_single,
            )
        else:
            q8 = -(-q // 8) * 8
            if c.n_req == 1 and k.R == 8:
                krows = S["kb_s"][...][:q].astype(jnp.bfloat16)
                vrows = S["vb_s"][...][:q].astype(jnp.bfloat16)
            elif q == 4:
                kblk = S["kb_s"][pl.ds(r8, 8), :]
                vblk = S["vb_s"][pl.ds(r8, 8), :]
                krows = jnp.where(is_hi4, kblk[4:8], kblk[0:4]).astype(jnp.bfloat16)
                vrows = jnp.where(is_hi4, vblk[4:8], vblk[0:4]).astype(jnp.bfloat16)
            else:
                krows = rows_at(S["kb_s"], r0, q).astype(jnp.bfloat16)
                vrows = rows_at(S["vb_s"], r0, q).astype(jnp.bfloat16)
            zrows = jnp.zeros((q8 - q, c.kv_dim), jnp.bfloat16) if q8 > q else None
            kn = jnp.concatenate([krows, zrows], axis=0) if q8 > q else krows
            vn = jnp.concatenate([vrows, zrows], axis=0) if q8 > q else vrows
            nt = jax.lax.broadcasted_iota(jnp.int32, (1, q8), 1)
            newpos = jnp.full((1, q8), 2**30, jnp.int32)
            for t, pt in enumerate(pos_list):
                newpos = jnp.where(nt == t, pt, newpos)
            rowpos_h = make_rowpos_h()
            live_new_h = (newpos <= rowpos_h) & (rowpos_h - newpos < c.window)
            live_new = jnp.concatenate([live_new_h, live_new_h], axis=0)
            s_own = jax.lax.dot_general(
                q_bf16,
                kn,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            p_own = jnp.exp2(jnp.where(live_new, s_own, NEG))
            if fuse_own_xlu:
                lsum_tot = jnp.sum(
                    lsum + jnp.pad(p_own, ((0, 0), (0, LANE - q8))),
                    axis=1,
                    keepdims=True,
                )
            else:
                lsum_tot = lsum_f + jnp.sum(p_own, axis=1, keepdims=True)
            dpv_own = jax.lax.dot_general(
                p_own.astype(jnp.bfloat16),
                vn,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            acc_pk = acc_pk + pack_heads(dpv_own)
        res_pk = acc_pk / jnp.maximum(pack_heads(lsum_tot), jnp.float32(1e-30))
        # Direct scatter in (h, gi, t) order: zero attn_stage round-trip.
        out_all = jnp.concatenate(
            [res_pk[gi * q : (gi + 1) * q, :hd] for gi in range(g)]
            + [res_pk[gi * q : (gi + 1) * q, hd:] for gi in range(g)],
            axis=1,
        )  # [q, q_dim]
        if c.n_req == 1 and k.R == 8:
            S["attn_buf"][...] = (
                out_all
                if q == 8
                else jnp.concatenate(
                    [out_all, jnp.zeros((8 - q, c.q_dim), jnp.float32)], axis=0
                )
            )
        elif q % 8 == 0:
            S["attn_buf"][pl.ds(pl.multiple_of(r0, 8), q), :] = out_all
        elif q == 4 and k.R % 8 == 0:

            def _store_even():
                S["attn_buf"][pl.ds(r8, 8), :] = jnp.concatenate(
                    [out_all, jnp.zeros_like(out_all)], axis=0
                )

            def _store_odd():
                prev8 = S["attn_buf"][pl.ds(r8, 8), :]
                S["attn_buf"][pl.ds(r8, 8), :] = jnp.concatenate(
                    [prev8[:4, :], out_all], axis=0
                )

            jax.lax.cond(is_hi4, _store_odd, _store_even)
        else:
            for t in range(q):
                S["attn_buf"][pl.ds(r0 + t, 1), :] = out_all[t : t + 1, :]


def _request_swa_quad_body(
    k: KernelCtx,
    geo,
    l,
    j0,
    n_req_live,
    *,
    skip_prefetch: bool = False,
    return_handled: bool = False,
):
    """4-request quad SAL-FP8 SWA step for ``q == 4`` (``[j0, j0 + 4)``).

    Waits all 16 prefetched window chunks at cycle 0, then executes 32 direct
    ``[64, 128] @ [128, 256]`` QK + ``[64, 256] @ [256, 128]`` PV sub-tiles in one
    barrier-free block with zero ``q2_blk`` zero-padding, pure-register chunk state
    (0 spills), overlapped per-request ``own_rows``, and merged 8-vrot ``[8, 1024]``
    ``attn_buf`` stores per pair.

    Args:
        k: KernelCtx for the active decode step.
        geo: SWA layer geometry (chunk pages, ring depth).
        l: Layer index.
        j0: First request index of the quad (must be even so ``r0 = j0 * 4`` is 8-row aligned).
        n_req_live: Number of live requests in the current step.
        skip_prefetch: When True, omit lookahead KV DMA issue (caller handles prefetch).
        return_handled: When True, omit the 4-single fallback and return a bool indicating
            whether the fast 4-chunk or 5-chunk quad path executed.
    """
    S = k.S
    c = k.c
    g = k.g
    hd = k.hd
    hkv = k.hkv
    pos_ref = k.pos_ref
    ps = k.ps
    q = k.q
    KR_g, cpt_g = geo.kr, geo.cp * ps
    qg = q * g
    w_hd = hd // c.sal_pack
    cpt_shift = cpt_g.bit_length() - 1
    kr_mask = KR_g - 1
    er_mask = (KR_g // 2) - 1
    f_sub = c.chunk_pages // geo.cp
    use_kv_fp8 = c.kv_ring_fp8
    flat_swa_ring = bool(
        use_kv_fp8
        and cpt_g == 512
        and f_sub == 2
        and c.chunk_pages % geo.cp == 0
        and KR_g == c.kv_ring * f_sub
    )
    if use_kv_fp8:
        kv_chunk_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(c.kv_ring, c.chunk_pages * ps // LANE, c.sal_words, LANE)
        )
        kv_swa_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(KR_g, cpt_g // LANE, c.sal_words, LANE)
            if flat_swa_ring
            else None
        )
    else:
        kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
        w13_kv = (
            S["w13"].at[pl.ds(0, kv_slots)]
            if kv_slots < S["w13"].shape[0]
            else S["w13"]
        )
        n_ring_chunks = math.prod(w13_kv.shape) // (c.sal_words * c.chunk_pages * ps)
        kv_ring_swa = w13_kv.reshape(n_ring_chunks, c.sal_words, c.chunk_pages * ps)
        kv_swa_u32 = None
    W = _swa_ring_stride(k, geo)
    pre_g = KR_g // W

    # Prologue already issued [0..pre_g); at j0 >= 4, requests [0..j0) are consumed,
    # so issuing [j0 + pre_g - 4, min(j0 + pre_g, n_req_live)) keeps <= pre_g * W <= KR_g slots live.
    if (not skip_prefetch) and c.n_req > pre_g:

        @pl.when((j0 >= 4) & (j0 + pre_g - 4 < n_req_live))
        def _():
            with _scope("kv_prologue"):
                _swa_issue_requests(
                    k, geo, l, j0 + pre_g - 4, jnp.minimum(j0 + pre_g, n_req_live)
                )

    r0 = pl.multiple_of(j0 * 4, 8)
    r0_hi = pl.multiple_of(r0 + 8, 8)
    has_u3 = (j0 + 3) < n_req_live
    js = (j0, j0 + 1, j0 + 2, jnp.where(has_u3, j0 + 3, j0 + 2))
    if k.swa_meta_ok:
        first_chs = tuple(S["swa_meta"][jj] for jj in js)
        nchs = tuple(S["swa_meta"][c.n_req + jj] for jj in js)
        f4_01 = jnp.bitwise_and(
            S["swa_meta"][2 * c.n_req + js[0]], S["swa_meta"][2 * c.n_req + js[1]]
        )
        f4_23 = jnp.bitwise_and(
            S["swa_meta"][2 * c.n_req + js[2]], S["swa_meta"][2 * c.n_req + js[3]]
        )
        f4_all = jnp.bitwise_and(f4_01, f4_23)
        all4_fast_4 = jnp.bitwise_and(f4_all, 1) != 0
        all4_fast_45 = jnp.bitwise_and(f4_all, 2) != 0
        for nch_u in nchs:
            all4_fast_45 = all4_fast_45 & (jax.lax.shift_right_logical(nch_u, 1) == 2)
        has_ch4s = tuple(nch_u == 5 for nch_u in nchs)
        all4_has_ch4 = has_ch4s[0] & has_ch4s[1] & has_ch4s[2] & has_ch4s[3]
    else:
        first_chs_l = []
        has_ch4_l = []
        all4_fast_4 = jnp.bool_(True)
        all4_fast_45 = jnp.bool_(True)
        for jj in js:
            r_jj = jj * 4
            p_lo_jj = pos_ref[r_jj]
            fch = jax.lax.shift_right_logical(
                jnp.maximum(p_lo_jj - c.window + 1, 0), cpt_shift
            )
            lch = jax.lax.shift_right_logical(jnp.maximum(p_lo_jj - 1, 0), cpt_shift)
            nch = jnp.where(
                jnp.logical_and(r_jj < k.n_live, p_lo_jj > 0), lch - fch + 1, 0
            )
            first_chs_l.append(fch)
            has_ch4_l.append(nch == 5)
            plist = [pos_ref[r_jj + t] for t in range(4)]
            mn = plist[0]
            mx = plist[0]
            for pt in plist[1:]:
                mn = jnp.minimum(mn, pt)
                mx = jnp.maximum(mx, pt)
            cf = jax.lax.shift_right_logical(
                jnp.maximum(mx - c.window + 1, 0) + (cpt_g - 1), cpt_shift
            )
            ce = jax.lax.shift_right_logical(
                jnp.maximum(jnp.minimum(p_lo_jj, mn), 0), cpt_shift
            )
            clo = jnp.clip(cf - fch, 0, nch)
            chi = jnp.clip(ce - fch, clo, nch)
            prefix_ok = (clo == 1) & (chi == 4)
            all4_fast_4 = all4_fast_4 & prefix_ok & (nch == 4)
            all4_fast_45 = all4_fast_45 & prefix_ok & ((nch == 4) | (nch == 5))
        first_chs = tuple(first_chs_l)
        has_ch4s = tuple(has_ch4_l)
        all4_has_ch4 = has_ch4s[0] & has_ch4s[1] & has_ch4s[2] & has_ch4s[3]

    def _fallback_four_singles():
        def _one(u, carry):
            _request_swa_attention_body(
                k, geo, l, j0 + u, n_req_live, skip_prefetch=True
            )
            return carry

        jax.lax.fori_loop(0, jnp.minimum(jnp.int32(4), n_req_live - j0), _one, 0)

    col_qg = jax.lax.broadcasted_iota(jnp.int32, (qg, LANE), 1)
    h0_mask = col_qg < hd

    def pack_heads(x):
        return jnp.where(h0_mask, x[:qg], x[qg:])

    def sal_k_e(e, l0, nl):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds(2 * h * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds(2 * h * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_e(e, l0, nl):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds((2 * h + 1) * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds((2 * h + 1) * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_k_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds(2 * h * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds((2 * h + 1) * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def wait_flat_slot(slot):
        r = kv_swa_u32.at[slot]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def wait_eh(e, half_off, slot):
        if use_kv_fp8:
            r = kv_chunk_u32.at[e, pl.ds(half_off // LANE, cpt_g // LANE)]
        else:
            r = kv_ring_swa.at[e, :, pl.ds(half_off, cpt_g)]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def _rowpos(plist):
        pq_ = jnp.concatenate([jnp.broadcast_to(pt, (1, 1)) for pt in plist], axis=0)
        rh = jnp.concatenate([pq_] * g, axis=0)
        return jnp.concatenate([rh, rh], axis=0)

    def _build_q_m(qr):
        z_qg = jnp.zeros((qg, hd), qr.dtype)
        qh0 = jnp.concatenate(
            [qr[:, gi * hd : (gi + 1) * hd] for gi in range(g)], axis=0
        )
        qh1 = jnp.concatenate(
            [qr[:, (g + gi) * hd : (g + gi + 1) * hd] for gi in range(g)], axis=0
        )
        return jnp.concatenate(
            [
                jnp.concatenate([qh0, z_qg], axis=1),
                jnp.concatenate([z_qg, qh1], axis=1),
            ],
            axis=0,
        ).astype(jnp.bfloat16)

    def _run_quad_q4(nc: int):
        """Barrier-free 4-request SWA quad for ``nc == 4`` (aligned) or ``nc == 5`` (live).

        For ``window == 2048`` and ``cpt_g == 512``, consecutive positions
        ``[p, p+1, p+2, p+3]`` have ``n_ch == 4`` only when ``p % 512 == 0``, while
        ``508 / 512`` (99.2%) of live decode positions have ``n_ch == 5`` with clean
        interior ``[1, 4)``. ``nc == 5`` keeps all 4 requests in one Depth-2 pipeline,
        waits the already-prefetched 5th chunk at ring slot ``(j * W + 4) & kr_mask``,
        applies the full single-request mask to ``loc == 4`` before FP32 ``exp2``,
        and aligns ``u_hi``'s own-row lane sums into lanes ``0..3`` for single-equivalent
        rounding. ``nc == 4`` preserves the existing 4-chunk lowering verbatim.
        """
        sbases = tuple(jnp.bitwise_and(jj * W, kr_mask) for jj in js)
        if flat_swa_ring:
            slots_raw = tuple(
                tuple(jnp.bitwise_and(sbases[u] + loc, kr_mask) for loc in range(nc))
                for u in range(4)
            )
            with _scope("kv_wait"):
                for u in range(3):
                    for loc in range(min(nc, 4)):
                        wait_flat_slot(slots_raw[u][loc])

                @pl.when(has_u3)
                def _wait_u3():
                    for loc in range(min(nc, 4)):
                        wait_flat_slot(slots_raw[3][loc])

                if nc == 5:

                    def _wait_all_ch4():
                        for u in range(3):
                            wait_flat_slot(slots_raw[u][4])
                        pl.when(has_u3)(lambda: wait_flat_slot(slots_raw[3][4]))

                    def _wait_some_ch4():
                        for u in range(3):
                            pl.when(has_ch4s[u])(
                                lambda sl=slots_raw[u][4]: wait_flat_slot(sl)
                            )
                        pl.when(has_u3 & has_ch4s[3])(
                            lambda: wait_flat_slot(slots_raw[3][4])
                        )

                    jax.lax.cond(all4_has_ch4, _wait_all_ch4, _wait_some_ch4)

            # When n_ch == 4 (p_lo % 512 == 0), chunk 4 was not prefetched; redirect
            # loc == 4 to already-waited live slot 3 (all 512 cols are masked to NEG,
            # giving exp2(NEG) == 0.0 and bit-exact 0.0 PV contribution).
            slots_u = tuple(
                tuple(
                    (
                        jnp.where(has_ch4s[u], slots_raw[u][4], slots_raw[u][3])
                        if loc == 4
                        else slots_raw[u][loc]
                    )
                    for loc in range(nc)
                )
                for u in range(4)
            )
            chunks = tuple(
                (slots_u[u][loc], 0, loc == 0, u, loc)
                for u in range(4)
                for loc in range(nc)
            )
        else:
            e0s = tuple(jax.lax.shift_right_logical(sb, 1) for sb in sbases)
            e1s = tuple(jnp.bitwise_and(e0 + 1, er_mask) for e0 in e0s)
            s2s = tuple(jax.lax.shift_left(e1, 1) for e1 in e1s)
            if nc == 5:
                e2s_raw = tuple(jnp.bitwise_and(e0 + 2, er_mask) for e0 in e0s)
                s4s = tuple(jax.lax.shift_left(e2, 1) for e2 in e2s_raw)
                e2s = tuple(
                    jnp.where(has_ch4s[u], e2s_raw[u], e1s[u]) for u in range(4)
                )
            else:
                e2s_raw = ()
                e2s = ()
                s4s = ()

            # Wait all prefetched window chunks at cycle 0 so all 4 requests' QK/PV/
            # softmax/own_rows/epilogues form ONE barrier-free scheduling region.
            # When has_u3 is False (remainder-3 tail, e.g., bs=11/15), lane 3 aliases
            # lane 2's already-waited ring slot — skip waiting lane 3's semaphore to
            # avoid double-decrementing the same DMA semaphore.
            with _scope("kv_wait"):
                for u in range(3):
                    wait_eh(e0s[u], 0, sbases[u])
                    wait_eh(e0s[u], 512, sbases[u] + 1)
                    wait_eh(e1s[u], 0, s2s[u])
                    wait_eh(e1s[u], 512, s2s[u] + 1)
                    if nc == 5:
                        pl.when(has_ch4s[u])(
                            lambda e=e2s_raw[u], s=s4s[u]: wait_eh(e, 0, s)
                        )

                @pl.when(has_u3)
                def _wait_u3():
                    wait_eh(e0s[3], 0, sbases[3])
                    wait_eh(e0s[3], 512, sbases[3] + 1)
                    wait_eh(e1s[3], 0, s2s[3])
                    wait_eh(e1s[3], 512, s2s[3] + 1)
                    if nc == 5:
                        pl.when(has_ch4s[3])(lambda: wait_eh(e2s_raw[3], 0, s4s[3]))

            def _chunk_entry(u: int, loc: int):
                if loc < 2:
                    return e0s[u]
                if loc < 4:
                    return e1s[u]
                return e2s[u]

            chunks = tuple(
                (_chunk_entry(u, loc), (loc % 2) * 512, loc == 0, u, loc)
                for u in range(4)
                for loc in range(nc)
            )

        M_q = hkv * qg  # 64
        col_512 = jax.lax.broadcasted_iota(jnp.int32, (1, 512), 1)
        nt8 = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)
        # Single-slot w2 refs (zero multi-slot reshape):
        #   w2_pb [128, >=1792] bf16:
        #     cols [0:512], [512:1024], [1024:1536] -> 3-slot ping-pong P [64, 512]
        #     cols [1536:1664] -> stashed q0 (rows 0:64) and q1 (rows 64:128)
        #     cols [1664:1792] -> stashed q2 (rows 0:64) and q3 (rows 64:128)
        #   w2_ls [64, >=1024] f32:
        #     cols [u*128:(u+1)*128]         -> finished lsum [64, 128] for req u
        #     cols [(4+u)*128:(5+u)*128]     -> finished acc [32, 128] for req u (rows 0:32)
        w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
        w2_ls = S["w2"].at[1].bitcast(jnp.float32)

        c0_bs = tuple(first_chs[u] * cpt_g for u in range(4))
        plists = tuple([pos_ref[js[u] * 4 + t] for t in range(4)] for u in range(4))

        def qk_512_w2(t, q_cur, lsum, win_lo=None):
            entry, l0, win_mask, req_u, loc = chunks[t]
            k_sub = sal_k_slot(entry) if flat_swa_ring else sal_k_e(entry, l0, 512)
            with _scope("qk"):
                s_ = jax.lax.dot_general(
                    q_cur,
                    k_sub,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if win_mask:
                    s_ = jnp.where(col_512 + c0_bs[req_u] >= win_lo, s_, NEG)
                elif loc == 4:
                    # clean_lo == 1 guarantees every key in chunk 4 is strictly
                    # inside the lower window bound for all rows.
                    kp = col_512 + (c0_bs[req_u] + 4 * cpt_g)
                    rp = _rowpos(plists[req_u])
                    live = kp <= jnp.minimum(plists[req_u][0] - 1, rp)
                    s_ = jnp.where(live, s_, NEG)
            with _scope("softmax"):
                pe = jnp.exp2(s_)
                lp = (pe[:, :LANE] + pe[:, LANE : 2 * LANE]) + (
                    pe[:, 2 * LANE : 3 * LANE] + pe[:, 3 * LANE :]
                )
                lsum = lp if lsum is None else lsum + lp
                w2_pb[pl.ds(0, M_q), pl.ds((t % 3) * 512, 512)] = pe.astype(
                    jnp.bfloat16
                )
            return lsum

        def pv_512_w2(t, ac):
            entry, l0, _, _, loc = chunks[t]
            pb_ = w2_pb[pl.ds(0, M_q), pl.ds((t % 3) * 512, 512)]
            v_sub = sal_v_slot(entry) if flat_swa_ring else sal_v_e(entry, l0, 512)
            with _scope("pv"):
                dpv = jax.lax.dot_general(
                    pb_,
                    v_sub,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pk = pack_heads(dpv)
            return pk if loc == 0 else ac + pk

        def _own_pair_compute_to_w2(
            r_pair, q_col, u_lo, u_hi, den_col: int, dpv_hi_to_ac: bool
        ):
            # Compute own_rows MXU dots + lsum reduction and park compact outputs
            # directly in free w2_ls columns (cols 8..10 of 14 available): zero
            # VREGs stay live across subsequent QK/PV steps (eliminates regalloc spills).
            with _scope("own_rows"):
                q_both = w2_pb[pl.ds(0, 2 * M_q), pl.ds(q_col, LANE)]  # [128, 128]
                k8 = S["kb_s"][pl.ds(r_pair, 8), :].astype(jnp.bfloat16)
                v8 = S["vb_s"][pl.ds(r_pair, 8), :].astype(jnp.bfloat16)
                s_own = jax.lax.dot_general(
                    q_both,
                    k8,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                rp_lo = _rowpos(plists[u_lo])
                rp_hi = _rowpos(plists[u_hi])
                np_lo = jnp.full((1, 8), 2**30, jnp.int32)
                np_hi = jnp.full((1, 8), 2**30, jnp.int32)
                for t, pt in enumerate(plists[u_lo]):
                    np_lo = jnp.where(nt8 == t, pt, np_lo)
                for t, pt in enumerate(plists[u_hi]):
                    np_hi = jnp.where(nt8 == (4 + t), pt, np_hi)
                live_lo = (nt8 < 4) & (np_lo <= rp_lo) & (rp_lo - np_lo < c.window)
                live_hi = (nt8 >= 4) & (np_hi <= rp_hi) & (rp_hi - np_hi < c.window)
                p_own = jnp.exp2(
                    jnp.where(jnp.concatenate([live_lo, live_hi], axis=0), s_own, NEG)
                )
                dpv_own = jax.lax.dot_general(
                    p_own.astype(jnp.bfloat16),
                    v8,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                ls_both = jnp.concatenate(
                    [
                        w2_ls[pl.ds(0, M_q), pl.ds(u_lo * LANE, LANE)],
                        w2_ls[pl.ds(0, M_q), pl.ds(u_hi * LANE, LANE)],
                    ],
                    axis=0,
                )
                if nc == 5:
                    # Place u_hi's own probabilities in lanes 0..3 (matching single-request
                    # SWA) before summing into ls_both so rounding matches singles.
                    p_own_sum = jnp.concatenate(
                        [p_own[:M_q, :4], p_own[M_q:, 4:]], axis=0
                    )
                    ls_tot = jnp.sum(
                        ls_both + jnp.pad(p_own_sum, ((0, 0), (0, LANE - 4))),
                        axis=1,
                        keepdims=True,
                    )
                else:
                    ls_tot = jnp.sum(
                        ls_both + jnp.pad(p_own, ((0, 0), (0, LANE - 8))),
                        axis=1,
                        keepdims=True,
                    )
                den_lo = jnp.maximum(pack_heads(ls_tot[:M_q]), jnp.float32(1e-30))
                den_hi = jnp.maximum(pack_heads(ls_tot[M_q:]), jnp.float32(1e-30))
                w2_ls[pl.ds(0, 2 * qg), pl.ds(den_col * LANE, LANE)] = jnp.concatenate(
                    [den_lo, den_hi], axis=0
                )
                w2_ls[pl.ds(0, qg), pl.ds((4 + u_lo) * LANE, LANE)] = w2_ls[
                    pl.ds(0, qg), pl.ds((4 + u_lo) * LANE, LANE)
                ] + pack_heads(dpv_own[:M_q])
                dpv_hi_pk = pack_heads(dpv_own[M_q:])
                if dpv_hi_to_ac:
                    w2_ls[pl.ds(0, qg), pl.ds((4 + u_hi) * LANE, LANE)] = (
                        w2_ls[pl.ds(0, qg), pl.ds((4 + u_hi) * LANE, LANE)] + dpv_hi_pk
                    )
                else:
                    w2_ls[pl.ds(0, qg), pl.ds(10 * LANE, LANE)] = dpv_hi_pk

        def _own_pair_finish_from_w2(
            r_pair,
            u_lo,
            u_hi,
            den_col: int,
            ac_hi_reg=None,
            dpv_hi_col: int | None = None,
            mask_hi=None,
        ):
            with _scope("own_rows"):
                ac_lo = w2_ls[pl.ds(0, qg), pl.ds((4 + u_lo) * LANE, LANE)]
                if ac_hi_reg is not None:
                    ac_hi = (
                        ac_hi_reg + w2_ls[pl.ds(0, qg), pl.ds(dpv_hi_col * LANE, LANE)]
                    )
                else:
                    ac_hi = w2_ls[pl.ds(0, qg), pl.ds((4 + u_hi) * LANE, LANE)]
                den_both = w2_ls[pl.ds(0, 2 * qg), pl.ds(den_col * LANE, LANE)]
                res_lo = ac_lo / den_both[:qg]
                res_hi = ac_hi / den_both[qg:]
                if mask_hi is not None:
                    res_hi = jnp.where(mask_hi, res_hi, jnp.zeros_like(res_hi))
                cols_h0 = []
                cols_h1 = []
                for k_h in range(g // 2):
                    r0_k = res_lo[8 * k_h : 8 * (k_h + 1), :]
                    r1_k = res_hi[8 * k_h : 8 * (k_h + 1), :]
                    a_k = jnp.concatenate([r0_k[:4, :], r1_k[:4, :]], axis=0)
                    b_k = jnp.concatenate([r0_k[4:, :], r1_k[4:, :]], axis=0)
                    cols_h0.append(jnp.concatenate([a_k[:, :hd], b_k[:, :hd]], axis=1))
                    cols_h1.append(jnp.concatenate([a_k[:, hd:], b_k[:, hd:]], axis=1))
                S["attn_buf"][pl.ds(r_pair, 8), :] = jnp.concatenate(
                    cols_h0 + cols_h1, axis=1
                )

        # Continuous (4 * nc)-stage Depth-2 pipeline across all 4 requests: zero RAW/WAR
        # hazards, zero request-boundary bubbles, active q/ls/ac stay in registers.
        # Pair (0, 1) own_rows compute runs at t == 3*nc where both q_cur and ls_cur are
        # dead (60 free VREGs) and parks compact outputs in w2_ls; Pair (2, 3) compute
        # overlaps the single final PV chunk; both finishes run post-loop (zero spills).
        n_steps = 4 * nc
        with _scope("chunk_loop"):
            qblk8_lo = S["qn_s"][pl.ds(r0, 8), :] * jnp.float32(c.attn_scale * LOG2E)
            q_cur = _build_q_m(qblk8_lo[:4])
            q1_init = _build_q_m(qblk8_lo[4:])
            w2_pb[pl.ds(0, M_q), pl.ds(1536, LANE)] = q_cur
            w2_pb[pl.ds(M_q, M_q), pl.ds(1536, LANE)] = q1_init

            ls_cur = qk_512_w2(0, q_cur, None, _rowpos(plists[0]) - (c.window - 1))
            ls_cur = qk_512_w2(1, q_cur, ls_cur)
            ac_cur = None
            for t in range(2, n_steps):
                pv_t = t - 2
                pu = pv_t // nc
                ac_cur = pv_512_w2(pv_t, ac_cur)
                if pv_t % nc == nc - 1:
                    w2_ls[pl.ds(0, qg), pl.ds((4 + pu) * LANE, LANE)] = ac_cur
                qu = t // nc
                if t == nc:
                    q_cur = w2_pb[pl.ds(M_q, M_q), pl.ds(1536, LANE)]
                elif t == 2 * nc:
                    qblk8_hi = S["qn_s"][pl.ds(r0_hi, 8), :] * jnp.float32(
                        c.attn_scale * LOG2E
                    )
                    q_cur = _build_q_m(qblk8_hi[:4])
                    q3_init = _build_q_m(qblk8_hi[4:])
                    w2_pb[pl.ds(0, M_q), pl.ds(1664, LANE)] = q_cur
                    w2_pb[pl.ds(M_q, M_q), pl.ds(1664, LANE)] = q3_init
                elif t == 3 * nc:
                    # q_cur (req 2) and ls_cur (req 2) are both dead here while ls0, ls1,
                    # ac0, ac1 are already in w2_ls: compute Pair (0, 1) with ~60 free VREGs.
                    _own_pair_compute_to_w2(
                        r0, 1536, 0, 1, den_col=8, dpv_hi_to_ac=True
                    )
                    q_cur = w2_pb[pl.ds(M_q, M_q), pl.ds(1664, LANE)]
                w_lo = (_rowpos(plists[qu]) - (c.window - 1)) if (t % nc == 0) else None
                ls_cur = qk_512_w2(t, q_cur, None if t % nc == 0 else ls_cur, w_lo)
                if t % nc == nc - 1:
                    w2_ls[pl.ds(0, M_q), pl.ds(qu * LANE, LANE)] = ls_cur
            ac_cur = pv_512_w2(n_steps - 2, ac_cur)
            _own_pair_compute_to_w2(r0_hi, 1664, 2, 3, den_col=9, dpv_hi_to_ac=False)
            ac_cur = pv_512_w2(n_steps - 1, ac_cur)
        _own_pair_finish_from_w2(r0, 0, 1, den_col=8)
        _own_pair_finish_from_w2(
            r0_hi, 2, 3, den_col=9, ac_hi_reg=ac_cur, dpv_hi_col=10, mask_hi=has_u3
        )

    if return_handled:

        def _run_quad_ret(nc: int):
            _run_quad_q4(nc)
            return jnp.bool_(True)

        if W >= 5:
            return jax.lax.cond(
                all4_fast_45,
                lambda: _run_quad_ret(5),
                lambda: jnp.bool_(False),
            )
        return jax.lax.cond(
            all4_fast_4, lambda: _run_quad_ret(4), lambda: jnp.bool_(False)
        )

    if W >= 5:
        jax.lax.cond(all4_fast_45, lambda: _run_quad_q4(5), _fallback_four_singles)
    else:
        jax.lax.cond(all4_fast_4, lambda: _run_quad_q4(4), _fallback_four_singles)


def _request_swa_pair_body(
    k: KernelCtx,
    geo,
    l,
    j0,
    n_req_live,
    *,
    skip_prefetch: bool = False,
    return_handled: bool = False,
):
    """Paired 2-request SAL-FP8 SWA step for adjacent requests ``(j0, j0 + 1)``.

    Uses layer-invariant SMEM ``swa_meta``, batched 4-request (2-pair) prefetch per 46-way
    KV dispatch walk (with 8-request pre-``qkvg`` prologue), contiguous ``S["kv_chunk"]``
    ``dma.hbm_to_vmem`` when ``c.kv_ring_fp8`` is active, and barrier-free spill-free
    16-stage ``q == 8`` execution (with ``q_cur`` and dual ``ac_e, ac_o`` in registers and
    single-slot ``w2`` backing for ``pb`` and row-split ``lsum``).

    Args:
        k: KernelCtx for the active decode/verify step.
        geo: SWA layer geometry (chunk pages, ring depth).
        l: Layer index.
        j0: First request index of the pair (must be even so ``r0 = j0 * q`` is 8-row aligned).
        n_req_live: Number of live requests in the current step.
        skip_prefetch: When True, skip issuing lookahead KV DMAs (used for quad-loop tail
            requests whose windows were already prefetched by the prologue or prior quad).
        return_handled: When True, omit the 2-single fallback and return a bool indicating
            whether the fast paired path executed.
    """
    S = k.S
    c = k.c
    g = k.g
    hd = k.hd
    hkv = k.hkv
    pos_ref = k.pos_ref
    ps = k.ps
    q = k.q
    KR_g, cpt_g = geo.kr, geo.cp * ps
    qg = q * g
    M = hkv * qg
    w_hd = hd // c.sal_pack
    cpt_shift = cpt_g.bit_length() - 1
    kr_mask = KR_g - 1
    er_mask = (KR_g // 2) - 1
    f_sub = c.chunk_pages // geo.cp
    use_kv_fp8 = c.kv_ring_fp8
    flat_swa_ring = bool(
        use_kv_fp8
        and cpt_g == 512
        and f_sub == 2
        and c.chunk_pages % geo.cp == 0
        and KR_g == c.kv_ring * f_sub
    )
    if use_kv_fp8:
        kv_chunk_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(c.kv_ring, c.chunk_pages * ps // LANE, c.sal_words, LANE)
        )
        kv_swa_u32 = (
            S["kv_chunk"]
            .bitcast(jnp.uint32)
            .reshape(KR_g, cpt_g // LANE, c.sal_words, LANE)
            if flat_swa_ring
            else None
        )
    else:
        kv_slots = (c.kv_ring_depth or c.expert_depth) + 1
        w13_kv = (
            S["w13"].at[pl.ds(0, kv_slots)]
            if kv_slots < S["w13"].shape[0]
            else S["w13"]
        )
        n_ring_chunks = math.prod(w13_kv.shape) // (c.sal_words * c.chunk_pages * ps)
        kv_ring_swa = w13_kv.reshape(n_ring_chunks, c.sal_words, c.chunk_pages * ps)
        kv_swa_u32 = None
    W = _swa_ring_stride(k, geo)

    j1 = j0 + 1
    sbase0 = jnp.bitwise_and(j0 * W, kr_mask)
    sbase1 = jnp.bitwise_and(j1 * W, kr_mask)

    if not skip_prefetch:
        pre_g = (KR_g // W) if _use_swa_4req(k, geo) else (8 if 8 * W <= KR_g else 2)
        if pre_g >= 8:
            if c.n_req > pre_g:

                @pl.when(
                    (j0 >= 4)
                    & (jnp.bitwise_and(j0, 3) == 0)
                    & (j0 + pre_g - 4 < n_req_live)
                )
                def _():
                    with _scope("kv_prologue"):
                        _swa_issue_requests(
                            k,
                            geo,
                            l,
                            j0 + pre_g - 4,
                            jnp.minimum(j0 + pre_g, n_req_live),
                        )

        else:

            @pl.when(j0 + 2 < n_req_live)
            def _():
                with _scope("kv_prologue"):
                    _swa_issue_requests(
                        k, geo, l, j0 + 2, jnp.minimum(j0 + 4, n_req_live)
                    )

    r0 = pl.multiple_of(j0 * q, 8)  # j0 is even and q in (4, 8) -> multiple of 8!
    r0_hi = pl.multiple_of(r0 + 8, 8) if q == 8 else r0 + q
    if k.swa_meta_ok:
        first_ch0 = S["swa_meta"][j0]
        first_ch1 = S["swa_meta"][j1]
        n_ch0 = S["swa_meta"][c.n_req + j0]
        n_ch1 = S["swa_meta"][c.n_req + j1]
        f4_both = jnp.bitwise_and(
            S["swa_meta"][2 * c.n_req + j0], S["swa_meta"][2 * c.n_req + j1]
        )
        both_fast_4 = jnp.bitwise_and(f4_both, 1) != 0
        both_fast_45 = (
            (jnp.bitwise_and(f4_both, 2) != 0)
            & ((n_ch0 == 4) | (n_ch0 == 5))
            & ((n_ch1 == 4) | (n_ch1 == 5))
        )
        has_ch4_p = (n_ch0 == 5, n_ch1 == 5)
    else:

        def _swa_geom(jj):
            r_jj = jj * q
            p_lo_jj = pos_ref[r_jj]
            first_tok_jj = jnp.maximum(p_lo_jj - c.window + 1, 0)
            first_ch_jj = jax.lax.shift_right_logical(first_tok_jj, cpt_shift)
            last_ch_jj = jax.lax.shift_right_logical(
                jnp.maximum(p_lo_jj - 1, 0), cpt_shift
            )
            n_ch_jj = jnp.where(
                jnp.logical_and(r_jj < k.n_live, p_lo_jj > 0),
                last_ch_jj - first_ch_jj + 1,
                0,
            )
            return p_lo_jj, first_ch_jj, n_ch_jj

        def _clean_bounds(r_start, p_lo_r, first_ch_r, n_ch_r):
            plist = [pos_ref[r_start + t] for t in range(q)]
            mn = plist[0]
            mx = plist[0]
            for pt in plist[1:]:
                mn = jnp.minimum(mn, pt)
                mx = jnp.maximum(mx, pt)
            cf = jax.lax.shift_right_logical(
                jnp.maximum(mx - c.window + 1, 0) + (cpt_g - 1), cpt_shift
            )
            ce = jax.lax.shift_right_logical(
                jnp.maximum(jnp.minimum(p_lo_r, mn), 0), cpt_shift
            )
            clo = jnp.clip(cf - first_ch_r, 0, n_ch_r)
            chi = jnp.clip(ce - first_ch_r, clo, n_ch_r)
            return clo, chi

        p_lo0, first_ch0, n_ch0 = _swa_geom(j0)
        p_lo1, first_ch1, n_ch1 = _swa_geom(j1)
        clean_lo0, clean_hi0 = _clean_bounds(r0, p_lo0, first_ch0, n_ch0)
        clean_lo1, clean_hi1 = _clean_bounds(r0_hi, p_lo1, first_ch1, n_ch1)
        both_prefix = (
            (clean_lo0 == 1) & (clean_hi0 == 4) & (clean_lo1 == 1) & (clean_hi1 == 4)
        )
        both_fast_4 = both_prefix & (n_ch0 == 4) & (n_ch1 == 4)
        both_fast_45 = (
            both_prefix & ((n_ch0 == 4) | (n_ch0 == 5)) & ((n_ch1 == 4) | (n_ch1 == 5))
        )
        has_ch4_p = (n_ch0 == 5, n_ch1 == 5)

    def _fallback_two_singles():
        def _one(u, carry):
            _request_swa_attention_body(
                k, geo, l, j0 + u, n_req_live, skip_prefetch=True
            )
            return carry

        jax.lax.fori_loop(0, 2, _one, 0)

    col_qg = jax.lax.broadcasted_iota(jnp.int32, (qg, LANE), 1)
    h0_mask = col_qg < hd

    def pack_heads(x):
        return jnp.where(h0_mask, x[:qg], x[qg:])

    def sal_k_e(e, l0, nl):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds(2 * h * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds(2 * h * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_e(e, l0, nl):
        with _scope("kv_unpack"):
            if use_kv_fp8:
                lt0 = l0 // LANE
                n_lt = nl // LANE
                return jnp.concatenate(
                    [
                        jnp.concatenate(
                            [
                                pltpu.bitcast(
                                    kv_chunk_u32[
                                        e, lt0 + t, pl.ds((2 * h + 1) * w_hd, w_hd), :
                                    ],
                                    c.kv_dtype,
                                )
                                for t in range(n_lt)
                            ],
                            axis=1,
                        )
                        for h in range(hkv)
                    ],
                    axis=0,
                )
            return jnp.concatenate(
                [
                    pltpu.bitcast(
                        kv_ring_swa[e, pl.ds((2 * h + 1) * w_hd, w_hd), pl.ds(l0, nl)],
                        c.kv_dtype,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_k_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds(2 * h * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def sal_v_slot(slot):
        with _scope("kv_unpack"):
            return jnp.concatenate(
                [
                    jnp.concatenate(
                        [
                            pltpu.bitcast(
                                kv_swa_u32[slot, t, pl.ds((2 * h + 1) * w_hd, w_hd), :],
                                c.kv_dtype,
                            )
                            for t in range(cpt_g // LANE)
                        ],
                        axis=1,
                    )
                    for h in range(hkv)
                ],
                axis=0,
            )

    def wait_flat_slot(slot):
        r = kv_swa_u32.at[slot]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def wait_eh(e, half_off, slot):
        if use_kv_fp8:
            r = kv_chunk_u32.at[e, pl.ds(half_off // LANE, cpt_g // LANE)]
        else:
            r = kv_ring_swa.at[e, :, pl.ds(half_off, cpt_g)]
        pltpu.make_async_copy(r, r, S["kv_chunk_sems"].at[slot]).wait()

    def _rowpos(plist):
        pq_ = jnp.concatenate([jnp.broadcast_to(pt, (1, 1)) for pt in plist], axis=0)
        rh = jnp.concatenate([pq_] * g, axis=0)
        return jnp.concatenate([rh, rh], axis=0)

    def _build_q_m(qr):
        z_qg = jnp.zeros((qg, hd), qr.dtype)
        qh0 = jnp.concatenate(
            [qr[:, gi * hd : (gi + 1) * hd] for gi in range(g)], axis=0
        )
        qh1 = jnp.concatenate(
            [qr[:, (g + gi) * hd : (g + gi + 1) * hd] for gi in range(g)], axis=0
        )
        return jnp.concatenate(
            [
                jnp.concatenate([qh0, z_qg], axis=1),
                jnp.concatenate([z_qg, qh1], axis=1),
            ],
            axis=0,
        ).astype(jnp.bfloat16)

    def _run_paired_q4(nc: int):
        """Barrier-free 2-request Depth-2 ``q == 4`` SWA body for ``nc in (4, 5)``.

        Uses 512-token QK/PV sub-tiles over single-slot ``w2_pb`` / ``w2_ls`` scratch
        (mirroring ``_run_quad_q4``) with joint 8-row ``own_rows`` overlapped against
        the final PV chunk and merged ``[8, 1024]`` ``attn_buf`` store. Eliminates the
        120-spill 256-token pair loop on ``bs = 10, 14`` (``rem == 2``).
        """
        sbases = (sbase0, sbase1)
        if flat_swa_ring:
            slots_raw = tuple(
                tuple(jnp.bitwise_and(sbases[u] + loc, kr_mask) for loc in range(nc))
                for u in range(2)
            )
            with _scope("kv_wait"):
                for u in range(2):
                    for loc in range(min(nc, 4)):
                        wait_flat_slot(slots_raw[u][loc])
                    if nc == 5:
                        pl.when(has_ch4_p[u])(
                            lambda sl=slots_raw[u][4]: wait_flat_slot(sl)
                        )
            slots_u = tuple(
                tuple(
                    (
                        jnp.where(has_ch4_p[u], slots_raw[u][4], slots_raw[u][3])
                        if loc == 4
                        else slots_raw[u][loc]
                    )
                    for loc in range(nc)
                )
                for u in range(2)
            )
            chunks = tuple(
                (slots_u[u][loc], 0, loc == 0, u, loc)
                for u in range(2)
                for loc in range(nc)
            )
        else:
            e0s = tuple(jax.lax.shift_right_logical(sb, 1) for sb in sbases)
            e1s = tuple(jnp.bitwise_and(e0 + 1, er_mask) for e0 in e0s)
            s2s = tuple(jax.lax.shift_left(e1, 1) for e1 in e1s)
            if nc == 5:
                e2s_raw = tuple(jnp.bitwise_and(e0 + 2, er_mask) for e0 in e0s)
                s4s = tuple(jax.lax.shift_left(e2, 1) for e2 in e2s_raw)
                e2s = tuple(
                    jnp.where(has_ch4_p[u], e2s_raw[u], e1s[u]) for u in range(2)
                )
            else:
                e2s_raw = ()
                e2s = ()
                s4s = ()
            with _scope("kv_wait"):
                for u in range(2):
                    wait_eh(e0s[u], 0, sbases[u])
                    wait_eh(e0s[u], 512, sbases[u] + 1)
                    wait_eh(e1s[u], 0, s2s[u])
                    wait_eh(e1s[u], 512, s2s[u] + 1)
                    if nc == 5:
                        pl.when(has_ch4_p[u])(
                            lambda e=e2s_raw[u], s=s4s[u]: wait_eh(e, 0, s)
                        )

            def _chunk_entry(u: int, loc: int):
                if loc < 2:
                    return e0s[u]
                if loc < 4:
                    return e1s[u]
                return e2s[u]

            chunks = tuple(
                (_chunk_entry(u, loc), (loc % 2) * 512, loc == 0, u, loc)
                for u in range(2)
                for loc in range(nc)
            )

        M_q = hkv * qg  # 64
        col_512 = jax.lax.broadcasted_iota(jnp.int32, (1, 512), 1)
        nt8 = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)
        # Single-slot w2 refs (0 extra VMEM):
        #   w2_pb [128, >=1664] bf16:
        #     cols [0:512], [512:1024], [1024:1536] -> 3-slot ping-pong P [64, 512]
        #     cols [1536:1664] -> stashed q0 (rows 0:64) and q1 (rows 64:128)
        #   w2_ls [64, >=640] f32:
        #     cols [0:128], [128:256] -> finished lsum [64, 128] for req 0, req 1
        #     cols [256:384]          -> finished acc [32, 128] for req 0
        #     cols [384:512]          -> den0 (rows 0:32) and den1 (rows 32:64)
        #     cols [512:640]          -> own_rows dpv_hi_pk [32, 128] for req 1
        w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
        w2_ls = S["w2"].at[1].bitcast(jnp.float32)

        c0_bs = (first_ch0 * cpt_g, first_ch1 * cpt_g)
        plists = (
            [pos_ref[r0 + t] for t in range(4)],
            [pos_ref[r0 + 4 + t] for t in range(4)],
        )

        def qk_512_w2(t, q_cur, lsum, win_lo=None):
            entry, l0, win_mask, req_u, loc = chunks[t]
            k_sub = sal_k_slot(entry) if flat_swa_ring else sal_k_e(entry, l0, 512)
            with _scope("qk"):
                s_ = jax.lax.dot_general(
                    q_cur,
                    k_sub,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                if win_mask:
                    s_ = jnp.where(col_512 + c0_bs[req_u] >= win_lo, s_, NEG)
                elif loc == 4:
                    # clean_lo == 1 guarantees every key in chunk 4 is strictly
                    # inside the lower window bound for all rows.
                    kp = col_512 + (c0_bs[req_u] + 4 * cpt_g)
                    rp = _rowpos(plists[req_u])
                    live = kp <= jnp.minimum(plists[req_u][0] - 1, rp)
                    s_ = jnp.where(live, s_, NEG)
            with _scope("softmax"):
                pe = jnp.exp2(s_)
                lp = (pe[:, :LANE] + pe[:, LANE : 2 * LANE]) + (
                    pe[:, 2 * LANE : 3 * LANE] + pe[:, 3 * LANE :]
                )
                lsum = lp if lsum is None else lsum + lp
                w2_pb[pl.ds(0, M_q), pl.ds((t % 3) * 512, 512)] = pe.astype(
                    jnp.bfloat16
                )
            return lsum

        def pv_512_w2(t, ac):
            entry, l0, _, _, loc = chunks[t]
            pb_ = w2_pb[pl.ds(0, M_q), pl.ds((t % 3) * 512, 512)]
            v_sub = sal_v_slot(entry) if flat_swa_ring else sal_v_e(entry, l0, 512)
            with _scope("pv"):
                dpv = jax.lax.dot_general(
                    pb_,
                    v_sub,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pk = pack_heads(dpv)
            return pk if loc == 0 else ac + pk

        def _own_pair_compute_to_w2():
            with _scope("own_rows"):
                q_both = w2_pb[pl.ds(0, 2 * M_q), pl.ds(1536, LANE)]  # [128, 128]
                k8 = S["kb_s"][pl.ds(r0, 8), :].astype(jnp.bfloat16)
                v8 = S["vb_s"][pl.ds(r0, 8), :].astype(jnp.bfloat16)
                s_own = jax.lax.dot_general(
                    q_both,
                    k8,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                rp_lo = _rowpos(plists[0])
                rp_hi = _rowpos(plists[1])
                np_lo = jnp.full((1, 8), 2**30, jnp.int32)
                np_hi = jnp.full((1, 8), 2**30, jnp.int32)
                for t, pt in enumerate(plists[0]):
                    np_lo = jnp.where(nt8 == t, pt, np_lo)
                for t, pt in enumerate(plists[1]):
                    np_hi = jnp.where(nt8 == (4 + t), pt, np_hi)
                live_lo = (nt8 < 4) & (np_lo <= rp_lo) & (rp_lo - np_lo < c.window)
                live_hi = (nt8 >= 4) & (np_hi <= rp_hi) & (rp_hi - np_hi < c.window)
                p_own = jnp.exp2(
                    jnp.where(jnp.concatenate([live_lo, live_hi], axis=0), s_own, NEG)
                )
                dpv_own = jax.lax.dot_general(
                    p_own.astype(jnp.bfloat16),
                    v8,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                ls_both = jnp.concatenate(
                    [
                        w2_ls[pl.ds(0, M_q), pl.ds(0, LANE)],
                        w2_ls[pl.ds(0, M_q), pl.ds(LANE, LANE)],
                    ],
                    axis=0,
                )
                if nc == 5:
                    p_own_sum = jnp.concatenate(
                        [p_own[:M_q, :4], p_own[M_q:, 4:]], axis=0
                    )
                    ls_tot = jnp.sum(
                        ls_both + jnp.pad(p_own_sum, ((0, 0), (0, LANE - 4))),
                        axis=1,
                        keepdims=True,
                    )
                else:
                    ls_tot = jnp.sum(
                        ls_both + jnp.pad(p_own, ((0, 0), (0, LANE - 8))),
                        axis=1,
                        keepdims=True,
                    )
                den_lo = jnp.maximum(pack_heads(ls_tot[:M_q]), jnp.float32(1e-30))
                den_hi = jnp.maximum(pack_heads(ls_tot[M_q:]), jnp.float32(1e-30))
                w2_ls[pl.ds(0, 2 * qg), pl.ds(3 * LANE, LANE)] = jnp.concatenate(
                    [den_lo, den_hi], axis=0
                )
                w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)] = w2_ls[
                    pl.ds(0, qg), pl.ds(2 * LANE, LANE)
                ] + pack_heads(dpv_own[:M_q])
                w2_ls[pl.ds(0, qg), pl.ds(4 * LANE, LANE)] = pack_heads(dpv_own[M_q:])

        def _own_pair_finish_from_w2(ac_hi_reg):
            with _scope("own_rows"):
                ac_lo = w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)]
                ac_hi = ac_hi_reg + w2_ls[pl.ds(0, qg), pl.ds(4 * LANE, LANE)]
                den_both = w2_ls[pl.ds(0, 2 * qg), pl.ds(3 * LANE, LANE)]
                res_lo = ac_lo / den_both[:qg]
                res_hi = ac_hi / den_both[qg:]
                cols_h0 = []
                cols_h1 = []
                for k_h in range(g // 2):
                    r0_k = res_lo[8 * k_h : 8 * (k_h + 1), :]
                    r1_k = res_hi[8 * k_h : 8 * (k_h + 1), :]
                    a_k = jnp.concatenate([r0_k[:4, :], r1_k[:4, :]], axis=0)
                    b_k = jnp.concatenate([r0_k[4:, :], r1_k[4:, :]], axis=0)
                    cols_h0.append(jnp.concatenate([a_k[:, :hd], b_k[:, :hd]], axis=1))
                    cols_h1.append(jnp.concatenate([a_k[:, hd:], b_k[:, hd:]], axis=1))
                S["attn_buf"][pl.ds(r0, 8), :] = jnp.concatenate(
                    cols_h0 + cols_h1, axis=1
                )

        n_steps = 2 * nc
        with _scope("chunk_loop"):
            qblk8 = S["qn_s"][pl.ds(r0, 8), :] * jnp.float32(c.attn_scale * LOG2E)
            q_cur = _build_q_m(qblk8[:4])
            q1_init = _build_q_m(qblk8[4:])
            w2_pb[pl.ds(0, M_q), pl.ds(1536, LANE)] = q_cur
            w2_pb[pl.ds(M_q, M_q), pl.ds(1536, LANE)] = q1_init

            ls_cur = qk_512_w2(0, q_cur, None, _rowpos(plists[0]) - (c.window - 1))
            ls_cur = qk_512_w2(1, q_cur, ls_cur)
            ac_cur = None
            for t in range(2, n_steps):
                pv_t = t - 2
                ac_cur = pv_512_w2(pv_t, ac_cur)
                if pv_t == nc - 1:
                    w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)] = ac_cur
                qu = t // nc
                if t == nc:
                    q_cur = w2_pb[pl.ds(M_q, M_q), pl.ds(1536, LANE)]
                w_lo = (_rowpos(plists[qu]) - (c.window - 1)) if (t % nc == 0) else None
                ls_cur = qk_512_w2(t, q_cur, None if t % nc == 0 else ls_cur, w_lo)
                if t % nc == nc - 1:
                    w2_ls[pl.ds(0, M_q), pl.ds(qu * LANE, LANE)] = ls_cur
            ac_cur = pv_512_w2(n_steps - 2, ac_cur)
            _own_pair_compute_to_w2()
            ac_cur = pv_512_w2(n_steps - 1, ac_cur)
        _own_pair_finish_from_w2(ac_cur)

    def _run_paired_fast4_q8():
        e0_a = jax.lax.shift_right_logical(sbase0, 1)
        e1_a = jnp.bitwise_and(e0_a + 1, er_mask)
        s2_a = jax.lax.shift_left(e1_a, 1)
        e0_b = jax.lax.shift_right_logical(sbase1, 1)
        e1_b = jnp.bitwise_and(e0_b + 1, er_mask)
        s2_b = jax.lax.shift_left(e1_b, 1)

        # Wait all 8 prefetched window chunks at cycle 0 (zero pre-wait serial barrier).
        with _scope("kv_wait"):
            wait_eh(e0_a, 0, sbase0)
            wait_eh(e0_a, 512, sbase0 + 1)
            wait_eh(e1_a, 0, s2_a)
            wait_eh(e1_a, 512, s2_a + 1)
            wait_eh(e0_b, 0, sbase1)
            wait_eh(e0_b, 512, sbase1 + 1)
            wait_eh(e1_b, 0, s2_b)
            wait_eh(e1_b, 512, s2_b + 1)

        # Depth-2 3-slot 512-token PV + 256-token QK pipeline on two single-slot w2 refs
        # (zero multi-slot reshape):
        #   w2_pb [128, >=1664] bf16:
        #     cols [0:512], [512:1024], [1024:1536] -> 3 non-overlapping P [128, 512] slots
        #     cols [1536:1664] -> stashed q0 [128, 128] bf16
        #   w2_ls [64, >=640] f32:
        #     cols [0:256]   -> req0 head-split lsum (h0 at 0:128, h1 at 128:256)
        #     cols [256:512] -> req1 head-split lsum (h0 at 256:384, h1 at 384:512)
        #     cols [512:640] -> finished req0 acc [64, 128] f32 (stored once)
        w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
        w2_ls = S["w2"].at[1].bitcast(jnp.float32)

        c0_b0 = first_ch0 * cpt_g
        c0_b1 = first_ch1 * cpt_g
        col_256 = jax.lax.broadcasted_iota(jnp.int32, (1, 256), 1)
        nt8 = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)

        chunks8 = (
            (e0_a, 0, True, 0, 0),
            (e0_a, 512, False, 0, 1),
            (e1_a, 0, False, 0, 2),
            (e1_a, 512, False, 0, 3),
            (e0_b, 0, True, 1, 0),
            (e0_b, 512, False, 1, 1),
            (e1_b, 0, False, 1, 2),
            (e1_b, 512, False, 1, 3),
        )

        def qk_512_w2(t, q_cur, w_lo=None):
            entry, l0_chunk, wmask, req_i, loc = chunks8[t]
            c0_b = c0_b1 if req_i else c0_b0
            ls_base = 2 * LANE if req_i else 0
            pb_base = (t % 3) * 512
            for half in (0, 1):
                l0 = l0_chunk + half * 256
                k_sub = sal_k_e(entry, l0, 256)
                with _scope("qk"):
                    s_ = jax.lax.dot_general(
                        q_cur,
                        k_sub,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                    if wmask:
                        s_ = jnp.where(col_256 + (c0_b + l0) >= w_lo, s_, NEG)
                with _scope("softmax"):
                    for h_i, row_off in ((0, 0), (1, qg)):
                        pe_h = jnp.exp2(s_[row_off : row_off + qg, :])
                        lp_h = pe_h[:, :LANE] + pe_h[:, LANE:]
                        w2_pb[pl.ds(row_off, qg), pl.ds(pb_base + half * 256, 256)] = (
                            pe_h.astype(jnp.bfloat16)
                        )
                        ls_c = ls_base + h_i * LANE
                        if loc == 0 and half == 0:
                            w2_ls[:, pl.ds(ls_c, LANE)] = lp_h
                        else:
                            w2_ls[:, pl.ds(ls_c, LANE)] = (
                                w2_ls[:, pl.ds(ls_c, LANE)] + lp_h
                            )

        def pv_512_w2(t, ac_cur):
            entry, l0_chunk, _, _, loc = chunks8[t]
            pb_ = w2_pb[pl.ds(0, M), pl.ds((t % 3) * 512, 512)]
            v_sub = sal_v_e(entry, l0_chunk, 512)
            with _scope("pv"):
                dpv = jax.lax.dot_general(
                    pb_,
                    v_sub,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            pk = pack_heads(dpv)
            return pk if loc == 0 else ac_cur + pk

        def _own_and_finish_q8(r_st, q_cur, plist, ls_base, ac_base):
            with _scope("own_rows"):
                kn = S["kb_s"][pl.ds(r_st, 8), :].astype(jnp.bfloat16)
                vn = S["vb_s"][pl.ds(r_st, 8), :].astype(jnp.bfloat16)
                rp_cur = _rowpos(plist)
                newpos = jnp.full((1, 8), 2**30, jnp.int32)
                for t, pt in enumerate(plist):
                    newpos = jnp.where(nt8 == t, pt, newpos)
                live_new = (newpos <= rp_cur) & (rp_cur - newpos < c.window)
                s_own = jax.lax.dot_general(
                    q_cur,
                    kn,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                p_own = jnp.exp2(jnp.where(live_new, s_own, NEG))
                dpv_own = jax.lax.dot_general(
                    p_own.astype(jnp.bfloat16),
                    vn,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                ls_h0 = jnp.sum(
                    w2_ls[:, pl.ds(ls_base, LANE)]
                    + jnp.pad(p_own[:qg], ((0, 0), (0, LANE - 8))),
                    axis=1,
                    keepdims=True,
                )
                ls_h1 = jnp.sum(
                    w2_ls[:, pl.ds(ls_base + LANE, LANE)]
                    + jnp.pad(p_own[qg:], ((0, 0), (0, LANE - 8))),
                    axis=1,
                    keepdims=True,
                )
                ls_pk = jnp.where(h0_mask, ls_h0, ls_h1)
                res_pk = (ac_base + pack_heads(dpv_own)) / jnp.maximum(
                    ls_pk, jnp.float32(1e-30)
                )
                out_all = jnp.concatenate(
                    [res_pk[gi * q : (gi + 1) * q, :hd] for gi in range(g)]
                    + [res_pk[gi * q : (gi + 1) * q, hd:] for gi in range(g)],
                    axis=1,
                )
                S["attn_buf"][pl.ds(r_st, 8), :] = out_all

        # Continuous 8-stage Depth-2 pipeline across req0 -> req1: zero RAW/WAR hazards,
        # zero boundary bubble, single 8-vreg register acc, 50% fewer PV pops/vsels.
        with _scope("chunk_loop"):
            pos_list0 = [pos_ref[r0 + t] for t in range(8)]
            q0 = _build_q_m(
                S["qn_s"][pl.ds(r0, 8), :] * jnp.float32(c.attn_scale * LOG2E)
            )
            qk_512_w2(0, q0, _rowpos(pos_list0) - (c.window - 1))
            qk_512_w2(1, q0)
            ac_cur = pv_512_w2(0, None)
            qk_512_w2(2, q0)
            ac_cur = pv_512_w2(1, ac_cur)
            qk_512_w2(3, q0)
            # q0 dies here; stash once for own_rows and load q1 with zero stall!
            w2_pb[pl.ds(0, M), pl.ds(1536, LANE)] = q0
            pos_list1 = [pos_ref[r0_hi + t] for t in range(8)]
            q1 = _build_q_m(
                S["qn_s"][pl.ds(r0_hi, 8), :] * jnp.float32(c.attn_scale * LOG2E)
            )
            ac_cur = pv_512_w2(2, ac_cur)
            qk_512_w2(4, q1, _rowpos(pos_list1) - (c.window - 1))
            ac_cur = pv_512_w2(3, ac_cur)
            w2_ls[:, pl.ds(4 * LANE, LANE)] = ac_cur
            qk_512_w2(5, q1)
            ac_cur = pv_512_w2(4, None)
            qk_512_w2(6, q1)
            ac_cur = pv_512_w2(5, ac_cur)
            qk_512_w2(7, q1)
            ac_cur = pv_512_w2(6, ac_cur)
            ac_cur = pv_512_w2(7, ac_cur)

        _own_and_finish_q8(r0_hi, q1, pos_list1, 2 * LANE, ac_cur)
        _own_and_finish_q8(
            r0,
            w2_pb[pl.ds(0, M), pl.ds(1536, LANE)],
            pos_list0,
            0,
            w2_ls[:, pl.ds(4 * LANE, LANE)],
        )

    if return_handled:

        def _run_pair_ret(fn):
            fn()
            return jnp.bool_(True)

        if q == 4 and W >= 5:
            return jax.lax.cond(
                both_fast_45,
                lambda: _run_pair_ret(lambda: _run_paired_q4(5)),
                lambda: jnp.bool_(False),
            )
        return jax.lax.cond(
            both_fast_4,
            lambda: _run_pair_ret(
                (lambda: _run_paired_q4(4)) if q == 4 else _run_paired_fast4_q8
            ),
            lambda: jnp.bool_(False),
        )

    if q == 4 and W >= 5:
        jax.lax.cond(both_fast_45, lambda: _run_paired_q4(5), _fallback_two_singles)
    else:
        jax.lax.cond(
            both_fast_4,
            (lambda: _run_paired_q4(4)) if q == 4 else _run_paired_fast4_q8,
            _fallback_two_singles,
        )


def _build_global_q_bf16(k: KernelCtx, j):
    """Build block-diagonal BF16 query matrix ``[hkv*q*g, 128]`` in ``(h, gi, t)`` order.

    Args:
        k: Active decode kernel context owning ``S["qn_s"]`` and query geometry.
        j: Request index in ``[0, n_req_live)``.
    """
    q, g, hd, c = k.q, k.g, k.hd, k.c
    qg = q * g
    r0 = pl.multiple_of(j * q, q)
    if q == 8:
        qrows_raw = k.rows_at(k.S["qn_s"], r0, q)
    else:
        start = pl.multiple_of(jnp.bitwise_and(r0, -8), 8)
        pair = k.S["qn_s"][pl.ds(start, 8), :]
        qrows_raw = jnp.where((j & 1) != 0, pair[4:], pair[:4])
    qrows = qrows_raw * jnp.float32(c.attn_scale * LOG2E)
    q_h0_bf = jnp.concatenate(
        [qrows[:, gi * hd : (gi + 1) * hd] for gi in range(g)], axis=0
    ).astype(jnp.bfloat16)
    q_h1_bf = jnp.concatenate(
        [qrows[:, (g + gi) * hd : (g + gi + 1) * hd] for gi in range(g)], axis=0
    ).astype(jnp.bfloat16)
    z_qg = jnp.zeros((qg, hd), jnp.bfloat16)
    return jnp.concatenate(
        [
            jnp.concatenate([q_h0_bf, z_qg], axis=1),
            jnp.concatenate([z_qg, q_h1_bf], axis=1),
        ],
        axis=0,
    )


def _build_global_q_fp8(k: KernelCtx, j):
    """Build block-diagonal unscaled FP8 query ``[hkv*q*g, 128]`` in ``(h, gi, t)`` order.

    Muse Spark applies unit-RMS per-head QK-Norm with ``scale_query_by = 5.473``, so
    ``qrows * (attn_scale * LOG2E)`` has RMS ~1.0 — dead-center in ``float8_e4m3fn``'s
    normal range ``[2^-6, 448]`` (full 3-bit mantissa without per-score rescaling).
    Using scale 1.0 eliminates all 692 ``vmul.f32`` instructions per 12-chunk ``u12``
    step (TPU7x VALU has no vector FMA). Clipping to ``[-448, 448]`` prevents
    ``float8_e4m3fn`` NaN on rare outliers.

    Args:
        k: Active decode kernel context owning ``S["qn_s"]`` and query geometry.
        j: Request index in ``[0, n_req_live)``.
    """
    q, g, hd, c = k.q, k.g, k.hd, k.c
    qg = q * g
    r0 = pl.multiple_of(j * q, q)
    if q == 8:
        qrows_raw = k.rows_at(k.S["qn_s"], r0, q)
    else:
        start = pl.multiple_of(jnp.bitwise_and(r0, -8), 8)
        pair = k.S["qn_s"][pl.ds(start, 8), :]
        qrows_raw = jnp.where((j & 1) != 0, pair[4:], pair[:4])
    qrows = jnp.clip(
        qrows_raw * jnp.float32(c.attn_scale * LOG2E),
        jnp.float32(-448.0),
        jnp.float32(448.0),
    )
    q_h0 = jnp.concatenate(
        [qrows[:, gi * hd : (gi + 1) * hd] for gi in range(g)], axis=0
    )
    q_h1 = jnp.concatenate(
        [qrows[:, (g + gi) * hd : (g + gi + 1) * hd] for gi in range(g)], axis=0
    )
    z_qg = jnp.zeros((qg, hd), jnp.float32)
    q_128 = jnp.concatenate(
        [
            jnp.concatenate([q_h0, z_qg], axis=1),
            jnp.concatenate([z_qg, q_h1], axis=1),
        ],
        axis=0,
    )
    return q_128.astype(jnp.float8_e4m3fn)


def _global_q_tmp_ref(k: KernelCtx, *, fp8: bool = False):
    """Return a zero-extra-VMEM query staging slice disjoint from ``S["w2"]``.

    Aliases dead ``S["ysend"]`` (when in VMEM: untiled or ``tiled_vmem_y >= 1``) or
    ``S["o_buf"]`` (when ``tiled_vmem_y == 0``). Both are strictly dead throughout
    ``attn_core`` (``qkvg_fold`` finishes before ``attn_core``; ``o_mv`` writes
    ``o_buf`` after ``attn_core``; peer ``pad_pool`` writes happen after ``o_ag``).

    Args:
        k: Active decode kernel context.
        fp8: When True, return a ``uint32`` ref of shape ``(M // 4, LANE)`` holding
            bitcast ``float8_e4m3fn`` query tiles (2 VREGs for ``q=4``).

    Returns:
        A 2D Pallas VMEM ``Ref`` of shape ``(M, LANE)`` (``bfloat16``) or
        ``(M // 4, LANE)`` (``uint32`` when ``fp8=True``), or ``None`` if
        ``c.n_req <= 1`` or no compatible dead VMEM buffer is available.
    """
    S = k.S
    c = k.c
    if c.n_req <= 1:
        return None
    M = k.hkv * k.q * k.g
    M_u32 = M // 4
    if "ysend" in S and (c.row_tile == 0 or c.tiled_vmem_y >= 1):
        ys = S["ysend"]
        if (
            len(ys.shape) == 3
            and 2 * ys.shape[0] * ys.shape[1] >= M
            and ys.shape[2] >= LANE
        ):
            if fp8:
                return (
                    ys.bitcast(jnp.uint32)
                    .reshape(ys.shape[0] * ys.shape[1], ys.shape[2])
                    .at[pl.ds(0, M_u32), pl.ds(0, LANE)]
                )
            return (
                ys.bitcast(jnp.bfloat16)
                .reshape(ys.shape[0] * 2 * ys.shape[1], ys.shape[2])
                .at[pl.ds(0, M), pl.ds(0, LANE)]
            )
    if "o_buf" in S:
        ob = S["o_buf"]
        if len(ob.shape) == 3 and 2 * ob.shape[1] >= M and ob.shape[2] >= LANE:
            if fp8:
                return ob.at[0].bitcast(jnp.uint32).at[pl.ds(0, M_u32), pl.ds(0, LANE)]
            return ob.at[0].bitcast(jnp.bfloat16).at[pl.ds(0, M), pl.ds(0, LANE)]
    return None


def _request_global_shallow_body(k: KernelCtx, geo, l, j, n_req_live, slot_base):
    """Depth-2 single-loop BF16-Q/BF16-P global attention with cross-request KV overlap.

    Args:
        k: Active decode kernel context owning scratch refs, KV ring helpers, and geometry.
        geo: Global KV geometry (``geo.is_global is True``, ``geo.cp * ps == 1024``,
            ``geo.kr == 32``, typically ``32`` chunks = 8 MiB ring).
        l: Current global layer index (static int or traced int32 in rolled loops).
        j: Live request index in ``[0, n_req_live)``.
        n_req_live: Number of live requests in the current step.
        slot_base: Starting KV ring slot in ``[0, geo.kr)`` where chunk 0 of request ``j``
            was prefetched (``0`` for ``j == 0``; ``(slot_base + n_ch) & (D - 1)`` for
            each subsequent request so dead tail slots of ``j`` overlap ``j + 1``'s prologue).

    Returns:
        Next request's starting KV ring slot ``(slot_base + n_ch) & (geo.kr - 1)``.
    """
    # Twelve chunks amortize the layer dispatch while leaving 20 chunks of DMA
    # lookahead across the 32-chunk KV ring (16 chunks starves HBM burst latency).
    unroll = 12

    KV = k.KV
    S = k.S
    c = k.c
    g = k.g
    hd = k.hd
    hkv = k.hkv
    pf_ref = k.pf_ref
    pos_ref = k.pos_ref
    ps = k.ps
    q = k.q
    rows_at = k.rows_at
    start_page = k.start_page
    wait_chunk = k.wait_chunk
    cpt_g = geo.cp * ps  # 1024 tokens per global KV chunk
    cp_shift = geo.cp.bit_length() - 1  # 2 (4 pages per chunk)
    r0 = pl.multiple_of(j * q, q)
    qg = q * g  # 32 for q4, 64 for q8
    M = hkv * qg  # 64 for q4, 128 for q8
    w_hd = hd // c.sal_pack  # 16 u32 words per head (64 FP8 elements)
    D = geo.kr  # 32 chunks on serving TPU7x (full KV ring)
    assert D >= unroll + 2, (
        f"global KV ring depth D={D} < unroll+2={unroll + 2} (WAR overlap)"
    )
    d_mask = D - 1
    strip = _GLOBAL_SHALLOW_STRIP_TOKENS  # 256 tokens (2 lane tiles)
    n_strips = cpt_g // strip  # 4 strips per chunk
    p_slot_mask = _GLOBAL_SHALLOW_P_SLOTS - 1  # 3 (4 static 1024-tok P slots)
    cpt_shift = cpt_g.bit_length() - 1  # 10 (1024 == 1 << 10)
    all_gls = sorted(c.global_layers)
    if not isinstance(l, int) and k.roll_lo is not None and k.roll_hi is not None:
        lo_eff = k.roll_lo + (1 if k.roll_lo == 0 else 0)
        hi_eff = k.roll_hi - (1 if k.roll_hi == c.n_layers else 0)
        gls = [li for li in all_gls if lo_eff <= li < hi_eff] or all_gls
    else:
        gls = all_gls
    gls_bufs = sorted({c.layer_kv_buf(li) for li in gls}) if c.kv_buf_map else gls
    if isinstance(l, int):
        single_kv_ref = KV[l]
    elif c.kv_buf_map and len(gls_bufs) == 1:
        single_kv_ref = k.KV_BUFS[gls_bufs[0]]
    else:
        single_kv_ref = None
    kv_chunk_u32 = (
        S["kv_chunk"]
        .bitcast(jnp.uint32)
        .reshape(c.kv_ring, cpt_g // LANE, c.sal_words, LANE)
    )

    def _kv_slot(idx):
        return jnp.bitwise_and(slot_base + idx, d_mask)

    p_lo, _, n_ch = k.req_geom(geo, j)
    slot_base_nxt = jnp.bitwise_and(slot_base + n_ch, d_mask)
    pos_list = [pos_ref[r0 + t] for t in range(q)]

    j_ent_base = j * c.pages_per_seq
    multi_req = c.n_req > 1
    if multi_req:
        has_nxt = (j + 1) < n_req_live
        j_nxt = jnp.minimum(j + 1, c.n_req - 1)
        nxt_ent_base = j_nxt * c.pages_per_seq
        _, _, n_ch_nxt_raw = k.req_geom(geo, j_nxt)
        n_pro_nxt = jnp.where(has_nxt, jnp.minimum(n_ch_nxt_raw, D), jnp.int32(0))
    else:
        nxt_ent_base = jnp.int32(0)
        n_pro_nxt = jnp.int32(0)
    # On 15-way dispatched rolled global layers (single_kv_ref is None), skip
    # the pre-compute _issue_early_next switch (~652 static bundles inside
    # req_loop, never executed when n_ch >= D = 32k) and issue j + 1's full
    # prologue through the shared post-compute _issue_tail_next when n_ch < D.
    n_early, n_ref_total = _global_refill_totals(
        n_ch,
        n_pro_nxt,
        D,
        multi_req=multi_req,
        single_kv_ref=single_kv_ref is not None,
    )

    max_pg = c.pages_per_seq - 1
    max_ent = c.n_pages_entries - 1
    need_ent_clamp, chunk_clamp_ok, direct_refill_ok = _global_refill_bounds_flags(
        c.pages_per_seq,
        c.n_pages_entries,
        c.n_req,
        c.max_position,
        geo.cp,
        cpt_g,
        D,
    )
    max_ch_pg = c.pages_per_seq // geo.cp - 1
    max_fast = c.pages_per_seq // geo.cp
    fast_ok = (n_ch <= max_fast) & (n_pro_nxt <= max_fast) & (not need_ent_clamp)
    nxt_ent_off = (
        nxt_ent_base - jax.lax.shift_left(n_ch, cp_shift) if multi_req else jnp.int32(0)
    )

    def _issue_next_range(
        v_nxt0,
        slot0,
        count,
        *,
        fast_group: int = 1,
        page_loop_pages: int = 0,
        positive_count: bool = False,
    ):
        """Issue ``count`` prologue chunks ``[v_nxt0, v_nxt0 + count)`` of request ``j + 1``.

        Args:
            v_nxt0: First chunk index in request ``j + 1`` to fetch.
            slot0: Ring slot for ``v_nxt0`` in ``[0, D)``.
            count: Number of consecutive chunks to issue.
            fast_group: Power-of-two chunk unroll (``1``, ``2``, or ``4``) for hoisted
                SMEM page-table loads when ``fast_ok`` holds. Use ``4`` on
                ``single_kv_ref`` (unified KV serving / L61) for full tail-next speed.
            page_loop_pages: When ``> 0`` (used on 15-way dispatched rolled global
                layers), emit a compact page loop issuing ``1`` or ``2`` pages per
                iteration instead of unrolling all ``geo.cp`` pages per leaf. Keeps
                ``G15 req_loop <= 15,360`` bundles (``<= 16`` 1K-bundle L1 I-cache
                lines at every start alignment); ``2`` hoists both SMEM page loads
                per pair on the shared chunk semaphore when ``geo.cp`` is even.
            positive_count: When True, caller guarantees ``count > 0`` (e.g., already
                guarded by ``@pl.when(n_tail_nxt > 0)``), enabling a positive-trip
                ``while_loop`` that omits 15 redundant ``n_pages <= 0`` leaf guards.
        """
        if page_loop_pages > 0:
            use_pair = bool(page_loop_pages >= 2 and geo.cp >= 2 and geo.cp % 2 == 0)
            slot0_pg = jax.lax.shift_left(slot0, cp_shift)
            v_nxt0_pg = jax.lax.shift_left(v_nxt0, cp_shift)
            ent0_pg = nxt_ent_base + v_nxt0_pg
            pg_ring_mask = D * geo.cp - 1  # 127 for D=32 chunks, cp=4 pages/chunk
            n_lt_pg = ps // LANE  # 2 lane tiles per 256-token page
            flat_pg_dst = bool(
                c.kv_ring_fp8
                and D == c.kv_ring
                and geo.cp == c.chunk_pages
                and ps % LANE == 0
            )
            kv_dst_pg = (
                S["kv_chunk"].reshape(D * geo.cp, n_lt_pg, *c.sal_block[:3], LANE)
                if flat_pg_dst
                else None
            )

            def _emit_flat_or_start(ref, page, pg_slot, sl):
                if flat_pg_dst:
                    sem = S["kv_chunk_sems"].at[sl]
                    for t in range(n_lt_pg):
                        pltpu.make_async_copy(
                            ref.at[page, :, :, :, pl.ds(t * LANE, LANE)],
                            kv_dst_pg.at[pg_slot, t],
                            sem,
                        ).start()
                else:
                    pi = jnp.bitwise_and(pg_slot, geo.cp - 1)
                    start_page(ref, page, geo, sl, pi)

            if use_pair:
                n_pairs = jax.lax.shift_left(count, cp_shift - 1)

                def leaf(ref):
                    def _do_pair(pair_idx):
                        # slot0_pg is a multiple of even geo.cp and p0 = 2*pair_idx
                        # is even, so pg0 and pg0 + 1 always share the same chunk
                        # slot sl = pg0 >> cp_shift without crossing a chunk wrap.
                        p0 = jax.lax.shift_left(pair_idx, 1)
                        (pg0, pg1), sl, (e0, e1) = _global_tn_page_step(
                            slot0_pg,
                            ent0_pg,
                            v_nxt0_pg,
                            nxt_ent_base,
                            p0,
                            pg_ring_mask,
                            cp_shift,
                            max_pg,
                            max_ent,
                            direct_refill_ok=direct_refill_ok,
                            need_ent_clamp=need_ent_clamp,
                            pair=True,
                        )
                        page0 = pf_ref[e0]
                        page1 = pf_ref[e1]
                        _emit_flat_or_start(ref, page0, pg0, sl)
                        _emit_flat_or_start(ref, page1, pg1, sl)

                    if positive_count:
                        _pos_while_count(n_pairs, _do_pair)
                    else:

                        def one_pair(pair_idx, carry):
                            _do_pair(pair_idx)
                            return carry

                        jax.lax.fori_loop(0, n_pairs, one_pair, 0)
            else:
                n_pages = jax.lax.shift_left(count, cp_shift)

                def leaf(ref):
                    def _do_page(p_idx):
                        # Because D and geo.cp are powers of two and slot0_pg is
                        # slot0 * geo.cp, (slot0_pg + p_idx) & (D * geo.cp - 1)
                        # equals sl * geo.cp + pi where sl = (slot0 + u) & (D - 1)
                        # and pi = p_idx & (geo.cp - 1).
                        (pg_slot,), sl, (ent,) = _global_tn_page_step(
                            slot0_pg,
                            ent0_pg,
                            v_nxt0_pg,
                            nxt_ent_base,
                            p_idx,
                            pg_ring_mask,
                            cp_shift,
                            max_pg,
                            max_ent,
                            direct_refill_ok=direct_refill_ok,
                            need_ent_clamp=need_ent_clamp,
                            pair=False,
                        )
                        page = pf_ref[ent]
                        _emit_flat_or_start(ref, page, pg_slot, sl)

                    if positive_count:
                        _pos_while_count(n_pages, _do_page)
                    else:

                        def one_page(p_idx, carry):
                            _do_page(p_idx)
                            return carry

                        jax.lax.fori_loop(0, n_pages, one_page, 0)
        else:
            g_shift = fast_group.bit_length() - 1
            n_blk = (
                jax.lax.shift_right_logical(
                    jnp.where(fast_ok, count, jnp.int32(0)), g_shift
                )
                if fast_group > 1
                else None
            )
            ent0_nxt = (
                nxt_ent_base + jax.lax.shift_left(v_nxt0, cp_shift)
                if fast_group > 1
                else None
            )

            def leaf(ref):
                if fast_group > 1:

                    def one_nxt_g(g_idx, carry):
                        sl_g = slot0 + jax.lax.shift_left(g_idx, g_shift)
                        ent_g = ent0_nxt + jax.lax.shift_left(g_idx, cp_shift + g_shift)
                        slots = [
                            jnp.bitwise_and(sl_g + ck, d_mask)
                            for ck in range(fast_group)
                        ]
                        pages = [
                            [pf_ref[ent_g + (ck * geo.cp + pi)] for pi in range(geo.cp)]
                            for ck in range(fast_group)
                        ]
                        for ck in range(fast_group):
                            for pi in range(geo.cp):
                                start_page(ref, pages[ck][pi], geo, slots[ck], pi)
                        return carry

                    jax.lax.fori_loop(0, n_blk, one_nxt_g, 0)
                    u_rem0 = jax.lax.shift_left(n_blk, g_shift)
                else:
                    u_rem0 = jnp.int32(0)

                def one(u, carry):
                    sl = jnp.bitwise_and(slot0 + u, d_mask)
                    if chunk_clamp_ok:
                        ent0 = nxt_ent_base + jax.lax.shift_left(
                            jnp.minimum(v_nxt0 + u, max_ch_pg), cp_shift
                        )
                        pages = [
                            pf_ref[
                                jnp.minimum(ent0 + pi, max_ent)
                                if need_ent_clamp
                                else (ent0 + pi)
                            ]
                            for pi in range(geo.cp)
                        ]
                    else:
                        pg_base = jax.lax.shift_left(v_nxt0 + u, cp_shift)
                        pages = [
                            pf_ref[
                                jnp.minimum(
                                    nxt_ent_base + jnp.minimum(pg_base + pi, max_pg),
                                    max_ent,
                                )
                                if need_ent_clamp
                                else (nxt_ent_base + jnp.minimum(pg_base + pi, max_pg))
                            ]
                            for pi in range(geo.cp)
                        ]
                    for pi in range(geo.cp):
                        start_page(ref, pages[pi], geo, sl, pi)
                    return carry

                jax.lax.fori_loop(u_rem0, count, one, 0)

        with _scope("kv_prologue"):
            if single_kv_ref is not None:
                leaf(single_kv_ref)
            elif c.kv_buf_map:
                _dispatch(k.kv_buf_of(l), k.KV_BUFS, leaf, only=gls_bufs)
            else:
                _dispatch(l, KV, leaf, only=gls)

    # When request j uses fewer than D ring slots (e.g. context < 32k) on a
    # single_kv_ref layer (L61 / unified KV), the remaining D - n_ch slots are
    # already idle: launch j + 1's early chunks before j's compute. Dispatched
    # rolled global layers (single_kv_ref is None) handle n_ch < D in
    # _issue_tail_next to keep req_loop well below the 16,384-bundle L1 I-cache limit.
    if multi_req and single_kv_ref is not None:

        @pl.when(n_early > 0)
        def _issue_early_next():
            _issue_next_range(jnp.int32(0), slot_base_nxt, n_early)

    def query_rows(ref):
        # Dynamic VMEM slices must start on an eight-row boundary.
        if q == 8:
            return rows_at(ref, r0, q)
        start = pl.multiple_of(jnp.bitwise_and(r0, -8), 8)
        pair = ref[pl.ds(start, 8), :]
        return jnp.where((j & 1) != 0, pair[4:], pair[:4])

    # S["w2"] scratch layout (all idle during attention, 0 extra VMEM):
    #   slot 0 (bf16 [128, 4096]): 4 static 1024-token P banks at cols 0, 1024, 2048, 3072
    #   slot 1 (f32  [64,  4096]): ls0, ls1, neg0, neg1, sc0, sc1 (cols 0..768)
    #   slot 2 (f32  [64,  4096]): chunk-0 F32 prologue scores (h0 [0:1024], h1 [1024:2048])
    # Pre-built BF16 Q lives in disjoint dead ysend/o_buf (0 extra VMEM, no w2_ls alias).
    w2_pb = S["w2"].at[0].bitcast(jnp.bfloat16)
    w2_ls = S["w2"].at[1].bitcast(jnp.float32)
    w2_pro = S["w2"].at[2].bitcast(jnp.float32)

    use_fp8_q = bool(c.attn_fp8_qk)
    q_tmp = _global_q_tmp_ref(k, fp8=use_fp8_q)
    if use_fp8_q:
        q_lhs = (
            pltpu.bitcast(q_tmp[:, :], jnp.float8_e4m3fn)
            if q_tmp is not None
            else _build_global_q_fp8(k, j)
        )
    else:
        q_lhs = q_tmp[:, :] if q_tmp is not None else _build_global_q_bf16(k, j)

    col_qg = jax.lax.broadcasted_iota(jnp.int32, (qg, LANE), 1)
    head0_mask = col_qg < hd
    col_strip = jax.lax.broadcasted_iota(jnp.int32, (1, strip), 1)

    def pack_heads(x):
        return jnp.where(head0_mask, x[:qg], x[qg:])

    def sal_k_head(slot, h, l0, nl):
        lt0 = l0 // LANE
        n_lt = nl // LANE
        return jnp.concatenate(
            [
                pltpu.bitcast(
                    kv_chunk_u32[slot, lt0 + t, pl.ds(2 * h * w_hd, w_hd), :],
                    c.kv_dtype,
                )
                for t in range(n_lt)
            ],
            axis=1,
        )

    def sal_v_head(slot, h, l0, nl):
        lt0 = l0 // LANE
        n_lt = nl // LANE
        return jnp.concatenate(
            [
                pltpu.bitcast(
                    kv_chunk_u32[slot, lt0 + t, pl.ds((2 * h + 1) * w_hd, w_hd), :],
                    c.kv_dtype,
                )
                for t in range(n_lt)
            ],
            axis=1,
        )

    def sal_k_joint(slot, l0, nl):
        return jnp.concatenate(
            [sal_k_head(slot, 0, l0, nl), sal_k_head(slot, 1, l0, nl)], axis=0
        )

    def sal_v_joint(slot, l0, nl):
        return jnp.concatenate(
            [sal_v_head(slot, 0, l0, nl), sal_v_head(slot, 1, l0, nl)], axis=0
        )

    def _anchor_scale(m_col):
        mf = jnp.ceil(jnp.clip(m_col, jnp.float32(-100.0), jnp.float32(48.0)))
        mi = mf.astype(jnp.int32)
        sc_ref = jax.lax.bitcast_convert_type(
            (mi + jnp.int32(127)) << jnp.int32(23), jnp.float32
        )
        return -mf, sc_ref

    def _shift_exp_head(s_h, neg_h):
        # Keep shifted scores in F32 through exp2 and accumulate the F32
        # denominator directly from p_f (avoiding 64 vunpack.bf16.f32 per chunk
        # that otherwise saturate VALU in the unrolled main loop).
        e_b = jnp.concatenate(
            [
                (s_h[:, :LANE] + neg_h),
                (s_h[:, LANE:] + neg_h),
            ],
            axis=1,
        )
        p_f = jnp.exp2(e_b)
        p_b = p_f.astype(jnp.bfloat16)
        lp = p_f[:, :LANE] + p_f[:, LANE:]
        return p_b, lp

    def _qk_strips(
        slot,
        ci,
        p_col,
        s_lo,
        s_hi,
        neg0,
        neg1,
        ls0_acc,
        ls1_acc,
        masked=False,
        p_row=0,
    ):
        for s_idx in range(s_lo, s_hi):
            l0 = s_idx * strip
            k_sub = sal_k_joint(slot, l0, strip)
            s_ = jax.lax.dot_general(
                q_lhs,
                k_sub,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if masked:
                s_ = jnp.where((col_strip + (ci * cpt_g + l0)) < p_lo, s_, NEG)
            p0, lp0 = _shift_exp_head(s_[:qg, :], neg0)
            p1, lp1 = _shift_exp_head(s_[qg:, :], neg1)
            c0 = (
                (p_col + l0)
                if isinstance(p_col, int)
                else pl.multiple_of(p_col + l0, LANE)
            )
            w2_pb[pl.ds(p_row, qg), pl.ds(c0, strip)] = p0
            w2_pb[pl.ds(p_row + qg, qg), pl.ds(c0, strip)] = p1
            ls0_acc = lp0 if ls0_acc is None else (ls0_acc + lp0)
            ls1_acc = lp1 if ls1_acc is None else (ls1_acc + lp1)
        return ls0_acc, ls1_acc

    def _qk_chunk_reg(
        slot, ci, p_col, neg0, neg1, ls0_acc, ls1_acc, masked=False, p_row=0
    ):
        return _qk_strips(
            slot,
            ci,
            p_col,
            0,
            n_strips,
            neg0,
            neg1,
            ls0_acc,
            ls1_acc,
            masked=masked,
            p_row=p_row,
        )

    def _qk_chunk_w2(slot, ci, p_col, masked=False):
        neg0 = w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)]
        neg1 = w2_ls[pl.ds(0, qg), pl.ds(3 * LANE, LANE)]
        ls0, ls1 = _qk_chunk_reg(slot, ci, p_col, neg0, neg1, None, None, masked=masked)
        w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] = w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] + ls0
        w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] = (
            w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] + ls1
        )

    def _pv_slice(slot, p_col, l0, nl, acc_pk, p_row=0):
        c0 = (
            (p_col + l0) if isinstance(p_col, int) else pl.multiple_of(p_col + l0, LANE)
        )
        pb = w2_pb[pl.ds(p_row, M), pl.ds(c0, nl)]
        vk = sal_v_joint(slot, l0, nl)
        dpv = jax.lax.dot_general(
            pb, vk, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        return acc_pk + pack_heads(dpv)

    def _pv_chunk(slot, p_col, acc_pk, p_row=0):
        return _pv_slice(slot, p_col, 0, cpt_g, acc_pk, p_row=p_row)

    def _run_prologue_chunk0(masked_pro: bool):
        sl0 = _kv_slot(0)
        wait_chunk(geo, sl0)
        m0_l = None
        m1_l = None
        for s_idx in range(n_strips):
            l0 = s_idx * strip
            k_sub = sal_k_joint(sl0, l0, strip)
            s_ = jax.lax.dot_general(
                q_lhs,
                k_sub,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            if masked_pro:
                s_ = jnp.where((col_strip + l0) < p_lo, s_, NEG)
            s0, s1 = s_[:qg, :], s_[qg:, :]
            w2_pro[pl.ds(0, qg), pl.ds(l0, strip)] = s0
            w2_pro[pl.ds(0, qg), pl.ds(cpt_g + l0, strip)] = s1
            for ci_l in range(2):
                t0 = s0[:, ci_l * LANE : (ci_l + 1) * LANE]
                t1 = s1[:, ci_l * LANE : (ci_l + 1) * LANE]
                m0_l = t0 if m0_l is None else jnp.maximum(m0_l, t0)
                m1_l = t1 if m1_l is None else jnp.maximum(m1_l, t1)
        neg0, sc0 = _anchor_scale(jnp.max(m0_l, axis=1, keepdims=True))
        neg1, sc1 = _anchor_scale(jnp.max(m1_l, axis=1, keepdims=True))
        neg0_b = jnp.broadcast_to(neg0, (qg, LANE))
        neg1_b = jnp.broadcast_to(neg1, (qg, LANE))
        w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)] = neg0_b
        w2_ls[pl.ds(0, qg), pl.ds(3 * LANE, LANE)] = neg1_b
        w2_ls[pl.ds(0, qg), pl.ds(4 * LANE, LANE)] = jnp.broadcast_to(sc0, (qg, LANE))
        w2_ls[pl.ds(0, qg), pl.ds(5 * LANE, LANE)] = jnp.broadcast_to(sc1, (qg, LANE))
        ls0 = None
        ls1 = None
        for s_idx in range(n_strips):
            l0 = s_idx * strip
            s0 = w2_pro[pl.ds(0, qg), pl.ds(l0, strip)]
            s1 = w2_pro[pl.ds(0, qg), pl.ds(cpt_g + l0, strip)]
            p0, lp0 = _shift_exp_head(s0, neg0_b)
            p1, lp1 = _shift_exp_head(s1, neg1_b)
            w2_pb[pl.ds(0, qg), pl.ds(l0, strip)] = p0
            w2_pb[pl.ds(qg, qg), pl.ds(l0, strip)] = p1
            ls0 = lp0 if ls0 is None else (ls0 + lp0)
            ls1 = lp1 if ls1 is None else (ls1 + lp1)
        w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] = ls0
        w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] = ls1

    def _load_refill_pages(n_pv0, t_i, *, v_base_pg=None):
        """Load the ``geo.cp`` SMEM page indices for refill chunk ``n_pv0 + D + t_i``.

        Always reads valid in-bounds ``pf_ref`` entries even for dead tail chunks
        (``n_pv0 + t_i >= n_ref_total``): ``v_r >= D > 0``, so when ``not in_self``
        (``v_r >= n_ch``), ``v_rel = v_r - n_ch >= 0``, and clamping into
        ``[0, max_ch_pg]`` (or ``[0, max_pg]``) keeps every index inside
        ``[base_e, min(base_e + pages_per_seq - 1, max_ent)]``. Keeping these
        read-only SMEM loads outside ``@pl.when`` eliminates predicated SMEM
        pointer selects and lets Mosaic hoist ``sld``s into ``_step_core``.
        """
        v_r = n_pv0 + D + t_i
        return [
            pf_ref[e]
            for e in _global_refill_page_entries(
                v_r,
                n_ch,
                j_ent_base,
                nxt_ent_base,
                nxt_ent_off,
                geo.cp,
                cp_shift,
                max_pg,
                max_ch_pg,
                max_ent,
                multi_req=multi_req,
                direct_refill_ok=direct_refill_ok,
                chunk_clamp_ok=chunk_clamp_ok,
                need_ent_clamp=need_ent_clamp,
                v_base_pg=v_base_pg,
                t_i=t_i,
            )
        ]

    def _issue_inline_chunk(ref, n_pv0, sl_r, t_i):
        """Issue inline KV refills for one completed PV chunk offset ``t_i``.

        One-chunk-per-PV pacing keeps DMA issue evenly spread across the outer
        loop (~8 DMAs every ~130 cycles) so HBM3e stays near saturation without
        burst-starvation gaps. Hoists all ``geo.cp`` SMEM page-table loads ahead
        of ``start_page`` so 6-cycle ``sld`` latency overlaps across pages.
        """
        pages = _load_refill_pages(n_pv0, t_i)
        for pi in range(geo.cp):
            start_page(ref, pages[pi], geo, sl_r, pi)

    def _issue_inline_maybe_pred(ref, n_pv0, sl_r, t_i, refill_rem):
        """Issue one inline KV refill chunk, optionally predicated by ``refill_rem``.

        Hoists all ``geo.cp`` read-only SMEM page-table loads outside
        ``@pl.when`` (clamped in-bounds for dead tail chunks by
        ``_load_refill_pages``) so Mosaic emits direct ``sld`` loads and
        if-converts ``@pl.when(refill_rem > t_i)`` into straight-line
        predicated ``dma.hbm_to_vmem`` instructions with zero inner branches.
        """
        if refill_rem is None:
            _issue_inline_chunk(ref, n_pv0, sl_r, t_i)
        else:
            pages = _load_refill_pages(n_pv0, t_i)

            @pl.when(refill_rem > t_i)
            def _ref_t(pages=pages):
                for pi in range(geo.cp):
                    start_page(ref, pages[pi], geo, sl_r, pi)

    def _issue_u6_refill_predicated(ref, n_pv0, pv_slots, rem):
        """Issue up to 6 predicated KV refill chunks after ``_step_core`` reads KV.

        Hoists unconditional ``pf_ref`` SMEM loads outside ``@pl.when`` using a
        2-chunk lookahead window (``pages_cur`` / ``pages_nxt``) so Mosaic emits
        direct ``sld [smem:[#allocation + %s]]`` loads (zero indirect SMEM
        pointer selects) and hides 6-cycle ``sld`` latency behind the preceding
        chunk's if-converted predicated DMAs while keeping live scalar page
        registers bounded to ``2 * geo.cp`` and avoiding mid-step VMEM alias
        barriers on ``S["kv_chunk"]``.
        """
        v_base_pg = (
            jax.lax.shift_left(n_pv0 + D, cp_shift) if direct_refill_ok else None
        )
        pages_cur = _load_refill_pages(n_pv0, 0, v_base_pg=v_base_pg)
        for ck in range(6):
            sl_r = pv_slots[ck]
            pages_nxt = (
                _load_refill_pages(n_pv0, ck + 1, v_base_pg=v_base_pg)
                if ck + 1 < 6
                else None
            )
            pages = pages_cur

            @pl.when(rem > ck)
            def _ref_ck(sl_r=sl_r, pages=pages):
                for pi in range(geo.cp):
                    start_page(ref, pages[pi], geo, sl_r, pi)

            pages_cur = pages_nxt

    use_8bank_pb = w2_pb.shape[0] >= 2 * M

    def _step_core(n_pv0, acc_pk, u_override=None, inline_ref=None, refill_rem=None):
        # QK runs two chunks ahead of PV at loop entry/exit (entry chunks 0, 1
        # sit in banks 0, 1; exit chunks u_eff, u_eff + 1 land back in banks 0, 1).
        # Precomputing all u_eff + 2 ring slots once shares them across wait, QK, PV,
        # and inline refill (zero duplicate slot-wrap arithmetic).
        u_eff = unroll if u_override is None else u_override
        base_pv = slot_base + n_pv0
        all_slots = tuple(
            jnp.bitwise_and(base_pv + t, d_mask) for t in range(u_eff + 2)
        )
        pv_slots = all_slots[:u_eff]
        wait_slots = all_slots[2:]

        def _bank_rc(b: int):
            return (b >> 2) * M, (b & 3) * cpt_g

        def _pcol(off):
            return (off & p_slot_mask) * cpt_g

        # Hoist all wait_chunk barriers to the top of the unrolled step so
        # Mosaic schedules the full QK/PV body as one uninterrupted VLIW window
        # without mid-loop dma.done.wait pipeline drains.
        for t in range(u_eff):
            wait_chunk(geo, wait_slots[t])

        neg0 = w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)]
        neg1 = w2_ls[pl.ds(0, qg), pl.ds(3 * LANE, LANE)]
        ls0_acc = None
        ls1_acc = None

        if use_8bank_pb and u_eff == _GLOBAL_U6_UNROLL:
            # 6-bank exact 2-chunk-lag map for chunks 0..7 in w2_pb[128, 4096]:
            #   entry=(b0,b1) | interior 2..5 -> b2..b5 (single-write/single-read)
            #   exit 6..7 -> (b0,b1) (freed 4 chunks earlier at t=0,1 -> zero WAR)
            # Interleaving QK(2..5)/PV(0..3) and running QK(6,7) ahead of PV(4,5)
            # reaches 97.3% dual-MXU SOL with 0 VRF spills on BF16 (and bounds
            # live score/exp VREGs on FP8 QK vs batching 6 consecutive QKs), while
            # issuing predicated refills after PV(5) avoids mid-step VMEM alias
            # barriers on S["kv_chunk"] so Mosaic overlaps all 48 DMAs with the
            # final PV MXU drain.
            bmap6 = _GLOBAL_U6_BMAP6
            for t in range(4):
                qk_r, qk_c = _bank_rc(bmap6[2 + t])
                ls0_acc, ls1_acc = _qk_chunk_reg(
                    wait_slots[t],
                    n_pv0 + 2 + t,
                    qk_c,
                    neg0,
                    neg1,
                    ls0_acc,
                    ls1_acc,
                    masked=False,
                    p_row=qk_r,
                )
                pv_r, pv_c = _bank_rc(bmap6[t])
                acc_pk = _pv_chunk(pv_slots[t], pv_c, acc_pk, p_row=pv_r)
            for t in (4, 5):
                qk_r, qk_c = _bank_rc(bmap6[2 + t])
                ls0_acc, ls1_acc = _qk_chunk_reg(
                    wait_slots[t],
                    n_pv0 + 2 + t,
                    qk_c,
                    neg0,
                    neg1,
                    ls0_acc,
                    ls1_acc,
                    masked=False,
                    p_row=qk_r,
                )
            w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] = (
                w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] + ls0_acc
            )
            w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] = (
                w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] + ls1_acc
            )
            for t in (4, 5):
                pv_r, pv_c = _bank_rc(bmap6[t])
                acc_pk = _pv_chunk(pv_slots[t], pv_c, acc_pk, p_row=pv_r)
            if inline_ref is not None:
                _issue_u6_refill_predicated(inline_ref, n_pv0, pv_slots, refill_rem)
            return acc_pk

        n_pre = u_eff - 2
        for t in range(n_pre):
            ls0_acc, ls1_acc = _qk_chunk_reg(
                wait_slots[t],
                n_pv0 + 2 + t,
                _pcol(2 + t),
                neg0,
                neg1,
                ls0_acc,
                ls1_acc,
                masked=False,
            )
            acc_pk = _pv_chunk(pv_slots[t], _pcol(t), acc_pk)
            if inline_ref is not None:
                _issue_inline_maybe_pred(inline_ref, n_pv0, pv_slots[t], t, refill_rem)

        for t in (n_pre, n_pre + 1):
            ls0_acc, ls1_acc = _qk_chunk_reg(
                wait_slots[t],
                n_pv0 + 2 + t,
                _pcol(2 + t),
                neg0,
                neg1,
                ls0_acc,
                ls1_acc,
                masked=False,
            )
        w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] = (
            w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] + ls0_acc
        )
        w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] = (
            w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] + ls1_acc
        )
        for t in (n_pre, n_pre + 1):
            acc_pk = _pv_chunk(pv_slots[t], _pcol(t), acc_pk)
            if inline_ref is not None:
                _issue_inline_maybe_pred(inline_ref, n_pv0, pv_slots[t], t, refill_rem)

        return acc_pk

    def _call_global_leaf(fn):
        if single_kv_ref is not None:
            fn(single_kv_ref)
        elif c.kv_buf_map:
            _dispatch(k.kv_buf_of(l), k.KV_BUFS, fn, only=gls_bufs)
        else:
            _dispatch(l, KV, fn, only=gls)

    def _dispatch_global_val(fn):
        """Balanced returning dispatch over global KV refs, preserving VREG carry."""
        if single_kv_ref is not None:
            return fn(single_kv_ref)
        if c.kv_buf_map:
            idx, refs, keys = k.kv_buf_of(l), k.KV_BUFS, list(gls_bufs)
        else:
            idx, refs, keys = l, KV, list(gls)

        def _sel_val(ks):
            if len(ks) == 1:
                return fn(refs[ks[0]])
            mid = len(ks) // 2
            return jax.lax.cond(
                idx < ks[mid],
                lambda: _sel_val(ks[:mid]),
                lambda: _sel_val(ks[mid:]),
            )

        if isinstance(idx, int):
            return fn(refs[idx])
        return _sel_val(keys)

    def _refill_u_dispatch(n_pv0, n_rem):
        """Two-arm dispatch refill for ``n_rem`` chunks starting at ``n_pv0``.

        Uses a static ``unroll // 4`` fast path (``one_fast4``, 119 bundles/leaf)
        when all ``unroll`` chunks belong to a single request and ``fast_ok``
        holds, falling back to hoisted per-chunk ``_issue_inline_chunk`` for
        partial or request-straddling refills.
        """
        all_self = (n_pv0 + unroll + D) <= n_ch
        all_nxt = (n_pv0 + D) >= n_ch
        contig_fast = (n_rem == unroll) & fast_ok & (all_self | all_nxt)
        ent0_fast = (
            jnp.where(
                all_self,
                j_ent_base + jax.lax.shift_left(n_pv0 + D, cp_shift),
                nxt_ent_base + jax.lax.shift_left(n_pv0 + D - n_ch, cp_shift),
            )
            if multi_req
            else (j_ent_base + jax.lax.shift_left(n_pv0 + D, cp_shift))
        )
        sl0_fast = _kv_slot(n_pv0)

        def leaf_fast(ref):
            # Unroll 4 chunks per iteration and hoist all 4*geo.cp pf_ref SMEM
            # loads ahead of start_page so 6-cycle sld latency overlaps across
            # chunks (~10 cycles/chunk vs ~34 cycles/chunk un-unrolled).
            def one_fast4(g_idx, carry):
                sl_g = sl0_fast + jax.lax.shift_left(g_idx, 2)
                ent_g = ent0_fast + jax.lax.shift_left(g_idx, cp_shift + 2)
                slots = [jnp.bitwise_and(sl_g + ck, d_mask) for ck in range(4)]
                pages = [
                    [pf_ref[ent_g + (ck * geo.cp + pi)] for pi in range(geo.cp)]
                    for ck in range(4)
                ]
                for ck in range(4):
                    for pi in range(geo.cp):
                        start_page(ref, pages[ck][pi], geo, slots[ck], pi)
                return carry

            jax.lax.fori_loop(0, unroll // 4, one_fast4, 0)

        def leaf_partial(ref):
            def one(u, carry):
                _issue_inline_chunk(
                    ref, n_pv0, jnp.bitwise_and(sl0_fast + u, d_mask), u
                )
                return carry

            jax.lax.fori_loop(0, n_rem, one, 0)

        with _scope("kv_refill"):

            @pl.when(n_rem > 0)
            def _do_ref():
                jax.lax.cond(
                    contig_fast,
                    lambda: _call_global_leaf(leaf_fast),
                    lambda: _call_global_leaf(leaf_partial),
                )

    def _compute_own_rows():
        q8 = -(-q // 8) * 8
        kn = query_rows(S["kb_s"]).astype(jnp.bfloat16)
        vn = query_rows(S["vb_s"]).astype(jnp.bfloat16)
        if q < q8:
            kn = jnp.pad(kn, ((0, q8 - q), (0, 0)))
            vn = jnp.pad(vn, ((0, q8 - q), (0, 0)))
        nt = jax.lax.broadcasted_iota(jnp.int32, (1, q8), 1)
        newpos = jnp.full((1, q8), 2**30, jnp.int32)
        for t, pt in enumerate(pos_list):
            newpos = jnp.where(nt == t, pt, newpos)
        pos_q = jnp.concatenate(
            [jnp.broadcast_to(pt, (1, 1)) for pt in pos_list], axis=0
        )
        rowpos_h = jnp.concatenate([pos_q] * g, axis=0)
        live_new_h = newpos <= rowpos_h
        live_new = jnp.concatenate([live_new_h, live_new_h], axis=0)
        q_own = _build_global_q_bf16(k, j) if use_fp8_q else q_lhs
        s_own = jax.lax.dot_general(
            q_own,
            kn,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        p_own = jnp.exp2(jnp.where(live_new, s_own, NEG))
        lsum_own = jnp.sum(p_own, axis=1, keepdims=True)
        dpv_own = jax.lax.dot_general(
            p_own.astype(jnp.bfloat16),
            vn,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        return lsum_own, pack_heads(dpv_own)

    def _finish_cached(acc_pk, *, ls0=None, ls1=None):
        sc0_b = w2_ls[pl.ds(0, qg), pl.ds(4 * LANE, LANE)]
        sc1_b = w2_ls[pl.ds(0, qg), pl.ds(5 * LANE, LANE)]
        ls0_v = w2_ls[pl.ds(0, qg), pl.ds(0, LANE)] if ls0 is None else ls0
        ls1_v = w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)] if ls1 is None else ls1
        ls0_c = jnp.sum(ls0_v * sc0_b, axis=1, keepdims=True)
        ls1_c = jnp.sum(ls1_v * sc1_b, axis=1, keepdims=True)
        acc_pk_u = acc_pk * jnp.where(head0_mask, sc0_b, sc1_b)
        return jnp.concatenate([ls0_c, ls1_c], axis=0), acc_pk_u

    def _run_cached_ge2_main():
        # Chunk 1 is masked against p_lo so the same body handles n_ch == 2
        # (where chunk 1 is the final partial chunk) and n_ch >= 3 (where
        # p_lo >= 2049 > 2047 so the mask is a bit-exact identity).
        sl1 = _kv_slot(1)
        wait_chunk(geo, sl1)
        _qk_chunk_w2(sl1, jnp.int32(1), cpt_g, masked=True)
        acc_pk = jnp.zeros((qg, LANE), jnp.float32)
        n_ge3 = jnp.maximum(n_ch - 3, jnp.int32(0))

        if use_8bank_pb and single_kv_ref is None:
            # Dispatched rolled global layers (G15): single 15-way dispatched
            # 6-bank u6 loop with if-converted post-step predicated refills.
            # Using n_full = min(n_ch, p_lo >> cpt_shift) includes chunk
            # n_ch - 1 in unmasked u6 whenever p_lo is a multiple of cpt_g
            # (e.g. 32768 -> 5 u6, 0 d2, 2 TN instead of 4 u6, 6 d2, 8 TN).
            u_main = _GLOBAL_U6_UNROLL
            _, k_main, n_main_end = _global_u6_chunk_plan(n_ch, p_lo, cpt_shift, u_main)

            def _leaf_u6_inline(ref):
                return _pos_while_step(
                    n_main_end,
                    u_main,
                    lambda n_pv0, ac: _step_core(
                        n_pv0,
                        ac,
                        u_override=u_main,
                        inline_ref=ref,
                        refill_rem=n_ref_total - n_pv0,
                    ),
                    acc_pk,
                )

            acc_pk = jax.lax.cond(
                k_main > 0,
                lambda: _dispatch_global_val(_leaf_u6_inline),
                lambda: acc_pk,
            )
            n_tail_start = n_main_end
            p_base_post = n_main_end
            n_ref_done = jnp.minimum(n_ref_total, n_main_end)
        else:
            k_main = n_ge3 // unroll
            n_main_end = k_main * unroll

            def _step_nh(it, ac):
                n_pv0 = it * unroll
                ac = _step_core(n_pv0, ac)
                n_rem = jnp.clip(n_ref_total - n_pv0, jnp.int32(0), jnp.int32(unroll))
                _refill_u_dispatch(n_pv0, n_rem)
                return ac

            k_tail4 = jax.lax.shift_right_logical(n_ge3 - n_main_end, 2)
            n_tail_start = n_main_end + jax.lax.shift_left(k_tail4, 2)
            p_base_post = jnp.int32(0)

            if single_kv_ref is not None:
                # Single predicated u12_inline loop handles both full-refill and
                # tail/last-request iterations without duplicating a 1,704-bundle
                # no-refill u12 copy on L61 / unified-KV serving.
                acc_pk = jax.lax.fori_loop(
                    0,
                    k_main,
                    lambda it, ac: _step_core(
                        it * unroll,
                        ac,
                        inline_ref=single_kv_ref,
                        refill_rem=n_ref_total - it * unroll,
                    ),
                    acc_pk,
                )

                if multi_req:
                    k_tail4_ref = jnp.minimum(
                        k_tail4,
                        jax.lax.shift_right_logical(
                            jnp.maximum(n_ref_total - n_main_end, jnp.int32(0)), 2
                        ),
                    )
                    tail4_direct_ok = bool(
                        c.pages_per_seq >= geo.cp * D and not need_ent_clamp
                    )

                    def _step_tail4_single(it, ac):
                        n_pv0 = n_main_end + jax.lax.shift_left(it, 2)
                        ac = _step_core(n_pv0, ac, u_override=4)

                        @pl.when(it < k_tail4_ref)
                        def _do_tail4_burst():
                            sl0 = _kv_slot(n_pv0)
                            if tail4_direct_ok:
                                ent0 = nxt_ent_base + jax.lax.shift_left(
                                    n_pv0 + D - n_ch, cp_shift
                                )
                                slots = [
                                    jnp.bitwise_and(sl0 + ck, d_mask) for ck in range(4)
                                ]
                                pages = [
                                    [
                                        pf_ref[ent0 + (ck * geo.cp + pi)]
                                        for pi in range(geo.cp)
                                    ]
                                    for ck in range(4)
                                ]
                                for ck in range(4):
                                    for pi in range(geo.cp):
                                        start_page(
                                            single_kv_ref,
                                            pages[ck][pi],
                                            geo,
                                            slots[ck],
                                            pi,
                                        )
                            else:
                                for ck in range(4):
                                    _issue_inline_chunk(
                                        single_kv_ref,
                                        n_pv0,
                                        jnp.bitwise_and(sl0 + ck, d_mask),
                                        ck,
                                    )

                        return ac

                    acc_pk = jax.lax.fori_loop(0, k_tail4, _step_tail4_single, acc_pk)
                    n_ref_done = jnp.minimum(
                        n_ref_total, n_main_end
                    ) + jax.lax.shift_left(k_tail4_ref, 2)
                else:
                    acc_pk = jax.lax.fori_loop(
                        0,
                        k_tail4,
                        lambda it, ac: _step_core(
                            n_main_end + jax.lax.shift_left(it, 2),
                            ac,
                            u_override=4,
                        ),
                        acc_pk,
                    )
                    n_ref_done = jnp.minimum(n_ref_total, n_main_end)
            else:
                acc_pk = jax.lax.fori_loop(0, k_main, _step_nh, acc_pk)
                acc_pk = jax.lax.fori_loop(
                    0,
                    k_tail4,
                    lambda it, ac: _step_core(
                        n_main_end + jax.lax.shift_left(it, 2),
                        ac,
                        u_override=4,
                    ),
                    acc_pk,
                )
                n_ref_done = jnp.minimum(n_ref_total, n_main_end)

        # PV-first 1-chunk tail loop with register-carried FP32 denominator sums.
        # Running PV(n_pv) BEFORE QK(n_pv + 2) breaks the dynamic-column VMEM
        # alias barrier on S["w2"] (w2_pb + w2_ls share one allocation) that
        # otherwise serialized PV behind QK's 211-cycle MXU drain + exp2 + vst.
        # Passing None strip accumulators to _qk_chunk_reg preserves the exact
        # per-chunk FP32 reduction tree of _qk_chunk_w2.
        neg0_d2 = w2_ls[pl.ds(0, qg), pl.ds(2 * LANE, LANE)]
        neg1_d2 = w2_ls[pl.ds(0, qg), pl.ds(3 * LANE, LANE)]
        ls0_d2 = w2_ls[pl.ds(0, qg), pl.ds(0, LANE)]
        ls1_d2 = w2_ls[pl.ds(0, qg), pl.ds(LANE, LANE)]

        def _step_d2_pv_first(n_pv, carry):
            ac, ls0, ls1 = carry
            sl_pv = _kv_slot(n_pv)
            sl_qk = _kv_slot(n_pv + 2)
            rel = n_pv - p_base_post
            p_pv_col = jax.lax.shift_left(jnp.bitwise_and(rel, p_slot_mask), cpt_shift)
            p_qk_col = jax.lax.shift_left(
                jnp.bitwise_and(rel + 2, p_slot_mask), cpt_shift
            )
            wait_chunk(geo, sl_qk)
            ac = _pv_chunk(sl_pv, p_pv_col, ac)
            ls0_c, ls1_c = _qk_chunk_reg(
                sl_qk, n_pv + 2, p_qk_col, neg0_d2, neg1_d2, None, None, masked=True
            )
            return ac, ls0 + ls0_c, ls1 + ls1_c

        acc_pk, ls0_d2, ls1_d2 = jax.lax.fori_loop(
            n_tail_start,
            n_ch - 2,
            _step_d2_pv_first,
            (acc_pk, ls0_d2, ls1_d2),
        )
        # Straight-line fused hot tail: issue PV(n_ch - 2) and PV(n_ch - 1) on
        # MXU immediately, overlap own_rows (disjoint S["kb_s"]/S["vb_s"]) with
        # PV's 211-cycle MXU drain, and feed carried (ls0_d2, ls1_d2) directly
        # into _finish_cached with zero intermediate w2_ls VMEM store/reload or
        # branch barriers. Next-Q staging is hoisted once after _issue_tail_next
        # so both n_ch >= 2 and n_ch < 2 share one copy and TN DMAs fire first.
        for off in (2, 1):
            idx = n_ch - off
            acc_pk = _pv_chunk(
                _kv_slot(idx),
                jax.lax.shift_left(
                    jnp.bitwise_and(idx - p_base_post, p_slot_mask), cpt_shift
                ),
                acc_pk,
            )
        lsum_own, dpv_own_pk = _compute_own_rows()
        lsum_c, acc_pk_u = _finish_cached(acc_pk, ls0=ls0_d2, ls1=ls1_d2)
        return lsum_c + lsum_own, acc_pk_u + dpv_own_pk, n_ref_done

    def _run_empty():
        return jnp.zeros((M, 1), jnp.float32), jnp.zeros((qg, LANE), jnp.float32)

    def _run_cached_lt2():
        # Cold path (n_ch in {0, 1}): chunk-0 prologue already ran under
        # @pl.when(n_ch > 0), so n_ch == 1 only runs PV(0) + _finish_cached.
        lsum_c, acc_pk_u = jax.lax.cond(
            n_ch > 0,
            lambda: _finish_cached(
                _pv_chunk(_kv_slot(0), 0, jnp.zeros((qg, LANE), jnp.float32))
            ),
            _run_empty,
        )
        lsum_own, dpv_own_pk = _compute_own_rows()
        return lsum_c + lsum_own, acc_pk_u + dpv_own_pk, jnp.int32(0)

    with _scope("chunk_loop"):
        # Share one masked chunk-0 prologue for all n_ch >= 1: when n_ch >= 3,
        # p_lo >= 2049 > 1023 so masked_pro=True is a bit-exact identity on
        # chunk 0 while reclaiming ~292 static bundles per global call site.
        @pl.when(n_ch > 0)
        def _pro_ch0():
            _run_prologue_chunk0(masked_pro=True)

        lsum_tot, acc_pk, n_ref_done = jax.lax.cond(
            n_ch >= 2, _run_cached_ge2_main, _run_cached_lt2
        )
        if multi_req:
            # Single hoisted tail-next prologue refill shared by both n_ch >= 2
            # and n_ch in {0, 1}. Launches j + 1's HBM prologue DMAs while
            # next-Q staging, output normalization, and S["attn_buf"] store run.
            n_tail_nxt, v_nxt0_tail, slot0_tail = _global_tail_next_plan(
                n_ch,
                n_ref_done,
                n_ref_total,
                n_pro_nxt,
                slot_base,
                slot_base_nxt,
                D,
                single_kv_ref=single_kv_ref is not None,
            )

            @pl.when(n_tail_nxt > 0)
            def _issue_tail_next():
                _issue_next_range(
                    v_nxt0_tail,
                    slot0_tail,
                    n_tail_nxt,
                    fast_group=4 if single_kv_ref is not None else 1,
                    page_loop_pages=(2 if use_fp8_q else 1)
                    if single_kv_ref is None
                    else 0,
                    positive_count=True,
                )

    with _scope("own_rows"):
        if q_tmp is not None and multi_req:
            if use_fp8_q:
                q_tmp[:, :] = pltpu.bitcast(_build_global_q_fp8(k, j_nxt), jnp.uint32)
            else:
                q_tmp[:, :] = _build_global_q_bf16(k, j_nxt)
        res_pk = acc_pk / jnp.maximum(pack_heads(lsum_tot), jnp.float32(1e-30))
        out_all = jnp.concatenate(
            [res_pk[gi * q : (gi + 1) * q, :hd] for gi in range(g)]
            + [res_pk[gi * q : (gi + 1) * q, hd:] for gi in range(g)],
            axis=1,
        )
        if q == 8:
            S["attn_buf"][pl.ds(pl.multiple_of(r0, 8), q), :] = out_all
        elif q == 4 and k.R % 8 == 0:
            r8 = pl.multiple_of(jnp.bitwise_and(r0, -8), 8)

            def _store_even():
                S["attn_buf"][pl.ds(r8, 8), :] = jnp.concatenate(
                    [out_all, jnp.zeros_like(out_all)], axis=0
                )

            def _store_odd():
                prev8 = S["attn_buf"][pl.ds(r8, 8), :]
                S["attn_buf"][pl.ds(r8, 8), :] = jnp.concatenate(
                    [prev8[:4, :], out_all], axis=0
                )

            jax.lax.cond((j & 1) == 0, _store_even, _store_odd)
        else:
            for t in range(q):
                S["attn_buf"][pl.ds(r0 + t, 1), :] = out_all[t : t + 1, :]
    return slot_base_nxt
