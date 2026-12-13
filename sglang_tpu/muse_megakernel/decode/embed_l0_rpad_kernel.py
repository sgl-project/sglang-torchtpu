"""Fused L0 decode megakernel: Vocab Embed + Norms + L0 QKV/Gate/RoPE + L0 RPAd.

Replaces the 3-kernel L0 prologue (`embed_norm` -> `dual_qkv_epi` -> `RPAd_fast`)
and L0's standalone KV-cache scatter with a single Pallas megakernel that:
1. Uses an 8-row `in_r`-predicated HBM vocab gather (`1 MiB` slot buffer, 2x smaller
   HBM fetch per owned token, skips VPU extraction on non-owned tokens).
2. Overlaps `L0 W_qkv` and `L0 W_gate` HBM->VMEM DMAs behind vocab gather + ICI RS + norms.
3. Overlaps `L0 RPAd bkv` HBM->VMEM DMAs behind the pre-attention AG (chip-sharded) or
   ICI sum (replicated), reusing 5-sem 2D-XY AG on `TP=8 B>=128`.
4. Computes `L0 QKV + QK-Norm/RoPE + Gate + L0 RPAd` in VMEM and returns
   `(stream_chip_or_full, gated_attn_0, kv_merged_0)` so `L0` attention is skipped
   and `L0`'s KV write folds into the batched multi-layer KV-write pass.
"""

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp

from sglang_tpu.kernels.decode_collective_bridges_w8 import (
    _COL_STRIP,
    _W8_CID_BASE,
    SUPPORTED_WORLD_SIZES,
    _ag_chip_sharded_half_col_xor1,
    _as_2d_f32,
    _as_dot_scale_f32,
    _dma_wait,
    _dot_fp8_scaled_to_ref,
    _fold_cols_to_128,
    _fori_strips,
    _pick_strip,
    _run_in_vmem_qkv_epilogue_dispatch,
    _signal_barrier,
    _wait_barrier,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
    resolve_step_c_rpa_plan,
)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align_to(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _lookup_local_vocab_rows_fast_8row(
    input_ids_smem,
    embed_hbm,
    partial_emb_buf,
    slot_3d_buf,
    row_sems,
    hit_smem,
    *,
    me,
    actual_rows: int,
    interpret_mode: bool = False,
) -> None:
    """Fast compacted 8-row HBM-DMA vocab gather with a continuous 8-slot circular ring.

    Compacts local vocab hits ``(row_idx, local_id)`` into SMEM and keeps all 8 DMA
    slots (``slot_3d_buf`` ``8 x 8 x H``) continuously saturated across the full batch
    instead of draining every 16-row group, with ``tail_len in {0, 2, 4, 6}`` support.
    """
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    pad_rows = partial_emb_buf.shape[0]
    v_shard, hidden = embed_hbm.shape
    v_start = me * jnp.int32(v_shard)
    v_end = v_start + jnp.int32(v_shard)
    tail_r0 = v_shard & ~7
    tail_len = v_shard - tail_r0
    max_r0 = tail_r0 - 8
    col_w = 2048 if (hidden % 2048 == 0 and not interpret_mode) else (1024 if (hidden % 1024 == 0) else (512 if (hidden % 512 == 0) else _COL_STRIP))
    row_iota_8 = lax.broadcasted_iota(jnp.int32, (8, col_w), 0)
    row_iota_16 = lax.broadcasted_iota(jnp.int32, (16, col_w), 0)

    zero_r = 64 if (pad_rows % 64 == 0 and not interpret_mode) else (32 if (pad_rows % 32 == 0 and not interpret_mode) else 16)
    row_blk_z = jnp.zeros((zero_r, col_w), dtype=jnp.bfloat16)
    for g0 in range(0, pad_rows, zero_r):
        for c0 in range(0, hidden, col_w):
            partial_emb_buf[pl.ds(g0, zero_r), pl.ds(c0, col_w)] = row_blk_z

    def _scan_step(r, cnt):
        tid = input_ids_smem[r]
        in_r = (tid >= v_start) & (tid < v_end)

        def _push(c):
            hit_smem[c * 2] = r
            hit_smem[c * 2 + 1] = tid - v_start
            return c + 1

        return lax.cond(in_r, _push, lambda c: c, cnt)

    hit_cnt = lax.fori_loop(0, actual_rows, _scan_step, jnp.int32(0))

    def _issue_h(h_idx, kk: int):
        lid = hit_smem[h_idx * 2 + 1]
        if tail_len == 0:
            br = pl.multiple_of(
                jnp.minimum((lid >> jnp.int32(3)) << jnp.int32(3), jnp.int32(max_r0)),
                8,
            )
            pltpu.make_async_copy(
                embed_hbm.at[pl.ds(br, 8), :],
                slot_3d_buf.at[kk],
                row_sems.at[kk],
            ).start()
        else:
            in_tail = lid >= jnp.int32(tail_r0)

            def _t():
                if interpret_mode:
                    for c0 in range(0, hidden, col_w):
                        slot_3d_buf[kk, :, pl.ds(c0, col_w)] = jnp.zeros(
                            (8, col_w), dtype=jnp.bfloat16
                        )
                pltpu.make_async_copy(
                    embed_hbm.at[pl.ds(tail_r0, tail_len), :],
                    slot_3d_buf.at[kk, pl.ds(0, tail_len), :],
                    row_sems.at[kk],
                ).start()

            def _b():
                br = pl.multiple_of(
                    jnp.minimum((lid >> jnp.int32(3)) << jnp.int32(3), jnp.int32(max_r0)),
                    8,
                )
                pltpu.make_async_copy(
                    embed_hbm.at[pl.ds(br, 8), :],
                    slot_3d_buf.at[kk],
                    row_sems.at[kk],
                ).start()

            lax.cond(in_tail, _t, _b)

    def _extract_h(h_idx, kk: int):
        dst_r = hit_smem[h_idx * 2]
        lid = hit_smem[h_idx * 2 + 1]
        if tail_len == 0:
            pltpu.make_async_copy(
                slot_3d_buf.at[kk],
                slot_3d_buf.at[kk],
                row_sems.at[kk],
            ).wait()
            eff_r0 = jnp.minimum(
                (lid >> jnp.int32(3)) << jnp.int32(3), jnp.int32(max_r0)
            )
        else:
            in_tail = lid >= jnp.int32(tail_r0)
            lax.cond(
                in_tail,
                lambda: pltpu.make_async_copy(
                    slot_3d_buf.at[kk, pl.ds(0, tail_len), :],
                    slot_3d_buf.at[kk, pl.ds(0, tail_len), :],
                    row_sems.at[kk],
                ).wait(),
                lambda: pltpu.make_async_copy(
                    slot_3d_buf.at[kk],
                    slot_3d_buf.at[kk],
                    row_sems.at[kk],
                ).wait(),
            )
            eff_r0 = jnp.where(
                in_tail,
                jnp.int32(tail_r0),
                jnp.minimum(
                    (lid >> jnp.int32(3)) << jnp.int32(3), jnp.int32(max_r0)
                ),
            )
        sub_r = lid - eff_r0
        g0 = (
            0
            if pad_rows == 16
            else pl.multiple_of((dst_r >> jnp.int32(4)) << jnp.int32(4), 16)
        )
        dst_mask = row_iota_16 == (dst_r & jnp.int32(15))
        src_mask = row_iota_8 == sub_r
        z_bf16 = jnp.bfloat16(0.0)
        for c0 in range(0, hidden, col_w):
            c_sl = pl.ds(c0, col_w)
            blk = slot_3d_buf[kk, :, c_sl]
            row_b = jnp.broadcast_to(
                jnp.sum(jnp.where(src_mask, blk, z_bf16), axis=0, keepdims=True),
                (16, col_w),
            )
            cur = partial_emb_buf[pl.ds(g0, 16), c_sl]
            partial_emb_buf[pl.ds(g0, 16), c_sl] = jnp.where(dst_mask, row_b, cur)

    def _run_hits():
        for k in range(8):
            lax.cond(
                jnp.int32(k) < hit_cnt,
                lambda kk=k: _issue_h(jnp.int32(kk), kk),
                lambda: None,
            )

        def _wave(base):
            for k in range(8):
                h = base + jnp.int32(k)

                def _do_k(h=h, kk=k):
                    _extract_h(h, kk)
                    nxt = h + jnp.int32(8)
                    lax.cond(
                        nxt < hit_cnt,
                        lambda nh=nxt, kk=kk: _issue_h(nh, kk),
                        lambda: None,
                    )

                lax.cond(h < hit_cnt, _do_k, lambda: None)
            return base + jnp.int32(8)

        lax.while_loop(lambda base: base < hit_cnt, _wave, jnp.int32(0))

    lax.cond(hit_cnt > jnp.int32(0), _run_hits, lambda: None)


def _run_l0_qkv_epi_gate_rpad_body(
    *,
    attn_in_vmem,
    w_qkv_buf,
    s_qkv_ref,
    w_gate_buf,
    s_gate_ref,
    cos_sin_ref,
    w_qkv_sem,
    w_gate_sem,
    qkv_vmem,
    rpad_q_vmem,
    rpad_kv_vmem,
    rpad_gate_vmem,
    bkv_vmem_ref,
    state_vmem_ref,
    o_vmem_ref,
    kv_write_vmem_ref,
    init_sv_vmem_ref,
    written_cnt_smem_ref,
    rpad_bkv_sems,
    rpad_cache_write_sem,
    kv_lens_ref,
    page_indices_ref,
    cu_q_lens_ref,
    cu_kv_lens_ref,
    distribution_ref,
    kv_cache_hbm_ref,
    out_gated_ref,
    out_kv_or_cache_ref,
    prestarted_bkv_state,
    world_size: int,
    qkv_norm_eps: float,
    query_scale: float,
    k_scale: float,
    v_scale: float,
    has_rope: bool,
    rpa_sm_scale: float,
    rpa_sliding_window: int | None,
    rpa_k_scale: float,
    rpa_v_scale: float,
    rpa_out_norm_eps: float,
    rpa_cfg: Any,
    rpa_one_block_per_seq: bool,
    rpa_use_grp_vec: bool,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    rpa_skip_kv_write: bool,
    interpret_mode: bool,
    waited_w_qkv: bool,
    d2d2_qkv_ov_info: tuple[int, int, int] = (0, 0, 0),
) -> None:
    """Shared Scope-2 body: QKV projection -> QKV/RoPE epilogue -> Gate -> RPAd."""
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        _run_rpad_vmem_core,
        prepare_and_start_rpad_dmas,
    )

    rows = attn_in_vmem.shape[0]
    hidden = attn_in_vmem.shape[1]
    half_h = hidden // 2
    qkv_cols = w_qkv_buf.shape[1]
    gate_cols = w_gate_buf.shape[1]

    if not waited_w_qkv:
        _dma_wait(w_qkv_buf, w_qkv_sem.at[0])
    ov_gate_cols, ov_bm, other_k0_val = d2d2_qkv_ov_info
    if ov_gate_cols > 0:
        bm = ov_bm
        half_rows = rows // 2
        qtr_rows = rows // 4
        mid_hi = half_rows + qtr_rows
        other_k0 = pl.multiple_of(other_k0_val, 128)
        gate_f32 = rpad_gate_vmem.bitcast(jnp.float32)
        qkv_f32 = qkv_vmem.bitcast(jnp.float32)

        def _qkv_scale(cn: int, tn: int):
            c_sl = pl.ds(cn, tn)
            return (
                s_qkv_ref[c_sl].reshape(1, tn)
                if s_qkv_ref.ndim == 1
                else s_qkv_ref[0:1, c_sl]
            )

        # Finish rows//2 .. 3*rows//4 FIRST: reads qkv_f32[0:rows//4] (aliases 0..rows//2)
        # and writes qkv_vmem[rows//2..3*rows//4] (100% disjoint!).
        for r0 in range(half_rows, mid_hi, bm):
            rs = pl.ds(r0, bm)
            x_oth = attn_in_vmem[rs, pl.ds(other_k0, half_h)]
            rs_q = pl.ds(r0 - half_rows, bm)
            cn_q = 0
            while cn_q < qkv_cols:
                tn_q = min(256, qkv_cols - cn_q)
                c_sl = pl.ds(cn_q, tn_q)
                acc = qkv_f32[rs_q, c_sl] + jnp.dot(
                    x_oth,
                    w_qkv_buf[pl.ds(other_k0, half_h), c_sl],
                    preferred_element_type=jnp.float32,
                )
                qkv_vmem[rs, c_sl] = (acc * _qkv_scale(cn_q, tn_q)).astype(qkv_vmem.dtype)
                cn_q += tn_q

        # Remaining 3*rows//4 .. rows (full K).
        for r0 in range(mid_hi, rows, bm):
            rs = pl.ds(r0, bm)
            x_full = attn_in_vmem[rs, :]
            cn_q = 0
            while cn_q < qkv_cols:
                tn_q = min(256, qkv_cols - cn_q)
                c_sl = pl.ds(cn_q, tn_q)
                acc = jnp.dot(x_full, w_qkv_buf[:, c_sl], preferred_element_type=jnp.float32)
                qkv_vmem[rs, c_sl] = (acc * _qkv_scale(cn_q, tn_q)).astype(qkv_vmem.dtype)
                cn_q += tn_q

        # Finish 0 .. rows//2 LAST: reads gate_f32 (disjoint) and writes qkv_vmem[0..rows//2].
        for r0 in range(0, half_rows, bm):
            rs = pl.ds(r0, bm)
            x_oth = attn_in_vmem[rs, pl.ds(other_k0, half_h)]
            for cn in range(0, ov_gate_cols, 256):
                c_sl = pl.ds(cn, 256)
                acc = gate_f32[rs, c_sl] + jnp.dot(
                    x_oth,
                    w_qkv_buf[pl.ds(other_k0, half_h), c_sl],
                    preferred_element_type=jnp.float32,
                )
                qkv_vmem[rs, c_sl] = (acc * _qkv_scale(cn, 256)).astype(qkv_vmem.dtype)
            if ov_gate_cols < qkv_cols:
                x_full = attn_in_vmem[rs, :]
                cn_r = ov_gate_cols
                while cn_r < qkv_cols:
                    tn_r = min(256, qkv_cols - cn_r)
                    c_sl = pl.ds(cn_r, tn_r)
                    acc = jnp.dot(x_full, w_qkv_buf[:, c_sl], preferred_element_type=jnp.float32)
                    qkv_vmem[rs, c_sl] = (acc * _qkv_scale(cn_r, tn_r)).astype(qkv_vmem.dtype)
                    cn_r += tn_r
    elif ov_gate_cols < 0:
        bm_g = ov_bm
        other_k0 = pl.multiple_of(other_k0_val, 128)
        gate_f32 = rpad_gate_vmem.bitcast(jnp.float32)
        qkv_f32 = qkv_vmem.bitcast(jnp.float32)

        def _g_scale(cn: int, tn: int):
            c_sl = pl.ds(cn, tn)
            return (
                s_gate_ref[c_sl].reshape(1, tn)
                if s_gate_ref.ndim == 1
                else s_gate_ref[0:1, c_sl]
            )

        x_o0 = attn_in_vmem[pl.ds(0, bm_g), pl.ds(other_k0, half_h)]
        x_o1 = attn_in_vmem[pl.ds(bm_g, bm_g), pl.ds(other_k0, half_h)]
        for cn in range(0, gate_cols, 256):
            c_sl = pl.ds(cn, 256)
            w_o = w_gate_buf[pl.ds(other_k0, half_h), c_sl]
            sc = _g_scale(cn, 256)
            # Read ALL bm_g f32 rows of gate_f32 BEFORE writing rpad_gate_vmem[0:bm_g] (`gate_f32[0:bm_g//2]`).
            a0 = (gate_f32[:, c_sl] + jnp.dot(x_o0, w_o, preferred_element_type=jnp.float32)) * sc
            a1 = (qkv_f32[:, c_sl] + jnp.dot(x_o1, w_o, preferred_element_type=jnp.float32)) * sc
            rpad_gate_vmem[pl.ds(0, bm_g), c_sl] = a0.astype(rpad_gate_vmem.dtype)
            rpad_gate_vmem[pl.ds(bm_g, bm_g), c_sl] = a1.astype(rpad_gate_vmem.dtype)
        _dot_fp8_scaled_to_ref(
            attn_in_vmem, w_qkv_buf, s_qkv_ref, 0, qkv_vmem, 0,
            rows=rows, n_cols=qkv_cols,
        )
    else:
        _dot_fp8_scaled_to_ref(
            attn_in_vmem, w_qkv_buf, s_qkv_ref, 0, qkv_vmem, 0,
            rows=rows, n_cols=qkv_cols,
        )
    b2_out_kv = out_kv_or_cache_ref if rpa_skip_kv_write else rpad_kv_vmem

    def _run_epi() -> None:
        _run_in_vmem_qkv_epilogue_dispatch(
            qkv_vmem,
            cos_sin_ref,
            rpad_q_vmem,
            b2_out_kv,
            norm_eps=qkv_norm_eps,
            query_scale=query_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            has_rope=has_rope,
            interpret_mode=interpret_mode,
        )

    if ov_gate_cols >= 0 and (rows == 16 or (rows == 8 and world_size == 8)):
        _dma_wait(w_gate_buf, w_gate_sem.at[0])
        _dot_fp8_scaled_to_ref(
            attn_in_vmem, w_gate_buf, s_gate_ref, 0, rpad_gate_vmem, 0,
            rows=rows, n_cols=gate_cols,
        )
        _run_epi()
    else:
        _run_epi()
        if ov_gate_cols >= 0:
            _dma_wait(w_gate_buf, w_gate_sem.at[0])
            _dot_fp8_scaled_to_ref(
                attn_in_vmem, w_gate_buf, s_gate_ref, 0, rpad_gate_vmem, 0,
                rows=rows, n_cols=gate_cols,
            )

    if prestarted_bkv_state is None:
        prestarted_bkv_state = prepare_and_start_rpad_dmas(
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=distribution_ref,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            bkv_vmem_ref=bkv_vmem_ref,
            bkv_sems=rpad_bkv_sems,
            sliding_window=rpa_sliding_window,
            cfg=rpa_cfg,
            one_block_per_seq=rpa_one_block_per_seq,
            decode_query_size=1,
            kv_pack_dense2=rpa_kv_pack_dense2,
            interpret_mode=interpret_mode,
            b_tokens=rows,
            init_sv_vmem_ref=init_sv_vmem_ref,
            use_grp_vec=rpa_use_grp_vec,
            kv_pack_bd4=rpa_kv_pack_bd4,
        )

    if rpa_kv_pack_bd4:
        step_q = math.gcd(rows, 8)
        for q0 in range(0, rows, step_q):
            q_sl = pl.ds(q0, step_q)
            q_lo_2d = rpad_q_vmem[q_sl, pl.ds(0, 8), :].reshape(step_q * 8, 128)
            q_hi_2d = (
                jnp.roll(q_lo_2d, 64, axis=1)
                if interpret_mode
                else pltpu.roll(q_lo_2d, 64, axis=1)
            )
            rpad_q_vmem[q_sl, pl.ds(8, 8), :] = q_hi_2d.reshape(step_q, 8, 128)
        q_for_rpa = rpad_q_vmem
    elif world_size == 16:
        q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
    else:
        q_for_rpa = rpad_q_vmem

    _run_rpad_vmem_core(
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        distribution_ref=distribution_ref,
        q_vmem_ref=q_for_rpa,
        kv_merged_vmem_ref=b2_out_kv,
        gate_vmem_ref=rpad_gate_vmem,
        kv_cache_hbm_ref=kv_cache_hbm_ref,
        o_out_vmem_ref=out_gated_ref,
        updated_kv_cache_hbm_ref=(None if rpa_skip_kv_write else out_kv_or_cache_ref),
        bkv_vmem_ref=bkv_vmem_ref,
        state_vmem_ref=state_vmem_ref,
        o_vmem_ref=o_vmem_ref,
        kv_write_vmem_ref=kv_write_vmem_ref,
        init_sv_vmem_ref=init_sv_vmem_ref,
        written_cnt_smem_ref=written_cnt_smem_ref,
        bkv_sems=rpad_bkv_sems,
        cache_write_sem=rpad_cache_write_sem,
        sm_scale=rpa_sm_scale,
        sliding_window=rpa_sliding_window,
        k_scale=rpa_k_scale,
        v_scale=rpa_v_scale,
        cfg=rpa_cfg,
        one_block_per_seq=rpa_one_block_per_seq,
        decode_query_size=1,
        in_kernel_pack2=True,
        has_gate=True,
        out_norm_eps=rpa_out_norm_eps,
        kv_pack_dense2=rpa_kv_pack_dense2,
        interpret_mode=interpret_mode,
        prestarted_bkv_state=prestarted_bkv_state,
        use_grp_vec=rpa_use_grp_vec,
        skip_kv_write=rpa_skip_kv_write,
        kv_pack_bd4=rpa_kv_pack_bd4,
    )


def _embed_l0_rpad_chip_sharded_kernel(
    *args,
    world_size: int,
    embed_eps: float,
    l0_eps: float,
    l0_scale_input: bool,
    qkv_norm_eps: float,
    query_scale: float,
    k_scale: float,
    v_scale: float,
    has_rope: bool,
    rpa_sm_scale: float,
    rpa_sliding_window: int | None,
    rpa_k_scale: float,
    rpa_v_scale: float,
    rpa_out_norm_eps: float,
    rpa_cfg: Any,
    rpa_one_block_per_seq: bool,
    rpa_use_grp_vec: bool,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    rpa_skip_kv_write: bool,
    interpret_mode: bool,
    has_init_sv: bool,
    has_kv_write_buf: bool,
    scope1_shapes: tuple,
    scope2_shapes: tuple,
) -> None:
    """2-scope fused L0 chip-sharded kernel: Embed+RS+Norms+AG (Scope 1) -> QKV+Epi+Gate+RPAd (Scope 2)."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        prepare_and_start_rpad_dmas,
    )

    it = iter(args)
    # Scalar prefetch (SMEM)
    input_ids_smem = next(it)
    kv_lens_ref = next(it)
    page_indices_ref = next(it)
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    distribution_ref = next(it)
    # Inputs
    embed_hbm = next(it)
    l0_gain_ref = next(it)
    w_qkv_hbm = next(it)
    s_qkv_ref = next(it)
    w_gate_hbm = next(it)
    s_gate_ref = next(it)
    cos_sin_ref = next(it) if has_rope else None
    kv_cache_hbm_ref = next(it)
    # Outputs
    out_stream_chip_hbm = next(it)
    out_gated_ref = next(it)
    out_kv_or_cache_ref = next(it)
    # Outer scratch
    attn_in_vmem = next(it)
    s_out_buf = next(it)
    attn_pair = next(it)
    w_qkv_buf = next(it)
    w_gate_buf = next(it)
    written_cnt_smem_ref = next(it)
    row_sems = next(it)
    ici_send = next(it)
    ici_recv = next(it)
    d2d1_send = next(it)
    d2d1_recv = next(it)
    ag_ici_send = next(it)
    ag_ici_recv = next(it)
    ag_d2d2_send = next(it)
    ag_d2d2_recv = next(it)
    s_out_sem = next(it)
    w_qkv_sem = next(it)
    w_gate_sem = next(it)
    rpad_bkv_sems = next(it)
    rpad_cache_write_sem = None if rpa_skip_kv_write else next(it)

    rows, hidden = attn_in_vmem.shape
    n_chips = world_size // 2
    r_pair = rows // n_chips

    me = lax.axis_index("model").astype(jnp.int32)
    mate = me ^ jnp.int32(1)
    chip = me >> jnp.int32(1)

    _signal_barrier(me, world_size)

    def _scope1_embed(*s1_refs) -> None:
        (
            partial_emb_buf,
            slot_3d_buf,
            ici_pair_recv,
            my_pair_bf16,
            mate_pair_bf16,
            emb_3d_buf,
            hit_smem,
        ) = s1_refs
        _lookup_local_vocab_rows_fast_8row(
            input_ids_smem,
            embed_hbm,
            partial_emb_buf,
            slot_3d_buf,
            row_sems,
            hit_smem,
            me=me,
            actual_rows=rows,
            interpret_mode=interpret_mode,
        )
        _wait_barrier(world_size)
        # Start L0 W_qkv and W_gate DMAs after vocab lookup so random-access row
        # gathers suffer 0 HBM DMA contention while still hiding behind RS+Norms+AG.
        pltpu.make_async_copy(w_qkv_hbm, w_qkv_buf, w_qkv_sem.at[0]).start()
        pltpu.make_async_copy(w_gate_hbm, w_gate_buf, w_gate_sem.at[0]).start()

        use_half_s1 = r_pair >= 8
        if not use_half_s1:
            col_p = 1024 if (hidden % 1024 == 0 and not interpret_mode) else 512
            for p in range(n_chips // 2):
                r16 = pl.ds(16 * p, 16)
                for c0 in range(0, hidden, col_p):
                    c_sl = pl.ds(c0, col_p)
                    blk16 = partial_emb_buf[r16, c_sl]
                    emb_3d_buf[2 * p, :, c_sl] = blk16[0:8, :]
                    emb_3d_buf[2 * p + 1, :, c_sl] = blk16[8:16, :]
            c_ici = []
            for d in range(1, n_chips):
                peer = me ^ jnp.int32(d << 1)
                op = pltpu.make_async_remote_copy(
                    emb_3d_buf.at[chip ^ jnp.int32(d)],
                    ici_pair_recv.at[d - 1],
                    ici_send.at[d - 1],
                    ici_recv.at[d - 1],
                    device_id=(peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                op.start()
                c_ici.append(op)
            for op in c_ici:
                op.wait()
            for c0 in range(0, hidden, col_p):
                c_sl = pl.ds(c0, col_p)
                tot_pair = emb_3d_buf[chip, :, c_sl].astype(jnp.float32)
                for slot in range(n_chips - 1):
                    tot_pair = tot_pair + ici_pair_recv[slot, :, c_sl].astype(jnp.float32)
                my_pair_bf16[:, c_sl] = tot_pair.astype(jnp.bfloat16)

            c_d2d = pltpu.make_async_remote_copy(
                my_pair_bf16,
                mate_pair_bf16,
                d2d1_send.at[0],
                d2d1_recv.at[0],
                device_id=(mate,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            c_d2d.start()
            c_d2d.wait()
        else:
            half_h_s1 = hidden // 2
            side_s1 = me & jnp.int32(1)
            other_side_s1 = jnp.int32(1) - side_s1
            side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
            oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)

            # Half-col XOR=1 pre-D2D -> Half-col ICI RS (-50% ICI bytes) -> Half-col post-D2D.
            col_s1_blk = 1024 if (half_h_s1 % 1024 == 0 and r_pair <= 16) else 512
            if r_pair == 8:
                c_pre = pltpu.make_async_remote_copy(
                    partial_emb_buf.at[:, pl.ds(oth_h0_s1, half_h_s1)],
                    attn_in_vmem.at[:, pl.ds(0, half_h_s1)],
                    ag_d2d2_send.at[0],
                    ag_d2d2_recv.at[0],
                    device_id=(mate,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                c_pre.start()
                c_pre.wait()
                c_ici = [None] * (n_chips - 1)
                my_pair = chip >> jnp.int32(1)

                def _pack_pair_3d(p_idx) -> None:
                    r16 = pl.ds(pl.multiple_of(p_idx << jnp.int32(4), 16), 16)
                    for c0 in range(0, half_h_s1, col_s1_blk):
                        c_l = pl.ds(c0, col_s1_blk)
                        cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_s1_blk)
                        blk16 = (
                            partial_emb_buf[r16, cs_s].astype(jnp.float32)
                            + attn_in_vmem[r16, c_l].astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                        emb_3d_buf[2 * p_idx, :, c_l] = blk16[0:8, :]
                        emb_3d_buf[2 * p_idx + 1, :, c_l] = blk16[8:16, :]

                def _start_r8_ici(slot_d: int) -> None:
                    peer = me ^ jnp.int32(slot_d << 1)
                    op = pltpu.make_async_remote_copy(
                        emb_3d_buf.at[chip ^ jnp.int32(slot_d)],
                        ici_pair_recv.at[slot_d - 1, :, pl.ds(0, half_h_s1)],
                        ici_send.at[slot_d - 1],
                        ici_recv.at[slot_d - 1],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    op.start()
                    c_ici[slot_d - 1] = op

                # Pack remote pairs first and start both peer ICI copies immediately so remaining
                # packing overlaps behind active transfers; pack local pair last.
                for dp in range(1, n_chips // 2):
                    p_rem = my_pair ^ jnp.int32(dp)
                    _pack_pair_3d(p_rem)
                    _start_r8_ici(2 * dp)
                    _start_r8_ici(2 * dp + 1)
                _pack_pair_3d(my_pair)
                _start_r8_ici(1)
                for op in c_ici:
                    op.wait()
                for c0 in range(0, half_h_s1, col_s1_blk):
                    c_l = pl.ds(c0, col_s1_blk)
                    tot_pair = emb_3d_buf[chip, :, c_l].astype(jnp.float32)
                    for slot in range(n_chips - 1):
                        tot_pair = tot_pair + ici_pair_recv[slot, :, c_l].astype(jnp.float32)
                    my_pair_bf16[:, c_l] = tot_pair.astype(jnp.bfloat16)
            else:
                # Split pre-D2D into far/near halves so far-half ICI starts behind near-half D2D.
                half_rows_s1 = rows // 2
                far_bit = jnp.int32(1) - (
                    (chip >> jnp.int32(2 if n_chips == 8 else 1)) & jnp.int32(1)
                )
                far_r0 = pl.multiple_of(far_bit * half_rows_s1, 16)
                near_r0 = pl.multiple_of((jnp.int32(1) - far_bit) * half_rows_s1, 16)
                c_pre_far = pltpu.make_async_remote_copy(
                    partial_emb_buf.at[pl.ds(far_r0, half_rows_s1), pl.ds(oth_h0_s1, half_h_s1)],
                    attn_in_vmem.at[pl.ds(far_r0, half_rows_s1), pl.ds(0, half_h_s1)],
                    ag_d2d2_send.at[0],
                    ag_d2d2_recv.at[0],
                    device_id=(mate,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                c_pre_near = pltpu.make_async_remote_copy(
                    partial_emb_buf.at[pl.ds(near_r0, half_rows_s1), pl.ds(oth_h0_s1, half_h_s1)],
                    attn_in_vmem.at[pl.ds(near_r0, half_rows_s1), pl.ds(0, half_h_s1)],
                    d2d1_send.at[0],
                    d2d1_recv.at[0],
                    device_id=(mate,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                c_pre_far.start()
                c_pre_near.start()
                c_pre_far.wait()

                chip_r0 = pl.multiple_of(chip * r_pair, 16)
                bm_sum = _pick_strip(r_pair, 32)

                def _sum_chip_rows(base_r0) -> None:
                    for r0_s in range(0, r_pair, bm_sum):
                        rs_s = pl.ds(pl.multiple_of(base_r0 + r0_s, 16), bm_sum)
                        for c0 in range(0, half_h_s1, 512):
                            c_l = pl.ds(c0, 512)
                            cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), 512)
                            partial_emb_buf[rs_s, cs_s] = (
                                partial_emb_buf[rs_s, cs_s].astype(jnp.float32)
                                + attn_in_vmem[rs_s, c_l].astype(jnp.float32)
                            ).astype(jnp.bfloat16)

                c_ici = [None] * (n_chips - 1)

                def _launch_ici(d: int) -> None:
                    peer = me ^ jnp.int32(d << 1)
                    peer_r0 = pl.multiple_of((chip ^ jnp.int32(d)) * r_pair, 16)
                    _sum_chip_rows(peer_r0)
                    op = pltpu.make_async_remote_copy(
                        partial_emb_buf.at[pl.ds(peer_r0, r_pair), pl.ds(side_h0_s1, half_h_s1)],
                        ici_pair_recv.at[d - 1, :, pl.ds(0, half_h_s1)],
                        ici_send.at[d - 1],
                        ici_recv.at[d - 1],
                        device_id=(peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    )
                    op.start()
                    c_ici[d - 1] = op

                far_ds = (7, 6, 5, 4) if n_chips == 8 else (3, 2)
                near_ds = (3, 2, 1) if n_chips == 8 else (1,)
                for d in far_ds:
                    _launch_ici(d)
                c_pre_near.wait()
                for d in near_ds:
                    _launch_ici(d)
                _sum_chip_rows(chip_r0)
                for op in c_ici:
                    op.wait()
                for c0 in range(0, half_h_s1, col_s1_blk):
                    c_l = pl.ds(c0, col_s1_blk)
                    c_g = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_s1_blk)
                    tot_pair = partial_emb_buf[pl.ds(chip_r0, r_pair), c_g].astype(jnp.float32)
                    for slot in range(n_chips - 1):
                        tot_pair = tot_pair + ici_pair_recv[slot, :, c_l].astype(jnp.float32)
                    my_pair_bf16[:, c_l] = tot_pair.astype(jnp.bfloat16)

            c_d2d = pltpu.make_async_remote_copy(
                my_pair_bf16.at[:, pl.ds(0, half_h_s1)],
                mate_pair_bf16.at[:, pl.ds(0, half_h_s1)],
                d2d1_send.at[0],
                d2d1_recv.at[0],
                device_id=(mate,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            c_d2d.start()

        if r_pair <= 32:
            col_blk = 1024 if (r_pair <= 16 and hidden % 1024 == 0) else 512
            if not use_half_s1:
                sq0 = jnp.zeros((r_pair, 128), dtype=jnp.float32)
                for c0 in range(0, hidden, col_blk):
                    c_sl = pl.ds(c0, col_blk)
                    v = my_pair_bf16[:, c_sl].astype(jnp.float32) + mate_pair_bf16[
                        :, c_sl
                    ].astype(jnp.float32)
                    s_out_buf[:, c_sl] = v
                    sq0 = sq0 + _fold_cols_to_128(v * v)
            else:
                half_h_s1 = hidden // 2
                side_s1 = me & jnp.int32(1)
                other_side_s1 = jnp.int32(1) - side_s1
                side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
                oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)
                col_blk_h = 1024 if (r_pair <= 16 and half_h_s1 % 1024 == 0) else 512
                sq0 = jnp.zeros((r_pair, 128), dtype=jnp.float32)
                # Overlap local half unpack + sq0 accumulation under c_d2d.
                for c0 in range(0, half_h_s1, col_blk_h):
                    c_l = pl.ds(c0, col_blk_h)
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_blk_h)
                    vs = my_pair_bf16[:, c_l].astype(jnp.float32)
                    s_out_buf[:, cs_s] = vs
                    sq0 = sq0 + _fold_cols_to_128(vs * vs)
                c_d2d.wait()
                for c0 in range(0, half_h_s1, col_blk_h):
                    c_l = pl.ds(c0, col_blk_h)
                    cs_o = pl.ds(pl.multiple_of(oth_h0_s1 + c0, 128), col_blk_h)
                    vo = mate_pair_bf16[:, c_l].astype(jnp.float32)
                    s_out_buf[:, cs_o] = vo
                    sq0 = sq0 + _fold_cols_to_128(vo * vo)
            inv0 = lax.rsqrt(
                jnp.sum(sq0, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                + jnp.float32(embed_eps)
            )
            sq1 = jnp.zeros((r_pair, 128), dtype=jnp.float32)
            for c0 in range(0, hidden, col_blk):
                c_sl = pl.ds(c0, col_blk)
                st = (s_out_buf[:, c_sl] * inv0).astype(jnp.bfloat16).astype(jnp.float32)
                s_out_buf[:, c_sl] = st
                lv = st * l0_gain_ref[0:1, c_sl] if l0_scale_input else st
                sq1 = sq1 + _fold_cols_to_128(lv * lv)
            pltpu.make_async_copy(s_out_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()
            inv1 = lax.rsqrt(
                jnp.sum(sq1, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                + jnp.float32(l0_eps)
            )
            # Scope-2 half-col AG only reads me's own side_h0:side_h0+half_h slice of attn_pair.
            half_h_a = hidden // 2
            side_a0 = pl.multiple_of((me & jnp.int32(1)) * half_h_a, 128)
            col_blk_a = 1024 if (r_pair <= 16 and half_h_a % 1024 == 0) else 512
            for c0 in range(0, half_h_a, col_blk_a):
                c_sl = pl.ds(pl.multiple_of(side_a0 + c0, 128), col_blk_a)
                st = s_out_buf[:, c_sl]
                g0 = l0_gain_ref[0:1, c_sl]
                a0 = (st * g0) * inv1 if l0_scale_input else (st * inv1) * g0
                attn_pair[:, c_sl] = a0.astype(jnp.bfloat16)
        else:
            half_h_s1 = hidden // 2
            side_s1 = me & jnp.int32(1)
            other_side_s1 = jnp.int32(1) - side_s1
            side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
            oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)
            bm = _pick_strip(r_pair, 32)
            n_half_512 = half_h_s1 // 512
            for r0_loc in range(0, r_pair, bm):
                rs_loc = pl.ds(r0_loc, bm)
                for c0_idx in range(n_half_512):
                    c_l = pl.ds(c0_idx * 512, 512)
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0_idx * 512, 128), 512)
                    s_out_buf[rs_loc, cs_s] = my_pair_bf16[rs_loc, c_l].astype(jnp.float32)
            c_d2d.wait()

            def _norms_pair(r0):
                rs = pl.ds(r0, bm)
                sq0 = jnp.zeros((bm, 128), dtype=jnp.float32)
                for c0_idx in range(n_half_512):
                    c_l = pl.ds(c0_idx * 512, 512)
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0_idx * 512, 128), 512)
                    cs_o = pl.ds(pl.multiple_of(oth_h0_s1 + c0_idx * 512, 128), 512)
                    vs = s_out_buf[rs, cs_s]
                    vo = mate_pair_bf16[rs, c_l].astype(jnp.float32)
                    s_out_buf[rs, cs_o] = vo
                    sq0 = sq0 + _fold_cols_to_128(vs * vs) + _fold_cols_to_128(vo * vo)
                inv0 = lax.rsqrt(
                    jnp.sum(sq0, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                    + jnp.float32(embed_eps)
                )
                sq1 = jnp.zeros((bm, 128), dtype=jnp.float32)
                for c0 in range(0, hidden, 512):
                    c_sl = pl.ds(c0, 512)
                    st = (s_out_buf[rs, c_sl] * inv0).astype(jnp.bfloat16).astype(jnp.float32)
                    s_out_buf[rs, c_sl] = st
                    lv = st * l0_gain_ref[0:1, c_sl] if l0_scale_input else st
                    sq1 = sq1 + _fold_cols_to_128(lv * lv)
                inv1 = lax.rsqrt(
                    jnp.sum(sq1, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                    + jnp.float32(l0_eps)
                )
                for c0 in range(0, half_h_s1, 512):
                    c_sl = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), 512)
                    st = s_out_buf[rs, c_sl]
                    g0 = l0_gain_ref[0:1, c_sl]
                    a0 = (st * g0) * inv1 if l0_scale_input else (st * inv1) * g0
                    attn_pair[rs, c_sl] = a0.astype(jnp.bfloat16)

            _fori_strips(r_pair, bm, _norms_pair)
            pltpu.make_async_copy(s_out_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()

    pl.run_scoped(_scope1_embed, *scope1_shapes)

    def _scope2_rpad(*s2_refs) -> None:
        s2_it = iter(s2_refs)
        ag_3d_buf = next(s2_it)
        qkv_vmem = next(s2_it)
        rpad_q_vmem = next(s2_it)
        rpad_kv_vmem = None if rpa_skip_kv_write else next(s2_it)
        rpad_gate_vmem = next(s2_it)
        bkv_vmem_ref = next(s2_it)
        state_vmem_ref = next(s2_it)
        o_vmem_ref = next(s2_it)
        kv_write_vmem_ref = next(s2_it) if has_kv_write_buf else None
        init_sv_vmem_ref = next(s2_it) if has_init_sv else None

        pre_state_holder: list = []
        use_bkv_in_ici = True

        def _start_bkv_in_ici() -> None:
            pre_state = prepare_and_start_rpad_dmas(
                kv_lens_ref=kv_lens_ref,
                page_indices_ref=page_indices_ref,
                cu_q_lens_ref=cu_q_lens_ref,
                cu_kv_lens_ref=cu_kv_lens_ref,
                distribution_ref=distribution_ref,
                kv_cache_hbm_ref=kv_cache_hbm_ref,
                bkv_vmem_ref=bkv_vmem_ref,
                bkv_sems=rpad_bkv_sems,
                sliding_window=rpa_sliding_window,
                cfg=rpa_cfg,
                one_block_per_seq=rpa_one_block_per_seq,
                decode_query_size=1,
                kv_pack_dense2=rpa_kv_pack_dense2,
                interpret_mode=interpret_mode,
                b_tokens=rows,
                init_sv_vmem_ref=init_sv_vmem_ref,
                use_grp_vec=rpa_use_grp_vec,
                kv_pack_bd4=rpa_kv_pack_bd4,
            )
            pre_state_holder.append(pre_state)

        half_h_s2 = hidden // 2
        qkv_cols_s2 = w_qkv_buf.shape[1]
        gate_cols_s2 = rpad_gate_vmem.shape[1]
        bm_ov = _pick_strip(rows // 4, 64) if rows >= 64 else 0
        can_d2d2_qkv = (
            not interpret_mode
            and (r_pair in (64, 128) or (r_pair == 32 and rows == 256))
            and rows >= 64
            and bm_ov == 64
            and half_h_s2 % 128 == 0
            and gate_cols_s2 >= 512
            and qkv_cols_s2 >= 512
            and (rows // 2) % bm_ov == 0
        )
        if can_d2d2_qkv:
            side_s2 = me & jnp.int32(1)
            other_side_s2 = jnp.int32(1) - side_s2
            side_k0_s2 = pl.multiple_of(side_s2 * half_h_s2, 128)
            other_k0_s2 = pl.multiple_of(other_side_s2 * half_h_s2, 128)
            ov_gate_cols = (min(gate_cols_s2, qkv_cols_s2) // 256) * 256  # 1024 (TP=8) or 512 (TP=16)
            half_rows_ov = rows // 2
            qtr_rows_ov = rows // 4
            mid_hi_ov = half_rows_ov + qtr_rows_ov

            def _during_d2d2_qkv() -> None:
                _dma_wait(w_qkv_buf, w_qkv_sem.at[0])
                gate_f32 = rpad_gate_vmem.bitcast(jnp.float32)
                qkv_f32 = qkv_vmem.bitcast(jnp.float32)
                for r0 in range(0, half_rows_ov, bm_ov):
                    rs = pl.ds(r0, bm_ov)
                    x_h = attn_in_vmem[rs, pl.ds(side_k0_s2, half_h_s2)]
                    for cn in range(0, ov_gate_cols, 256):
                        c_sl = pl.ds(cn, 256)
                        gate_f32[rs, c_sl] = jnp.dot(
                            x_h,
                            w_qkv_buf[pl.ds(side_k0_s2, half_h_s2), c_sl],
                            preferred_element_type=jnp.float32,
                        )
                for r0 in range(half_rows_ov, mid_hi_ov, bm_ov):
                    rs = pl.ds(r0, bm_ov)
                    x_h = attn_in_vmem[rs, pl.ds(side_k0_s2, half_h_s2)]
                    rs_q = pl.ds(r0 - half_rows_ov, bm_ov)
                    cn_q = 0
                    while cn_q < qkv_cols_s2:
                        tn_q = min(256, qkv_cols_s2 - cn_q)
                        c_sl = pl.ds(cn_q, tn_q)
                        qkv_f32[rs_q, c_sl] = jnp.dot(
                            x_h,
                            w_qkv_buf[pl.ds(side_k0_s2, half_h_s2), c_sl],
                            preferred_element_type=jnp.float32,
                        )
                        cn_q += tn_q

            d2d2_cb_s2 = _during_d2d2_qkv
            d2d2_ov_info = (ov_gate_cols, bm_ov, other_k0_s2)
        elif not interpret_mode and (rows in (64, 128)) and half_h_s2 % 128 == 0 and gate_cols_s2 >= 512:
            side_s2 = me & jnp.int32(1)
            other_side_s2 = jnp.int32(1) - side_s2
            side_k0_s2 = pl.multiple_of(side_s2 * half_h_s2, 128)
            other_k0_s2 = pl.multiple_of(other_side_s2 * half_h_s2, 128)
            bm_g = rows // 2

            def _during_d2d2_gate() -> None:
                _dma_wait(w_gate_buf, w_gate_sem.at[0])
                gate_f32 = rpad_gate_vmem.bitcast(jnp.float32)
                qkv_f32 = qkv_vmem.bitcast(jnp.float32)
                x0 = attn_in_vmem[pl.ds(0, bm_g), pl.ds(side_k0_s2, half_h_s2)]
                x1 = attn_in_vmem[pl.ds(bm_g, bm_g), pl.ds(side_k0_s2, half_h_s2)]
                for cn in range(0, gate_cols_s2, 256):
                    c_sl = pl.ds(cn, 256)
                    w_sl = w_gate_buf[pl.ds(side_k0_s2, half_h_s2), c_sl]
                    gate_f32[:, c_sl] = jnp.dot(x0, w_sl, preferred_element_type=jnp.float32)
                    qkv_f32[:, c_sl] = jnp.dot(x1, w_sl, preferred_element_type=jnp.float32)
                _dma_wait(w_qkv_buf, w_qkv_sem.at[0])

            d2d2_cb_s2 = _during_d2d2_gate
            d2d2_ov_info = (-1, bm_g, other_k0_s2)
        else:
            d2d2_cb_s2 = lambda: _dma_wait(w_qkv_buf, w_qkv_sem.at[0])
            d2d2_ov_info = (0, 0, 0)

        _ag_chip_sharded_half_col_xor1(
            attn_pair,
            attn_in_vmem,
            ag_ici_send,
            ag_ici_recv,
            ag_d2d2_send,
            ag_d2d2_recv,
            me=me,
            world_size=world_size,
            ag_3d_buf=ag_3d_buf,
            during_ici_fn=(_start_bkv_in_ici if use_bkv_in_ici else None),
            during_d2d2_fn=d2d2_cb_s2,
            r_pair_in=r_pair,
            copy_local_from_pair=True,
            during_ici_early=(
                use_bkv_in_ici
                and ((world_size == 16 and r_pair >= 16) or (world_size == 8 and r_pair >= 32))
            ),
        )
        _run_l0_qkv_epi_gate_rpad_body(
            attn_in_vmem=attn_in_vmem,
            w_qkv_buf=w_qkv_buf,
            s_qkv_ref=s_qkv_ref,
            w_gate_buf=w_gate_buf,
            s_gate_ref=s_gate_ref,
            cos_sin_ref=cos_sin_ref,
            w_qkv_sem=w_qkv_sem,
            w_gate_sem=w_gate_sem,
            qkv_vmem=qkv_vmem,
            rpad_q_vmem=rpad_q_vmem,
            rpad_kv_vmem=rpad_kv_vmem,
            rpad_gate_vmem=rpad_gate_vmem,
            bkv_vmem_ref=bkv_vmem_ref,
            state_vmem_ref=state_vmem_ref,
            o_vmem_ref=o_vmem_ref,
            kv_write_vmem_ref=kv_write_vmem_ref,
            init_sv_vmem_ref=init_sv_vmem_ref,
            written_cnt_smem_ref=written_cnt_smem_ref,
            rpad_bkv_sems=rpad_bkv_sems,
            rpad_cache_write_sem=rpad_cache_write_sem,
            kv_lens_ref=kv_lens_ref,
            page_indices_ref=page_indices_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=distribution_ref,
            kv_cache_hbm_ref=kv_cache_hbm_ref,
            out_gated_ref=out_gated_ref,
            out_kv_or_cache_ref=out_kv_or_cache_ref,
            prestarted_bkv_state=(pre_state_holder[0] if pre_state_holder else None),
            world_size=world_size,
            qkv_norm_eps=qkv_norm_eps,
            query_scale=query_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            has_rope=has_rope,
            rpa_sm_scale=rpa_sm_scale,
            rpa_sliding_window=rpa_sliding_window,
            rpa_k_scale=rpa_k_scale,
            rpa_v_scale=rpa_v_scale,
            rpa_out_norm_eps=rpa_out_norm_eps,
            rpa_cfg=rpa_cfg,
            rpa_one_block_per_seq=rpa_one_block_per_seq,
            rpa_use_grp_vec=rpa_use_grp_vec,
            rpa_kv_pack_dense2=rpa_kv_pack_dense2,
            rpa_kv_pack_bd4=rpa_kv_pack_bd4,
            rpa_skip_kv_write=rpa_skip_kv_write,
            interpret_mode=interpret_mode,
            waited_w_qkv=True,
            d2d2_qkv_ov_info=d2d2_ov_info,
        )

    pl.run_scoped(_scope2_rpad, *scope2_shapes)
    _dma_wait(out_stream_chip_hbm, s_out_sem.at[0])


def _embed_l0_rpad_replicated_b16_kernel(
    *args,
    world_size: int,
    embed_eps: float,
    l0_eps: float,
    l0_scale_input: bool,
    qkv_norm_eps: float,
    query_scale: float,
    k_scale: float,
    v_scale: float,
    has_rope: bool,
    rpa_sm_scale: float,
    rpa_sliding_window: int | None,
    rpa_k_scale: float,
    rpa_v_scale: float,
    rpa_out_norm_eps: float,
    rpa_cfg: Any,
    rpa_one_block_per_seq: bool,
    rpa_use_grp_vec: bool,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    rpa_skip_kv_write: bool,
    interpret_mode: bool,
    has_init_sv: bool,
    has_kv_write_buf: bool,
) -> None:
    """Single-scope fused L0 replicated `B in {8, 16}` kernel: Embed+AR+Norms -> QKV+Epi+Gate+RPAd."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        prepare_and_start_rpad_dmas,
    )

    it = iter(args)
    input_ids_smem = next(it)
    kv_lens_ref = next(it)
    page_indices_ref = next(it)
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    distribution_ref = next(it)
    embed_hbm = next(it)
    l0_gain_ref = next(it)
    w_qkv_hbm = next(it)
    s_qkv_ref = next(it)
    w_gate_hbm = next(it)
    s_gate_ref = next(it)
    cos_sin_ref = next(it) if has_rope else None
    kv_cache_hbm_ref = next(it)
    out_stream_hbm = next(it)
    out_gated_ref = next(it)
    out_kv_or_cache_ref = next(it)
    # Scratch
    partial_emb_buf = next(it)
    slot_3d_buf = next(it)
    mate_buf = next(it)
    ici_buf = next(it)
    s_out_buf = next(it)
    attn_in_vmem = next(it)
    w_qkv_buf = next(it)
    w_gate_buf = next(it)
    qkv_vmem = next(it)
    rpad_q_vmem = next(it)
    rpad_kv_vmem = None if rpa_skip_kv_write else next(it)
    rpad_gate_vmem = next(it)
    bkv_vmem_ref = next(it)
    state_vmem_ref = next(it)
    o_vmem_ref = next(it)
    kv_write_vmem_ref = next(it) if has_kv_write_buf else None
    init_sv_vmem_ref = next(it) if has_init_sv else None
    written_cnt_smem_ref = next(it)
    row_sems = next(it)
    d2d_send = next(it)
    d2d_recv = next(it)
    ici_send = next(it)
    ici_recv = next(it)
    s_out_sem = next(it)
    w_qkv_sem = next(it)
    w_gate_sem = next(it)
    rpad_bkv_sems = next(it)
    rpad_cache_write_sem = None if rpa_skip_kv_write else next(it)
    hit_smem = next(it)

    actual_rows = out_stream_hbm.shape[0]
    pad_rows, hidden = partial_emb_buf.shape
    n_chips = world_size // 2
    me = lax.axis_index("model").astype(jnp.int32)
    mate = me ^ jnp.int32(1)

    _signal_barrier(me, world_size)

    _lookup_local_vocab_rows_fast_8row(
        input_ids_smem,
        embed_hbm,
        partial_emb_buf,
        slot_3d_buf,
        row_sems,
        hit_smem,
        me=me,
        actual_rows=actual_rows,
        interpret_mode=interpret_mode,
    )
    _wait_barrier(world_size)
    # Start L0 W_qkv and W_gate DMAs after vocab lookup to avoid HBM contention.
    pltpu.make_async_copy(w_qkv_hbm, w_qkv_buf, w_qkv_sem.at[0]).start()
    pltpu.make_async_copy(w_gate_hbm, w_gate_buf, w_gate_sem.at[0]).start()

    half_h = hidden // 2
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side
    side_h0 = pl.multiple_of(side * half_h, 128)
    oth_h0 = pl.multiple_of(other_side * half_h, 128)

    # Half-col XOR=1 D2D (-50% D2D bytes); slice actual_rows (8 vs 16) when rows==8.
    c1_src = (
        partial_emb_buf.at[:, pl.ds(oth_h0, half_h)]
        if pad_rows == actual_rows
        else partial_emb_buf.at[pl.ds(0, actual_rows), pl.ds(oth_h0, half_h)]
    )
    c1 = pltpu.make_async_remote_copy(
        c1_src,
        mate_buf.at[:, pl.ds(0, half_h)],
        d2d_send.at[0],
        d2d_recv.at[0],
        device_id=(mate,),
        device_id_type=pl.DeviceIdType.MESH,
    )
    c1.start()
    c1.wait()

    col_blk = 1024 if (half_h % 1024 == 0) else 512
    a_r_sl = pl.ds(0, actual_rows)
    for c0 in range(0, half_h, col_blk):
        c_l = pl.ds(c0, col_blk)
        c_g = pl.ds(pl.multiple_of(side_h0 + c0, 128), col_blk)
        v = partial_emb_buf[a_r_sl, c_g].astype(jnp.float32) + mate_buf[:, c_l].astype(
            jnp.float32
        )
        mate_buf[:, c_l] = v.astype(jnp.bfloat16)

    c2 = [None] * (n_chips - 1)
    hop_order = (7, 6, 5, 3, 4, 2, 1) if n_chips == 8 else (3, 2, 1)
    for d in hop_order:
        peer = me ^ jnp.int32(d << 1)
        op = pltpu.make_async_remote_copy(
            mate_buf.at[:, pl.ds(0, half_h)],
            ici_buf.at[d - 1, :, pl.ds(0, half_h)],
            ici_send.at[d - 1],
            ici_recv.at[d - 1],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op.start()
        c2[d - 1] = op
    # Overlap L0 RPAd bkv DMAs behind the 1-shot half-col ICI all-reduce!
    pre_state = prepare_and_start_rpad_dmas(
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        distribution_ref=distribution_ref,
        kv_cache_hbm_ref=kv_cache_hbm_ref,
        bkv_vmem_ref=bkv_vmem_ref,
        bkv_sems=rpad_bkv_sems,
        sliding_window=rpa_sliding_window,
        cfg=rpa_cfg,
        one_block_per_seq=rpa_one_block_per_seq,
        decode_query_size=1,
        kv_pack_dense2=rpa_kv_pack_dense2,
        interpret_mode=interpret_mode,
        b_tokens=actual_rows,
        init_sv_vmem_ref=init_sv_vmem_ref,
        use_grp_vec=rpa_use_grp_vec,
        kv_pack_bd4=rpa_kv_pack_bd4,
    )
    for op in c2:
        op.wait()

    for c0 in range(0, half_h, col_blk):
        c_l = pl.ds(c0, col_blk)
        c_g = pl.ds(pl.multiple_of(side_h0 + c0, 128), col_blk)
        tot = mate_buf[:, c_l].astype(jnp.float32)
        for slot in range(n_chips - 1):
            tot = tot + ici_buf[slot, :, c_l].astype(jnp.float32)
        s_out_buf[:, c_g] = tot
        mate_buf[:, c_l] = tot.astype(jnp.bfloat16)

    # Swap reduced half-col sum (bf16) into mate's unused upper half [half_h:hidden]
    # so c3.start() cannot race with side=0 reading partial_emb_buf[:, 0:half_h].
    c3 = pltpu.make_async_remote_copy(
        mate_buf.at[:, pl.ds(0, half_h)],
        mate_buf.at[:, pl.ds(half_h, half_h)],
        d2d_send.at[0],
        d2d_recv.at[0],
        device_id=(mate,),
        device_id_type=pl.DeviceIdType.MESH,
    )
    c3.start()
    sq0_h = jnp.zeros((actual_rows, 128), dtype=jnp.float32)
    for c0 in range(0, half_h, col_blk):
        c_g = pl.ds(pl.multiple_of(side_h0 + c0, 128), col_blk)
        tot = s_out_buf[:, c_g]
        sq0_h = sq0_h + _fold_cols_to_128(tot * tot)
    c3.wait()

    sq0 = sq0_h
    for c0 in range(0, half_h, col_blk):
        c_hi = pl.ds(pl.multiple_of(half_h + c0, 128), col_blk)
        c_o = pl.ds(pl.multiple_of(oth_h0 + c0, 128), col_blk)
        v_o = mate_buf[:, c_hi].astype(jnp.float32)
        s_out_buf[:, c_o] = v_o
        sq0 = sq0 + _fold_cols_to_128(v_o * v_o)
    inv0 = lax.rsqrt(
        jnp.sum(sq0, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
        + jnp.float32(embed_eps)
    )
    col_blk_full = 1024 if (hidden % 1024 == 0) else 512
    sq1 = jnp.zeros((actual_rows, 128), dtype=jnp.float32)
    for c0 in range(0, hidden, col_blk_full):
        c_sl = pl.ds(c0, col_blk_full)
        st = (s_out_buf[:, c_sl] * inv0).astype(jnp.bfloat16).astype(jnp.float32)
        s_out_buf[:, c_sl] = st
        lv = st * l0_gain_ref[0:1, c_sl] if l0_scale_input else st
        sq1 = sq1 + _fold_cols_to_128(lv * lv)
    pltpu.make_async_copy(s_out_buf, out_stream_hbm, s_out_sem.at[0]).start()
    inv1 = lax.rsqrt(
        jnp.sum(sq1, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
        + jnp.float32(l0_eps)
    )
    for c0 in range(0, hidden, col_blk_full):
        c_sl = pl.ds(c0, col_blk_full)
        st = s_out_buf[:, c_sl]
        g0 = l0_gain_ref[0:1, c_sl]
        a0 = (st * g0) * inv1 if l0_scale_input else (st * inv1) * g0
        attn_in_vmem[:, c_sl] = a0.astype(jnp.bfloat16)

    _run_l0_qkv_epi_gate_rpad_body(
        attn_in_vmem=attn_in_vmem,
        w_qkv_buf=w_qkv_buf,
        s_qkv_ref=s_qkv_ref,
        w_gate_buf=w_gate_buf,
        s_gate_ref=s_gate_ref,
        cos_sin_ref=cos_sin_ref,
        w_qkv_sem=w_qkv_sem,
        w_gate_sem=w_gate_sem,
        qkv_vmem=qkv_vmem,
        rpad_q_vmem=rpad_q_vmem,
        rpad_kv_vmem=rpad_kv_vmem,
        rpad_gate_vmem=rpad_gate_vmem,
        bkv_vmem_ref=bkv_vmem_ref,
        state_vmem_ref=state_vmem_ref,
        o_vmem_ref=o_vmem_ref,
        kv_write_vmem_ref=kv_write_vmem_ref,
        init_sv_vmem_ref=init_sv_vmem_ref,
        written_cnt_smem_ref=written_cnt_smem_ref,
        rpad_bkv_sems=rpad_bkv_sems,
        rpad_cache_write_sem=rpad_cache_write_sem,
        kv_lens_ref=kv_lens_ref,
        page_indices_ref=page_indices_ref,
        cu_q_lens_ref=cu_q_lens_ref,
        cu_kv_lens_ref=cu_kv_lens_ref,
        distribution_ref=distribution_ref,
        kv_cache_hbm_ref=kv_cache_hbm_ref,
        out_gated_ref=out_gated_ref,
        out_kv_or_cache_ref=out_kv_or_cache_ref,
        prestarted_bkv_state=pre_state,
        world_size=world_size,
        qkv_norm_eps=qkv_norm_eps,
        query_scale=query_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        has_rope=has_rope,
        rpa_sm_scale=rpa_sm_scale,
        rpa_sliding_window=rpa_sliding_window,
        rpa_k_scale=rpa_k_scale,
        rpa_v_scale=rpa_v_scale,
        rpa_out_norm_eps=rpa_out_norm_eps,
        rpa_cfg=rpa_cfg,
        rpa_one_block_per_seq=rpa_one_block_per_seq,
        rpa_use_grp_vec=rpa_use_grp_vec,
        rpa_kv_pack_dense2=rpa_kv_pack_dense2,
        rpa_kv_pack_bd4=rpa_kv_pack_bd4,
        rpa_skip_kv_write=rpa_skip_kv_write,
        interpret_mode=interpret_mode,
        waited_w_qkv=False,
    )
    _dma_wait(out_stream_hbm, s_out_sem.at[0])


def _prepare_l0_rpad_common(
    input_ids: jax.Array,
    embed_weight_shard: jax.Array,
    l0_in_gain: jax.Array,
    l0_w_qkv_w8k: jax.Array,
    l0_s_qkv: jax.Array,
    l0_w_gate_w8k: jax.Array,
    l0_s_gate: jax.Array,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    cos_sin_step: jax.Array | None,
    layer_idx: jax.Array | None,
    *,
    world_size: int,
    valid_rows: tuple[int, ...],
    rpa_sliding_window: int | None,
    rpa_mode_str: str | None,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    skip_kv_write: bool,
    allow_large_b: bool,
    interpret: bool | object,
) -> dict:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows = int(input_ids.shape[0])
    v_shard, hidden = embed_weight_shard.shape
    _, qkv_cols = l0_w_qkv_w8k.shape
    _, gate_cols = l0_w_gate_w8k.shape
    q_heads = 8 if world_size == 16 else 16
    pack2_cols = 512 if world_size == 16 else 1024
    if (
        world_size not in SUPPORTED_WORLD_SIZES
        or rows not in valid_rows
        or v_shard < 16
        or v_shard % 2 != 0
        or hidden % 1024 != 0
        or gate_cols != pack2_cols
    ):
        raise ValueError(
            f"Unsupported embed_l0_rpad shapes: world_size={world_size}, rows={rows}, "
            f"embed={embed_weight_shard.shape}, w_qkv={l0_w_qkv_w8k.shape}, w_gate={l0_w_gate_w8k.shape}"
        )

    eff_sw = (
        None
        if (rpa_sliding_window is None or rpa_sliding_window <= 0)
        else int(rpa_sliding_window)
    )
    kv_cache_flat = kv_cache_fused
    eff_page_indices = page_indices
    if layer_idx is not None:
        num_blocks, layer_num = kv_cache_fused.shape[:2]
        kv_cache_flat = kv_cache_fused.reshape(
            (num_blocks * layer_num,) + kv_cache_fused.shape[2:]
        )
        eff_page_indices = (
            page_indices * jnp.int32(layer_num)
            + layer_idx.reshape(()).astype(jnp.int32)
        )

    if rpa_mode_str is None:
        try:
            from sglang_tpu.envs import envs as tpu_envs

            rpa_mode_str = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
        except Exception:
            rpa_mode_str = ""
        if not rpa_mode_str:
            rpa_mode_str = "v2"

    max_num_seqs = int(kv_lens.shape[0])
    pages_per_seq = int(eff_page_indices.shape[0]) // max(1, max_num_seqs)
    phys_page_rows = int(kv_cache_flat.shape[1])
    dist_len = int(distribution.shape[0])
    has_shared_prefix = dist_len > 3
    shared_group_size = (
        max_num_seqs // (dist_len - 3)
        if (has_shared_prefix and (max_num_seqs % (dist_len - 3)) == 0)
        else 0
    )
    cfg_rpa, one_block_per_seq, bkv_slot_pages, use_grp_vec, is_ok = resolve_step_c_rpa_plan(
        rpa_mode_str,
        sliding_window=eff_sw,
        pages_per_seq=pages_per_seq,
        phys_page_rows=phys_page_rows,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        b_tokens=rows,
        max_num_seqs=max_num_seqs,
        shared_group_size=shared_group_size,
        has_shared_prefix=has_shared_prefix,
        allow_large_b=allow_large_b,
    )
    if not is_ok or (world_size == 16 and cfg_rpa.num_slots > 8):
        raise ValueError(
            "embed_l0_rpad requires compatible RPAd plan; "
            f"got num_slots={cfg_rpa.num_slots}, max_ring_pages={cfg_rpa.max_ring_pages}, "
            f"phys_page_rows={phys_page_rows}, loop_kind={cfg_rpa.loop_kind!r}, B={rows}"
        )

    if isinstance(interpret, bool):
        interpret_arg = (
            pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
            if interpret
            else False
        )
    else:
        interpret_arg = interpret
    interpret_mode = interpret_arg is not False

    has_rope = cos_sin_step is not None
    cs_in = (
        cos_sin_step[:rows]
        if (has_rope and cos_sin_step.shape[0] != rows)
        else cos_sin_step
    )
    vmem, hbm, smem, sem = pltpu.VMEM, pltpu.HBM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)

    max_blks_4k = (
        _cdiv(max(pages_per_seq, 1), cfg_rpa.max_ring_pages)
        if cfg_rpa.loop_kind == "ring4k"
        else 0
    )
    sh_grp = cfg_rpa.shared_group_size or (16 if cfg_rpa.loop_kind == "shared16" else 0)
    max_blks_sh = (
        _cdiv(max(pages_per_seq, 1), cfg_rpa.max_ring_pages) if sh_grp > 0 else 0
    )
    sh_smem_words = 4 * max(sh_grp * max_blks_sh, 0)
    if (max_num_seqs * pages_per_seq + 2 + cfg_rpa.num_slots + sh_smem_words) * 4 > 960 * 1024:
        sh_smem_words = 0
    smem_words = (
        2
        + cfg_rpa.num_slots
        + max(4 * max(max_num_seqs * max_blks_4k, 0), sh_smem_words)
    )
    rg_grp = (
        cfg_rpa.ring_group_size
        if (use_grp_vec and cfg_rpa.loop_kind == "ring4k")
        else 1
    )
    state_rows = q_heads * max(sh_grp, rg_grp)
    b_pad32 = _align_to(max(rows, 1), 32)
    has_init_sv = bool(cfg_rpa.hoist_new_kv or use_grp_vec)
    has_kv_write_buf = bool((kv_pack_dense2 or kv_pack_bd4) and not skip_kv_write)

    scalar_args = [
        input_ids.astype(jnp.int32),
        kv_lens,
        eff_page_indices,
        cu_q_lens,
        cu_kv_lens,
        distribution,
    ]
    kv_in_arg = (
        kv_cache_flat
        if interpret_mode
        else pltpu.with_memory_space_constraint(kv_cache_flat, hbm)
    )
    in_specs = (
        h_sp,
        v_sp,
        h_sp,
        v_sp,
        h_sp,
        v_sp,
        *((v_sp,) if has_rope else ()),
        h_sp,
    )
    call_args = (
        *scalar_args,
        embed_weight_shard,
        _as_2d_f32(l0_in_gain, hidden),
        l0_w_qkv_w8k,
        _as_dot_scale_f32(l0_s_qkv, qkv_cols),
        l0_w_gate_w8k,
        _as_dot_scale_f32(l0_s_gate, gate_cols),
        *((cs_in,) if has_rope else ()),
        kv_in_arg,
    )
    kv_cache_pallas_in = len(call_args) - 1
    if skip_kv_write:
        kv_out_shape = jax.ShapeDtypeStruct((rows, 1, 4, 128), jnp.float8_e4m3fn)
        kv_out_spec = v_sp
        pallas_aliases = {}
    else:
        kv_out_shape = (
            jax.ShapeDtypeStruct(kv_cache_flat.shape, kv_cache_flat.dtype)
            if interpret_mode
            else pltpu.HBM(kv_cache_flat.shape, kv_cache_flat.dtype)
        )
        kv_out_spec = h_sp
        pallas_aliases = {kv_cache_pallas_in: 2}

    return dict(
        rows=rows,
        hidden=hidden,
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
        q_heads=q_heads,
        pack2_cols=pack2_cols,
        eff_sw=eff_sw,
        cfg_rpa=cfg_rpa,
        one_block_per_seq=one_block_per_seq,
        bkv_slot_pages=bkv_slot_pages,
        use_grp_vec=use_grp_vec,
        phys_page_rows=phys_page_rows,
        kv_dtype=kv_cache_flat.dtype,
        kv_orig_shape=kv_cache_fused.shape,
        has_rope=has_rope,
        has_init_sv=has_init_sv,
        has_kv_write_buf=has_kv_write_buf,
        smem_words=smem_words,
        state_rows=state_rows,
        b_pad32=b_pad32,
        vmem=vmem,
        hbm=hbm,
        smem=smem,
        sem=sem,
        v_sp=v_sp,
        h_sp=h_sp,
        interpret_arg=interpret_arg,
        interpret_mode=interpret_mode,
        scalar_args=scalar_args,
        in_specs=in_specs,
        call_args=call_args,
        kv_out_shape=kv_out_shape,
        kv_out_spec=kv_out_spec,
        pallas_aliases=pallas_aliases,
        pack_tag="_bd4" if kv_pack_bd4 else ("_d2" if kv_pack_dense2 else ""),
    )


def embed_l0_rpad_chip_sharded_jax(
    input_ids: jax.Array,
    embed_weight_shard: jax.Array,
    l0_in_gain: jax.Array,
    l0_w_qkv_w8k: jax.Array,
    l0_s_qkv: jax.Array,
    l0_w_gate_w8k: jax.Array,
    l0_s_gate: jax.Array,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    cos_sin_step: jax.Array | None = None,
    layer_idx: jax.Array | None = None,
    *,
    world_size: int = 8,
    embed_eps: float = 1e-5,
    l0_eps: float = 1e-5,
    l0_scale_input: bool = False,
    qkv_norm_eps: float = 1e-5,
    query_scale: float = 1.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rpa_sm_scale: float = 1.0,
    rpa_sliding_window: int | None = None,
    rpa_k_scale: float = 1.0,
    rpa_v_scale: float = 1.0,
    rpa_out_norm_eps: float = 1e-5,
    rpa_mode_str: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    skip_kv_write: bool = True,
    allow_large_b: bool = True,
    collective_id: int = _W8_CID_BASE + 34,
    interpret: bool | object = False,
):
    """Fused L0 chip-sharded megakernel (`TP=8 B in {32..512}`, `TP=16 B in {64..512}`)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    valid_rows = (32, 64, 128, 256, 384, 512) if world_size == 8 else (64, 128, 256, 384, 512)
    st = _prepare_l0_rpad_common(
        input_ids, embed_weight_shard, l0_in_gain,
        l0_w_qkv_w8k, l0_s_qkv, l0_w_gate_w8k, l0_s_gate,
        kv_cache_fused, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution,
        cos_sin_step, layer_idx,
        world_size=world_size,
        valid_rows=valid_rows,
        rpa_sliding_window=rpa_sliding_window,
        rpa_mode_str=rpa_mode_str,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        skip_kv_write=skip_kv_write,
        allow_large_b=allow_large_b,
        interpret=interpret,
    )
    rows = st["rows"]
    hidden = st["hidden"]
    n_chips = world_size // 2
    r_pair = rows // n_chips
    half_h = hidden // 2
    vmem, smem, sem = st["vmem"], st["smem"], st["sem"]
    cfg_rpa = st["cfg_rpa"]

    scope1_shapes = (
        vmem((rows, hidden), jnp.bfloat16),  # partial_emb_buf
        vmem((8, 8, hidden), jnp.bfloat16),  # slot_3d_buf (8 sems x 8 rows)
        vmem((n_chips - 1, r_pair, hidden), jnp.bfloat16),  # ici_pair_recv
        vmem((r_pair, hidden), jnp.bfloat16),  # my_pair_bf16
        vmem((r_pair, hidden), jnp.bfloat16),  # mate_pair_bf16
        vmem(
            (n_chips, 8, half_h)
            if r_pair == 8
            else (8, 128),
            jnp.bfloat16,
        ),  # emb_3d_buf
        smem((rows * 2,), jnp.int32),  # hit_smem
    )
    scope2_shapes = (
        vmem((n_chips, 8, half_h) if r_pair == 8 else (8, 128), jnp.bfloat16),  # ag_3d_buf
        vmem((rows, st["qkv_cols"]), jnp.bfloat16),  # qkv_vmem
        vmem((rows, 16, 128), jnp.bfloat16),  # rpad_q_vmem
        *(
            ()
            if skip_kv_write
            else (vmem((rows, 1, 4, 128), jnp.float8_e4m3fn),)
        ),
        vmem((rows, st["pack2_cols"]), jnp.bfloat16),  # rpad_gate_vmem
        vmem(
            (cfg_rpa.num_slots, st["bkv_slot_pages"], st["phys_page_rows"], 1, 4, 128),
            st["kv_dtype"],
        ),  # bkv_vmem_ref
        vmem((3, st["state_rows"], 128), jnp.float32),  # state_vmem_ref
        vmem((rows, st["q_heads"], 128), jnp.bfloat16),  # o_vmem_ref
        *(
            (vmem((max(rows, 8), 8, 1, 4, 128), st["kv_dtype"]),)
            if st["has_kv_write_buf"]
            else ()
        ),
        *(
            (vmem((2, st["b_pad32"], st["q_heads"], 128), jnp.float32),)
            if st["has_init_sv"]
            else ()
        ),
    )
    outer_scratch = [
        vmem((rows, hidden), jnp.bfloat16),  # attn_in_vmem
        vmem((r_pair, hidden), jnp.float32),  # s_out_buf
        vmem((r_pair, hidden), jnp.bfloat16),  # attn_pair
        vmem((hidden, st["qkv_cols"]), l0_w_qkv_w8k.dtype),  # w_qkv_buf
        vmem((hidden, st["gate_cols"]), l0_w_gate_w8k.dtype),  # w_gate_buf
        smem((st["smem_words"],), jnp.int32),  # written_cnt_smem_ref
        sem((8,)),  # row_sems
        sem((n_chips - 1,)),  # ici_send
        sem((n_chips - 1,)),  # ici_recv
        sem((1,)),  # d2d1_send
        sem((1,)),  # d2d1_recv
        sem((5 if world_size == 8 else n_chips - 1,)),  # ag_ici_send
        sem((5 if world_size == 8 else n_chips - 1,)),  # ag_ici_recv
        sem((1,)),  # ag_d2d2_send
        sem((1,)),  # ag_d2d2_recv
        sem((1,)),  # s_out_sem
        sem((1,)),  # w_qkv_sem
        sem((1,)),  # w_gate_sem
        sem((cfg_rpa.num_slots,)),  # rpad_bkv_sems
        *([] if skip_kv_write else [sem((1,))]),  # rpad_cache_write_sem
    ]

    kernel_fn = functools.partial(
        _embed_l0_rpad_chip_sharded_kernel,
        world_size=world_size,
        embed_eps=float(embed_eps),
        l0_eps=float(l0_eps),
        l0_scale_input=bool(l0_scale_input),
        qkv_norm_eps=float(qkv_norm_eps),
        query_scale=float(query_scale),
        k_scale=float(k_scale),
        v_scale=float(v_scale),
        has_rope=st["has_rope"],
        rpa_sm_scale=float(rpa_sm_scale),
        rpa_sliding_window=st["eff_sw"],
        rpa_k_scale=float(rpa_k_scale),
        rpa_v_scale=float(rpa_v_scale),
        rpa_out_norm_eps=float(rpa_out_norm_eps),
        rpa_cfg=cfg_rpa,
        rpa_one_block_per_seq=bool(st["one_block_per_seq"]),
        rpa_use_grp_vec=bool(st["use_grp_vec"]),
        rpa_kv_pack_dense2=bool(kv_pack_dense2),
        rpa_kv_pack_bd4=bool(kv_pack_bd4),
        rpa_skip_kv_write=bool(skip_kv_write),
        interpret_mode=st["interpret_mode"],
        has_init_sv=st["has_init_sv"],
        has_kv_write_buf=st["has_kv_write_buf"],
        scope1_shapes=scope1_shapes,
        scope2_shapes=scope2_shapes,
    )
    st_ch, gated_out, kv_out = pl.pallas_call(
        kernel_fn,
        out_shape=(
            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, st["pack2_cols"]), jnp.bfloat16),
            st["kv_out_shape"],
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(st["scalar_args"]),
            grid=(1,),
            in_specs=st["in_specs"],
            out_specs=(st["h_sp"], st["v_sp"], st["kv_out_spec"]),
            scratch_shapes=outer_scratch,
        ),
        input_output_aliases=st["pallas_aliases"],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(63 if rows > 64 else 60) * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w18_embed_l0_rpad_b{rows}_tp{world_size}{st['pack_tag']}"
            f"_{'rope' if st['has_rope'] else 'nope'}"
        ),
    )(*st["call_args"])
    if (not skip_kv_write) and layer_idx is not None:
        kv_out = kv_out.reshape(st["kv_orig_shape"])
    return st_ch, gated_out, kv_out


def embed_l0_rpad_replicated_b16_jax(
    input_ids: jax.Array,
    embed_weight_shard: jax.Array,
    l0_in_gain: jax.Array,
    l0_w_qkv_w8k: jax.Array,
    l0_s_qkv: jax.Array,
    l0_w_gate_w8k: jax.Array,
    l0_s_gate: jax.Array,
    kv_cache_fused: jax.Array,
    kv_lens: jax.Array,
    page_indices: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    cos_sin_step: jax.Array | None = None,
    layer_idx: jax.Array | None = None,
    *,
    world_size: int = 8,
    embed_eps: float = 1e-5,
    l0_eps: float = 1e-5,
    l0_scale_input: bool = False,
    qkv_norm_eps: float = 1e-5,
    query_scale: float = 1.0,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rpa_sm_scale: float = 1.0,
    rpa_sliding_window: int | None = None,
    rpa_k_scale: float = 1.0,
    rpa_v_scale: float = 1.0,
    rpa_out_norm_eps: float = 1e-5,
    rpa_mode_str: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    skip_kv_write: bool = True,
    collective_id: int = _W8_CID_BASE + 35,
    interpret: bool | object = False,
):
    """Fused L0 replicated `B in {8, 16}` megakernel (`TP=8` & `TP=16`)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    st = _prepare_l0_rpad_common(
        input_ids, embed_weight_shard, l0_in_gain,
        l0_w_qkv_w8k, l0_s_qkv, l0_w_gate_w8k, l0_s_gate,
        kv_cache_fused, kv_lens, page_indices, cu_q_lens, cu_kv_lens, distribution,
        cos_sin_step, layer_idx,
        world_size=world_size,
        valid_rows=(8, 16),
        rpa_sliding_window=rpa_sliding_window,
        rpa_mode_str=rpa_mode_str,
        kv_pack_dense2=kv_pack_dense2,
        kv_pack_bd4=kv_pack_bd4,
        skip_kv_write=skip_kv_write,
        allow_large_b=False,
        interpret=interpret,
    )
    rows = st["rows"]
    pad_rows = max(rows, 16)
    hidden = st["hidden"]
    n_chips = world_size // 2
    vmem, smem, sem = st["vmem"], st["smem"], st["sem"]
    cfg_rpa = st["cfg_rpa"]

    scratch_shapes = [
        vmem((pad_rows, hidden), jnp.bfloat16),  # partial_emb_buf
        vmem((8, 8, hidden), jnp.bfloat16),  # slot_3d_buf (8 sems x 8 rows)
        vmem((rows, hidden), jnp.bfloat16),  # mate_buf
        vmem((n_chips - 1, rows, hidden), jnp.bfloat16),  # ici_buf
        vmem((rows, hidden), jnp.float32),  # s_out_buf
        vmem((rows, hidden), jnp.bfloat16),  # attn_in_vmem
        vmem((hidden, st["qkv_cols"]), l0_w_qkv_w8k.dtype),  # w_qkv_buf
        vmem((hidden, st["gate_cols"]), l0_w_gate_w8k.dtype),  # w_gate_buf
        vmem((rows, st["qkv_cols"]), jnp.bfloat16),  # qkv_vmem
        vmem((rows, 16, 128), jnp.bfloat16),  # rpad_q_vmem
        *(
            []
            if skip_kv_write
            else [vmem((rows, 1, 4, 128), jnp.float8_e4m3fn)]
        ),
        vmem((rows, st["pack2_cols"]), jnp.bfloat16),  # rpad_gate_vmem
        vmem(
            (cfg_rpa.num_slots, st["bkv_slot_pages"], st["phys_page_rows"], 1, 4, 128),
            st["kv_dtype"],
        ),  # bkv_vmem_ref
        vmem((3, st["state_rows"], 128), jnp.float32),  # state_vmem_ref
        vmem((rows, st["q_heads"], 128), jnp.bfloat16),  # o_vmem_ref
        *(
            [vmem((max(rows, 8), 8, 1, 4, 128), st["kv_dtype"])]
            if st["has_kv_write_buf"]
            else []
        ),
        *(
            [vmem((2, st["b_pad32"], st["q_heads"], 128), jnp.float32)]
            if st["has_init_sv"]
            else []
        ),
        smem((st["smem_words"],), jnp.int32),  # written_cnt_smem_ref
        sem((8,)),  # row_sems
        sem((1,)),  # d2d_send
        sem((1,)),  # d2d_recv
        sem((n_chips - 1,)),  # ici_send
        sem((n_chips - 1,)),  # ici_recv
        sem((1,)),  # s_out_sem
        sem((1,)),  # w_qkv_sem
        sem((1,)),  # w_gate_sem
        sem((cfg_rpa.num_slots,)),  # rpad_bkv_sems
        *([] if skip_kv_write else [sem((1,))]),  # rpad_cache_write_sem
        smem((pad_rows * 2,), jnp.int32),  # hit_smem
    ]

    kernel_fn = functools.partial(
        _embed_l0_rpad_replicated_b16_kernel,
        world_size=world_size,
        embed_eps=float(embed_eps),
        l0_eps=float(l0_eps),
        l0_scale_input=bool(l0_scale_input),
        qkv_norm_eps=float(qkv_norm_eps),
        query_scale=float(query_scale),
        k_scale=float(k_scale),
        v_scale=float(v_scale),
        has_rope=st["has_rope"],
        rpa_sm_scale=float(rpa_sm_scale),
        rpa_sliding_window=st["eff_sw"],
        rpa_k_scale=float(rpa_k_scale),
        rpa_v_scale=float(rpa_v_scale),
        rpa_out_norm_eps=float(rpa_out_norm_eps),
        rpa_cfg=cfg_rpa,
        rpa_one_block_per_seq=bool(st["one_block_per_seq"]),
        rpa_use_grp_vec=bool(st["use_grp_vec"]),
        rpa_kv_pack_dense2=bool(kv_pack_dense2),
        rpa_kv_pack_bd4=bool(kv_pack_bd4),
        rpa_skip_kv_write=bool(skip_kv_write),
        interpret_mode=st["interpret_mode"],
        has_init_sv=st["has_init_sv"],
        has_kv_write_buf=st["has_kv_write_buf"],
    )
    st_full, gated_out, kv_out = pl.pallas_call(
        kernel_fn,
        out_shape=(
            jax.ShapeDtypeStruct((rows, hidden), jnp.float32),
            jax.ShapeDtypeStruct((rows, st["pack2_cols"]), jnp.bfloat16),
            st["kv_out_shape"],
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(st["scalar_args"]),
            grid=(1,),
            in_specs=st["in_specs"],
            out_specs=(st["h_sp"], st["v_sp"], st["kv_out_spec"]),
            scratch_shapes=scratch_shapes,
        ),
        input_output_aliases=st["pallas_aliases"],
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=56 * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=st["interpret_arg"],
        name=(
            f"muse_w18_embed_l0_rpad_rep_b{rows}_tp{world_size}{st['pack_tag']}"
            f"_{'rope' if st['has_rope'] else 'nope'}"
        ),
    )(*st["call_args"])
    if (not skip_kv_write) and layer_idx is not None:
        kv_out = kv_out.reshape(st["kv_orig_shape"])
    return st_full, gated_out, kv_out


def _embed_gather_chip_sharded_kernel(
    input_ids_smem,
    embed_hbm,
    out_stream_chip_hbm,
    partial_emb_buf,
    slot_3d_buf,
    ici_pair_recv,
    my_pair_bf16,
    mate_pair_bf16,
    emb_3d_buf,
    s_out_buf,
    attn_in_scratch,
    hit_smem,
    row_sems,
    ici_send,
    ici_recv,
    d2d1_send,
    d2d1_recv,
    ag_d2d2_send,
    ag_d2d2_recv,
    s_out_sem,
    *,
    world_size: int,
    embed_eps: float,
    interpret_mode: bool,
) -> None:
    """Standalone embed-gather + RS + weightless RMSNorm -> stream_chip (L0 folded into kn)."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, hidden = partial_emb_buf.shape
    n_chips = world_size // 2
    r_pair = rows // n_chips
    me = lax.axis_index("model").astype(jnp.int32)
    mate = me ^ jnp.int32(1)
    chip = me >> jnp.int32(1)

    _signal_barrier(me, world_size)
    _lookup_local_vocab_rows_fast_8row(
        input_ids_smem,
        embed_hbm,
        partial_emb_buf,
        slot_3d_buf,
        row_sems,
        hit_smem,
        me=me,
        actual_rows=rows,
        interpret_mode=interpret_mode,
    )
    _wait_barrier(world_size)

    use_half_s1 = r_pair >= 8
    if not use_half_s1:
        col_p = 1024 if (hidden % 1024 == 0 and not interpret_mode) else 512
        for p in range(n_chips // 2):
            r16 = pl.ds(16 * p, 16)
            for c0 in range(0, hidden, col_p):
                c_sl = pl.ds(c0, col_p)
                blk16 = partial_emb_buf[r16, c_sl]
                emb_3d_buf[2 * p, :, c_sl] = blk16[0:8, :]
                emb_3d_buf[2 * p + 1, :, c_sl] = blk16[8:16, :]
        c_ici = []
        for d in range(1, n_chips):
            peer = me ^ jnp.int32(d << 1)
            op = pltpu.make_async_remote_copy(
                emb_3d_buf.at[chip ^ jnp.int32(d)],
                ici_pair_recv.at[d - 1],
                ici_send.at[d - 1],
                ici_recv.at[d - 1],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            op.start()
            c_ici.append(op)
        for op in c_ici:
            op.wait()
        for c0 in range(0, hidden, col_p):
            c_sl = pl.ds(c0, col_p)
            tot_pair = emb_3d_buf[chip, :, c_sl].astype(jnp.float32)
            for slot in range(n_chips - 1):
                tot_pair = tot_pair + ici_pair_recv[slot, :, c_sl].astype(jnp.float32)
            my_pair_bf16[:, c_sl] = tot_pair.astype(jnp.bfloat16)

        c_d2d = pltpu.make_async_remote_copy(
            my_pair_bf16,
            mate_pair_bf16,
            d2d1_send.at[0],
            d2d1_recv.at[0],
            device_id=(mate,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        c_d2d.start()
        c_d2d.wait()
    else:
        half_h_s1 = hidden // 2
        side_s1 = me & jnp.int32(1)
        other_side_s1 = jnp.int32(1) - side_s1
        side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
        oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)
        col_s1_blk = 1024 if (half_h_s1 % 1024 == 0 and r_pair <= 16) else 512
        if r_pair == 8:
            c_pre = pltpu.make_async_remote_copy(
                partial_emb_buf.at[:, pl.ds(oth_h0_s1, half_h_s1)],
                attn_in_scratch.at[:, pl.ds(0, half_h_s1)],
                ag_d2d2_send.at[0],
                ag_d2d2_recv.at[0],
                device_id=(mate,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            c_pre.start()
            c_pre.wait()
            c_ici = [None] * (n_chips - 1)
            my_pair = chip >> jnp.int32(1)

            def _pack_pair_3d(p_idx) -> None:
                r16 = pl.ds(pl.multiple_of(p_idx << jnp.int32(4), 16), 16)
                for c0 in range(0, half_h_s1, col_s1_blk):
                    c_l = pl.ds(c0, col_s1_blk)
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_s1_blk)
                    blk16 = (
                        partial_emb_buf[r16, cs_s].astype(jnp.float32)
                        + attn_in_scratch[r16, c_l].astype(jnp.float32)
                    ).astype(jnp.bfloat16)
                    emb_3d_buf[2 * p_idx, :, c_l] = blk16[0:8, :]
                    emb_3d_buf[2 * p_idx + 1, :, c_l] = blk16[8:16, :]

            def _start_r8_ici(slot_d: int) -> None:
                peer = me ^ jnp.int32(slot_d << 1)
                op = pltpu.make_async_remote_copy(
                    emb_3d_buf.at[chip ^ jnp.int32(slot_d)],
                    ici_pair_recv.at[slot_d - 1, :, pl.ds(0, half_h_s1)],
                    ici_send.at[slot_d - 1],
                    ici_recv.at[slot_d - 1],
                    device_id=(peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                op.start()
                c_ici[slot_d - 1] = op

            for dp in range(1, n_chips // 2):
                p_rem = my_pair ^ jnp.int32(dp)
                _pack_pair_3d(p_rem)
                _start_r8_ici(2 * dp)
                _start_r8_ici(2 * dp + 1)
            _pack_pair_3d(my_pair)
            _start_r8_ici(1)
            for op in c_ici:
                op.wait()
            for c0 in range(0, half_h_s1, col_s1_blk):
                c_l = pl.ds(c0, col_s1_blk)
                tot_pair = emb_3d_buf[chip, :, c_l].astype(jnp.float32)
                for slot in range(n_chips - 1):
                    tot_pair = tot_pair + ici_pair_recv[slot, :, c_l].astype(jnp.float32)
                my_pair_bf16[:, c_l] = tot_pair.astype(jnp.bfloat16)
        else:
            half_rows_s1 = rows // 2
            far_bit = jnp.int32(1) - ((chip >> jnp.int32(2 if n_chips == 8 else 1)) & jnp.int32(1))
            far_r0 = pl.multiple_of(far_bit * half_rows_s1, 16)
            near_r0 = pl.multiple_of((jnp.int32(1) - far_bit) * half_rows_s1, 16)
            c_pre_far = pltpu.make_async_remote_copy(
                partial_emb_buf.at[pl.ds(far_r0, half_rows_s1), pl.ds(oth_h0_s1, half_h_s1)],
                attn_in_scratch.at[pl.ds(far_r0, half_rows_s1), pl.ds(0, half_h_s1)],
                ag_d2d2_send.at[0],
                ag_d2d2_recv.at[0],
                device_id=(mate,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            c_pre_near = pltpu.make_async_remote_copy(
                partial_emb_buf.at[pl.ds(near_r0, half_rows_s1), pl.ds(oth_h0_s1, half_h_s1)],
                attn_in_scratch.at[pl.ds(near_r0, half_rows_s1), pl.ds(0, half_h_s1)],
                d2d1_send.at[0],
                d2d1_recv.at[0],
                device_id=(mate,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            c_pre_far.start()
            c_pre_near.start()
            c_pre_far.wait()

            chip_r0 = pl.multiple_of(chip * r_pair, 16)
            bm_sum = 16 if r_pair >= 32 else _pick_strip(r_pair, 32)
            col_sum = 1024 if (half_h_s1 % 1024 == 0 and bm_sum <= 16) else 512

            def _sum_chip_rows(base_r0) -> None:
                for r0_s in range(0, r_pair, bm_sum):
                    rs_s = pl.ds(pl.multiple_of(base_r0 + r0_s, 16), bm_sum)
                    for c0 in range(0, half_h_s1, col_sum):
                        c_l = pl.ds(c0, col_sum)
                        cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_sum)
                        partial_emb_buf[rs_s, cs_s] = (
                            partial_emb_buf[rs_s, cs_s].astype(jnp.float32)
                            + attn_in_scratch[rs_s, c_l].astype(jnp.float32)
                        ).astype(jnp.bfloat16)

            c_ici = [None] * (n_chips - 1)

            def _launch_ici(d: int) -> None:
                peer = me ^ jnp.int32(d << 1)
                peer_r0 = pl.multiple_of((chip ^ jnp.int32(d)) * r_pair, 16)
                _sum_chip_rows(peer_r0)
                op = pltpu.make_async_remote_copy(
                    partial_emb_buf.at[pl.ds(peer_r0, r_pair), pl.ds(side_h0_s1, half_h_s1)],
                    ici_pair_recv.at[d - 1, :, pl.ds(0, half_h_s1)],
                    ici_send.at[d - 1],
                    ici_recv.at[d - 1],
                    device_id=(peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                )
                op.start()
                c_ici[d - 1] = op

            far_ds = (7, 6, 5, 4) if n_chips == 8 else (3, 2)
            near_ds = (3, 2, 1) if n_chips == 8 else (1,)
            for d in far_ds:
                _launch_ici(d)
            c_pre_near.wait()
            for d in near_ds:
                _launch_ici(d)
            _sum_chip_rows(chip_r0)
            for op in c_ici:
                op.wait()
            bm_red = 16 if r_pair >= 32 else r_pair
            col_red = 1024 if (half_h_s1 % 1024 == 0 and bm_red <= 16) else 512
            for r0_red in range(0, r_pair, bm_red):
                rs_loc = pl.ds(r0_red, bm_red)
                rs_g = pl.ds(pl.multiple_of(chip_r0 + r0_red, 16), bm_red)
                for c0 in range(0, half_h_s1, col_red):
                    c_l = pl.ds(c0, col_red)
                    c_g = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_red)
                    tot_pair = partial_emb_buf[rs_g, c_g].astype(jnp.float32)
                    for slot in range(n_chips - 1):
                        tot_pair = tot_pair + ici_pair_recv[slot, rs_loc, c_l].astype(jnp.float32)
                    bf = tot_pair.astype(jnp.bfloat16)
                    my_pair_bf16[rs_loc, c_l] = bf
                    s_out_buf[rs_loc, c_g] = bf.astype(jnp.float32)

        c_d2d = pltpu.make_async_remote_copy(
            my_pair_bf16.at[:, pl.ds(0, half_h_s1)],
            mate_pair_bf16.at[:, pl.ds(0, half_h_s1)],
            d2d1_send.at[0],
            d2d1_recv.at[0],
            device_id=(mate,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        c_d2d.start()

    if r_pair <= 32:
        col_blk = 1024 if (r_pair <= 16 and hidden % 1024 == 0) else 512
        if not use_half_s1:
            sq0 = jnp.zeros((r_pair, 128), dtype=jnp.float32)
            for c0 in range(0, hidden, col_blk):
                c_sl = pl.ds(c0, col_blk)
                v = my_pair_bf16[:, c_sl].astype(jnp.float32) + mate_pair_bf16[:, c_sl].astype(jnp.float32)
                s_out_buf[:, c_sl] = v
                sq0 = sq0 + _fold_cols_to_128(v * v)
        else:
            half_h_s1 = hidden // 2
            side_s1 = me & jnp.int32(1)
            other_side_s1 = jnp.int32(1) - side_s1
            side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
            oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)
            col_blk_h = 1024 if (r_pair <= 16 and half_h_s1 % 1024 == 0) else 512
            sq0 = jnp.zeros((r_pair, 128), dtype=jnp.float32)
            if r_pair == 8:
                for c0 in range(0, half_h_s1, col_blk_h):
                    c_l = pl.ds(c0, col_blk_h)
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_blk_h)
                    vs = my_pair_bf16[:, c_l].astype(jnp.float32)
                    s_out_buf[:, cs_s] = vs
                    sq0 = sq0 + _fold_cols_to_128(vs * vs)
            else:
                for c0 in range(0, half_h_s1, col_blk_h):
                    cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_blk_h)
                    vs = s_out_buf[:, cs_s]
                    sq0 = sq0 + _fold_cols_to_128(vs * vs)
            c_d2d.wait()
            for c0 in range(0, half_h_s1, col_blk_h):
                c_l = pl.ds(c0, col_blk_h)
                cs_o = pl.ds(pl.multiple_of(oth_h0_s1 + c0, 128), col_blk_h)
                vo = mate_pair_bf16[:, c_l].astype(jnp.float32)
                s_out_buf[:, cs_o] = vo
                sq0 = sq0 + _fold_cols_to_128(vo * vo)
        inv0 = lax.rsqrt(
            jnp.sum(sq0, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
            + jnp.float32(embed_eps)
        )
        for c0 in range(0, hidden, col_blk):
            c_sl = pl.ds(c0, col_blk)
            st = (s_out_buf[:, c_sl] * inv0).astype(jnp.bfloat16).astype(jnp.float32)
            s_out_buf[:, c_sl] = st
    else:
        half_h_s1 = hidden // 2
        side_s1 = me & jnp.int32(1)
        other_side_s1 = jnp.int32(1) - side_s1
        side_h0_s1 = pl.multiple_of(side_s1 * half_h_s1, 128)
        oth_h0_s1 = pl.multiple_of(other_side_s1 * half_h_s1, 128)
        bm = 16
        col_norm = 1024 if (half_h_s1 % 1024 == 0) else 512

        def _pre_lo_sq(r0):
            rs = pl.ds(r0, bm)
            sq_l = jnp.zeros((bm, 128), dtype=jnp.float32)
            for c0 in range(0, half_h_s1, col_norm):
                cs_s = pl.ds(pl.multiple_of(side_h0_s1 + c0, 128), col_norm)
                vs = s_out_buf[rs, cs_s]
                sq_l = sq_l + _fold_cols_to_128(vs * vs)
            emb_3d_buf[rs, :] = sq_l

        _fori_strips(r_pair, bm, _pre_lo_sq)
        c_d2d.wait()

        def _norm_only(r0):
            rs = pl.ds(r0, bm)
            sq0 = emb_3d_buf[rs, :]
            for c0 in range(0, half_h_s1, col_norm):
                c_l = pl.ds(c0, col_norm)
                cs_o = pl.ds(pl.multiple_of(oth_h0_s1 + c0, 128), col_norm)
                vo = mate_pair_bf16[rs, c_l].astype(jnp.float32)
                s_out_buf[rs, cs_o] = vo
                sq0 = sq0 + _fold_cols_to_128(vo * vo)
            inv0 = lax.rsqrt(
                jnp.sum(sq0, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                + jnp.float32(embed_eps)
            )
            for c0 in range(0, hidden, col_norm):
                c_sl = pl.ds(c0, col_norm)
                st = (s_out_buf[rs, c_sl] * inv0).astype(jnp.bfloat16).astype(jnp.float32)
                s_out_buf[rs, c_sl] = st

        _fori_strips(r_pair, bm, _norm_only)

    pltpu.make_async_copy(s_out_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()
    pltpu.make_async_copy(s_out_buf, out_stream_chip_hbm, s_out_sem.at[0]).wait()


def embed_gather_chip_sharded_jax(
    input_ids: jax.Array,
    embed_weight_shard: jax.Array,
    *,
    world_size: int = 8,
    embed_eps: float = 1e-5,
    collective_id: int = _W8_CID_BASE + 36,
    interpret: bool | object = False,
) -> jax.Array:
    """Standalone embed-gather + RS + weightless RMSNorm -> stream_chip [r_pair, H]."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    valid_rows = (32, 64, 128, 256, 384, 512) if world_size == 8 else (64, 128, 256, 384, 512)
    rows = int(input_ids.shape[0])
    v_shard, hidden = embed_weight_shard.shape
    if (
        world_size not in SUPPORTED_WORLD_SIZES
        or rows not in valid_rows
        or v_shard < 16
        or v_shard % 2 != 0
        or hidden % 1024 != 0
    ):
        raise ValueError(
            f"Unsupported embed_gather shapes: world_size={world_size}, rows={rows}, embed={embed_weight_shard.shape}"
        )

    if isinstance(interpret, bool):
        interpret_arg = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan") if interpret else False
    else:
        interpret_arg = interpret
    interpret_mode = interpret_arg is not False

    n_chips = world_size // 2
    r_pair = rows // n_chips
    half_h = hidden // 2
    vmem, hbm, smem, sem = pltpu.VMEM, pltpu.HBM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    h_sp = pl.BlockSpec(memory_space=hbm)

    scratch = [
        vmem((rows, hidden), jnp.bfloat16),  # partial_emb_buf
        vmem((8, 8, hidden), jnp.bfloat16),  # slot_3d_buf
        vmem((n_chips - 1, r_pair, hidden), jnp.bfloat16),  # ici_pair_recv
        vmem((r_pair, hidden), jnp.bfloat16),  # my_pair_bf16
        vmem((r_pair, hidden), jnp.bfloat16),  # mate_pair_bf16
        (
            vmem((n_chips, 8, half_h), jnp.bfloat16)
            if r_pair == 8
            else (
                vmem((r_pair, 128), jnp.float32)
                if r_pair > 32
                else vmem((8, 128), jnp.bfloat16)
            )
        ),  # emb_3d_buf (3D pack at r_pair==8; lo_sq_buf f32 at r_pair>32)
        vmem((r_pair, hidden), jnp.float32),  # s_out_buf
        vmem((rows, hidden), jnp.bfloat16),  # attn_in_scratch
        smem((rows * 2,), jnp.int32),  # hit_smem
        sem((8,)),  # row_sems
        sem((n_chips - 1,)),  # ici_send
        sem((n_chips - 1,)),  # ici_recv
        sem((1,)),  # d2d1_send
        sem((1,)),  # d2d1_recv
        sem((1,)),  # ag_d2d2_send
        sem((1,)),  # ag_d2d2_recv
        sem((1,)),  # s_out_sem
    ]
    kernel_fn = functools.partial(
        _embed_gather_chip_sharded_kernel,
        world_size=world_size,
        embed_eps=float(embed_eps),
        interpret_mode=interpret_mode,
    )
    return pl.pallas_call(
        kernel_fn,
        out_shape=jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(h_sp,),
            out_specs=h_sp,
            scratch_shapes=scratch,
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=60 * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=interpret_arg,
        name=f"muse_w132_embed_gather_b{rows}_tp{world_size}",
    )(input_ids.astype(jnp.int32), embed_weight_shard)
