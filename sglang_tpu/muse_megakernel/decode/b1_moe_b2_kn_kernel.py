"""Fused K-layer ``@pl.loop(0, K)`` Step (c) decode superkernel (``mk-decode-w75``).

Consolidates ``K`` decoder layers (e.g. ``K=4`` cycles or ``K=60`` full ``L1..L60``
backbone via ``TpuLayerMajorMHATokenToKVPool``) into a single Pallas custom call:
- ``B1 + MoE`` (~70% of IMEM) runs once outside ``lax.cond`` inside ``@pl.loop(0, K)``.
- Residual ``s_buf`` stays resident in VMEM across all ``K`` layers (loaded once
  before the loop and stored once after, eliminating ``K - 1`` HBM roundtrips).
- ``gated`` attention acts as an in-place VMEM carry on ``out_gated_ref``.
- Scope 2/3 ``B2 + RPAd`` dispatches SWA vs Full cleanly via ``lax.cond``, writing
  each layer's packed ``kv_merged`` row asynchronously from a single shared
  ``kv_stage_vmem`` staging buffer into ``out_kv_merged[K, B, 1, 4, 128]``.
- Every layer ``li + 1 < K`` prestarts ``wo_stack[li + 1]`` + ``vecs_stack[li + 1]``
  under layer ``li``'s RPAd.
"""

import functools
import inspect
import math

import jax
import jax.numpy as jnp

from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as _mkb

from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
    _alias_wo_from_w1_outer,
    _build_rpad_scope_plan,
    _pg_hbm_call_kw,
    _plan_valid_tokens_kw,
    _q_roll_bd4_inplace,
    _slice_step_c_vecs_f32,
    _start_wo_prestart_dma,
    _validate_k2_layer_parity,
    step_c_vecs_f32_layout,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
    _alias_w_post_buf,
    _prepare_chip_b1_moe_b2_setup,
    _prepare_rpad_dmas_maybe_short,
    _quest_n_kmm_slots,
    _resolve_decode_fp8_bridge_plan,
    _run_rpad_vmem_maybe_short,
    _slice_pair_hbm_ref,
    _unpack_rpad_outer_meta,
    _unpack_rpad_quest_refs,
    _unpack_rpad_quest_sem,
    _unpack_rpad_scope_refs,
    _unpack_scope1_b1_refs,
    _zero_muse_sparse_buffers_only,
)
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
    SUPPORTED_WORLD_SIZES,
    _E_TOTAL,
    _H,
    _W8_CID_BASE,
    SparseDecodeConfig,
    _alias_wo_buf,
    _unpack_muse_sparse_scratch,
)


def _can_share_swabatch_y3_cfg(
    *,
    rpa_cfg_swa,
    rpa_cfg_ful,
    rpa_grp_vec_swa: bool,
    rpa_grp_vec_ful: bool,
    rpa_one_blk_swa: bool,
    rpa_one_blk_ful: bool,
    rpa_short_cfg_swa,
    rpa_short_cfg_ful,
    rpa_has_quest_swa: bool,
    rpa_has_quest_ful: bool,
    rpa_sliding_window_swa: int | None,
    step_c_scope2_swa: tuple,
    step_c_scope2_ful: tuple,
    rpa_sm_scale_swa: float,
    rpa_sm_scale_ful: float,
    rpa_out_norm_eps_swa: float,
    rpa_out_norm_eps_ful: float,
    kv_swa_phys_rows: int,
    kv_ful_phys_rows: int,
    pg_ful_in_hbm: bool,
    pg_swa_in_hbm: bool,
    use_swa_compact: bool,
    bkv_swa_sp: int,
) -> bool:
    """Return True when SWA and Full can share one ``swabatch`` RPAd kernel via ``alt_source``."""
    return bool(
        (rpa_cfg_swa.loop_kind == "swabatch")
        and (rpa_cfg_ful.loop_kind == "swabatch")
        and rpa_grp_vec_swa
        and rpa_grp_vec_ful
        and rpa_one_blk_swa
        and rpa_one_blk_ful
        and (not getattr(rpa_cfg_swa, "u4_flat", False))
        and (not getattr(rpa_cfg_ful, "u4_flat", False))
        and (rpa_cfg_swa.shared_group_size == 0)
        and (rpa_cfg_ful.shared_group_size == 0)
        and (rpa_short_cfg_swa is None)
        and (rpa_short_cfg_ful is None)
        and (not rpa_has_quest_swa)
        and (not rpa_has_quest_ful)
        and (rpa_sliding_window_swa is not None)
        and (step_c_scope2_swa[3:] == step_c_scope2_ful[3:])
        and (rpa_sm_scale_swa == rpa_sm_scale_ful)
        and (rpa_out_norm_eps_swa == rpa_out_norm_eps_ful)
        and (kv_swa_phys_rows == kv_ful_phys_rows)
        and (rpa_cfg_ful.max_ring_pages <= rpa_cfg_swa.max_ring_pages)
        and (rpa_cfg_swa.pv_bf16 == rpa_cfg_ful.pv_bf16)
        and (rpa_cfg_swa.fold_col == rpa_cfg_ful.fold_col)
        and (rpa_cfg_swa.in_vmem_pack2 == rpa_cfg_ful.in_vmem_pack2)
        and (rpa_cfg_swa.duo_sink_tokens == 0)
        and (rpa_cfg_ful.duo_sink_tokens == 0)
        and (not pg_ful_in_hbm)
        and (not pg_swa_in_hbm)
        and (not use_swa_compact)
        and (rpa_cfg_swa.swabatch_group_size * rpa_cfg_swa.max_ring_pages <= bkv_swa_sp)
    )


def _should_l0_bypass_swa(
    *,
    skip_post_ff: bool,
    l0_bypass_swa_gears: bool,
    is_full: bool,
    rpa_cfg,
    rpa_short_cfg,
    interpret_mode: bool,
) -> bool:
    """Return True when L0 SWA should bypass swabatch gears to cut IMEM."""
    return bool(
        skip_post_ff
        and l0_bypass_swa_gears
        and (not is_full)
        and (rpa_cfg.loop_kind == "swabatch")
        and (rpa_cfg.max_ring_pages >= 4)
        and (rpa_short_cfg is None)
        and (not interpret_mode)
    )


def _run_fused_lmh_epilogue(
    out_hidden_vmem,
    lmh_w8k_hbm,
    lmh_scale_hbm,
    lmh_out_val_ref,
    lmh_out_id_ref,
    *,
    world_size: int,
    local_width: int,
    org_vocab_size: int,
    global_vocab_size: int,
    org_vocab_padded_count: int,
    logit_scale: float,
    tn: int,
    bm_mxu: int,
    use_vreg_carry: bool,
    vmem_shapes,
    sem_shapes,
    prestarted_w_buf=None,
    prestarted_scale_vmem=None,
    prestarted_w_sem=None,
    prestarted_scale_sem=None,
    compact_imem: bool = True,
) -> None:
    """Run `#19` VMEM-direct FP8 LM head + online exact argmax + 1-hop VMEM AG epilogue."""
    from jax.experimental import pallas as pl
    from sglang_tpu.kernels.fp8_lm_head_fused import (
        run_fp8_lm_head_argmax_vmem_core,
    )

    if prestarted_w_buf is not None:
        # w_buf (vmem_shapes[0]), scale_vmem (vmem_shapes[-1]), w_sem (sem_shapes[0]),
        # and scale_sem (sem_shapes[-1]) are already live and prefetched by caller.
        def _run_inner(*refs):
            (
                best_val_buf,
                best_idx_buf,
                pack_tmp_v,
                pack_tmp_i,
                send_val_buf,
                send_id_buf,
                recv_val_buf,
                recv_id_buf,
                ag_send_sem,
                ag_val_recv_sem,
                ag_id_recv_sem,
            ) = refs
            run_fp8_lm_head_argmax_vmem_core(
                out_hidden_vmem,
                lmh_w8k_hbm,
                prestarted_scale_vmem,
                lmh_out_val_ref,
                lmh_out_id_ref,
                prestarted_w_buf,
                best_val_buf,
                best_idx_buf,
                pack_tmp_v,
                pack_tmp_i,
                send_val_buf,
                send_id_buf,
                recv_val_buf,
                recv_id_buf,
                prestarted_w_sem,
                ag_send_sem,
                ag_val_recv_sem,
                ag_id_recv_sem,
                world_size=world_size,
                local_width=local_width,
                org_vocab_size=org_vocab_size,
                global_vocab_size=global_vocab_size,
                org_vocab_padded_count=org_vocab_padded_count,
                logit_scale=logit_scale,
                tn=tn,
                bm_mxu=bm_mxu,
                use_vreg_carry=use_vreg_carry,
                prestarted_w_initial=True,
                scale_hbm_ref=lmh_scale_hbm,
                scale_sem=prestarted_scale_sem,
                prestarted_scale_dma=True,
                compact_imem=compact_imem,
            )

        pl.run_scoped(_run_inner, *vmem_shapes[1:-1], *sem_shapes[1:-1])
        return

    def _run_all(*refs):
        n_v = len(vmem_shapes)
        v_refs = refs[:n_v]
        s_refs = refs[n_v:]
        (
            w_buf,
            best_val_buf,
            best_idx_buf,
            pack_tmp_v,
            pack_tmp_i,
            send_val_buf,
            send_id_buf,
            recv_val_buf,
            recv_id_buf,
            scale_vmem,
        ) = v_refs
        w_sem, ag_send_sem, ag_val_recv_sem, ag_id_recv_sem, scale_sem = s_refs
        run_fp8_lm_head_argmax_vmem_core(
            out_hidden_vmem,
            lmh_w8k_hbm,
            scale_vmem,
            lmh_out_val_ref,
            lmh_out_id_ref,
            w_buf,
            best_val_buf,
            best_idx_buf,
            pack_tmp_v,
            pack_tmp_i,
            send_val_buf,
            send_id_buf,
            recv_val_buf,
            recv_id_buf,
            w_sem,
            ag_send_sem,
            ag_val_recv_sem,
            ag_id_recv_sem,
            world_size=world_size,
            local_width=local_width,
            org_vocab_size=org_vocab_size,
            global_vocab_size=global_vocab_size,
            org_vocab_padded_count=org_vocab_padded_count,
            logit_scale=logit_scale,
            tn=tn,
            bm_mxu=bm_mxu,
            use_vreg_carry=use_vreg_carry,
            prestarted_w_initial=False,
            scale_hbm_ref=lmh_scale_hbm,
            scale_sem=scale_sem,
            prestarted_scale_dma=False,
            compact_imem=compact_imem,
        )

    pl.run_scoped(_run_all, *vmem_shapes, *sem_shapes)


def _kn_chip_sharded_impl(
    all_refs,
    *,
    k_layers: int,
    world_size: int,
    scale_block: int,
    num_replicas: int,
    sharded_moe_in: bool,
    replica_cost_mode: str,
    ep_axis_name: str,
    pa_eps: float,
    pre_ff_eps: float,
    pre_ff_scale_input: bool,
    router_multiplier: float,
    pre_exp_eps: float,
    pre_exp_scale_input: bool,
    post_ff_eps: float,
    post_ff_scale_input: bool,
    next_in_eps: float,
    next_in_scale_input: bool,
    qkv_norm_eps: float,
    query_scale: float,
    has_rope_any: bool,
    has_rope_swa: bool,
    has_rope_ful: bool,
    need_dyn_cs: bool,
    k_scale: float,
    v_scale: float,
    rpa_sm_scale_swa: float,
    rpa_sliding_window_swa: int | None,
    rpa_out_norm_eps_swa: float,
    rpa_cfg_swa,
    rpa_one_blk_swa: bool,
    rpa_grp_vec_swa: bool,
    rpa_short_cfg_swa,
    rpa_short_cap_swa: int,
    rpa_has_quest_swa: bool,
    rpa_quest_smem_base_swa: int,
    rpa_sm_scale_ful: float,
    rpa_out_norm_eps_ful: float,
    rpa_cfg_ful,
    rpa_one_blk_ful: bool,
    rpa_grp_vec_ful: bool,
    rpa_short_cfg_ful,
    rpa_short_cap_ful: int,
    rpa_has_quest_ful: bool,
    rpa_quest_smem_base_ful: int,
    rpa_kv_pack_dense2: bool,
    rpa_kv_pack_bd4: bool,
    rpa_short_meta_off: int,
    cfg,
    has_spec_slot_arg: bool,
    has_rep_lid_arg: bool = False,
    has_free_params_arg: bool,
    interpret_mode: bool,
    alias_mate_recv: bool,
    pre_pair_cols: int,
    post_cols: int,
    qkv_cols: int,
    gate_cols: int,
    is_tp2_wo: bool,
    use_3scope: bool,
    scoped_2s_l2: bool,
    b2_next_in_shape: tuple,
    outer_2s_l2: bool,
    hoist_2s_b2: bool,
    split_b2_rpad_swa: bool,
    split_b2_rpad_ful: bool,
    defer_b2_weights: bool,
    b2_weight_shapes: tuple,
    step_c_moe_is_scope1: tuple[bool, ...],
    step_c_n_moe_outer: int,
    step_c_n_moe_scope1: int,
    step_c_n_b1_scope1: int,
    step_c_scope1_shapes: tuple,
    step_c_scope2_swa: tuple,
    step_c_scope2_ful: tuple,
    step_b3_moe_scope_tier: tuple[int, ...],
    step_b3_n_moe_outer: int,
    step_b3_s12_shapes: tuple,
    step_b3_scope1_shapes: tuple,
    step_b3_scope2_shapes: tuple,
    step_b3_scope3_shapes: tuple,
    step_b3_hoist_w_pre: bool,
    step_b3_hoist_w_gate: bool,
    alias_b3_s1_in_w1: bool,
    outer_b2_nobar: bool,
    outer_b1_nobar: bool = False,
    outer_b1_nobar_tp8: bool = False,
    outer_b1_nobar_2s: bool = False,
    outer_b1_nobar_b128: bool = False,
    alias_b1_tp8_in_w2: bool = False,
    alias_b3_rs2_b_unused: bool = False,
    alias_b3_pre_my_in_w1: bool = False,
    alias_b3_my_p_in_w1: bool = False,
    scope_b3_kv_stage: bool = False,
    alias_b3_s3_moe_in_ffn: bool = False,
    alias_b3_s1_tp16_b128: bool = False,
    tp2_wo_fp8_a2a: bool = False,
    compact_imem: bool = False,
    b2_compact_imem: bool | None = None,
    b2_qkv_gate_compact_imem: bool | None = None,
    pg_ful_in_hbm: bool = False,
    pg_swa_in_hbm: bool = False,
    pg_swa_stride: int = 0,
    pg_ful_stride: int = 0,
    pre_exp_fp8_act_scale: float | None = None,
    pre_exp_fp4_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    chip_pair_moe: bool = True,
    scoped_b3_wpre_shape=None,
    scoped_b3_w1_shape=None,
    scoped_b3_w1_outer_idx: int = -1,
    pg_swa_input_hbm: bool | None = None,
    swa_compact_w_pg: int | None = None,
    use_swa_hoist: bool = False,
    use_ful_hoist: bool = False,
    final_norm_only_last: bool = False,
    final_eps: float = 1e-5,
    final_scale_input: bool = False,
    step_b3_scope3_fnorm_shapes: tuple = (),
    scope2_fnorm_shapes: tuple = (),
    fuse_lm_head_argmax: bool = False,
    lmh_local_width: int = 0,
    lmh_org_vocab_size: int = 0,
    lmh_global_vocab_size: int = 0,
    lmh_org_vocab_padded_count: int = 0,
    lmh_logit_scale: float = 1.0,
    lmh_tn: int = 1024,
    lmh_bm_mxu: int = 0,
    lmh_use_vreg_carry: bool = False,
    lmh_vmem_shapes: tuple = (),
    lmh_sem_shapes: tuple = (),
    lmh_prefetch: bool = False,
    lmh_compact_imem: bool = True,
    l0_attn_first: bool = False,
    l0_bypass_swa_gears: bool = False,
) -> None:
    """Fused K-layer Step (c) chip-sharded kernel body inside ``@pl.loop(0, k_layers)``."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.kernels.decode_collective_bridges import _dma_wait
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        _CombinedSemSeq,
        _ag_chip_sharded_half_col_xor1,
        _run_chip_b1_vmem_core,
        _run_chip_b2_vmem_core,
        _run_chip_sharded_post_fast_core,
        _signal_barrier,
        _wait_barrier,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_routing import (
        pack_active_tokens_smem,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        plan_and_prime_muse_sparse_from_vmem,
        run_muse_sparse_experts_and_rs_from_vmem,
        zero_and_pack_muse_sparse_from_vmem,
    )

    b1_core_fn = _run_chip_b1_vmem_core
    b2_core_fn = _run_chip_b2_vmem_core
    b1_compact_kw = (
        {"compact_imem": True}
        if (compact_imem and ("compact_imem" in inspect.signature(b1_core_fn).parameters))
        else {}
    )
    b1_supports_1shot_nobar = (
        "allow_wors_1shot_nobar" in inspect.signature(b1_core_fn).parameters
    )
    _eff_b2_cim = compact_imem if b2_compact_imem is None else bool(b2_compact_imem)
    _b2_qg_kw = (
        {"qkv_gate_compact_imem": b2_qkv_gate_compact_imem}
        if (
            b2_qkv_gate_compact_imem is not None
            and ("qkv_gate_compact_imem" in inspect.signature(b2_core_fn).parameters)
        )
        else {}
    )
    b2_compact_kw = (
        {"compact_imem": _eff_b2_cim, **_b2_qg_kw}
        if (
            (_eff_b2_cim or (b2_compact_imem is not None) or _b2_qg_kw)
            and ("compact_imem" in inspect.signature(b2_core_fn).parameters)
        )
        else {}
    )
    b2_lhs_fp8_kw = (
        {"lhs_fp8_w4a8": bool(getattr(cfg, "lhs_fp8", False))}
        if ("lhs_fp8_w4a8" in inspect.signature(b2_core_fn).parameters)
        else {}
    )
    b2_supports_rope_active = "rope_active" in inspect.signature(b2_core_fn).parameters
    alloc_eff_cs = bool(need_dyn_cs and (not b2_supports_rope_active))

    it = iter(all_refs)
    rank_ref = next(it)
    layer_meta_smem = next(it)  # (K, 4) i32: [is_full, kv_lid, full_ord, has_rope]
    rep_meta_stack = next(it) if num_replicas > 0 else None  # (K, 4, tp * n_rep)
    rep_lid_stack = next(it) if (num_replicas > 0 and has_rep_lid_arg) else None  # (K,)
    spec_slot_stack = next(it) if has_spec_slot_arg else None  # (K, 1)
    free_params_stack = next(it) if has_free_params_arg else None  # (K, 4)
    use_swa_compact = swa_compact_w_pg is not None
    eff_pg_swa_input_hbm = (
        bool(pg_swa_input_hbm)
        if pg_swa_input_hbm is not None
        else (pg_swa_in_hbm or use_swa_compact)
    )
    kv_lens_ref = next(it)
    pg_swa_smem_ref = next(it) if (not eff_pg_swa_input_hbm) else None
    pg_ful_smem_ref = next(it) if (not pg_ful_in_hbm) else None
    cu_q_lens_ref = next(it)
    cu_kv_lens_ref = next(it)
    dist_swa_ref = next(it)
    dist_ful_ref = next(it)

    stream_chip_hbm = next(it)
    gated_in_ref = None if l0_attn_first else next(it)
    cos_sin_ref = next(it) if has_rope_any else None

    wo_stack = next(it)
    w_pre_stack = next(it)
    w_rtr_stack = next(it)
    w1_stack = next(it)
    s1_stack = next(it)
    w2_stack = next(it)
    s2_stack = next(it)
    w_post_stack = next(it)
    w_qkv_stack = next(it)
    w_gate_stack = next(it)
    vecs_stack = next(it)  # (K, 2, v_cols): row 0 = vecs_f32, row 1[:256] = bias
    kv_swa_bundle = next(it)  # (N_swa, num_blocks, phys, 1, 4, 128)
    kv_ful_bundle = next(it)  # (N_ful, num_blocks, phys, 1, 4, 128)

    if num_replicas > 0:
        rep_w1_stack = next(it)
        rep_s1_stack = next(it)
        rep_w2_stack = next(it)
        rep_s2_stack = next(it)
    else:
        rep_w1_stack = rep_s1_stack = rep_w2_stack = rep_s2_stack = None

    pg_swa_hbm_ref = next(it) if eff_pg_swa_input_hbm else None
    pg_ful_hbm_ref = next(it) if pg_ful_in_hbm else None
    k_summary_ful_hbm = next(it) if (rpa_has_quest_swa or rpa_has_quest_ful) else None
    if fuse_lm_head_argmax:
        lmh_w8k_hbm = next(it)
        lmh_scale_hbm = next(it)
    else:
        lmh_w8k_hbm = lmh_scale_hbm = None

    if final_norm_only_last:
        if fuse_lm_head_argmax:
            out_hidden_ref = None
            lmh_out_val_ref = next(it)
            lmh_out_id_ref = next(it)
            out_stream_chip_hbm = None
        else:
            out_hidden_ref = next(it)
            lmh_out_val_ref = lmh_out_id_ref = None
            out_stream_chip_hbm = out_hidden_ref
        out_kv_merged_hbm = next(it)  # (K-1, B, 1, 4, 128) HBM
        out_gated_ref = None
    else:
        out_hidden_ref = None
        lmh_out_val_ref = lmh_out_id_ref = None
        out_stream_chip_hbm = next(it)
        out_gated_ref = next(it)
        out_kv_merged_hbm = next(it)  # (K, B, 1, 4, 128) HBM

    r_pair = stream_chip_hbm.shape[0]
    rows = r_pair * (world_size // 2) if l0_attn_first else gated_in_ref.shape[0]
    o_in = (w_qkv_stack.shape[1] // world_size) if l0_attn_first else gated_in_ref.shape[1]
    rows_per_rank = rows // world_size
    b2_tp8_ie0_kw = (
        {"force_tp8_during_ici_early": False}
        if (world_size == 8 and r_pair == 96)
        else {}
    )
    hidden = _H * 2
    half = _H
    n_chips = world_size // 2
    use_xy = world_size == 8 and r_pair >= 16
    use_3d_x = cfg.row_mode != "dense"
    need_b1_exp_in = (not use_3d_x) and (interpret_mode or not sharded_moe_in)

    def _unpack_sems(cur_it, msc_outer: dict) -> dict:
        w_pre_sem = next(cur_it)
        w_router_sem = next(cur_it)
        s_in_sem = next(cur_it)
        s_out_sem = next(cur_it)
        if sharded_moe_in or world_size == 8:
            w_post_sem = next(cur_it)
            w_qkv_sem = next(cur_it)
            w_gate_sem = next(cur_it)
        else:
            w_post_sem, w_qkv_sem, w_gate_sem = w_pre_sem, w_router_sem, s_in_sem
        c1a_send = next(cur_it)
        c1a_recv = next(cur_it)
        rs1_send = next(cur_it)
        rs1_recv = next(cur_it)
        if use_xy:
            rs2_send = next(cur_it)
            rs2_recv = next(cur_it)
        else:
            rs2_send, rs2_recv = rs1_send, rs1_recv
        rs3_send, rs3_recv = rs1_send, rs1_recv
        if sharded_moe_in or world_size == 8:
            c1c_send = next(cur_it)
            c1c_recv = next(cur_it)
            pre_send = next(cur_it)
            pre_recv = next(cur_it)
            ag_exp_d2d_send = next(cur_it)
            ag_exp_d2d_recv = next(cur_it)
            ag_exp_recv = next(cur_it)
            ag_log_recv = next(cur_it)
        else:
            c1c_send, c1c_recv = c1a_send, c1a_recv
            pre_send, pre_recv = rs1_send, rs1_recv
            ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
            ag_exp_recv = msc_outer["fan_send_sem"].at[pl.ds(0, n_chips - 1)]
            ag_log_recv = next(cur_it)
        if msc_outer["rs_pair_ssem"] is not None:
            ag_exp_send = msc_outer["rs_pair_ssem"]
            ag_log_send = msc_outer["rs_chip_ssem"]
        else:
            ag_exp_send = next(cur_it)
            ag_log_send = next(cur_it)
        return dict(
            w_pre_sem=w_pre_sem, w_router_sem=w_router_sem,
            s_in_sem=s_in_sem, s_out_sem=s_out_sem,
            w_post_sem=w_post_sem, w_qkv_sem=w_qkv_sem, w_gate_sem=w_gate_sem,
            c1a_send=c1a_send, c1a_recv=c1a_recv,
            rs1_send=rs1_send, rs1_recv=rs1_recv,
            rs2_send=rs2_send, rs2_recv=rs2_recv,
            rs3_send=rs3_send, rs3_recv=rs3_recv,
            c1c_send=c1c_send, c1c_recv=c1c_recv,
            pre_send=pre_send, pre_recv=pre_recv,
            ag_exp_d2d_send=ag_exp_d2d_send, ag_exp_d2d_recv=ag_exp_d2d_recv,
            ag_exp_send=ag_exp_send, ag_exp_recv=ag_exp_recv,
            ag_log_send=ag_log_send, ag_log_recv=ag_log_recv,
        )

    scoped_b3_wpre_active = scoped_b3_wpre_shape is not None
    scoped_b3_w1_active = scoped_b3_w1_shape is not None
    scoped_b3_body_active = scoped_b3_wpre_active or scoped_b3_w1_active
    if use_3scope:
        _n_mo_live = step_b3_n_moe_outer - (1 if scoped_b3_w1_active else 0)
        _mo_raw = [next(it) for _ in range(_n_mo_live)]
        if scoped_b3_w1_active:
            moe_outer_refs = (
                _mo_raw[:scoped_b3_w1_outer_idx]
                + [None]
                + _mo_raw[scoped_b3_w1_outer_idx:]
            )
        else:
            moe_outer_refs = _mo_raw
        w_pre_outer = (
            next(it) if (step_b3_hoist_w_pre and not scoped_b3_wpre_active) else None
        )
        s_buf = next(it)
        moe_sh_vmem = next(it)
        b2_scalar_dummy_post = next(it)
        b2_scalar_dummy_cols = next(it)
        o_it_b3 = iter(moe_outer_refs)
        stitched_outer = [
            next(o_it_b3) if t == 0 else None for t in step_b3_moe_scope_tier
        ]
        msc_outer = _unpack_muse_sparse_scratch(
            iter(stitched_outer),
            ep=world_size, scale_block=scale_block,
            num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg,
        )
        sems = _unpack_sems(it, msc_outer)
        w_post_outer = (
            None
            if scoped_b3_w1_active
            else _alias_w_post_buf(msc_outer["w1_buf"], w_mode=msc_outer["w_mode"])
        )
        w_pre_pair_buf = None
        next_in_outer = None
        mate_recv = my_pair_bf16 = recv_pair_bf16 = ffn_pair_buf = exp_3d_buf = None
        moe_dst_vmem = moe_sh_vmem
        b2_interp_post = next(it) if interpret_mode else None
    else:
        moe_outer_refs = [next(it) for _ in range(step_c_n_moe_outer)]
        w_pre_pair_buf = None if (defer_b2_weights or split_b2_rpad_swa or split_b2_rpad_ful) else next(it)
        s_buf = next(it)
        next_in_outer = None if scoped_2s_l2 else next(it)
        mate_recv_raw = None if alias_mate_recv else next(it)
        if interpret_mode:
            send_half_outer = next(it)
            own_half_outer = next(it)
        elif scoped_2s_l2:
            send_half_outer = own_half_outer = None
        else:
            send_half_outer = next_in_outer.at[:, pl.ds(0, half)]
            own_half_outer = next_in_outer.at[:, pl.ds(half, half)]
        my_pair_bf16 = next(it)
        recv_pair_bf16 = next(it)
        ffn_pair_buf = next(it)
        exp_3d_buf = next(it)
        moe_sh_vmem = next(it) if sharded_moe_in else None
        moe_rep_vmem = (
            next(it)
            if ((not sharded_moe_in) and use_3d_x and (interpret_mode or scoped_2s_l2))
            else None
        )
        if (not interpret_mode) and sharded_moe_in and (r_pair != 8):
            b2_scalar_dummy_post = b2_scalar_dummy_cols = exp_3d_buf
        else:
            b2_scalar_dummy_post = next(it)
            b2_scalar_dummy_cols = next(it)
        o_it_2s = iter(moe_outer_refs)
        stitched_outer = [
            None if flg else next(o_it_2s) for flg in step_c_moe_is_scope1
        ]
        msc_outer = _unpack_muse_sparse_scratch(
            iter(stitched_outer),
            ep=world_size, scale_block=scale_block,
            num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg,
        )
        sems = _unpack_sems(it, msc_outer)
        w_post_outer = _alias_w_post_buf(msc_outer["w1_buf"], w_mode=msc_outer["w_mode"])
        w_pre_outer = None
        b2_interp_post = None
        if alias_mate_recv:
            _mr_bf = msc_outer["y_stage_buf"].bitcast(jnp.bfloat16)
            mate_recv = _mr_bf if _mr_bf.shape[0] == rows else _mr_bf.at[pl.ds(0, rows), :]
        else:
            mate_recv = mate_recv_raw
        use_chip_pair_moe = bool(
            chip_pair_moe
            and (not sharded_moe_in)
            and (r_pair == 8)
            and (rows_per_rank == 4)
            and use_3d_x
            and (not interpret_mode)
        )
        moe_dst_vmem = (
            moe_sh_vmem
            if sharded_moe_in
            else (
                mate_recv.at[pl.ds(0, r_pair), :]
                if use_chip_pair_moe
                else (
                    moe_rep_vmem
                    if (interpret_mode or scoped_2s_l2)
                    else next_in_outer.at[:, pl.ds(0, 4096)]
                )
            )
        )
        if interpret_mode:
            next(it)
            next(it)
            next(it)

    split_b2_rpad_any = split_b2_rpad_swa or split_b2_rpad_ful
    max_slots = max(
        rpa_cfg_swa.num_slots,
        rpa_cfg_ful.num_slots,
        rpa_short_cfg_swa.num_slots if rpa_short_cfg_swa is not None else 0,
        rpa_short_cfg_ful.num_slots if rpa_short_cfg_ful is not None else 0,
    )
    _raw_wr_smem_ref = next(it)
    _has_short_any_sm = (rpa_short_cfg_swa is not None) or (rpa_short_cfg_ful is not None)
    written_cnt_smem_ref = (
        _raw_wr_smem_ref.at[pl.ds(0, rpa_short_meta_off)]
        if _has_short_any_sm
        else _raw_wr_smem_ref
    )
    if world_size == 16:
        rpad_bkv_sems_max = msc_outer["rs_pair_ssem"].at[pl.ds(0, max_slots)]
    else:
        rpad_bkv_sems_max = next(it)
    any_quest = rpa_has_quest_swa or rpa_has_quest_ful
    q_sem_slots = max(
        _quest_n_kmm_slots(rpa_cfg_swa) if rpa_has_quest_swa else 0,
        _quest_n_kmm_slots(rpa_cfg_ful) if rpa_has_quest_ful else 0,
    )
    quest_dma_sem = _unpack_rpad_quest_sem(
        it, msc_outer, world_size=world_size, rpa_num_slots=max_slots,
        rpa_skip_kv_write=True, has_quest=any_quest, quest_sem_slots=q_sem_slots,
    )
    vecs_vmem = next(it)  # (1, vec_cols) f32
    bias_vmem = next(it)  # (1, 256) f32
    kv_stage_vmem = None if scope_b3_kv_stage else next(it)  # (B, 1, 4, 128) fp8
    kv_out_sem = next(it)  # sem((1,))
    eff_cs_vmem = next(it) if alloc_eff_cs else None
    if pg_swa_in_hbm or pg_ful_in_hbm or use_swa_compact:
        pg_hbm_buf = next(it)
        pg_hbm_meta = next(it)
        pg_hbm_sem = next(it)
    else:
        pg_hbm_buf = pg_hbm_meta = pg_hbm_sem = None
    swa_compact_smem = next(it) if use_swa_compact else None
    swa_hoist_smem = next(it) if use_swa_hoist else None
    ful_hoist_smem = next(it) if use_ful_hoist else None
    pg_swa_ref = (
        swa_compact_smem
        if use_swa_compact
        else (pg_swa_hbm_ref if pg_swa_in_hbm else pg_swa_smem_ref)
    )
    pg_ful_ref = pg_ful_hbm_ref if pg_ful_in_hbm else pg_ful_smem_ref
    eff_pg_swa_stride = (
        0
        if (use_swa_compact or not pg_swa_in_hbm)
        else (pg_swa_stride if pg_swa_stride > 0 else pg_hbm_buf.shape[0] // 2)
    )
    eff_pg_ful_stride = (
        pg_ful_stride
        if pg_ful_stride > 0
        else (pg_hbm_buf.shape[0] // 2 if pg_ful_in_hbm else 0)
    )

    _allow_cache_ful_sched = bool(
        (ful_hoist_smem is not None)
        and (rows <= 512)
        and (rpa_cfg_swa.loop_kind != "ring4k")
        and (not rpa_cfg_swa.loop_kind.startswith("shared"))
        and (not rpa_has_quest_swa)
        and (rpa_short_cfg_swa is None)
    )

    def _hoist_call_kw(is_full: bool, *, for_prepare: bool = False) -> dict:
        if is_full:
            kw = {"ful_hoist_smem": ful_hoist_smem} if ful_hoist_smem is not None else {}
            if not for_prepare:
                if pg_ful_in_hbm and (not pg_swa_in_hbm) and (ful_hoist_smem is not None):
                    kw["reset_pg_hbm_meta"] = False
                if _allow_cache_ful_sched:
                    kw["cache_ful_sched"] = True
                    kw["ful_sched_meta_off"] = 2 + max_slots
            return kw
        return {"swa_hoist_smem": swa_hoist_smem} if swa_hoist_smem is not None else {}
    rpad_q_outer = next(it) if split_b2_rpad_any else None
    rpad_gate_outer = next(it) if split_b2_rpad_any else None
    if (not use_3scope) and outer_2s_l2:
        next_in_outer = next(it)
    if use_3scope and outer_b2_nobar:
        outer_b2_next_in = next(it)
        outer_b2_mate_tok = next(it)
        outer_b2_recv_pair = next(it)
    else:
        outer_b2_next_in = outer_b2_mate_tok = outer_b2_recv_pair = None
    if use_3scope and outer_b1_nobar_tp8 and (not alias_b1_tp8_in_w2):
        outer_b1_tp8_send = next(it)
        outer_b1_tp8_mate = next(it)
    else:
        outer_b1_tp8_send = outer_b1_tp8_mate = None
    if outer_b1_nobar_2s and ((world_size == 8) or (not sharded_moe_in)):
        sems["c1c_send"] = next(it)
        sems["c1c_recv"] = next(it)
    _need_2s_mate = outer_b1_nobar_2s and (world_size == 8) and (defer_b2_weights or split_b2_rpad_any)
    outer_b1_2s_mate = next(it) if _need_2s_mate else None
    if outer_b1_nobar_2s and ((r_pair == 8) or ((world_size == 8) and (defer_b2_weights or split_b2_rpad_any))):
        outer_b1_2s_rs = (next(it), next(it), next(it), next(it))
    else:
        outer_b1_2s_rs = None
    if final_norm_only_last:
        out_gated_ref = next(it)

    me = rank_ref[0]
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side
    own_c0 = pl.multiple_of(side * half, 128)
    other_c0 = pl.multiple_of(other_side * half, 128)

    wo_buf_outer = (
        None
        if (interpret_mode or scoped_b3_w1_active or msc_outer["w1_buf"].shape != (2, 512, 4096))
        else _alias_wo_from_w1_outer(
            msc_outer["w1_buf"], o_in=o_in, half=half, is_tp2_wo=is_tp2_wo
        )
    )

    v = _slice_step_c_vecs_f32(
        vecs_vmem,
        pre_cols=pre_pair_cols, post_cols=post_cols,
        qkv_cols=qkv_cols, gate_cols=gate_cols,
    )
    no_rope_cs = (
        jnp.concatenate(
            [jnp.ones((rows, 1, 128), jnp.float32), jnp.zeros((rows, 1, 128), jnp.float32)],
            axis=1,
        )
        if alloc_eff_cs
        else None
    )

    if use_3scope and step_b3_hoist_w_pre and (not scoped_b3_wpre_active):
        w_qkv_outer = (
            w_pre_outer
            if qkv_cols == w_pre_outer.shape[1]
            else w_pre_outer.at[:, pl.ds(0, qkv_cols)]
        )
        w_gate_outer = (
            w_pre_outer.at[:, pl.ds(qkv_cols, gate_cols)]
            if step_b3_hoist_w_gate
            else None
        )
    elif not use_3scope:
        if defer_b2_weights or split_b2_rpad_any:
            w_pre_core_2s = w_qkv_2s = w_gate_2s = None
        else:
            w_pre_core_2s = w_pre_pair_buf.at[:, pl.ds(0, pre_pair_cols)]
            w_qkv_2s = (
                w_pre_pair_buf
                if qkv_cols == w_pre_pair_buf.shape[1]
                else w_pre_pair_buf.at[:, pl.ds(0, qkv_cols)]
            )
            w_gate_2s = w_pre_pair_buf.at[:, pl.ds(qkv_cols, gate_cols)]
    else:
        w_qkv_outer = w_gate_outer = None

    def _layer_hbm(li):
        post_li = jnp.maximum(li - jnp.int32(1), jnp.int32(0)) if l0_attn_first else li
        w1_l = w1_stack.at[post_li]
        w2_l = w2_stack.at[post_li]
        w1_u32 = w1_l if w1_l.dtype == jnp.uint32 else w1_l.bitcast(jnp.uint32)
        w2_u32 = w2_l if w2_l.dtype == jnp.uint32 else w2_l.bitcast(jnp.uint32)
        if num_replicas > 0:
            if rep_lid_stack is not None:
                # Non-replicated layers (rep_lid < 0) already have all -1 in rep_meta_stack[post_li, :4, :],
                # so clamping to 0 keeps HBM refs valid while replica planning/routing cleanly no-op.
                safe_rep_li = jnp.clip(
                    rep_lid_stack[post_li],
                    jnp.int32(0),
                    jnp.int32(int(rep_w1_stack.shape[0]) - 1),
                )
            else:
                safe_rep_li = post_li
            rw1_l = rep_w1_stack.at[safe_rep_li]
            rw2_l = rep_w2_stack.at[safe_rep_li]
            rw1_u32 = rw1_l if rw1_l.dtype == jnp.uint32 else rw1_l.bitcast(jnp.uint32)
            rw2_u32 = rw2_l if rw2_l.dtype == jnp.uint32 else rw2_l.bitcast(jnp.uint32)
            rs1_l = rep_s1_stack.at[safe_rep_li]
            rs2_l = rep_s2_stack.at[safe_rep_li]
            rm_l = rep_meta_stack.at[post_li]
        else:
            rw1_u32 = rs1_l = rw2_u32 = rs2_l = rm_l = None
        return dict(
            wo_hbm=wo_stack.at[post_li],
            w_pre_hbm=_slice_pair_hbm_ref(w_pre_stack.at[post_li], pair_cols=pre_pair_cols, side=side),
            w_rtr_hbm=w_rtr_stack.at[post_li],
            w1_u32=w1_u32,
            s1_ref=s1_stack.at[post_li],
            w2_u32=w2_u32,
            s2_ref=s2_stack.at[post_li],
            w_post_hbm=_slice_pair_hbm_ref(w_post_stack.at[post_li], pair_cols=post_cols, side=side),
            w_qkv_hbm=w_qkv_stack.at[jnp.minimum(li, jnp.int32(int(w_qkv_stack.shape[0]) - 1)) if final_norm_only_last else li],
            w_gate_hbm=w_gate_stack.at[jnp.minimum(li, jnp.int32(int(w_gate_stack.shape[0]) - 1)) if final_norm_only_last else li],
            rep_w1_u32=rw1_u32,
            rep_s1_ref=rs1_l,
            rep_w2_u32=rw2_u32,
            rep_s2_ref=rs2_l,
            rep_meta_ref=rm_l,
            spec_slot_ref=(spec_slot_stack.at[post_li] if has_spec_slot_arg else None),
            free_params_ref=(free_params_stack.at[post_li] if has_free_params_arg else None),
        )

    def _run_one_layer(li, *, skip_post_ff: bool = False, static_is_full: bool | None = None) -> None:
        _m_li = jnp.minimum(li, jnp.int32(int(layer_meta_smem.shape[0]) - 1)) if final_norm_only_last else li
        _kv_out_li = jnp.minimum(li, jnp.int32(int(out_kv_merged_hbm.shape[0]) - 1)) if final_norm_only_last else li
        is_full_li = layer_meta_smem[_m_li, 0]
        kv_lid = layer_meta_smem[_m_li, 1]
        full_ord = layer_meta_smem[_m_li, 2]
        has_rope_li = layer_meta_smem[_m_li, 3]
        lay = _layer_hbm(li)

        # ---- Phase 1 & 2: B1 + MoE (runs once outside lax.cond!) ----
        if not use_3scope:
            rpad_q_s1_holder = []

            def _scope1_2s(*s1_refs) -> None:
                moe_s1 = list(s1_refs[:step_c_n_moe_scope1])
                b1_s1 = s1_refs[step_c_n_moe_scope1 : step_c_n_moe_scope1 + step_c_n_b1_scope1]
                b1_i_s1 = s1_refs[step_c_n_moe_scope1 + step_c_n_b1_scope1 :]
                if scoped_2s_l2 and (not interpret_mode):
                    b1_ni_s1 = b1_s1[-1]
                    b1_s1_core = b1_s1[:-1]
                    s1_send_half = b1_ni_s1.at[:, pl.ds(0, half)]
                    s1_own_half = b1_ni_s1.at[:, pl.ds(half, half)]
                else:
                    b1_s1_core = b1_s1
                    s1_send_half = send_half_outer
                    s1_own_half = own_half_outer

                o_it = iter(moe_outer_refs)
                s1_it = iter(moe_s1)
                stitched_m = [next(s1_it) if flg else next(o_it) for flg in step_c_moe_is_scope1]
                msc = _unpack_muse_sparse_scratch(
                    iter(stitched_m), ep=world_size, scale_block=scale_block,
                    num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg,
                )
                w_router_buf, b1_ephem, exp_in_s1 = _unpack_scope1_b1_refs(
                    b1_s1_core, msc["w1_buf"], world_size=world_size, r_pair=r_pair,
                    half=half, use_xy=use_xy, need_b1_exp_in=need_b1_exp_in,
                    interpret_mode=interpret_mode,
                )
                rs1_a, rs1_b, rs2_a, rs2_b, sq_pa, rtr_pair, pre_my, pre_mate, sq_pre, logits_vmem = b1_ephem
                if outer_b1_2s_rs is not None:
                    rs1_a, rs1_b, rs2_a, rs2_b = outer_b1_2s_rs
                if use_3d_x:
                    expert_in_vmem = None
                elif (not interpret_mode) and sharded_moe_in:
                    expert_in_vmem = (
                        s1_send_half
                        if scoped_2s_l2
                        else next_in_outer.at[:, pl.ds(0, 4096)]
                    )
                else:
                    expert_in_vmem = exp_in_s1
                if interpret_mode:
                    wo_buf = b1_i_s1[0]
                elif wo_buf_outer is not None:
                    wo_buf = wo_buf_outer
                elif is_tp2_wo:
                    wo_buf = _alias_wo_from_w1_outer(
                        msc["w1_buf"], o_in=o_in, half=half, is_tp2_wo=True
                    )
                else:
                    wo_buf = _alias_wo_buf(
                        msc["w1_buf"], msc["w2_buf"], w_mode=msc["w_mode"], o_in=o_in, half=half
                    )
                if outer_b1_2s_mate is not None:
                    mate_recv_s1 = outer_b1_2s_mate
                elif outer_b1_nobar_2s and (not interpret_mode):
                    # Wave-133: outer w1_buf[1][128:128+rows] is dead after B2(li-1).w_post (< in_ag)
                    # and disjoint from rs1/rs2 in w1_buf[1][0:96], allowing 0-barrier 2-scope B1.
                    mate_recv_s1 = (
                        msc["w1_buf"].at[1].bitcast(jnp.bfloat16).at[pl.ds(128, rows), :]
                    )
                elif alias_mate_recv:
                    _mr_s1 = msc["y_stage_buf"].bitcast(jnp.bfloat16)
                    mate_recv_s1 = _mr_s1 if _mr_s1.shape[0] == rows else _mr_s1.at[pl.ds(0, rows), :]
                else:
                    mate_recv_s1 = mate_recv
                plan_holder = []

                def _dag_ici() -> None:
                    plan_holder.append(
                        plan_and_prime_muse_sparse_from_vmem(
                            me, logits_vmem, bias_vmem, v["post_exp_norm"],
                            lay["w1_u32"], lay["s1_ref"], lay["w2_u32"], lay["s2_ref"],
                            d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                            w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                            w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                            w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                            gain_f32_buf=msc["gain_f32_buf"],
                            accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"], accum_2d=msc["accum_2d"],
                            rep_w1_u32=lay["rep_w1_u32"], rep_s1_ref=lay["rep_s1_ref"],
                            rep_w2_u32=lay["rep_w2_u32"], rep_s2_ref=lay["rep_s2_ref"],
                            replica_meta_ref=lay["rep_meta_ref"],
                            owner_load_smem=msc["owner_load_smem"],
                            moved_flag_smem=msc["moved_flag_smem"],
                            local_suppress_smem=msc["local_suppress_smem"],
                            holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                            holder_cand_smem=msc["holder_cand_smem"],
                            spec_slot_ref=lay["spec_slot_ref"],
                            free_params_ref=lay["free_params_ref"],
                            ep=world_size, batch_size=rows, scale_block=scale_block,
                            num_replicas=num_replicas, replica_cost_mode=replica_cost_mode,
                            cfg=cfg, zero_and_pack=(r_pair == 8),
                        )
                    )

                def _dag_d2d2() -> None:
                    zero_and_pack_muse_sparse_from_vmem(
                        plan_holder[0], r_scratch=msc["r_scratch"],
                        accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"],
                        accum_2d=msc["accum_2d"], batch_size=rows, cfg=cfg,
                    )

                w_pre_s1 = b1_i_s1[-1] if (defer_b2_weights or split_b2_rpad_any) else w_pre_core_2s
                b1_core_fn(
                    stream_chip_hbm, out_gated_ref, lay["wo_hbm"], v["wo_scale"],
                    v["pa_alpha"], v["pa_beta"], v["pre_ff_gain"],
                    lay["w_pre_hbm"], v["w_pre_scale"], lay["w_rtr_hbm"], v["pre_exp_gain"],
                    out_stream_chip_hbm, logits_vmem, None if use_3d_x else expert_in_vmem,
                    wo_buf, w_pre_s1, w_router_buf, s_buf,
                    s1_send_half, mate_recv_s1, s1_own_half,
                    rs1_a, rs1_b, rs2_a, rs2_b,
                    my_pair_bf16, recv_pair_bf16, sq_pa, ffn_pair_buf, rtr_pair,
                    pre_my, pre_mate, sq_pre, exp_3d_buf,
                    msc["w1_sem"], sems["w_pre_sem"], sems["w_router_sem"],
                    sems["s_in_sem"], sems["s_out_sem"],
                    sems["c1a_send"], sems["c1a_recv"],
                    sems["rs1_send"], sems["rs1_recv"],
                    sems["rs2_send"], sems["rs2_recv"],
                    sems["rs3_send"], sems["rs3_recv"],
                    sems["c1c_send"], sems["c1c_recv"],
                    sems["pre_send"], sems["pre_recv"],
                    sems["ag_exp_send"], sems["ag_exp_recv"],
                    sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                    sems["ag_log_send"], sems["ag_log_recv"],
                    world_size=world_size, pa_eps=pa_eps, pre_ff_eps=pre_ff_eps,
                    pre_ff_scale_input=pre_ff_scale_input, router_multiplier=router_multiplier,
                    pre_exp_eps=pre_exp_eps, pre_exp_scale_input=pre_exp_scale_input,
                    skip_barrier_signal=outer_b1_nobar_2s,
                    skip_barrier_wait=outer_b1_nobar_2s,
                    **(
                        {"allow_wors_1shot_nobar": True}
                        if (outer_b1_nobar_2s and b1_supports_1shot_nobar)
                        else {}
                    ),
                    skip_stream_load=True, skip_stream_store=True,
                    early_router_and_log_ag=True,
                    during_ag_exp_ici_fn=_dag_ici,
                    during_ag_exp_d2d2_fn=(None if r_pair == 8 else _dag_d2d2),
                    out_expert_3d_ref=msc["x_3d_buf"],
                    prestarted_wo_dma=((not interpret_mode) and (wo_buf_outer is not None)),
                    **(
                        {"pre_exp_fp8_act_scale": pre_exp_fp8_act_scale}
                        if pre_exp_fp8_act_scale is not None
                        else {}
                    ),
                    **({"tp2_wo_fp8_a2a": True} if tp2_wo_fp8_a2a else {}),
                )
                def _on_ed() -> None:
                    pltpu.make_async_copy(lay["w_post_hbm"], w_post_outer, sems["w_post_sem"].at[0]).start()
                    if (not defer_b2_weights) and (not split_b2_rpad_any):
                        if final_norm_only_last:
                            @pl.when(li + 1 < k_layers)
                            def _pre_b2w_2s():
                                pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_2s, sems["w_qkv_sem"].at[0]).start()
                                pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_2s, sems["w_gate_sem"].at[0]).start()
                        else:
                            pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_2s, sems["w_qkv_sem"].at[0]).start()
                            pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_2s, sems["w_gate_sem"].at[0]).start()

                run_muse_sparse_experts_and_rs_from_vmem(
                    me, None, plan_holder[0],
                    d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                    w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                    w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                    w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"],
                    io_3d_buf=msc["io_3d_buf"], lhs_2d_buf=msc["lhs_2d_buf"],
                    act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                    lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                    masked_x_buf=msc["masked_x_buf"], bd_sc_buf=msc["bd_sc_buf"],
                    gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"],
                    accum_2d=msc["accum_2d"], fan_3d_buf=msc["fan_3d_buf"],
                    rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=msc["rs_pair_recv"],
                    rs_chip_send=msc["rs_chip_send"], rs_chip_recv=msc["rs_chip_recv"],
                    rs_pair_ssem=msc["rs_pair_ssem"], rs_pair_rsem=msc["rs_pair_rsem"],
                    rs_chip_ssem=msc["rs_chip_ssem"], rs_chip_rsem=msc["rs_chip_rsem"],
                    rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"],
                    rs_recv_sem=msc["rs_recv_sem"], owner_3d=msc["owner_3d"],
                    fan_send_sem=msc["fan_send_sem"], fan_recv_sem=msc["fan_recv_sem"],
                    fan_s2_send_sem=msc["fan_s2_send_sem"], fan_s2_recv_sem=msc["fan_s2_recv_sem"],
                    barrier_sem=None, output_ref=moe_dst_vmem, ep=world_size, batch_size=rows,
                    scale_block=scale_block, return_sharded=sharded_moe_in,
                    return_chip_pair=use_chip_pair_moe,
                    ep_axis_name=ep_axis_name, cfg=cfg, x_is_3d=use_3d_x,
                    wait_entry_barrier=False, write_output_ref=True, on_experts_done_fn=_on_ed,
                    **(
                        {"x_3d_fp8_scale": pre_exp_fp8_act_scale}
                        if pre_exp_fp8_act_scale is not None
                        else {}
                    ),
                )

            if not skip_post_ff:
                pl.run_scoped(_scope1_2s, *step_c_scope1_shapes)

            def _run_2s_post_s1() -> None:
                if alloc_eff_cs:
                    eff_cs_vmem[...] = jnp.where(has_rope_li != 0, cos_sin_ref[...], no_rope_cs)

                def _run_2s_scope2(*, is_full: bool) -> None:
                    branch_has_rope = (has_rope_ful if is_full else has_rope_swa) if not need_dyn_cs else has_rope_any
                    branch_cs_ref = (eff_cs_vmem if alloc_eff_cs else cos_sin_ref) if branch_has_rope else None
                    rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                    rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                    rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                    rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                    rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
                    rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
                    rpa_q_smem_base = rpa_quest_smem_base_ful if is_full else rpa_quest_smem_base_swa
                    rpa_sw = None if is_full else rpa_sliding_window_swa
                    rpa_sm_scale = rpa_sm_scale_ful if is_full else rpa_sm_scale_swa
                    rpa_norm_eps = rpa_out_norm_eps_ful if is_full else rpa_out_norm_eps_swa
                    pg_ref = pg_ful_ref if is_full else pg_swa_ref
                    dist_ref = dist_ful_ref if is_full else dist_swa_ref
                    kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                    k_sum_ref = (
                        (
                            k_summary_ful_hbm.at[full_ord]
                            if (k_summary_ful_hbm is not None and k_summary_ful_hbm.ndim == 4)
                            else k_summary_ful_hbm
                        )
                        if (is_full and rpa_has_quest)
                        else None
                    )
                    split_lay = split_b2_rpad_ful if is_full else split_b2_rpad_swa
                    s2_shapes = step_c_scope2_ful if is_full else step_c_scope2_swa
                    bkv_sems = (
                        rpad_bkv_sems_max
                        if rpa_cfg.num_slots == max_slots
                        else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                    )
                    short_meta_smem = (
                        _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                        if rpa_short_cfg is not None
                        else None
                    )
                    has_isv = bool(
                        getattr(rpa_cfg, "hoist_new_kv", False)
                        or rpa_grp_vec
                        or (rpa_short_cfg is not None)
                    )
                    use_bkv_in_ici = (
                        (not rpa_kv_pack_dense2 or rpa_grp_vec)
                        and (world_size != 16 or rpa_cfg.num_slots <= 4)
                        and not (world_size == 8 and r_pair >= 32 and rpa_short_cfg is not None)
                    )

                    def _b2_call(rpad_q_dst, rpad_g_dst, w_qkv_b2, w_gate_b2, *, after_qkv_fn, during_in_ici_fn, during_ici_early: bool, next_in_ref=None) -> None:
                        ni_use = next_in_ref if next_in_ref is not None else next_in_outer
                        if skip_post_ff and (not defer_b2_weights) and (not split_b2_rpad_any):
                            pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_b2, sems["w_qkv_sem"].at[0]).start()
                            pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_b2, sems["w_gate_sem"].at[0]).start()
                        b2_core_fn(
                            stream_chip_hbm, moe_dst_vmem, lay["w_post_hbm"], v["s_post"],
                            v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                            lay["w_qkv_hbm"], v["next_s_qkv"], lay["w_gate_hbm"], v["next_s_gate"],
                            branch_cs_ref, out_stream_chip_hbm, rpad_q_dst, kv_stage_vmem, rpad_g_dst,
                            w_post_outer, w_qkv_b2, w_gate_b2, s_buf, ffn_pair_buf, ni_use,
                            mate_recv.at[:, pl.ds(0, qkv_cols)],
                            mate_recv.at[pl.ds(r_pair, rows_per_rank), :],
                            mate_recv.at[pl.ds(0, r_pair), :],
                            b2_scalar_dummy_post, my_pair_bf16, recv_pair_bf16, ffn_pair_buf,
                            b2_scalar_dummy_cols, exp_3d_buf,
                            sems["w_post_sem"], sems["w_qkv_sem"], sems["w_gate_sem"],
                            sems["s_in_sem"], sems["s_out_sem"], sems["c1a_send"], sems["c1a_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"],
                            sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                            sems["pre_send"], sems["pre_recv"],
                            sems["ag_exp_send"], sems["ag_exp_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"],
                            sems["c1c_send"], sems["c1c_recv"],
                            world_size=world_size, sharded_moe_in=sharded_moe_in,
                            post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                            next_in_eps=next_in_eps, next_in_scale_input=next_in_scale_input,
                            fuse_qkv_epi=True, skip_post_ff=skip_post_ff, qkv_norm_eps=qkv_norm_eps, query_scale=query_scale,
                            k_scale=k_scale, v_scale=v_scale, has_rope=branch_has_rope,
                            interpret_mode=interpret_mode,
                            skip_barrier_signal=((not scoped_2s_l2) or outer_2s_l2),
                            skip_barrier_wait=((not scoped_2s_l2) or outer_2s_l2),
                            skip_stream_load=True, skip_stream_store=True,
                            prestarted_w_post_dma=True,
                            prestarted_w_qkv_dma=((not defer_b2_weights) and (not split_b2_rpad_any)),
                            prestarted_w_gate_dma=((not defer_b2_weights) and (not split_b2_rpad_any)),
                            gate_dst_ref=rpad_g_dst,
                            after_qkv_epi_fn=after_qkv_fn,
                            defer_stream_store_wait=True,
                            during_in_ici_fn=during_in_ici_fn,
                            during_in_ici_early=during_ici_early,
                            **(
                                {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                                if (next_in_fp8_act_scale is not None and not skip_post_ff)
                                else {}
                            ),
                            **(
                                {"rope_active": has_rope_li}
                                if (need_dyn_cs and (not alloc_eff_cs) and branch_has_rope)
                                else {}
                            ),
                            **b2_lhs_fp8_kw,
                        )
                        pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).start()

                    def _finish_rpad_2s(rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref, state_vmem_ref, o_vmem_ref, init_sv_vmem_ref, pre_state, quest_refs) -> None:
                        @pl.when(li + 1 < k_layers)
                        def _prestart_nxt():
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).start()
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).start()
                            if (wo_buf_outer is not None) and (not interpret_mode):
                                _start_wo_prestart_dma(
                                    wo_stack.at[li if l0_attn_first else (li + 1)], wo_buf_outer, msc_outer["w1_sem"],
                                    own_c0=own_c0, other_c0=other_c0, half=half, is_tp2_wo=is_tp2_wo,
                                )

                        if rpa_kv_pack_bd4:
                            _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)
                            q_for_rpa = rpad_q_vmem
                        elif world_size == 16:
                            q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :]
                        else:
                            q_for_rpa = rpad_q_vmem

                        if _should_l0_bypass_swa(
                            skip_post_ff=skip_post_ff,
                            l0_bypass_swa_gears=l0_bypass_swa_gears,
                            is_full=is_full,
                            rpa_cfg=rpa_cfg,
                            rpa_short_cfg=rpa_short_cfg,
                            interpret_mode=interpret_mode,
                        ):
                            from sglang_tpu.attention.pallas.rpa_v3_decode_fast import _run_rpad_vmem_core

                            _run_rpad_vmem_core(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                                kv_merged_vmem_ref=kv_stage_vmem, gate_vmem_ref=rpad_gate_vmem,
                                kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                                updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                                state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                                kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                                written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                                cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                                k_scale=k_scale, v_scale=v_scale, decode_query_size=1,
                                in_kernel_pack2=True, has_gate=True, out_norm_eps=rpa_norm_eps,
                                kv_pack_dense2=rpa_kv_pack_dense2, interpret_mode=interpret_mode,
                                skip_kv_write=True, kv_pack_bd4=rpa_kv_pack_bd4, cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk, prestarted_bkv_state=pre_state,
                                use_grp_vec=rpa_grp_vec, swabatch_thresh=(1 << 30,),
                                swa_compact_w_pg=swa_compact_w_pg,
                                **_hoist_call_kw(False),
                                **_pg_hbm_call_kw(
                                    eff_pg_swa_stride,
                                    pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                                ),
                            )
                        else:
                            _run_rpad_vmem_maybe_short(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                                kv_merged_vmem_ref=kv_stage_vmem, gate_vmem_ref=rpad_gate_vmem,
                                kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                                updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                                state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                                kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                                written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                                cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                                k_scale=k_scale, v_scale=v_scale, cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk, out_norm_eps=rpa_norm_eps,
                                kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode, prestarted_bkv_state=pre_state,
                                use_grp_vec=rpa_grp_vec, skip_kv_write=True,
                                short_cfg=rpa_short_cfg, short_meta_smem=short_meta_smem,
                                k_summary_hbm_ref=k_sum_ref,
                                quest_kmm_vmem_ref=quest_refs[0], quest_sc_vmem_ref=quest_refs[1],
                                quest_words_vmem_ref=quest_refs[2], quest_dma_sem=quest_dma_sem,
                                quest_smem_base=rpa_q_smem_base,
                                swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                **_hoist_call_kw(is_full),
                                **_pg_hbm_call_kw(
                                    eff_pg_ful_stride if is_full else eff_pg_swa_stride,
                                    pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                                ),
                            )
                        pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()

                        @pl.when(li + 1 < k_layers)
                        def _wait_nxt_vecs():
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).wait()
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).wait()

                    def _run_bkv_dma(bkv_ref, init_sv_ref) -> dict | tuple | None:
                        if _should_l0_bypass_swa(
                            skip_post_ff=skip_post_ff,
                            l0_bypass_swa_gears=l0_bypass_swa_gears,
                            is_full=is_full,
                            rpa_cfg=rpa_cfg,
                            rpa_short_cfg=rpa_short_cfg,
                            interpret_mode=interpret_mode,
                        ):
                            from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                                prepare_and_start_rpad_dmas,
                            )

                            return prepare_and_start_rpad_dmas(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                bkv_vmem_ref=bkv_ref, bkv_sems=bkv_sems,
                                sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                decode_query_size=1, kv_pack_dense2=rpa_kv_pack_dense2,
                                interpret_mode=interpret_mode, b_tokens=rows,
                                init_sv_vmem_ref=init_sv_ref, use_grp_vec=rpa_grp_vec,
                                kv_pack_bd4=rpa_kv_pack_bd4,
                                swabatch_thresh=(1 << 30,),
                                swa_compact_w_pg=swa_compact_w_pg,
                                **_hoist_call_kw(False, for_prepare=True),
                            )
                        return _prepare_rpad_dmas_maybe_short(
                            kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                            cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                            distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                            bkv_vmem_ref=bkv_ref, bkv_sems=bkv_sems,
                            sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                            kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                            interpret_mode=interpret_mode, b_tokens=rows,
                            init_sv_vmem_ref=init_sv_ref, use_grp_vec=rpa_grp_vec,
                            short_cfg=rpa_short_cfg, short_cap_tokens=rpa_short_cap,
                            short_meta_smem=short_meta_smem, skip_kv_write=True,
                            swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                            **_hoist_call_kw(is_full, for_prepare=True),
                        )

                    if defer_b2_weights:
                        def _scope2_defer(*s2_shared) -> None:
                            rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref = s2_shared

                            def _b2_inner(*b2w_refs):
                                w_qkv_s2, w_gate_s2 = b2w_refs[0], b2w_refs[1]
                                ni_s2 = b2w_refs[-1] if skip_post_ff else (b2w_refs[2] if (scoped_2s_l2 and not outer_2s_l2) else None)
                                pre_holder = []

                                def _start_bkv() -> None:
                                    pre_holder.append(_run_bkv_dma(bkv_vmem_ref, bkv_vmem_ref if has_isv else None))

                                _b2_call(
                                    rpad_q_vmem, rpad_gate_vmem, w_qkv_s2, w_gate_s2,
                                    after_qkv_fn=(None if use_bkv_in_ici else _start_bkv),
                                    during_in_ici_fn=(_start_bkv if use_bkv_in_ici else None),
                                    during_ici_early=(use_bkv_in_ici and world_size == 16 and r_pair >= 16),
                                    next_in_ref=ni_s2,
                                )
                                return pre_holder[0]

                            _b2w_def = (*b2_weight_shapes[:2], pltpu.VMEM((rows, hidden), jnp.bfloat16)) if skip_post_ff else b2_weight_shapes
                            pre_st = pl.run_scoped(_b2_inner, *_b2w_def)

                            def _rpad_inner(*rpad_tail_refs) -> None:
                                r_it = iter(rpad_tail_refs)
                                state_vmem_ref = next(r_it)
                                o_vmem_ref = next(r_it)
                                init_sv_vmem_ref = next(r_it) if has_isv else None
                                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                _finish_rpad_2s(
                                    rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref,
                                    state_vmem_ref, o_vmem_ref, init_sv_vmem_ref, pre_st, quest_refs,
                                )

                            pl.run_scoped(_rpad_inner, *s2_shapes[3:])

                        pl.run_scoped(_scope2_defer, *s2_shapes[:3])
                    elif split_lay:
                        def _split_b2(*b2w_refs) -> None:
                            w_qkv_s2, w_gate_s2 = b2w_refs[0], b2w_refs[1]
                            ni_s2 = b2w_refs[-1] if skip_post_ff else (b2w_refs[2] if (scoped_2s_l2 and not outer_2s_l2) else None)
                            _b2_call(
                                rpad_q_outer, rpad_gate_outer, w_qkv_s2, w_gate_s2,
                                after_qkv_fn=None, during_in_ici_fn=None, during_ici_early=False,
                                next_in_ref=ni_s2,
                            )

                        _b2w_spl = (*b2_weight_shapes[:2], pltpu.VMEM((rows, hidden), jnp.bfloat16)) if skip_post_ff else b2_weight_shapes
                        pl.run_scoped(_split_b2, *_b2w_spl)

                        def _split_rpad(*r_refs) -> None:
                            r_it = iter(r_refs)
                            bkv_vmem_ref = next(r_it)
                            state_vmem_ref = next(r_it)
                            o_vmem_ref = next(r_it)
                            init_sv_vmem_ref = next(r_it) if has_isv else None
                            quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                            pre_st = _run_bkv_dma(bkv_vmem_ref, init_sv_vmem_ref)
                            _finish_rpad_2s(
                                rpad_q_outer, rpad_gate_outer, bkv_vmem_ref,
                                state_vmem_ref, o_vmem_ref, init_sv_vmem_ref, pre_st, quest_refs,
                            )

                        pl.run_scoped(_split_rpad, *s2_shapes[2:])
                    else:
                        def _scope2_fn(*s2_refs) -> None:
                            s2_it = iter(s2_refs)
                            rpad_q_vmem, _, rpad_gate_vmem, bkv_vmem_ref, state_vmem_ref, o_vmem_ref, _, init_sv_vmem_ref = _unpack_rpad_scope_refs(
                                s2_it, rpa_skip_kv_write=True,
                                rpa_kv_pack_dense2=rpa_kv_pack_dense2, rpa_kv_pack_bd4=rpa_kv_pack_bd4,
                                rpa_cfg=rpa_cfg, rpa_use_grp_vec=rpa_grp_vec,
                                has_short_full=(rpa_short_cfg is not None),
                            )
                            quest_refs = _unpack_rpad_quest_refs(s2_it, has_quest=rpa_has_quest)
                            ni_s2_base = next(s2_it) if (scoped_2s_l2 and not outer_2s_l2) else None
                            ni_s2 = next(s2_it) if skip_post_ff else ni_s2_base
                            pre_holder = []

                            def _start_bkv() -> None:
                                pre_holder.append(_run_bkv_dma(bkv_vmem_ref, init_sv_vmem_ref))

                            _b2_call(
                                rpad_q_vmem, rpad_gate_vmem, w_qkv_2s, w_gate_2s,
                                after_qkv_fn=(None if use_bkv_in_ici else _start_bkv),
                                during_in_ici_fn=(_start_bkv if use_bkv_in_ici else None),
                                during_ici_early=(use_bkv_in_ici and world_size == 16 and r_pair >= 16),
                                next_in_ref=ni_s2,
                            )
                            _finish_rpad_2s(
                                rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref,
                                state_vmem_ref, o_vmem_ref, init_sv_vmem_ref, pre_holder[0], quest_refs,
                            )

                        _s2_sc_sh = (*s2_shapes, pltpu.VMEM((rows, hidden), jnp.bfloat16)) if skip_post_ff else s2_shapes
                        pl.run_scoped(_scope2_fn, *_s2_sc_sh)

                _can_2s_hoist_rope = (not alloc_eff_cs) and (need_dyn_cs or (has_rope_swa == has_rope_ful))
                _hoist_2s_split = bool(
                    hoist_2s_b2
                    and (not defer_b2_weights)
                    and split_b2_rpad_swa
                    and split_b2_rpad_ful
                    and _can_2s_hoist_rope
                    and (static_is_full is None)
                )
                _bkv_2s_swa = step_c_scope2_swa[2]
                _bkv_2s_ful = step_c_scope2_ful[2]
                _bkv_2s_same = _bkv_2s_swa == _bkv_2s_ful
                _bkv_2s_alias = _bkv_2s_same or (
                    len(_bkv_2s_swa.shape) == 6
                    and len(_bkv_2s_ful.shape) == 6
                    and _bkv_2s_swa.shape[2:] == _bkv_2s_ful.shape[2:]
                    and _bkv_2s_swa.dtype == _bkv_2s_ful.dtype
                )
                _hoist_2s_y1 = bool(
                    hoist_2s_b2
                    and (not split_b2_rpad_swa)
                    and (not split_b2_rpad_ful)
                    and (not split_b2_rpad_any)
                    and (step_c_scope2_swa[:2] == step_c_scope2_ful[:2])
                    and _bkv_2s_alias
                    and _can_2s_hoist_rope
                    and (static_is_full is None)
                )
                if _hoist_2s_split:
                    _h2s_has_rope = has_rope_any if need_dyn_cs else has_rope_swa
                    _h2s_cs_ref = cos_sin_ref if _h2s_has_rope else None

                    def _h2s_b2_only(*b2w_refs) -> None:
                        w_qkv_s2, w_gate_s2 = b2w_refs[0], b2w_refs[1]
                        if skip_post_ff:
                            ni_use = b2w_refs[-1]
                        else:
                            ni_s2 = b2w_refs[2] if (scoped_2s_l2 and not outer_2s_l2) else None
                            ni_use = ni_s2 if ni_s2 is not None else next_in_outer
                        b2_core_fn(
                            stream_chip_hbm, moe_dst_vmem, lay["w_post_hbm"], v["s_post"],
                            v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                            lay["w_qkv_hbm"], v["next_s_qkv"], lay["w_gate_hbm"], v["next_s_gate"],
                            _h2s_cs_ref, out_stream_chip_hbm, rpad_q_outer, kv_stage_vmem, rpad_gate_outer,
                            w_post_outer, w_qkv_s2, w_gate_s2, s_buf, ffn_pair_buf, ni_use,
                            mate_recv.at[:, pl.ds(0, qkv_cols)],
                            mate_recv.at[pl.ds(r_pair, rows_per_rank), :],
                            mate_recv.at[pl.ds(0, r_pair), :],
                            b2_scalar_dummy_post, my_pair_bf16, recv_pair_bf16, ffn_pair_buf,
                            b2_scalar_dummy_cols, exp_3d_buf,
                            sems["w_post_sem"], sems["w_qkv_sem"], sems["w_gate_sem"],
                            sems["s_in_sem"], sems["s_out_sem"], sems["c1a_send"], sems["c1a_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"],
                            sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                            sems["pre_send"], sems["pre_recv"],
                            sems["ag_exp_send"], sems["ag_exp_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"],
                            sems["c1c_send"], sems["c1c_recv"],
                            world_size=world_size, sharded_moe_in=sharded_moe_in,
                            post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                            next_in_eps=next_in_eps, next_in_scale_input=next_in_scale_input,
                            fuse_qkv_epi=True, skip_post_ff=skip_post_ff, qkv_norm_eps=qkv_norm_eps, query_scale=query_scale,
                            k_scale=k_scale, v_scale=v_scale, has_rope=_h2s_has_rope,
                            interpret_mode=interpret_mode,
                            skip_barrier_signal=((not scoped_2s_l2) or outer_2s_l2),
                            skip_barrier_wait=((not scoped_2s_l2) or outer_2s_l2),
                            skip_stream_load=True, skip_stream_store=True,
                            prestarted_w_post_dma=True,
                            prestarted_w_qkv_dma=False,
                            prestarted_w_gate_dma=False,
                            gate_dst_ref=rpad_gate_outer,
                            after_qkv_epi_fn=None,
                            defer_stream_store_wait=True,
                            during_in_ici_fn=None,
                            during_in_ici_early=False,
                            **(
                                {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                                if (next_in_fp8_act_scale is not None and not skip_post_ff)
                                else {}
                            ),
                            **(
                                {"rope_active": has_rope_li}
                                if (need_dyn_cs and (not alloc_eff_cs) and _h2s_has_rope)
                                else {}
                            ),
                            **b2_lhs_fp8_kw,
                        )
                        pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).start()

                    _h2s_shapes = (*b2_weight_shapes[:2], pltpu.VMEM((rows, hidden), jnp.bfloat16)) if skip_post_ff else b2_weight_shapes
                    pl.run_scoped(_h2s_b2_only, *_h2s_shapes)

                    @pl.when(li + 1 < k_layers)
                    def _prestart_nxt_h2s():
                        pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).start()
                        pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).start()
                        if (wo_buf_outer is not None) and (not interpret_mode):
                            _start_wo_prestart_dma(
                                wo_stack.at[li if l0_attn_first else (li + 1)], wo_buf_outer, msc_outer["w1_sem"],
                                own_c0=own_c0, other_c0=other_c0, half=half, is_tp2_wo=is_tp2_wo,
                            )

                    if rpa_kv_pack_bd4:
                        _q_roll_bd4_inplace(rpad_q_outer, interpret_mode=interpret_mode)

                    def _h2s_rpad_only(*, is_full: bool) -> None:
                        rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                        rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                        rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                        rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                        rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
                        rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
                        rpa_q_smem_base = rpa_quest_smem_base_ful if is_full else rpa_quest_smem_base_swa
                        rpa_sw = None if is_full else rpa_sliding_window_swa
                        rpa_sm_scale = rpa_sm_scale_ful if is_full else rpa_sm_scale_swa
                        rpa_norm_eps = rpa_out_norm_eps_ful if is_full else rpa_out_norm_eps_swa
                        pg_ref = pg_ful_ref if is_full else pg_swa_ref
                        dist_ref = dist_ful_ref if is_full else dist_swa_ref
                        kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                        k_sum_ref = (
                            (
                                k_summary_ful_hbm.at[full_ord]
                                if (k_summary_ful_hbm is not None and k_summary_ful_hbm.ndim == 4)
                                else k_summary_ful_hbm
                            )
                            if (is_full and rpa_has_quest)
                            else None
                        )
                        s2_shapes = step_c_scope2_ful if is_full else step_c_scope2_swa
                        bkv_sems = (
                            rpad_bkv_sems_max
                            if rpa_cfg.num_slots == max_slots
                            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                        )
                        short_meta_smem = (
                            _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                            if rpa_short_cfg is not None
                            else None
                        )
                        has_isv = bool(
                            getattr(rpa_cfg, "hoist_new_kv", False)
                            or rpa_grp_vec
                            or (rpa_short_cfg is not None)
                        )

                        def _rp_in(*r_refs) -> None:
                            r_it = iter(r_refs)
                            bkv_vmem_ref = next(r_it)
                            state_vmem_ref = next(r_it)
                            o_vmem_ref = next(r_it)
                            init_sv_vmem_ref = next(r_it) if has_isv else None
                            quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                            pre_st = _prepare_rpad_dmas_maybe_short(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                                sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode, b_tokens=rows,
                                init_sv_vmem_ref=init_sv_vmem_ref, use_grp_vec=rpa_grp_vec,
                                short_cfg=rpa_short_cfg, short_cap_tokens=rpa_short_cap,
                                short_meta_smem=short_meta_smem, skip_kv_write=True,
                                swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                **_hoist_call_kw(is_full, for_prepare=True),
                            )
                            q_for_rpa = rpad_q_outer.at[:, pl.ds(0, 8), :] if (world_size == 16 and not rpa_kv_pack_bd4) else rpad_q_outer
                            _run_rpad_vmem_maybe_short(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                                kv_merged_vmem_ref=kv_stage_vmem, gate_vmem_ref=rpad_gate_outer,
                                kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                                updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                                state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                                kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                                written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                                cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                                k_scale=k_scale, v_scale=v_scale, cfg=rpa_cfg,
                                one_block_per_seq=rpa_one_blk, out_norm_eps=rpa_norm_eps,
                                kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode, prestarted_bkv_state=pre_st,
                                use_grp_vec=rpa_grp_vec, skip_kv_write=True,
                                short_cfg=rpa_short_cfg, short_meta_smem=short_meta_smem,
                                k_summary_hbm_ref=k_sum_ref,
                                quest_kmm_vmem_ref=quest_refs[0], quest_sc_vmem_ref=quest_refs[1],
                                quest_words_vmem_ref=quest_refs[2], quest_dma_sem=quest_dma_sem,
                                quest_smem_base=rpa_q_smem_base,
                                swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                **_hoist_call_kw(is_full),
                                **_pg_hbm_call_kw(
                                    eff_pg_ful_stride if is_full else eff_pg_swa_stride,
                                    pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                                ),
                            )

                        pl.run_scoped(_rp_in, *s2_shapes[2:])

                    if static_is_full is not None:
                        _h2s_rpad_only(is_full=static_is_full)
                    else:
                        lax.cond(
                            is_full_li != 0,
                            lambda _: _h2s_rpad_only(is_full=True),
                            lambda _: _h2s_rpad_only(is_full=False),
                            None,
                        )
                    pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()

                    @pl.when(li + 1 < k_layers)
                    def _wait_nxt_h2s():
                        pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).wait()
                        pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).wait()
                    return

                if _hoist_2s_y1:
                    _h2y_has_rope = has_rope_any if need_dyn_cs else has_rope_swa
                    _h2y_cs_ref = cos_sin_ref if _h2y_has_rope else None
                    _bkv_2s_sp = int(_bkv_2s_swa.shape[1]) if len(_bkv_2s_swa.shape) >= 2 else 0
                    _can_share_2s_y3 = (world_size == 8) and _can_share_swabatch_y3_cfg(
                        rpa_cfg_swa=rpa_cfg_swa,
                        rpa_cfg_ful=rpa_cfg_ful,
                        rpa_grp_vec_swa=rpa_grp_vec_swa,
                        rpa_grp_vec_ful=rpa_grp_vec_ful,
                        rpa_one_blk_swa=rpa_one_blk_swa,
                        rpa_one_blk_ful=rpa_one_blk_ful,
                        rpa_short_cfg_swa=rpa_short_cfg_swa,
                        rpa_short_cfg_ful=rpa_short_cfg_ful,
                        rpa_has_quest_swa=rpa_has_quest_swa,
                        rpa_has_quest_ful=rpa_has_quest_ful,
                        rpa_sliding_window_swa=rpa_sliding_window_swa,
                        step_c_scope2_swa=step_c_scope2_swa,
                        step_c_scope2_ful=step_c_scope2_ful,
                        rpa_sm_scale_swa=rpa_sm_scale_swa,
                        rpa_sm_scale_ful=rpa_sm_scale_ful,
                        rpa_out_norm_eps_swa=rpa_out_norm_eps_swa,
                        rpa_out_norm_eps_ful=rpa_out_norm_eps_ful,
                        kv_swa_phys_rows=int(kv_swa_bundle.shape[2]),
                        kv_ful_phys_rows=int(kv_ful_bundle.shape[2]),
                        pg_ful_in_hbm=pg_ful_in_hbm,
                        pg_swa_in_hbm=pg_swa_in_hbm,
                        use_swa_compact=use_swa_compact,
                        bkv_swa_sp=_bkv_2s_sp,
                    )
                    if _can_share_2s_y3:
                        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                            _run_rpad_vmem_core,
                            prepare_and_start_rpad_dmas,
                        )

                        _y3_2s_swa_lid = jnp.where(is_full_li == 0, kv_lid, jnp.int32(0))
                        _y3_2s_ful_lid = jnp.where(is_full_li != 0, kv_lid, jnp.int32(0))
                        _y3_2s_alt = (
                            is_full_li != 0,
                            kv_ful_bundle.at[_y3_2s_ful_lid],
                            pg_ful_ref,
                            dist_ful_ref,
                        )
                        _y3_2s_bkv_sems = (
                            rpad_bkv_sems_max
                            if rpa_cfg_swa.num_slots == max_slots
                            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg_swa.num_slots)]
                        )
                        _y1_2s_bkv_sh = _bkv_2s_swa
                    else:
                        _max_2s_sp = max(
                            int(_bkv_2s_swa.shape[0]) * int(_bkv_2s_swa.shape[1]),
                            int(_bkv_2s_ful.shape[0]) * int(_bkv_2s_ful.shape[1]),
                        )
                        _y1_2s_bkv_sh = (
                            _bkv_2s_swa
                            if _bkv_2s_same
                            else pltpu.VMEM((_max_2s_sp, *_bkv_2s_swa.shape[2:]), _bkv_2s_swa.dtype)
                        )
                    _use_ici_2s_swa = (
                        (not rpa_kv_pack_dense2 or rpa_grp_vec_swa)
                        and (world_size != 16 or rpa_cfg_swa.num_slots <= 4)
                        and not (world_size == 8 and r_pair >= 32 and rpa_short_cfg_swa is not None)
                    )
                    _use_ici_2s_ful = (
                        (not rpa_kv_pack_dense2 or rpa_grp_vec_ful)
                        and (world_size != 16 or rpa_cfg_ful.num_slots <= 4)
                        and not (world_size == 8 and r_pair >= 32 and rpa_short_cfg_ful is not None)
                    )
                    _use_ici_2s = _use_ici_2s_swa and _use_ici_2s_ful
                    _has_tail_ni_2s = bool((not defer_b2_weights) and scoped_2s_l2 and (not outer_2s_l2) and (not interpret_mode))

                    def _view_2s_bkv(bkv_raw_ref, *, is_full: bool):
                        if _bkv_2s_same:
                            return bkv_raw_ref
                        tgt_sh = _bkv_2s_ful.shape if is_full else _bkv_2s_swa.shape
                        n_sp = int(tgt_sh[0]) * int(tgt_sh[1])
                        sl = bkv_raw_ref if n_sp == _max_2s_sp else bkv_raw_ref.at[pl.ds(0, n_sp)]
                        return sl.reshape(tgt_sh)

                    def _start_2s_bkv(*, is_full: bool, bkv_raw_ref):
                        bkv_vmem_ref = _view_2s_bkv(bkv_raw_ref, is_full=is_full)
                        rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                        rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                        rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                        rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                        rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
                        rpa_sw = None if is_full else rpa_sliding_window_swa
                        pg_ref = pg_ful_ref if is_full else pg_swa_ref
                        dist_ref = dist_ful_ref if is_full else dist_swa_ref
                        kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                        bkv_sems = (
                            rpad_bkv_sems_max
                            if rpa_cfg.num_slots == max_slots
                            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                        )
                        short_meta_smem = (
                            _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                            if rpa_short_cfg is not None
                            else None
                        )
                        has_isv = bool(
                            getattr(rpa_cfg, "hoist_new_kv", False)
                            or rpa_grp_vec
                            or (rpa_short_cfg is not None)
                        )
                        raw = _prepare_rpad_dmas_maybe_short(
                            kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                            cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                            distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                            bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                            sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                            kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                            interpret_mode=interpret_mode, b_tokens=rows,
                            init_sv_vmem_ref=(bkv_vmem_ref if has_isv else None),
                            use_grp_vec=rpa_grp_vec, short_cfg=rpa_short_cfg,
                            short_cap_tokens=rpa_short_cap, short_meta_smem=short_meta_smem,
                            skip_kv_write=True,
                            swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                            **_hoist_call_kw(is_full, for_prepare=True),
                        )
                        if raw is None or len(raw) == 0:
                            return (jnp.int32(0), jnp.int32(0), jnp.bool_(False))
                        return (raw[0].astype(jnp.int32), raw[1].astype(jnp.int32), raw[2].astype(jnp.bool_))

                    def _scope2_y1_outer(*sh_refs) -> None:
                        rpad_q_vmem, rpad_gate_vmem, bkv_raw_ref = sh_refs[:3]

                        def _b2_exec_y1(w_qkv_b2, w_gate_b2, ni_s2):
                            pre_h = []

                            def _sb():
                                if _can_share_2s_y3:
                                    pre_h.append(
                                        prepare_and_start_rpad_dmas(
                                            kv_lens_ref=kv_lens_ref,
                                            page_indices_ref=pg_swa_ref,
                                            cu_q_lens_ref=cu_q_lens_ref,
                                            cu_kv_lens_ref=cu_kv_lens_ref,
                                            distribution_ref=dist_swa_ref,
                                            kv_cache_hbm_ref=kv_swa_bundle.at[_y3_2s_swa_lid],
                                            bkv_vmem_ref=bkv_raw_ref,
                                            bkv_sems=_y3_2s_bkv_sems,
                                            sliding_window=rpa_sliding_window_swa,
                                            cfg=rpa_cfg_swa,
                                            one_block_per_seq=True,
                                            decode_query_size=1,
                                            kv_pack_dense2=rpa_kv_pack_dense2,
                                            interpret_mode=interpret_mode,
                                            b_tokens=rows,
                                            init_sv_vmem_ref=bkv_raw_ref,
                                            use_grp_vec=True,
                                            kv_pack_bd4=rpa_kv_pack_bd4,
                                            alt_source=_y3_2s_alt,
                                            swabatch_thresh=None,
                                        )
                                    )
                                else:
                                    pre_h.append(
                                        lax.cond(
                                            is_full_li != 0,
                                            lambda _: _start_2s_bkv(is_full=True, bkv_raw_ref=bkv_raw_ref),
                                            lambda _: _start_2s_bkv(is_full=False, bkv_raw_ref=bkv_raw_ref),
                                            None,
                                        )
                                    )

                            ni_use = ni_s2 if ni_s2 is not None else next_in_outer
                            b2_core_fn(
                                stream_chip_hbm, moe_dst_vmem, lay["w_post_hbm"], v["s_post"],
                                v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                                lay["w_qkv_hbm"], v["next_s_qkv"], lay["w_gate_hbm"], v["next_s_gate"],
                                _h2y_cs_ref, out_stream_chip_hbm, rpad_q_vmem, kv_stage_vmem, rpad_gate_vmem,
                                w_post_outer, w_qkv_b2, w_gate_b2, s_buf, ffn_pair_buf, ni_use,
                                mate_recv.at[:, pl.ds(0, qkv_cols)],
                                mate_recv.at[pl.ds(r_pair, rows_per_rank), :],
                                mate_recv.at[pl.ds(0, r_pair), :],
                                b2_scalar_dummy_post, my_pair_bf16, recv_pair_bf16, ffn_pair_buf,
                                b2_scalar_dummy_cols, exp_3d_buf,
                                sems["w_post_sem"], sems["w_qkv_sem"], sems["w_gate_sem"],
                                sems["s_in_sem"], sems["s_out_sem"], sems["c1a_send"], sems["c1a_recv"],
                                sems["ag_log_send"], sems["ag_log_recv"],
                                sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                                sems["pre_send"], sems["pre_recv"],
                                sems["ag_exp_send"], sems["ag_exp_recv"],
                                sems["ag_log_send"], sems["ag_log_recv"],
                                sems["c1c_send"], sems["c1c_recv"],
                                world_size=world_size, sharded_moe_in=sharded_moe_in,
                                post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                                next_in_eps=next_in_eps, next_in_scale_input=next_in_scale_input,
                                fuse_qkv_epi=True, skip_post_ff=skip_post_ff, qkv_norm_eps=qkv_norm_eps, query_scale=query_scale,
                                k_scale=k_scale, v_scale=v_scale, has_rope=_h2y_has_rope,
                                interpret_mode=interpret_mode,
                                skip_barrier_signal=((not scoped_2s_l2) or outer_2s_l2),
                                skip_barrier_wait=((not scoped_2s_l2) or outer_2s_l2),
                                skip_stream_load=True, skip_stream_store=True,
                                prestarted_w_post_dma=True,
                                prestarted_w_qkv_dma=(not defer_b2_weights),
                                prestarted_w_gate_dma=(not defer_b2_weights),
                                gate_dst_ref=rpad_gate_vmem,
                                after_qkv_epi_fn=(None if _use_ici_2s else _sb),
                                defer_stream_store_wait=True,
                                during_in_ici_fn=(_sb if _use_ici_2s else None),
                                during_in_ici_early=(_use_ici_2s and world_size == 16 and r_pair >= 16),
                                **(
                                    {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                                    if next_in_fp8_act_scale is not None
                                    else {}
                                ),
                                **(
                                    {"rope_active": has_rope_li}
                                    if (need_dyn_cs and (not alloc_eff_cs) and _h2y_has_rope)
                                    else {}
                                ),
                                **b2_lhs_fp8_kw,
                            )
                            pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).start()
                            return pre_h[0]

                        if defer_b2_weights:
                            pre_st_norm = pl.run_scoped(
                                lambda *b2w_r: _b2_exec_y1(
                                    b2w_r[0],
                                    b2w_r[1],
                                    (b2w_r[2] if (scoped_2s_l2 and not outer_2s_l2) else None),
                                ),
                                *b2_weight_shapes,
                            )
                        elif _has_tail_ni_2s:
                            pre_st_norm = pl.run_scoped(
                                lambda ni_ref: _b2_exec_y1(w_qkv_2s, w_gate_2s, ni_ref),
                                step_c_scope2_swa[-1],
                            )
                        else:
                            pre_st_norm = _b2_exec_y1(w_qkv_2s, w_gate_2s, None)

                        @pl.when(li + 1 < k_layers)
                        def _prestart_nxt_h2y():
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).start()
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).start()
                            if (wo_buf_outer is not None) and (not interpret_mode):
                                _start_wo_prestart_dma(
                                    wo_stack.at[li if l0_attn_first else (li + 1)], wo_buf_outer, msc_outer["w1_sem"],
                                    own_c0=own_c0, other_c0=other_c0, half=half, is_tp2_wo=is_tp2_wo,
                                )

                        if rpa_kv_pack_bd4:
                            _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)

                        def _tail_2s_y1(*, is_full: bool) -> None:
                            bkv_vmem_ref = _view_2s_bkv(bkv_raw_ref, is_full=is_full)
                            rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                            rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                            rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                            rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                            rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
                            rpa_q_smem_base = rpa_quest_smem_base_ful if is_full else rpa_quest_smem_base_swa
                            rpa_sw = None if is_full else rpa_sliding_window_swa
                            rpa_sm_scale = rpa_sm_scale_ful if is_full else rpa_sm_scale_swa
                            rpa_norm_eps = rpa_out_norm_eps_ful if is_full else rpa_out_norm_eps_swa
                            pg_ref = pg_ful_ref if is_full else pg_swa_ref
                            dist_ref = dist_ful_ref if is_full else dist_swa_ref
                            kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                            k_sum_ref = (
                                (
                                    k_summary_ful_hbm.at[full_ord]
                                    if (k_summary_ful_hbm is not None and k_summary_ful_hbm.ndim == 4)
                                    else k_summary_ful_hbm
                                )
                                if (is_full and rpa_has_quest)
                                else None
                            )
                            s2_shapes_raw = step_c_scope2_ful if is_full else step_c_scope2_swa
                            tail_shapes = s2_shapes_raw[3:-1] if _has_tail_ni_2s else s2_shapes_raw[3:]
                            bkv_sems = (
                                rpad_bkv_sems_max
                                if rpa_cfg.num_slots == max_slots
                                else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                            )
                            short_meta_smem = (
                                _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                                if rpa_short_cfg is not None
                                else None
                            )
                            has_isv = bool(
                                getattr(rpa_cfg, "hoist_new_kv", False)
                                or rpa_grp_vec
                                or (rpa_short_cfg is not None)
                            )
                            if rpa_short_cfg is not None:
                                eff_pre = () if rpa_one_blk else None
                            else:
                                from sglang_tpu.attention.pallas.rpa_v3_decode_fast import _uses_ring4k_group
                                can_pre = (
                                    rpa_one_blk
                                    and (rpa_cfg.shared_group_size == 0)
                                    and (rpa_cfg.loop_kind != "shared16")
                                    and (not (pg_ful_in_hbm if is_full else pg_swa_in_hbm))
                                    and (not (rpa_cfg.loop_kind == "swabatch" and getattr(rpa_cfg, "u4_flat", False)))
                                    and (
                                        not _uses_ring4k_group(
                                            rpa_cfg, decode_query_size=1,
                                            kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                            probe=None, b_tokens=rows, max_num_seqs=kv_lens_ref.shape[0],
                                        )
                                    )
                                )
                                if not can_pre:
                                    eff_pre = None
                                elif rpa_cfg.loop_kind == "swabatch":
                                    eff_pre = pre_st_norm
                                else:
                                    eff_pre = ()

                            def _rp_in_y1(*tail_refs) -> None:
                                r_it = iter(tail_refs)
                                state_vmem_ref = next(r_it)
                                o_vmem_ref = next(r_it)
                                init_sv_vmem_ref = next(r_it) if has_isv else None
                                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :] if (world_size == 16 and not rpa_kv_pack_bd4) else rpad_q_vmem
                                _run_rpad_vmem_maybe_short(
                                    kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                    cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                    distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                                    kv_merged_vmem_ref=kv_stage_vmem, gate_vmem_ref=rpad_gate_vmem,
                                    kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                                    updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                                    state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                                    kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                                    written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                                    cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                                    k_scale=k_scale, v_scale=v_scale, cfg=rpa_cfg,
                                    one_block_per_seq=rpa_one_blk, out_norm_eps=rpa_norm_eps,
                                    kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                    interpret_mode=interpret_mode, prestarted_bkv_state=eff_pre,
                                    use_grp_vec=rpa_grp_vec, skip_kv_write=True,
                                    short_cfg=rpa_short_cfg, short_meta_smem=short_meta_smem,
                                    k_summary_hbm_ref=k_sum_ref,
                                    quest_kmm_vmem_ref=quest_refs[0], quest_sc_vmem_ref=quest_refs[1],
                                    quest_words_vmem_ref=quest_refs[2], quest_dma_sem=quest_dma_sem,
                                    quest_smem_base=rpa_q_smem_base,
                                    swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                    **_hoist_call_kw(is_full),
                                    **_pg_hbm_call_kw(
                                        eff_pg_ful_stride if is_full else eff_pg_swa_stride,
                                        pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                                    ),
                                )

                            pl.run_scoped(_rp_in_y1, *tail_shapes)

                        if _can_share_2s_y3:
                            def _rp_2s_y3(*tail_refs) -> None:
                                state_vmem_ref, o_vmem_ref, init_sv_vmem_ref = tail_refs
                                q_for_rpa = rpad_q_vmem.at[:, pl.ds(0, 8), :] if (world_size == 16 and not rpa_kv_pack_bd4) else rpad_q_vmem
                                _run_rpad_vmem_core(
                                    kv_lens_ref=kv_lens_ref,
                                    page_indices_ref=pg_swa_ref,
                                    cu_q_lens_ref=cu_q_lens_ref,
                                    cu_kv_lens_ref=cu_kv_lens_ref,
                                    distribution_ref=dist_swa_ref,
                                    q_vmem_ref=q_for_rpa,
                                    kv_merged_vmem_ref=kv_stage_vmem,
                                    gate_vmem_ref=rpad_gate_vmem,
                                    kv_cache_hbm_ref=kv_swa_bundle.at[_y3_2s_swa_lid],
                                    o_out_vmem_ref=out_gated_ref,
                                    updated_kv_cache_hbm_ref=None,
                                    bkv_vmem_ref=bkv_raw_ref,
                                    state_vmem_ref=state_vmem_ref,
                                    o_vmem_ref=o_vmem_ref,
                                    kv_write_vmem_ref=None,
                                    init_sv_vmem_ref=init_sv_vmem_ref,
                                    written_cnt_smem_ref=written_cnt_smem_ref,
                                    bkv_sems=_y3_2s_bkv_sems,
                                    cache_write_sem=None,
                                    sm_scale=rpa_sm_scale_swa,
                                    k_scale=k_scale,
                                    v_scale=v_scale,
                                    decode_query_size=1,
                                    in_kernel_pack2=True,
                                    has_gate=True,
                                    out_norm_eps=rpa_out_norm_eps_swa,
                                    kv_pack_dense2=rpa_kv_pack_dense2,
                                    interpret_mode=interpret_mode,
                                    skip_kv_write=True,
                                    kv_pack_bd4=rpa_kv_pack_bd4,
                                    sliding_window=rpa_sliding_window_swa,
                                    cfg=rpa_cfg_swa,
                                    one_block_per_seq=True,
                                    prestarted_bkv_state=pre_st_norm,
                                    use_grp_vec=True,
                                    alt_source=_y3_2s_alt,
                                    swabatch_thresh=None,
                                )

                            _t_sh_y3 = step_c_scope2_swa[3:-1] if _has_tail_ni_2s else step_c_scope2_swa[3:]
                            pl.run_scoped(_rp_2s_y3, *_t_sh_y3)
                        else:
                            lax.cond(
                                is_full_li != 0,
                                lambda _: _tail_2s_y1(is_full=True),
                                lambda _: _tail_2s_y1(is_full=False),
                                None,
                            )
                        pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()

                        @pl.when(li + 1 < k_layers)
                        def _wait_nxt_h2y():
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).wait()
                            pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).wait()

                    pl.run_scoped(_scope2_y1_outer, step_c_scope2_swa[0], step_c_scope2_swa[1], _y1_2s_bkv_sh)
                    return

                if static_is_full is not None:
                    _run_2s_scope2(is_full=static_is_full)
                else:
                    lax.cond(
                        is_full_li != 0,
                        lambda _: _run_2s_scope2(is_full=True),
                        lambda _: _run_2s_scope2(is_full=False),
                        None,
                    )
                return

            if final_norm_only_last and (not skip_post_ff):
                def _run_2s_fnorm() -> None:
                    def _scope2_fnorm(*fn_refs) -> None:
                        out_hidden_vmem = fn_refs[0]
                        _pf_w_buf = _pf_sc_vmem = _pf_w_sem = _pf_sc_sem = None
                        if fuse_lm_head_argmax and lmh_prefetch:
                            _pf_w_buf, _pf_sc_vmem, _pf_w_sem, _pf_sc_sem = fn_refs[1:5]
                            from sglang_tpu.kernels.fp8_lm_head_fused import (
                                prestart_fp8_lm_head_w_dma,
                            )

                            prestart_fp8_lm_head_w_dma(
                                lmh_w8k_hbm,
                                _pf_w_buf,
                                _pf_w_sem,
                                tn=lmh_tn,
                                vp=int(lmh_w8k_hbm.shape[1]),
                                scale_hbm_ref=lmh_scale_hbm,
                                scale_vmem_ref=_pf_sc_vmem,
                                scale_sem=_pf_sc_sem,
                            )
                        _signal_barrier(me, world_size)
                        _run_chip_sharded_post_fast_core(
                            moe_dst_vmem, w_post_outer, v["s_post"], s_buf,
                            v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                            ffn_pair_buf, mate_recv.at[pl.ds(r_pair, rows_per_rank), :],
                            mate_recv.at[pl.ds(0, r_pair), :], b2_scalar_dummy_post,
                            my_pair_bf16, recv_pair_bf16, ffn_pair_buf, b2_scalar_dummy_cols,
                            sems["w_post_sem"], sems["s_in_sem"], sems["c1a_send"], sems["c1a_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"], sems["pre_send"], sems["pre_recv"],
                            sems["ag_exp_send"], sems["ag_exp_recv"],
                            me=me, world_size=world_size, sharded_moe_in=sharded_moe_in,
                            post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                            next_in_eps=final_eps, next_in_scale_input=final_scale_input,
                            round_stream_bf16_for_norm=True, on_stream_updated_fn=None,
                            tok_d2d2_send=sems["ag_exp_d2d_send"], tok_d2d2_recv=sems["ag_exp_d2d_recv"],
                            out_next_full_ref=(out_hidden_vmem if r_pair >= 16 else None),
                            skip_barrier_wait=False, skip_stream_load=True, compact_imem=True,
                        )
                        eff_l61_s, eff_l61_r = sems["ag_log_send"], sems["ag_log_recv"]
                        if (
                            world_size == 8 and r_pair >= 32
                            and sems["ag_exp_send"] is not sems["ag_log_send"]
                            and sems["ag_exp_recv"] is not sems["ag_log_recv"]
                            and min(int(sems["ag_log_send"].shape[0]), int(sems["ag_log_recv"].shape[0])) < 5
                            and int(sems["ag_exp_send"].shape[0]) >= 2 and int(sems["ag_exp_recv"].shape[0]) >= 2
                        ):
                            eff_l61_s = _CombinedSemSeq([sems["ag_log_send"].at[0], sems["ag_log_send"].at[1], sems["ag_log_send"].at[2], sems["ag_exp_send"].at[0], sems["ag_exp_send"].at[1]])
                            eff_l61_r = _CombinedSemSeq([sems["ag_log_recv"].at[0], sems["ag_log_recv"].at[1], sems["ag_log_recv"].at[2], sems["ag_exp_recv"].at[0], sems["ag_exp_recv"].at[1]])
                        _ag_chip_sharded_half_col_xor1(
                            ffn_pair_buf if r_pair == 8 else None, out_hidden_vmem,
                            eff_l61_s, eff_l61_r, sems["c1c_send"], sems["c1c_recv"],
                            me=me, world_size=world_size, ag_3d_buf=(exp_3d_buf if r_pair == 8 else None),
                            r_pair_in=r_pair, copy_local_from_pair=(r_pair == 8), compact_imem=True,
                        )
                        if fuse_lm_head_argmax:
                            _run_fused_lmh_epilogue(
                                out_hidden_vmem,
                                lmh_w8k_hbm,
                                lmh_scale_hbm,
                                lmh_out_val_ref,
                                lmh_out_id_ref,
                                world_size=world_size,
                                local_width=lmh_local_width,
                                org_vocab_size=lmh_org_vocab_size,
                                global_vocab_size=lmh_global_vocab_size,
                                org_vocab_padded_count=lmh_org_vocab_padded_count,
                                logit_scale=lmh_logit_scale,
                                tn=lmh_tn,
                                bm_mxu=lmh_bm_mxu,
                                use_vreg_carry=lmh_use_vreg_carry,
                                vmem_shapes=lmh_vmem_shapes,
                                sem_shapes=lmh_sem_shapes,
                                prestarted_w_buf=_pf_w_buf,
                                prestarted_scale_vmem=_pf_sc_vmem,
                                prestarted_w_sem=_pf_w_sem,
                                prestarted_scale_sem=_pf_sc_sem,
                                compact_imem=lmh_compact_imem,
                            )
                        else:
                            _cp_h = pltpu.make_async_copy(out_hidden_vmem, out_hidden_ref, sems["s_out_sem"].at[0])
                            _cp_h.start()
                            _cp_h.wait()
                    _fn2_shapes = (
                        (
                            *scope2_fnorm_shapes,
                            lmh_vmem_shapes[0],
                            lmh_vmem_shapes[-1],
                            lmh_sem_shapes[0],
                            lmh_sem_shapes[-1],
                        )
                        if (fuse_lm_head_argmax and lmh_prefetch)
                        else scope2_fnorm_shapes
                    )
                    pl.run_scoped(_scope2_fnorm, *_fn2_shapes)
                lax.cond(li == k_layers - 1, lambda _: _run_2s_fnorm(), lambda _: _run_2s_post_s1(), None)
            else:
                _run_2s_post_s1()
            return

        # ---- 3-Scope path (B >= 256) ----
        def _prestart_nxt_b3_dmas() -> None:
            @pl.when(li + 1 < k_layers)
            def _prestart_nxt_b3():
                pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).start()
                pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).start()
                if (wo_buf_outer is not None) and (not interpret_mode):
                    _start_wo_prestart_dma(
                        wo_stack.at[li if l0_attn_first else (li + 1)], wo_buf_outer, msc_outer["w1_sem"],
                        own_c0=own_c0, other_c0=other_c0, half=half, is_tp2_wo=is_tp2_wo,
                    )

        def _wait_nxt_vecs_b3_dmas() -> None:
            @pl.when(li + 1 < k_layers)
            def _wait_nxt_vecs_b3():
                pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).wait()
                pltpu.make_async_copy(vecs_stack.at[li + 1].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).wait()

        def _prep_q_for_rpa_b3(rpad_q_vmem, *, roll_bd4: bool = True):
            if rpa_kv_pack_bd4:
                if roll_bd4:
                    _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)
                return rpad_q_vmem
            if world_size == 16:
                return rpad_q_vmem.at[:, pl.ds(0, 8), :]
            return rpad_q_vmem

        def _b3_rpad_tail(
            *,
            is_full: bool,
            rpad_q_vmem,
            rpad_gate_vmem,
            bkv_vmem_ref,
            state_vmem_ref,
            o_vmem_ref,
            init_sv_vmem_ref,
            pre_st,
            quest_refs,
            hoisted_dma_sync: bool = False,
            kv_stage_ref=None,
        ) -> None:
            eff_kv_stage = kv_stage_vmem if kv_stage_ref is None else kv_stage_ref
            rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
            rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
            rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
            rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
            rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
            rpa_q_smem_base = rpa_quest_smem_base_ful if is_full else rpa_quest_smem_base_swa
            rpa_sw = None if is_full else rpa_sliding_window_swa
            rpa_sm_scale = rpa_sm_scale_ful if is_full else rpa_sm_scale_swa
            rpa_norm_eps = rpa_out_norm_eps_ful if is_full else rpa_out_norm_eps_swa
            pg_ref = pg_ful_ref if is_full else pg_swa_ref
            dist_ref = dist_ful_ref if is_full else dist_swa_ref
            kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
            k_sum_ref = (
                (
                    k_summary_ful_hbm.at[full_ord]
                    if (k_summary_ful_hbm is not None and k_summary_ful_hbm.ndim == 4)
                    else k_summary_ful_hbm
                )
                if (is_full and rpa_has_quest)
                else None
            )
            bkv_sems = (
                rpad_bkv_sems_max
                if rpa_cfg.num_slots == max_slots
                else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
            )
            short_meta_smem = (
                _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                if rpa_short_cfg is not None
                else None
            )

            if not hoisted_dma_sync:
                _prestart_nxt_b3_dmas()
            q_for_rpa = _prep_q_for_rpa_b3(rpad_q_vmem, roll_bd4=(not hoisted_dma_sync))

            if _should_l0_bypass_swa(
                skip_post_ff=skip_post_ff,
                l0_bypass_swa_gears=l0_bypass_swa_gears,
                is_full=is_full,
                rpa_cfg=rpa_cfg,
                rpa_short_cfg=rpa_short_cfg,
                interpret_mode=interpret_mode,
            ):
                from sglang_tpu.attention.pallas.rpa_v3_decode_fast import _run_rpad_vmem_core

                _run_rpad_vmem_core(
                    kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                    cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                    kv_merged_vmem_ref=eff_kv_stage, gate_vmem_ref=rpad_gate_vmem,
                    kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                    updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                    state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                    kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                    written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                    cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                    k_scale=k_scale, v_scale=v_scale, decode_query_size=1,
                    in_kernel_pack2=True, has_gate=True, out_norm_eps=rpa_norm_eps,
                    kv_pack_dense2=rpa_kv_pack_dense2, interpret_mode=interpret_mode,
                    skip_kv_write=True, kv_pack_bd4=rpa_kv_pack_bd4, cfg=rpa_cfg,
                    one_block_per_seq=rpa_one_blk, prestarted_bkv_state=pre_st,
                    use_grp_vec=rpa_grp_vec, swabatch_thresh=(1 << 30,),
                    swa_compact_w_pg=swa_compact_w_pg,
                    **_hoist_call_kw(False),
                    **_pg_hbm_call_kw(
                        eff_pg_swa_stride,
                        pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                    ),
                )
            else:
                _run_rpad_vmem_maybe_short(
                    kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                    cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=dist_ref, q_vmem_ref=q_for_rpa,
                    kv_merged_vmem_ref=eff_kv_stage, gate_vmem_ref=rpad_gate_vmem,
                    kv_cache_hbm_ref=kv_hbm_ref, o_out_vmem_ref=out_gated_ref,
                    updated_kv_cache_hbm_ref=None, bkv_vmem_ref=bkv_vmem_ref,
                    state_vmem_ref=state_vmem_ref, o_vmem_ref=o_vmem_ref,
                    kv_write_vmem_ref=None, init_sv_vmem_ref=init_sv_vmem_ref,
                    written_cnt_smem_ref=written_cnt_smem_ref, bkv_sems=bkv_sems,
                    cache_write_sem=None, sm_scale=rpa_sm_scale, sliding_window=rpa_sw,
                    k_scale=k_scale, v_scale=v_scale, cfg=rpa_cfg,
                    one_block_per_seq=rpa_one_blk, out_norm_eps=rpa_norm_eps,
                    kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                    interpret_mode=interpret_mode, prestarted_bkv_state=pre_st,
                    use_grp_vec=rpa_grp_vec, skip_kv_write=True,
                    short_cfg=rpa_short_cfg, short_meta_smem=short_meta_smem,
                    k_summary_hbm_ref=k_sum_ref,
                    quest_kmm_vmem_ref=quest_refs[0], quest_sc_vmem_ref=quest_refs[1],
                    quest_words_vmem_ref=quest_refs[2], quest_dma_sem=quest_dma_sem,
                    quest_smem_base=rpa_q_smem_base,
                    swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                    **_hoist_call_kw(is_full),
                    **_pg_hbm_call_kw(
                        eff_pg_ful_stride if is_full else eff_pg_swa_stride,
                        pg_hbm_buf, pg_hbm_meta, pg_hbm_sem,
                    ),
                )
            if not hoisted_dma_sync:
                pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()
                _wait_nxt_vecs_b3_dmas()

        def _run_b3_split_rpad_only(*, is_full: bool, hoisted_dma_sync: bool = False, kv_stage_ref=None) -> None:
            rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
            rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
            rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
            rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
            rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
            rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
            rpa_sw = None if is_full else rpa_sliding_window_swa
            pg_ref = pg_ful_ref if is_full else pg_swa_ref
            dist_ref = dist_ful_ref if is_full else dist_swa_ref
            kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
            s2_shapes = step_c_scope2_ful if is_full else step_c_scope2_swa
            bkv_sems = (
                rpad_bkv_sems_max
                if rpa_cfg.num_slots == max_slots
                else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
            )
            short_meta_smem = (
                _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                if rpa_short_cfg is not None
                else None
            )
            has_isv = bool(
                getattr(rpa_cfg, "hoist_new_kv", False)
                or rpa_grp_vec
                or (rpa_short_cfg is not None)
            )

            def _b3_rpad_only(*r_refs) -> None:
                r_it = iter(r_refs)
                bkv_vmem_ref = next(r_it)
                state_vmem_ref = next(r_it)
                o_vmem_ref = next(r_it)
                init_sv_vmem_ref = next(r_it) if has_isv else None
                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                pre_st = _prepare_rpad_dmas_maybe_short(
                    kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                    cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                    distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                    bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                    sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                    kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                    interpret_mode=interpret_mode, b_tokens=rows,
                    init_sv_vmem_ref=init_sv_vmem_ref, use_grp_vec=rpa_grp_vec,
                    short_cfg=rpa_short_cfg, short_cap_tokens=rpa_short_cap,
                    short_meta_smem=short_meta_smem, skip_kv_write=True,
                    swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                    **_hoist_call_kw(is_full, for_prepare=True),
                )
                _b3_rpad_tail(
                    is_full=is_full,
                    rpad_q_vmem=rpad_q_outer,
                    rpad_gate_vmem=rpad_gate_outer,
                    bkv_vmem_ref=bkv_vmem_ref,
                    state_vmem_ref=state_vmem_ref,
                    o_vmem_ref=o_vmem_ref,
                    init_sv_vmem_ref=init_sv_vmem_ref,
                    pre_st=pre_st,
                    quest_refs=quest_refs,
                    hoisted_dma_sync=hoisted_dma_sync,
                    kv_stage_ref=kv_stage_ref,
                )

            pl.run_scoped(_b3_rpad_only, *s2_shapes[2:])

        def _exec_b3_body(w_pre_cur, w1_cur=None) -> None:
            moe_outer_cur = (
                moe_outer_refs[:scoped_b3_w1_outer_idx]
                + [w1_cur]
                + moe_outer_refs[scoped_b3_w1_outer_idx + 1 :]
                if scoped_b3_w1_active
                else moe_outer_refs
            )
            w_post_cur = (
                _alias_w_post_buf(w1_cur, w_mode=msc_outer["w_mode"])
                if scoped_b3_w1_active
                else w_post_outer
            )
            hoist_wpre_cur = bool(step_b3_hoist_w_pre and (w_pre_cur is not None))
            hoist_wgate_cur = bool(step_b3_hoist_w_gate and (w_pre_cur is not None))
            if hoist_wpre_cur:
                w_qkv_cur = (
                    w_pre_cur
                    if qkv_cols == w_pre_cur.shape[1]
                    else w_pre_cur.at[:, pl.ds(0, qkv_cols)]
                )
                w_gate_cur = (
                    w_pre_cur.at[:, pl.ds(qkv_cols, gate_cols)]
                    if hoist_wgate_cur
                    else None
                )
            else:
                w_qkv_cur = w_qkv_outer
                w_gate_cur = w_gate_outer

            plan_holder_b3 = []

            def _run_b3_s12(*s12_refs) -> tuple:
                o_it_s12 = iter(moe_outer_cur)
                s12_it = iter(s12_refs)
                stitched_s12 = [
                    next(o_it_s12) if t == 0 else (next(s12_it) if t == 1 else None)
                    for t in step_b3_moe_scope_tier
                ]
                msc_s12 = _unpack_muse_sparse_scratch(
                    iter(stitched_s12), ep=world_size, scale_block=scale_block,
                    num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg,
                )

                def _run_b3_scope1(*s1_refs) -> tuple:
                    s1_it = iter(s1_refs)
                    w_pre_core_buf = (
                        (
                            w_pre_cur
                            if w_pre_cur.shape[1] == pre_pair_cols
                            else w_pre_cur.at[:, pl.ds(0, pre_pair_cols)]
                        )
                        if step_b3_hoist_w_pre
                        else next(s1_it)
                    )
                    w_router_buf = next(s1_it)
                    if (outer_b1_nobar or alias_b3_s1_in_w1) and is_tp2_wo:
                        # Under TP2_WO: on TP=16 (o_in=512, 2*rows<=1024), wo_buf_outer uses w1_buf[0]
                        # only, leaving outer w1_buf[1] (8 MiB) dead until _dag_b3(); on TP=8 (o_in=1024),
                        # wo_buf_outer uses both w1_buf[0..1], so B>=512 aliases strictly local Scope-1
                        # buffers inside dead s12 w2_buf ((512, 4096) u32 -> (1024, 4096) bf16).
                        if (
                            (outer_b1_tp8_send is not None or alias_b1_tp8_in_w2)
                            and msc_s12["w2_buf"].shape == (512, 4096)
                            and (not interpret_mode)
                            and (rows >= 512)
                            and (2 * r_pair <= 1024)
                        ):
                            w2_bf = msc_s12["w2_buf"].bitcast(jnp.bfloat16)
                            own_half = w2_bf.at[pl.ds(0, 2 * r_pair), :]
                        else:
                            own_half = next(s1_it)
                        if alias_b1_tp8_in_w2:
                            w2_bf = msc_s12["w2_buf"].bitcast(jnp.bfloat16)
                            send_half = w2_bf.at[pl.ds(4 * r_pair, rows), pl.ds(0, o_in)]
                            mate_recv_b1 = w2_bf.at[pl.ds(4 * r_pair, rows), pl.ds(o_in, o_in)]
                        elif outer_b1_tp8_send is not None:
                            send_half = outer_b1_tp8_send
                            mate_recv_b1 = outer_b1_tp8_mate
                        else:
                            w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                            send_half = w1_bf.at[pl.ds(0, rows), :]
                            mate_recv_b1 = w1_bf.at[pl.ds(rows, rows), :]
                        rs1_a_s1 = rs1_b_s1 = rs2_a_s1 = own_half
                    elif outer_b1_nobar_b128 and (not is_tp2_wo):
                        # Wave-133: keep local own_half/send_half as plain Scope-1 buffers (0 alias
                        # serialization) and place remote-copy targets (mate_recv, rs1/rs2) inside
                        # dead outer w1_buf[1][256:504] to skip the per-layer B1 barrier on TP=16 B=128.
                        w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                        own_half = next(s1_it)
                        send_half = next(s1_it)
                        mate_recv_b1 = w1_bf.at[pl.ds(2 * rows, rows), :]
                        rs1_a_s1 = w1_bf.at[pl.ds(3 * rows, 4 * r_pair), :]
                        rs1_b_s1 = w1_bf.at[pl.ds(3 * rows + 4 * r_pair, 2 * r_pair), :]
                        rs2_a_s1 = w1_bf.at[pl.ds(3 * rows + 6 * r_pair, r_pair), :]
                    elif alias_b3_s1_in_w1:
                        w1_bf = msc_s12["w1_buf"].at[1].bitcast(jnp.bfloat16)
                        own_half = w1_bf.at[pl.ds(0, rows), :]
                        send_half = w1_bf.at[pl.ds(rows, rows), :]
                        mate_recv_b1 = next(s1_it)
                        if use_xy:
                            rs1_a_s1 = w1_bf.at[pl.ds(2 * rows, 2 * r_pair), pl.ds(0, half // 2)]
                            rs1_b_s1 = w1_bf.at[pl.ds(2 * rows, 2 * r_pair), pl.ds(half // 2, half // 2)]
                            rs2_a_s1 = next(s1_it)
                        elif 2 * rows + 6 * r_pair <= 1024:
                            rs1_a_s1 = w1_bf.at[pl.ds(2 * rows, 4 * r_pair), :]
                            rs1_b_s1 = w1_bf.at[pl.ds(2 * rows + 4 * r_pair, 2 * r_pair), :]
                            rs2_a_s1 = next(s1_it)
                        else:
                            rs1_a_s1 = next(s1_it)
                            rs1_b_s1 = next(s1_it)
                            rs2_a_s1 = next(s1_it)
                    elif alias_b3_s1_tp16_b128:
                        _ni_s1 = next(s1_it)
                        send_half = _ni_s1.at[:, pl.ds(0, half)]
                        own_half = _ni_s1.at[:, pl.ds(half, half)]
                        mate_recv_b1 = next(s1_it)
                        rs1_a_s1 = next(s1_it)
                        rs1_b_s1 = next(s1_it)
                        rs2_a_s1 = next(s1_it)
                    else:
                        own_half = next(s1_it)
                        send_half = next(s1_it)
                        mate_recv_b1 = next(s1_it)
                        rs1_a_s1 = next(s1_it)
                        rs1_b_s1 = next(s1_it)
                        rs2_a_s1 = next(s1_it)
                    if outer_b1_nobar_b128 and (not is_tp2_wo):
                        rs2_b_recv = (
                            msc_s12["w1_buf"]
                            .at[1]
                            .bitcast(jnp.bfloat16)
                            .at[pl.ds(3 * rows + 7 * r_pair, 8), pl.ds(0, 128)]
                        )
                    elif alias_b3_rs2_b_unused and is_tp2_wo and (not interpret_mode):
                        rs2_b_recv = own_half.at[pl.ds(0, r_pair), pl.ds(0, half // 2)]
                    else:
                        rs2_b_recv = next(s1_it)
                    if (
                        alias_b3_my_p_in_w1
                        and msc_s12["w2_buf"].shape == (512, 4096)
                        and (not interpret_mode)
                        and (4 * r_pair <= 1024)
                    ):
                        my_p = (
                            msc_s12["w2_buf"]
                            .bitcast(jnp.bfloat16)
                            .at[pl.ds(3 * r_pair, r_pair), :]
                        )
                    else:
                        my_p = next(s1_it)
                    rec_p = next(s1_it)
                    ffnp = next(s1_it)
                    exp3 = next(s1_it)
                    logits_vmem = next(s1_it)
                    sq_pa = next(s1_it)
                    rtrp = next(s1_it)
                    if (
                        alias_b3_pre_my_in_w1
                        and msc_s12["w2_buf"].shape == (512, 4096)
                        and (not interpret_mode)
                        and (3 * r_pair <= 1024)
                    ):
                        pre_my = (
                            msc_s12["w2_buf"]
                            .bitcast(jnp.bfloat16)
                            .at[pl.ds(2 * r_pair, r_pair), pl.ds(0, pre_pair_cols)]
                        )
                    else:
                        pre_my = next(s1_it)
                    pre_mate = next(s1_it)
                    sq_pre = sq_pa if (not interpret_mode and r_pair != 8) else next(s1_it)
                    wo_buf = (
                        next(s1_it)
                        if interpret_mode
                        else (
                            wo_buf_outer
                            if wo_buf_outer is not None
                            else _alias_wo_from_w1_outer(
                                w1_cur, o_in=o_in, half=half, is_tp2_wo=is_tp2_wo
                            )
                        )
                    )

                    def _dag_b3() -> None:
                        plan_holder_b3.append(
                            plan_and_prime_muse_sparse_from_vmem(
                                me, logits_vmem, bias_vmem, v["post_exp_norm"],
                                lay["w1_u32"], lay["s1_ref"], lay["w2_u32"], lay["s2_ref"],
                                d_scratch=msc_s12["d_scratch"], r_scratch=msc_s12["r_scratch"],
                                w1_buf=msc_s12["w1_buf"], s1_buf=msc_s12["s1_buf"],
                                w2_buf=msc_s12["w2_buf"], s2_buf=msc_s12["s2_buf"],
                                w1_sem=msc_s12["w1_sem"], w2_sem=msc_s12["w2_sem"], misc_sem=msc_s12["misc_sem"],
                                gain_f32_buf=msc_s12["gain_f32_buf"],
                                accum_3d=None, io_3d_buf=None, accum_2d=None,
                                rep_w1_u32=lay["rep_w1_u32"], rep_s1_ref=lay["rep_s1_ref"],
                                rep_w2_u32=lay["rep_w2_u32"], rep_s2_ref=lay["rep_s2_ref"],
                                replica_meta_ref=lay["rep_meta_ref"],
                                owner_load_smem=msc_s12["owner_load_smem"],
                                moved_flag_smem=msc_s12["moved_flag_smem"],
                                local_suppress_smem=msc_s12["local_suppress_smem"],
                                holder_slot_expert_smem=msc_s12["holder_slot_expert_smem"],
                                holder_cand_smem=msc_s12["holder_cand_smem"],
                                spec_slot_ref=lay["spec_slot_ref"],
                                free_params_ref=lay["free_params_ref"],
                                ep=world_size, batch_size=rows, scale_block=scale_block,
                                num_replicas=num_replicas, replica_cost_mode=replica_cost_mode,
                                cfg=cfg, zero_and_pack=False,
                            )
                        )

                    if outer_b1_nobar and (world_size == 8):
                        # TP=8 B2(li-1) in_ag uses _CombinedSemSeq([ag_log[0..2], ag_exp[0..1]]);
                        # use quiescent rs1_send/recv (shape (3,)) for B1 a2a_ops & Stage-4 log_ag.
                        b1_ag_exp_send, b1_ag_exp_recv = sems["ag_exp_send"], sems["ag_exp_recv"]
                        b1_ag_log_send, b1_ag_log_recv = sems["rs1_send"], sems["rs1_recv"]
                    elif outer_b1_nobar:
                        b1_ag_exp_send, b1_ag_exp_recv = sems["ag_log_send"], sems["ag_log_recv"]
                        b1_ag_log_send, b1_ag_log_recv = sems["ag_exp_send"], sems["ag_exp_recv"]
                    else:
                        b1_ag_exp_send, b1_ag_exp_recv = sems["ag_exp_send"], sems["ag_exp_recv"]
                        b1_ag_log_send, b1_ag_log_recv = sems["ag_log_send"], sems["ag_log_recv"]

                    b1_core_fn(
                        stream_chip_hbm, out_gated_ref, lay["wo_hbm"], v["wo_scale"],
                        v["pa_alpha"], v["pa_beta"], v["pre_ff_gain"],
                        lay["w_pre_hbm"], v["w_pre_scale"], lay["w_rtr_hbm"], v["pre_exp_gain"],
                        out_stream_chip_hbm, logits_vmem, None,
                        wo_buf, w_pre_core_buf, w_router_buf, s_buf,
                        send_half, mate_recv_b1, own_half,
                        rs1_a_s1, rs1_b_s1, rs2_a_s1, rs2_b_recv,
                        my_p, rec_p, sq_pa, ffnp, rtrp, pre_my, pre_mate, sq_pre, exp3,
                        msc_s12["w1_sem"], sems["w_pre_sem"], sems["w_router_sem"],
                        sems["s_in_sem"], sems["s_out_sem"],
                        sems["c1a_send"], sems["c1a_recv"],
                        sems["rs1_send"], sems["rs1_recv"],
                        sems["rs2_send"], sems["rs2_recv"],
                        sems["rs3_send"], sems["rs3_recv"],
                        sems["c1c_send"], sems["c1c_recv"],
                        sems["pre_send"], sems["pre_recv"],
                        b1_ag_exp_send, b1_ag_exp_recv,
                        sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                        b1_ag_log_send, b1_ag_log_recv,
                        world_size=world_size, pa_eps=pa_eps, pre_ff_eps=pre_ff_eps,
                        pre_ff_scale_input=pre_ff_scale_input, router_multiplier=router_multiplier,
                        pre_exp_eps=pre_exp_eps, pre_exp_scale_input=pre_exp_scale_input,
                        skip_barrier_signal=(
                            (outer_b1_nobar_b128 and (not scoped_b3_w1_active))
                            or (
                                outer_b1_nobar
                                and (not alias_b1_tp8_in_w2)
                                and (not (scoped_b3_w1_active and (not outer_b1_nobar_tp8)))
                            )
                        ),
                        skip_barrier_wait=(
                            (outer_b1_nobar_b128 and (not scoped_b3_w1_active))
                            or (
                                outer_b1_nobar
                                and (not alias_b1_tp8_in_w2)
                                and (not (scoped_b3_w1_active and (not outer_b1_nobar_tp8)))
                            )
                        ),
                        skip_stream_load=True, skip_stream_store=True,
                        early_router_and_log_ag=True,
                        during_ag_exp_ici_fn=_dag_b3,
                        during_ag_exp_d2d2_fn=lambda: pack_active_tokens_smem(
                            rows, msc_s12["r_scratch"], has_replicas=(num_replicas > 0), fast_gs=cfg.fast_gs,
                        ),
                        out_expert_3d_ref=msc_s12["x_3d_buf"],
                        prestarted_wo_dma=((not interpret_mode) and (wo_buf_outer is not None)),
                        **(
                            {"pre_exp_fp4_act_scale": pre_exp_fp4_act_scale}
                            if pre_exp_fp4_act_scale is not None
                            else (
                                {"pre_exp_fp8_act_scale": pre_exp_fp8_act_scale}
                                if pre_exp_fp8_act_scale is not None
                                else {}
                            )
                        ),
                        **({"tp2_wo_fp8_a2a": True} if tp2_wo_fp8_a2a else {}),
                        **b1_compact_kw,
                    )
                    p_b3 = plan_holder_b3[0]
                    return (
                        p_b3.num_exec,
                        jnp.int32(0) if p_b3.spec_slot is None else p_b3.spec_slot,
                        p_b3.spec_enabled,
                    )

                b3_ne, b3_slot, b3_se = pl.run_scoped(_run_b3_scope1, *step_b3_scope1_shapes)

                def _on_ed_b3() -> None:
                    pltpu.make_async_copy(lay["w_post_hbm"], w_post_cur, sems["w_post_sem"].at[0]).start()
                    if step_b3_hoist_w_pre or step_b3_hoist_w_gate:
                        if final_norm_only_last:
                            @pl.when(li + 1 < k_layers)
                            def _pre_b2w_b3():
                                if step_b3_hoist_w_pre:
                                    pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_cur, sems["w_qkv_sem"].at[0]).start()
                                if step_b3_hoist_w_gate:
                                    pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_cur, sems["w_gate_sem"].at[0]).start()
                        else:
                            if step_b3_hoist_w_pre:
                                pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_cur, sems["w_qkv_sem"].at[0]).start()
                            if step_b3_hoist_w_gate:
                                pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_cur, sems["w_gate_sem"].at[0]).start()
                    _wait_barrier(world_size)

                def _run_b3_scope2(*s2_refs) -> None:
                    import dataclasses

                    o_it_s2 = iter(moe_outer_cur)
                    s12_it_s2 = iter(s12_refs)
                    s2_it = iter(s2_refs)
                    stitched_s2 = [
                        next(o_it_s2) if t == 0 else (next(s12_it_s2) if t == 1 else next(s2_it))
                        for t in step_b3_moe_scope_tier
                    ]
                    msc_s2 = _unpack_muse_sparse_scratch(
                        iter(stitched_s2), ep=world_size, scale_block=scale_block,
                        num_replicas=num_replicas, return_sharded=sharded_moe_in, cfg=cfg,
                    )
                    p_tmpl = plan_holder_b3[0]
                    plan_s2 = dataclasses.replace(
                        p_tmpl,
                        num_exec=b3_ne,
                        spec_slot=None if p_tmpl.spec_slot is None else b3_slot,
                        spec_enabled=b3_se,
                    )
                    _signal_barrier(me, world_size)
                    _zero_muse_sparse_buffers_only(
                        plan_s2, accum_3d=msc_s2["accum_3d"], io_3d_buf=msc_s2["io_3d_buf"],
                        accum_2d=msc_s2["accum_2d"], batch_size=rows, cfg=cfg,
                    )
                    run_muse_sparse_experts_and_rs_from_vmem(
                        me, None, plan_s2,
                        d_scratch=msc_s2["d_scratch"], r_scratch=msc_s2["r_scratch"],
                        w1_buf=msc_s2["w1_buf"], s1_buf=msc_s2["s1_buf"],
                        w2_buf=msc_s2["w2_buf"], s2_buf=msc_s2["s2_buf"],
                        w1_acc_buf=msc_s2["w1_acc_buf"], x_3d_buf=msc_s2["x_3d_buf"],
                        io_3d_buf=msc_s2["io_3d_buf"], lhs_2d_buf=msc_s2["lhs_2d_buf"],
                        act_2d_buf=msc_s2["act_2d_buf"], y_stage_buf=msc_s2["y_stage_buf"],
                        lhs_fp8_buf=msc_s2["lhs_fp8_buf"], lhs_sc_buf=msc_s2["lhs_sc_buf"],
                        masked_x_buf=msc_s2["masked_x_buf"], bd_sc_buf=msc_s2["bd_sc_buf"],
                        gain_f32_buf=msc_s2["gain_f32_buf"], accum_3d=msc_s2["accum_3d"],
                        accum_2d=msc_s2["accum_2d"], fan_3d_buf=msc_s2["fan_3d_buf"],
                        rs_send_bf16=msc_s2["rs_send_bf16"], rs_pair_recv=msc_s2["rs_pair_recv"],
                        rs_chip_send=msc_s2["rs_chip_send"], rs_chip_recv=msc_s2["rs_chip_recv"],
                        rs_pair_ssem=msc_s2["rs_pair_ssem"], rs_pair_rsem=msc_s2["rs_pair_rsem"],
                        rs_chip_ssem=msc_s2["rs_chip_ssem"], rs_chip_rsem=msc_s2["rs_chip_rsem"],
                        rs_recv_3d=msc_s2["rs_recv_3d"], rs_send_sem=msc_s2["rs_send_sem"],
                        rs_recv_sem=msc_s2["rs_recv_sem"], owner_3d=msc_s2["owner_3d"],
                        fan_send_sem=msc_s2["fan_send_sem"], fan_recv_sem=msc_s2["fan_recv_sem"],
                        fan_s2_send_sem=msc_s2["fan_s2_send_sem"], fan_s2_recv_sem=msc_s2["fan_s2_recv_sem"],
                        barrier_sem=None, output_ref=moe_sh_vmem, ep=world_size, batch_size=rows,
                        scale_block=scale_block, return_sharded=sharded_moe_in,
                        ep_axis_name=ep_axis_name, cfg=cfg, x_is_3d=True,
                        wait_entry_barrier=False, write_output_ref=True,
                        on_experts_done_fn=_on_ed_b3,
                        **(
                            {
                                "x_3d_fp4_scale": pre_exp_fp4_act_scale,
                                "x_3d_fp4_gain_ref": v["pre_exp_gain"],
                            }
                            if pre_exp_fp4_act_scale is not None
                            else (
                                {"x_3d_fp8_scale": pre_exp_fp8_act_scale}
                                if pre_exp_fp8_act_scale is not None
                                else {}
                            )
                        ),
                    )

                pl.run_scoped(_run_b3_scope2, *step_b3_scope2_shapes)

            if not skip_post_ff:
                pl.run_scoped(_run_b3_s12, *step_b3_s12_shapes)

            def _run_b3_post_s12() -> None:
                if alloc_eff_cs:
                    eff_cs_vmem[...] = jnp.where(has_rope_li != 0, cos_sin_ref[...], no_rope_cs)

                def _unpack_b3_s3_refs(b2_r):
                    b2_it = iter(b2_r)
                    if skip_post_ff:
                        next_in_b2 = next(b2_it)
                        qkv_b2 = next(b2_it)
                        ffn_p_b2 = next(b2_it)
                        w_qkv_b2 = w_qkv_cur if hoist_wpre_cur else next(b2_it)
                        w_gate_b2 = w_gate_cur if hoist_wgate_cur else next(b2_it)
                        moe_full_b2 = next_in_b2.at[:, pl.ds(0, half)]
                        mate_tok_b2 = next_in_b2
                        my_p_b2 = ffn_p_b2.at[:, pl.ds(0, half)]
                        rec_p_b2 = ffn_p_b2.at[:, pl.ds(half, half)]
                        return (
                            next_in_b2, qkv_b2, moe_full_b2, mate_tok_b2,
                            my_p_b2, rec_p_b2, ffn_p_b2, w_qkv_b2, w_gate_b2,
                        )
                    if outer_b2_nobar:
                        next_in_b2 = outer_b2_next_in
                        qkv_b2 = next(b2_it)
                        moe_full_b2 = None if alias_b3_s3_moe_in_ffn else next(b2_it)
                        mate_tok_b2 = outer_b2_mate_tok
                        my_p_b2 = next(b2_it)
                        rec_p_b2 = outer_b2_recv_pair
                        ffn_p_b2 = next(b2_it)
                        if alias_b3_s3_moe_in_ffn:
                            moe_full_b2 = ffn_p_b2.at[:, pl.ds(0, half)]
                    elif alias_b3_s3_moe_in_ffn:
                        next_in_b2 = next(b2_it)
                        qkv_b2 = next(b2_it)
                        my_p_b2 = next(b2_it)
                        rec_p_b2 = next(b2_it)
                        ffn_p_b2 = next(b2_it)
                        moe_full_b2 = ffn_p_b2.at[:, pl.ds(0, half)]
                        mate_tok_b2 = ffn_p_b2.at[:, pl.ds(half, half)]
                    else:
                        next_in_b2 = next(b2_it)
                        qkv_b2 = next(b2_it)
                        moe_full_b2 = next(b2_it)
                        mate_tok_b2 = next(b2_it)
                        my_p_b2 = next(b2_it)
                        rec_p_b2 = next(b2_it)
                        ffn_p_b2 = next(b2_it)
                    w_qkv_b2 = w_qkv_cur if hoist_wpre_cur else next(b2_it)
                    w_gate_b2 = w_gate_cur if hoist_wgate_cur else next(b2_it)
                    return (
                        next_in_b2, qkv_b2, moe_full_b2, mate_tok_b2,
                        my_p_b2, rec_p_b2, ffn_p_b2, w_qkv_b2, w_gate_b2,
                    )

                def _is_tp8_after_qkv(rpa_sc) -> bool:
                    return (
                        world_size == 8
                        and r_pair >= 32
                        and (
                            (rpa_sc is not None)
                            or (
                                rows <= 256
                                and rpa_kv_pack_dense2
                                and not (step_b3_hoist_w_pre and step_b3_hoist_w_gate)
                            )
                        )
                    )

                use_bkv_ici_swa = (world_size != 16 or rpa_cfg_swa.num_slots <= 4) and (
                    not _is_tp8_after_qkv(rpa_short_cfg_swa)
                )
                use_bkv_ici_ful = (world_size != 16 or rpa_cfg_ful.num_slots <= 4) and (
                    not _is_tp8_after_qkv(rpa_short_cfg_ful)
                )
                bkv_swa_sh = step_c_scope2_swa[2]
                bkv_ful_sh = step_c_scope2_ful[2]
                bkv_same_sh = bkv_swa_sh == bkv_ful_sh
                bkv_alias_ok = bkv_same_sh or (
                    len(bkv_swa_sh.shape) == 6
                    and len(bkv_ful_sh.shape) == 6
                    and bkv_swa_sh.shape[2:] == bkv_ful_sh.shape[2:]
                    and bkv_swa_sh.dtype == bkv_ful_sh.dtype
                )
                can_hoist_b2_y1 = (
                    (not split_b2_rpad_swa)
                    and (not split_b2_rpad_ful)
                    and (not split_b2_rpad_any)
                    and (step_c_scope2_swa[:2] == step_c_scope2_ful[:2])
                    and bkv_alias_ok
                    and (use_bkv_ici_swa == use_bkv_ici_ful)
                    and (need_dyn_cs or (has_rope_swa == has_rope_ful))
                    and (static_is_full is None)
                )
                if can_hoist_b2_y1:
                    _bkv_swa_sp = int(bkv_swa_sh.shape[1]) if len(bkv_swa_sh.shape) >= 2 else 0
                    can_share_swabatch_y3 = _can_share_swabatch_y3_cfg(
                        rpa_cfg_swa=rpa_cfg_swa,
                        rpa_cfg_ful=rpa_cfg_ful,
                        rpa_grp_vec_swa=rpa_grp_vec_swa,
                        rpa_grp_vec_ful=rpa_grp_vec_ful,
                        rpa_one_blk_swa=rpa_one_blk_swa,
                        rpa_one_blk_ful=rpa_one_blk_ful,
                        rpa_short_cfg_swa=rpa_short_cfg_swa,
                        rpa_short_cfg_ful=rpa_short_cfg_ful,
                        rpa_has_quest_swa=rpa_has_quest_swa,
                        rpa_has_quest_ful=rpa_has_quest_ful,
                        rpa_sliding_window_swa=rpa_sliding_window_swa,
                        step_c_scope2_swa=step_c_scope2_swa,
                        step_c_scope2_ful=step_c_scope2_ful,
                        rpa_sm_scale_swa=rpa_sm_scale_swa,
                        rpa_sm_scale_ful=rpa_sm_scale_ful,
                        rpa_out_norm_eps_swa=rpa_out_norm_eps_swa,
                        rpa_out_norm_eps_ful=rpa_out_norm_eps_ful,
                        kv_swa_phys_rows=int(kv_swa_bundle.shape[2]),
                        kv_ful_phys_rows=int(kv_ful_bundle.shape[2]),
                        pg_ful_in_hbm=pg_ful_in_hbm,
                        pg_swa_in_hbm=pg_swa_in_hbm,
                        use_swa_compact=use_swa_compact,
                        bkv_swa_sp=_bkv_swa_sp,
                    )
                    if can_share_swabatch_y3:
                        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                            _run_rpad_vmem_core,
                            prepare_and_start_rpad_dmas,
                        )

                        _swa_kv_lid = jnp.where(is_full_li == 0, kv_lid, jnp.int32(0))
                        _ful_kv_lid = jnp.where(is_full_li != 0, kv_lid, jnp.int32(0))
                        _y3_alt_source = (
                            is_full_li != 0,
                            kv_ful_bundle.at[_ful_kv_lid],
                            pg_ful_ref,
                            dist_ful_ref,
                        )
                        _y3_sw_thresh = None
                        _y3_bkv_sems = (
                            rpad_bkv_sems_max
                            if rpa_cfg_swa.num_slots == max_slots
                            else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg_swa.num_slots)]
                        )
                        y1_bkv_alloc_sh = bkv_swa_sh
                    else:
                        max_bkv_sp = max(
                            int(bkv_swa_sh.shape[0]) * int(bkv_swa_sh.shape[1]),
                            int(bkv_ful_sh.shape[0]) * int(bkv_ful_sh.shape[1]),
                        )
                        y1_bkv_alloc_sh = (
                            bkv_swa_sh
                            if bkv_same_sh
                            else pltpu.VMEM((max_bkv_sp, *bkv_swa_sh.shape[2:]), bkv_swa_sh.dtype)
                        )

                        def _view_bkv_y1(bkv_raw_ref, *, is_full: bool):
                            if bkv_same_sh:
                                return bkv_raw_ref
                            tgt_sh = bkv_ful_sh.shape if is_full else bkv_swa_sh.shape
                            n_sp = int(tgt_sh[0]) * int(tgt_sh[1])
                            sl = bkv_raw_ref if n_sp == max_bkv_sp else bkv_raw_ref.at[pl.ds(0, n_sp)]
                            return sl.reshape(tgt_sh)

                        def _start_bkv_norm(*, is_full: bool, bkv_raw_ref):
                            bkv_vmem_ref = _view_bkv_y1(bkv_raw_ref, is_full=is_full)
                            rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                            rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                            rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                            rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                            rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
                            rpa_sw = None if is_full else rpa_sliding_window_swa
                            pg_ref = pg_ful_ref if is_full else pg_swa_ref
                            dist_ref = dist_ful_ref if is_full else dist_swa_ref
                            kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                            bkv_sems = (
                                rpad_bkv_sems_max
                                if rpa_cfg.num_slots == max_slots
                                else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                            )
                            short_meta_smem = (
                                _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                                if rpa_short_cfg is not None
                                else None
                            )
                            has_isv = bool(
                                getattr(rpa_cfg, "hoist_new_kv", False)
                                or rpa_grp_vec
                                or (rpa_short_cfg is not None)
                            )
                            raw = _prepare_rpad_dmas_maybe_short(
                                kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                                sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                interpret_mode=interpret_mode, b_tokens=rows,
                                init_sv_vmem_ref=(bkv_vmem_ref if has_isv else None),
                                use_grp_vec=rpa_grp_vec, short_cfg=rpa_short_cfg,
                                short_cap_tokens=rpa_short_cap, short_meta_smem=short_meta_smem,
                                skip_kv_write=True,
                                swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                **_hoist_call_kw(is_full, for_prepare=True),
                            )
                            if raw is None or len(raw) == 0:
                                return (jnp.int32(0), jnp.int32(0), jnp.bool_(False))
                            return (raw[0].astype(jnp.int32), raw[1].astype(jnp.int32), raw[2].astype(jnp.bool_))

                    def _b3_s3_y1(*sh_refs) -> None:
                        rpad_q_vmem, rpad_gate_vmem, bkv_raw_ref = sh_refs[:3]
                        eff_kv_stage = sh_refs[3] if scope_b3_kv_stage else kv_stage_vmem
                        b_has_rope = has_rope_any if need_dyn_cs else has_rope_swa
                        b_cs_ref = (eff_cs_vmem if alloc_eff_cs else cos_sin_ref) if b_has_rope else None

                        def _b2_y1_exec(*b2_r):
                            (
                                next_in_b2, qkv_b2, moe_full_b2, mate_tok_b2,
                                my_p_b2, rec_p_b2, ffn_p_b2, w_qkv_b2, w_gate_b2,
                            ) = _unpack_b3_s3_refs(b2_r)
                            pre_h = []

                            def _start_bkv_y1() -> None:
                                if can_share_swabatch_y3:
                                    pre_h.append(
                                        prepare_and_start_rpad_dmas(
                                            kv_lens_ref=kv_lens_ref,
                                            page_indices_ref=pg_swa_ref,
                                            cu_q_lens_ref=cu_q_lens_ref,
                                            cu_kv_lens_ref=cu_kv_lens_ref,
                                            distribution_ref=dist_swa_ref,
                                            kv_cache_hbm_ref=kv_swa_bundle.at[_swa_kv_lid],
                                            bkv_vmem_ref=bkv_raw_ref,
                                            bkv_sems=_y3_bkv_sems,
                                            sliding_window=rpa_sliding_window_swa,
                                            cfg=rpa_cfg_swa,
                                            one_block_per_seq=True,
                                            decode_query_size=1,
                                            kv_pack_dense2=rpa_kv_pack_dense2,
                                            interpret_mode=interpret_mode,
                                            b_tokens=rows,
                                            init_sv_vmem_ref=bkv_raw_ref,
                                            use_grp_vec=True,
                                            kv_pack_bd4=rpa_kv_pack_bd4,
                                            alt_source=_y3_alt_source,
                                            swabatch_thresh=_y3_sw_thresh,
                                        )
                                    )
                                else:
                                    pre_h.append(
                                        lax.cond(
                                            is_full_li != 0,
                                            lambda _: _start_bkv_norm(is_full=True, bkv_raw_ref=bkv_raw_ref),
                                            lambda _: _start_bkv_norm(is_full=False, bkv_raw_ref=bkv_raw_ref),
                                            None,
                                        )
                                    )

                            b2_core_fn(
                                stream_chip_hbm, moe_dst_vmem, lay["w_post_hbm"], v["s_post"],
                                v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                                lay["w_qkv_hbm"], v["next_s_qkv"], lay["w_gate_hbm"], v["next_s_gate"],
                                b_cs_ref, out_stream_chip_hbm, rpad_q_vmem, eff_kv_stage, rpad_gate_vmem,
                                w_post_cur, w_qkv_b2, w_gate_b2, s_buf, ffn_p_b2, next_in_b2,
                                qkv_b2, mate_tok_b2.at[pl.ds(0, rows_per_rank), :], moe_full_b2,
                                b2_scalar_dummy_post, my_p_b2, rec_p_b2, ffn_p_b2, b2_scalar_dummy_cols, None,
                                sems["w_post_sem"], sems["w_qkv_sem"], sems["w_gate_sem"],
                                sems["s_in_sem"], sems["s_out_sem"], sems["c1a_send"], sems["c1a_recv"],
                                sems["ag_log_send"], sems["ag_log_recv"],
                                sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                                sems["pre_send"], sems["pre_recv"],
                                sems["ag_exp_send"], sems["ag_exp_recv"],
                                sems["ag_log_send"], sems["ag_log_recv"],
                                sems["c1c_send"], sems["c1c_recv"],
                                world_size=world_size, sharded_moe_in=sharded_moe_in,
                                post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                                next_in_eps=next_in_eps, next_in_scale_input=next_in_scale_input,
                                fuse_qkv_epi=True, skip_post_ff=skip_post_ff, qkv_norm_eps=qkv_norm_eps, query_scale=query_scale,
                                k_scale=k_scale, v_scale=v_scale, has_rope=b_has_rope,
                                interpret_mode=interpret_mode,
                                skip_barrier_signal=outer_b2_nobar,
                                skip_barrier_wait=outer_b2_nobar,
                                skip_stream_load=True, skip_stream_store=True,
                                prestarted_w_post_dma=True, prestarted_w_qkv_dma=step_b3_hoist_w_pre,
                                prestarted_w_gate_dma=step_b3_hoist_w_gate, gate_dst_ref=rpad_gate_vmem,
                                after_qkv_epi_fn=(None if use_bkv_ici_swa else _start_bkv_y1),
                                defer_stream_store_wait=True,
                                during_in_ici_fn=(_start_bkv_y1 if use_bkv_ici_swa else None),
                                during_in_ici_early=(
                                    use_bkv_ici_swa and world_size == 16 and r_pair >= 16 and (rows < 256 or rows == 384)
                                ),
                                **(
                                    {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                                    if next_in_fp8_act_scale is not None
                                    else {}
                                ),
                                **(
                                    {"rope_active": has_rope_li}
                                    if (need_dyn_cs and (not alloc_eff_cs) and b_has_rope)
                                    else {}
                                ),
                                **({"compact_imem": True} if (skip_post_ff and rows >= 384 and ("compact_imem" in inspect.signature(b2_core_fn).parameters)) else b2_compact_kw),
                                **b2_tp8_ie0_kw,
                                **b2_lhs_fp8_kw,
                            )
                            pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).start()
                            return pre_h[0]

                        pre_st_norm = pl.run_scoped(_b2_y1_exec, *step_b3_scope3_shapes)

                        if can_share_swabatch_y3:
                            def _rp_in_y3(*tail_refs) -> None:
                                state_vmem_ref, o_vmem_ref, init_sv_vmem_ref = tail_refs
                                _prestart_nxt_b3_dmas()
                                q_for_rpa = _prep_q_for_rpa_b3(rpad_q_vmem)
                                _run_rpad_vmem_core(
                                    kv_lens_ref=kv_lens_ref,
                                    page_indices_ref=pg_swa_ref,
                                    cu_q_lens_ref=cu_q_lens_ref,
                                    cu_kv_lens_ref=cu_kv_lens_ref,
                                    distribution_ref=dist_swa_ref,
                                    q_vmem_ref=q_for_rpa,
                                    kv_merged_vmem_ref=eff_kv_stage,
                                    gate_vmem_ref=rpad_gate_vmem,
                                    kv_cache_hbm_ref=kv_swa_bundle.at[_swa_kv_lid],
                                    o_out_vmem_ref=out_gated_ref,
                                    updated_kv_cache_hbm_ref=None,
                                    bkv_vmem_ref=bkv_raw_ref,
                                    state_vmem_ref=state_vmem_ref,
                                    o_vmem_ref=o_vmem_ref,
                                    kv_write_vmem_ref=None,
                                    init_sv_vmem_ref=init_sv_vmem_ref,
                                    written_cnt_smem_ref=written_cnt_smem_ref,
                                    bkv_sems=_y3_bkv_sems,
                                    cache_write_sem=None,
                                    sm_scale=rpa_sm_scale_swa,
                                    k_scale=k_scale,
                                    v_scale=v_scale,
                                    decode_query_size=1,
                                    in_kernel_pack2=True,
                                    has_gate=True,
                                    out_norm_eps=rpa_out_norm_eps_swa,
                                    kv_pack_dense2=rpa_kv_pack_dense2,
                                    interpret_mode=interpret_mode,
                                    skip_kv_write=True,
                                    kv_pack_bd4=rpa_kv_pack_bd4,
                                    sliding_window=rpa_sliding_window_swa,
                                    cfg=rpa_cfg_swa,
                                    one_block_per_seq=True,
                                    prestarted_bkv_state=pre_st_norm,
                                    use_grp_vec=True,
                                    alt_source=_y3_alt_source,
                                    swabatch_thresh=_y3_sw_thresh,
                                )
                                pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()
                                _wait_nxt_vecs_b3_dmas()

                            pl.run_scoped(_rp_in_y3, *step_c_scope2_swa[3:])
                        else:
                            _prestart_nxt_b3_dmas()
                            if rpa_kv_pack_bd4:
                                _q_roll_bd4_inplace(rpad_q_vmem, interpret_mode=interpret_mode)

                            def _tail_y1(*, is_full: bool) -> None:
                                bkv_vmem_ref = _view_bkv_y1(bkv_raw_ref, is_full=is_full)
                                rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                                rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                                rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                                rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                                rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
                                s2_shapes = step_c_scope2_ful if is_full else step_c_scope2_swa
                                has_isv = bool(
                                    getattr(rpa_cfg, "hoist_new_kv", False)
                                    or rpa_grp_vec
                                    or (rpa_short_cfg is not None)
                                )
                                if rpa_short_cfg is not None:
                                    eff_pre = () if rpa_one_blk else None
                                else:
                                    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                                        _uses_ring4k_group,
                                    )

                                    can_pre = (
                                        rpa_one_blk
                                        and (rpa_cfg.shared_group_size == 0)
                                        and (rpa_cfg.loop_kind != "shared16")
                                        and (not (pg_ful_in_hbm if is_full else pg_swa_in_hbm))
                                        and (
                                            not (
                                                rpa_cfg.loop_kind == "swabatch"
                                                and getattr(rpa_cfg, "u4_flat", False)
                                            )
                                        )
                                        and (
                                            not _uses_ring4k_group(
                                                rpa_cfg,
                                                decode_query_size=1,
                                                kv_pack_dense2=rpa_kv_pack_dense2,
                                                kv_pack_bd4=rpa_kv_pack_bd4,
                                                probe=None,
                                                b_tokens=rows,
                                                max_num_seqs=kv_lens_ref.shape[0],
                                            )
                                        )
                                    )
                                    if not can_pre:
                                        eff_pre = None
                                    elif rpa_cfg.loop_kind == "swabatch":
                                        eff_pre = pre_st_norm
                                    else:
                                        eff_pre = ()

                                def _rp_in_y1(*tail_refs) -> None:
                                    r_it = iter(tail_refs)
                                    state_vmem_ref = next(r_it)
                                    o_vmem_ref = next(r_it)
                                    init_sv_vmem_ref = next(r_it) if has_isv else None
                                    quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                    _b3_rpad_tail(
                                        is_full=is_full,
                                        rpad_q_vmem=rpad_q_vmem,
                                        rpad_gate_vmem=rpad_gate_vmem,
                                        bkv_vmem_ref=bkv_vmem_ref,
                                        state_vmem_ref=state_vmem_ref,
                                        o_vmem_ref=o_vmem_ref,
                                        init_sv_vmem_ref=init_sv_vmem_ref,
                                        pre_st=eff_pre,
                                        quest_refs=quest_refs,
                                        hoisted_dma_sync=True,
                                        kv_stage_ref=eff_kv_stage,
                                    )

                                pl.run_scoped(_rp_in_y1, *s2_shapes[3:])

                            lax.cond(
                                is_full_li != 0,
                                lambda _: _tail_y1(is_full=True),
                                lambda _: _tail_y1(is_full=False),
                                None,
                            )
                            pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()
                            _wait_nxt_vecs_b3_dmas()

                    _y1_kv_sc = (
                        (pltpu.VMEM((rows, 1, 4, 128), jnp.float8_e4m3fn),)
                        if scope_b3_kv_stage
                        else ()
                    )
                    pl.run_scoped(
                        _b3_s3_y1,
                        step_c_scope2_swa[0],
                        step_c_scope2_swa[1],
                        y1_bkv_alloc_sh,
                        *_y1_kv_sc,
                    )
                    return

                eff_b3_s3_shapes = (
                    (
                        pltpu.VMEM((rows, hidden), jnp.bfloat16),
                        pltpu.VMEM((rows, qkv_cols), jnp.bfloat16),
                        pltpu.VMEM((r_pair, hidden), jnp.bfloat16),
                        *(
                            ()
                            if hoist_wpre_cur
                            else (pltpu.VMEM((hidden, qkv_cols), w_qkv_stack.dtype),)
                        ),
                        *(
                            ()
                            if hoist_wgate_cur
                            else (pltpu.VMEM((hidden, gate_cols), w_gate_stack.dtype),)
                        ),
                    )
                    if skip_post_ff
                    else step_b3_scope3_shapes
                )

                def _b3_b2_exec(
                    rpad_q_vmem,
                    rpad_gate_vmem,
                    bkv_vmem_ref,
                    *b2_refs,
                    branch_has_rope: bool,
                    branch_cs_ref,
                    with_bkv: bool,
                    start_bkv_fn=None,
                    use_bkv_in_ici: bool = False,
                    kv_stage_ref=None,
                ):
                    eff_kv_stage = kv_stage_vmem if kv_stage_ref is None else kv_stage_ref
                    (
                        next_in_b2, qkv_b2, moe_full_b2, mate_tok_b2,
                        my_p_b2, rec_p_b2, ffn_p_b2, w_qkv_b2, w_gate_b2,
                    ) = _unpack_b3_s3_refs(b2_refs)
                    if skip_post_ff:
                        if hoist_wpre_cur:
                            pltpu.make_async_copy(lay["w_qkv_hbm"], w_qkv_b2, sems["w_qkv_sem"].at[0]).start()
                        if hoist_wgate_cur:
                            pltpu.make_async_copy(lay["w_gate_hbm"], w_gate_b2, sems["w_gate_sem"].at[0]).start()
                    b2_core_fn(
                        stream_chip_hbm, moe_dst_vmem, lay["w_post_hbm"], v["s_post"],
                        v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                        lay["w_qkv_hbm"], v["next_s_qkv"], lay["w_gate_hbm"], v["next_s_gate"],
                        branch_cs_ref, out_stream_chip_hbm, rpad_q_vmem, eff_kv_stage, rpad_gate_vmem,
                        w_post_cur, w_qkv_b2, w_gate_b2, s_buf, ffn_p_b2, next_in_b2,
                        qkv_b2, mate_tok_b2.at[pl.ds(0, rows_per_rank), :], moe_full_b2,
                        b2_scalar_dummy_post, my_p_b2, rec_p_b2, ffn_p_b2, b2_scalar_dummy_cols, None,
                        sems["w_post_sem"], sems["w_qkv_sem"], sems["w_gate_sem"],
                        sems["s_in_sem"], sems["s_out_sem"], sems["c1a_send"], sems["c1a_recv"],
                        sems["ag_log_send"], sems["ag_log_recv"],
                        sems["ag_exp_d2d_send"], sems["ag_exp_d2d_recv"],
                        sems["pre_send"], sems["pre_recv"],
                        sems["ag_exp_send"], sems["ag_exp_recv"],
                        sems["ag_log_send"], sems["ag_log_recv"],
                        sems["c1c_send"], sems["c1c_recv"],
                        world_size=world_size, sharded_moe_in=sharded_moe_in,
                        post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                        next_in_eps=next_in_eps, next_in_scale_input=next_in_scale_input,
                        fuse_qkv_epi=True, skip_post_ff=skip_post_ff, qkv_norm_eps=qkv_norm_eps, query_scale=query_scale,
                        k_scale=k_scale, v_scale=v_scale, has_rope=branch_has_rope,
                        interpret_mode=interpret_mode,
                        skip_barrier_signal=outer_b2_nobar,
                        skip_barrier_wait=outer_b2_nobar,
                        skip_stream_load=True, skip_stream_store=True,
                        prestarted_w_post_dma=True, prestarted_w_qkv_dma=hoist_wpre_cur,
                        prestarted_w_gate_dma=hoist_wgate_cur, gate_dst_ref=rpad_gate_vmem,
                        after_qkv_epi_fn=(None if (not with_bkv or use_bkv_in_ici) else start_bkv_fn),
                        defer_stream_store_wait=True,
                        during_in_ici_fn=(start_bkv_fn if (with_bkv and use_bkv_in_ici) else None),
                        during_in_ici_early=(
                            with_bkv and use_bkv_in_ici and world_size == 16 and r_pair >= 16 and rows < 256
                        ),
                        **(
                            {"next_in_fp8_act_scale": next_in_fp8_act_scale}
                            if (next_in_fp8_act_scale is not None and not skip_post_ff)
                            else {}
                        ),
                        **(
                            {"rope_active": has_rope_li}
                            if (need_dyn_cs and (not alloc_eff_cs) and branch_has_rope)
                            else {}
                        ),
                        **({"compact_imem": True} if (skip_post_ff and rows >= 384 and ("compact_imem" in inspect.signature(b2_core_fn).parameters)) else b2_compact_kw),
                        **b2_tp8_ie0_kw,
                        **b2_lhs_fp8_kw,
                    )
                    pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).start()

                _hoist_b2_raw = bool(
                    (
                        (split_b2_rpad_swa and split_b2_rpad_ful)
                        or (
                            split_b2_rpad_ful
                            and (not split_b2_rpad_swa)
                            and (
                                (rows == 256)
                                or (
                                    world_size == 8
                                    and rpa_kv_pack_dense2
                                    and rows in (384, 512)
                                    and rpa_cfg_ful.shared_group_size > 0
                                )
                            )
                        )
                    )
                    and (not alloc_eff_cs)
                    and (need_dyn_cs or (has_rope_swa == has_rope_ful))
                )
                hoist_split_b2 = _hoist_b2_raw and (
                    not (skip_post_ff and (static_is_full is False) and (not split_b2_rpad_swa))
                )
                if hoist_split_b2:
                    hoist_has_rope = has_rope_any if need_dyn_cs else has_rope_swa
                    hoist_cs_ref = cos_sin_ref if hoist_has_rope else None

                    def _exec_hoist_split(eff_kv_stage) -> None:
                        pl.run_scoped(
                            lambda *b2_r: _b3_b2_exec(
                                rpad_q_outer,
                                rpad_gate_outer,
                                None,
                                *b2_r,
                                branch_has_rope=hoist_has_rope,
                                branch_cs_ref=hoist_cs_ref,
                                with_bkv=False,
                                kv_stage_ref=eff_kv_stage,
                            ),
                            *eff_b3_s3_shapes,
                        )
                        if not scoped_b3_body_active:
                            _prestart_nxt_b3_dmas()
                            if rpa_kv_pack_bd4:
                                _q_roll_bd4_inplace(rpad_q_outer, interpret_mode=interpret_mode)
                            if static_is_full is not None:
                                _run_b3_split_rpad_only(
                                    is_full=static_is_full, hoisted_dma_sync=True, kv_stage_ref=eff_kv_stage
                                )
                            else:
                                lax.cond(
                                    is_full_li != 0,
                                    lambda _: _run_b3_split_rpad_only(
                                        is_full=True, hoisted_dma_sync=True, kv_stage_ref=eff_kv_stage
                                    ),
                                    lambda _: _run_b3_split_rpad_only(
                                        is_full=False, hoisted_dma_sync=True, kv_stage_ref=eff_kv_stage
                                    ),
                                    None,
                                )
                            pltpu.make_async_copy(eff_kv_stage, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()
                            _wait_nxt_vecs_b3_dmas()

                    if scope_b3_kv_stage:
                        pl.run_scoped(_exec_hoist_split, pltpu.VMEM((rows, 1, 4, 128), jnp.float8_e4m3fn))
                    else:
                        _exec_hoist_split(kv_stage_vmem)
                    return

                def _run_b3_scope3(*, is_full: bool, kv_stage_ref=None) -> None:
                    eff_kv_stage = kv_stage_vmem if kv_stage_ref is None else kv_stage_ref
                    branch_has_rope = (has_rope_ful if is_full else has_rope_swa) if not need_dyn_cs else has_rope_any
                    branch_cs_ref = (eff_cs_vmem if alloc_eff_cs else cos_sin_ref) if branch_has_rope else None
                    rpa_cfg = rpa_cfg_ful if is_full else rpa_cfg_swa
                    rpa_one_blk = rpa_one_blk_ful if is_full else rpa_one_blk_swa
                    rpa_grp_vec = rpa_grp_vec_ful if is_full else rpa_grp_vec_swa
                    rpa_short_cfg = rpa_short_cfg_ful if is_full else rpa_short_cfg_swa
                    rpa_short_cap = rpa_short_cap_ful if is_full else rpa_short_cap_swa
                    rpa_has_quest = rpa_has_quest_ful if is_full else rpa_has_quest_swa
                    rpa_sw = None if is_full else rpa_sliding_window_swa
                    pg_ref = pg_ful_ref if is_full else pg_swa_ref
                    dist_ref = dist_ful_ref if is_full else dist_swa_ref
                    kv_hbm_ref = kv_ful_bundle.at[kv_lid] if is_full else kv_swa_bundle.at[kv_lid]
                    split_lay = split_b2_rpad_ful if is_full else split_b2_rpad_swa
                    s2_shapes = step_c_scope2_ful if is_full else step_c_scope2_swa
                    bkv_sems = (
                        rpad_bkv_sems_max
                        if rpa_cfg.num_slots == max_slots
                        else rpad_bkv_sems_max.at[pl.ds(0, rpa_cfg.num_slots)]
                    )
                    short_meta_smem = (
                        _raw_wr_smem_ref.at[pl.ds(rpa_short_meta_off, 4)]
                        if rpa_short_cfg is not None
                        else None
                    )
                    has_isv = bool(
                        getattr(rpa_cfg, "hoist_new_kv", False)
                        or rpa_grp_vec
                        or (rpa_short_cfg is not None)
                    )
                    tp8_b3_after_qkv = (
                        world_size == 8
                        and r_pair >= 32
                        and (
                            (rpa_short_cfg is not None)
                            or (
                                rpa_kv_pack_dense2
                                and not (step_b3_hoist_w_pre and step_b3_hoist_w_gate)
                                and not (
                                    (not is_full)
                                    and (not split_lay)
                                    and split_b2_rpad_ful
                                    and rows == 256
                                )
                            )
                        )
                    )
                    use_bkv_in_ici = (
                        (world_size != 16 or rpa_cfg.num_slots <= 4)
                        and not tp8_b3_after_qkv
                    )

                    def _b3_b2_in_scope3(rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref, *b2_refs, with_bkv: bool):
                        pre_h = []

                        def _start_bkv() -> None:
                            pre_h.append(
                                _prepare_rpad_dmas_maybe_short(
                                    kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                    cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                    distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                    bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                                    sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                    kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                    interpret_mode=interpret_mode, b_tokens=rows,
                                    init_sv_vmem_ref=(bkv_vmem_ref if has_isv else None),
                                    use_grp_vec=rpa_grp_vec, short_cfg=rpa_short_cfg,
                                    short_cap_tokens=rpa_short_cap, short_meta_smem=short_meta_smem,
                                    skip_kv_write=True,
                                    swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                    **_hoist_call_kw(is_full, for_prepare=True),
                                )
                            )

                        _b3_b2_exec(
                            rpad_q_vmem,
                            rpad_gate_vmem,
                            bkv_vmem_ref,
                            *b2_refs,
                            branch_has_rope=branch_has_rope,
                            branch_cs_ref=branch_cs_ref,
                            with_bkv=with_bkv,
                            start_bkv_fn=_start_bkv,
                            use_bkv_in_ici=use_bkv_in_ici,
                            kv_stage_ref=eff_kv_stage,
                        )
                        return pre_h[0] if with_bkv else None

                    if split_lay:
                        rpad_q_vmem = rpad_q_outer
                        rpad_gate_vmem = rpad_gate_outer
                        pl.run_scoped(
                            lambda *b2_r: _b3_b2_in_scope3(rpad_q_vmem, rpad_gate_vmem, None, *b2_r, with_bkv=False),
                            *eff_b3_s3_shapes,
                        )
                        if not scoped_b3_body_active:
                            _run_b3_split_rpad_only(is_full=is_full, kv_stage_ref=eff_kv_stage)
                    elif skip_post_ff:
                        def _run_l0_b2_then_rpad(rq_ref, rg_ref) -> None:
                            pl.run_scoped(
                                lambda *b2_r: _b3_b2_in_scope3(rq_ref, rg_ref, None, *b2_r, with_bkv=False),
                                *eff_b3_s3_shapes,
                            )

                            def _rp_in_l0(*r_refs) -> None:
                                r_it = iter(r_refs)
                                bkv_vmem_ref = next(r_it)
                                state_vmem_ref = next(r_it)
                                o_vmem_ref = next(r_it)
                                init_sv_vmem_ref = next(r_it) if has_isv else None
                                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                if _should_l0_bypass_swa(
                                    skip_post_ff=skip_post_ff,
                                    l0_bypass_swa_gears=l0_bypass_swa_gears,
                                    is_full=is_full,
                                    rpa_cfg=rpa_cfg,
                                    rpa_short_cfg=rpa_short_cfg,
                                    interpret_mode=interpret_mode,
                                ):
                                    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
                                        prepare_and_start_rpad_dmas,
                                    )

                                    pre_st = prepare_and_start_rpad_dmas(
                                        kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                        cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                        distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                        bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                                        sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                        decode_query_size=1, kv_pack_dense2=rpa_kv_pack_dense2,
                                        interpret_mode=interpret_mode, b_tokens=rows,
                                        init_sv_vmem_ref=init_sv_vmem_ref, use_grp_vec=rpa_grp_vec,
                                        kv_pack_bd4=rpa_kv_pack_bd4,
                                        swabatch_thresh=(1 << 30,),
                                        swa_compact_w_pg=swa_compact_w_pg,
                                        **_hoist_call_kw(False, for_prepare=True),
                                    )
                                else:
                                    pre_st = _prepare_rpad_dmas_maybe_short(
                                        kv_lens_ref=kv_lens_ref, page_indices_ref=pg_ref,
                                        cu_q_lens_ref=cu_q_lens_ref, cu_kv_lens_ref=cu_kv_lens_ref,
                                        distribution_ref=dist_ref, kv_cache_hbm_ref=kv_hbm_ref,
                                        bkv_vmem_ref=bkv_vmem_ref, bkv_sems=bkv_sems,
                                        sliding_window=rpa_sw, cfg=rpa_cfg, one_block_per_seq=rpa_one_blk,
                                        kv_pack_dense2=rpa_kv_pack_dense2, kv_pack_bd4=rpa_kv_pack_bd4,
                                        interpret_mode=interpret_mode, b_tokens=rows,
                                        init_sv_vmem_ref=init_sv_vmem_ref, use_grp_vec=rpa_grp_vec,
                                        short_cfg=rpa_short_cfg, short_cap_tokens=rpa_short_cap,
                                        short_meta_smem=short_meta_smem, skip_kv_write=True,
                                        swa_compact_w_pg=(None if is_full else swa_compact_w_pg),
                                        **_hoist_call_kw(is_full, for_prepare=True),
                                    )
                                _b3_rpad_tail(
                                    is_full=is_full,
                                    rpad_q_vmem=rq_ref,
                                    rpad_gate_vmem=rg_ref,
                                    bkv_vmem_ref=bkv_vmem_ref,
                                    state_vmem_ref=state_vmem_ref,
                                    o_vmem_ref=o_vmem_ref,
                                    init_sv_vmem_ref=init_sv_vmem_ref,
                                    pre_st=pre_st,
                                    quest_refs=quest_refs,
                                    kv_stage_ref=eff_kv_stage,
                                )

                            pl.run_scoped(_rp_in_l0, *s2_shapes[2:])

                        if split_b2_rpad_any:
                            _run_l0_b2_then_rpad(rpad_q_outer, rpad_gate_outer)
                        else:
                            pl.run_scoped(_run_l0_b2_then_rpad, s2_shapes[0], s2_shapes[1])
                    elif split_b2_rpad_any:
                        # Reuse outer rpad_q_outer / rpad_gate_outer (-1.5 MiB VMEM on non-split branch).
                        def _b3_s3_reuse(bkv_vmem_ref) -> None:
                            pre_st = pl.run_scoped(
                                lambda *b2_r: _b3_b2_in_scope3(rpad_q_outer, rpad_gate_outer, bkv_vmem_ref, *b2_r, with_bkv=True),
                                *eff_b3_s3_shapes,
                            )

                            def _rp_in(*tail_refs) -> None:
                                r_it = iter(tail_refs)
                                state_vmem_ref = next(r_it)
                                o_vmem_ref = next(r_it)
                                init_sv_vmem_ref = next(r_it) if has_isv else None
                                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                _b3_rpad_tail(
                                    is_full=is_full,
                                    rpad_q_vmem=rpad_q_outer,
                                    rpad_gate_vmem=rpad_gate_outer,
                                    bkv_vmem_ref=bkv_vmem_ref,
                                    state_vmem_ref=state_vmem_ref,
                                    o_vmem_ref=o_vmem_ref,
                                    init_sv_vmem_ref=init_sv_vmem_ref,
                                    pre_st=pre_st,
                                    quest_refs=quest_refs,
                                    kv_stage_ref=eff_kv_stage,
                                )

                            pl.run_scoped(_rp_in, *s2_shapes[3:])

                        pl.run_scoped(_b3_s3_reuse, s2_shapes[2])
                    else:
                        def _b3_s3(*sh_refs) -> None:
                            rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref = sh_refs
                            pre_st = pl.run_scoped(
                                lambda *b2_r: _b3_b2_in_scope3(rpad_q_vmem, rpad_gate_vmem, bkv_vmem_ref, *b2_r, with_bkv=True),
                                *eff_b3_s3_shapes,
                            )

                            def _rp_in(*tail_refs) -> None:
                                r_it = iter(tail_refs)
                                state_vmem_ref = next(r_it)
                                o_vmem_ref = next(r_it)
                                init_sv_vmem_ref = next(r_it) if has_isv else None
                                quest_refs = _unpack_rpad_quest_refs(r_it, has_quest=rpa_has_quest)
                                _b3_rpad_tail(
                                    is_full=is_full,
                                    rpad_q_vmem=rpad_q_vmem,
                                    rpad_gate_vmem=rpad_gate_vmem,
                                    bkv_vmem_ref=bkv_vmem_ref,
                                    state_vmem_ref=state_vmem_ref,
                                    o_vmem_ref=o_vmem_ref,
                                    init_sv_vmem_ref=init_sv_vmem_ref,
                                    pre_st=pre_st,
                                    quest_refs=quest_refs,
                                    kv_stage_ref=eff_kv_stage,
                                )

                            pl.run_scoped(_rp_in, *s2_shapes[3:])

                        pl.run_scoped(_b3_s3, *s2_shapes[:3])

                if scope_b3_kv_stage:
                    def _run_s3_scoped(kv_st_ref) -> None:
                        if static_is_full is not None:
                            _run_b3_scope3(is_full=static_is_full, kv_stage_ref=kv_st_ref)
                        else:
                            lax.cond(
                                is_full_li != 0,
                                lambda _: _run_b3_scope3(is_full=True, kv_stage_ref=kv_st_ref),
                                lambda _: _run_b3_scope3(is_full=False, kv_stage_ref=kv_st_ref),
                                None,
                            )

                    pl.run_scoped(_run_s3_scoped, pltpu.VMEM((rows, 1, 4, 128), jnp.float8_e4m3fn))
                else:
                    if static_is_full is not None:
                        _run_b3_scope3(is_full=static_is_full)
                    else:
                        lax.cond(
                            is_full_li != 0,
                            lambda _: _run_b3_scope3(is_full=True),
                            lambda _: _run_b3_scope3(is_full=False),
                            None,
                        )

            if final_norm_only_last and (not skip_post_ff):
                def _run_b3_fnorm() -> None:
                    def _run_b3_scope3_fnorm(*fn_refs) -> None:
                        moe_full_b2, mate_tok_b2, my_pair_bf16, recv_pair_bf16, ffn_pair_buf, out_hidden_vmem = fn_refs[:6]
                        _pf_w_buf = _pf_sc_vmem = _pf_w_sem = _pf_sc_sem = None
                        if fuse_lm_head_argmax and lmh_prefetch:
                            _pf_w_buf, _pf_sc_vmem, _pf_w_sem, _pf_sc_sem = fn_refs[6:10]
                            from sglang_tpu.kernels.fp8_lm_head_fused import (
                                prestart_fp8_lm_head_w_dma,
                            )

                            prestart_fp8_lm_head_w_dma(
                                lmh_w8k_hbm,
                                _pf_w_buf,
                                _pf_w_sem,
                                tn=lmh_tn,
                                vp=int(lmh_w8k_hbm.shape[1]),
                                scale_hbm_ref=lmh_scale_hbm,
                                scale_vmem_ref=_pf_sc_vmem,
                                scale_sem=_pf_sc_sem,
                            )
                        _signal_barrier(me, world_size)
                        _run_chip_sharded_post_fast_core(
                            moe_dst_vmem, w_post_cur, v["s_post"], s_buf,
                            v["post_ff_gain"], v["pf_alpha"], v["pf_beta"], v["next_in_gain"],
                            ffn_pair_buf, mate_tok_b2.at[pl.ds(0, rows_per_rank), :],
                            moe_full_b2, b2_scalar_dummy_post,
                            my_pair_bf16, recv_pair_bf16, ffn_pair_buf, b2_scalar_dummy_cols,
                            sems["w_post_sem"], sems["s_in_sem"], sems["c1a_send"], sems["c1a_recv"],
                            sems["ag_log_send"], sems["ag_log_recv"], sems["pre_send"], sems["pre_recv"],
                            sems["ag_exp_send"], sems["ag_exp_recv"],
                            me=me, world_size=world_size, sharded_moe_in=sharded_moe_in,
                            post_ff_eps=post_ff_eps, post_ff_scale_input=post_ff_scale_input,
                            next_in_eps=final_eps, next_in_scale_input=final_scale_input,
                            round_stream_bf16_for_norm=True, on_stream_updated_fn=None,
                            tok_d2d2_send=sems["ag_exp_d2d_send"], tok_d2d2_recv=sems["ag_exp_d2d_recv"],
                            out_next_full_ref=(out_hidden_vmem if r_pair >= 16 else None),
                            skip_barrier_wait=False, skip_stream_load=True, compact_imem=True,
                        )
                        eff_l61_s, eff_l61_r = sems["ag_log_send"], sems["ag_log_recv"]
                        if (
                            world_size == 8 and r_pair >= 32
                            and sems["ag_exp_send"] is not sems["ag_log_send"]
                            and sems["ag_exp_recv"] is not sems["ag_log_recv"]
                            and min(int(sems["ag_log_send"].shape[0]), int(sems["ag_log_recv"].shape[0])) < 5
                            and int(sems["ag_exp_send"].shape[0]) >= 2 and int(sems["ag_exp_recv"].shape[0]) >= 2
                        ):
                            eff_l61_s = _CombinedSemSeq([sems["ag_log_send"].at[0], sems["ag_log_send"].at[1], sems["ag_log_send"].at[2], sems["ag_exp_send"].at[0], sems["ag_exp_send"].at[1]])
                            eff_l61_r = _CombinedSemSeq([sems["ag_log_recv"].at[0], sems["ag_log_recv"].at[1], sems["ag_log_recv"].at[2], sems["ag_exp_recv"].at[0], sems["ag_exp_recv"].at[1]])
                        _ag_chip_sharded_half_col_xor1(
                            ffn_pair_buf if r_pair == 8 else None, out_hidden_vmem,
                            eff_l61_s, eff_l61_r, sems["c1c_send"], sems["c1c_recv"],
                            me=me, world_size=world_size, ag_3d_buf=None,
                            r_pair_in=r_pair, copy_local_from_pair=(r_pair == 8), compact_imem=True,
                        )
                        if fuse_lm_head_argmax:
                            _run_fused_lmh_epilogue(
                                out_hidden_vmem,
                                lmh_w8k_hbm,
                                lmh_scale_hbm,
                                lmh_out_val_ref,
                                lmh_out_id_ref,
                                world_size=world_size,
                                local_width=lmh_local_width,
                                org_vocab_size=lmh_org_vocab_size,
                                global_vocab_size=lmh_global_vocab_size,
                                org_vocab_padded_count=lmh_org_vocab_padded_count,
                                logit_scale=lmh_logit_scale,
                                tn=lmh_tn,
                                bm_mxu=lmh_bm_mxu,
                                use_vreg_carry=lmh_use_vreg_carry,
                                vmem_shapes=lmh_vmem_shapes,
                                sem_shapes=lmh_sem_shapes,
                                prestarted_w_buf=_pf_w_buf,
                                prestarted_scale_vmem=_pf_sc_vmem,
                                prestarted_w_sem=_pf_w_sem,
                                prestarted_scale_sem=_pf_sc_sem,
                                compact_imem=lmh_compact_imem,
                            )
                        else:
                            _cp_h = pltpu.make_async_copy(out_hidden_vmem, out_hidden_ref, sems["s_out_sem"].at[0])
                            _cp_h.start()
                            _cp_h.wait()
                    _b3_fn_shapes = (
                        (
                            *step_b3_scope3_fnorm_shapes,
                            lmh_vmem_shapes[0],
                            lmh_vmem_shapes[-1],
                            lmh_sem_shapes[0],
                            lmh_sem_shapes[-1],
                        )
                        if (fuse_lm_head_argmax and lmh_prefetch)
                        else step_b3_scope3_fnorm_shapes
                    )
                    pl.run_scoped(_run_b3_scope3_fnorm, *_b3_fn_shapes)
                lax.cond(li == k_layers - 1, lambda _: _run_b3_fnorm(), lambda _: _run_b3_post_s12(), None)
            else:
                _run_b3_post_s12()

        _skip_rpad_l0 = skip_post_ff and (static_is_full is False) and (not split_b2_rpad_swa)
        if scoped_b3_body_active and (
            (not _skip_rpad_l0) or scoped_b3_w1_active
        ):
            if scoped_b3_wpre_active and scoped_b3_w1_active:
                pl.run_scoped(
                    lambda wp, w1: _exec_b3_body(wp, w1),
                    scoped_b3_wpre_shape,
                    scoped_b3_w1_shape,
                )
            elif scoped_b3_wpre_active:
                pl.run_scoped(lambda wp: _exec_b3_body(wp, None), scoped_b3_wpre_shape)
            else:
                pl.run_scoped(lambda w1: _exec_b3_body(w_pre_outer, w1), scoped_b3_w1_shape)
            if not _skip_rpad_l0:
                def _run_post_scoped_rpad() -> None:
                    _post_hoist_both = bool(
                        (
                            (split_b2_rpad_swa and split_b2_rpad_ful)
                            or (
                                split_b2_rpad_ful
                                and (not split_b2_rpad_swa)
                                and (
                                    (rows == 256)
                                    or (
                                        world_size == 8
                                        and rpa_kv_pack_dense2
                                        and rows in (384, 512)
                                        and rpa_cfg_ful.shared_group_size > 0
                                    )
                                )
                            )
                        )
                        and (not alloc_eff_cs)
                        and (need_dyn_cs or (has_rope_swa == has_rope_ful))
                    )
                    if _post_hoist_both:
                        _prestart_nxt_b3_dmas()
                        if rpa_kv_pack_bd4:
                            _q_roll_bd4_inplace(rpad_q_outer, interpret_mode=interpret_mode)
                        if static_is_full is not None:
                            _run_b3_split_rpad_only(is_full=static_is_full, hoisted_dma_sync=True)
                        else:
                            lax.cond(
                                is_full_li != 0,
                                lambda _: _run_b3_split_rpad_only(is_full=True, hoisted_dma_sync=True),
                                lambda _: _run_b3_split_rpad_only(is_full=False, hoisted_dma_sync=True),
                                None,
                            )
                        pltpu.make_async_copy(kv_stage_vmem, out_kv_merged_hbm.at[_kv_out_li], kv_out_sem.at[0]).wait()
                        _wait_nxt_vecs_b3_dmas()
                    elif split_b2_rpad_ful and not split_b2_rpad_swa:
                        @pl.when(is_full_li != 0)
                        def _run_ful_rpad_post_wpre():
                            _run_b3_split_rpad_only(is_full=True)
                    elif split_b2_rpad_swa and not split_b2_rpad_ful:
                        @pl.when(is_full_li == 0)
                        def _run_swa_rpad_post_wpre():
                            _run_b3_split_rpad_only(is_full=False)
                    else:
                        if static_is_full is not None:
                            _run_b3_split_rpad_only(is_full=static_is_full)
                        else:
                            lax.cond(
                                is_full_li != 0,
                                lambda _: _run_b3_split_rpad_only(is_full=True),
                                lambda _: _run_b3_split_rpad_only(is_full=False),
                                None,
                            )
                if final_norm_only_last:
                    @pl.when(li + 1 < k_layers)
                    def _post_rpad_nonlast():
                        _run_post_scoped_rpad()
                else:
                    _run_post_scoped_rpad()
        else:
            _exec_b3_body(w_pre_outer)

    pltpu.make_async_copy(stream_chip_hbm, s_buf, sems["s_in_sem"].at[0]).start()
    if not l0_attn_first:
        pltpu.make_async_copy(gated_in_ref, out_gated_ref, sems["w_pre_sem"].at[0]).start()
    pltpu.make_async_copy(vecs_stack.at[0].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).start()
    if not l0_attn_first:
        pltpu.make_async_copy(vecs_stack.at[0].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).start()
        if (wo_buf_outer is not None) and (not interpret_mode):
            _start_wo_prestart_dma(
                wo_stack.at[0], wo_buf_outer, msc_outer["w1_sem"],
                own_c0=own_c0, other_c0=other_c0, half=half, is_tp2_wo=is_tp2_wo,
            )
    _need_preloop_bar = (
        l0_attn_first
        or outer_b1_nobar_2s
        or (outer_b1_nobar_b128 and (not scoped_b3_w1_active))
        or (
            outer_b1_nobar
            and (not alias_b1_tp8_in_w2)
            and (not (scoped_b3_w1_active and (not outer_b1_nobar_tp8)))
        )
    )
    if _need_preloop_bar:
        _signal_barrier(me, world_size)
    if use_swa_compact:
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            compact_swa_page_indices_smem,
        )

        phys_swa = kv_swa_bundle.shape[2]
        rpa_page_size_swa = phys_swa * (
            4 if rpa_kv_pack_bd4 else (2 if rpa_kv_pack_dense2 else 1)
        )
        compact_pg_buf = (
            pg_hbm_buf
            if (pg_swa_stride <= 0 or pg_swa_stride == pg_hbm_buf.shape[0] // 2)
            else pg_hbm_buf.at[pl.ds(0, 2 * pg_swa_stride)]
        )
        compact_swa_page_indices_smem(
            kv_lens_ref=kv_lens_ref,
            page_indices_hbm_ref=pg_swa_hbm_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=dist_swa_ref,
            compact_smem_ref=swa_compact_smem,
            pg_hbm_buf=compact_pg_buf,
            pg_hbm_meta=pg_hbm_meta,
            pg_hbm_sem=pg_hbm_sem,
            w_pg=swa_compact_w_pg,
            page_size=rpa_page_size_swa,
            sliding_window=rpa_sliding_window_swa,
        )
    if pg_hbm_meta is not None and pg_ful_in_hbm and (not pg_swa_in_hbm) and (ful_hoist_smem is not None):
        pg_hbm_meta[0] = 0
        pg_hbm_meta[1] = 0
        pg_hbm_meta[2] = -1
        pg_hbm_meta[3] = -1
    if swa_hoist_smem is not None:
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            populate_swa_hoist_smem,
        )

        _ps_swa_h = int(kv_swa_bundle.shape[2]) * (
            4 if rpa_kv_pack_bd4 else (2 if rpa_kv_pack_dense2 else 1)
        )
        populate_swa_hoist_smem(
            kv_lens_ref=kv_lens_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=dist_swa_ref,
            swa_hoist_smem=swa_hoist_smem,
            page_size=_ps_swa_h,
            sliding_window=rpa_sliding_window_swa,
            swa_compact_w_pg=swa_compact_w_pg,
            dq=1,
        )
    if ful_hoist_smem is not None:
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
            populate_ful_hoist_smem,
        )

        _ps_ful_h = int(kv_ful_bundle.shape[2]) * (
            4 if rpa_kv_pack_bd4 else (2 if rpa_kv_pack_dense2 else 1)
        )
        populate_ful_hoist_smem(
            kv_lens_ref=kv_lens_ref,
            cu_q_lens_ref=cu_q_lens_ref,
            cu_kv_lens_ref=cu_kv_lens_ref,
            distribution_ref=dist_ful_ref,
            ful_hoist_smem=ful_hoist_smem,
            page_size=_ps_ful_h,
            dq=1,
        )
    pltpu.make_async_copy(stream_chip_hbm, s_buf, sems["s_in_sem"].at[0]).wait()
    if not l0_attn_first:
        pltpu.make_async_copy(gated_in_ref, out_gated_ref, sems["w_pre_sem"].at[0]).wait()
    pltpu.make_async_copy(vecs_stack.at[0].at[pl.ds(0, 1), :], vecs_vmem, sems["s_out_sem"].at[0]).wait()
    if not l0_attn_first:
        pltpu.make_async_copy(vecs_stack.at[0].at[pl.ds(1, 1), pl.ds(0, _E_TOTAL)], bias_vmem, sems["w_router_sem"].at[0]).wait()
    if _need_preloop_bar:
        _wait_barrier(world_size)

    if l0_attn_first:
        _run_one_layer(jnp.int32(0), skip_post_ff=True, static_is_full=False)

    @pl.loop(1 if l0_attn_first else 0, k_layers)
    def _kn_loop(li):
        _run_one_layer(li)

    if not final_norm_only_last:
        pltpu.make_async_copy(s_buf, out_stream_chip_hbm, sems["s_out_sem"].at[0]).start()
        _dma_wait(out_stream_chip_hbm, sems["s_out_sem"].at[0])


def _b1_moe_b2_rpad_kn_chip_sharded_kernel(*all_refs, **kwargs) -> None:
    """Pallas entrypoint for K-layer ``@pl.loop(0, K)`` Step (c) chip-sharded kernel."""
    _kn_chip_sharded_impl(all_refs, **kwargs)


def b1_moe_b2_rpad_kn_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array | None,
    layer_meta_i32: jax.Array,
    kv_lens: jax.Array,
    page_indices_swa: jax.Array,
    page_indices_full: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution_swa: jax.Array,
    distribution_full: jax.Array,
    wo_stack: jax.Array,
    w_pre_stack: jax.Array,
    w_rtr_stack: jax.Array,
    w1_stack: jax.Array,
    s1_stack: jax.Array,
    w2_stack: jax.Array,
    s2_stack: jax.Array,
    w_post_stack: jax.Array,
    w_qkv_stack: jax.Array,
    w_gate_stack: jax.Array,
    vecs_stack: jax.Array,
    kv_swa_bundle: jax.Array,
    kv_full_bundle: jax.Array,
    *,
    cos_sin_step: jax.Array | None = None,
    rep_w1_stack: jax.Array | None = None,
    rep_s1_stack: jax.Array | None = None,
    rep_w2_stack: jax.Array | None = None,
    rep_s2_stack: jax.Array | None = None,
    replica_meta_stack: jax.Array | None = None,
    spec_home_slot_stack: jax.Array | None = None,
    free_params_stack: jax.Array | None = None,
    k_summary_full: jax.Array | None = None,
    world_size: int = 8,
    pa_eps: float = 1e-8,
    pre_ff_eps: float = 1e-5,
    pre_ff_scale_input: bool = False,
    router_multiplier: float = 1.0,
    pre_exp_eps: float = 1e-5,
    pre_exp_scale_input: bool = False,
    post_ff_eps: float = 1e-8,
    post_ff_scale_input: bool = True,
    next_in_eps: float = 1e-5,
    next_in_scale_input: bool = False,
    qkv_norm_eps: float = 1e-5,
    query_scale: float = 1.0,
    has_rope_any: bool = True,
    swa_has_rope: bool | None = None,
    ful_has_rope: bool | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    rpa_sm_scale_swa: float = 1.0,
    rpa_sliding_window_swa: int | None = 2047,
    rpa_out_norm_eps_swa: float = 1e-5,
    rpa_mode_str_swa: str | None = None,
    rpa_sm_scale_ful: float = 1.0,
    rpa_out_norm_eps_ful: float = 1e-5,
    rpa_mode_str_ful: str | None = None,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 80,
    interpret: bool = False,
    allow_large_b: bool | None = None,
    defer_b2_weights: bool | None = None,
    pre_exp_fp8_act_scale: float | None = None,
    pre_exp_fp4_act_scale: float | None = None,
    next_in_fp8_act_scale: float | None = None,
    chip_pair_moe: bool = True,
    tp2_wo_fp8_a2a: bool | None = None,
    final_norm_only_last: bool = False,
    final_eps: float = 1e-5,
    final_scale_input: bool = False,
    lmh_w8k: jax.Array | None = None,
    lmh_scale: jax.Array | None = None,
    lmh_local_width: int = 0,
    lmh_org_vocab_size: int = 0,
    lmh_global_vocab_size: int = 0,
    lmh_org_vocab_padded_count: int = 0,
    lmh_logit_scale: float = 1.0,
    lmh_tn: int = 1024,
    lmh_prefetch: bool = True,
    lmh_compact_imem: bool = True,
    l0_attn_first: bool = False,
):
    """Fused K-layer ``@pl.loop(0, K)`` chip-sharded Step (c) superkernel."""
    import dataclasses
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        align_to,
        cdiv,
        get_shared_group_size,
    )
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        _run_chip_b1_vmem_core,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _validate_sparse_decode_m_buckets,
        default_sparse_decode_config,
        run_muse_sparse_experts_and_rs_from_vmem,
    )

    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"K=N superkernel requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}")
    if pre_exp_fp4_act_scale is not None:
        fp4_val = float(pre_exp_fp4_act_scale)
        if fp4_val < 0.0 or fp4_val > 6.0:
            raise ValueError(
                f"pre_exp_fp4_act_scale must be in [0, 6.0], got {fp4_val}"
            )
        if (
            fp4_val > 0.0
            and pre_exp_fp8_act_scale is not None
            and float(pre_exp_fp8_act_scale) > 0.0
        ):
            raise ValueError(
                "Cannot specify both pre_exp_fp8_act_scale and pre_exp_fp4_act_scale > 0"
            )
    k_layers = int(vecs_stack.shape[0]) if l0_attn_first else int(wo_stack.shape[0])
    if final_norm_only_last and k_layers < (3 if l0_attn_first else 2):
        raise ValueError(f"final_norm_only_last requires k_layers >= {3 if l0_attn_first else 2}, got {k_layers}")
    if (lmh_w8k is None) != (lmh_scale is None):
        raise ValueError("lmh_w8k and lmh_scale must be provided together")
    fuse_lm_head_argmax = bool(lmh_w8k is not None and lmh_scale is not None)
    if fuse_lm_head_argmax and not final_norm_only_last:
        raise ValueError("Fused FP8 lm_head argmax epilogue requires final_norm_only_last=True")
    if l0_attn_first:
        rows = int(stream_chip.shape[0]) * (world_size // 2)
        o_in = int(w_qkv_stack.shape[1]) // world_size
    else:
        rows, o_in = gated_attn.shape
    raw_pre_cols = int(w_pre_stack.shape[2])
    pre_cols = raw_pre_cols // 2 if raw_pre_cols == _H else raw_pre_cols
    raw_post_cols = int(w_post_stack.shape[2])
    post_cols = raw_post_cols // 2 if raw_post_cols == 2 * _H else raw_post_cols
    qkv_cols = int(w_qkv_stack.shape[2])
    gate_cols = int(w_gate_stack.shape[2])

    if rpa_mode_str_swa is None:
        from sglang_tpu.envs import envs as tpu_envs

        rpa_mode_str_swa = str(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST.get()).strip()
    if rpa_mode_str_ful is None:
        rpa_mode_str_ful = rpa_mode_str_swa
    eff_cfg = config
    if eff_cfg is None:
        # In K=N @pl.loop(0, K), nc1024_small_m=True keeps nc=1024 at small M and
        # kn_kw["unroll_strips"] = False overrides base_cfg.unroll_strips to avoid I-cache bloat;
        # strip_unroll_2x=True is enabled selectively below regardless of DECODE_UNROLL_STRIPS.
        scale_block_kn = _H // int(s1_stack.shape[2])
        base_cfg = default_sparse_decode_config(rows, world_size, scale_block_kn)
        safe_wm = (
            base_cfg.weight_mode
            if base_cfg.weight_mode in ("stream3", "half_n")
            else ("stream3" if rows <= 64 else "half_n")
        )
        kn_kw = {}
        pps_chk_nc = max(
            int(page_indices_swa.shape[0]), int(page_indices_full.shape[0])
        ) // max(1, int(kv_lens.shape[0]))
        is_non_shared_kn = int(distribution_full.shape[0]) <= 3
        if hasattr(base_cfg, "nc1024_small_m"):
            # Wave-106/107/132: B=128 uses nc1024_small_m=False on TP=8 BF16 (all ctx),
            # TP=16 BF16, TP=8 W4A8, and TP=16 W4A8 pps<=5 or non-shared 8 < pps < 60 (w132:
            # 6K/8K/12K/16K wins -74..-144us and shrinks IMEM -215KB -> 3104.5KB, 0-ULP);
            # TP=16 W4A8 4K(pps=8), >=32K/shared and other batches stay nc1024_small_m=True.
            is_w4a8_nc = bool(getattr(base_cfg, "lhs_fp8", False))
            b128_nc_off = (
                scale_block_kn >= 256
                and (
                    (
                        rows == 128
                        and (
                            ((not is_w4a8_nc) and (world_size in (8, 16)))
                            or (
                                is_w4a8_nc
                                and (
                                    world_size == 8
                                    or (
                                        world_size == 16
                                        and (
                                            pps_chk_nc <= 5
                                            or (8 < pps_chk_nc < 60 and is_non_shared_kn)
                                        )
                                    )
                                )
                            )
                        )
                    )
                    or (
                        rows == 64
                        and world_size == 8
                        and is_non_shared_kn
                        and ((5 < pps_chk_nc <= 8) or (pps_chk_nc >= 200))
                    )
                )
            )
            kn_kw["nc1024_small_m"] = not b128_nc_off
        is_moe_fp8_su2 = (
            bool(getattr(base_cfg, "lhs_fp8", False))
            and int(getattr(base_cfg, "tile_m", 0)) == 64
            and len(getattr(base_cfg, "m_buckets", ())) <= 2
            and rows in (256, 384)
            and scale_block_kn >= 256
        )
        _ful_toks_cfg = set(
            (rpa_mode_str_ful or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
        )
        _sh_grp_cfg = get_shared_group_size(rpa_mode_str_ful) if (not is_non_shared_kn) else 0
        _is_sh128_shfp8_kn = bool(
            (not is_non_shared_kn) and (_sh_grp_cfg >= 128) and ("shfp8" in _ful_toks_cfg)
        )
        is_small_m16_unroll = (
            rows in (32, 64)
            and scale_block_kn >= 256
            and int(getattr(base_cfg, "tile_m", 0)) <= 32
        )
        if (
            (
                is_small_m16_unroll
                or (
                    world_size == 16
                    and rows == 128
                    and scale_block_kn >= 256
                    and (
                        _is_sh128_shfp8_kn
                        or (
                            bool(getattr(base_cfg, "lhs_fp8", False))
                            and is_non_shared_kn
                            and (8 < pps_chk_nc < 100)
                        )
                    )
                )
            )
            and hasattr(base_cfg, "unroll_m16_gmm1")
        ):
            kn_kw["unroll_m16_gmm1"] = True
        if (
            (
                is_small_m16_unroll
                or is_moe_fp8_su2
                or (
                    (
                        rows == 128
                        or (
                            rows == 256
                            and bool(getattr(base_cfg, "lhs_fp8", False))
                        )
                        or (rows == 384 and bool(getattr(base_cfg, "lhs_fp8", False)))
                        or (
                            rows == 512
                            and (
                                world_size == 8
                                or (
                                    world_size == 16
                                    and (
                                        bool(getattr(base_cfg, "lhs_fp8", False))
                                        or pps_chk_nc <= 24
                                        or (is_non_shared_kn and (pps_chk_nc >= 60))
                                        or (not is_non_shared_kn)
                                    )
                                )
                            )
                        )
                    )
                    and (world_size == 16 or bool(getattr(base_cfg, "lhs_fp8", False)) or rows == 512)
                )
            )
            and scale_block_kn >= 256
            and hasattr(base_cfg, "unroll_m16_gmm2")
        ):
            kn_kw["unroll_m16_gmm2"] = True
        _tp16_b128_32k_or_sh128 = bool(
            world_size == 16
            and rows == 128
            and (
                (is_non_shared_kn and (60 <= pps_chk_nc < 100))
                or _is_sh128_shfp8_kn
            )
        )
        if hasattr(base_cfg, "unroll_strips"):
            is_w4a8_us = bool(getattr(base_cfg, "lhs_fp8", False))
            # Wave-140/153: enable unroll_strips=True on TP=16 B=128 1K BF16/W4A8, disable on TP=8
            # B=128 W4A8 >=20K (pps>=40) & SH256 (Wave-153: -236..-353us, -229..-238KB IMEM).
            kn_kw["unroll_strips"] = bool(
                rows == 128
                and (
                    (
                        world_size == 8
                        and (
                            (not is_w4a8_us)
                            or (not ((is_non_shared_kn and pps_chk_nc >= 40) or (_sh_grp_cfg >= 256)))
                        )
                    )
                    or (
                        world_size == 16
                        and (
                            ((not is_w4a8_us) and (not _tp16_b128_32k_or_sh128))
                            or (is_w4a8_us and pps_chk_nc <= 5)
                        )
                    )
                )
            )
        if hasattr(base_cfg, "strip_unroll_2x"):
            # Enable strip_unroll_2x=True on:
            # - B in {128,256,384} TP in {8,16} BF16 (K>=256) with tile_m==64 and <=2 m_buckets, OR
            # - TP=8 B=128 (W4A8 & BF16 <32K, K>=256, tile_m==64, non-shared or shfp8 shared;
            #   Wave-153 disables su2 on TP=8 B=128 >=32K BF16 saving -304..-356us & -98..-99KB IMEM), OR
            # - TP=16 B=128 W4A8 excluding 32K & SH128 shfp8.
            is_w4a8_su2 = bool(getattr(base_cfg, "lhs_fp8", False))
            kn_kw["strip_unroll_2x"] = (
                scale_block_kn >= 256
                and int(getattr(base_cfg, "tile_m", 0)) == 64
                and (
                    (
                        rows in (256, 384)
                        and world_size in (8, 16)
                        and ((not is_w4a8_su2) or is_moe_fp8_su2)
                        and len(getattr(base_cfg, "m_buckets", ())) <= 2
                    )
                    or (
                        rows == 128
                        and (
                            (
                                world_size == 8
                                and (is_non_shared_kn or ("shfp8" in _ful_toks_cfg))
                                and (not ((not is_w4a8_su2) and is_non_shared_kn and pps_chk_nc >= 60))
                            )
                            or (
                                world_size == 16
                                and (
                                    (is_w4a8_su2 and (not _tp16_b128_32k_or_sh128))
                                    or ((not is_w4a8_su2) and len(getattr(base_cfg, "m_buckets", ())) <= 2)
                                )
                            )
                        )
                    )
                )
            )
        if (
            world_size == 8
            and rows == 256
            and bool(getattr(base_cfg, "lhs_fp8", False))
            and pps_chk_nc > 5
            and int(getattr(base_cfg, "tile_m", 0)) == 128
        ) or (
            world_size == 16
            and rows == 512
            and bool(getattr(base_cfg, "lhs_fp8", False))
            and pps_chk_nc >= 200
            and int(getattr(base_cfg, "tile_m", 0)) == 128
        ):
            # Wave-114: TP=8 B=256 W4A8 pps>5 (8K/128K/256K) saves -1.24..-1.26 ms & -54 KB IMEM
            # with 3-bucket (16, 64, 128) + u4g2; pps<=5 (<=4K) keeps 4 buckets & enables u4g2 (w152).
            kn_kw["m_buckets"] = (16, 64, 128)
        elif (
            world_size in (8, 16)
            and rows == 128
            and bool(getattr(base_cfg, "lhs_fp8", False))
            and int(getattr(base_cfg, "tile_m", 0)) == 64
        ):
            # Wave-114/115: B=128 W4A8 2-bucket (16, 64) saves IMEM & latency across TP=8/16.
            kn_kw["m_buckets"] = (16, 64)
        elif (
            world_size == 8
            and rows == 32
            and scale_block_kn >= 256
        ):
            # Wave-153: TP=8 B=32 tile_m=16, 1-bucket (16,) saves -222..-232KB IMEM & wins -197..-550us on shared.
            # Must shrink tile_m -> 16 alongside m_buckets=(16,) so r_e > 16 splits cleanly into 2 tiles (no NaN tail).
            kn_kw["tile_m"] = 16
            kn_kw["m_buckets"] = (16,)
        elif (
            world_size == 8
            and rows == 256
            and (not bool(getattr(base_cfg, "lhs_fp8", False)))
            and scale_block_kn >= 256
        ):
            # Wave-153: TP=8 B=256 BF16 tile_m=64 + 2-bucket (16, 64) saves -207KB IMEM & wins -246..-300us (0-ULP).
            kn_kw["tile_m"] = 64
            kn_kw["m_buckets"] = (16, 64)
            if int(getattr(base_cfg, "tile_m", 0)) > 64 and int(getattr(base_cfg, "replica_tile_m", 0)) == 0:
                kn_kw["replica_tile_m"] = int(base_cfg.tile_m)
        if hasattr(base_cfg, "fast_plan"):
            is_w4a8_fp = bool(getattr(base_cfg, "lhs_fp8", False))
            use_fp1 = (
                (
                    world_size == 8
                    and (
                        (rows == 32 and is_non_shared_kn and (5 < pps_chk_nc <= 32))
                        or (rows == 64 and is_non_shared_kn and pps_chk_nc >= 200)
                        or (
                            rows == 128
                            and (
                                (not is_w4a8_fp)
                                or pps_chk_nc <= 24
                                or (60 <= pps_chk_nc < 200)
                                or (_sh_grp_cfg == 64)
                            )
                        )
                        or (
                            rows == 256
                            and is_non_shared_kn
                            and ((is_w4a8_fp and pps_chk_nc >= 60) or ((not is_w4a8_fp) and (60 <= pps_chk_nc < 100)))
                        )
                        or (rows == 384 and (not is_w4a8_fp) and pps_chk_nc <= 5)
                        or (rows == 512 and pps_chk_nc > 5)
                    )
                )
                or (
                    world_size == 16
                    and (
                        (rows == 128 and (is_w4a8_fp or pps_chk_nc > 5))
                        or (rows == 256 and is_w4a8_fp and (not is_moe_fp8_su2) and pps_chk_nc > 5)
                        or (rows == 384 and ((is_w4a8_fp and (not is_moe_fp8_su2) and (5 < pps_chk_nc < 60)) or ((not is_w4a8_fp) and (60 <= pps_chk_nc < 100))))
                        or (
                            rows == 512
                            and (
                                (is_w4a8_fp and (pps_chk_nc > 5 or final_norm_only_last))
                                or ((not is_w4a8_fp) and (5 < pps_chk_nc <= 24))
                            )
                        )
                    )
                )
            )
            if use_fp1:
                kn_kw["fast_plan"] = 1
        if (
            (
                (world_size in (8, 16) and rows == 128 and bool(getattr(base_cfg, "lhs_fp8", False)))
                or (world_size == 16 and rows == 64)
            )
            and scale_block_kn >= 256
            and is_non_shared_kn
            and pps_chk_nc < 200
            and spec_home_slot_stack is None
            and not getattr(base_cfg, "spec_home_slots", ())
            and int(getattr(base_cfg, "spec_prime_parts", 0)) == 0
            and hasattr(base_cfg, "spec_prime_parts")
            and hasattr(base_cfg, "spec_skip_replicated")
        ):
            # Wave-132/133 (B=128 W4A8 TP=8/16) & Wave-151 (B=64 TP=16): speculative 2-part slot-0
            # weight prime with spec_skip_replicated=False guarantees identical expert execution
            # order (0-ULP across all replica maps), winning on B=128 W4A8 non-shared 1K..64K and
            # TP=16 B=64 non-shared 1K..64K (-52..-84.5us 16K, -54.1us 64K, +7.0KB IMEM).
            kn_kw["spec_prime_parts"] = 2
            kn_kw["spec_skip_replicated"] = False
        if (
            world_size in (8, 16)
            and scale_block_kn >= 256
            and int(getattr(base_cfg, "tile_m", 0)) == 128
            and hasattr(base_cfg, "replica_tile_m")
            and hasattr(base_cfg, "strip_unroll_2x")
            and (
                (not bool(getattr(base_cfg, "lhs_fp8", False)))
                or (int(getattr(base_cfg, "lhs_fp8_min_m", 0)) <= 32)
            )
            and (float(getattr(base_cfg, "gmm2_stat_fp8_scale", 0.0)) == 0.0)
            and (
                (rows in (256, 384) and bool(getattr(base_cfg, "lhs_fp8", False)))
                or (rows == 512)
            )
        ):
            # Wave-133: shrink execution tile_m 128 -> 64 with 2-bucket (16, 64) + strip_unroll_2x=True
            # + fast_plan=1 while pinning replica_tile_m=base_cfg.tile_m (128) so replica offload
            # decisions stay bit-identical (100% STRICT 0-ULP across all seeds & cnt > 64),
            # cutting HOT4 accumulator spills -65%, halving MoE scratch VMEM, and winning
            # -0.58..-1.30ms (TP=16) / -0.69..-2.23ms (TP=8 @ K=62) unanimously.
            kn_kw["tile_m"] = 64
            kn_kw["m_buckets"] = (16, 64)
            if int(getattr(base_cfg, "replica_tile_m", 0)) == 0:
                kn_kw["replica_tile_m"] = int(base_cfg.tile_m)
            kn_kw["strip_unroll_2x"] = True
            if hasattr(base_cfg, "fast_plan"):
                kn_kw["fast_plan"] = (
                    2 if (world_size == 8 and rows == 512 and pps_chk_nc <= 8) else 1
                )
        if scale_block_kn >= 256 and rows in (32, 64):
            # Wave-150 (0-ULP): ensure K=N B=32/64 uses 0-sbr fast_gs=True + adaptive N-strips
            # even when DECODE_FAST_GS/DECODE_STRIP_MODE are unset, and enable k256_dual_mode="dual"
            # at m_rows=32 on TP=8 (+0.0KB IMEM, -22..-53.5us on B=64 1K, -9.6..-34.4us on B=32 1K).
            if hasattr(base_cfg, "fast_gs"):
                kn_kw["fast_gs"] = True
            if hasattr(base_cfg, "k256_strip_mode"):
                kn_kw["k256_strip_mode"] = "adaptive"
            if world_size == 8 and hasattr(base_cfg, "k256_dual_mode"):
                kn_kw["k256_dual_mode"] = "dual"
        eff_cfg = dataclasses.replace(
            base_cfg,
            weight_mode=safe_wm,
            pair_rs=True,
            bridge_ag=(world_size == 16) or base_cfg.bridge_ag,
            **kn_kw,
        )
        _validate_sparse_decode_m_buckets(eff_cfg, rows)

    # Layer-0 local slices to resolve shared B1/MoE/B2 buffer shapes via _prepare_chip_b1_moe_b2_setup.
    vecs0 = vecs_stack[0, 0, :].astype(jnp.float32)
    bias0 = vecs_stack[0, 1, :_E_TOTAL].astype(jnp.float32)
    v_layout = step_c_vecs_f32_layout(
        pre_cols=pre_cols, post_cols=post_cols,
        qkv_cols=qkv_cols, gate_cols=gate_cols,
    )
    v_slices0 = {nm: vecs0[off : off + w] for nm, off, w in v_layout}
    _rows_pre = int(stream_chip.shape[0]) * (world_size // 2) if l0_attn_first else int(gated_attn.shape[0])
    _rpr_pre = _rows_pre // world_size
    _sharded_pre = (_rpr_pre >= 8) and (_rpr_pre % 8 == 0)
    _pps_ful_pre = int(page_indices_full.shape[0]) // max(1, int(kv_lens.shape[0]))
    _b2_has_f3s = "force_3scope" in inspect.signature(_prepare_chip_b1_moe_b2_setup).parameters
    _f3s_pre = (
        True
        if (
            _b2_has_f3s
            and _rows_pre == 128
            and _sharded_pre
            and (
                (world_size == 16 and _pps_ful_pre >= 8)
                or (world_size == 8 and _pps_ful_pre <= 5 and int(distribution_full.shape[0]) <= 3)
            )
        )
        else None
    )
    _f3s_kw = {"force_3scope": _f3s_pre} if _f3s_pre is not None else {}
    _gated_setup = (
        jnp.zeros((_rows_pre, int(w_qkv_stack.shape[1]) // world_size), jnp.bfloat16)
        if l0_attn_first
        else gated_attn
    )
    st = _prepare_chip_b1_moe_b2_setup(
        rank, stream_chip, _gated_setup, wo_stack[0],
        v_slices0["wo_scale"], v_slices0["pa_alpha"], v_slices0["pa_beta"], v_slices0["pre_ff_gain"],
        w_pre_stack[0], v_slices0["w_pre_scale"], w_rtr_stack[0], v_slices0["pre_exp_gain"],
        bias0.reshape(1, _E_TOTAL),
        w1_stack[0], s1_stack[0], w2_stack[0], s2_stack[0], v_slices0["post_exp_norm"],
        w_post_stack[0], v_slices0["s_post"], v_slices0["post_ff_gain"],
        v_slices0["pf_alpha"], v_slices0["pf_beta"], v_slices0["next_in_gain"],
        w_qkv_stack[0], v_slices0["next_s_qkv"], w_gate_stack[0], v_slices0["next_s_gate"],
        cos_sin_step if has_rope_any else None,
        rep_w1_stack[0] if rep_w1_stack is not None else None,
        rep_s1_stack[0] if rep_s1_stack is not None else None,
        rep_w2_stack[0] if rep_w2_stack is not None else None,
        rep_s2_stack[0] if rep_s2_stack is not None else None,
        replica_meta_stack[0, :4, :] if replica_meta_stack is not None else None,
        spec_home_slot_stack[0] if spec_home_slot_stack is not None else None,
        free_params_stack[0] if free_params_stack is not None else None,
        world_size=world_size, fuse_qkv_epi=True, config=eff_cfg, interpret=interpret,
        has_rpad=True, pre_exp_fp8_act_scale=pre_exp_fp8_act_scale,
        next_in_fp8_act_scale=next_in_fp8_act_scale,
        **_f3s_kw,
    )

    eff_sw_swa = None if (rpa_sliding_window_swa is None or rpa_sliding_window_swa <= 0) else int(rpa_sliding_window_swa)
    max_num_seqs = int(kv_lens.shape[0])
    pps_swa = int(page_indices_swa.shape[0]) // max(1, max_num_seqs)
    pps_ful = int(page_indices_full.shape[0]) // max(1, max_num_seqs)
    phys_swa = int(kv_swa_bundle.shape[2])
    phys_ful = int(kv_full_bundle.shape[2])
    if kv_pack_bd4:
        kv_pack_dense2 = False
    use_3scope = bool(st["use_3scope"])
    has_sh_swa = int(distribution_swa.shape[0]) > 3
    has_sh_ful = int(distribution_full.shape[0]) > 3
    sh_grp_swa = get_shared_group_size(rpa_mode_str_swa) if has_sh_swa else 0
    sh_grp_ful = get_shared_group_size(rpa_mode_str_ful) if has_sh_ful else 0
    # K>2 TP=16 BD4 B=256 SWA: g=8,s=4 (slot_pg=40 <= 64) unlocks outer_b2_nobar and saves IMEM vs K=2 g=16.
    swa_raw_toks = set(
        (rpa_mode_str_swa or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    swa_toks = {t.strip().lower() for t in rpa_mode_str_swa.split(",") if t.strip()}
    eff_mode_swa = (
        (f"{rpa_mode_str_swa},nobatch16" if rpa_mode_str_swa else "nobatch16")
        if (
            k_layers > 2
            and use_3scope
            and kv_pack_bd4
            and world_size == 16
            and rows == 256
            and eff_sw_swa is not None
            and not (swa_toks & {"batch16", "b16", "nobatch16"})
        )
        else (
            (f"{rpa_mode_str_swa},nobatch8,s3" if rpa_mode_str_swa else "nobatch8,s3")
            if (
                k_layers > 2
                and kv_pack_bd4
                and world_size == 16
                and rows == 128
                and eff_sw_swa is not None
                and pps_swa <= 5
                and not (swa_raw_toks & {"batch8", "b8", "nobatch8", "s4", "s2"})
            )
            else rpa_mode_str_swa
        )
    )

    _plan_sig = inspect.signature(_build_rpad_scope_plan).parameters
    _k2f_kw = {"k2_fused": False} if "k2_fused" in _plan_sig else {}
    _has_plan_pg_hbm = "pg_in_hbm" in _plan_sig
    _dual_kmm_kw = (
        {"allow_dual_kmm_d2_large_b": (rows <= 512)}
        if "allow_dual_kmm_d2_large_b" in _plan_sig
        else {}
    )

    def _resolve_swa_plan(pg_in_hbm: bool, *, mode_override: str | None = None) -> dict:
        pg_kw = {"pg_in_hbm": pg_in_hbm} if _has_plan_pg_hbm else {}
        return _build_rpad_scope_plan(
            world_size=world_size, rows=rows, qkv_cols=qkv_cols, max_num_seqs=max_num_seqs,
            pages_per_seq=pps_swa, phys_page_rows=phys_swa, kv_dtype=kv_swa_bundle.dtype,
            sliding_window=eff_sw_swa,
            rpa_mode_str=(eff_mode_swa if mode_override is None else mode_override),
            kv_pack_dense2=kv_pack_dense2, kv_pack_bd4=kv_pack_bd4,
            shared_group_size=sh_grp_swa, has_shared_prefix=has_sh_swa,
            allow_large_b=allow_large_b, replicated=False,
            short_full_cap=(None if eff_sw_swa is None else 0),
            k_summary=None,
            **_k2f_kw,
            **pg_kw,
        )

    ks_ful_for_plan = (
        k_summary_full[0]
        if (k_summary_full is not None and k_summary_full.ndim == 4)
        else k_summary_full
    )

    ful_raw_toks_128 = set(
        (rpa_mode_str_ful or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    # Wave-128 (mk-decode-w128, #22526/#22839 approved, K=1 cos=1.00000000): short-ctx 1K/4K (pps_ful<=8)
    # non-shared FULL swabatch (batchfull) beats unbatched w7auto g=1 by -0.26..-2.89ms (-1.5%..-11.9%)
    # across B=64..512 on TP=8 D2 & TP=16 BD4 (preserving explicit w7auto/nobatchfull/b1/nobatch4 opt-outs).
    eff_mode_ful = (
        (f"{rpa_mode_str_ful},batchfull" if rpa_mode_str_ful else "batchfull")
        if (
            k_layers > 2
            and (kv_pack_dense2 or kv_pack_bd4)
            and (not has_sh_ful)
            and (
                (rows >= 64 and (0 < pps_ful <= 8))
                or (world_size == 8 and kv_pack_dense2 and rows == 32 and (5 < pps_ful <= 8))
            )
            and not (
                ful_raw_toks_128
                & {"batchfull", "nobatchfull", "w7auto", "w7auto2", "b1", "nobatch4", "streamdyn", "dyn2k"}
            )
        )
        else rpa_mode_str_ful
    )

    def _resolve_ful_plan(pg_in_hbm: bool, *, mode_override: str | None = None) -> dict:
        pg_kw = {"pg_in_hbm": pg_in_hbm} if _has_plan_pg_hbm else {}
        return _build_rpad_scope_plan(
            world_size=world_size, rows=rows, qkv_cols=qkv_cols, max_num_seqs=max_num_seqs,
            pages_per_seq=pps_ful, phys_page_rows=phys_ful, kv_dtype=kv_full_bundle.dtype,
            sliding_window=None,
            rpa_mode_str=(eff_mode_ful if mode_override is None else mode_override),
            kv_pack_dense2=kv_pack_dense2, kv_pack_bd4=kv_pack_bd4,
            shared_group_size=sh_grp_ful, has_shared_prefix=has_sh_ful,
            allow_large_b=allow_large_b, replicated=False,
            # K>2 3-scope (or HBM page_indices) FULL ring4k handles short seqs without SMEM swabatch copy.
            short_full_cap=(0 if ((k_layers > 2 and use_3scope and rows >= 128) or pg_in_hbm) else None),
            k_summary=ks_ful_for_plan,
            extra_smem_words=4 * k_layers,
            **_k2f_kw,
            **pg_kw,
            **_dual_kmm_kw,
        )

    _pg_stride_fn = getattr(_mkb, "resolve_step_c_pg_hbm_stride", None)
    need_b512_smem_hbm = (
        (world_size == 16)
        and (max_num_seqs >= 512)
        and (pps_ful >= 27)
        and (sh_grp_ful == 0)
    )
    cand_pg_hbm_swa = bool((_pg_stride_fn is not None) and _has_plan_pg_hbm and (not interpret))
    cand_pg_hbm_ful = bool((_pg_stride_fn is not None) and _has_plan_pg_hbm and (not interpret))
    plan_swa = _resolve_swa_plan(cand_pg_hbm_swa)
    plan_ful = _resolve_ful_plan(cand_pg_hbm_ful)
    pg_swa_stride = (
        int(
            _pg_stride_fn(
                plan_swa,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pps_swa,
                interpret=interpret,
            )
        )
        if cand_pg_hbm_swa
        else 0
    )
    page_size_swa = phys_swa * (4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1))
    swa_compact_w_pg_cand = (
        cdiv(eff_sw_swa + page_size_swa - 1, page_size_swa)
        if (eff_sw_swa is not None and page_size_swa > 0)
        else 0
    )
    # Wave-157/158 (STRICT 0-ULP): Compact SWA page tables when >=8192 entries (>=32 KiB) on
    # TP=16 BD4 B=256 (all ctx), B=128 (pg_ful > 260 KiB), B=384 (pg_ful > 252 KiB), and
    # TP=8 D2 B in (256, 384, 512) (pg_ful > 260 KiB), and cap compact staging stride to
    # O(1) align_to(w_pg + 128, 128) = 256 (2 KiB vs 11..40 KiB under real SGLang
    # pps_swa == pps_ful), rescuing all real-E2E +1-page SMEM spills.
    if (
        pg_swa_stride == 0
        and cand_pg_hbm_swa
        and (
            (
                world_size == 16
                and kv_pack_bd4
                and (
                    rows == 256
                    or (rows == 128 and (max_num_seqs * pps_ful * 4 > 260 * 1024))
                    or (rows == 384 and (max_num_seqs * pps_ful * 4 > 252 * 1024))
                    or (rows == 512 and sh_grp_ful in (0, 32, 64))
                )
            )
            or (
                world_size == 8
                and kv_pack_dense2
                and rows in (256, 384, 512)
                and (max_num_seqs * pps_ful * 4 > 260 * 1024)
            )
        )
        and (eff_sw_swa is not None)
        and plan_swa["cfg"].loop_kind == "swabatch"
        and plan_swa["cfg"].duo_sink_tokens == 0
        and (plan_swa["short_cfg"] is None)
        and (swa_compact_w_pg_cand > 0)
        and (pps_swa > swa_compact_w_pg_cand)
        and (max_num_seqs * pps_swa >= 8192)
        and ((max_num_seqs * pps_swa) % 128 == 0)
    ):
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to as _align_swa_157

        _cand_s157 = _align_swa_157(swa_compact_w_pg_cand + 128, 128)
        if max_num_seqs * pps_swa >= _cand_s157:
            pg_swa_stride = _cand_s157
    use_swa_compact = bool(
        (pg_swa_stride > 0)
        and (eff_sw_swa is not None)
        and (plan_swa["cfg"].duo_sink_tokens == 0)
        and (plan_swa["short_cfg"] is None)
        and (swa_compact_w_pg_cand > 0)
        and (pps_swa > swa_compact_w_pg_cand)
    )
    if use_swa_compact:
        from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to as _align_swa_157_c

        pg_swa_stride = min(pg_swa_stride, _align_swa_157_c(swa_compact_w_pg_cand + 128, 128))
    _d2_keep_pg_smem_w142 = (
        rows == 128
        and ((max_num_seqs * pps_ful + int(plan_ful["smem_words"]) + 4 * k_layers) * 4 <= 960 * 1024)
    )
    # Wave-146/158/159/160 (STRICT 0-ULP): Keep TP=8 D2 non-Quest page tables in SMEM with O(1)
    # stride=256 SWA compaction up to 322 KiB at B=256 SH32 (144K..160K P321: -2.04%..-2.47%
    # 15/15) / 306 KiB at B=256 SH64 & RG (152K P305 SH64=344 KiB -1.74%..-1.90%, 152K RG
    # -0.39% 14/15; 156K P313 guarded), 314 KiB at B=384 shared (104K P209 SH32=320.5 KiB:
    # -1.97% 15/15 w/ hoist; 108K P217 & SH64 & RG guarded), and 290 KiB at B=512 SH32
    # (72K P145 SH32=295 KiB: -3.32% 15/15, +2.70% E2E; 68K..72K SH64 & 74K P149 guarded) /
    # 230 KiB at B=512 RG (48K..56K SMEM beats HBM -1.40%..-1.71%; 64K P129=258 KiB spilled
    # +225% 251.1ms -> HBM rescues to 77.1ms / 74.3ms w/ PG1 = -70.40% 15/15!).
    _d2_swa_small_w158 = use_swa_compact or (max_num_seqs * pps_swa * 4 <= 24 * 1024)
    _d2_pg_cap_w158 = (
        ((322 if sh_grp_ful == 32 else 306) if _d2_swa_small_w158 else 260)
        if rows == 256
        else (
            (314 if (_d2_swa_small_w158 and sh_grp_ful > 0) else 260)
            if rows == 384
            else (
                290
                if (_d2_swa_small_w158 and sh_grp_ful == 32)
                else (230 if sh_grp_ful == 0 else 260)
            )
        )
    )
    _d2_smem_tot_w158 = (
        (346 if sh_grp_ful > 0 else 390)
        if rows == 256
        else (326 if rows == 384 else 296)
    )
    _d2_keep_pg_smem_w146 = (
        rows in (256, 384, 512)
        and (max_num_seqs * pps_ful * 4 <= _d2_pg_cap_w158 * 1024)
        and (
            (max_num_seqs * pps_ful * 4 <= 260 * 1024)
            or ((max_num_seqs * pps_ful + int(plan_ful["smem_words"])) * 4 <= _d2_smem_tot_w158 * 1024)
        )
        and ((max_num_seqs * pps_ful + int(plan_ful["smem_words"]) + 4 * k_layers) * 4 <= 960 * 1024)
    )
    # Wave-154/156/157/158/159 (STRICT 0-ULP): Keep TP=16 BD4 non-Quest page tables in SMEM
    # with O(1) stride=256 SWA compaction up to W179/W181/W182 silicon-verified +1-page caps:
    # - B=128: <=322 KiB RG (304K..320K -0.51%..-0.68%), <=297 KiB SH32/SH64 (296K -5.81%/-1.50%),
    #   <=260 KiB uncompacted/SH>=128.
    # - B=256: <=322 KiB RG (144K..160K -0.34%..-0.92%, 168K guarded), <=306 KiB SH64 (144K..152K
    #   -1.19%..-1.31% 15/15, 156K guarded), <=274 KiB SH32 (136K -6.18%, 140K guarded) / <=232 uncomp.
    # - B=384: <=290 KiB RG/SH64 (88K..96K -0.56%..-1.36% 15/15, 100K guarded), <=254 KiB SH32
    #   (84K -5.78%, 88K guarded) / <=252 uncomp.
    # - B=512 (w159): <=266 KiB RG (32K..66K -2.20%..-3.48% 15/15, 68K guarded), <=226 KiB SH32
    #   (48K..56K -5.14%..-5.46% 15/15, 60K guarded), <=274 KiB SH64 (64K..68K -0.60%..-3.08% 15/15,
    #   72K guarded); SH128/SH256 stay in HBM.
    if rows == 128:
        _bd4_pg_cap_w156 = (
            (322 if sh_grp_ful == 0 else (297 if sh_grp_ful in (32, 64) else 260))
            if use_swa_compact
            else 260
        )
        _bd4_smem_tot_w157 = (
            (406 if sh_grp_ful == 0 else (376 if sh_grp_ful in (32, 64) else 295))
            if use_swa_compact
            else 295
        )
    elif rows == 256:
        _bd4_pg_cap_w156 = (
            (322 if sh_grp_ful == 0 else (306 if sh_grp_ful == 64 else 274))
            if use_swa_compact
            else 232
        )
        _bd4_smem_tot_w157 = (
            (410 if sh_grp_ful == 0 else (346 if sh_grp_ful == 64 else (320 if sh_grp_ful == 32 else 295)))
            if use_swa_compact
            else 295
        )
    elif rows == 384:
        _bd4_pg_cap_w156 = (
            (290 if sh_grp_ful in (0, 64) else (254 if sh_grp_ful == 32 else 252))
            if use_swa_compact
            else 252
        )
        _bd4_smem_tot_w157 = (
            (372 if sh_grp_ful == 0 else (320 if sh_grp_ful == 64 else 295))
            if use_swa_compact
            else 295
        )
    else:
        _bd4_pg_cap_w156 = (
            (266 if sh_grp_ful == 0 else (226 if sh_grp_ful == 32 else (274 if sh_grp_ful == 64 else 0)))
            if (rows == 512 and use_swa_compact)
            else 0
        )
        _bd4_smem_tot_w157 = 342 if (rows == 512 and sh_grp_ful == 0) else 295
    _bd4_keep_pg_smem_w154 = (
        world_size == 16
        and kv_pack_bd4
        and rows in (128, 256, 384, 512)
        and (max_num_seqs * pps_ful * 4 <= _bd4_pg_cap_w156 * 1024)
        and ((max_num_seqs * pps_ful + int(plan_ful["smem_words"])) * 4 <= _bd4_smem_tot_w157 * 1024)
        and ((max_num_seqs * pps_ful + int(plan_ful["smem_words"]) + 4 * k_layers) * 4 <= 960 * 1024)
    )
    _d2_b128_keep_pg_smem = bool(
        (not plan_ful["has_quest"])
        and (
            (
                world_size == 8
                and kv_pack_dense2
                and (_d2_keep_pg_smem_w142 or _d2_keep_pg_smem_w146)
            )
            or _bd4_keep_pg_smem_w154
        )
    )
    if cand_pg_hbm_ful and (not _d2_b128_keep_pg_smem):
        pg_ful_stride = int(
            _pg_stride_fn(
                plan_ful,
                max_num_seqs=max_num_seqs,
                pages_per_seq=pps_ful,
                interpret=interpret,
            )
        )
        if (
            pg_ful_stride == 0
            and need_b512_smem_hbm
            and plan_ful["cfg"].loop_kind == "ring4k"
            and plan_ful["cfg"].ring_group_size > 1
        ):
            from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to as _align_pg

            span_s = max(
                8 if plan_ful.get("has_quest", False) else 4,
                plan_ful["cfg"].ring_group_size,
            )
            cand_s = _align_pg(span_s * pps_ful + 256, 128)
            if (max_num_seqs * pps_ful >= cand_s) and ((max_num_seqs * pps_ful) % 128 == 0):
                pg_ful_stride = cand_s
    else:
        pg_ful_stride = 0
    # Wave-160/161 (dec-rpa-w160/w161, STRICT 0-ULP): Raise HBM pg_ful_stride so each HBM->SMEM
    # DMA covers a full group / ring span:
    # - w160: TP=16 BD4 SH32 (B=256 -> 16384, B=384/512 -> 8192: -1.30%/-0.92%/-0.44%).
    # - w161: TP=16 BD4 RG (B in 256/384/512 -> 16384: W191 E2E +0.39% tot/c, +0.24% steady, -0.13ms ITL;
    #   preserves TP=16 SH64 & TP=8 D2).
    _w161_pg_stride_tgt = 0
    if pg_ful_stride > 0 and (not plan_ful["has_quest"]):
        if world_size == 16 and kv_pack_bd4 and rows in (256, 384, 512):
            if sh_grp_ful == 32:
                _w161_pg_stride_tgt = 16384 if rows == 256 else 8192
            elif sh_grp_ful == 0:
                _w161_pg_stride_tgt = 16384
    if _w161_pg_stride_tgt > 0:
        _cand_s_160 = min(_w161_pg_stride_tgt, ((max_num_seqs * pps_ful) // 128) * 128)
        if (
            _cand_s_160 > pg_ful_stride
            and (
                2 * _cand_s_160
                + int(plan_ful["smem_words"])
                + 4 * k_layers
                + 4 * max_num_seqs
                + 4096
            )
            * 4
            <= 960 * 1024
        ):
            pg_ful_stride = _cand_s_160
    swa_compact_w_pg = swa_compact_w_pg_cand if use_swa_compact else None
    if cand_pg_hbm_swa and (pg_swa_stride == 0 or use_swa_compact):
        plan_swa = _resolve_swa_plan(False)
    if cand_pg_hbm_ful and pg_ful_stride == 0:
        plan_ful = _resolve_ful_plan(False)

    def _has_slot_override(rm_str: str) -> bool:
        for tok in rm_str.replace("_", ",").replace("-", ",").split(","):
            tl = tok.strip().lower()
            if (len(tl) >= 2 and tl[0] == "s" and tl[1:].isdigit()) or tl.startswith("slots"):
                return True
        return False

    _is_w4a8_swa = bool(getattr(st["config"], "lhs_fp8", False))
    _w115_swas3 = (world_size == 8 and rows == 128 and pps_swa >= 32) or (
        _is_w4a8_swa
        and (
            (world_size == 8 and rows == 256 and pps_swa > 5)
            or (world_size == 16 and rows == 128 and pps_swa > 5)
            or (world_size == 16 and rows == 256 and (5 < pps_swa < 60))
            or (world_size == 16 and rows == 512 and pps_swa > 24)
            or (world_size == 16 and rows == 384 and (5 < pps_swa < 60))
        )
    )
    if (
        _w115_swas3
        and eff_sw_swa is not None
        and (not _has_slot_override(rpa_mode_str_swa))
        and plan_swa["cfg"].loop_kind == "swabatch"
        and plan_swa["cfg"].num_slots == 4
    ):
        plan_swa = _resolve_swa_plan(
            bool(pg_swa_stride > 0 and not use_swa_compact),
            mode_override=(f"{eff_mode_swa},s3" if eff_mode_swa else "s3"),
        )
    # TP=16 BD4 B in [32, 64]:
    # - 1K (pps<=5): both SWA & Full run g>=8 swabatch; s3 trims 4->3 slots (-288.5 KB, -337 us).
    # - Live 16K/8K/256K (pps>5): SWA g=4 s=3 (nobatch8,s3) + Full 8K/16K (16<=pps<64) ring4k s=3
    #   cuts K=60 IMEM by -552..-701 KB (4925->4224 KB), winning 1K (-258 us 11/11), 8K (-457 us 10/11),
    #   and 256K (-116 us 10/11) at 0-ULP while keeping ring4k LC (pps>=64) untouched.
    if (
        world_size == 16
        and rows <= 64
        and kv_pack_bd4
        and pps_swa <= 5
        and pps_ful <= 5
        and pg_swa_stride == 0
        and pg_ful_stride == 0
        and (not _has_slot_override(rpa_mode_str_swa))
        and (not _has_slot_override(rpa_mode_str_ful))
        and plan_swa["one_blk"]
        and plan_ful["one_blk"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and plan_ful["cfg"].loop_kind == "swabatch"
        and plan_swa["cfg"].swabatch_group_size >= 8
        and plan_ful["cfg"].swabatch_group_size >= 8
        and plan_swa["cfg"].num_slots == 4
        and plan_ful["cfg"].num_slots == 4
    ):
        plan_swa = _resolve_swa_plan(
            False, mode_override=(f"{eff_mode_swa},s3" if eff_mode_swa else "s3")
        )
        plan_ful = _resolve_ful_plan(
            False, mode_override=(f"{eff_mode_ful},s3" if eff_mode_ful else "s3")
        )
    elif world_size == 16 and 32 <= rows <= 64 and kv_pack_bd4:
        # Wave-158 (STRICT 0-ULP): Skip w98 nobatch8,s3 downgrade on TP=16 BD4 B=64 W2
        # (lhs_fp8=False, Policy #27838) so SWA keeps g=8,s=4 (5/5 wins 8K..256K: -1.29%
        # 128K SH32 14/15, -0.88%/-0.70% 256K SH64, -0.28% 16K RG; B=32 & W4 stay g=4,s=3).
        if (
            eff_sw_swa is not None
            and not (rows == 64 and (not bool(getattr(st["config"], "lhs_fp8", False))))
            and (not _has_slot_override(rpa_mode_str_swa))
            and not (swa_toks & {"batch8", "b8", "nobatch8"})
            and plan_swa["one_blk"]
            and plan_swa["cfg"].loop_kind == "swabatch"
            and plan_swa["cfg"].swabatch_group_size >= 8
            and plan_swa["cfg"].num_slots in (3, 4)
        ):
            _w98_swa_base = ",".join(
                t
                for t in (p.strip() for p in eff_mode_swa.split(","))
                if t and t.lower() not in ("batch2", "b2")
            )
            plan_swa = _resolve_swa_plan(
                bool(pg_swa_stride > 0 and not use_swa_compact),
                mode_override=(f"{_w98_swa_base},nobatch8,s3" if _w98_swa_base else "nobatch8,s3"),
            )
        if (
            16 <= pps_ful < 64
            and (not _has_slot_override(rpa_mode_str_ful))
            and plan_ful["cfg"].loop_kind == "ring4k"
            and plan_ful["cfg"].num_slots == 4
        ):
            plan_ful = _resolve_ful_plan(
                bool(pg_ful_stride > 0),
                mode_override=(f"{rpa_mode_str_ful},s3" if rpa_mode_str_ful else "s3"),
            )
    elif (
        world_size == 8
        and 32 <= rows <= 64
        and kv_pack_dense2
        and pps_ful >= 500
        and pg_ful_stride == 0
        and sh_grp_ful == 0
        and (not _has_slot_override(rpa_mode_str_ful))
        and plan_ful["cfg"].loop_kind == "ring4k"
        and plan_ful["cfg"].chunk_sz == 8192
        and plan_ful["cfg"].num_slots == 2
        and plan_ful["cfg"].ring_group_size == 4
    ):
        # Wave-107: TP=8 D2 B in [32, 64] 256K (pps_ful>=500) ring4k c8192 s=2,g=4 splits
        # scope-2/3 (>12 MiB bkv); appending ,s3 switches to unsplit s=3,g=2 (-305..-306.5 KB IMEM,
        # -1,454.3 us B=32 & -2,961.1..-3,026.7 us B=64 15/15 0-ULP; 128K pps<500 & c4096 stay off).
        plan_ful = _resolve_ful_plan(
            False,
            mode_override=(f"{rpa_mode_str_ful},s3" if rpa_mode_str_ful else "s3"),
        )
    # Wave-120 (mk-decode-w120): strict 0-ULP ring4k full-attn slot promotion in K=N 3-scope:
    # - TP=16 BD4 B in (128, 384) pps_ful>=64 c16384 g=4 s=2->3 (-2.34%..-6.34%, up to -6.20ms, 11/11).
    # - TP=16 BD4 B in (384, 512) pps_ful>=100 c8192 g=4 s=3->4 (-2.55%..-2.72%, -1.10..-2.23ms, 11/11).
    # - TP=8 D2 B in (384, 512) pps_ful>=64 c4096 g=4 s=3->4 (-1.87%..-8.01%, -1.24..-208.6ms, 11/11).
    # Explicit sN/slotsN opt-outs, Quest, shared-prefix, B=256 (c16k s=3 OOMs VMEM), and short-ctx stay untouched.
    if (
        use_3scope
        and sh_grp_ful == 0
        and (not plan_ful["has_quest"])
        and (not _has_slot_override(rpa_mode_str_ful))
        and plan_ful["cfg"].loop_kind == "ring4k"
        and plan_ful["cfg"].ring_group_size == 4
    ):
        _cf_120 = plan_ful["cfg"]
        _ns_120 = 0
        if (
            world_size == 16
            and kv_pack_bd4
            and rows in (128, 384)
            and pps_ful >= 64
            and _cf_120.chunk_sz == 16384
            and _cf_120.num_slots == 2
        ):
            _ns_120 = 3
        elif (
            world_size == 16
            and kv_pack_bd4
            and rows in (384, 512)
            and pps_ful >= 100
            and _cf_120.chunk_sz == 8192
            and _cf_120.num_slots == 3
        ):
            _ns_120 = 4
        elif (
            world_size == 8
            and kv_pack_dense2
            and rows in (384, 512)
            and pps_ful >= 64
            and _cf_120.chunk_sz == 4096
            and _cf_120.num_slots == 3
        ):
            _ns_120 = 4
        if _ns_120 > _cf_120.num_slots:
            _pg_smem_120 = 0 if pg_ful_stride > 0 else max_num_seqs * pps_ful
            _smem_120 = int(plan_ful["smem_words"]) + (_ns_120 - _cf_120.num_slots)
            _s2_120 = list(plan_ful["scope2_shapes"])
            _bkv_120 = _s2_120[2]
            if (
                (_pg_smem_120 + _smem_120) * 4 <= 960 * 1024
                and len(_bkv_120.shape) == 6
                and int(_bkv_120.shape[0]) == _cf_120.num_slots
            ):
                _sc_120 = plan_ful["short_cfg"]
                _s2_120[2] = pltpu.VMEM((_ns_120, *_bkv_120.shape[1:]), _bkv_120.dtype)
                plan_ful = dict(
                    plan_ful,
                    cfg=dataclasses.replace(_cf_120, num_slots=_ns_120),
                    short_cfg=(
                        dataclasses.replace(_sc_120, num_slots=_ns_120)
                        if _sc_120 is not None
                        else None
                    ),
                    smem_words=_smem_120,
                    scope2_shapes=tuple(_s2_120),
                )
    is_tp2_wo_kn = 2 * int(wo_stack.shape[2]) == st["hidden"]
    if tp2_wo_fp8_a2a is None:
        from sglang_tpu.envs import envs as tpu_envs

        tp2_wo_fp8_a2a_req = bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP2_WO_FP8_A2A.get())
    else:
        tp2_wo_fp8_a2a_req = bool(tp2_wo_fp8_a2a)
    eff_tp2_wo_fp8_a2a = bool(
        tp2_wo_fp8_a2a_req
        and is_tp2_wo_kn
        and (st["r_pair"] >= 32)
        and (st["r_pair"] % 32 == 0)
    )
    # Wave-121..Wave-125 (mk-decode-w121..w125, approved #22839 under #22526:
    # online-softmax chunk-size associativity + g=2 ring4k super-scaling + c32768 s=3/4/5 g=2,
    # 0 KV-skip, 0 expert-drop, K=1 cos>=0.9999995):
    # - TP=16 BD4 B=512 pps_ful>=400 (256K): c32768 s=5 g=2 via 0-ULP scoped_b3_w1 (-16 MiB) + ob2=True
    #   (-390us W4A8 / -273us BF16 0-ULP vs w124 c32s4g2 ob2=False); B in (256, 384) pps_ful>=400: c32768 s=4 g=2.
    # - TP=16 BD4 B in (128, 256, 384, 512) pps_ful>=100 (64K..128K, plus 256K on B=128): c32768 s=3 g=2.
    # - TP=16 BD4 64<=pps_ful<100 (32K): B=512 -> c16384 s=2 g=4 (0-ULP, -398..-405us / -1.07%..-1.09%);
    #   B=256 (32K) & B=64 (32K..256K) -> c16384 s=4 g=2; B=384 (32K) -> c16384 s=3 g=4.
    # - TP=8 D2 B in (256, 384) pps_ful>=64 (32K..256K): c16384 s=3 g=2 (-3.3%..-5.6% on 32K..64K).
    # - TP=8 D2 B=512 pps_ful>=64 (32K..256K, not eff_tp2_wo_fp8_a2a): c16384 s=3 g=2 via 0-ULP alias_b1_tp8_in_w2
    #   (-9.29%..-9.61% on 32K, -3.5%..-6.1% on 64K..256K).
    # - TP=8 D2 B=128 pps_ful>=64 (32K..256K, 2-scope split_2s): c16384 s=4 g=2
    #   (-5.29%..-5.41% 0-ULP 256K, -3.10%..-3.12% 0-ULP 128K, -2.24%..-3.02% 32K..64K).
    # - TP=8 D2 B in (32, 64) 2-scope: pps_ful>=200 (128K..256K) -> c16384 s=4 g=2 via split_2s;
    #   64<=pps_ful<200 (32K..64K) -> c8192 s=4 g=2.
    _ful_toks_121 = set(
        (rpa_mode_str_ful or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    if (
        sh_grp_ful == 0
        and (not plan_ful["has_quest"])
        and (not _has_slot_override(rpa_mode_str_ful))
        and not (
            _ful_toks_121
            & {
                "c4096",
                "c4k",
                "c8192",
                "c8k",
                "c16384",
                "c16k",
                "c32768",
                "c32k",
                "ring4k",
                "ring8k",
                "nobatch2",
            }
        )
        and plan_ful["cfg"].loop_kind == "ring4k"
        and plan_ful["cfg"].ring_group_size == 4
    ):
        _cf_121 = plan_ful["cfg"]
        _c_121, _s_121, _g_121 = 0, 0, 0
        if (
            use_3scope
            and world_size == 16
            and kv_pack_bd4
            and rows == 512
            and pps_ful >= 400
            and _cf_121.chunk_sz in (8192, 16384)
        ):
            _c_121, _s_121, _g_121 = 32768, 5, 2
        elif (
            use_3scope
            and world_size == 16
            and kv_pack_bd4
            and (
                (rows == 256 and pps_ful >= 100)
                or (
                    rows == 384
                    and (
                        pps_ful >= 400
                        or (pps_ful >= 100 and bool(getattr(st["config"], "lhs_fp8", False)))
                    )
                )
                or (rows == 512 and 100 <= pps_ful < 400)
            )
            and _cf_121.chunk_sz in (8192, 16384)
        ):
            _c_121, _s_121, _g_121 = 32768, 4, 2
        elif (
            use_3scope
            and world_size == 16
            and kv_pack_bd4
            and rows in (128, 256, 384, 512)
            and pps_ful >= 100
            and _cf_121.chunk_sz in (8192, 16384)
        ):
            _c_121, _s_121, _g_121 = 32768, 3, 2
        elif (
            use_3scope
            and world_size == 16
            and kv_pack_bd4
            and rows == 512
            and ((32 <= pps_ful < 40) or (84 < pps_ful < 100))
            and _cf_121.chunk_sz in (8192, 16384)
        ):
            _c_121, _s_121, _g_121 = 16384, 2, 4
        elif (
            world_size == 16
            and kv_pack_bd4
            and (
                # Wave-161 (dec-rpa-w161, STRICT 0-ULP): Promote TP=16 BD4 RG from g=4 -> c=16384 s=4 g=2:
                # - B=384 (64<=pps<100, 32K..48K): -302.5KB IMEM, -33% VMEM, -1.00% 32K / -0.79% 48K,
                #   W193 E2E +7.68% steady / -0.06ms med_itl (keeps 16K 32<=pps<64 at s=3 g=4).
                # - B=512 (40<=pps<=84, 20K..40K): -353..-989.5KB IMEM, W194/W195 silicon 20K -15.37%,
                #   24K -9.88%, 32K -0.79% (T1536 -19.95%), 36K -20.73%, 40K -11.59% (14-15/15;
                #   keeps 16K & 44K..48K at s=2 g=4).
                (
                    use_3scope
                    and (
                        (rows in (256, 384) and 64 <= pps_ful < 100)
                        or (rows == 512 and 40 <= pps_ful <= 84)
                    )
                )
                or (rows == 64 and pps_ful >= 64)
            )
            and _cf_121.chunk_sz in (8192, 16384)
        ):
            _c_121, _s_121, _g_121 = 16384, 4, 2
        elif (
            use_3scope
            and world_size == 16
            and kv_pack_bd4
            and rows == 384
            and 32 <= pps_ful < 64
            and _cf_121.chunk_sz == 8192
        ):
            _c_121, _s_121, _g_121 = 16384, 3, 4
        elif (
            use_3scope
            and world_size == 8
            and kv_pack_dense2
            and ((rows == 384 and pps_ful >= 32) or (rows == 256 and pps_ful >= 64))
            and _cf_121.chunk_sz in (4096, 8192)
        ):
            _c_121, _s_121, _g_121 = 16384, 4, 2
        elif (
            use_3scope
            and world_size == 8
            and kv_pack_dense2
            and rows == 512
            and (not eff_tp2_wo_fp8_a2a)
            and pps_ful >= 32
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 16384, 5, 2
        elif (
            use_3scope
            and world_size == 8
            and kv_pack_dense2
            and rows == 512
            and pps_ful >= 200
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 16384, 2, 2
        elif (
            use_3scope
            and world_size == 8
            and kv_pack_dense2
            and rows == 512
            and 100 <= pps_ful < 200
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 8192, 4, 2
        elif (
            world_size == 8
            and kv_pack_dense2
            and rows == 128
            and pps_ful >= 32
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 16384, 4, 2
        elif (
            (not use_3scope)
            and world_size == 8
            and kv_pack_dense2
            and rows in (32, 64)
            and pps_ful >= 200
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 16384, 4, 2
        elif (
            world_size == 8
            and kv_pack_dense2
            and rows in (32, 64)
            and 64 <= pps_ful < 200
            and _cf_121.chunk_sz == 4096
        ):
            _c_121, _s_121, _g_121 = 8192, 4, 2
        if _c_121 > 0:
            _ps_f_121 = phys_ful * (4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1))
            _mp_121 = max(1, _c_121 // max(_ps_f_121, 1))
            _sp_121 = _g_121 * _mp_121
            _blks_121 = cdiv(max(pps_ful, 1), _mp_121)
            _smem_121 = 2 + _s_121 + 4 * max_num_seqs * _blks_121
            _pg_smem_121 = 0 if pg_ful_stride > 0 else max_num_seqs * pps_ful
            _s2_121 = list(plan_ful["scope2_shapes"])
            _bkv_121 = _s2_121[2]
            if (
                (_pg_smem_121 + _smem_121) * 4 <= 960 * 1024
                and len(_bkv_121.shape) == 6
                and int(_bkv_121.shape[0]) == _cf_121.num_slots
            ):
                _sc_121 = plan_ful["short_cfg"]
                _s2_121[2] = pltpu.VMEM((_s_121, _sp_121, *_bkv_121.shape[2:]), _bkv_121.dtype)
                if _g_121 != _cf_121.ring_group_size:
                    _q_h_121 = 16 if world_size == 8 else 8
                    _s2_121[3] = pltpu.VMEM((3, _q_h_121 * _g_121, 128), jnp.float32)
                plan_ful = dict(
                    plan_ful,
                    cfg=dataclasses.replace(
                        _cf_121,
                        chunk_sz=_c_121,
                        max_ring_pages=_mp_121,
                        num_slots=_s_121,
                        ring_group_size=_g_121,
                    ),
                    short_cfg=(
                        dataclasses.replace(_sc_121, num_slots=_s_121)
                        if _sc_121 is not None
                        else None
                    ),
                    slot_pg=_sp_121,
                    smem_words=_smem_121,
                    scope2_shapes=tuple(_s2_121),
                )
    # Wave-122/125/127 (mk-decode-w122/w125/w127): shared64/128/256 promotions in K=N
    # (100% STRICT 0-ULP for w127 B in (128, 256, 384), preserving private-tail (pg, pbp) and all opt-outs):
    # - B=512 (w122/w125): TP=16 SH64/128/256 & BF64/128/256; TP=8 SH64/BF64 c4k s=3, SH128/256 & BF128/256 c16k s=3.
    # - B=256 (w127, 0-ULP): TP=16 SH256 -> c=8192 sub=4096 s=3 (-852..-908us P544/MIX544, -238us 64K);
    #   TP=8 SH64/BF64 -> s=4 (spl=(0,1) hoist_split_b2: -434..-535us), BF128/SH128/BF256 -> c=16384 s=4 (-376..-637us),
    #   SH256 -> c=16384 s=3 (-193us, 0 extra VMEM).
    # - B=384 (w127, 0-ULP): TP=8 BF128/SH128 -> c=16384 s=3 (-181..-307us, 0 extra VMEM, idempotent w/ w119).
    # - B=128 (w127, 0-ULP, 2-scope): TP=8 BF128/SH128 -> c=16384 s=4 (20M->16M unlocks outer_2s_l2: -104..-262us, -77KB).
    if (
        ((use_3scope and rows in (128, 256, 384, 512)) or ((not use_3scope) and rows in (64, 128)))
        and sh_grp_ful in (64, 128, 256)
        and ("batchfull" in _ful_toks_121)
        and (not plan_ful["has_quest"])
        and (not _has_slot_override(rpa_mode_str_ful))
        and not (
            _ful_toks_121
            & {
                "noprivgrp",
                "privg2",
                "privg4",
                "privg8",
                "privg16",
                "c8192",
                "c8k",
                "c16384",
                "c16k",
                "shsub4k",
                "shsub2k",
                "shsub1k",
                "shsub512",
                "noshsub",
            }
        )
        and plan_ful["cfg"].shared_group_size == sh_grp_ful
    ):
        _cf_sh122 = plan_ful["cfg"]
        _is_shfp8_122 = bool(_cf_sh122.shared_fp8_qkpv)
        _is_bf16_122 = not (_cf_sh122.shared_fp8_qkpv or _cf_sh122.shared_fp8_pv_only)
        _allow_sh_c16k_125 = (pps_ful >= 32) and not (
            _ful_toks_121 & {"shc4096", "shc8192", "shc1024", "c2048"}
        )
        _sh_upd_122 = None
        if rows == 512:
            if world_size == 16 and kv_pack_bd4:
                if _is_shfp8_122 and sh_grp_ful == 64:
                    _sh_upd_122 = (4096, 0, 2, 32, 4)
                elif _is_shfp8_122 and sh_grp_ful == 128:
                    # Wave-162 (dec-rpa-w162, STRICT 0-ULP): Promote TP=16 BD4 B=512 shfp8 SH128
                    # W2 (lhs_fp8=False, pps_ful>=32, no explicit shc4096/shc1024/c2048 opt-out)
                    # to c=8192 sub=4096 s=4 (4QC8S4: 6/7 silicon wins up to -2.56% on 256K LSH
                    # 14/15 + W195 E2E c64k +0.26% steady / -0.07ms TPOT, 0-ULP; keeps W4A8 at c4k s=3).
                    _use_w162_sh128 = bool(
                        (not bool(getattr(st["config"], "lhs_fp8", False)))
                        and (pps_ful >= 32)
                        and not (_ful_toks_121 & {"shc4096", "shc1024", "c2048"})
                    )
                    _sh_upd_122 = (
                        (8192, 4096, 2, 32, 4) if _use_w162_sh128 else (4096, 0, 2, 32, 3)
                    )
                elif _is_shfp8_122 and sh_grp_ful == 256:
                    # Wave-161 (dec-rpa-w161, STRICT 0-ULP): Promote TP=16 BD4 B=512 shfp8 SH256
                    # W2 (lhs_fp8=False) num_slots=3->4 (W191 E2E +0.33% tot/c, +0.25% steady,
                    # -0.11ms ITL; stacks w/ 4Q_2quad -473KB IMEM for 5/5 silicon wins up to -1.61%).
                    _sh_upd_122 = (
                        _cf_sh122.chunk_sz,
                        _cf_sh122.sh_sub_chunk,
                        2,
                        32,
                        (3 if bool(getattr(st["config"], "lhs_fp8", False)) else 4),
                    )
                elif _is_bf16_122:
                    if sh_grp_ful in (128, 256) and _cf_sh122.pv_bf16 and _allow_sh_c16k_125:
                        # Wave-125: TP=16 BD4 B=512 BF128/BF256 (pv_bf16, slot_pg=64 unchanged -> 0 extra VMEM):
                        # w114-aligned sub=2048 + 0-ULP c=16384 fills half of the 64-page slot (-3.95..-3.97ms / -6.7%).
                        _sh_upd_122 = (16384, 2048, 2, 32, 3)
                    else:
                        _sh_upd_122 = (
                            _cf_sh122.chunk_sz,
                            _cf_sh122.sh_sub_chunk,
                            2,
                            32,
                            (4 if sh_grp_ful == 64 else 3),
                        )
            elif world_size == 8 and kv_pack_dense2:
                if sh_grp_ful == 64 and (_is_shfp8_122 or _is_bf16_122):
                    _sh_upd_122 = (
                        4096,
                        (
                            _cf_sh122.sh_sub_chunk
                            if (_ful_toks_121 & {"shsub1k", "shsub512", "noshsub"})
                            else 2048
                        ),
                        2,
                        16,
                        (3 if eff_tp2_wo_fp8_a2a else 4),
                    )
                elif (
                    sh_grp_ful in (128, 256)
                    and (_is_shfp8_122 or _is_bf16_122)
                    and (sh_grp_ful == 128 or (not eff_tp2_wo_fp8_a2a))
                    and not (_ful_toks_121 & {"shc4096", "shc1024", "c2048"})
                ):
                    # Wave-124/125/128: STRICT 0-ULP c=16384 sub=2048 fills full slot_pg=32;
                    # w128 promotes s=3->4 via alias_b1_tp8_in_w2 + scoped_b3_w1 (-666..-999us P544,
                    # -369..-605us MIX544, 0-ULP; tp2_wo_fp8_a2a or shc8192 keeps s=3).
                    _sh_upd_122 = (
                        (16384 if _allow_sh_c16k_125 else 8192),
                        _cf_sh122.sh_sub_chunk,
                        2,
                        16,
                        (4 if (_allow_sh_c16k_125 and (not eff_tp2_wo_fp8_a2a)) else 3),
                    )
        elif (
            world_size == 16
            and kv_pack_bd4
            and rows == 256
            and sh_grp_ful == 256
            and _is_shfp8_122
            and _allow_sh_c16k_125
            and pps_ful >= 200
            and _cf_sh122.chunk_sz == 4096
            and _cf_sh122.sh_sub_chunk == 0
            and _cf_sh122.num_slots == 3
            and (_cf_sh122.priv_group_size * _cf_sh122.priv_blk_pages >= 16)
        ):
            _sh_upd_122 = (
                8192,
                4096,
                _cf_sh122.priv_group_size,
                _cf_sh122.priv_blk_pages,
                3,
            )
        elif (
            world_size == 16
            and kv_pack_bd4
            and _is_bf16_122
            and _cf_sh122.pv_bf16
            and _allow_sh_c16k_125
            and (_cf_sh122.priv_group_size * _cf_sh122.priv_blk_pages == 64)
        ):
            # Wave-128: TP=16 BD4 shared BF promotions:
            # - B=256 BF256 (pps>=32, #22526/#22839 K=1 cos=0.99999980): c=16384 sub=2048 s=4 + spl=(0,1)
            #   (-1.187ms P544, -657us MIX544, -315us 64K);
            # - B=64 BF64 (2-scope, pps>=200, #22526/#22839 K=1 cos=0.99999973): c=16384 sub=2048 s=3
            #   (-724us P544, -596us MIX544, -594KB IMEM);
            # - B=128 BF128 (3-scope, pps>=400, STRICT 0-ULP): c=16384 sub=2048 s=3 (-111us P544, -95us MIX544).
            if (
                use_3scope
                and rows == 256
                and sh_grp_ful == 256
                and _cf_sh122.chunk_sz == 8192
                and _cf_sh122.sh_sub_chunk == 1024
            ):
                _sh_upd_122 = (16384, 2048, _cf_sh122.priv_group_size, _cf_sh122.priv_blk_pages, 4)
            elif (
                (not use_3scope)
                and rows == 64
                and sh_grp_ful == 64
                and pps_ful >= 200
                and _cf_sh122.chunk_sz == 8192
                and _cf_sh122.sh_sub_chunk in (1024, 4096)
            ):
                _sh_upd_122 = (16384, 2048, _cf_sh122.priv_group_size, _cf_sh122.priv_blk_pages, 3)
            elif (
                use_3scope
                and rows == 128
                and sh_grp_ful == 128
                and pps_ful >= 400
                and _cf_sh122.chunk_sz == 8192
                and _cf_sh122.sh_sub_chunk == 2048
            ):
                _sh_upd_122 = (16384, 2048, _cf_sh122.priv_group_size, _cf_sh122.priv_blk_pages, 3)
        elif world_size == 8 and kv_pack_dense2 and (_is_shfp8_122 or _is_bf16_122):
            _pg_cur_127 = _cf_sh122.priv_group_size
            _pbp_cur_127 = _cf_sh122.priv_blk_pages
            if (
                rows == 256
                and sh_grp_ful == 64
                and _cf_sh122.chunk_sz == 4096
                and _cf_sh122.sh_sub_chunk == 2048
                and _pg_cur_127 == 2
                and _pbp_cur_127 == 16
                and _cf_sh122.num_slots == 3
            ):
                _sh_upd_122 = (4096, 2048, _pg_cur_127, _pbp_cur_127, 5)
            elif (
                rows == 256
                and sh_grp_ful in (128, 256)
                and _allow_sh_c16k_125
                and _cf_sh122.chunk_sz in (8192, 16384)
                and _cf_sh122.sh_sub_chunk == 2048
                and _cf_sh122.num_slots == 3
                and (_pg_cur_127 * _pbp_cur_127 == 32)
                and (sh_grp_ful == 128 or (not eff_tp2_wo_fp8_a2a))
            ):
                _s_256_127 = (
                    5
                    if (sh_grp_ful == 128 and _is_bf16_122)
                    else (3 if (sh_grp_ful == 256 and _is_shfp8_122) else 4)
                )
                if (_cf_sh122.chunk_sz, _cf_sh122.num_slots) != (16384, _s_256_127):
                    _sh_upd_122 = (16384, 2048, _pg_cur_127, _pbp_cur_127, _s_256_127)
            elif (
                rows == 384
                and sh_grp_ful == 128
                and _allow_sh_c16k_125
                and _cf_sh122.chunk_sz in (8192, 16384)
                and _cf_sh122.sh_sub_chunk == 2048
                and _cf_sh122.num_slots == 3
                and (_pg_cur_127 * _pbp_cur_127 == 32)
            ):
                # Wave-127/128 (STRICT 0-ULP): B=384 BF128 promotes to c=16384 s=4 (+ spl=(0,1) hoist_split_b2:
                # -510us P544, -1.303ms MIX544, -262us 64K); SH128 stays c=16384 s=3 (s=4 OOMs).
                _s_384_128 = 4 if _is_bf16_122 else 3
                if (_cf_sh122.chunk_sz, _cf_sh122.num_slots) != (16384, _s_384_128):
                    _sh_upd_122 = (16384, 2048, _pg_cur_127, _pbp_cur_127, _s_384_128)
            elif (
                rows == 384
                and sh_grp_ful == 64
                and _cf_sh122.chunk_sz == 4096
                and _cf_sh122.sh_sub_chunk == 2048
                and _cf_sh122.num_slots == 3
                and (_pg_cur_127 * _pbp_cur_127 == 32)
            ):
                # Wave-128/142 (STRICT 0-ULP): B=384 BF64/SH64 s=3->5 via scoped_b3_w1 (-2.09%..-4.56%).
                _sh_upd_122 = (4096, 2048, _pg_cur_127, _pbp_cur_127, 5)
            elif (
                (not use_3scope)
                and rows == 128
                and sh_grp_ful == 128
                and _allow_sh_c16k_125
                and _cf_sh122.chunk_sz in (8192, 16384)
                and _cf_sh122.sh_sub_chunk == 2048
                and _pg_cur_127 == 2
                and _pbp_cur_127 == 16
                and _cf_sh122.num_slots >= 5
            ):
                _sh_upd_122 = (16384, 2048, _pg_cur_127, _pbp_cur_127, 4)
            elif (
                (not use_3scope)
                and rows == 128
                and sh_grp_ful == 64
                and _cf_sh122.chunk_sz == 4096
                and _cf_sh122.sh_sub_chunk == 2048
                and _pg_cur_127 == 2
                and _pbp_cur_127 == 16
                and _cf_sh122.num_slots >= 5
            ):
                # Wave-128 (STRICT 0-ULP): TP=8 2-scope B=128 BF64/SH64 s=5->4 (20M->16M unlocks outer_2s_l2:
                # -137..-175us, -14..-15KB).
                _sh_upd_122 = (4096, 2048, _pg_cur_127, _pbp_cur_127, 4)
            elif (
                (not use_3scope)
                and rows == 64
                and sh_grp_ful == 64
                and (_is_shfp8_122 or _is_bf16_122)
                and _cf_sh122.chunk_sz == 8192
                and _cf_sh122.sh_sub_chunk == 2048
                and _pg_cur_127 == 2
                and _pbp_cur_127 == 16
                and _cf_sh122.num_slots >= 5
            ):
                # Wave-128/149 (STRICT 0-ULP): TP=8 2-scope B=64 BF64/SH64 c=8192 s=5->4 (20M->16M
                # unlocks outer_2s_l2: -0.64%..-0.99% BF64, -126.5us SH64).
                _sh_upd_122 = (8192, 2048, _pg_cur_127, _pbp_cur_127, 4)
        if _sh_upd_122 is not None:
            _c_sh, _sub_sh, _pg_sh, _pbp_sh, _s_sh = _sh_upd_122
            _ps_sh = phys_ful * (4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1))
            _mp_sh = max(1, _c_sh // max(_ps_sh, 1))
            _sp_sh = max(_mp_sh, _pg_sh * _pbp_sh)
            _blks_sh = cdiv(max(pps_ful, 1), _mp_sh)
            _pg_smem_sh = 0 if pg_ful_stride > 0 else max_num_seqs * pps_ful
            _sh_w = 4 * max(sh_grp_ful * _blks_sh, 0)
            if (_pg_smem_sh + 2 + _s_sh + _sh_w) * 4 > 960 * 1024:
                _sh_w = 0
            _smem_sh = 2 + _s_sh + _sh_w
            _s2_sh = list(plan_ful["scope2_shapes"])
            _bkv_sh = _s2_sh[2]
            if (
                (_pg_smem_sh + _smem_sh) * 4 <= 960 * 1024
                and len(_bkv_sh.shape) == 6
                and int(_bkv_sh.shape[0]) == _cf_sh122.num_slots
            ):
                _sc_sh = plan_ful["short_cfg"]
                _s2_sh[2] = pltpu.VMEM((_s_sh, _sp_sh, *_bkv_sh.shape[2:]), _bkv_sh.dtype)
                plan_ful = dict(
                    plan_ful,
                    cfg=dataclasses.replace(
                        _cf_sh122,
                        chunk_sz=_c_sh,
                        max_ring_pages=_mp_sh,
                        sh_sub_chunk=_sub_sh,
                        priv_group_size=_pg_sh,
                        priv_blk_pages=_pbp_sh,
                        num_slots=_s_sh,
                    ),
                    short_cfg=(
                        dataclasses.replace(_sc_sh, num_slots=_s_sh)
                        if _sc_sh is not None
                        else None
                    ),
                    slot_pg=_sp_sh,
                    smem_words=_smem_sh,
                    scope2_shapes=tuple(_s2_sh),
                )
    pg_swa_input_hbm = pg_swa_stride > 0
    pg_swa_in_hbm = (pg_swa_stride > 0) and (not use_swa_compact)
    pg_ful_in_hbm = pg_ful_stride > 0
    # Wave-154 (dec-rpa-w154, STRICT 0-ULP): TP=16 BD4 shared16 (256K+ shfp8/shfp8pv,
    # B in (64, 128, 256, 384)): promote c=16384 sub=0 num_slots=2 -> 3 (-15.17%..-15.45%
    # across K=62, +3.0..+8.0KB IMEM, 0-ULP), preserving explicit slot/chunk opt-outs.
    if (
        world_size == 16
        and kv_pack_bd4
        and sh_grp_ful == 16
        and rows in (64, 128, 256, 384)
        and ("batchfull" in _ful_toks_121)
        and (not plan_ful["has_quest"])
        and (not _has_slot_override(rpa_mode_str_ful))
        and not (_ful_toks_121 & {"c2048", "c8192", "c8k", "shc4096"})
        and (bool(plan_ful["cfg"].shared_fp8_qkpv) or bool(plan_ful["cfg"].shared_fp8_pv_only))
        and plan_ful["cfg"].chunk_sz == 16384
        and plan_ful["cfg"].num_slots == 2
    ):
        _cf_154 = plan_ful["cfg"]
        _s2_154 = list(plan_ful["scope2_shapes"])
        _bkv_154 = _s2_154[2]
        _pg_smem_154 = 0 if pg_ful_in_hbm else max_num_seqs * pps_ful
        _smem_154 = int(plan_ful["smem_words"]) + 1
        if (
            (_pg_smem_154 + _smem_154) * 4 <= 960 * 1024
            and len(_bkv_154.shape) == 6
            and int(_bkv_154.shape[0]) == 2
        ):
            _sc_154 = plan_ful["short_cfg"]
            _s2_154[2] = pltpu.VMEM((3, *_bkv_154.shape[1:]), _bkv_154.dtype)
            plan_ful = dict(
                plan_ful,
                cfg=dataclasses.replace(_cf_154, num_slots=3),
                short_cfg=(
                    dataclasses.replace(_sc_154, num_slots=3)
                    if _sc_154 is not None
                    else None
                ),
                smem_words=_smem_154,
                scope2_shapes=tuple(_s2_154),
            )
    # Wave-157 (dec-rpa-w157, STRICT 0-ULP): W2 (lhs_fp8=False, Policy #27838) I-cache SWA
    # swabatch g=4, s=3 when IMEM > 4 MiB:
    # - TP=16 BD4 B=256 SH32 (sh_grp_ful == 32) pps_ful >= 96 (48K..256K: -0.55%..-0.61% vs
    #   g=8,s=4 on w_pg=5, -219..-235KB IMEM; stacks w/ swa_compact to -6.93%/-296KB at 128K
    #   & +3.23%/+1.72%/+1.67% u222 E2E; keeps RG/SH64 & <48K at g=8,s=4).
    # - TP=8 D2 B=512 shared (sh_grp_ful > 0) pps_ful >= 64 (64K/128K SH32: -0.39%..-0.71%, -538KB).
    if (
        (not bool(getattr(st["config"], "lhs_fp8", False)))
        and (eff_sw_swa is not None)
        and (not plan_swa["has_quest"])
        and (not _has_slot_override(rpa_mode_str_swa))
        and not (swa_raw_toks & {"batch8", "b8", "batch16", "b16", "nobatch4", "b1", "batch2", "b2"})
        and (
            (world_size == 16 and kv_pack_bd4 and rows == 256 and sh_grp_ful == 32 and pps_ful >= 96)
            or (world_size == 8 and kv_pack_dense2 and rows == 512 and sh_grp_ful > 0 and pps_ful >= 64)
        )
        and plan_swa["one_blk"]
        and plan_swa["grp_vec"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and plan_swa["cfg"].swabatch_group_size in (4, 8)
        and plan_swa["cfg"].num_slots in (3, 4)
        and ((plan_swa["cfg"].swabatch_group_size, plan_swa["cfg"].num_slots) != (4, 3))
    ):
        _cs_157 = plan_swa["cfg"]
        _sp_s157 = 4 * _cs_157.max_ring_pages
        _s2_s157 = list(plan_swa["scope2_shapes"])
        _bkv_s157 = _s2_s157[2]
        if len(_bkv_s157.shape) == 6 and int(_bkv_s157.shape[0]) == _cs_157.num_slots:
            _s2_s157[2] = pltpu.VMEM((3, _sp_s157, *_bkv_s157.shape[2:]), _bkv_s157.dtype)
            plan_swa = dict(
                plan_swa,
                cfg=dataclasses.replace(_cs_157, swabatch_group_size=4, num_slots=3),
                slot_pg=_sp_s157,
                smem_words=2 + 3,
                scope2_shapes=tuple(_s2_s157),
            )
    # Wave-159 (dec-rpa-w159, STRICT 0-ULP): Extend w152 TP=16 BD4 SH32 c=4096 s=4 (sub=0) to
    # rows == 512 (pps_ful > 32, priv_group_size * priv_blk_pages <= 16: -1.96%/-348KB at 64K
    # and -1.12%/-347KB at 128K 15/15, stacking cleanly w/ B=512 keep_pg_smem to -5.42%..-5.46%
    # at 52K..56K; placed below w157 to remain 100% disjoint from folded w152).
    if (
        world_size == 16
        and kv_pack_bd4
        and sh_grp_ful == 32
        and rows == 512
        and pps_ful > 32
        and ("batchfull" in _ful_toks_121)
        and (not plan_ful["has_quest"])
        and (not _has_slot_override(rpa_mode_str_ful))
        and not (
            _ful_toks_121
            & {
                "noprivgrp",
                "privg2",
                "privg4",
                "privg8",
                "privg16",
                "c8192",
                "c8k",
                "c16384",
                "c16k",
                "shc4096",
                "shc8192",
                "shc1024",
                "c2048",
                "shsub4k",
                "shsub2k",
                "shsub1k",
                "shsub512",
                "noshsub",
            }
        )
        and plan_ful["cfg"].shared_group_size == 32
        and (2 <= plan_ful["cfg"].priv_group_size * plan_ful["cfg"].priv_blk_pages <= 16)
        and (not plan_ful["cfg"].shared_fp8_pv_only)
        and bool(plan_ful["cfg"].shared_fp8_qkpv)
        and plan_ful["cfg"].chunk_sz in (4096, 8192)
        and plan_ful["cfg"].num_slots == 3
    ):
        _cf_159 = plan_ful["cfg"]
        _ps_159 = phys_ful * 4
        _mp_159 = max(1, 4096 // max(_ps_159, 1))
        _sp_159 = max(_mp_159, _cf_159.priv_group_size * _cf_159.priv_blk_pages)
        _blks_159 = cdiv(max(pps_ful, 1), _mp_159)
        _pg_smem_159 = 0 if pg_ful_in_hbm else max_num_seqs * pps_ful
        _sh_w_159 = 4 * max(sh_grp_ful * _blks_159, 0)
        if (_pg_smem_159 + 2 + 4 + _sh_w_159) * 4 > 960 * 1024:
            _sh_w_159 = 0
        _smem_159 = 2 + 4 + _sh_w_159
        _s2_159 = list(plan_ful["scope2_shapes"])
        _bkv_159 = _s2_159[2]
        if (
            (_pg_smem_159 + _smem_159) * 4 <= 960 * 1024
            and len(_bkv_159.shape) == 6
            and int(_bkv_159.shape[0]) == _cf_159.num_slots
        ):
            _sc_159 = plan_ful["short_cfg"]
            _s2_159[2] = pltpu.VMEM((4, _sp_159, *_bkv_159.shape[2:]), _bkv_159.dtype)
            plan_ful = dict(
                plan_ful,
                cfg=dataclasses.replace(
                    _cf_159,
                    chunk_sz=4096,
                    max_ring_pages=_mp_159,
                    sh_sub_chunk=0,
                    num_slots=4,
                ),
                short_cfg=(
                    dataclasses.replace(_sc_159, num_slots=4)
                    if _sc_159 is not None
                    else None
                ),
                slot_pg=_sp_159,
                smem_words=_smem_159,
                scope2_shapes=tuple(_s2_159),
            )
    # Wave-126 (mk-decode-w126, STRICT 0-ULP): TP=8 D2 B in (384, 512) non-shared SWA swabatch g=8,s=3
    # (15.0 MiB split SWA -> existing hoist_split_b2): wins 8K..256K across W4A8/BF16 (-322..-453us B=512,
    # -627..-880us B=384; preserves shared pbf16, 1K/8K B=384, and explicit nobatch8/batch4/slot opt-outs).
    _swa_b4_only_126 = bool((swa_raw_toks & {"batch4", "b4"}) and not (swa_raw_toks & {"batch2", "b2"}))
    _bkv_ful_b_126 = (
        plan_ful["cfg"].num_slots
        * plan_ful["slot_pg"]
        * phys_ful
        * (4 * 128 * jnp.dtype(kv_full_bundle.dtype).itemsize)
    )
    if (
        use_3scope
        and world_size == 8
        and kv_pack_dense2
        and eff_sw_swa is not None
        and sh_grp_ful == 0
        and (not pg_swa_in_hbm)
        and (not plan_swa["has_quest"])
        and (not _has_slot_override(rpa_mode_str_swa))
        and (not _swa_b4_only_126)
        and not (swa_raw_toks & {"nobatch8", "nobatch4", "b1", "batch8", "b8", "batch16", "b16"})
        and (
            (rows == 512 and pps_swa >= 16 and _bkv_ful_b_126 > 9 * 1024**2)
            or (rows == 384 and pps_ful >= 32 and _bkv_ful_b_126 > 15 * 1024**2)
        )
        and plan_swa["one_blk"]
        and plan_swa["grp_vec"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and (not plan_swa["cfg"].pv_bf16)
        and plan_swa["cfg"].swabatch_group_size in (4, 8)
        and plan_swa["cfg"].num_slots in (2, 3, 4)
        and ((plan_swa["cfg"].swabatch_group_size, plan_swa["cfg"].num_slots) != (8, 3))
    ):
        _cs_126 = plan_swa["cfg"]
        _sp_s126 = 8 * _cs_126.max_ring_pages
        _pg_sm_s126 = (max_num_seqs * swa_compact_w_pg) if use_swa_compact else (max_num_seqs * pps_swa)
        _s2_s126 = list(plan_swa["scope2_shapes"])
        _bkv_s126 = _s2_s126[2]
        if (
            (_pg_sm_s126 + 5) * 4 <= 960 * 1024
            and len(_bkv_s126.shape) == 6
            and int(_bkv_s126.shape[0]) == _cs_126.num_slots
        ):
            _s2_s126[2] = pltpu.VMEM((3, _sp_s126, *_bkv_s126.shape[2:]), _bkv_s126.dtype)
            plan_swa = dict(
                plan_swa,
                cfg=dataclasses.replace(_cs_126, swabatch_group_size=8, num_slots=3),
                slot_pg=_sp_s126,
                smem_words=5,
                scope2_shapes=tuple(_s2_s126),
            )
    # Wave-127 (mk-decode-w127, STRICT 0-ULP): TP=8 D2 SWA g=4,s=4 -> g=4,s=3 (7.5 MiB) for:
    # (1) B=512 non-shared short-ctx (bkv_ful <= 9 MiB, e.g. 1K/4K): rescues 63.60M > 63.00M baseline OOM
    #     by keeping spl=(0,0) (can_hoist_b2_y1; -708..-1064us & -660KB IMEM vs b1w2 rescue);
    # (2) B=384 shared BF128/SH64 (plan_ful s<=3): unlocks outer_b2_nobar=True (-54.5KB IMEM, -177..-205us).
    elif (
        use_3scope
        and world_size == 8
        and kv_pack_dense2
        and eff_sw_swa is not None
        and (not pg_swa_in_hbm)
        and (not plan_swa["has_quest"])
        and (not _has_slot_override(rpa_mode_str_swa))
        and plan_swa["one_blk"]
        and plan_swa["grp_vec"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and plan_swa["cfg"].swabatch_group_size == 4
        and plan_swa["cfg"].num_slots == 4
        and (
            (
                rows == 512
                and sh_grp_ful == 0
                and (not plan_swa["cfg"].pv_bf16)
                and (_bkv_ful_b_126 <= 9 * 1024**2)
            )
            or (
                rows == 512
                and (not eff_tp2_wo_fp8_a2a)
                and plan_ful["cfg"].num_slots >= 4
                and (
                    (sh_grp_ful == 128 and bool(plan_ful["cfg"].shared_fp8_qkpv))
                    or (
                        sh_grp_ful == 256
                        and (bool(plan_ful["cfg"].shared_fp8_qkpv) or (not plan_ful["cfg"].shared_fp8_pv_only))
                    )
                )
            )
            or (
                rows == 384
                and plan_ful["cfg"].num_slots <= 3
                and (
                    (
                        sh_grp_ful == 128
                        and not (plan_ful["cfg"].shared_fp8_qkpv or plan_ful["cfg"].shared_fp8_pv_only)
                    )
                    or (sh_grp_ful == 64 and bool(plan_ful["cfg"].shared_fp8_qkpv))
                )
            )
        )
    ):
        _cs_127 = plan_swa["cfg"]
        _s2_s127 = list(plan_swa["scope2_shapes"])
        _bkv_s127 = _s2_s127[2]
        if len(_bkv_s127.shape) == 6 and int(_bkv_s127.shape[0]) == 4:
            _s2_s127[2] = pltpu.VMEM((3, *_bkv_s127.shape[1:]), _bkv_s127.dtype)
            plan_swa = dict(
                plan_swa,
                cfg=dataclasses.replace(_cs_127, num_slots=3),
                smem_words=5,
                scope2_shapes=tuple(_s2_s127),
            )
    # Wave-163 (dec-rpa-w163, STRICT 0-ULP): Extend TP=8 D2 SWA swabatch g=8, s=3 (46/62 layers)
    # to production pbf16 (incl. batch4) on all W198/W199 silicon-proven wins:
    # - B=512 RG (pps_ful>=32, bkv_ful>9MiB): 7/7 15/15 wins 32K..256K W2+W4A8 (-0.18%..-0.80%);
    # - B=512 W2 shfp8 SH64/128/256 (pps_ful>=64): 6/6 wins (-0.57%..-0.96%, excl. SH32 +2.18%);
    # - B=384 RG (pps_ful>=32, bkv_ful>15MiB): 4/4 wins 32K..128K W2+W4A8 (-0.17%..-0.33%, -99.5KB);
    # - B=384 W2 shfp8 SH64 HBM (pps_ful>=128): -0.89% 15/15 (excl. SH32 65.59M & SH128 66.33M OOM);
    # - B=256 W2 shfp8 SH32/SH128 (pps_ful>=128): -0.81%/-0.21%/-0.26% (excl. RG +0.44% & SH64 +0.56%).
    _is_w2_shfp8_163 = bool(
        bool(plan_ful["cfg"].shared_fp8_qkpv)
        and (not bool(getattr(st["config"], "lhs_fp8", False)))
    )
    if (
        use_3scope
        and world_size == 8
        and kv_pack_dense2
        and eff_sw_swa is not None
        and (not pg_swa_in_hbm)
        and (not plan_swa["has_quest"])
        and (not _has_slot_override(rpa_mode_str_swa))
        and not (
            swa_raw_toks
            & {"nobatch8", "nobatch4", "b1", "batch2", "b2", "batch8", "b8", "batch16", "b16"}
        )
        and plan_swa["one_blk"]
        and plan_swa["grp_vec"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and bool(plan_swa["cfg"].pv_bf16)
        and plan_swa["cfg"].swabatch_group_size in (4, 8)
        and plan_swa["cfg"].num_slots in (2, 3, 4)
        and ((plan_swa["cfg"].swabatch_group_size, plan_swa["cfg"].num_slots) != (8, 3))
        and (
            (rows == 512 and sh_grp_ful == 0 and pps_ful >= 32 and _bkv_ful_b_126 > 9 * 1024**2)
            or (
                rows == 512
                and sh_grp_ful in (64, 128, 256)
                and _is_w2_shfp8_163
                and (not eff_tp2_wo_fp8_a2a)
                and pps_ful >= 64
            )
            or (
                rows == 384
                and sh_grp_ful == 0
                and pps_ful >= 32
                and _bkv_ful_b_126 > 15 * 1024**2
            )
            or (
                rows == 384
                and sh_grp_ful == 64
                and _is_w2_shfp8_163
                and pg_ful_in_hbm
                and pps_ful >= 128
            )
            or (
                rows == 256
                and sh_grp_ful in (32, 128)
                and _is_w2_shfp8_163
                and pps_ful >= 128
            )
        )
    ):
        _cs_163 = plan_swa["cfg"]
        _sp_s163 = 8 * _cs_163.max_ring_pages
        _pg_sm_s163 = (
            (max_num_seqs * swa_compact_w_pg) if use_swa_compact else (max_num_seqs * pps_swa)
        )
        _s2_s163 = list(plan_swa["scope2_shapes"])
        _bkv_s163 = _s2_s163[2]
        if (
            (_pg_sm_s163 + 5) * 4 <= 960 * 1024
            and len(_bkv_s163.shape) == 6
            and int(_bkv_s163.shape[0]) == _cs_163.num_slots
        ):
            _s2_s163[2] = pltpu.VMEM((3, _sp_s163, *_bkv_s163.shape[2:]), _bkv_s163.dtype)
            plan_swa = dict(
                plan_swa,
                cfg=dataclasses.replace(_cs_163, swabatch_group_size=8, num_slots=3),
                slot_pg=_sp_s163,
                smem_words=5,
                scope2_shapes=tuple(_s2_s163),
            )
    # Wave-164 (dec-rpa-w164, STRICT 0-ULP): Promote TP=16 BD4 W2 RG SWA swabatch
    # g=8,s=4 -> g=16,s=4 (46/62 layers, 20 MiB bkv_swa):
    # - B=512 RG (pps_ful>=100, 64K..256K, bkv_ful=32 MiB -> 0 extra VMEM): 4/4 undefeated
    #   silicon wins (-0.59% 64K 15/15, -0.37% 128K 13/15, -0.18% 192K 11/15, -0.11% 256K 13/15).
    # - B=384 RG (64<=pps_ful<100, 32K..48K): 2/2 wins (-1.18% 32K 14/15, -0.57% 48K 15/15,
    #   imem=4.27MB; strictly excludes <32K, >=64K, B<=256, W4A8, and all SH* / OOM shapes).
    if (
        use_3scope
        and world_size == 16
        and kv_pack_bd4
        and eff_sw_swa is not None
        and sh_grp_ful == 0
        and (not bool(getattr(st["config"], "lhs_fp8", False)))
        and (not pg_swa_in_hbm)
        and (not plan_swa["has_quest"])
        and (not _has_slot_override(rpa_mode_str_swa))
        and not (
            swa_raw_toks
            & {"nobatch16", "nobatch8", "nobatch4", "b1", "batch2", "b2", "batch8", "b8"}
        )
        and plan_swa["one_blk"]
        and plan_swa["grp_vec"]
        and plan_swa["cfg"].loop_kind == "swabatch"
        and bool(plan_swa["cfg"].pv_bf16)
        and plan_swa["cfg"].swabatch_group_size == 8
        and plan_swa["cfg"].num_slots == 4
        and (
            (rows == 512 and pps_ful >= 100)
            or (rows == 384 and 64 <= pps_ful < 100)
        )
    ):
        _cs_164 = plan_swa["cfg"]
        _sp_s164 = 16 * _cs_164.max_ring_pages
        _pg_sm_s164 = (
            (max_num_seqs * swa_compact_w_pg) if use_swa_compact else (max_num_seqs * pps_swa)
        )
        _s2_s164 = list(plan_swa["scope2_shapes"])
        _bkv_s164 = _s2_s164[2]
        if (
            (_pg_sm_s164 + 6) * 4 <= 960 * 1024
            and len(_bkv_s164.shape) == 6
            and int(_bkv_s164.shape[0]) == _cs_164.num_slots
        ):
            _s2_s164[2] = pltpu.VMEM((4, _sp_s164, *_bkv_s164.shape[2:]), _bkv_s164.dtype)
            plan_swa = dict(
                plan_swa,
                cfg=dataclasses.replace(_cs_164, swabatch_group_size=16, num_slots=4),
                slot_pg=_sp_s164,
                smem_words=6,
                scope2_shapes=tuple(_s2_s164),
            )
    any_pg_hbm = pg_swa_in_hbm or pg_ful_in_hbm or use_swa_compact
    max_pg_stride = max(pg_swa_stride, pg_ful_stride)

    vmem, hbm, smem, sem = st["vmem"], st["hbm"], pltpu.SMEM, st["sem"]
    v_sp, h_sp = st["v_sp"], st["h_sp"]
    max_slots = max(
        plan_swa["cfg"].num_slots,
        plan_ful["cfg"].num_slots,
        plan_swa["short_cfg"].num_slots if plan_swa["short_cfg"] is not None else 0,
        plan_ful["short_cfg"].num_slots if plan_ful["short_cfg"] is not None else 0,
    )
    _ful_sched_slot_pad = max(0, max_slots - plan_ful["cfg"].num_slots)
    max_smem = max(plan_swa["smem_words"], plan_ful["smem_words"] + _ful_sched_slot_pad)
    has_quest_swa = bool(plan_swa["has_quest"])
    has_quest_ful = bool(plan_ful["has_quest"])
    any_quest = has_quest_swa or has_quest_ful
    q_sem_slots = max(
        plan_swa["n_kmm_slots"] if has_quest_swa else 0,
        plan_ful["n_kmm_slots"] if has_quest_ful else 0,
    )
    has_short_any = (plan_swa["short_cfg"] is not None) or (plan_ful["short_cfg"] is not None)
    _live_pg_w = (
        (
            max_num_seqs * swa_compact_w_pg
            if use_swa_compact
            else (0 if pg_swa_in_hbm else max_num_seqs * pps_swa)
        )
        + (0 if pg_ful_in_hbm else max_num_seqs * pps_ful)
        + (2 * max_pg_stride + 4 if any_pg_hbm else 0)
        + 4 * max_num_seqs
        + 32
    )
    _f_cfg_h = plan_ful["cfg"]
    if _f_cfg_h.loop_kind == "ring4k" and plan_ful["grp_vec"]:
        _p1_s_h, _p1_blk_h = max_num_seqs, max(_f_cfg_h.ring_group_size * _f_cfg_h.max_ring_pages, 1)
    elif sh_grp_ful > 0 and _f_cfg_h.priv_group_size > 1 and _f_cfg_h.priv_blk_pages > 0:
        _p1_s_h, _p1_blk_h = sh_grp_ful, _f_cfg_h.priv_group_size * _f_cfg_h.priv_blk_pages
    else:
        _p1_s_h, _p1_blk_h = 0, 0
    if (not has_quest_ful) and (_p1_blk_h > 0):
        _need_p1_smem = 2 + max_slots + 4 * (_p1_s_h + (max_num_seqs * pps_ful) // _p1_blk_h)
        # Wave-161 (dec-rpa-w161, STRICT 0-ULP): Cap _need_p1_smem total SMEM at <=280 KiB (instead
        # of 960 KiB) so large B*pps/_p1_blk_h shapes cannot overflow TPU7x ~320 KiB hardware SMEM
        # (rescues TP=16 BD4 B=512 256K SH32 SMEM spill: 832.3->51.4ms LSH -93.82%/16.2x,
        # 9509.6->195.8ms PR24 -97.94%/48.6x, -972.0KB IMEM; 0 impact on 192K/B=384/SH64/TP=8).
        if (
            (_need_p1_smem > max_smem)
            and ((_live_pg_w + _need_p1_smem + (4 if has_short_any else 0)) * 4 <= 280 * 1024)
        ):
            max_smem = _need_p1_smem
    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        _ENABLE_W148_KN_META_HOIST,
        _swa_hoist_bounds_ok,
    )

    _swa_hoist_w = 2 + 3 * max_num_seqs
    _ful_hoist_w = 2 + 4 * max_num_seqs
    _cur_smem_w = _live_pg_w + max_smem + (4 if has_short_any else 0)
    # Wave-160/162 (dec-rpa-w160/w162, STRICT 0-ULP): Extend use_ful_hoist + use_swa_hoist spill-safely:
    # - w160: TP=16 BD4 SH32 B in (256, 384) when pg_ful_in_hbm=True (-0.91%..-0.97% alone, -1.30% w/
    #   stride=16K; keeps keep_pg_smem=True B=384 84K SH32 untouched to avoid +2703% SMEM spill).
    # - w160: TP=16 BD4 B=512 when pg_ful_in_hbm=True or sh_grp_ful in (0, 32) (-0.41%..-0.55% RG/SH32,
    #   stacking w/ PG1 to -5.31% 64K RG / -6.44% 128K RG / -13.23% SH128 / -13.76% SH256;
    #   excludes near-cliff keep_pg_smem SH64 68K).
    # - w162: TP=8 D2 B=512 RG HBM (pg_ful_in_hbm=True, total SMEM w/ hoist <= 280 KiB to stay
    #   below TPU7x ~320 KiB cliff: 64K -0.52% / +1.5KB, 128K -0.40%, 15/15, 0-ULP; keeps
    #   keep_pg_smem<=56K, 256K near-cliff, and TP=8 B=512 shared* untouched).
    _w160_ful_hoist_bd4 = bool(
        world_size == 16
        and kv_pack_bd4
        and (
            (rows in (256, 384) and sh_grp_ful == 32 and pg_ful_in_hbm)
            or (rows == 512 and (pg_ful_in_hbm or sh_grp_ful in (0, 32)))
        )
    )
    _w162_ful_hoist_d2 = bool(
        world_size == 8
        and kv_pack_dense2
        and rows == 512
        and sh_grp_ful == 0
        and pg_ful_in_hbm
        and ((_cur_smem_w + _ful_hoist_w + _swa_hoist_w) * 4 <= 280 * 1024)
    )
    use_ful_hoist = bool(
        _ENABLE_W148_KN_META_HOIST
        and (not has_quest_ful)
        and (
            (
                (rows <= 384)
                and ((sh_grp_ful == 0) or (rows <= 128) or (max_num_seqs <= sh_grp_ful))
            )
            or _w160_ful_hoist_bd4
            or _w162_ful_hoist_d2
        )
        and ((_cur_smem_w + _ful_hoist_w) * 4 <= 960 * 1024)
    )
    if use_ful_hoist:
        _cur_smem_w += _ful_hoist_w
    use_swa_hoist = bool(
        _ENABLE_W148_KN_META_HOIST
        and (eff_sw_swa is not None)
        and (plan_swa["cfg"].duo_sink_tokens == 0)
        and (not has_quest_swa)
        and _swa_hoist_bounds_ok(eff_sw_swa, page_size_swa, max_num_seqs, 1)
        and (
            (
                (rows <= 384)
                and not (
                    world_size == 8
                    and kv_pack_dense2
                    and rows == 384
                    and (not use_swa_compact)
                    and (not pg_ful_in_hbm)
                    and (max_num_seqs * pps_ful * 4 > 288 * 1024)
                )
            )
            or use_ful_hoist
        )
        and ((_cur_smem_w + _swa_hoist_w) * 4 <= 960 * 1024)
    )
    outer_rpad_meta = [
        smem((max_smem + (4 if has_short_any else 0),), jnp.int32),
        *([sem((max_slots,))] if world_size == 8 else []),
        *(
            ([sem((q_sem_slots,))])
            if (any_quest and (world_size == 8 or max_slots + q_sem_slots > 8))
            else []
        ),
    ]

    hoist_2s_en = bool(
        (not use_3scope)
        and (not st["interpret_mode"])
        and (
            (
                world_size == 8
                and kv_pack_dense2
                and sh_grp_swa == 0
                and (
                    (
                        sh_grp_ful == 0
                        and (
                            pps_ful > 5
                            or (rows == 64 and pps_ful > 0)
                            or (
                                rows == 32
                                and pps_ful > 0
                                and bool(_ful_toks_121 & {"batchfull", "dyn4k", "dyn2k"})
                            )
                        )
                    )
                    or (
                        pps_ful > 5
                        and (
                            (
                                rows == 64
                                and (
                                    (sh_grp_ful == 32)
                                    or (sh_grp_ful in (64, 128) and bool(plan_ful["cfg"].shared_fp8_qkpv))
                                )
                            )
                            or (
                                rows == 128
                                and sh_grp_ful in (64, 128)
                                and (
                                    bool(getattr(st["config"], "lhs_fp8", False))
                                    or (sh_grp_ful == 64 and bool(plan_ful["cfg"].shared_fp8_qkpv))
                                )
                            )
                        )
                    )
                )
            )
            or (
                world_size == 16
                and kv_pack_bd4
                and (
                    (rows == 64 and pps_ful > 5)
                    or (rows == 128 and pps_ful > 0)
                )
            )
        )
    )
    eff_rope_swa = bool(has_rope_any) if swa_has_rope is None else bool(swa_has_rope)
    eff_rope_ful = bool(has_rope_any) if ful_has_rope is None else bool(ful_has_rope)
    need_dyn_cs = bool(has_rope_any) and (
        swa_has_rope is None
        or ful_has_rope is None
        or ((use_3scope or hoist_2s_en) and (eff_rope_swa != eff_rope_ful))
    )
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        _run_chip_b2_vmem_core as _kn_b2_core,
    )
    alloc_eff_cs = bool(
        need_dyn_cs and ("rope_active" not in inspect.signature(_kn_b2_core).parameters)
    )
    cs_vmem_shape = (vmem((rows, 2, 128), jnp.float32),) if alloc_eff_cs else ()
    pg_hbm_outer = (
        (smem((2 * max_pg_stride,), jnp.int32), smem((4,), jnp.int32), sem((1,)))
        if any_pg_hbm
        else ()
    )
    swa_compact_outer = (
        (smem((max_num_seqs * swa_compact_w_pg,), jnp.int32),)
        if use_swa_compact
        else ()
    )
    swa_hoist_outer = (
        (smem((2 + 3 * max_num_seqs,), jnp.int32),)
        if use_swa_hoist
        else ()
    )
    ful_hoist_outer = (
        (smem((2 + 4 * max_num_seqs,), jnp.int32),)
        if use_ful_hoist
        else ()
    )
    def _mk_kn_extra_outer(scope_kv: bool) -> tuple:
        return (
            vmem((1, int(vecs_stack.shape[2])), jnp.float32),  # vecs_vmem (1, v_cols)
            vmem((1, _E_TOTAL), jnp.float32),  # bias_vmem (1, 256)
            *(
                ()
                if scope_kv
                else (vmem((rows, 1, 4, 128), jnp.float8_e4m3fn),)  # kv_stage_vmem
            ),
            sem((1,)),  # kv_out_sem
            *cs_vmem_shape,
            *pg_hbm_outer,
            *swa_compact_outer,
            *swa_hoist_outer,
            *ful_hoist_outer,
        )

    scoped_b3_wpre_shape = None
    scoped_b3_w1_shape = None
    scoped_b3_w1_outer_idx = -1
    if use_3scope:
        def _need_b3_split(plan_d, phys_rows: int, kv_dtype) -> bool:
            cfg_p = plan_d["cfg"]
            bkv_b = (
                cfg_p.num_slots * plan_d["slot_pg"] * phys_rows
                * (4 * 128 * jnp.dtype(kv_dtype).itemsize)
            )
            if kv_pack_bd4:
                return bool(
                    (bkv_b > 24 * 1024**2)
                    or (bkv_b > 20 * 1024**2 and (rows == 256 or (rows == 512 and (_is_w4a8_swa or final_norm_only_last))))
                )
            tp8_lim = (
                15
                if (
                    st["next_in_fp8_act_scale"] is not None
                    and w_qkv_stack.dtype == jnp.float8_e4m3fn
                    and w_gate_stack.dtype == jnp.float8_e4m3fn
                )
                else 12
            )
            tp8_eff_lim = 20 if (rows <= 128 and st["next_in_fp8_act_scale"] is not None) else tp8_lim
            return bkv_b > (20 if world_size == 16 else (9 if rows >= 512 else tp8_eff_lim)) * 1024**2

        split_b2_rpad_swa = _need_b3_split(plan_swa, phys_swa, kv_swa_bundle.dtype)
        split_b2_rpad_ful = _need_b3_split(plan_ful, phys_ful, kv_full_bundle.dtype)
        if (
            world_size == 16
            and kv_pack_bd4
            and rows == 256
            and sh_grp_ful == 256
            and (
                (
                    pps_ful >= 200
                    and plan_ful["cfg"].shared_fp8_qkpv
                    and plan_ful["cfg"].chunk_sz == 8192
                    and plan_ful["cfg"].sh_sub_chunk == 4096
                )
                or (
                    (not (plan_ful["cfg"].shared_fp8_qkpv or plan_ful["cfg"].shared_fp8_pv_only))
                    and plan_ful["cfg"].chunk_sz == 16384
                    and plan_ful["cfg"].num_slots >= 4
                )
            )
        ):
            split_b2_rpad_ful = True
        if (
            world_size == 8
            and kv_pack_dense2
            and rows == 256
            and (
                sh_grp_ful == 256
                or (sh_grp_ful in (32, 64, 128) and plan_ful["cfg"].chunk_sz >= 4096)
            )
            and bool(plan_ful["cfg"].shared_fp8_qkpv)
            and (st["config"].tile_m < 128)
        ):
            # Wave-137/159 (STRICT 0-ULP): demote promote_tp8_b3_hoist -> promote_tp8_b3_scoped on
            # TP=8 B=256 SH32/64/128/256 shfp8 (c>=4096 s=3 has 10..12 MiB bkv <= 12 MiB + 10.3..10.9
            # MiB spills) so 18 MiB w_pre+w_qkv+w_gate is scoped to Scope-3 instead of colliding with
            # Scope-2 RPAd (rescues 69.08M SH32, 72.67..72.70M SH64, 78.90M SH256 > 63.94M VMEM OOM;
            # zero effect when s>=4 already sets split_b2_rpad_ful=True).
            split_b2_rpad_ful = True
        if (
            world_size == 8
            and kv_pack_dense2
            and rows == 384
            and split_b2_rpad_ful
            and (not split_b2_rpad_swa)
            and plan_swa["cfg"].loop_kind == "swabatch"
            and plan_swa["cfg"].swabatch_group_size >= 8
            and plan_swa["cfg"].num_slots >= 3
        ):
            split_b2_rpad_swa = True
        promote_tp8_b3_hoist = (
            (not st["step_b3_hoist_w_pre"])
            and (rows <= 256)
            and (not split_b2_rpad_swa)
            and (not split_b2_rpad_ful)
            and (
                (st["config"].tile_m < 128)
                or (
                    world_size == 8
                    and rows == 256
                    and (not _is_w4a8_swa)
                    and max(pps_swa, pps_ful) <= 10
                    and sh_grp_swa == 0
                    and sh_grp_ful == 0
                )
            )
            and (w_pre_stack.dtype == w_qkv_stack.dtype == w_gate_stack.dtype)
        )
        promote_tp8_b3_scoped = (
            (not st["step_b3_hoist_w_pre"])
            and (not promote_tp8_b3_hoist)
            and (rows <= 256)
            and (split_b2_rpad_swa or split_b2_rpad_ful)
            and (st["config"].tile_m < 128)
            and (w_pre_stack.dtype == w_qkv_stack.dtype == w_gate_stack.dtype)
        )
        promote_tp8_b3_scoped_qkv = (
            (not st["step_b3_hoist_w_pre"])
            and (not promote_tp8_b3_hoist)
            and (not promote_tp8_b3_scoped)
            and (world_size == 8)
            and kv_pack_dense2
            and (rows == 256)
            and _is_w4a8_swa
            and (sh_grp_ful == 0)
            and split_b2_rpad_ful
            and (not split_b2_rpad_swa)
            and ((pps_ful < 64) or (pps_ful >= 400))
            and (w_pre_stack.dtype == w_qkv_stack.dtype)
        )
        if promote_tp8_b3_hoist:
            n_mo_b3 = st["step_b3_n_moe_outer"]
            w_pre_cols_b3 = max(pre_cols, qkv_cols + gate_cols)
            b3_outer_base = (
                *st["step_b3_outer_scratch"][:n_mo_b3],
                vmem((st["hidden"], w_pre_cols_b3), w_pre_stack.dtype),
                *st["step_b3_outer_scratch"][n_mo_b3:],
            )
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"][1:]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"][:-2]
            eff_b3_hoist_w_pre = True
            eff_b3_hoist_w_gate = True
        elif promote_tp8_b3_scoped:
            w_pre_cols_b3 = max(pre_cols, qkv_cols + gate_cols)
            scoped_b3_wpre_shape = vmem((st["hidden"], w_pre_cols_b3), w_pre_stack.dtype)
            b3_outer_base = tuple(st["step_b3_outer_scratch"])
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"][1:]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"][:-2]
            eff_b3_hoist_w_pre = True
            eff_b3_hoist_w_gate = True
        elif promote_tp8_b3_scoped_qkv:
            # Wave-127 (0-ULP): hoist 16 MiB w_pre+w_qkv into scoped_b3_wpre_shape on TP=8 D2 B=256
            # 8K/16K W4A8 (keeping w_gate in Scope-3) to overlap w_qkv DMA with MoE RS (-261..-283us, -2KB).
            w_pre_cols_b3 = max(pre_cols, qkv_cols)
            scoped_b3_wpre_shape = vmem((st["hidden"], w_pre_cols_b3), w_pre_stack.dtype)
            b3_outer_base = tuple(st["step_b3_outer_scratch"])
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"][1:]
            eff_b3_scope3_shapes = (
                st["step_b3_scope3_shapes"][:-2] + (st["step_b3_scope3_shapes"][-1],)
            )
            eff_b3_hoist_w_pre = True
            eff_b3_hoist_w_gate = False
        elif (
            st["step_b3_hoist_w_pre"]
            and (split_b2_rpad_swa or split_b2_rpad_ful)
            and (st["step_b3_n_moe_outer"] < len(st["step_b3_outer_scratch"]))
            and getattr(st["step_b3_outer_scratch"][st["step_b3_n_moe_outer"]], "shape", (None,))[0]
            == st["hidden"]
        ):
            # Wave-124: demote hoisted 16 MiB w_pre into scoped_b3_wpre_shape when FULL RPAd is split,
            # preserving B1/MoE/B2/SWA weight hoisting while freeing 16 MiB VMEM during FULL RPAd.
            n_mo_b3 = st["step_b3_n_moe_outer"]
            scoped_b3_wpre_shape = st["step_b3_outer_scratch"][n_mo_b3]
            b3_outer_base = (
                *st["step_b3_outer_scratch"][:n_mo_b3],
                *st["step_b3_outer_scratch"][n_mo_b3 + 1 :],
            )
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"]
            eff_b3_hoist_w_pre = True
            eff_b3_hoist_w_gate = bool(st["step_b3_hoist_w_gate"])
        else:
            b3_outer_base = tuple(st["step_b3_outer_scratch"])
            eff_b3_scope1_shapes = st["step_b3_scope1_shapes"]
            eff_b3_scope3_shapes = st["step_b3_scope3_shapes"]
            eff_b3_hoist_w_pre = bool(st["step_b3_hoist_w_pre"])
            eff_b3_hoist_w_gate = bool(st["step_b3_hoist_w_gate"])
        eff_b3_s12_shapes = st["step_b3_s12_shapes"]
        b1_supports_fp4 = "pre_exp_fp4_act_scale" in inspect.signature(_run_chip_b1_vmem_core).parameters
        moe_supports_fp4 = (
            "x_3d_fp4_scale" in inspect.signature(run_muse_sparse_experts_and_rs_from_vmem).parameters
        )
        eff_pre_exp_fp4_scale = (
            float(pre_exp_fp4_act_scale)
            if (
                pre_exp_fp4_act_scale is not None
                and float(pre_exp_fp4_act_scale) > 0.0
                and b1_supports_fp4
                and moe_supports_fp4
                and (st["config"].row_mode != "dense")
                and (not pre_exp_scale_input)
                and st["hidden"] == 8192
                and st["r_pair"] >= 16
            )
            else None
        )
        if eff_pre_exp_fp4_scale is not None:
            eff_b3_s12_shapes = tuple(
                vmem((rows, _H // 1024, 128), jnp.int32)
                if (
                    getattr(sp, "shape", None) in ((rows, 32, 128), (rows, _H // 512, 128))
                    and getattr(sp, "dtype", None) in (jnp.bfloat16, jnp.int32)
                )
                else sp
                for sp in eff_b3_s12_shapes
            )
        has_w1_8m_outer = any(
            getattr(sp, "shape", None) == (2, 512, 4096)
            and getattr(sp, "dtype", None) == jnp.uint32
            for sp in b3_outer_base[: st["step_b3_n_moe_outer"]]
        )
        has_w2_8m_s12 = any(
            getattr(sp, "shape", None) == (512, 4096)
            and getattr(sp, "dtype", None) == jnp.uint32
            for sp in eff_b3_s12_shapes
        )
        # w1_nobar: TP=16 (o_in=512, 2*rows<=1024) reuses dead outer w1_buf[1] (8 MiB);
        # TP=8 (o_in=1024, r_pair>=16 -> use_xy=True) uses compact outer send/mate buffers
        # ((rows, 2048) + (rows, 1024) bf16 = 1.5/2.25 MiB at B=256/384) and quiescent rs1_send/recv.
        outer_b1_nobar_tp16 = bool(
            (world_size == 16)
            and st["sharded_moe_in"]
            and (not st["interpret_mode"])
            and is_tp2_wo_kn
            and (o_in == 512)
            and (st["hidden"] == 8192)
            and has_w1_8m_outer
            and (rows >= 256)
            and (2 * rows <= 1024)
        )
        outer_b1_nobar_tp8 = bool(
            (world_size == 8)
            and st["sharded_moe_in"]
            and (not st["interpret_mode"])
            and is_tp2_wo_kn
            and (o_in == 1024)
            and (st["hidden"] == 8192)
            and (st["r_pair"] >= 16)
        )
        outer_b1_nobar = outer_b1_nobar_tp16 or outer_b1_nobar_tp8
        outer_b1_nobar_2s = False
        alias_b3_rs2_b_unused = False
        alias_b3_my_p_in_w1 = False
        _b1_pre_n_s1 = 1 if eff_b3_hoist_w_pre else 2
        outer_b1_nobar_b128 = bool(
            (world_size == 16)
            and (rows == 128)
            and st["sharded_moe_in"]
            and (not st["interpret_mode"])
            and (not is_tp2_wo_kn)
            and (not st["alias_b3_s1_in_w1"])
            and (not outer_b1_nobar)
            and has_w1_8m_outer
            and (st["hidden"] == 8192)
            and (_b1_pre_n_s1 + 7 <= len(eff_b3_scope1_shapes))
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1 + 2], "shape", None) == (rows, st["hidden"] // 2)
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1 + 2], "dtype", None) == jnp.bfloat16
        )
        if outer_b1_nobar_b128:
            eff_b3_scope1_shapes = (
                eff_b3_scope1_shapes[: _b1_pre_n_s1 + 2]
                + eff_b3_scope1_shapes[_b1_pre_n_s1 + 7 :]
            )
        alias_b3_s1_tp16_b128 = bool(
            (world_size == 16)
            and (rows == 128)
            and (not st["interpret_mode"])
            and (not st["alias_b3_s1_in_w1"])
            and (not outer_b1_nobar)
            and (not outer_b1_nobar_b128)
            and (_b1_pre_n_s1 + 1 < len(eff_b3_scope1_shapes))
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1], "shape", None) == (rows, st["hidden"] // 2)
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1], "dtype", None) == jnp.bfloat16
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1 + 1], "shape", None) == (rows, st["hidden"] // 2)
            and getattr(eff_b3_scope1_shapes[_b1_pre_n_s1 + 1], "dtype", None) == jnp.bfloat16
        )
        if alias_b3_s1_tp16_b128:
            eff_b3_scope1_shapes = (
                eff_b3_scope1_shapes[:_b1_pre_n_s1]
                + (vmem((rows, st["hidden"]), jnp.bfloat16),)
                + eff_b3_scope1_shapes[_b1_pre_n_s1 + 2 :]
            )
        if outer_b1_nobar and (not st["alias_b3_s1_in_w1"]):
            b1_pre_n = 1 if eff_b3_hoist_w_pre else 2
            use_tp8_own_in_w1 = bool(
                outer_b1_nobar_tp8
                and has_w2_8m_s12
                and (rows >= 512)
                and (2 * st["r_pair"] <= 1024)
            )
            if use_tp8_own_in_w1:
                eff_b3_scope1_shapes = (
                    eff_b3_scope1_shapes[:b1_pre_n]
                    + eff_b3_scope1_shapes[b1_pre_n + 6 :]
                )
                rs2_b_idx = b1_pre_n
            else:
                eff_b3_scope1_shapes = (
                    eff_b3_scope1_shapes[:b1_pre_n]
                    + (pltpu.VMEM((2 * st["r_pair"], 4096), jnp.bfloat16),)
                    + eff_b3_scope1_shapes[b1_pre_n + 6 :]
                )
                rs2_b_idx = b1_pre_n + 1
            if (
                outer_b1_nobar_tp8
                and is_tp2_wo_kn
                and (not st["interpret_mode"])
                and rs2_b_idx < len(eff_b3_scope1_shapes)
                and eff_b3_scope1_shapes[rs2_b_idx].shape == (st["r_pair"], st["hidden"] // 4)
                and eff_b3_scope1_shapes[rs2_b_idx].dtype == jnp.bfloat16
            ):
                eff_b3_scope1_shapes = (
                    eff_b3_scope1_shapes[:rs2_b_idx]
                    + eff_b3_scope1_shapes[rs2_b_idx + 1 :]
                )
                alias_b3_rs2_b_unused = True
                my_p_idx = rs2_b_idx
            else:
                my_p_idx = rs2_b_idx + 1
            if (
                use_tp8_own_in_w1
                and (4 * st["r_pair"] <= 1024)
                and my_p_idx < len(eff_b3_scope1_shapes)
                and eff_b3_scope1_shapes[my_p_idx].shape == (st["r_pair"], st["hidden"] // 2)
                and eff_b3_scope1_shapes[my_p_idx].dtype == jnp.bfloat16
            ):
                eff_b3_scope1_shapes = (
                    eff_b3_scope1_shapes[:my_p_idx]
                    + eff_b3_scope1_shapes[my_p_idx + 1 :]
                )
                alias_b3_my_p_in_w1 = True
        alias_b3_pre_my_in_w1 = bool(
            outer_b1_nobar_tp8
            and has_w2_8m_s12
            and (rows >= 512)
            and (not st["alias_b3_s1_in_w1"])
            and (3 * st["r_pair"] <= 1024)
            and (pre_cols <= 4096)
            and (pre_cols % 128 == 0)
            and (len(eff_b3_scope1_shapes) >= 2)
            and eff_b3_scope1_shapes[-2].shape == (st["r_pair"], pre_cols)
            and eff_b3_scope1_shapes[-2].dtype == jnp.bfloat16
            and eff_b3_scope1_shapes[-1].shape == (st["r_pair"], 128)
        )
        if alias_b3_pre_my_in_w1:
            eff_b3_scope1_shapes = eff_b3_scope1_shapes[:-2] + (eff_b3_scope1_shapes[-1],)
        _bkv_ful_b_124 = (
            plan_ful["cfg"].num_slots
            * plan_ful["slot_pg"]
            * phys_ful
            * (4 * 128 * jnp.dtype(kv_full_bundle.dtype).itemsize)
        )
        alias_b1_tp8_in_w2 = bool(
            outer_b1_nobar_tp8
            and (not eff_tp2_wo_fp8_a2a)
            and has_w2_8m_s12
            and (not st["alias_b3_s1_in_w1"])
            and (rows >= 512)
            and (4 * st["r_pair"] + rows <= 1024)
            and (2 * o_in <= 4096)
            and (
                (_bkv_ful_b_124 > 20 * 1024**2)
                or (sh_grp_ful >= 128 and plan_ful["slot_pg"] >= 32)
                or (
                    sh_grp_ful == 64
                    and plan_ful["slot_pg"] >= 32
                    and plan_ful["cfg"].num_slots >= 4
                )
            )
        )
        if (
            (
                world_size == 16
                and kv_pack_bd4
                and rows >= 512
                and split_b2_rpad_ful
                and (not split_b2_rpad_swa)
                and (_bkv_ful_b_124 > 24 * 1024**2)
            )
            or (
                world_size == 8
                and kv_pack_dense2
                and (
                    rows >= 512
                    or (rows in (256, 384) and sh_grp_ful <= 128)
                )
                and split_b2_rpad_ful
                and plan_ful["cfg"].num_slots >= 4
            )
        ) and has_w1_8m_outer:
            # Wave-125: demote outer 16 MiB w1_buf into scoped_b3_w1_shape during split FULL RPAd
            # on TP=16 BD4 B>=512 (>24 MiB bkv), freeing 16 MiB VMEM to unlock c32768 s=5 g=2 + ob2=True (0-ULP).
            for _wi_125, _sp_125 in enumerate(b3_outer_base[: st["step_b3_n_moe_outer"]]):
                if (
                    getattr(_sp_125, "shape", None) == (2, 512, 4096)
                    and getattr(_sp_125, "dtype", None) == jnp.uint32
                ):
                    scoped_b3_w1_shape = _sp_125
                    scoped_b3_w1_outer_idx = _wi_125
                    b3_outer_base = b3_outer_base[:_wi_125] + b3_outer_base[_wi_125 + 1 :]
                    break
        b1_tp8_outer = (
            (vmem((rows, o_in), jnp.bfloat16), vmem((rows, o_in), jnp.bfloat16))
            if (outer_b1_nobar_tp8 and (not alias_b1_tp8_in_w2))
            else ()
        )
        max_slot_pg_ob2 = (
            40
            if (
                world_size == 8
                and rows > 256
                and max(plan_swa["cfg"].num_slots, plan_ful["cfg"].num_slots) <= 3
            )
            else (20 if (world_size == 8 and rows > 256) else 128)
        )
        outer_b2_nobar = (
            (world_size in (8, 16))
            and (not st["interpret_mode"])
            and (
                ((world_size == 16) and (rows <= 256) and (st["config"].tile_m < 128))
                or (
                    (rows <= (384 if world_size == 8 else 512))
                    and (st["next_in_fp8_act_scale"] is not None)
                    and (st["num_replicas"] <= 8)
                    and (max(plan_swa["slot_pg"], plan_ful["slot_pg"]) <= max_slot_pg_ob2)
                    and (not any_quest)
                    and (
                        (world_size == 8 and (not kv_pack_bd4))
                        or (
                            kv_pack_bd4
                            and (not split_b2_rpad_swa)
                            and (
                                (scoped_b3_w1_shape is not None)
                                or (not (rows >= 512 and _bkv_ful_b_124 > 24 * 1024**2))
                            )
                        )
                        or ((not split_b2_rpad_swa) and (not split_b2_rpad_ful))
                    )
                    and (st["config"].tile_m <= 128)
                )
            )
        )
        b3_s3_outer_ici = ()
        alias_b3_s3_moe_in_ffn = bool(
            (
                (world_size == 8)
                or (
                    world_size == 16
                    and rows == 512
                    and (not _is_w4a8_swa)
                    and plan_ful["cfg"].num_slots == 3
                    and plan_ful["slot_pg"] >= 128
                )
            )
            and (not st["interpret_mode"])
            and st["sharded_moe_in"]
            and (st["hidden"] == 8192)
            and (st["r_pair"] >= 48)
        )
        if outer_b2_nobar:
            b3_s3_outer_ici = (
                eff_b3_scope3_shapes[0],
                eff_b3_scope3_shapes[3],
                eff_b3_scope3_shapes[5],
            )
            eff_b3_scope3_shapes = (
                (eff_b3_scope3_shapes[1], eff_b3_scope3_shapes[4], *eff_b3_scope3_shapes[6:])
                if alias_b3_s3_moe_in_ffn
                else (
                    eff_b3_scope3_shapes[1],
                    eff_b3_scope3_shapes[2],
                    eff_b3_scope3_shapes[4],
                    *eff_b3_scope3_shapes[6:],
                )
            )
        elif alias_b3_s3_moe_in_ffn:
            # TP=8 B2(r_pair>=48) consumes moe_full_b2+mate_tok_b2 before post_pair_full (ffn_p_b2).
            eff_b3_scope3_shapes = eff_b3_scope3_shapes[:2] + eff_b3_scope3_shapes[4:]
        scope_b3_kv_stage = bool((scoped_b3_wpre_shape is None) and (scoped_b3_w1_shape is None))
        kn_extra_outer = _mk_kn_extra_outer(scope_b3_kv_stage)
        split_kn_outer = plan_swa["scope2_shapes"][:2] if (split_b2_rpad_swa or split_b2_rpad_ful) else ()
        outer_scratch = (
            *b3_outer_base,
            *outer_rpad_meta,
            *kn_extra_outer,
            *split_kn_outer,
            *b3_s3_outer_ici,
            *b1_tp8_outer,
        )
        eff_defer_b2 = False
        b2_weight_shapes = ()
        eff_scope1_shapes = ()
        eff_scope2_swa = plan_swa["scope2_shapes"]
        eff_scope2_ful = plan_ful["scope2_shapes"]
        outer_2s_l2 = False
        scoped_2s_l2 = False
        b2_ni_shape = ()
    else:
        outer_b1_nobar = False
        outer_b1_nobar_tp8 = False
        outer_b1_nobar_b128 = False
        _has_w1_8m_2s = any(
            getattr(sp, "shape", None) == (2, 512, 4096)
            and getattr(sp, "dtype", None) == jnp.uint32
            for sp in st["step_c_outer_scratch"][: st["step_c_n_moe_outer"]]
        )
        outer_b1_nobar_2s = False
        alias_b1_tp8_in_w2 = False
        alias_b3_rs2_b_unused = False
        alias_b3_pre_my_in_w1 = False
        alias_b3_my_p_in_w1 = False
        scope_b3_kv_stage = False
        kn_extra_outer = _mk_kn_extra_outer(False)
        alias_b3_s3_moe_in_ffn = False
        alias_b3_s1_tp16_b128 = False
        outer_b2_nobar = False
        scoped_2s_l2 = bool(st["scoped_2s_l2"])
        b2_ni_shape = st["scoped_2s_l2_next_in_shape"]
        has_shared_any = (sh_grp_swa > 0) or (sh_grp_ful > 0)
        bkv_bytes_swa = (
            plan_swa["cfg"].num_slots * plan_swa["slot_pg"] * phys_swa
            * (4 * 128 * jnp.dtype(kv_swa_bundle.dtype).itemsize)
        )
        bkv_bytes_ful = (
            plan_ful["cfg"].num_slots * plan_ful["slot_pg"] * phys_ful
            * (4 * 128 * jnp.dtype(kv_full_bundle.dtype).itemsize)
        )
        sh_bkv_bytes = max(
            bkv_bytes_swa if sh_grp_swa > 0 else 0,
            bkv_bytes_ful if sh_grp_ful > 0 else 0,
        )
        bkv_bytes_max = max(bkv_bytes_swa, bkv_bytes_ful)
        auto_defer_b2 = (
            (
                (world_size == 8)
                and (bkv_bytes_max <= 20 * 1024**2)
                and (
                    (has_shared_any and ((not kv_pack_dense2) or (sh_bkv_bytes > 6 * 1024**2) or any_quest))
                    or (
                        rows in (32, 64)
                        and kv_pack_dense2
                        and (not has_shared_any)
                        and (not any_quest)
                        and (bkv_bytes_max <= 16 * 1024**2)
                    )
                )
            )
            or (
                (world_size == 16)
                and (rows == 64)
                and (not any_quest)
            )
        )
        eff_defer_b2 = False if (world_size == 16 and rows == 128 and bool(getattr(st["config"], "lhs_fp8", False))) else (not st["interpret_mode"]) and (
            auto_defer_b2 if defer_b2_weights is None else bool(defer_b2_weights)
        )
        split_2s = (
            (not eff_defer_b2)
            and (not st["interpret_mode"])
            and (world_size == 8)
            and (
                (has_shared_any and ((not kv_pack_dense2) or (sh_bkv_bytes > 6 * 1024**2)))
                or ((not has_shared_any) and kv_pack_dense2 and (bkv_bytes_max > 16 * 1024**2))
            )
        )
        split_b2_rpad_swa = split_2s
        split_b2_rpad_ful = split_2s
        outer_2s_l2 = (
            scoped_2s_l2
            and (not split_2s)
            and (not st["interpret_mode"])
            and (bkv_bytes_max <= (16 if eff_defer_b2 else 20) * 1024**2)
        )
        eff_ni_s2 = (
            b2_ni_shape
            if (scoped_2s_l2 and not outer_2s_l2 and not st["interpret_mode"])
            else ()
        )
        b2_weight_shapes = (
            (
                vmem((st["hidden"], qkv_cols), w_qkv_stack.dtype),
                vmem((st["hidden"], gate_cols), w_gate_stack.dtype),
                *eff_ni_s2,
            )
            if (eff_defer_b2 or split_2s)
            else ()
        )
        eff_b3_s12_shapes = st["step_b3_s12_shapes"]
        eff_pre_exp_fp4_scale = None
        eff_b3_scope1_shapes = eff_b3_scope3_shapes = ()
        eff_b3_hoist_w_pre = eff_b3_hoist_w_gate = False
        if split_2s or eff_defer_b2:
            wb_idx = st["step_c_n_moe_outer"]
            outer_base = (
                st["step_c_outer_scratch"][:wb_idx]
                + st["step_c_outer_scratch"][wb_idx + 1 :]
            )
            eff_scope1_shapes = (
                *st["step_c_scope1_shapes"],
                vmem((st["hidden"], pre_cols), w_pre_stack.dtype),
            )
            if split_2s:
                eff_scope2_swa = plan_swa["scope2_shapes"]
                eff_scope2_ful = plan_ful["scope2_shapes"]
                outer_scratch = (
                    *outer_base,
                    *outer_rpad_meta,
                    *kn_extra_outer,
                    vmem((rows, 16, 128), jnp.bfloat16),
                    vmem((rows, o_in), jnp.bfloat16),
                )
            else:
                eff_scope2_swa = plan_swa["scope2_shapes"]
                eff_scope2_ful = plan_ful["scope2_shapes"]
                outer_scratch = (
                    *outer_base,
                    *outer_rpad_meta,
                    *kn_extra_outer,
                    *(b2_ni_shape if outer_2s_l2 else ()),
                )
        else:
            eff_scope1_shapes = st["step_c_scope1_shapes"]
            eff_scope2_swa = (*plan_swa["scope2_shapes"], *eff_ni_s2)
            eff_scope2_ful = (*plan_ful["scope2_shapes"], *eff_ni_s2)
            outer_scratch = (
                *st["step_c_outer_scratch"],
                *outer_rpad_meta,
                *kn_extra_outer,
                *(b2_ni_shape if outer_2s_l2 else ()),
            )
        outer_b1_nobar_2s = bool(
            (world_size in (8, 16))
            and (not st["interpret_mode"])
            and (not is_tp2_wo_kn)
            and (
                (world_size == 16 and rows in (64, 128) and _has_w1_8m_2s)
                or (
                    world_size == 8
                    and rows == 64
                    and eff_defer_b2
                    and (not split_2s)
                )
            )
            and (st["hidden"] == 8192)
        )

    if outer_b1_nobar_2s and ((not st["sharded_moe_in"]) or (world_size == 8)):
        outer_scratch = (
            *outer_scratch,
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
        )
    if outer_b1_nobar_2s and (eff_defer_b2 or split_2s) and (world_size == 8):
        outer_scratch = (
            *outer_scratch,
            vmem((rows, st["hidden"] // 2), jnp.bfloat16),
        )
    if outer_b1_nobar_2s and ((st["r_pair"] == 8) or ((world_size == 8) and eff_defer_b2)):
        _h_rs = st["hidden"] // 2
        if st["r_pair"] == 8:
            outer_scratch = (
                *outer_scratch,
                vmem((32, _h_rs), jnp.bfloat16),
                vmem((16, _h_rs), jnp.bfloat16),
                vmem((8, _h_rs), jnp.bfloat16),
                vmem((8, _h_rs), jnp.bfloat16),
            )
        else:
            _rp_rs = st["r_pair"]
            _q_rs = _h_rs // 2
            outer_scratch = (
                *outer_scratch,
                vmem((2 * _rp_rs, _q_rs), jnp.bfloat16),
                vmem((2 * _rp_rs, _q_rs), jnp.bfloat16),
                vmem((_rp_rs, _q_rs), jnp.bfloat16),
                vmem((_rp_rs, _q_rs), jnp.bfloat16),
            )
    num_rep = st["num_replicas"]
    has_rep_lid = bool(
        num_rep > 0 and replica_meta_stack is not None and int(replica_meta_stack.shape[1]) >= 5
    )
    has_spec = spec_home_slot_stack is not None
    has_fp = free_params_stack is not None
    scalar_args = [
        jnp.atleast_1d(rank).astype(jnp.int32),
        layer_meta_smem_cast(layer_meta_i32),
    ]
    if num_rep > 0:
        # Keep rep_meta_stack 4-row in PrefetchScalarGridSpec and pass row 4 as 1D (K,)
        # to avoid TPU7x SMEM/IMEM bloat (+526..+734 KB) on B=128 256K.
        scalar_args.append(replica_meta_stack[:, :4, :])
    if has_rep_lid:
        scalar_args.append(replica_meta_stack[:, 4, 0])
    if has_spec:
        # Keep (K, 1) so spec_slot_stack.at[post_li] stays a 1D (1,) ref for spec_slot_ref[0].
        scalar_args.append(spec_home_slot_stack.reshape(-1, 1).astype(jnp.int32))
    if has_fp:
        scalar_args.append(free_params_stack.astype(jnp.float32))
    scalar_args.extend([
        kv_lens,
        *([] if pg_swa_input_hbm else [page_indices_swa]),
        *([] if pg_ful_in_hbm else [page_indices_full]),
        cu_q_lens, cu_kv_lens, distribution_swa, distribution_full,
    ])

    use_cs = bool(has_rope_any)
    in_specs = (
        ((h_sp,) if l0_attn_first else (h_sp, h_sp))
        + ((v_sp,) if use_cs else ())
        + (h_sp,) * 13  # wo, w_pre, w_rtr, w1, s1, w2, s2, w_post, w_qkv, w_gate, vecs, kv_swa, kv_ful
        + ((h_sp,) * 4 if num_rep > 0 else ())
        + ((h_sp,) if pg_swa_input_hbm else ())
        + ((h_sp,) if pg_ful_in_hbm else ())
        + ((h_sp,) if any_quest else ())
        + ((h_sp, h_sp) if fuse_lm_head_argmax else ())
    )
    hbm_tensors = (
        wo_stack, w_pre_stack, w_rtr_stack, w1_stack, s1_stack, w2_stack, s2_stack,
        w_post_stack, w_qkv_stack, w_gate_stack, vecs_stack.astype(jnp.float32),
        kv_swa_bundle, kv_full_bundle,
    ) + (
        (rep_w1_stack, rep_s1_stack, rep_w2_stack, rep_s2_stack) if num_rep > 0 else ()
    ) + (
        (page_indices_swa,) if pg_swa_input_hbm else ()
    ) + (
        (page_indices_full,) if pg_ful_in_hbm else ()
    )
    if not interpret:
        hbm_tensors = tuple(pltpu.with_memory_space_constraint(t, hbm) for t in hbm_tensors)
    quest_args = (
        (k_summary_full if interpret else pltpu.with_memory_space_constraint(k_summary_full, hbm),)
        if any_quest
        else ()
    )
    lmh_eff_tn = int(lmh_tn)
    lmh_bm_mxu = 0
    lmh_use_vreg_carry = False
    lmh_vmem_shapes: tuple = ()
    lmh_sem_shapes: tuple = ()
    lmh_args: tuple = ()
    if fuse_lm_head_argmax:
        from sglang_tpu.kernels.fp8_lm_head_fused import (
            fp8_lm_head_argmax_pack_rows,
            fp8_lm_head_argmax_scratch_shapes,
        )

        lmh_vp = int(lmh_w8k.shape[1])
        (
            lmh_eff_tn,
            lmh_bm_mxu,
            lmh_use_vreg_carry,
            lmh_vmem_shapes_list,
            lmh_sem_shapes_list,
        ) = fp8_lm_head_argmax_scratch_shapes(
            b_pad=rows,
            h=int(st["hidden"]),
            vp=lmh_vp,
            world_size=world_size,
            tn=int(lmh_tn),
            include_scale_vmem=True,
        )
        lmh_vmem_shapes = tuple(lmh_vmem_shapes_list)
        lmh_sem_shapes = tuple(lmh_sem_shapes_list)
        _lmh_sc = lmh_scale.reshape(1, lmh_vp).astype(jnp.float32)
        lmh_args = (
            (lmh_w8k, _lmh_sc)
            if interpret
            else (
                pltpu.with_memory_space_constraint(lmh_w8k, hbm),
                pltpu.with_memory_space_constraint(_lmh_sc, hbm),
            )
        )
    call_args = (
        *scalar_args,
        stream_chip.astype(jnp.float32),
        *((gated_attn.astype(jnp.bfloat16),) if not l0_attn_first else ()),
        *([cos_sin_step] if use_cs else []),
        *hbm_tensors,
        *quest_args,
        *lmh_args,
    )

    _kv_out_k = (k_layers - 1) if final_norm_only_last else k_layers
    _fnorm_s3 = (
        (
            vmem((stream_chip.shape[0], _H), jnp.bfloat16),
            vmem((rows // world_size, _H), jnp.bfloat16),
            vmem((stream_chip.shape[0], 4096), jnp.bfloat16),
            vmem((stream_chip.shape[0], 4096), jnp.bfloat16),
            vmem((stream_chip.shape[0], st["hidden"]), jnp.bfloat16),
            vmem((rows, st["hidden"]), jnp.bfloat16),
        )
        if (final_norm_only_last and use_3scope)
        else ()
    )
    _fnorm_2s = (vmem((rows, st["hidden"]), jnp.bfloat16),) if (final_norm_only_last and (not use_3scope)) else ()
    if final_norm_only_last:
        if fuse_lm_head_argmax:
            _lmh_pr = fp8_lm_head_argmax_pack_rows(rows)
            out_shape = (
                jax.ShapeDtypeStruct((_lmh_pr, 128), jnp.float32),
                jax.ShapeDtypeStruct((_lmh_pr, 128), jnp.int32),
                pltpu.HBM((_kv_out_k, rows, 1, 4, 128), jnp.float8_e4m3fn)
                if not interpret
                else jax.ShapeDtypeStruct((_kv_out_k, rows, 1, 4, 128), jnp.float8_e4m3fn),
            )
            out_specs = (v_sp, v_sp, h_sp)
        else:
            out_shape = (
                jax.ShapeDtypeStruct((rows, st["hidden"]), jnp.bfloat16),
                pltpu.HBM((_kv_out_k, rows, 1, 4, 128), jnp.float8_e4m3fn)
                if not interpret
                else jax.ShapeDtypeStruct((_kv_out_k, rows, 1, 4, 128), jnp.float8_e4m3fn),
            )
            out_specs = (h_sp, h_sp)
        outer_scratch = (*outer_scratch, vmem((rows, o_in), jnp.bfloat16))
    else:
        out_shape = (
            jax.ShapeDtypeStruct(stream_chip.shape, jnp.float32),
            jax.ShapeDtypeStruct((rows, o_in), jnp.bfloat16),
            pltpu.HBM((k_layers, rows, 1, 4, 128), jnp.float8_e4m3fn)
            if not interpret
            else jax.ShapeDtypeStruct((k_layers, rows, 1, 4, 128), jnp.float8_e4m3fn),
        )
        out_specs = (h_sp, v_sp, h_sp)

    long_kv_kn = bool(
        (max(plan_swa["cfg"].max_ring_pages, plan_ful["cfg"].max_ring_pages) >= 16)
        or (max(pps_swa, pps_ful) >= 16)
        or (plan_ful["cfg"].loop_kind == "ring4k")
    )
    is_w4a8_cim = bool(getattr(st["config"], "lhs_fp8", False))
    is_moe_fp8_cim = (
        is_w4a8_cim
        and int(getattr(st["config"], "tile_m", 0)) == 64
        and len(getattr(st["config"], "m_buckets", ())) <= 2
        and rows in (256, 384)
    )
    is_lc_cim = max(pps_swa, pps_ful) >= 128
    _max_pps_cim = max(pps_swa, pps_ful)
    _w115_cim0 = (
        (
            world_size == 8
            and rows == 128
            and (
                (5 < _max_pps_cim <= 24)
                or (60 <= _max_pps_cim < 200)
                or (is_w4a8_cim and (24 < _max_pps_cim < 60))
            )
        )
        or (world_size == 8 and rows == 256 and is_w4a8_cim and _max_pps_cim > 5 and (not final_norm_only_last))
        or (world_size == 16 and rows == 128 and is_w4a8_cim and _max_pps_cim > 5)
        or (world_size == 16 and rows == 256 and (((is_w4a8_cim and (not is_moe_fp8_cim)) and _max_pps_cim > 5) or ((not is_w4a8_cim) and (60 <= _max_pps_cim < 100))))
        or (world_size == 16 and rows == 384 and (5 < _max_pps_cim < 100) and ((is_w4a8_cim and (not is_moe_fp8_cim)) or _max_pps_cim >= 60) and (not final_norm_only_last))
        or (world_size == 16 and rows == 512 and is_w4a8_cim and (60 <= _max_pps_cim < 100))
    )
    compact_imem_kn = False if _w115_cim0 else bool(
        (not interpret)
        and use_3scope
        and (
            (
                final_norm_only_last
                and world_size == 16
                and _max_pps_cim <= 8
                and (
                    (rows == 384 and (is_w4a8_cim or _max_pps_cim > 5))
                    or rows == 512
                )
            )
            or (
                (rows > 128)
                and long_kv_kn
                and (
                    (rows <= 128)
                    or ((rows <= 256) and not (world_size == 16 and is_lc_cim))
                    or (
                        (rows == 384)
                        and (num_rep <= 8)
                        and not (world_size == 16 and is_w4a8_cim and is_lc_cim)
                    )
                    or ((world_size == 8) and (rows <= 512) and (num_rep <= 8))
                    or (
                        (world_size == 16)
                        and (rows == 512)
                        and (num_rep <= 4)
                        and ((not is_w4a8_cim) or (not is_lc_cim))
                    )
                )
            )
        )
    )
    _tp16_b2_nocim = bool(
        (not interpret)
        and use_3scope
        and is_w4a8_cim
        and (world_size == 16)
        and (
            (
                (rows == 384)
                and (_max_pps_cim <= 24)
                and (plan_ful["cfg"].chunk_sz <= 8192)
                and (not final_norm_only_last)
            )
            or (rows == 512)
        )
        and (not split_b2_rpad_swa)
        and (not split_b2_rpad_ful)
        and (not any_quest)
        and (_max_pps_cim < 100)
        and (num_rep <= (4 if rows == 512 else 8))
    )
    _tp8_b512_b2_nocim = bool(
        (not interpret)
        and use_3scope
        and is_w4a8_cim
        and (world_size == 8)
        and (rows == 512)
        and long_kv_kn
        and (not any_quest)
        and (num_rep <= 8)
    )
    _tp16_bf_b2_nocim = bool(
        (not interpret)
        and use_3scope
        and (not is_w4a8_cim)
        and (world_size == 16)
        and (
            (rows == 256 and long_kv_kn and (_max_pps_cim <= 24))
            or (rows == 384 and (200 <= _max_pps_cim < 400))
            or (rows == 512 and (24 < _max_pps_cim < 100))
        )
        and (not split_b2_rpad_swa)
        and (not split_b2_rpad_ful)
        and (not any_quest)
        and (not final_norm_only_last)
        and (num_rep <= (4 if rows == 512 else 8))
    )
    _ful_toks_cim = set(
        (rpa_mode_str_ful or "").strip().lower().replace(",", "_").replace("-", "_").split("_")
    )
    _tp16_bf_fnorm_b2_nocim = bool(
        (not interpret)
        and use_3scope
        and final_norm_only_last
        and (not is_w4a8_cim)
        and (world_size == 16)
        and (not any_quest)
        and (
            (
                rows == 384
                and (
                    (
                        (not has_sh_ful)
                        and (
                            (24 < _max_pps_cim < 60)
                            or (100 <= _max_pps_cim < 400)
                        )
                    )
                    or (
                        has_sh_ful
                        and (
                            (sh_grp_ful == 64)
                            or ((sh_grp_ful >= 128) and ("shfp8" in _ful_toks_cim))
                        )
                    )
                )
                and (not split_b2_rpad_swa)
                and (not split_b2_rpad_ful)
                and (num_rep <= 8)
            )
            or (
                rows == 512
                and (not has_sh_ful)
                and (_max_pps_cim >= 400)
                and (not split_b2_rpad_swa)
                and (num_rep <= 4)
            )
        )
    )
    _tp8_bf_fnorm_b2_nocim = bool(
        (not interpret)
        and use_3scope
        and final_norm_only_last
        and (not is_w4a8_cim)
        and (world_size == 8)
        and (rows == 512)
        and (
            (
                (not has_sh_ful)
                and (
                    (24 < _max_pps_cim < 60)
                    or (100 <= _max_pps_cim < 400)
                )
            )
            or (
                has_sh_ful
                and (sh_grp_ful == 64)
                and ("shfp8" in _ful_toks_cim)
            )
        )
        and (not any_quest)
        and (num_rep <= 8)
    )
    b2_compact_imem_kn = (
        False
        if (_tp16_b2_nocim or _tp8_b512_b2_nocim or _tp16_bf_b2_nocim or _tp16_bf_fnorm_b2_nocim or _tp8_bf_fnorm_b2_nocim)
        else compact_imem_kn
    )
    b2_qg_cim_kn = (
        False
        if (
            _tp16_b2_nocim
            and (rows == 512)
            and (_max_pps_cim <= 24)
            and (plan_ful["cfg"].chunk_sz <= 8192)
            and (not final_norm_only_last)
        )
        else None
    )
    kernel_fn = functools.partial(
        _b1_moe_b2_rpad_kn_chip_sharded_kernel,
        k_layers=k_layers,
        world_size=world_size,
        scale_block=st["scale_block"],
        num_replicas=num_rep,
        sharded_moe_in=bool(st["sharded_moe_in"]),
        replica_cost_mode=replica_cost_mode,
        ep_axis_name=ep_axis_name,
        pa_eps=float(pa_eps),
        pre_ff_eps=float(pre_ff_eps),
        pre_ff_scale_input=bool(pre_ff_scale_input),
        router_multiplier=float(router_multiplier),
        pre_exp_eps=float(pre_exp_eps),
        pre_exp_scale_input=bool(pre_exp_scale_input),
        post_ff_eps=float(post_ff_eps),
        post_ff_scale_input=bool(post_ff_scale_input),
        next_in_eps=float(next_in_eps),
        next_in_scale_input=bool(next_in_scale_input),
        qkv_norm_eps=float(qkv_norm_eps),
        query_scale=float(query_scale),
        has_rope_any=bool(has_rope_any),
        has_rope_swa=eff_rope_swa,
        has_rope_ful=eff_rope_ful,
        need_dyn_cs=need_dyn_cs,
        k_scale=float(k_scale),
        v_scale=float(v_scale),
        rpa_sm_scale_swa=float(rpa_sm_scale_swa),
        rpa_sliding_window_swa=eff_sw_swa,
        rpa_out_norm_eps_swa=float(rpa_out_norm_eps_swa),
        rpa_cfg_swa=plan_swa["cfg"],
        rpa_one_blk_swa=plan_swa["one_blk"],
        rpa_grp_vec_swa=plan_swa["grp_vec"],
        rpa_short_cfg_swa=plan_swa["short_cfg"],
        rpa_short_cap_swa=plan_swa["short_cap"],
        rpa_has_quest_swa=has_quest_swa,
        rpa_quest_smem_base_swa=plan_swa["quest_smem_base"],
        rpa_sm_scale_ful=float(rpa_sm_scale_ful),
        rpa_out_norm_eps_ful=float(rpa_out_norm_eps_ful),
        rpa_cfg_ful=plan_ful["cfg"],
        rpa_one_blk_ful=plan_ful["one_blk"],
        rpa_grp_vec_ful=plan_ful["grp_vec"],
        rpa_short_cfg_ful=plan_ful["short_cfg"],
        rpa_short_cap_ful=plan_ful["short_cap"],
        rpa_has_quest_ful=has_quest_ful,
        rpa_quest_smem_base_ful=plan_ful["quest_smem_base"],
        rpa_kv_pack_dense2=bool(kv_pack_dense2),
        rpa_kv_pack_bd4=bool(kv_pack_bd4),
        rpa_short_meta_off=max_smem,
        cfg=st["config"],
        has_spec_slot_arg=has_spec,
        has_rep_lid_arg=has_rep_lid,
        has_free_params_arg=has_fp,
        interpret_mode=interpret,
        alias_mate_recv=bool(st["alias_mate_recv"]),
        pre_pair_cols=pre_cols,
        post_cols=post_cols,
        qkv_cols=qkv_cols,
        gate_cols=gate_cols,
        is_tp2_wo=(2 * int(wo_stack.shape[2]) == st["hidden"]),
        use_3scope=use_3scope,
        scoped_2s_l2=scoped_2s_l2,
        b2_next_in_shape=b2_ni_shape,
        outer_2s_l2=outer_2s_l2,
        hoist_2s_b2=hoist_2s_en,
        split_b2_rpad_swa=split_b2_rpad_swa,
        split_b2_rpad_ful=split_b2_rpad_ful,
        defer_b2_weights=eff_defer_b2,
        b2_weight_shapes=b2_weight_shapes,
        step_c_moe_is_scope1=st["step_c_moe_is_scope1"],
        step_c_n_moe_outer=st["step_c_n_moe_outer"],
        step_c_n_moe_scope1=st["step_c_n_moe_scope1"],
        step_c_n_b1_scope1=st["step_c_n_b1_scope1"],
        step_c_scope1_shapes=eff_scope1_shapes,
        step_c_scope2_swa=eff_scope2_swa,
        step_c_scope2_ful=eff_scope2_ful,
        step_b3_moe_scope_tier=st["step_b3_moe_scope_tier"],
        step_b3_n_moe_outer=st["step_b3_n_moe_outer"],
        step_b3_s12_shapes=eff_b3_s12_shapes,
        step_b3_scope1_shapes=eff_b3_scope1_shapes,
        step_b3_scope2_shapes=st["step_b3_scope2_shapes"],
        step_b3_scope3_shapes=eff_b3_scope3_shapes,
        step_b3_hoist_w_pre=eff_b3_hoist_w_pre,
        step_b3_hoist_w_gate=eff_b3_hoist_w_gate,
        alias_b3_s1_in_w1=st["alias_b3_s1_in_w1"],
        outer_b2_nobar=outer_b2_nobar,
        outer_b1_nobar=outer_b1_nobar,
        outer_b1_nobar_tp8=outer_b1_nobar_tp8,
        outer_b1_nobar_2s=outer_b1_nobar_2s,
        outer_b1_nobar_b128=outer_b1_nobar_b128,
        alias_b1_tp8_in_w2=alias_b1_tp8_in_w2,
        alias_b3_rs2_b_unused=alias_b3_rs2_b_unused,
        alias_b3_pre_my_in_w1=alias_b3_pre_my_in_w1,
        alias_b3_my_p_in_w1=alias_b3_my_p_in_w1,
        scope_b3_kv_stage=scope_b3_kv_stage,
        alias_b3_s3_moe_in_ffn=alias_b3_s3_moe_in_ffn,
        alias_b3_s1_tp16_b128=alias_b3_s1_tp16_b128,
        tp2_wo_fp8_a2a=eff_tp2_wo_fp8_a2a,
        compact_imem=compact_imem_kn,
        b2_compact_imem=b2_compact_imem_kn,
        b2_qkv_gate_compact_imem=b2_qg_cim_kn,
        pg_ful_in_hbm=pg_ful_in_hbm,
        pg_swa_in_hbm=pg_swa_in_hbm,
        pg_swa_input_hbm=pg_swa_input_hbm,
        pg_swa_stride=pg_swa_stride,
        pg_ful_stride=pg_ful_stride,
        swa_compact_w_pg=swa_compact_w_pg,
        use_swa_hoist=use_swa_hoist,
        use_ful_hoist=use_ful_hoist,
        pre_exp_fp8_act_scale=(
            None if eff_pre_exp_fp4_scale is not None else st["pre_exp_fp8_act_scale"]
        ),
        pre_exp_fp4_act_scale=eff_pre_exp_fp4_scale,
        next_in_fp8_act_scale=st["next_in_fp8_act_scale"],
        chip_pair_moe=bool(chip_pair_moe),
        scoped_b3_wpre_shape=scoped_b3_wpre_shape,
        scoped_b3_w1_shape=scoped_b3_w1_shape,
        scoped_b3_w1_outer_idx=scoped_b3_w1_outer_idx,
        final_norm_only_last=bool(final_norm_only_last),
        final_eps=float(final_eps),
        final_scale_input=bool(final_scale_input),
        step_b3_scope3_fnorm_shapes=_fnorm_s3,
        scope2_fnorm_shapes=_fnorm_2s,
        fuse_lm_head_argmax=fuse_lm_head_argmax,
        lmh_local_width=int(lmh_local_width),
        lmh_org_vocab_size=int(lmh_org_vocab_size),
        lmh_global_vocab_size=int(lmh_global_vocab_size),
        lmh_org_vocab_padded_count=int(lmh_org_vocab_padded_count),
        lmh_logit_scale=float(lmh_logit_scale),
        lmh_tn=lmh_eff_tn,
        lmh_bm_mxu=lmh_bm_mxu,
        lmh_use_vreg_carry=lmh_use_vreg_carry,
        lmh_vmem_shapes=lmh_vmem_shapes,
        lmh_sem_shapes=lmh_sem_shapes,
        lmh_prefetch=bool(lmh_prefetch),
        lmh_compact_imem=bool(lmh_compact_imem),
        l0_attn_first=bool(l0_attn_first),
        l0_bypass_swa_gears=bool(
            l0_attn_first and (world_size == 16)
        ),
    )

    pallas_kwargs = {
        "out_shape": out_shape,
        "grid_spec": pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            in_specs=in_specs,
            out_specs=out_specs,
            grid=(1,),
            scratch_shapes=outer_scratch,
        ),
        "name": (
            f"muse_w75_k{k_layers}_rpad_b{rows}_tp{world_size}"
            f"{'_fnlmh' if fuse_lm_head_argmax else ('_fn' if final_norm_only_last else '')}{'_l0' if l0_attn_first else ''}"
            f"{'_bd4' if kv_pack_bd4 else ('_d2' if kv_pack_dense2 else '')}"
        ),
    }
    if interpret:
        pallas_kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
    else:
        pallas_kwargs["compiler_params"] = pltpu.CompilerParams(
            vmem_limit_bytes=63 * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        )
    return pl.pallas_call(kernel_fn, **pallas_kwargs)(*call_args)


def layer_meta_smem_cast(arr: jax.Array) -> jax.Array:
    """Cast layer metadata array to ``int32`` SMEM layout ``(K, 4)``."""
    return arr.astype(jnp.int32)
