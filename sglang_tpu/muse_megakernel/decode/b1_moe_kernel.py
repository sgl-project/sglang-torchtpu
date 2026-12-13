# SPDX-License-Identifier: Apache-2.0
"""Wave-9 Step (a) Decode Superkernel: Chip-Sharded Bridge 1b + Sparse NVFP4 MoE.

Fuses ``attn_to_moe_chip_sharded_bridge_jax`` (``chip_b1``) directly with
``fused_decode_sparse_from_logits`` (``muse_sparse`` ``fb0``) in a single
``pallas_call`` across ``TP = EP in (8, 16)`` and ``B in (32, 64, 128)``:

  1. Zero ``logits [B, 256] f32`` & ``expert_in [B, 4096] bf16`` HBM roundtrip.
  2. Aliases ``wo_buf`` inside MoE ``w2_buf`` / ``w1_buf[0]`` (saves ``8 MiB`` VMEM).
  3. Hoists ``W_router + ag_log`` before ``W_pre_pair`` so router logits land early.
  4. Runs ``plan_and_prime_muse_sparse_from_vmem(..., zero_and_pack=False)``
     overlapped inside ``ag_exp`` ICI wait (hiding ``ROUTE_FAST + SMEM plan``
     and Expert-0's ``24 MiB`` DMA behind ``ag_exp``!) and
     ``zero_and_pack_muse_sparse_from_vmem`` inside ``ag_exp`` D2D2 wait.
  5. Enforces the ``#3706`` / ``#3707`` / ``#3708`` barrier-free non-aliasing contract:
     ``MoE`` RS receive buffers (``rs_pair_recv``, ``rs_chip_recv``, ``rs_recv_3d``)
     and receive semaphores (``rs_pair_rsem``, ``rs_chip_rsem``, ``rs_recv_sem``)
     plus ``exp_3d_buf`` are never shared with any ``chip_b1`` buffer or semaphore.
"""

# PEP 563 must stay off so cpu_export_jax_op sees real jax.Array annotations.

import dataclasses
import functools
import jax
import jax.numpy as jnp

from sglang_tpu.kernels.decode_collective_bridges_w8 import (
    _DOT_TN,
    SUPPORTED_WORLD_SIZES,
    _COL_STRIP,
    _as_2d_f32,
    _as_dot_scale_f32,
    _dma_wait,
    _dot_fp8_scaled_to_ref,
    _dot_fp8_w8_slice_to_ref,
    _fold_cols_to_128,
    _fori_strips,
    _ag_chip_sharded_half_col_xor1,
    _pallas_call_maybe_interpret,
    _pick_strip,
    _run_chip_b1_vmem_core,
    _signal_barrier,
    _wait_barrier,
    _W8_CID_BASE,
)
from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
    DenseRoutingScratch,
    RoutingScratch,
    SparseDecodeConfig,
    build_muse_sparse_scratch_shapes,
    default_sparse_decode_config,
    plan_and_prime_muse_sparse_from_vmem,
    run_muse_sparse_experts_and_rs_from_vmem,
    zero_and_pack_muse_sparse_from_vmem,
)

_E_TOTAL = 256
_H = 4096
_I = 4096
_N1 = 2 * _I
_FP4_PACK = 8


def _unpack_muse_sparse_scratch(
    it,
    *,
    ep: int,
    scale_block: int,
    num_replicas: int,
    return_sharded: bool,
    cfg: SparseDecodeConfig,
) -> dict:
    """Unpack ``build_muse_sparse_scratch_shapes`` refs in exact declaration order."""
    is_k256 = scale_block >= 256
    is_dense = cfg.row_mode == "dense"
    w_mode = (
        "stream3"
        if (cfg.weight_mode == "stream3_k2" and (_H // scale_block) < 16)
        else cfg.weight_mode
    )
    use_bd = (not is_dense) and (not is_k256) and bool(cfg.k16_blockdiag_rows)
    use_lhs_fp8 = is_k256 and cfg.lhs_fp8
    use_bd_fp8 = use_bd and cfg.k16_bd_fp8
    use_pair_rs = cfg.pair_rs and (ep in (8, 16))
    has_replicas = num_replicas > 0

    if is_dense:
        d_scratch = DenseRoutingScratch(
            *(next(it) for _ in range(len(DenseRoutingScratch._fields)))
        )
        r_scratch = None
    else:
        r_scratch = RoutingScratch(
            *(next(it) for _ in range(len(RoutingScratch._fields)))
        )
        d_scratch = None

    if has_replicas:
        owner_load_smem = next(it)
        moved_flag_smem = next(it)
        local_suppress_smem = next(it)
        holder_slot_expert_smem = next(it)
        holder_cand_smem = (
            next(it) if (not is_dense and not cfg.static_holder_mask) else None
        )
    else:
        owner_load_smem = moved_flag_smem = None
        local_suppress_smem = holder_slot_expert_smem = holder_cand_smem = None

    w1_buf = next(it)
    s1_buf = next(it)
    w2_buf = next(it)
    s2_buf = next(it)
    w1_sem = next(it)
    w2_sem = next(it)
    misc_sem = next(it)
    w1_acc_buf = next(it) if w_mode == "stream3_k2" else None

    if is_dense:
        act_2d_buf = next(it)
        y_stage_buf = next(it)
        lhs_fp8_buf = next(it) if use_lhs_fp8 else None
        lhs_sc_buf = next(it) if use_lhs_fp8 else None
        gain_f32_buf = next(it)
        accum_2d = next(it)
        accum_3d = next(it)
        fan_3d_buf = next(it) if not return_sharded else None
        x_3d_buf = io_3d_buf = lhs_2d_buf = masked_x_buf = bd_sc_buf = None
    else:
        x_3d_buf = next(it)
        io_3d_buf = next(it)
        lhs_2d_buf = next(it)
        act_2d_buf = next(it)
        y_stage_buf = next(it)
        lhs_fp8_buf = next(it) if use_lhs_fp8 else None
        lhs_sc_buf = next(it) if use_lhs_fp8 else None
        masked_x_buf = next(it) if use_bd else None
        bd_sc_buf = next(it) if use_bd_fp8 else None
        gain_f32_buf = next(it)
        accum_3d = next(it)
        accum_2d = None
        fan_3d_buf = x_3d_buf if not return_sharded else None

    rs_send_bf16 = next(it) if cfg.rs_wire_bf16 else None
    if use_pair_rs:
        rs_pair_recv = next(it)
        rs_chip_send = next(it)
        rs_chip_recv = next(it)
        rs_pair_ssem = next(it)
        rs_pair_rsem = next(it)
        rs_chip_ssem = next(it)
        rs_chip_rsem = next(it)
        rs_recv_3d = rs_send_sem = rs_recv_sem = None
    else:
        rs_recv_3d = next(it)
        rs_send_sem = next(it)
        rs_recv_sem = next(it)
        rs_pair_recv = rs_chip_send = rs_chip_recv = None
        rs_pair_ssem = rs_pair_rsem = rs_chip_ssem = rs_chip_rsem = None

    owner_3d = next(it)
    if not return_sharded:
        fan_send_sem = next(it)
        fan_recv_sem = next(it)
        fan_s2_send_sem = next(it) if cfg.bridge_ag else None
        fan_s2_recv_sem = next(it) if cfg.bridge_ag else None
    else:
        fan_send_sem = fan_recv_sem = fan_s2_send_sem = fan_s2_recv_sem = None

    return dict(
        w_mode=w_mode,
        d_scratch=d_scratch,
        r_scratch=r_scratch,
        owner_load_smem=owner_load_smem,
        moved_flag_smem=moved_flag_smem,
        local_suppress_smem=local_suppress_smem,
        holder_slot_expert_smem=holder_slot_expert_smem,
        holder_cand_smem=holder_cand_smem,
        w1_buf=w1_buf,
        s1_buf=s1_buf,
        w2_buf=w2_buf,
        s2_buf=s2_buf,
        w1_sem=w1_sem,
        w2_sem=w2_sem,
        misc_sem=misc_sem,
        w1_acc_buf=w1_acc_buf,
        x_3d_buf=x_3d_buf,
        io_3d_buf=io_3d_buf,
        lhs_2d_buf=lhs_2d_buf,
        act_2d_buf=act_2d_buf,
        y_stage_buf=y_stage_buf,
        lhs_fp8_buf=lhs_fp8_buf,
        lhs_sc_buf=lhs_sc_buf,
        masked_x_buf=masked_x_buf,
        bd_sc_buf=bd_sc_buf,
        gain_f32_buf=gain_f32_buf,
        accum_3d=accum_3d,
        accum_2d=accum_2d,
        fan_3d_buf=fan_3d_buf,
        rs_send_bf16=rs_send_bf16,
        rs_pair_recv=rs_pair_recv,
        rs_chip_send=rs_chip_send,
        rs_chip_recv=rs_chip_recv,
        rs_pair_ssem=rs_pair_ssem,
        rs_pair_rsem=rs_pair_rsem,
        rs_chip_ssem=rs_chip_ssem,
        rs_chip_rsem=rs_chip_rsem,
        rs_recv_3d=rs_recv_3d,
        rs_send_sem=rs_send_sem,
        rs_recv_sem=rs_recv_sem,
        owner_3d=owner_3d,
        fan_send_sem=fan_send_sem,
        fan_recv_sem=fan_recv_sem,
        fan_s2_send_sem=fan_s2_send_sem,
        fan_s2_recv_sem=fan_s2_recv_sem,
    )


def _alias_wo_buf(w1_buf, w2_buf, *, w_mode: str, o_in: int, half: int):
    """Alias ``(2, o_in, half) float8_e4m3fn`` inside dead MoE weight VMEM (0 extra MiB)."""
    from jax.experimental import pallas as pl

    assert half == 4096
    if w_mode in ("w1_2x_w2_2x", "half_n"):
        # w2_buf in w1_2x_w2_2x is (2, 512, 4096); in half_n it is (2, 512, 2048),
        # while w1_buf in half_n is (2, 512, 4096).
        base_u32 = w2_buf.at[0] if w_mode == "w1_2x_w2_2x" else w1_buf.at[0]
    else:
        base_u32 = w2_buf
    # base_u32 is (512, 4096) uint32 -> bitcast to (2048, 4096) fp8 (minor dim invariant).
    if o_in == 1024:
        return base_u32.bitcast(jnp.float8_e4m3fn).reshape((2, 1024, 4096))
    if o_in == 512:
        return (
            base_u32.at[pl.ds(0, 256), :]
            .bitcast(jnp.float8_e4m3fn)
            .reshape((2, 512, 4096))
        )
    raise ValueError(f"Unsupported o_in={o_in} for aliased wo_buf")


def _b1_moe_chip_sharded_kernel(
    *all_refs,
    world_size: int,
    scale_block: int,
    num_replicas: int,
    return_sharded: bool,
    replica_cost_mode: str,
    ep_axis_name: str,
    pa_eps: float,
    pre_ff_eps: float,
    pre_ff_scale_input: bool,
    router_multiplier: float,
    pre_exp_eps: float,
    pre_exp_scale_input: bool,
    cfg: SparseDecodeConfig,
    has_spec_slot_arg: bool,
    has_free_params_arg: bool = False,
    interpret_mode: bool = False,
    use_2scope: bool = False,
    step_a_n_moe_outer: int = 0,
    step_a_moe_is_scope_moe: tuple[bool, ...] = (),
    step_a_scope1_shapes: tuple = (),
    step_a_scope_moe_shapes: tuple = (),
) -> None:
    """Fused Step (a) ``[chip_b1 + muse_sparse(fb0)]`` Pallas kernel body."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    it = iter(all_refs)
    # Scalar prefetch (matched to PrefetchScalarGridSpec).
    rank_ref = next(it)
    replica_meta_ref = next(it) if num_replicas > 0 else None
    spec_slot_ref = next(it) if has_spec_slot_arg else None
    free_params_ref = next(it) if has_free_params_arg else None

    # Bridge 1b + MoE inputs.
    stream_chip_hbm = next(it)
    gated_ref = next(it)
    wo_hbm = next(it)
    wo_scale_ref = next(it)
    pa_alpha_ref = next(it)
    pa_beta_ref = next(it)
    pre_ff_gain_ref = next(it)
    w_pre_pair_hbm = next(it)
    w_pre_pair_scale_ref = next(it)
    w_router_hbm = next(it)
    pre_exp_gain_ref = next(it)
    bias_ref = next(it)
    w1_ref = next(it)
    s1_ref = next(it)
    w2_ref = next(it)
    s2_ref = next(it)
    post_exp_norm_ref = next(it)
    if num_replicas > 0:
        rep_w1_ref = next(it)
        rep_s1_ref = next(it)
        rep_w2_ref = next(it)
        rep_s2_ref = next(it)
    else:
        rep_w1_ref = rep_s1_ref = rep_w2_ref = rep_s2_ref = None

    # Outputs.
    out_stream_chip_hbm = next(it)
    out_moe_ref = next(it)

    rows = gated_ref.shape[0]
    o_in = gated_ref.shape[1]
    r_pair = stream_chip_hbm.shape[0]
    two_pair = 2 * r_pair
    four_pair = 4 * r_pair
    hidden = wo_hbm.shape[1]
    half = hidden // 2
    q_cols = half // 2
    pre_pair_cols = w_pre_pair_hbm.shape[1]
    h_pre = 2 * pre_pair_cols
    n_exp = w_router_hbm.shape[1]
    n_chips = world_size // 2
    use_xy = world_size == 8 and r_pair >= 16
    me = rank_ref[0]
    w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
    w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
    rep_w1_u32 = (
        (rep_w1_ref if rep_w1_ref.dtype == jnp.uint32 else rep_w1_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )
    rep_w2_u32 = (
        (rep_w2_ref if rep_w2_ref.dtype == jnp.uint32 else rep_w2_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )

    if use_2scope:
        moe_outer_refs = [next(it) for _ in range(step_a_n_moe_outer)]
        s_buf = next(it)
        my_pair_bf16 = next(it)
        recv_pair_bf16 = next(it)
        ffn_pair_buf = next(it)
        logits_vmem = next(it)
        expert_in_vmem = next(it)
        o_it_init = iter(moe_outer_refs)
        stitched_outer = [
            None if flg else next(o_it_init) for flg in step_a_moe_is_scope_moe
        ]
        msc_outer = _unpack_muse_sparse_scratch(
            iter(stitched_outer),
            ep=world_size,
            scale_block=scale_block,
            num_replicas=num_replicas,
            return_sharded=return_sharded,
            cfg=cfg,
        )
        w_pre_sem = next(it)
        w_router_sem = next(it)
        s_in_sem = next(it)
        s_out_sem = next(it)
        c1a_send = next(it)
        c1a_recv = next(it)
        rs1_send = next(it)
        rs1_recv = next(it)
        rs2_send, rs2_recv = rs1_send, rs1_recv
        rs3_send, rs3_recv = rs1_send, rs1_recv
        if return_sharded or world_size == 8:
            c1c_send = next(it)
            c1c_recv = next(it)
            pre_send = next(it)
            pre_recv = next(it)
            ag_exp_d2d_send = next(it)
            ag_exp_d2d_recv = next(it)
            ag_exp_recv = next(it)
            ag_log_recv = next(it)
        else:
            c1c_send, c1c_recv = c1a_send, c1a_recv
            pre_send, pre_recv = rs1_send, rs1_recv
            ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
            ag_exp_recv = msc_outer["fan_send_sem"].at[pl.ds(0, n_chips - 1)]
            ag_log_recv = next(it)
        ag_exp_send = msc_outer["rs_pair_ssem"]
        ag_log_send = msc_outer["rs_chip_ssem"]
        plan_holder_a = []

        def _run_a_scope1(*s1_refs) -> None:
            s1_it = iter(s1_refs)
            w_pre_pair_buf = next(s1_it)
            w_router_buf = next(s1_it)
            send_half = next(s1_it)
            mate_recv = next(s1_it)
            own_half = next(s1_it)
            rs1_a_s1 = next(s1_it)
            rs1_b_s1 = next(s1_it)
            rs2_a_s1 = next(s1_it)
            rs2_b_recv = next(s1_it)
            sq_pair_pa_buf = next(s1_it)
            router_pair_buf = next(s1_it)
            pre_my_half = next(s1_it)
            pre_mate_half = next(s1_it)
            sq_pair_pre_buf = next(s1_it)
            exp_3d_buf = next(s1_it)
            wo_buf = (
                next(s1_it)
                if interpret_mode
                else _alias_wo_buf(
                    msc_outer["w1_buf"],
                    msc_outer["w2_buf"],
                    w_mode=msc_outer["w_mode"],
                    o_in=o_in,
                    half=half,
                )
            )

            def _during_ag_exp_ici_a() -> None:
                plan_res = plan_and_prime_muse_sparse_from_vmem(
                    me,
                    logits_vmem,
                    bias_ref,
                    post_exp_norm_ref,
                    w1_u32,
                    s1_ref,
                    w2_u32,
                    s2_ref,
                    d_scratch=msc_outer["d_scratch"],
                    r_scratch=msc_outer["r_scratch"],
                    w1_buf=msc_outer["w1_buf"],
                    s1_buf=msc_outer["s1_buf"],
                    w2_buf=msc_outer["w2_buf"],
                    s2_buf=msc_outer["s2_buf"],
                    w1_sem=msc_outer["w1_sem"],
                    w2_sem=msc_outer["w2_sem"],
                    misc_sem=msc_outer["misc_sem"],
                    gain_f32_buf=msc_outer["gain_f32_buf"],
                    accum_3d=None,
                    io_3d_buf=None,
                    accum_2d=None,
                    rep_w1_u32=rep_w1_u32,
                    rep_s1_ref=rep_s1_ref,
                    rep_w2_u32=rep_w2_u32,
                    rep_s2_ref=rep_s2_ref,
                    replica_meta_ref=replica_meta_ref,
                    owner_load_smem=msc_outer["owner_load_smem"],
                    moved_flag_smem=msc_outer["moved_flag_smem"],
                    local_suppress_smem=msc_outer["local_suppress_smem"],
                    holder_slot_expert_smem=msc_outer["holder_slot_expert_smem"],
                    holder_cand_smem=msc_outer["holder_cand_smem"],
                    spec_slot_ref=spec_slot_ref,
                    free_params_ref=free_params_ref,
                    ep=world_size,
                    batch_size=rows,
                    scale_block=scale_block,
                    num_replicas=num_replicas,
                    replica_cost_mode=replica_cost_mode,
                    cfg=cfg,
                    zero_and_pack=False,
                )
                plan_holder_a.append(plan_res)

            _run_chip_b1_vmem_core(
                stream_chip_hbm,
                gated_ref,
                wo_hbm,
                wo_scale_ref,
                pa_alpha_ref,
                pa_beta_ref,
                pre_ff_gain_ref,
                w_pre_pair_hbm,
                w_pre_pair_scale_ref,
                w_router_hbm,
                pre_exp_gain_ref,
                out_stream_chip_hbm,
                logits_vmem,
                expert_in_vmem,
                wo_buf,
                w_pre_pair_buf,
                w_router_buf,
                s_buf,
                send_half,
                mate_recv,
                own_half,
                rs1_a_s1,
                rs1_b_s1,
                rs2_a_s1,
                rs2_b_recv,
                my_pair_bf16,
                recv_pair_bf16,
                sq_pair_pa_buf,
                ffn_pair_buf,
                router_pair_buf,
                pre_my_half,
                pre_mate_half,
                sq_pair_pre_buf,
                exp_3d_buf,
                msc_outer["w1_sem"],
                w_pre_sem,
                w_router_sem,
                s_in_sem,
                s_out_sem,
                c1a_send,
                c1a_recv,
                rs1_send,
                rs1_recv,
                rs2_send,
                rs2_recv,
                rs3_send,
                rs3_recv,
                c1c_send,
                c1c_recv,
                pre_send,
                pre_recv,
                ag_exp_send,
                ag_exp_recv,
                ag_exp_d2d_send,
                ag_exp_d2d_recv,
                ag_log_send,
                ag_log_recv,
                world_size=world_size,
                pa_eps=pa_eps,
                pre_ff_eps=pre_ff_eps,
                pre_ff_scale_input=pre_ff_scale_input,
                router_multiplier=router_multiplier,
                pre_exp_eps=pre_exp_eps,
                pre_exp_scale_input=pre_exp_scale_input,
                skip_barrier_signal=False,
                skip_barrier_wait=False,
                skip_stream_load=False,
                skip_stream_store=False,
                early_router_and_log_ag=True,
                during_ag_exp_ici_fn=_during_ag_exp_ici_a,
                during_ag_exp_d2d2_fn=None,
                out_expert_3d_ref=None,
            )
            p_a = plan_holder_a[0]
            return (
                p_a.num_exec,
                jnp.int32(0) if p_a.spec_slot is None else p_a.spec_slot,
                p_a.spec_enabled,
            )

        a_num_exec, a_spec_slot, a_spec_en = pl.run_scoped(
            _run_a_scope1, *step_a_scope1_shapes
        )

        def _run_a_scope_moe(*sm_refs) -> None:
            o_it_m = iter(moe_outer_refs)
            sm_it = iter(sm_refs)
            stitched_m = [
                next(sm_it) if flg else next(o_it_m) for flg in step_a_moe_is_scope_moe
            ]
            msc_m = _unpack_muse_sparse_scratch(
                iter(stitched_m),
                ep=world_size,
                scale_block=scale_block,
                num_replicas=num_replicas,
                return_sharded=return_sharded,
                cfg=cfg,
            )
            p_tmpl = plan_holder_a[0]
            plan_m = dataclasses.replace(
                p_tmpl,
                num_exec=a_num_exec,
                spec_slot=None if p_tmpl.spec_slot is None else a_spec_slot,
                spec_enabled=a_spec_en,
            )
            _signal_barrier(me, world_size)
            zero_and_pack_muse_sparse_from_vmem(
                plan_m,
                r_scratch=msc_m["r_scratch"],
                accum_3d=msc_m["accum_3d"],
                io_3d_buf=msc_m["io_3d_buf"],
                accum_2d=msc_m["accum_2d"],
                batch_size=rows,
                cfg=cfg,
            )
            _wait_barrier(world_size)
            run_muse_sparse_experts_and_rs_from_vmem(
                me,
                expert_in_vmem,
                plan_m,
                d_scratch=msc_m["d_scratch"],
                r_scratch=msc_m["r_scratch"],
                w1_buf=msc_m["w1_buf"],
                s1_buf=msc_m["s1_buf"],
                w2_buf=msc_m["w2_buf"],
                s2_buf=msc_m["s2_buf"],
                w1_acc_buf=msc_m["w1_acc_buf"],
                x_3d_buf=msc_m["x_3d_buf"],
                io_3d_buf=msc_m["io_3d_buf"],
                lhs_2d_buf=msc_m["lhs_2d_buf"],
                act_2d_buf=msc_m["act_2d_buf"],
                y_stage_buf=msc_m["y_stage_buf"],
                lhs_fp8_buf=msc_m["lhs_fp8_buf"],
                lhs_sc_buf=msc_m["lhs_sc_buf"],
                masked_x_buf=msc_m["masked_x_buf"],
                bd_sc_buf=msc_m["bd_sc_buf"],
                gain_f32_buf=msc_m["gain_f32_buf"],
                accum_3d=msc_m["accum_3d"],
                accum_2d=msc_m["accum_2d"],
                fan_3d_buf=msc_m["fan_3d_buf"],
                rs_send_bf16=msc_m["rs_send_bf16"],
                rs_pair_recv=msc_m["rs_pair_recv"],
                rs_chip_send=msc_m["rs_chip_send"],
                rs_chip_recv=msc_m["rs_chip_recv"],
                rs_pair_ssem=msc_m["rs_pair_ssem"],
                rs_pair_rsem=msc_m["rs_pair_rsem"],
                rs_chip_ssem=msc_m["rs_chip_ssem"],
                rs_chip_rsem=msc_m["rs_chip_rsem"],
                rs_recv_3d=msc_m["rs_recv_3d"],
                rs_send_sem=msc_m["rs_send_sem"],
                rs_recv_sem=msc_m["rs_recv_sem"],
                owner_3d=msc_m["owner_3d"],
                fan_send_sem=msc_m["fan_send_sem"],
                fan_recv_sem=msc_m["fan_recv_sem"],
                fan_s2_send_sem=msc_m["fan_s2_send_sem"],
                fan_s2_recv_sem=msc_m["fan_s2_recv_sem"],
                barrier_sem=None,
                output_ref=out_moe_ref,
                ep=world_size,
                batch_size=rows,
                scale_block=scale_block,
                return_sharded=return_sharded,
                ep_axis_name=ep_axis_name,
                cfg=cfg,
                x_is_3d=False,
                wait_entry_barrier=False,
                write_output_ref=True,
                on_experts_done_fn=None,
            )

        pl.run_scoped(_run_a_scope_moe, *step_a_scope_moe_shapes)
        return

    # MoE scratch (first so build_muse_sparse_scratch_shapes layout stays untouched).
    msc = _unpack_muse_sparse_scratch(
        it,
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=return_sharded,
        cfg=cfg,
    )

    # Bridge 1b scratch.
    w_pre_pair_buf = next(it)
    w_router_buf = next(it)
    s_buf = next(it)
    send_half = next(it)
    mate_recv = next(it)
    own_half = next(it)
    rs1_a_or_z_recv = next(it)
    rs1_b_or_y_recv = next(it)
    rs2_a_or_x_recv = next(it)
    rs2_b_recv = next(it)
    my_pair_bf16 = next(it)
    recv_pair_bf16 = next(it)
    sq_pair_pa_buf = next(it)
    ffn_pair_buf = next(it)
    router_pair_buf = next(it)
    pre_my_half = next(it)
    pre_mate_half = next(it)
    sq_pair_pre_buf = next(it)
    exp_3d_buf = next(it)
    logits_vmem = next(it)
    expert_in_vmem = next(it)

    # Bridge 1b semaphores. Note ag_exp_send / ag_log_send reuse rs_pair_ssem /
    # rs_chip_ssem when pair_rs=True (send-only local completion before MoE starts);
    # rs_pair_rsem / rs_chip_rsem / rs_recv_sem stay 100% separate (#3706/#3707).
    w_pre_sem = next(it)
    w_router_sem = next(it)
    s_in_sem = next(it)
    s_out_sem = next(it)
    c1a_send = next(it)
    c1a_recv = next(it)
    rs1_send = next(it)
    rs1_recv = next(it)

    rows = gated_ref.shape[0]
    o_in = gated_ref.shape[1]
    r_pair = stream_chip_hbm.shape[0]
    two_pair = 2 * r_pair
    four_pair = 4 * r_pair
    hidden = wo_hbm.shape[1]
    half = hidden // 2
    q_cols = half // 2
    pre_pair_cols = w_pre_pair_hbm.shape[1]
    h_pre = 2 * pre_pair_cols
    n_exp = w_router_hbm.shape[1]
    n_chips = world_size // 2
    use_xy = world_size == 8 and r_pair >= 16

    if use_xy:
        rs2_send = next(it)
        rs2_recv = next(it)
        rs3_send = rs3_recv = None
    else:
        rs2_send, rs2_recv = rs1_send, rs1_recv
        rs3_send, rs3_recv = rs1_send, rs1_recv

    if return_sharded or world_size == 8:
        c1c_send = next(it)
        c1c_recv = next(it)
        pre_send = next(it)
        pre_recv = next(it)
        ag_exp_d2d_send = next(it)
        ag_exp_d2d_recv = next(it)
        ag_exp_recv = next(it)
        ag_log_recv = next(it)
    else:
        c1c_send, c1c_recv = c1a_send, c1a_recv
        pre_send, pre_recv = rs1_send, rs1_recv
        ag_exp_d2d_send, ag_exp_d2d_recv = c1a_send, c1a_recv
        ag_exp_recv = msc["fan_send_sem"].at[pl.ds(0, n_chips - 1)]
        ag_log_recv = next(it)
    if msc["rs_pair_ssem"] is not None:
        ag_exp_send = msc["rs_pair_ssem"]
        ag_log_send = msc["rs_chip_ssem"]
    else:
        ag_exp_send = next(it)
        ag_log_send = next(it)

    r_align = 16 if (r_pair % 16 == 0) else 8
    bm_full = _pick_strip(rows, 32)
    bm_pair = _pick_strip(r_pair, 32)
    c_blk_half = 512 if (half % 512 == 0) else _COL_STRIP
    c_blk_full = 512 if (hidden % 512 == 0) else _COL_STRIP
    c_blk_pre = 512 if (pre_pair_cols % 512 == 0) else _COL_STRIP
    q_step = 512 if (q_cols % 512 == 0) else _COL_STRIP
    is_r16 = w_router_buf.dtype == jnp.bfloat16

    me = rank_ref[0]
    mate = me ^ jnp.int32(1)
    side = me & jnp.int32(1)
    other_side = jnp.int32(1) - side
    chip = me >> jnp.int32(1)
    cx = chip & jnp.int32(1)
    cy = (chip >> jnp.int32(1)) & jnp.int32(1)
    cz = (chip >> jnp.int32(2)) & jnp.int32(1)
    peer_x = me ^ jnp.int32(2)
    peer_y = me ^ jnp.int32(4)
    peer_z = me ^ jnp.int32(8)

    own_c0 = pl.multiple_of(side * half, 128)
    other_c0 = pl.multiple_of(other_side * half, 128)
    chip_r0 = pl.multiple_of(chip * r_pair, r_align)
    own_pre_c0 = pl.multiple_of(side * pre_pair_cols, 128)
    other_pre_c0 = pl.multiple_of(other_side * pre_pair_cols, 128)

    if interpret_mode:
        wo_buf = next(it)
    else:
        wo_buf = _alias_wo_buf(
            msc["w1_buf"],
            msc["w2_buf"],
            w_mode=msc["w_mode"],
            o_in=o_in,
            half=half,
        )
    wo_sem = msc["w1_sem"]

    # =========================================================================
    # Stage 1: Entry Barrier + W_o + Intra-chip Reduce
    # =========================================================================
    _signal_barrier(me, world_size)
    pltpu.make_async_copy(
        wo_hbm.at[:, pl.ds(other_c0, half)], wo_buf.at[0], wo_sem.at[0]
    ).start()
    pltpu.make_async_copy(
        wo_hbm.at[:, pl.ds(own_c0, half)], wo_buf.at[1], wo_sem.at[1]
    ).start()
    pltpu.make_async_copy(stream_chip_hbm, s_buf, s_in_sem.at[0]).start()
    pltpu.make_async_copy(w_pre_pair_hbm, w_pre_pair_buf, w_pre_sem.at[0]).start()
    pltpu.make_async_copy(w_router_hbm, w_router_buf, w_router_sem.at[0]).start()

    _dma_wait(wo_buf.at[0], wo_sem.at[0])
    _dot_fp8_scaled_to_ref(
        gated_ref, wo_buf.at[0], wo_scale_ref, other_c0, send_half, 0,
        rows=rows, n_cols=half,
    )

    _wait_barrier(world_size)
    op_c1a = pltpu.make_async_remote_copy(
        send_half, mate_recv, c1a_send.at[0], c1a_recv.at[0],
        device_id=(mate,), device_id_type=pl.DeviceIdType.MESH,
    )
    op_c1a.start()

    _dma_wait(wo_buf.at[1], wo_sem.at[1])
    _dot_fp8_scaled_to_ref(
        gated_ref, wo_buf.at[1], wo_scale_ref, own_c0, own_half, 0,
        rows=rows, n_cols=half,
    )
    op_c1a.wait()

    if rows <= 128:
        for r0 in range(0, rows, 32):
            rs = pl.ds(r0, 32)
            for c0 in range(0, half, 512):
                c_sl = pl.ds(c0, 512)
                v = own_half[rs, c_sl].astype(jnp.float32) + mate_recv[rs, c_sl].astype(jnp.float32)
                own_half[rs, c_sl] = v.astype(own_half.dtype)
    else:

        def _sum_c1a(r0):
            rs = pl.ds(r0, bm_full)
            for c0 in range(0, half, c_blk_half):
                c_sl = pl.ds(c0, c_blk_half)
                v = own_half[rs, c_sl].astype(jnp.float32) + mate_recv[rs, c_sl].astype(jnp.float32)
                own_half[rs, c_sl] = v.astype(own_half.dtype)

        _fori_strips(rows, bm_full, _sum_c1a)

    # =========================================================================
    # Stage 2: Chip-sharded Token Reduce-Scatter + PostAttn + Stream Update + PreFFN
    # =========================================================================
    if use_xy:
        a_send_r1 = pl.multiple_of((jnp.int32(1) - cy) * two_pair, 32)
        a_keep_r1 = pl.multiple_of(cy * two_pair, 32)
        b_send_r1_0 = pl.multiple_of((jnp.int32(1) - cx) * r_pair, 16)
        b_send_r1_1 = pl.multiple_of(two_pair + (jnp.int32(1) - cx) * r_pair, 16)
        b_keep_r1_0 = pl.multiple_of(cx * r_pair, 16)
        b_keep_r1_1 = pl.multiple_of(two_pair + cx * r_pair, 16)

        op_rs1_a = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(a_send_r1, two_pair), pl.ds(0, q_cols)],
            rs1_a_or_z_recv,
            rs1_send.at[0],
            rs1_recv.at[0],
            device_id=(peer_y,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs1_b0 = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(b_send_r1_0, r_pair), pl.ds(q_cols, q_cols)],
            rs1_b_or_y_recv.at[pl.ds(0, r_pair), :],
            rs1_send.at[1],
            rs1_recv.at[1],
            device_id=(peer_x,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs1_b1 = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(b_send_r1_1, r_pair), pl.ds(q_cols, q_cols)],
            rs1_b_or_y_recv.at[pl.ds(r_pair, r_pair), :],
            rs1_send.at[2],
            rs1_recv.at[2],
            device_id=(peer_x,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs1_a.start()
        op_rs1_b0.start()
        op_rs1_b1.start()
        op_rs1_a.wait()
        op_rs1_b0.wait()
        op_rs1_b1.wait()

        for sub in range(2):
            r_loc = sub * r_pair
            ra = pl.ds(pl.multiple_of(a_keep_r1 + r_loc, 16), r_pair)
            rb = pl.ds(b_keep_r1_0 if sub == 0 else b_keep_r1_1, r_pair)
            rl = pl.ds(r_loc, r_pair)
            for off in range(0, q_cols, q_step):
                ca = pl.ds(off, q_step)
                cb = pl.ds(q_cols + off, q_step)
                va = own_half[ra, ca].astype(jnp.float32) + rs1_a_or_z_recv[rl, ca].astype(jnp.float32)
                vb = own_half[rb, cb].astype(jnp.float32) + rs1_b_or_y_recv[rl, ca].astype(jnp.float32)
                own_half[ra, ca] = va.astype(own_half.dtype)
                own_half[rb, cb] = vb.astype(own_half.dtype)

        a_send_r2 = pl.multiple_of(a_keep_r1 + (jnp.int32(1) - cx) * r_pair, 16)
        b_send_r2 = pl.multiple_of((jnp.int32(1) - cy) * two_pair + cx * r_pair, 16)

        op_rs2_a = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(a_send_r2, r_pair), pl.ds(0, q_cols)],
            rs2_a_or_x_recv,
            rs2_send.at[0],
            rs2_recv.at[0],
            device_id=(peer_x,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs2_b = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(b_send_r2, r_pair), pl.ds(q_cols, q_cols)],
            rs2_b_recv,
            rs2_send.at[1],
            rs2_recv.at[1],
            device_id=(peer_y,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs2_a.start()
        op_rs2_b.start()
        op_rs2_a.wait()
        op_rs2_b.wait()

        rc_chip = pl.ds(pl.multiple_of(chip * r_pair, 16), r_pair)
        for off in range(0, q_cols, q_step):
            ca = pl.ds(off, q_step)
            cb = pl.ds(q_cols + off, q_step)
            my_pair_bf16[:, ca] = (
                own_half[rc_chip, ca].astype(jnp.float32) + rs2_a_or_x_recv[:, ca].astype(jnp.float32)
            ).astype(jnp.bfloat16)
            my_pair_bf16[:, cb] = (
                own_half[rc_chip, cb].astype(jnp.float32) + rs2_b_recv[:, ca].astype(jnp.float32)
            ).astype(jnp.bfloat16)
    else:
        if world_size == 16:
            z_send_r = pl.multiple_of((jnp.int32(1) - cz) * four_pair, 16)
            z_keep_r = pl.multiple_of(cz * four_pair, 16)
            op_rs_z = pltpu.make_async_remote_copy(
                own_half.at[pl.ds(z_send_r, four_pair), :],
                rs1_a_or_z_recv,
                rs1_send.at[0],
                rs1_recv.at[0],
                device_id=(peer_z,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            op_rs_z.start()
            op_rs_z.wait()
            bm_z = _pick_strip(four_pair, 32)
            if four_pair <= 64:
                for r0 in range(0, four_pair, bm_z):
                    rk = pl.ds(pl.multiple_of(z_keep_r + r0, 16), bm_z)
                    rl = pl.ds(r0, bm_z)
                    for c0 in range(0, half, 512):
                        cs = pl.ds(c0, 512)
                        v = own_half[rk, cs].astype(jnp.float32) + rs1_a_or_z_recv[rl, cs].astype(jnp.float32)
                        own_half[rl, cs] = v.astype(own_half.dtype)
            else:

                def _sum_z(r0):
                    rk = pl.ds(pl.multiple_of(z_keep_r + r0, 16), bm_z)
                    rl = pl.ds(r0, bm_z)
                    for c0 in range(0, half, c_blk_half):
                        cs = pl.ds(c0, c_blk_half)
                        v = own_half[rk, cs].astype(jnp.float32) + rs1_a_or_z_recv[rl, cs].astype(jnp.float32)
                        own_half[rl, cs] = v.astype(own_half.dtype)

                _fori_strips(four_pair, bm_z, _sum_z)

        y_send_r = pl.multiple_of((jnp.int32(1) - cy) * two_pair, 16)
        y_keep_r = pl.multiple_of(cy * two_pair, 16)
        op_rs_y = pltpu.make_async_remote_copy(
            own_half.at[pl.ds(y_send_r, two_pair), :],
            rs1_b_or_y_recv,
            rs2_send.at[0],
            rs2_recv.at[0],
            device_id=(peer_y,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_rs_y.start()
        op_rs_y.wait()
        bm_y = _pick_strip(two_pair, 32)
        for r0 in range(0, two_pair, bm_y):
            rk = pl.ds(pl.multiple_of(y_keep_r + r0, 16), bm_y)
            rl = pl.ds(r0, bm_y)
            for c0 in range(0, half, 512):
                cs = pl.ds(c0, 512)
                v = own_half[rk, cs].astype(jnp.float32) + rs1_b_or_y_recv[rl, cs].astype(jnp.float32)
                own_half[rl, cs] = v.astype(own_half.dtype)

        c_step_x = min(half, 1024 if r_pair <= 16 else 512)
        if r_pair == 8:
            is_cx0 = cx == jnp.int32(0)
            for c0 in range(0, half, c_step_x):
                cs = pl.ds(c0, c_step_x)
                v16 = own_half[pl.ds(0, 16), cs]
                my_pair_bf16[:, cs] = lax.select(is_cx0, v16[0:8, :], v16[8:16, :])
                rs2_b_recv[:, cs] = lax.select(is_cx0, v16[8:16, :], v16[0:8, :])
            op_rs_x = pltpu.make_async_remote_copy(
                rs2_b_recv,
                rs2_a_or_x_recv,
                rs3_send.at[0],
                rs3_recv.at[0],
                device_id=(peer_x,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            op_rs_x.start()
            op_rs_x.wait()
            for c0 in range(0, half, c_step_x):
                cs = pl.ds(c0, c_step_x)
                my_pair_bf16[:, cs] = (
                    my_pair_bf16[:, cs].astype(jnp.float32) + rs2_a_or_x_recv[:, cs].astype(jnp.float32)
                ).astype(jnp.bfloat16)
        else:
            x_send_r = pl.multiple_of((jnp.int32(1) - cx) * r_pair, 16)
            x_keep_r = pl.multiple_of(cx * r_pair, 16)
            op_rs_x = pltpu.make_async_remote_copy(
                own_half.at[pl.ds(x_send_r, r_pair), :],
                rs2_a_or_x_recv,
                rs3_send.at[0],
                rs3_recv.at[0],
                device_id=(peer_x,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            op_rs_x.start()
            op_rs_x.wait()
            rk_x = pl.ds(x_keep_r, r_pair)
            for c0 in range(0, half, c_step_x):
                cs = pl.ds(c0, c_step_x)
                my_pair_bf16[:, cs] = (
                    own_half[rk_x, cs].astype(jnp.float32) + rs2_a_or_x_recv[:, cs].astype(jnp.float32)
                ).astype(jnp.bfloat16)

    op_c1c = pltpu.make_async_remote_copy(
        my_pair_bf16,
        recv_pair_bf16,
        c1c_send.at[0],
        c1c_recv.at[0],
        device_id=(mate,),
        device_id_type=pl.DeviceIdType.MESH,
    )
    op_c1c.start()

    if r_pair == 16:
        c_blk = min(half, 1024)
        own_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        own_chunks = []
        for c0 in range(0, half, c_blk):
            bf = my_pair_bf16[:, pl.ds(c0, c_blk)].astype(jnp.float32)
            own_chunks.append(bf)
            own_sq = own_sq + _fold_cols_to_128(bf * bf)
        op_c1c.wait()
        _dma_wait(s_buf, s_in_sem.at[0])
        oth_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        oth_chunks = []
        for c0 in range(0, half, c_blk):
            bf = recv_pair_bf16[:, pl.ds(c0, c_blk)].astype(jnp.float32)
            oth_chunks.append(bf)
            oth_sq = oth_sq + _fold_cols_to_128(bf * bf)
        pa_sq = own_sq + oth_sq
        inv_pa = lax.rsqrt(
            jnp.sum(pa_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
            + jnp.float32(pa_eps)
        )
        pff_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        ns_own_list = []
        ns_oth_list = []
        for idx_c, c0 in enumerate(range(0, half, c_blk)):
            c_own = pl.ds(pl.multiple_of(own_c0 + c0, 128), c_blk)
            c_oth = pl.ds(pl.multiple_of(other_c0 + c0, 128), c_blk)
            ns_own = (
                pa_alpha_ref[0:1, c_own] * s_buf[:, c_own]
                + pa_beta_ref[0:1, c_own] * (own_chunks[idx_c] * inv_pa)
            )
            ns_oth = (
                pa_alpha_ref[0:1, c_oth] * s_buf[:, c_oth]
                + pa_beta_ref[0:1, c_oth] * (oth_chunks[idx_c] * inv_pa)
            )
            s_buf[:, c_own] = ns_own
            s_buf[:, c_oth] = ns_oth
            ns_own_list.append(ns_own)
            ns_oth_list.append(ns_oth)
            v_own = ns_own * pre_ff_gain_ref[0:1, c_own] if pre_ff_scale_input else ns_own
            v_oth = ns_oth * pre_ff_gain_ref[0:1, c_oth] if pre_ff_scale_input else ns_oth
            pff_sq = pff_sq + _fold_cols_to_128(v_own * v_own + v_oth * v_oth)
        pltpu.make_async_copy(s_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()
        inv_pff = lax.rsqrt(
            jnp.sum(pff_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
            + jnp.float32(pre_ff_eps)
        )
        for idx_c, c0 in enumerate(range(0, half, c_blk)):
            c_own = pl.ds(pl.multiple_of(own_c0 + c0, 128), c_blk)
            c_oth = pl.ds(pl.multiple_of(other_c0 + c0, 128), c_blk)
            go = pre_ff_gain_ref[0:1, c_own]
            gt = pre_ff_gain_ref[0:1, c_oth]
            ro = (
                (ns_own_list[idx_c] * go) * inv_pff
                if pre_ff_scale_input
                else (ns_own_list[idx_c] * inv_pff) * go
            )
            rt = (
                (ns_oth_list[idx_c] * gt) * inv_pff
                if pre_ff_scale_input
                else (ns_oth_list[idx_c] * inv_pff) * gt
            )
            if not is_r16:
                router_pair_buf[:, c_own] = ro
                router_pair_buf[:, c_oth] = rt
            ffn_pair_buf[:, c_own] = ro.astype(jnp.bfloat16)
            ffn_pair_buf[:, c_oth] = rt.astype(jnp.bfloat16)
    elif r_pair <= 32:
        c_blk = min(half, 1024 if r_pair <= 16 else 512)
        h_blk = min(hidden, 1024 if r_pair <= 16 else 512)
        own_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        for c0 in range(0, half, c_blk):
            bf = my_pair_bf16[:, pl.ds(c0, c_blk)].astype(jnp.float32)
            own_sq = own_sq + _fold_cols_to_128(bf * bf)
        op_c1c.wait()
        _dma_wait(s_buf, s_in_sem.at[0])
        oth_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        for c0 in range(0, half, c_blk):
            bf = recv_pair_bf16[:, pl.ds(c0, c_blk)].astype(jnp.float32)
            oth_sq = oth_sq + _fold_cols_to_128(bf * bf)
        pa_sq = own_sq + oth_sq
        inv_pa = lax.rsqrt(
            jnp.sum(pa_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
            + jnp.float32(pa_eps)
        )
        pff_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        for c0 in range(0, half, c_blk):
            c_l = pl.ds(c0, c_blk)
            c_own = pl.ds(pl.multiple_of(own_c0 + c0, 128), c_blk)
            c_oth = pl.ds(pl.multiple_of(other_c0 + c0, 128), c_blk)
            ns_own = (
                pa_alpha_ref[0:1, c_own] * s_buf[:, c_own]
                + pa_beta_ref[0:1, c_own] * (my_pair_bf16[:, c_l].astype(jnp.float32) * inv_pa)
            )
            ns_oth = (
                pa_alpha_ref[0:1, c_oth] * s_buf[:, c_oth]
                + pa_beta_ref[0:1, c_oth] * (recv_pair_bf16[:, c_l].astype(jnp.float32) * inv_pa)
            )
            s_buf[:, c_own] = ns_own
            s_buf[:, c_oth] = ns_oth
            v_own = ns_own * pre_ff_gain_ref[0:1, c_own] if pre_ff_scale_input else ns_own
            v_oth = ns_oth * pre_ff_gain_ref[0:1, c_oth] if pre_ff_scale_input else ns_oth
            pff_sq = pff_sq + _fold_cols_to_128(v_own * v_own + v_oth * v_oth)
        pltpu.make_async_copy(s_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()
        inv_pff = lax.rsqrt(
            jnp.sum(pff_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
            + jnp.float32(pre_ff_eps)
        )
        for c0 in range(0, hidden, h_blk):
            c_g = pl.ds(c0, h_blk)
            sv = s_buf[:, c_g]
            gn = pre_ff_gain_ref[0:1, c_g]
            rn = (sv * gn) * inv_pff if pre_ff_scale_input else (sv * inv_pff) * gn
            if not is_r16:
                router_pair_buf[:, c_g] = rn
            ffn_pair_buf[:, c_g] = rn.astype(jnp.bfloat16)
    else:

        def _own_pa_sq(r0):
            rs = pl.ds(r0, bm_pair)
            acc = jnp.zeros((bm_pair, 128), dtype=jnp.float32)
            for c0 in range(0, half, c_blk_half):
                bf = my_pair_bf16[rs, pl.ds(c0, c_blk_half)].astype(jnp.float32)
                acc = acc + _fold_cols_to_128(bf * bf)
            sq_pair_pa_buf[rs, :] = acc

        _fori_strips(r_pair, bm_pair, _own_pa_sq)
        op_c1c.wait()
        _dma_wait(s_buf, s_in_sem.at[0])

        def _finish_pa_and_pre_ffn_pair(r0):
            rs = pl.ds(r0, bm_pair)
            oth_sq = jnp.zeros((bm_pair, 128), dtype=jnp.float32)
            for c0 in range(0, half, c_blk_half):
                bf = recv_pair_bf16[rs, pl.ds(c0, c_blk_half)].astype(jnp.float32)
                oth_sq = oth_sq + _fold_cols_to_128(bf * bf)
            inv_pa = lax.rsqrt(
                jnp.sum(sq_pair_pa_buf[rs, :] + oth_sq, axis=-1, keepdims=True)
                * jnp.float32(1.0 / hidden)
                + jnp.float32(pa_eps)
            )
            pff_sq = jnp.zeros((bm_pair, 128), dtype=jnp.float32)
            for c0 in range(0, half, c_blk_half):
                c_l = pl.ds(c0, c_blk_half)
                c_own = pl.ds(pl.multiple_of(own_c0 + c0, 128), c_blk_half)
                c_oth = pl.ds(pl.multiple_of(other_c0 + c0, 128), c_blk_half)
                ns_own = (
                    pa_alpha_ref[0:1, c_own] * s_buf[rs, c_own]
                    + pa_beta_ref[0:1, c_own]
                    * (my_pair_bf16[rs, c_l].astype(jnp.float32) * inv_pa)
                )
                ns_oth = (
                    pa_alpha_ref[0:1, c_oth] * s_buf[rs, c_oth]
                    + pa_beta_ref[0:1, c_oth]
                    * (recv_pair_bf16[rs, c_l].astype(jnp.float32) * inv_pa)
                )
                s_buf[rs, c_own] = ns_own
                s_buf[rs, c_oth] = ns_oth
                v_own = (
                    ns_own * pre_ff_gain_ref[0:1, c_own]
                    if pre_ff_scale_input
                    else ns_own
                )
                v_oth = (
                    ns_oth * pre_ff_gain_ref[0:1, c_oth]
                    if pre_ff_scale_input
                    else ns_oth
                )
                pff_sq = pff_sq + _fold_cols_to_128(v_own * v_own + v_oth * v_oth)
            inv_pff = lax.rsqrt(
                jnp.sum(pff_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / hidden)
                + jnp.float32(pre_ff_eps)
            )
            for c0 in range(0, hidden, c_blk_full):
                c_g = pl.ds(c0, c_blk_full)
                sv = s_buf[rs, c_g]
                gn = pre_ff_gain_ref[0:1, c_g]
                rn = (sv * gn) * inv_pff if pre_ff_scale_input else (sv * inv_pff) * gn
                if not is_r16:
                    router_pair_buf[rs, c_g] = rn
                ffn_pair_buf[rs, c_g] = rn.astype(jnp.bfloat16)

        _fori_strips(r_pair, bm_pair, _finish_pa_and_pre_ffn_pair)
        pltpu.make_async_copy(s_buf, out_stream_chip_hbm, s_out_sem.at[0]).start()

    # =========================================================================
    # Stage 3: Hoisted W_router + ag_log BEFORE W_pre_pair, then pre_exp_norm + ag_exp
    #          overlapped with plan_and_prime + zero_and_pack (#3640 §3)
    # =========================================================================
    rmul = jnp.float32(router_multiplier)
    r_lhs = ffn_pair_buf if is_r16 else router_pair_buf
    _dma_wait(w_router_buf, w_router_sem.at[0])
    if r_pair <= 64 and n_exp == 256:
        lg = jnp.dot(r_lhs[...], w_router_buf[...], preferred_element_type=jnp.float32)
        logits_vmem[pl.ds(chip_r0, r_pair), :] = lg * rmul
    else:
        for ce in range(0, n_exp, _DOT_TN):
            c_sl = pl.ds(ce, _DOT_TN)
            lg = jnp.dot(r_lhs[...], w_router_buf[:, c_sl], preferred_element_type=jnp.float32)
            logits_vmem[pl.ds(chip_r0, r_pair), c_sl] = lg * rmul

    ag_log_ops = []
    for d in range(1, n_chips):
        peer = me ^ jnp.int32(d << 1)
        op_l = pltpu.make_async_remote_copy(
            logits_vmem.at[pl.ds(chip_r0, r_pair), :],
            logits_vmem.at[pl.ds(chip_r0, r_pair), :],
            ag_log_send.at[d - 1],
            ag_log_recv.at[d - 1],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        op_l.start()
        ag_log_ops.append(op_l)

    _dma_wait(w_pre_pair_buf, w_pre_sem.at[0])
    _dot_fp8_w8_slice_to_ref(
        ffn_pair_buf, 0, w_pre_pair_buf, w_pre_pair_scale_ref, 0, pre_my_half, 0, 0,
        n_r=r_pair, n_cols=pre_pair_cols, align=r_align,
    )

    w1_u32 = w1_ref if w1_ref.dtype == jnp.uint32 else w1_ref.bitcast(jnp.uint32)
    w2_u32 = w2_ref if w2_ref.dtype == jnp.uint32 else w2_ref.bitcast(jnp.uint32)
    rep_w1_u32 = (
        (rep_w1_ref if rep_w1_ref.dtype == jnp.uint32 else rep_w1_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )
    rep_w2_u32 = (
        (rep_w2_ref if rep_w2_ref.dtype == jnp.uint32 else rep_w2_ref.bitcast(jnp.uint32))
        if num_replicas > 0
        else None
    )

    plan_holder = []

    def _run_plan_prime(*, zero_and_pack: bool) -> None:
        # Ensure all router logits have landed from every chip before routing starts.
        for op in ag_log_ops:
            op.wait()
        plan_res = plan_and_prime_muse_sparse_from_vmem(
            me,
            logits_vmem,
            bias_ref,
            post_exp_norm_ref,
            w1_u32,
            s1_ref,
            w2_u32,
            s2_ref,
            d_scratch=msc["d_scratch"],
            r_scratch=msc["r_scratch"],
            w1_buf=msc["w1_buf"],
            s1_buf=msc["s1_buf"],
            w2_buf=msc["w2_buf"],
            s2_buf=msc["s2_buf"],
            w1_sem=msc["w1_sem"],
            w2_sem=msc["w2_sem"],
            misc_sem=msc["misc_sem"],
            gain_f32_buf=msc["gain_f32_buf"],
            accum_3d=msc["accum_3d"],
            io_3d_buf=msc["io_3d_buf"],
            accum_2d=msc["accum_2d"],
            rep_w1_u32=rep_w1_u32,
            rep_s1_ref=rep_s1_ref,
            rep_w2_u32=rep_w2_u32,
            rep_s2_ref=rep_s2_ref,
            replica_meta_ref=replica_meta_ref,
            owner_load_smem=msc["owner_load_smem"],
            moved_flag_smem=msc["moved_flag_smem"],
            local_suppress_smem=msc["local_suppress_smem"],
            holder_slot_expert_smem=msc["holder_slot_expert_smem"],
            holder_cand_smem=msc["holder_cand_smem"],
            spec_slot_ref=spec_slot_ref,
            free_params_ref=free_params_ref,
            ep=world_size,
            batch_size=rows,
            scale_block=scale_block,
            num_replicas=num_replicas,
            replica_cost_mode=replica_cost_mode,
            cfg=cfg,
            zero_and_pack=zero_and_pack,
        )
        plan_holder.append(plan_res)

    if r_pair == 8:
        op_pre = pltpu.make_async_remote_copy(
            pre_my_half, pre_mate_half, pre_send.at[0], pre_recv.at[0],
            device_id=(mate,), device_id_type=pl.DeviceIdType.MESH,
        )
        op_pre.start()

        p_blk = min(pre_pair_cols, 1024)
        own_pre_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        for c0 in range(0, pre_pair_cols, p_blk):
            c_l = pl.ds(c0, p_blk)
            c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), p_blk)
            xf = pre_my_half[:, c_l].astype(jnp.float32)
            if pre_exp_scale_input:
                xf = xf * pre_exp_gain_ref[0:1, c_own]
            own_pre_sq = own_pre_sq + _fold_cols_to_128(xf * xf)
        op_pre.wait()
        oth_pre_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
        for c0 in range(0, pre_pair_cols, p_blk):
            c_l = pl.ds(c0, p_blk)
            c_oth = pl.ds(pl.multiple_of(other_pre_c0 + c0, 128), p_blk)
            xf = pre_mate_half[:, c_l].astype(jnp.float32)
            if pre_exp_scale_input:
                xf = xf * pre_exp_gain_ref[0:1, c_oth]
            oth_pre_sq = oth_pre_sq + _fold_cols_to_128(xf * xf)
        pre_sq = own_pre_sq + oth_pre_sq
        inv = lax.rsqrt(
            jnp.sum(pre_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h_pre)
            + jnp.float32(pre_exp_eps)
        )
        for c0 in range(0, pre_pair_cols, p_blk):
            c_l = pl.ds(c0, p_blk)
            c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), p_blk)
            c_oth = pl.ds(pl.multiple_of(other_pre_c0 + c0, 128), p_blk)
            x_own = pre_my_half[:, c_l].astype(jnp.float32)
            x_oth = pre_mate_half[:, c_l].astype(jnp.float32)
            g_own = pre_exp_gain_ref[0:1, c_own]
            g_oth = pre_exp_gain_ref[0:1, c_oth]
            y_own = (x_own * g_own) * inv if pre_exp_scale_input else (x_own * inv) * g_own
            y_oth = (x_oth * g_oth) * inv if pre_exp_scale_input else (x_oth * inv) * g_oth
            exp_3d_buf[chip, :, c_own] = y_own.astype(expert_in_vmem.dtype)
            exp_3d_buf[chip, :, c_oth] = y_oth.astype(expert_in_vmem.dtype)

        ag_exp_ops = []
        for d in range(1, n_chips):
            peer = me ^ jnp.int32(d << 1)
            op_e = pltpu.make_async_remote_copy(
                exp_3d_buf.at[chip],
                exp_3d_buf.at[chip],
                ag_exp_send.at[d - 1],
                ag_exp_recv.at[d - 1],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )
            op_e.start()
            ag_exp_ops.append(op_e)

        # Overlap ag_log.wait + route + plan + Expert-0 prime + zero_and_pack under ag_exp ICI!
        # Safe per #3708 §3: exp_3d_buf does not alias accum_3d or io_3d_buf.
        _run_plan_prime(zero_and_pack=True)
        for op in ag_exp_ops:
            op.wait()
        e_w = min(h_pre, 1024)
        for p in range(n_chips // 2):
            r16 = pl.ds(16 * p, 16)
            for c0 in range(0, h_pre, e_w):
                c_sl = pl.ds(c0, e_w)
                expert_in_vmem[r16, c_sl] = jnp.concatenate(
                    [exp_3d_buf[2 * p, :, c_sl], exp_3d_buf[2 * p + 1, :, c_sl]], axis=0
                )
    else:
        rs_g = pl.ds(chip_r0, r_pair)
        if r_pair <= 32:
            p_blk = min(pre_pair_cols, 1024 if r_pair <= 16 else 512)
            own_pre_sq = jnp.zeros((r_pair, 128), dtype=jnp.float32)
            pre_f_chunks = []
            for c0 in range(0, pre_pair_cols, p_blk):
                c_l = pl.ds(c0, p_blk)
                c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), p_blk)
                xf = pre_my_half[:, c_l].astype(jnp.float32)
                if r_pair == 16:
                    pre_f_chunks.append(xf)
                xf_s = xf * pre_exp_gain_ref[0:1, c_own] if pre_exp_scale_input else xf
                own_pre_sq = own_pre_sq + _fold_cols_to_128(xf_s * xf_s)
            sq_pair_pre_buf[...] = own_pre_sq
            op_sq = pltpu.make_async_remote_copy(
                sq_pair_pre_buf, pre_mate_half, pre_send.at[0], pre_recv.at[0],
                device_id=(mate,), device_id_type=pl.DeviceIdType.MESH,
            )
            op_sq.start()
            op_sq.wait()
            pre_sq = own_pre_sq + pre_mate_half[...]
            inv = lax.rsqrt(
                jnp.sum(pre_sq, axis=-1, keepdims=True) * jnp.float32(1.0 / h_pre)
                + jnp.float32(pre_exp_eps)
            )
            for idx_p, c0 in enumerate(range(0, pre_pair_cols, p_blk)):
                c_l = pl.ds(c0, p_blk)
                c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), p_blk)
                x_own = pre_f_chunks[idx_p] if r_pair == 16 else pre_my_half[:, c_l].astype(jnp.float32)
                g_own = pre_exp_gain_ref[0:1, c_own]
                y_own = (x_own * g_own) * inv if pre_exp_scale_input else (x_own * inv) * g_own
                expert_in_vmem[rs_g, c_own] = y_own.astype(expert_in_vmem.dtype)
        else:

            def _own_pre_sq(r0):
                rs = pl.ds(r0, bm_pair)
                acc = jnp.zeros((bm_pair, 128), dtype=jnp.float32)
                for c0 in range(0, pre_pair_cols, c_blk_pre):
                    c_l = pl.ds(c0, c_blk_pre)
                    c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), c_blk_pre)
                    xf = pre_my_half[rs, c_l].astype(jnp.float32)
                    if pre_exp_scale_input:
                        xf = xf * pre_exp_gain_ref[0:1, c_own]
                    acc = acc + _fold_cols_to_128(xf * xf)
                sq_pair_pre_buf[rs, :] = acc

            _fori_strips(r_pair, bm_pair, _own_pre_sq)
            op_sq = pltpu.make_async_remote_copy(
                sq_pair_pre_buf, pre_mate_half, pre_send.at[0], pre_recv.at[0],
                device_id=(mate,), device_id_type=pl.DeviceIdType.MESH,
            )
            op_sq.start()
            op_sq.wait()

            def _own_pre_exp_norm(r0):
                rs_l = pl.ds(r0, bm_pair)
                rs_go = pl.ds(pl.multiple_of(chip_r0 + r0, 16), bm_pair)
                inv = lax.rsqrt(
                    jnp.sum(sq_pair_pre_buf[rs_l, :] + pre_mate_half[rs_l, :], axis=-1, keepdims=True)
                    * jnp.float32(1.0 / h_pre)
                    + jnp.float32(pre_exp_eps)
                )
                for c0 in range(0, pre_pair_cols, c_blk_pre):
                    c_l = pl.ds(c0, c_blk_pre)
                    c_own = pl.ds(pl.multiple_of(own_pre_c0 + c0, 128), c_blk_pre)
                    x_own = pre_my_half[rs_l, c_l].astype(jnp.float32)
                    g_own = pre_exp_gain_ref[0:1, c_own]
                    y_own = (x_own * g_own) * inv if pre_exp_scale_input else (x_own * inv) * g_own
                    expert_in_vmem[rs_go, c_own] = y_own.astype(expert_in_vmem.dtype)

            _fori_strips(r_pair, bm_pair, _own_pre_exp_norm)

        def _during_ag_exp_ici() -> None:
            _run_plan_prime(zero_and_pack=False)

        def _during_ag_exp_d2d2() -> None:
            zero_and_pack_muse_sparse_from_vmem(
                plan_holder[0],
                r_scratch=msc["r_scratch"],
                accum_3d=msc["accum_3d"],
                io_3d_buf=msc["io_3d_buf"],
                accum_2d=msc["accum_2d"],
                batch_size=rows,
                cfg=cfg,
            )

        _ag_chip_sharded_half_col_xor1(
            None,
            expert_in_vmem,
            ag_exp_send,
            ag_exp_recv,
            ag_exp_d2d_send,
            ag_exp_d2d_recv,
            me=me,
            world_size=world_size,
            during_ici_fn=_during_ag_exp_ici,
            during_d2d2_fn=_during_ag_exp_d2d2,
            r_pair_in=r_pair,
            copy_local_from_pair=False,
        )

    # =========================================================================
    # Stage 4: Sparse NVFP4 MoE Experts + PAIR_RS (0 RS-recv alias, barrier-free!)
    # =========================================================================
    run_muse_sparse_experts_and_rs_from_vmem(
        me,
        expert_in_vmem,
        plan_holder[0],
        d_scratch=msc["d_scratch"],
        r_scratch=msc["r_scratch"],
        w1_buf=msc["w1_buf"],
        s1_buf=msc["s1_buf"],
        w2_buf=msc["w2_buf"],
        s2_buf=msc["s2_buf"],
        w1_acc_buf=msc["w1_acc_buf"],
        x_3d_buf=msc["x_3d_buf"],
        io_3d_buf=msc["io_3d_buf"],
        lhs_2d_buf=msc["lhs_2d_buf"],
        act_2d_buf=msc["act_2d_buf"],
        y_stage_buf=msc["y_stage_buf"],
        lhs_fp8_buf=msc["lhs_fp8_buf"],
        lhs_sc_buf=msc["lhs_sc_buf"],
        masked_x_buf=msc["masked_x_buf"],
        bd_sc_buf=msc["bd_sc_buf"],
        gain_f32_buf=msc["gain_f32_buf"],
        accum_3d=msc["accum_3d"],
        accum_2d=msc["accum_2d"],
        fan_3d_buf=msc["fan_3d_buf"],
        rs_send_bf16=msc["rs_send_bf16"],
        rs_pair_recv=msc["rs_pair_recv"],
        rs_chip_send=msc["rs_chip_send"],
        rs_chip_recv=msc["rs_chip_recv"],
        rs_pair_ssem=msc["rs_pair_ssem"],
        rs_pair_rsem=msc["rs_pair_rsem"],
        rs_chip_ssem=msc["rs_chip_ssem"],
        rs_chip_rsem=msc["rs_chip_rsem"],
        rs_recv_3d=msc["rs_recv_3d"],
        rs_send_sem=msc["rs_send_sem"],
        rs_recv_sem=msc["rs_recv_sem"],
        owner_3d=msc["owner_3d"],
        fan_send_sem=msc["fan_send_sem"],
        fan_recv_sem=msc["fan_recv_sem"],
        fan_s2_send_sem=msc["fan_s2_send_sem"],
        fan_s2_recv_sem=msc["fan_s2_recv_sem"],
        barrier_sem=None,
        output_ref=out_moe_ref,
        ep=world_size,
        batch_size=rows,
        scale_block=scale_block,
        return_sharded=return_sharded,
        ep_axis_name=ep_axis_name,
        cfg=cfg,
        x_is_3d=False,
        wait_entry_barrier=False,
        write_output_ref=True,
        on_experts_done_fn=None,
    )
    _dma_wait(out_stream_chip_hbm, s_out_sem.at[0])


def b1_moe_chip_sharded_jax(
    rank: jax.Array,
    stream_chip: jax.Array,
    gated_attn: jax.Array,
    wo_w8k: jax.Array,
    wo_scale: jax.Array,
    pa_alpha: jax.Array,
    pa_beta: jax.Array,
    pre_ff_gain: jax.Array,
    w_pre_pair_w8k: jax.Array,
    w_pre_pair_scale: jax.Array,
    w_router_km: jax.Array,
    pre_exp_gain: jax.Array,
    bias: jax.Array,
    w1: jax.Array,
    s1: jax.Array,
    w2: jax.Array,
    s2: jax.Array,
    post_exp_norm: jax.Array,
    rep_w1: jax.Array | None = None,
    rep_s1: jax.Array | None = None,
    rep_w2: jax.Array | None = None,
    rep_s2: jax.Array | None = None,
    replica_meta: jax.Array | None = None,
    spec_home_slot: jax.Array | None = None,
    free_params: jax.Array | None = None,
    *,
    world_size: int = 8,
    pa_eps: float = 1e-8,
    pre_ff_eps: float = 1e-5,
    pre_ff_scale_input: bool = False,
    router_multiplier: float = 1.0,
    pre_exp_eps: float = 1e-5,
    pre_exp_scale_input: bool = False,
    return_sharded: bool = True,
    replica_cost_mode: str = "active",
    ep_axis_name: str = "model",
    config: SparseDecodeConfig | None = None,
    collective_id: int = _W8_CID_BASE + 18,
    interpret: bool = False,
):
    """Fused Step (a) superkernel: ``(stream_chip, gated_attn, weights) -> (new_stream_chip, moe_out)``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(
            f"b1_moe_chip_sharded_jax requires world_size in {SUPPORTED_WORLD_SIZES}, got {world_size}"
        )
    rows, _o_in = gated_attn.shape
    r_pair, hidden = stream_chip.shape
    n_chips = world_size // 2
    two_pair = 2 * r_pair
    four_pair = 4 * r_pair
    _, pre_pair_cols = w_pre_pair_w8k.shape
    h_pre = 2 * pre_pair_cols
    _, n_exp = w_router_km.shape
    valid_rows = (32, 64, 128) if world_size == 8 else (64, 128, 256)
    if (
        rows not in valid_rows
        or rows != n_chips * r_pair
        or r_pair < 8
        or r_pair % 8 != 0
        or hidden != 8192
        or h_pre != _H
        or n_exp != _E_TOTAL
    ):
        raise ValueError(
            f"Unsupported b1_moe_chip_sharded shapes world_size={world_size}, "
            f"stream={stream_chip.shape}, gated={gated_attn.shape}, w_pre={w_pre_pair_w8k.shape}"
        )

    rows_per_rank = rows // world_size
    if return_sharded and rows_per_rank < 1:
        raise ValueError("b1_moe_chip_sharded_jax return_sharded requires rows >= world_size")

    scale_block = _H // s1.shape[1]
    if scale_block not in (16, 256, 512):
        raise ValueError(f"Expected K16/K256/K512 scales, got s1.shape={s1.shape}")

    rep_args = (rep_w1, rep_s1, rep_w2, rep_s2, replica_meta)
    has_replicas = any(a is not None for a in rep_args)
    if has_replicas:
        if any(a is None for a in rep_args):
            raise ValueError(
                "All of rep_w1, rep_s1, rep_w2, rep_s2, replica_meta must be provided together"
            )
        num_replicas = int(rep_w1.shape[0])
    else:
        num_replicas = 0

    if config is None:
        import dataclasses

        base_cfg = default_sparse_decode_config(rows, world_size, scale_block)
        safe_wm = "stream3" if rows <= 64 else "half_n"
        config = dataclasses.replace(
            base_cfg,
            weight_mode=safe_wm,
            pair_rs=True,
            bridge_ag=(world_size == 16) or base_cfg.bridge_ag,
        )

    half = hidden // 2
    q_cols = half // 2
    is_r16 = w_router_km.dtype == jnp.bfloat16
    use_xy = world_size == 8 and r_pair >= 16
    use_pair_rs = config.pair_rs and (world_size in (8, 16))
    if world_size == 16 and not use_pair_rs:
        raise ValueError(
            "TP=16 b1_moe superkernel requires config.pair_rs=True to stay <= 64 DMA semaphores"
        )

    vmem, hbm, sem = pltpu.VMEM, pltpu.HBM, pltpu.SemaphoreType.DMA
    v_sp, h_sp = pl.BlockSpec(memory_space=vmem), pl.BlockSpec(memory_space=hbm)
    if isinstance(interpret, bool):
        interpret_arg = (
            pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
            if interpret
            else False
        )
    else:
        interpret_arg = interpret
    interpret_mode = interpret_arg is not False
    o_in = _o_in

    moe_scratch = build_muse_sparse_scratch_shapes(
        ep=world_size,
        batch_size=rows,
        scale_block=scale_block,
        s1_dtype=s1.dtype,
        s2_dtype=s2.dtype,
        num_replicas=num_replicas,
        return_sharded=return_sharded,
        config=config,
        interpret=interpret_mode,
    )
    v_w_pre_pair_buf = vmem((hidden, pre_pair_cols), w_pre_pair_w8k.dtype)
    v_w_router_buf = vmem((hidden, n_exp), w_router_km.dtype)
    v_s_buf = vmem((r_pair, hidden), jnp.float32)
    v_send_half = vmem((rows, half), jnp.bfloat16)
    v_mate_recv = vmem((rows, half), jnp.bfloat16)
    v_own_half = vmem((rows, half), jnp.bfloat16)
    use_2scope = rows > 128
    v_rs1_a = vmem(
        (two_pair, q_cols)
        if use_xy
        else ((four_pair, half) if world_size == 16 else (8, 128)),
        jnp.bfloat16,
    )
    v_rs1_b = vmem((two_pair, q_cols) if use_xy else (two_pair, half), jnp.bfloat16)
    v_rs2_a = vmem((r_pair, q_cols) if use_xy else (r_pair, half), jnp.bfloat16)
    v_rs_slice_shapes = [v_rs1_a, v_rs1_b, v_rs2_a]
    v_rs2_b = vmem(
        (r_pair, q_cols)
        if use_xy
        else ((r_pair, half) if r_pair == 8 else (8, 128)),
        jnp.bfloat16,
    )
    v_my_pair_bf16 = vmem((r_pair, half), jnp.bfloat16)
    v_recv_pair_bf16 = vmem((r_pair, half), jnp.bfloat16)
    v_sq_pair_pa = vmem((r_pair, 128), jnp.float32)
    v_ffn_pair = vmem((r_pair, hidden), jnp.bfloat16)
    v_router_pair = vmem((8, 128) if is_r16 else (r_pair, hidden), jnp.float32)
    v_pre_my = vmem((r_pair, pre_pair_cols), jnp.bfloat16)
    v_pre_mate = (
        vmem((r_pair, pre_pair_cols), jnp.bfloat16)
        if r_pair == 8
        else vmem((r_pair, 128), jnp.float32)
    )
    v_sq_pair_pre = vmem((r_pair, 128), jnp.float32)
    v_exp_3d = vmem((n_chips, 8, h_pre) if r_pair == 8 else (8, 128), jnp.bfloat16)
    v_logits = vmem((rows, n_exp), jnp.float32)
    v_exp_in = vmem((rows, h_pre), jnp.bfloat16)
    b1_sems = [
        # Bridge 1b semaphores (rs2/rs3 share rs1 on not-use_xy).
        sem((1,)),  # w_pre_sem
        sem((1,)),  # w_router_sem
        sem((1,)),  # s_in_sem
        sem((1,)),  # s_out_sem
        sem((1,)),  # c1a_send
        sem((1,)),  # c1a_recv
        sem((3 if use_xy else 1,)),  # rs1_send
        sem((3 if use_xy else 1,)),  # rs1_recv
        *(([sem((2,)), sem((2,))]) if use_xy else []),
        *(
            [
                sem((1,)),  # c1c_send
                sem((1,)),  # c1c_recv
                sem((1,)),  # pre_send
                sem((1,)),  # pre_recv
                sem((1,)),  # ag_exp_d2d_send
                sem((1,)),  # ag_exp_d2d_recv
                sem((n_chips - 1,)),  # ag_exp_recv
                sem((n_chips - 1,)),  # ag_log_recv
            ]
            if (return_sharded or world_size == 8)
            else [
                sem((n_chips - 1,)),  # ag_log_recv (disjoint from Stage-4 fan_*)
            ]
        ),
        *(() if use_pair_rs else [sem((n_chips - 1,)), sem((n_chips - 1,))]),
    ]
    v_interp_wo = [vmem((2, o_in, half), wo_w8k.dtype)] if interpret_mode else []
    b1_scratch = [
        v_w_pre_pair_buf,
        v_w_router_buf,
        v_s_buf,
        v_send_half,
        v_mate_recv,
        v_own_half,
        v_rs1_a,
        v_rs1_b,
        v_rs2_a,
        v_rs2_b,
        v_my_pair_bf16,
        v_recv_pair_bf16,
        v_sq_pair_pa,
        v_ffn_pair,
        v_router_pair,
        v_pre_my,
        v_pre_mate,
        v_sq_pair_pre,
        v_exp_3d,
        v_logits,
        v_exp_in,
        *b1_sems,
        *v_interp_wo,
    ]
    a_idx_map = _unpack_muse_sparse_scratch(
        iter(range(len(moe_scratch))),
        ep=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=return_sharded,
        cfg=config,
    )
    a_n_route_sc = 6 if config.row_mode == "dense" else 12
    a_keep_outer = {
        *range(a_n_route_sc),
        a_idx_map["w1_buf"],
        a_idx_map["s1_buf"],
        a_idx_map["w2_buf"],
        a_idx_map["s2_buf"],
        a_idx_map["gain_f32_buf"],
    }
    step_a_moe_is_scope_moe = tuple(
        (idx not in a_keep_outer) and (getattr(sp, "memory_space", None) == vmem)
        for idx, sp in enumerate(moe_scratch)
    )
    step_a_moe_outer = [
        sp for sp, flg in zip(moe_scratch, step_a_moe_is_scope_moe) if not flg
    ]
    step_a_scope_moe_shapes = tuple(
        sp for sp, flg in zip(moe_scratch, step_a_moe_is_scope_moe) if flg
    )
    step_a_scope1_shapes = tuple(
        [
            v_w_pre_pair_buf,
            v_w_router_buf,
            v_send_half,
            v_mate_recv,
            v_own_half,
            *v_rs_slice_shapes,
            v_rs2_b,
            v_sq_pair_pa,
            v_router_pair,
            v_pre_my,
            v_pre_mate,
            v_sq_pair_pre,
            v_exp_3d,
            *v_interp_wo,
        ]
    )
    step_a_outer_scratch = [
        *step_a_moe_outer,
        v_s_buf,
        v_my_pair_bf16,
        v_recv_pair_bf16,
        v_ffn_pair,
        v_logits,
        v_exp_in,
        *b1_sems,
    ]

    bias_2d = bias.reshape(1, _E_TOTAL)
    norm_2d = post_exp_norm.reshape(1, _H)
    has_spec_slot_arg = spec_home_slot is not None
    has_free_params_arg = free_params is not None
    scalar_args = [jnp.atleast_1d(rank).astype(jnp.int32)]
    if has_replicas:
        scalar_args.append(replica_meta)
    if has_spec_slot_arg:
        scalar_args.append(jnp.atleast_1d(spec_home_slot).astype(jnp.int32))
    if has_free_params_arg:
        fp_arg = free_params.reshape(-1).astype(jnp.float32)
        if fp_arg.shape != (4,):
            raise ValueError(f"Expected free_params shape (4,), got {free_params.shape}")
        scalar_args.append(fp_arg)

    base_in_specs = (
        h_sp,  # stream_chip
        v_sp,  # gated_attn
        h_sp,  # wo_w8k
        v_sp,  # wo_scale
        v_sp,  # pa_alpha
        v_sp,  # pa_beta
        v_sp,  # pre_ff_gain
        h_sp,  # w_pre_pair_w8k
        v_sp,  # w_pre_pair_scale
        h_sp,  # w_router_km
        v_sp,  # pre_exp_gain
        v_sp,  # bias
        h_sp,  # w1
        h_sp,  # s1
        h_sp,  # w2
        h_sp,  # s2
        v_sp,  # post_exp_norm
    )
    base_call_args = (
        stream_chip.astype(jnp.float32),
        gated_attn.astype(jnp.bfloat16),
        wo_w8k,
        _as_dot_scale_f32(wo_scale, hidden),
        _as_2d_f32(pa_alpha, hidden),
        _as_2d_f32(pa_beta, hidden),
        _as_2d_f32(pre_ff_gain, hidden),
        w_pre_pair_w8k,
        _as_dot_scale_f32(w_pre_pair_scale, pre_pair_cols),
        w_router_km,
        _as_2d_f32(pre_exp_gain, h_pre),
        bias_2d,
        w1,
        s1,
        w2,
        s2,
        norm_2d,
    )
    if has_replicas:
        in_specs = base_in_specs + (h_sp, h_sp, h_sp, h_sp)
        call_args = (
            *scalar_args,
            *base_call_args,
            rep_w1,
            rep_s1,
            rep_w2,
            rep_s2,
        )
    else:
        in_specs = base_in_specs
        call_args = (*scalar_args, *base_call_args)

    out_rows = rows_per_rank if return_sharded else rows
    out_shape = (
        jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
        jax.ShapeDtypeStruct((out_rows, _H), jnp.bfloat16),
    )

    kernel_fn = functools.partial(
        _b1_moe_chip_sharded_kernel,
        world_size=world_size,
        scale_block=scale_block,
        num_replicas=num_replicas,
        return_sharded=bool(return_sharded),
        replica_cost_mode=replica_cost_mode,
        ep_axis_name=ep_axis_name,
        pa_eps=float(pa_eps),
        pre_ff_eps=float(pre_ff_eps),
        pre_ff_scale_input=bool(pre_ff_scale_input),
        router_multiplier=float(router_multiplier),
        pre_exp_eps=float(pre_exp_eps),
        pre_exp_scale_input=bool(pre_exp_scale_input),
        cfg=config,
        has_spec_slot_arg=has_spec_slot_arg,
        has_free_params_arg=has_free_params_arg,
        interpret_mode=interpret_mode,
        use_2scope=use_2scope,
        step_a_n_moe_outer=len(step_a_moe_outer),
        step_a_moe_is_scope_moe=step_a_moe_is_scope_moe,
        step_a_scope1_shapes=step_a_scope1_shapes,
        step_a_scope_moe_shapes=step_a_scope_moe_shapes,
    )

    # Note: fused_decode_sparse handles rank via PrefetchScalarGridSpec, so call
    # pallas_call directly (using InterpretParams when interpret=True).
    return pl.pallas_call(
        kernel_fn,
        out_shape=out_shape,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=len(scalar_args),
            grid=(1,),
            in_specs=in_specs,
            out_specs=(h_sp, v_sp),
            scratch_shapes=(
                step_a_outer_scratch if use_2scope else (moe_scratch + b1_scratch)
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(62 if rows > 64 else 60) * 1024**2,
            collective_id=collective_id,
            disable_bounds_checks=True,
        ),
        interpret=interpret_arg,
        name=(
            f"muse_w9_b1_moe_b{rows}_tp{world_size}_k{scale_block}"
            f"_r{num_replicas}_{'r16' if is_r16 else 'r32'}"
            f"{'_dfp' if has_free_params_arg else ''}"
        ),
    )(*call_args)


def _write_decode_kv_unified_6d_stack_sc(
    kv_stack: jax.Array,
    extra_seq: tuple[jax.Array, ...],
    c_swa: jax.Array,
    c_ful: jax.Array,
    kv_lens: jax.Array,
    pg_swa: jax.Array,
    pg_ful: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    src_rows_1d: jax.Array,
    layer_ids_1d: jax.Array,
    *,
    n_swa_i: int,
    n_ful_i: int,
    phys_swa: int,
    phys_ful: int,
    n_pool_swa: int,
    n_pool_ful: int,
    kv_pack_dense2: bool,
    kv_pack_bd4: bool,
    k_summary_root: jax.Array | None,
    sc_info,
) -> tuple[jax.Array, ...]:
    """SparseCore offload for Step (c) LayerMajor 6D KV flush (non-collective, ~120us at B=384).

    Keeps caches in native float8_e4m3fn 2D view ``(-1, 128)`` (avoiding ``bitcast_convert_type``
    2.0 GB buffer copies) and bitcasts inside the SparseCore ``pl.kernel`` to ``int32`` for
    4:1 packed HBM DMAs across all vector subcores.
    """
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    from sglang_tpu.attention.pallas.util import cdiv
    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    chunk = 16
    t_tokens = kv_stack.shape[1]
    max_num_seqs = kv_lens.shape[0]
    n_pg_swa, n_pg_ful = pg_swa.shape[0], pg_ful.shape[0]
    pack = 4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1)
    psize_swa = phys_swa * pack
    psize_ful = phys_ful * pack

    cq_i32 = cu_q_lens.reshape(-1).astype(jnp.int32)
    qs = cq_i32[:max_num_seqs]
    ql = cq_i32[1 : max_num_seqs + 1] - qs
    ckv = cu_kv_lens.reshape(-1).astype(jnp.int32)[:max_num_seqs]
    kvl_1d = kvl_1d_raw = kv_lens.reshape(-1).astype(jnp.int32)[:max_num_seqs]
    n_seqs = jnp.clip(distribution.reshape(-1).astype(jnp.int32)[2], 0, max_num_seqs)
    seq_i = jnp.arange(max_num_seqs, dtype=jnp.int32)
    act = (seq_i < n_seqs) & (ql == 1) & (kvl_1d_raw >= 1)
    pos = jnp.maximum(kvl_1d, 1) - 1

    # Gather non-iota rows (e.g. q_len == 0 gaps) only when needed; zero-copy slice for iota decode.
    all_iota = jnp.all(~act | (qs == seq_i))
    q_safe = jnp.clip(jnp.where(act, qs, jnp.int32(0)), 0, t_tokens - 1)

    def _iota_slice(args):
        ks_a, ext_a = args
        if t_tokens == max_num_seqs:
            return ks_a, ext_a
        if t_tokens > max_num_seqs:
            return ks_a[:, :max_num_seqs], tuple(e[:max_num_seqs] for e in ext_a)
        pad_tok = max_num_seqs - t_tokens
        return (
            jnp.pad(ks_a, ((0, 0), (0, pad_tok), (0, 0), (0, 0), (0, 0))),
            tuple(jnp.pad(e, ((0, pad_tok), (0, 0), (0, 0), (0, 0))) for e in ext_a),
        )

    ks_use, ext_use = lax.cond(
        all_iota,
        _iota_slice,
        lambda args: (args[0][:, q_safe], tuple(e[q_safe] for e in args[1])),
        (kv_stack, extra_seq),
    )

    pg_off_s = cdiv(ckv, psize_swa) + (pos // psize_swa)
    eff_pg_s = pg_swa.reshape(-1).astype(jnp.int32)[jnp.clip(pg_off_s, 0, n_pg_swa - 1)]
    d_base_s = eff_pg_s * (n_pool_swa * phys_swa) + ((pos % psize_swa) // pack)

    pg_off_f = cdiv(ckv, psize_ful) + (pos // psize_ful)
    eff_pg_f = pg_ful.reshape(-1).astype(jnp.int32)[jnp.clip(pg_off_f, 0, n_pg_ful - 1)]
    d_base_f = eff_pg_f * (n_pool_ful * phys_ful) + ((pos % psize_ful) // pack)

    sl_1d = (pos & (pack - 1)) if pack > 1 else jnp.zeros_like(pos)
    n_sc = (max_num_seqs + chunk - 1) // chunk
    seq_pad = n_sc * chunk
    if seq_pad > max_num_seqs:
        pad_n = seq_pad - max_num_seqs
        act = jnp.pad(act, (0, pad_n))
        d_base_s = jnp.pad(d_base_s, (0, pad_n))
        d_base_f = jnp.pad(d_base_f, (0, pad_n))
        sl_1d = jnp.pad(sl_1d, (0, pad_n))

    n_sub = sc_info.num_cores * sc_info.num_subcores
    vm = plsc.VectorSubcoreMesh(
        core_axis_name="c",
        subcore_axis_name="s",
        num_cores=sc_info.num_cores,
        num_subcores=sc_info.num_subcores,
    )

    all_layers = jnp.concatenate([ks_use, *(e[None, ...] for e in ext_use)], axis=0) if ext_use else ks_use
    if seq_pad > max_num_seqs:
        all_layers_pad = jnp.pad(
            all_layers, ((0, 0), (0, seq_pad - max_num_seqs), (0, 0), (0, 0), (0, 0))
        )
    else:
        all_layers_pad = all_layers

    mode_tag = "bd4" if kv_pack_bd4 else ("d2" if kv_pack_dense2 else "u")

    def _run_pool_sc(
        cache_arr: jax.Array,
        d_base_seq: jax.Array,
        src_pool: jax.Array,
        lid_pool: jax.Array,
        n_layers: int,
        phys: int,
        pool_tag: str,
    ) -> jax.Array:
        n_tiles = n_layers * n_sc
        n_steps = max(2, (n_tiles + n_sub - 1) // n_sub)
        padded_tiles = n_steps * n_sub

        dst_mat = (lid_pool * phys).reshape(n_layers, 1, 1) + d_base_seq.reshape(1, n_sc, chunk)
        act_mat = jnp.broadcast_to(act.reshape(1, n_sc, chunk), (n_layers, n_sc, chunk))
        dst_tiles = jnp.where(act_mat, dst_mat, jnp.int32(-1)).reshape(n_tiles, chunk)
        slot_tiles = jnp.broadcast_to(
            sl_1d.reshape(1, n_sc, chunk), (n_layers, n_sc, chunk)
        ).reshape(n_tiles, chunk)
        src_2d = all_layers_pad[src_pool].reshape(-1, 128)
        if padded_tiles > n_tiles:
            pad_t = padded_tiles - n_tiles
            dst_tiles = jnp.pad(dst_tiles, ((0, pad_t), (0, 0)), constant_values=-1)
            slot_tiles = jnp.pad(slot_tiles, ((0, pad_t), (0, 0)))
            src_2d = jnp.pad(src_2d, ((0, pad_t * chunk * 4), (0, 0)))

        dst_flat = dst_tiles.reshape(-1)
        slot_flat = slot_tiles.reshape(-1)
        cache_ref = jax.new_ref(cache_arr.reshape(-1, 128))

        def _kern(d_hbm, s_hbm, src_hbm, c_hbm, *scratches):
            cid = lax.axis_index(("c", "s"))
            src_i32 = src_hbm.bitcast(jnp.int32)
            c_i32 = c_hbm.bitcast(jnp.int32)
            num_c = c_i32.shape[0]
            if pack == 1:
                (osem,) = scratches
            else:
                rmw_v, w_v, rsem, osem = scratches

            def _body(dr, sr, src_r):
                dv = dr[...]
                if pack == 1:
                    ocps = []
                    for r in range(chunk):
                        d = dv[r]
                        act_r = (d >= 0) & (d < num_c)
                        sd = jnp.clip(d, 0, num_c - 1)
                        cp = pltpu.make_async_copy(
                            src_r.at[pl.ds(r, 1)], c_i32.at[pl.ds(sd, 1)], osem.at[r]
                        )
                        ocps.append((act_r, cp))

                        @pl.when(act_r)
                        def _(_cp=cp):
                            _cp.start()

                    for act_r, cp in ocps:

                        @pl.when(act_r)
                        def _(_cp=cp):
                            _cp.wait()

                    return

                sv = sr[...]
                rcps = []
                for r in range(chunk):
                    d = dv[r]
                    sl = sv[r]
                    act_r = (d >= 0) & (d < num_c)
                    rmw = act_r & (sl != 0)
                    sd = jnp.clip(d, 0, num_c - 1)
                    cp = pltpu.make_async_copy(
                        c_i32.at[pl.ds(sd, 1)], rmw_v.at[pl.ds(r, 1)], rsem.at[r]
                    )
                    rcps.append((rmw, cp))

                    @pl.when(rmw)
                    def _(_cp=cp):
                        _cp.start()

                for rmw, cp in rcps:

                    @pl.when(rmw)
                    def _(_cp=cp):
                        _cp.wait()

                ocps = []
                for r in range(chunk):
                    d = dv[r]
                    act_r = (d >= 0) & (d < num_c)
                    sd = jnp.clip(d, 0, num_c - 1)
                    s = sv[r].astype(jnp.uint32)
                    if kv_pack_bd4:
                        is_odd = s & jnp.uint32(1)
                        is_hi = (s >> jnp.uint32(1)) & jnp.uint32(1)
                        s3 = is_odd & is_hi
                        shf = is_hi << jnp.uint32(4)
                        m_lo = (jnp.minimum(s, jnp.uint32(1)) * jnp.uint32(0xFFFF)) | (
                            s3 * jnp.uint32(0xFFFF0000)
                        )
                        m_hi = is_hi * jnp.uint32(0xFFFF)
                        ins_lo_m = (jnp.uint32(1) - is_odd) * jnp.uint32(0xFFFFFFFF)
                        ins_hi_m = is_odd * jnp.uint32(0xFFFFFFFF)
                        v_c = (
                            src_r[pl.ds(r, 1), pl.ds(0, 64)].astype(jnp.uint32)
                            & jnp.uint32(0xFFFF)
                        ) << shf
                        o_lo = rmw_v[pl.ds(r, 1), pl.ds(0, 64)].astype(jnp.uint32)
                        o_hi = rmw_v[pl.ds(r, 1), pl.ds(64, 64)].astype(jnp.uint32)
                        w_v[pl.ds(r, 1), pl.ds(0, 64)] = (
                            (o_lo & m_lo) | (v_c & ins_lo_m)
                        ).astype(jnp.int32)
                        w_v[pl.ds(r, 1), pl.ds(64, 64)] = (
                            (o_hi & m_hi) | (v_c & ins_hi_m)
                        ).astype(jnp.int32)
                    else:
                        shf = s << jnp.uint32(4)
                        m = s * jnp.uint32(0x0000FFFF)
                        for c_off in (0, 64):
                            v_c = (
                                src_r[pl.ds(r, 1), pl.ds(c_off, 64)].astype(jnp.uint32)
                                & jnp.uint32(0xFFFF)
                            ) << shf
                            o_c = rmw_v[pl.ds(r, 1), pl.ds(c_off, 64)].astype(jnp.uint32)
                            w_v[pl.ds(r, 1), pl.ds(c_off, 64)] = ((o_c & m) | v_c).astype(
                                jnp.int32
                            )

                    cp = pltpu.make_async_copy(
                        w_v.at[pl.ds(r, 1)], c_i32.at[pl.ds(sd, 1)], osem.at[r]
                    )
                    ocps.append((act_r, cp))

                    @pl.when(act_r)
                    def _(_cp=cp):
                        _cp.start()

                for act_r, cp in ocps:

                    @pl.when(act_r)
                    def _(_cp=cp):
                        _cp.wait()

            pltpu.emit_pipeline(
                _body,
                grid=(n_steps,),
                tiling=pltpu.Tiling.SPARSE_CORE,
                in_specs=(
                    pl.BlockSpec((chunk,), lambda s: (s * n_sub + cid,)),
                    pl.BlockSpec((chunk,), lambda s: (s * n_sub + cid,)),
                    pl.BlockSpec((chunk, 128), lambda s: (s * n_sub + cid, 0)),
                ),
            )(d_hbm, s_hbm, src_i32)

        scratches = (
            (pltpu.SemaphoreType.DMA((chunk,)),)
            if pack == 1
            else (
                pltpu.VMEM((chunk, 128), jnp.int32),
                pltpu.VMEM((chunk, 128), jnp.int32),
                pltpu.SemaphoreType.DMA((chunk,)),
                pltpu.SemaphoreType.DMA((chunk,)),
            )
        )
        pl.kernel(
            _kern,
            out_type=(),
            scratch_types=scratches,
            cost_estimate=pl.CostEstimate(
                flops=0,
                transcendentals=0,
                bytes_accessed=n_layers * seq_pad * (1536 if pack > 1 else 1024),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=True,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=vm,
            name=(
                f"StepC_write_kv_unified_6d_stack_sc_{mode_tag}_{pool_tag}"
                f"_p{psize_swa if pool_tag == 'swa' else psize_ful}-l{n_layers}-b{max_num_seqs}"
            ),
        )(dst_flat, slot_flat, src_2d, cache_ref)
        return jax.freeze(cache_ref).reshape(cache_arr.shape)

    out_s = _run_pool_sc(
        c_swa, d_base_s, src_rows_1d[:n_swa_i], layer_ids_1d[:n_swa_i], n_swa_i, phys_swa, "swa"
    )
    out_f = _run_pool_sc(
        c_ful, d_base_f, src_rows_1d[n_swa_i:], layer_ids_1d[n_swa_i:], n_ful_i, phys_ful, "ful"
    )
    if k_summary_root is None:
        return out_s, out_f
    ksum_toks = ((max_num_seqs + 7) // 8) * 8
    ksum_src = (
        jnp.pad(all_layers, ((0, 0), (0, ksum_toks - max_num_seqs), (0, 0), (0, 0), (0, 0)))
        if ksum_toks > max_num_seqs
        else all_layers
    )
    ful_src = ksum_src[src_rows_1d[n_swa_i:]]
    kvl_ksum = jnp.where((ql == 1) & (kvl_1d_raw >= 1), kvl_1d_raw, jnp.int32(0))
    out_ks = update_quest_k_summary_multi_layer_jax(
        tuple(ful_src[fi] for fi in range(n_ful_i)),
        (k_summary_root,),
        kvl_ksum,
        pg_ful,
        jnp.arange(max_num_seqs + 1, dtype=jnp.int32),
        cu_kv_lens,
        distribution,
        page_size=psize_ful,
        kv_pack_bd4=kv_pack_bd4,
        layer_page_offsets=layer_ids_1d[n_swa_i:],
    )[0]
    return out_s, out_f, out_ks


def write_decode_kv_unified_6d_stack_jax(
    kv_stack: jax.Array,
    extra_kv: tuple[jax.Array, ...],
    c_swa: jax.Array,
    c_ful: jax.Array,
    kv_lens: jax.Array,
    pg_swa: jax.Array,
    pg_ful: jax.Array,
    cu_q_lens: jax.Array,
    cu_kv_lens: jax.Array,
    distribution: jax.Array,
    src_rows: jax.Array,
    layer_ids: jax.Array,
    *,
    n_swa: int,
    n_ful: int,
    kv_pack_dense2: bool = False,
    kv_pack_bd4: bool = False,
    assume_decode_q1: bool = True,
    k_summary_root: jax.Array | None = None,
    interpret: bool | object = False,
) -> tuple[jax.Array, ...]:
    """Flush SWA + FULL 6D LayerMajor KV writes (and optional Quest k_summary) from ``kv_stack``.

    Eliminates per-layer ``kv_merged_stack[i]`` ``slice_bitcast_fusion`` HBM copies, folds
    optional Full-layer Quest ``k_summary`` updates directly into Full-layer waves, and merges
    both pools into one launch with ``t~0`` Wave-0 RMW prestart, ``pipe_w=4`` double-buffered
    ``rmw_vmem``/``w_vmem``, and block-outer/layer-inner mask & SMEM hoisting.
    """
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import (
        _load_new_kv_1row_u16,
        _roll_lanes_fast,
    )
    from sglang_tpu.attention.pallas.util import align_to, cdiv, get_tpu_version
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        _pack_kv_slot_rmw_u32,
        _read_4d_8rows_u32,
        _store_4d_8rows_u32,
        _store_vmem_row_and_dma,
        write_decode_kv_multi_layer_jax,
    )
    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        _fp8_low_byte_to_f32,
        update_quest_k_summary_multi_layer_jax,
    )

    if kv_pack_bd4:
        kv_pack_dense2 = False
    is_packed = kv_pack_bd4 or kv_pack_dense2
    has_ksum = k_summary_root is not None
    if has_ksum:
        if not is_packed:
            raise ValueError("k_summary_root requires packed BD4 or dense2 layout")
        if (
            k_summary_root.ndim != 3
            or k_summary_root.dtype != jnp.float8_e4m3fn
            or k_summary_root.shape[2] != 256
        ):
            raise ValueError(
                f"Expected 3D k_summary_root (n_pages, n_sub, 256) fp8, got "
                f"{k_summary_root.shape} {k_summary_root.dtype}"
            )
        n_ksum_pages, ksum_n_sub, _ = k_summary_root.shape
        if ksum_n_sub not in (1, 4, 8):
            raise ValueError(f"Unsupported k_summary n_sub={ksum_n_sub}")
    else:
        n_ksum_pages, ksum_n_sub = 0, 1
    if kv_stack.ndim != 5:
        raise ValueError(f"Expected 5D kv_stack (L, T, 1, 4, 128), got {kv_stack.shape}")
    extra_seq = tuple(extra_kv)
    n_stack_layers, t_tokens = kv_stack.shape[0], kv_stack.shape[1]
    kv_tail_shape = kv_stack.shape[2:]
    kv_dtype = kv_stack.dtype
    for idx, ekv in enumerate(extra_seq):
        if ekv.shape != (t_tokens, *kv_tail_shape) or ekv.dtype != kv_dtype:
            raise ValueError(
                f"extra_kv[{idx}] shape/dtype {(ekv.shape, ekv.dtype)} != {((t_tokens, *kv_tail_shape), kv_dtype)}"
            )
    if c_swa.ndim != 6 or c_ful.ndim != 6:
        raise ValueError(f"Expected 6D c_swa/c_ful, got {c_swa.shape} / {c_ful.shape}")
    if c_swa.shape[2:] != c_ful.shape[2:] or c_swa.dtype != c_ful.dtype:
        raise ValueError(
            f"c_swa/c_ful trailing shape/dtype mismatch: {c_swa.shape}/{c_swa.dtype} vs {c_ful.shape}/{c_ful.dtype}"
        )
    if kv_tail_shape != c_swa.shape[3:] or kv_dtype != c_swa.dtype:
        raise ValueError(
            f"kv_stack trailing {(kv_tail_shape, kv_dtype)} != cache {(c_swa.shape[3:], c_swa.dtype)}"
        )

    n_swa_i = int(n_swa)
    n_ful_i = int(n_ful)
    n_tot = n_swa_i + n_ful_i
    if n_swa_i <= 0 or n_ful_i <= 0:
        raise ValueError(f"Expected n_swa > 0 and n_ful > 0, got {(n_swa_i, n_ful_i)}")

    src_rows_1d = src_rows.reshape(-1).astype(jnp.int32)
    layer_ids_1d = layer_ids.reshape(-1).astype(jnp.int32)
    if src_rows_1d.shape[0] != n_tot or layer_ids_1d.shape[0] != n_tot:
        raise ValueError(
            f"src_rows/layer_ids len {(src_rows_1d.shape[0], layer_ids_1d.shape[0])} != n_tot {n_tot}"
        )

    phys_page_size = c_swa.shape[2]
    n_pool_swa = c_swa.shape[1]
    n_pool_ful = c_ful.shape[1]
    cache_dtype = c_swa.dtype
    max_num_seqs = kv_lens.shape[0]
    n_pg_swa = pg_swa.shape[0]
    n_pg_ful = pg_ful.shape[0]
    n_extra = len(extra_seq)

    def _fallback_two_pool(ks_in, ext_in, cs_in, cf_in, ksum_in=None):
        all_kv = tuple(
            ks_in[i] if i < n_stack_layers else ext_in[i - n_stack_layers]
            for i in range(n_stack_layers + len(ext_in))
        )
        # Reconstruct per-pool sequences using src_rows indices dynamically via jnp.stack + gather.
        src_mat = jnp.stack(all_kv, axis=0)
        ordered = src_mat[src_rows_1d]
        out_s = write_decode_kv_multi_layer_jax(
            ordered[:n_swa_i],
            cs_in,
            kv_lens,
            pg_swa,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            layer_ids=layer_ids_1d[:n_swa_i],
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            assume_decode_q1=assume_decode_q1,
            interpret=interpret,
        )
        out_f = write_decode_kv_multi_layer_jax(
            ordered[n_swa_i:],
            cf_in,
            kv_lens,
            pg_ful,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            layer_ids=layer_ids_1d[n_swa_i:],
            kv_pack_dense2=kv_pack_dense2,
            kv_pack_bd4=kv_pack_bd4,
            assume_decode_q1=assume_decode_q1,
            interpret=interpret,
        )
        if not has_ksum:
            return out_s, out_f
        pk_f = 4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1)
        out_ks = update_quest_k_summary_multi_layer_jax(
            tuple(ordered[n_swa_i + fi] for fi in range(n_ful_i)),
            (ksum_in,),
            kv_lens,
            pg_ful,
            cu_q_lens,
            cu_kv_lens,
            distribution,
            page_size=phys_page_size * pk_f,
            kv_pack_bd4=kv_pack_bd4,
            interpret=interpret,
            layer_page_offsets=layer_ids_1d[n_swa_i:],
        )[0]
        return out_s, out_f, out_ks

    pack_factor = 4 if kv_pack_bd4 else (2 if kv_pack_dense2 else 1)
    pack_mask = pack_factor - 1
    page_size = phys_page_size * pack_factor
    if has_ksum and (page_size % ksum_n_sub) != 0:
        raise ValueError(
            f"k_summary n_sub={ksum_n_sub} must divide page_size={page_size}"
        )
    sub_toks = page_size // ksum_n_sub
    interpret_mode = interpret is not False
    tpu_version = 0 if interpret_mode else get_tpu_version()
    if (
        not interpret_mode
        and not has_ksum
        and tpu_version >= 7
        and assume_decode_q1
        and max_num_seqs >= 96
        and n_tot <= n_stack_layers + n_extra
        and kv_tail_shape == (1, 4, 128)
        and cache_dtype == jnp.float8_e4m3fn
        and (phys_page_size % 2) == 0
    ):
        sc_info = pltpu.get_tpu_info().sparse_core
        if sc_info is not None:
            return _write_decode_kv_unified_6d_stack_sc(
                kv_stack,
                extra_seq,
                c_swa,
                c_ful,
                kv_lens,
                pg_swa,
                pg_ful,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                src_rows_1d,
                layer_ids_1d,
                n_swa_i=n_swa_i,
                n_ful_i=n_ful_i,
                phys_swa=phys_page_size,
                phys_ful=c_ful.shape[2],
                n_pool_swa=n_pool_swa,
                n_pool_ful=n_pool_ful,
                kv_pack_dense2=kv_pack_dense2,
                kv_pack_bd4=kv_pack_bd4,
                k_summary_root=k_summary_root,
                sc_info=sc_info,
            )

    max_unified_rows = 512 if is_packed else 256
    t_pad_chk = align_to(max(t_tokens, 1), 8)
    seq_pad_chk = align_to(max(max_num_seqs, 1), 8)
    raw_meta_words = (
        max_num_seqs
        + n_pg_swa
        + n_pg_ful
        + 2 * (max_num_seqs + 1)
        + distribution.shape[0]
        + 2 * n_tot
    )
    scratch_smem_words = (
        (5 if is_packed else 3) * seq_pad_chk
        + 2 * n_tot
        + ((3 * seq_pad_chk + n_ful_i) if has_ksum else 0)
    )
    meta_smem_bytes = (raw_meta_words + scratch_smem_words) * 4
    pg_pre_gathered = meta_smem_bytes > 400 * 1024
    # Wave-2 (w103): use 3-layer pipelined RMW waves at B>=384 (-2.1..-7.0 us across 1K/8K/256K)
    # and 5-layer waves on 256K LC page tables (>200 KiB SMEM) when B<=128 (-0.5..-3.9 us, smaller VMEM).
    max_pw = (
        3
        if (is_packed and (not has_ksum) and t_tokens >= 384)
        else (
            5
            if (is_packed and (not has_ksum) and (meta_smem_bytes > 200 * 1024) and t_tokens <= 128)
            else 4
        )
    )
    eff_pw_chk = min(max_pw, n_tot)
    vmem_elem_bytes = 2 if cache_dtype == jnp.bfloat16 else (4 if cache_dtype == jnp.float32 else 1)
    ksum_vmem_bytes = (
        ((4 * eff_pw_chk * seq_pad_chk + eff_pw_chk * 8) * ksum_n_sub * 256 + t_pad_chk * 512)
        if has_ksum
        else 0
    )
    vmem_est_bytes = (
        (n_stack_layers + n_extra) * t_tokens
        + (
            2 * eff_pw_chk * (seq_pad_chk + t_pad_chk)
            + eff_pw_chk * 8
            + 3 * t_pad_chk
            if is_packed
            else 0
        )
    ) * 512 * vmem_elem_bytes + ksum_vmem_bytes
    if (
        (t_tokens % 8) != 0
        or (t_tokens < 8)
        or (t_tokens > max_unified_rows)
        or (max_num_seqs > max_unified_rows)
        or (is_packed and (kv_tail_shape != (1, 4, 128) or kv_dtype != jnp.float8_e4m3fn))
        or (n_tot > n_stack_layers + n_extra)
        or (vmem_est_bytes > 44 * 1024 * 1024)
    ):
        return _fallback_two_pool(kv_stack, extra_seq, c_swa, c_ful, k_summary_root)

    t_pad = t_pad_chk
    seq_pad = seq_pad_chk
    lid_offs_1d = layer_ids_1d * jnp.int32(phys_page_size)
    if pg_pre_gathered:
        # 256K LC (pps=544) page tables exceed TPU7x's 445 KiB SMEM cliff / 1 MiB limit;
        # pre-gather the 1 last-page ID per sequence in JAX so SMEM stays <= 25 KiB.
        pos_vec = jnp.maximum(kv_lens.reshape(-1).astype(jnp.int32)[:max_num_seqs], 1) - 1
        ckv_vec = cu_kv_lens.reshape(-1).astype(jnp.int32)[:max_num_seqs]
        pg_base_vec = (ckv_vec + page_size - 1) // page_size
        pg_off_vec = pg_base_vec + (pos_vec // page_size)
        eff_pg_swa = pg_swa.reshape(-1)[jnp.clip(pg_off_vec, 0, n_pg_swa - 1)]
        eff_pg_ful = pg_ful.reshape(-1)[jnp.clip(pg_off_vec, 0, n_pg_ful - 1)]
        eff_n_pg_swa = max_num_seqs
        eff_n_pg_ful = max_num_seqs
    else:
        eff_pg_swa = pg_swa.reshape(-1)
        eff_pg_ful = pg_ful.reshape(-1)
        eff_n_pg_swa = n_pg_swa
        eff_n_pg_ful = n_pg_ful

    off_pg_swa = max_num_seqs
    off_pg_ful = off_pg_swa + eff_n_pg_swa
    off_cq = off_pg_ful + eff_n_pg_ful
    off_ckv = off_cq + (max_num_seqs + 1)
    off_dist = off_ckv + (max_num_seqs + 1)
    off_src = off_dist + distribution.shape[0]
    off_lidoff = off_src + n_tot
    meta_packed = jnp.concatenate(
        [
            kv_lens.reshape(-1),
            eff_pg_swa,
            eff_pg_ful,
            cu_q_lens.reshape(-1),
            cu_kv_lens.reshape(-1),
            distribution.reshape(-1),
            src_rows_1d,
            lid_offs_1d,
        ],
        axis=0,
    ).astype(jnp.int32)

    t_pad = t_pad_chk

    def _run_unified_fast(ks_in, ext_in, cs_in, cf_in, ksum_in=None):
        kv_stack_flat = ks_in.reshape((n_stack_layers * t_tokens, *kv_tail_shape))
        c_swa_flat = cs_in.reshape((cs_in.shape[0] * n_pool_swa * phys_page_size, *cs_in.shape[3:]))
        c_ful_flat = cf_in.reshape((cf_in.shape[0] * n_pool_ful * phys_page_size, *cf_in.shape[3:]))
        ksum_flat = ksum_in if has_ksum else None
        eff_pw = min(max_pw, n_tot)
        vb_packed = (
            64
            if (is_packed and t_tokens >= 64 and (t_tokens % 64) == 0 and seq_pad >= 64)
            else (
                32
                if (is_packed and t_tokens >= 32 and (t_tokens % 32) == 0 and seq_pad >= 32)
                else 8
            )
        )

        def _kernel(*refs):
            meta_ref = refs[0]
            kv_stack_ref = refs[1]
            extra_refs = refs[2 : 2 + n_extra]
            c_swa_in = refs[2 + n_extra]
            c_ful_in = refs[3 + n_extra]
            if has_ksum:
                ksum_in_ref = refs[4 + n_extra]
                c_swa_out = refs[5 + n_extra]
                c_ful_out = refs[6 + n_extra]
                ksum_out_ref = refs[7 + n_extra]
                sc = iter(refs[8 + n_extra :])
            else:
                ksum_in_ref = None
                c_swa_out = refs[4 + n_extra]
                c_ful_out = refs[5 + n_extra]
                ksum_out_ref = None
                sc = iter(refs[6 + n_extra :])
            kv_chunk_vmem = next(sc)
            if is_packed:
                rmw_vmem = next(sc)
                w_vmem = next(sc)
                w_sc_5d = next(sc)
                km_vmem = next(sc)
                hf_vmem = next(sc)
                of_vmem = next(sc) if kv_pack_bd4 else None
                kv_in_sem = next(sc)
                rmw_sem = next(sc)
                out_sem = next(sc)
                dst_swa_smem = next(sc)
                dst_ful_smem = next(sc)
                rmw_seq_smem = next(sc)
                rmw_dst_swa_smem = next(sc)
                rmw_dst_ful_smem = next(sc)
                src_row_smem = next(sc)
                lid_off_smem = next(sc)
                act_q_smem = None
                if has_ksum:
                    ksum_rmw_vmem = next(sc)
                    ksum_w_vmem = next(sc)
                    ksum_w_sc_5d = next(sc)
                    ksum_fr_vmem = next(sc)
                    ksum_rmw_sem = next(sc)
                    ksum_out_sem = next(sc)
                    ksum_pg_smem = next(sc)
                    ksum_rmw_seq_smem = next(sc)
                    ksum_rmw_pg_smem = next(sc)
                    ksum_lidx_smem = next(sc)
                else:
                    ksum_rmw_vmem = ksum_w_vmem = ksum_w_sc_5d = ksum_fr_vmem = None
                    ksum_rmw_sem = ksum_out_sem = ksum_pg_smem = None
                    ksum_rmw_seq_smem = ksum_rmw_pg_smem = ksum_lidx_smem = None
            else:
                kv_in_sem = next(sc)
                out_sem = next(sc)
                dst_swa_smem = next(sc)
                dst_ful_smem = next(sc)
                act_q_smem = next(sc)
                src_row_smem = next(sc)
                lid_off_smem = next(sc)
                rmw_vmem = w_vmem = w_sc_5d = km_vmem = hf_vmem = of_vmem = None
                rmw_sem = rmw_seq_smem = rmw_dst_swa_smem = rmw_dst_ful_smem = None
                ksum_rmw_vmem = ksum_w_vmem = ksum_w_sc_5d = ksum_fr_vmem = None
                ksum_rmw_sem = ksum_out_sem = ksum_pg_smem = None
                ksum_rmw_seq_smem = ksum_rmw_pg_smem = ksum_lidx_smem = None
                del c_swa_in, c_ful_in

            pltpu.make_async_copy(
                src_ref=kv_stack_ref,
                dst_ref=kv_chunk_vmem.at[pl.ds(0, n_stack_layers * t_tokens)],
                sem=kv_in_sem.at[0],
            ).start()
            for ei in range(n_extra):
                pltpu.make_async_copy(
                    src_ref=extra_refs[ei],
                    dst_ref=kv_chunk_vmem.at[pl.ds((n_stack_layers + ei) * t_tokens, t_tokens)],
                    sem=kv_in_sem.at[0],
                ).start()

            for li in range(n_tot):
                src_row_smem[li] = meta_ref[off_src + li] * t_tokens
                lid_off_smem[li] = meta_ref[off_lidoff + li]
            if has_ksum:
                for fi in range(n_ful_i):
                    ksum_lidx_smem[fi] = meta_ref[off_lidoff + n_swa_i + fi] // phys_page_size

            n_seqs = jnp.clip(meta_ref[off_dist + 2], 0, max_num_seqs)
            lane_lt_64_8 = (
                lax.broadcasted_iota(jnp.int32, (8, 128), 1) < 64
                if (kv_pack_bd4 and is_packed)
                else None
            )
            lane_lt_64_vb = (
                (
                    lane_lt_64_8
                    if vb_packed == 8
                    else (lax.broadcasted_iota(jnp.int32, (vb_packed, 128), 1) < 64)
                )
                if (kv_pack_bd4 and is_packed)
                else None
            )
            lane_lt_64 = (
                lax.broadcasted_iota(jnp.int32, (1, 128), 1) < 64
                if kv_pack_bd4
                else None
            )
            r_sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0) if is_packed else None
            sub_iota_8 = (
                lax.broadcasted_iota(jnp.int32, (8, ksum_n_sub, 128), 1)
                if (has_ksum and ksum_n_sub > 1)
                else None
            )
            sub_iota_vb = (
                (
                    sub_iota_8
                    if vb_packed == 8
                    else lax.broadcasted_iota(jnp.int32, (vb_packed, ksum_n_sub, 128), 1)
                )
                if (has_ksum and ksum_n_sub > 1)
                else None
            )
            sub_iota_1 = (
                lax.broadcasted_iota(jnp.int32, (1, ksum_n_sub, 1), 1)
                if (has_ksum and ksum_n_sub > 1)
                else None
            )

            def _seq_meta(seq_idx):
                q_start = meta_ref[off_cq + seq_idx]
                q_len = meta_ref[off_cq + seq_idx + 1] - q_start
                kv_len = meta_ref[seq_idx]
                active = (q_len > 0) & (kv_len >= q_len)
                pos = kv_len - 1
                if pg_pre_gathered:
                    pg_swa_v = meta_ref[off_pg_swa + seq_idx]
                    pg_ful_v = meta_ref[off_pg_ful + seq_idx]
                else:
                    pg_off = cdiv(meta_ref[off_ckv + seq_idx], page_size) + (pos // page_size)
                    pg_swa_v = meta_ref[off_pg_swa + jnp.minimum(pg_off, eff_n_pg_swa - 1)]
                    pg_ful_v = meta_ref[off_pg_ful + jnp.minimum(pg_off, eff_n_pg_ful - 1)]
                rip = (pos % page_size) // pack_factor
                d_swa = pg_swa_v * (n_pool_swa * phys_page_size) + rip
                d_ful = pg_ful_v * (n_pool_ful * phys_page_size) + rip
                return q_start, q_len, active, pos, d_swa, d_ful, pg_ful_v

            if is_packed:
                def _prep_packed_seq(seq_idx, acc):
                    r_cnt, kr_cnt, all_iota, act_cnt = acc
                    q_start, q_len, active, pos, d_swa, d_ful, pg_ful_v = _seq_meta(seq_idx)
                    dst_swa_smem[seq_idx] = d_swa
                    dst_ful_smem[seq_idx] = d_ful
                    is_act_dec = active & (q_len == 1)
                    need_rmw = is_act_dec & ((pos & pack_mask) != 0)

                    @pl.when(need_rmw)
                    def _rec():
                        rmw_seq_smem[r_cnt] = seq_idx
                        rmw_dst_swa_smem[r_cnt] = d_swa
                        rmw_dst_ful_smem[r_cnt] = d_ful
                        # Start Wave-0 RMW reads inline at t~0 for all SWA layers in Wave 0.
                        for li in range(min(eff_pw, n_swa_i)):
                            pltpu.make_async_copy(
                                src_ref=c_swa_in.at[pl.ds(d_swa + lid_off_smem[li], 1)],
                                dst_ref=rmw_vmem.at[pl.ds(li * seq_pad + seq_idx, 1)],
                                sem=rmw_sem.at[0],
                            ).start()

                    if has_ksum:
                        ksum_pg_smem[seq_idx] = pg_ful_v
                        kr_need = (
                            active & (q_len == 1) & ((pos % sub_toks) != 0)
                            if ksum_n_sub == 1
                            else (active & (q_len == 1))
                        )

                        @pl.when(kr_need)
                        def _rec_ks():
                            ksum_rmw_seq_smem[kr_cnt] = seq_idx
                            ksum_rmw_pg_smem[kr_cnt] = pg_ful_v

                        kr_inc = jnp.where(kr_need, jnp.int32(1), jnp.int32(0))
                    else:
                        kr_inc = jnp.int32(0)

                    return (
                        r_cnt + jnp.where(need_rmw, jnp.int32(1), jnp.int32(0)),
                        kr_cnt + kr_inc,
                        all_iota & active & (q_len == 1) & (q_start == seq_idx),
                        act_cnt + jnp.where(is_act_dec, jnp.int32(1), jnp.int32(0)),
                    )

                r_per_layer, kr_per_layer, is_iota, n_act_dec = lax.fori_loop(
                    0, n_seqs, _prep_packed_seq, (jnp.int32(0), jnp.int32(0), jnp.bool_(True), jnp.int32(0))
                )
                n_blk8 = n_seqs // 8
                n_blk8_ceil = (n_seqs + 7) // 8
                n_vec = n_blk8 * 8
                n_tail = n_seqs - n_vec
                w_stride = n_blk8_ceil * 8
                n_vb = n_seqs // vb_packed
                v_end = n_vb * vb_packed
                n_rem8 = (n_vec - v_end) // 8
                use_fast_vec = is_iota & (n_seqs <= t_tokens)

                @pl.when(use_fast_vec & (n_blk8_ceil > 0))
                def _prep_masks():
                    @pl.loop(0, n_blk8_ceil)
                    def _mk_blk8(bi):
                        bs = bi * 8
                        sl_b = jnp.zeros((8, 128), jnp.int32)
                        ks_meta_8 = jnp.zeros((8, 128), jnp.uint32) if has_ksum else None
                        for k in range(8):
                            pos_k = meta_ref[jnp.minimum(bs + k, max_num_seqs - 1)] - 1
                            sl_k = pos_k & pack_mask
                            sl_b = jnp.where(r_sub8 == k, sl_k, sl_b)
                            if has_ksum:
                                is_fr_k = (pos_k % sub_toks) == 0
                                sub_k = ((pos_k % page_size) // sub_toks).astype(jnp.uint32)
                                mk_k = (sub_k << jnp.uint32(1)) | jnp.where(
                                    is_fr_k, jnp.uint32(1), jnp.uint32(0)
                                )
                                ks_meta_8 = jnp.where(r_sub8 == k, mk_k, ks_meta_8)
                        if kv_pack_bd4:
                            k_lo = jnp.where(
                                (sl_b >= 2) | ((sl_b == 1) & lane_lt_64_8),
                                jnp.uint32(0x0000FFFF),
                                jnp.uint32(0),
                            )
                            k_hi = jnp.where(
                                (sl_b == 3) & lane_lt_64_8,
                                jnp.uint32(0xFFFF0000),
                                jnp.uint32(0),
                            )
                            _store_4d_8rows_u32(
                                of_vmem,
                                bs,
                                jnp.where((sl_b & 1) != 0, jnp.uint32(1), jnp.uint32(0)),
                                interpret_mode=interpret_mode,
                            )
                            km_8 = k_lo | k_hi
                            hf_8 = jnp.where((sl_b & 2) != 0, jnp.uint32(1), jnp.uint32(0))
                        else:
                            km_8 = jnp.where(
                                (sl_b & 1) != 0, jnp.uint32(0x0000FFFF), jnp.uint32(0)
                            )
                            hf_8 = jnp.where((sl_b & 1) != 0, jnp.uint32(1), jnp.uint32(0))
                        _store_4d_8rows_u32(km_vmem, bs, km_8, interpret_mode=interpret_mode)
                        _store_4d_8rows_u32(hf_vmem, bs, hf_8, interpret_mode=interpret_mode)
                        if has_ksum:
                            _store_4d_8rows_u32(
                                ksum_fr_vmem, bs, ks_meta_8, interpret_mode=interpret_mode
                            )

                def _issue_rmw_wave(li_lo: int, li_cnt: int, sem_slot: int, rmw_slot_base: int):
                    r16 = r_per_layer // 16
                    r16_end = r16 * 16

                    @pl.when(r_per_layer > 0)
                    def _do_r():
                        for dl in range(li_cnt):
                            li = li_lo + dl
                            lid_off = lid_off_smem[li]
                            r_lbase = (rmw_slot_base + dl) * seq_pad
                            c_in = c_ful_in if li >= n_swa_i else c_swa_in
                            d_sm = rmw_dst_ful_smem if li >= n_swa_i else rmw_dst_swa_smem

                            @pl.loop(0, r16)
                            def _r16(bi, _cin=c_in, _dsm=d_sm, _lo=lid_off, _rb=r_lbase):
                                bs = bi * 16
                                for k in range(16):
                                    pltpu.make_async_copy(
                                        src_ref=_cin.at[pl.ds(_dsm[bs + k] + _lo, 1)],
                                        dst_ref=rmw_vmem.at[pl.ds(_rb + rmw_seq_smem[bs + k], 1)],
                                        sem=rmw_sem.at[sem_slot],
                                    ).start()

                            @pl.loop(r16_end, r_per_layer)
                            def _rit(ri, _cin=c_in, _dsm=d_sm, _lo=lid_off, _rb=r_lbase):
                                pltpu.make_async_copy(
                                    src_ref=_cin.at[pl.ds(_dsm[ri] + _lo, 1)],
                                    dst_ref=rmw_vmem.at[pl.ds(_rb + rmw_seq_smem[ri], 1)],
                                    sem=rmw_sem.at[sem_slot],
                                ).start()

                    if has_ksum and (li_lo + li_cnt) > n_swa_i:
                        kr16 = kr_per_layer // 16
                        kr16_end = kr16 * 16

                        @pl.when(kr_per_layer > 0)
                        def _do_kr():
                            for dl in range(li_cnt):
                                li = li_lo + dl
                                if li < n_swa_i:
                                    continue
                                lk = ksum_lidx_smem[li - n_swa_i]
                                kr_lbase = (rmw_slot_base + dl) * seq_pad

                                @pl.loop(0, kr16)
                                def _kr16(bi, _lk=lk, _rb=kr_lbase):
                                    bs = bi * 16
                                    for k in range(16):
                                        ks_row = jnp.clip(
                                            ksum_rmw_pg_smem[bs + k] + _lk, 0, n_ksum_pages - 1
                                        )
                                        pltpu.make_async_copy(
                                            src_ref=ksum_in_ref.at[pl.ds(ks_row, 1)],
                                            dst_ref=ksum_rmw_vmem.at[pl.ds(_rb + ksum_rmw_seq_smem[bs + k], 1)],
                                            sem=ksum_rmw_sem.at[sem_slot],
                                        ).start()

                                @pl.loop(kr16_end, kr_per_layer)
                                def _krit(ri, _lk=lk, _rb=kr_lbase):
                                    ks_row = jnp.clip(
                                        ksum_rmw_pg_smem[ri] + _lk, 0, n_ksum_pages - 1
                                    )
                                    pltpu.make_async_copy(
                                        src_ref=ksum_in_ref.at[pl.ds(ks_row, 1)],
                                        dst_ref=ksum_rmw_vmem.at[pl.ds(_rb + ksum_rmw_seq_smem[ri], 1)],
                                        sem=ksum_rmw_sem.at[sem_slot],
                                    ).start()

                if eff_pw > n_swa_i:
                    @pl.when(n_seqs > 0)
                    def _rem_w0():
                        _issue_rmw_wave(n_swa_i, eff_pw - n_swa_i, 0, n_swa_i)

                pltpu.make_async_copy(
                    kv_chunk_vmem.at[pl.ds(0, (n_stack_layers + n_extra) * t_tokens)],
                    kv_chunk_vmem.at[pl.ds(0, (n_stack_layers + n_extra) * t_tokens)],
                    kv_in_sem.at[0],
                ).wait()

                @pl.when(n_seqs > 0)
                def _run_packed():
                    n_waves = (n_tot + eff_pw - 1) // eff_pw
                    for wi in range(n_waves):
                        lo = wi * eff_pw
                        cnt = min(eff_pw, n_tot - lo)
                        n_ful_w = sum(1 for dl in range(cnt) if (lo + dl) >= n_swa_i)
                        sem_cur = wi & 1
                        sem_nxt = (wi + 1) & 1
                        rmw_cur = sem_cur * eff_pw
                        rmw_nxt = sem_nxt * eff_pw
                        w_cur = sem_cur * eff_pw

                        if lo + eff_pw < n_tot:
                            _issue_rmw_wave(
                                lo + eff_pw, min(eff_pw, n_tot - (lo + eff_pw)), sem_nxt, rmw_nxt
                            )

                        @pl.when((r_per_layer * cnt) > 0)
                        def _wt_r(_cnt=cnt, _sc=sem_cur):
                            wr = rmw_vmem.at[pl.ds(0, r_per_layer * _cnt)]
                            pltpu.make_async_copy(wr, wr, rmw_sem.at[_sc]).wait()

                        if has_ksum and n_ful_w > 0:
                            @pl.when((kr_per_layer * n_ful_w) > 0)
                            def _wt_kr(_nf=n_ful_w, _sc=sem_cur):
                                kr = ksum_rmw_vmem.at[pl.ds(0, kr_per_layer * _nf)]
                                pltpu.make_async_copy(kr, kr, ksum_rmw_sem.at[_sc]).wait()

                        @pl.when(use_fast_vec)
                        def _wave_fast():
                            if wi >= 2:
                                wr = w_vmem.at[pl.ds(0, eff_pw * n_seqs)]
                                pltpu.make_async_copy(wr, wr, out_sem.at[sem_cur]).wait()
                                if has_ksum:
                                    p2_lo = (wi - 2) * eff_pw
                                    p2_cnt = min(eff_pw, n_tot - p2_lo)
                                    p2_ful = sum(1 for dl in range(p2_cnt) if (p2_lo + dl) >= n_swa_i)
                                    if p2_ful > 0:
                                        kw_w = ksum_w_vmem.at[pl.ds(0, p2_ful * n_seqs)]
                                        pltpu.make_async_copy(kw_w, kw_w, ksum_out_sem.at[sem_cur]).wait()

                            def _do_blk_layer(bs, n_r: int, l_lt64, sub_iota_loc, n_dma=None):
                                km = _read_4d_8rows_u32(
                                    km_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                                )
                                hf = (
                                    _read_4d_8rows_u32(
                                        hf_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                                    )
                                    != jnp.uint32(0)
                                )
                                of = (
                                    (
                                        _read_4d_8rows_u32(
                                            of_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                                        )
                                        != jnp.uint32(0)
                                    )
                                    if kv_pack_bd4
                                    else None
                                )
                                need_s = lo < n_swa_i
                                need_f = (lo + cnt) > n_swa_i
                                d_swa_b = (
                                    [dst_swa_smem[bs + k] for k in range(n_r)]
                                    if (need_s and n_dma is None)
                                    else None
                                )
                                d_ful_b = (
                                    [dst_ful_smem[bs + k] for k in range(n_r)]
                                    if (need_f and n_dma is None)
                                    else None
                                )
                                if has_ksum and need_f:
                                    ks_meta_u32 = _read_4d_8rows_u32(
                                        ksum_fr_vmem, bs, interpret_mode=interpret_mode, n_rows=n_r
                                    )
                                    ks_fr_b = ((ks_meta_u32 & jnp.uint32(1)) != jnp.uint32(0))[:, None, :]
                                    if ksum_n_sub > 1:
                                        m1 = (ks_meta_u32 >> jnp.uint32(1)).astype(jnp.int32)[:, None, :] == sub_iota_loc
                                        ks_match_b = jnp.concatenate([m1, m1], axis=2)
                                    else:
                                        ks_match_b = None
                                    ks_pg_b = (
                                        [ksum_pg_smem[bs + k] for k in range(n_r)]
                                        if n_dma is None
                                        else None
                                    )
                                else:
                                    ks_fr_b = ks_match_b = ks_pg_b = None
                                for dl in range(cnt):
                                    li = lo + dl
                                    sr_base = src_row_smem[li]
                                    lid_off = lid_off_smem[li]
                                    c_out = c_ful_out if li >= n_swa_i else c_swa_out
                                    raw_full = _read_4d_8rows_u32(
                                        kv_chunk_vmem,
                                        sr_base + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    raw = raw_full & jnp.uint32(0xFFFF)
                                    old = _read_4d_8rows_u32(
                                        rmw_vmem,
                                        (rmw_cur + dl) * seq_pad + bs,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    if kv_pack_bd4:
                                        ev = jnp.where(l_lt64, raw, jnp.uint32(0))
                                        od = jnp.where(
                                            l_lt64,
                                            jnp.uint32(0),
                                            _roll_lanes_fast(
                                                ev, 64, interpret_mode=interpret_mode
                                            ),
                                        )
                                        nv = jnp.where(of, od, ev)
                                        sh = jnp.where(hf, nv << jnp.uint32(16), nv)
                                    else:
                                        sh = jnp.where(hf, raw << jnp.uint32(16), raw)
                                    wb = (w_cur + dl) * w_stride + bs
                                    _store_4d_8rows_u32(
                                        w_vmem,
                                        wb,
                                        (old & km) | sh,
                                        interpret_mode=interpret_mode,
                                        n_rows=n_r,
                                    )
                                    if n_dma is None:
                                        d_b = d_ful_b if li >= n_swa_i else d_swa_b
                                        for k in range(n_r):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(wb + k, 1)],
                                                dst_ref=c_out.at[pl.ds(d_b[k] + lid_off, 1)],
                                                sem=out_sem.at[sem_cur],
                                            ).start()
                                    else:
                                        d_sm = dst_ful_smem if li >= n_swa_i else dst_swa_smem

                                        @pl.loop(0, n_dma)
                                        def _dma_t(k, _ds=d_sm, _wb=wb, _lo=lid_off, _co=c_out):
                                            pltpu.make_async_copy(
                                                src_ref=w_vmem.at[pl.ds(_wb + k, 1)],
                                                dst_ref=_co.at[pl.ds(_ds[bs + k] + _lo, 1)],
                                                sem=out_sem.at[sem_cur],
                                            ).start()

                                    if has_ksum and li >= n_swa_i:
                                        k_u32 = raw_full & jnp.uint32(0xFF)
                                        if kv_pack_bd4:
                                            k_u32 = jnp.where(
                                                l_lt64,
                                                k_u32,
                                                _roll_lanes_fast(
                                                    k_u32, 64, interpret_mode=interpret_mode
                                                ),
                                            )
                                        k_b = _fp8_low_byte_to_f32(k_u32)[:, None, :]
                                        ks_r0 = (rmw_cur + dl) * seq_pad + bs
                                        old_fp8 = ksum_rmw_vmem[pl.ds(pl.multiple_of(ks_r0, 8), n_r)]
                                        old_f32 = old_fp8.astype(jnp.float32)
                                        k_max = jnp.where(ks_fr_b, k_b, jnp.maximum(old_f32[:, :, :128], k_b))
                                        k_min = jnp.where(ks_fr_b, k_b, jnp.minimum(old_f32[:, :, 128:], k_b))
                                        upd_fp8 = jnp.concatenate([k_max, k_min], axis=2).astype(
                                            jnp.float8_e4m3fn
                                        )
                                        if ksum_n_sub > 1:
                                            upd_fp8 = jnp.where(ks_match_b, upd_fp8, old_fp8)
                                        ks_wb = (w_cur + dl) * w_stride + bs
                                        ksum_w_vmem[pl.ds(pl.multiple_of(ks_wb, 8), n_r)] = upd_fp8
                                        lk = ksum_lidx_smem[li - n_swa_i]
                                        if n_dma is None:
                                            for k in range(n_r):
                                                ks_dst = jnp.clip(ks_pg_b[k] + lk, 0, n_ksum_pages - 1)
                                                pltpu.make_async_copy(
                                                    src_ref=ksum_w_vmem.at[pl.ds(ks_wb + k, 1)],
                                                    dst_ref=ksum_out_ref.at[pl.ds(ks_dst, 1)],
                                                    sem=ksum_out_sem.at[sem_cur],
                                                ).start()
                                        else:
                                            @pl.loop(0, n_dma)
                                            def _dma_ks_t(k, _wb=ks_wb, _lk=lk, _sc=sem_cur):
                                                ks_dst = jnp.clip(
                                                    ksum_pg_smem[bs + k] + _lk, 0, n_ksum_pages - 1
                                                )
                                                pltpu.make_async_copy(
                                                    src_ref=ksum_w_vmem.at[pl.ds(_wb + k, 1)],
                                                    dst_ref=ksum_out_ref.at[pl.ds(ks_dst, 1)],
                                                    sem=ksum_out_sem.at[_sc],
                                                ).start()

                            @pl.loop(0, n_vb)
                            def _bi_vb(bi):
                                _do_blk_layer(bi * vb_packed, vb_packed, lane_lt_64_vb, sub_iota_vb)

                            if vb_packed > 8:
                                @pl.loop(0, n_rem8)
                                def _bi_r8(ri):
                                    _do_blk_layer(v_end + ri * 8, 8, lane_lt_64_8, sub_iota_8)

                            @pl.when(n_tail > 0)
                            def _bi_t8():
                                _do_blk_layer(n_vec, 8, lane_lt_64_8, sub_iota_8, n_dma=n_tail)

                        @pl.when(~use_fast_vec)
                        def _wave_scalar():
                            w_stride_sc = ((n_act_dec + 7) // 8) * 8

                            def _wr_seq_sc(s_idx, a_idx):
                                qs, ql, act, pos, d_swa, d_ful, pg_ful_v = _seq_meta(s_idx)
                                is_act_dec = act & (ql == 1)

                                @pl.when(is_act_dec)
                                def _pack_sc():
                                    slot = pos & pack_mask
                                    sub_idx = (pos % page_size) // sub_toks if has_ksum else jnp.int32(0)
                                    ks_fresh = ((pos % sub_toks) == 0) if has_ksum else jnp.bool_(False)

                                    def _one_sc(dl: int, li: int):
                                        sr_base = src_row_smem[li]
                                        lid_off = lid_off_smem[li]
                                        c_out = c_ful_out if li >= n_swa_i else c_swa_out
                                        dst_row = (d_ful if li >= n_swa_i else d_swa) + lid_off
                                        raw_u16 = _load_new_kv_1row_u16(
                                            kv_chunk_vmem,
                                            sr_base + qs,
                                            interpret_mode=interpret_mode,
                                        )
                                        u16_ev = (
                                            jnp.where(lane_lt_64, raw_u16, jnp.uint32(0))
                                            if kv_pack_bd4
                                            else raw_u16
                                        )

                                        if not interpret_mode:
                                            wb_s = (w_cur + dl) * w_stride_sc + a_idx
                                            wb_blk = (wb_s // 8) * 8
                                            w_old8 = _read_4d_8rows_u32(
                                                w_vmem, wb_blk, interpret_mode=False
                                            )

                                        @pl.when(slot == 0)
                                        def _s0_sc():
                                            if interpret_mode:
                                                _store_vmem_row_and_dma(
                                                    w_sc_5d,
                                                    dl,
                                                    c_out,
                                                    dst_row,
                                                    u16_ev,
                                                    out_sem,
                                                    interpret_mode=True,
                                                )
                                            else:
                                                upd8 = jnp.where(r_sub8 == (wb_s & 7), u16_ev, w_old8)
                                                _store_4d_8rows_u32(
                                                    w_vmem, wb_blk, upd8, interpret_mode=False
                                                )
                                                pltpu.make_async_copy(
                                                    src_ref=w_vmem.at[pl.ds(wb_s, 1)],
                                                    dst_ref=c_out.at[pl.ds(dst_row, 1)],
                                                    sem=out_sem.at[sem_cur],
                                                ).start()

                                        @pl.when(slot != 0)
                                        def _srmw_sc():
                                            blk_u32 = _read_4d_8rows_u32(
                                                rmw_vmem,
                                                (rmw_cur + dl) * seq_pad + (s_idx // 8) * 8,
                                                interpret_mode=interpret_mode,
                                            )
                                            old_u32 = jnp.sum(
                                                jnp.where(
                                                    r_sub8 == (s_idx & 7),
                                                    blk_u32.astype(jnp.int32),
                                                    jnp.int32(0),
                                                ),
                                                axis=0,
                                                keepdims=True,
                                            ).astype(jnp.uint32)
                                            pk = _pack_kv_slot_rmw_u32(
                                                old_u32,
                                                u16_ev,
                                                slot,
                                                lane_lt_64,
                                                kv_pack_bd4=kv_pack_bd4,
                                                interpret_mode=interpret_mode,
                                            )
                                            if interpret_mode:
                                                _store_vmem_row_and_dma(
                                                    w_sc_5d,
                                                    dl,
                                                    c_out,
                                                    dst_row,
                                                    pk,
                                                    out_sem,
                                                    interpret_mode=True,
                                                )
                                            else:
                                                upd8 = jnp.where(r_sub8 == (wb_s & 7), pk, w_old8)
                                                _store_4d_8rows_u32(
                                                    w_vmem, wb_blk, upd8, interpret_mode=False
                                                )
                                                pltpu.make_async_copy(
                                                    src_ref=w_vmem.at[pl.ds(wb_s, 1)],
                                                    dst_ref=c_out.at[pl.ds(dst_row, 1)],
                                                    sem=out_sem.at[sem_cur],
                                                ).start()

                                        if has_ksum and li >= n_swa_i:
                                            k_u32 = raw_u16 & jnp.uint32(0xFF)
                                            if kv_pack_bd4:
                                                k_u32 = jnp.where(
                                                    lane_lt_64,
                                                    k_u32,
                                                    _roll_lanes_fast(
                                                        k_u32, 64, interpret_mode=interpret_mode
                                                    ),
                                                )
                                            k_b_r = _fp8_low_byte_to_f32(k_u32)[:, None, :]
                                            ks_blk = ksum_rmw_vmem[
                                                pl.ds((rmw_cur + dl) * seq_pad + (s_idx // 8) * 8, 8)
                                            ]
                                            r_msk_256 = (r_sub8 == (s_idx & 7))[:, None, :]
                                            old_max = jnp.sum(
                                                jnp.where(
                                                    r_msk_256,
                                                    ks_blk[:, :, :128].astype(jnp.float32),
                                                    jnp.float32(0.0),
                                                ),
                                                axis=0,
                                                keepdims=True,
                                            )
                                            old_min = jnp.sum(
                                                jnp.where(
                                                    r_msk_256,
                                                    ks_blk[:, :, 128:].astype(jnp.float32),
                                                    jnp.float32(0.0),
                                                ),
                                                axis=0,
                                                keepdims=True,
                                            )
                                            old_fp8_1 = jnp.concatenate([old_max, old_min], axis=2).astype(
                                                jnp.float8_e4m3fn
                                            )
                                            k_max_r = jnp.where(ks_fresh, k_b_r, jnp.maximum(old_max, k_b_r))
                                            k_min_r = jnp.where(ks_fresh, k_b_r, jnp.minimum(old_min, k_b_r))
                                            upd_r = jnp.concatenate([k_max_r, k_min_r], axis=2).astype(
                                                jnp.float8_e4m3fn
                                            )
                                            if ksum_n_sub > 1:
                                                upd_r = jnp.where(sub_iota_1 == sub_idx, upd_r, old_fp8_1)
                                            ksum_w_sc_5d[pl.ds(dl * 8, 8)] = jnp.broadcast_to(
                                                upd_r, (8, ksum_n_sub, 256)
                                            )
                                            ks_dst = jnp.clip(
                                                pg_ful_v + ksum_lidx_smem[li - n_swa_i],
                                                0,
                                                n_ksum_pages - 1,
                                            )
                                            pltpu.make_async_copy(
                                                src_ref=ksum_w_sc_5d.at[pl.ds(dl * 8, 1)],
                                                dst_ref=ksum_out_ref.at[pl.ds(ks_dst, 1)],
                                                sem=ksum_out_sem.at[0],
                                            ).start()

                                    for dl in range(cnt):
                                        _one_sc(dl, lo + dl)
                                    if interpret_mode:
                                        wref = w_sc_5d.at[pl.ds(0, cnt), pl.ds(0, 1)]
                                        pltpu.make_async_copy(wref, wref, out_sem.at[0]).wait()
                                    if has_ksum and n_ful_w > 0:
                                        kwref = ksum_w_sc_5d.at[pl.ds(0, n_ful_w)]
                                        pltpu.make_async_copy(kwref, kwref, ksum_out_sem.at[0]).wait()

                                return a_idx + jnp.where(is_act_dec, jnp.int32(1), jnp.int32(0))

                            if (not interpret_mode) and wi >= 2:
                                @pl.when(n_act_dec > 0)
                                def _wt_sc():
                                    wr = w_vmem.at[pl.ds(0, eff_pw * n_act_dec)]
                                    pltpu.make_async_copy(wr, wr, out_sem.at[sem_cur]).wait()

                            lax.fori_loop(0, n_seqs, _wr_seq_sc, jnp.int32(0))

                    n_drain_rows = jnp.where(use_fast_vec, n_seqs, n_act_dec)
                    drain_out = (
                        use_fast_vec | (n_act_dec > 0)
                        if not interpret_mode
                        else use_fast_vec
                    )

                    @pl.when(drain_out)
                    def _drain_fast_out():
                        cnts0 = [
                            min(eff_pw, n_tot - i * eff_pw)
                            for i in range(n_waves)
                            if (i & 1) == 0
                        ]
                        cnts1 = [
                            min(eff_pw, n_tot - i * eff_pw)
                            for i in range(n_waves)
                            if (i & 1) == 1
                        ]
                        if cnts0:
                            wr0 = w_vmem.at[pl.ds(0, cnts0[-1] * n_drain_rows)]
                            pltpu.make_async_copy(wr0, wr0, out_sem.at[0]).wait()
                        if cnts1:
                            wr1 = w_vmem.at[pl.ds(0, cnts1[-1] * n_drain_rows)]
                            pltpu.make_async_copy(wr1, wr1, out_sem.at[1]).wait()
                        if has_ksum:
                            @pl.when(use_fast_vec)
                            def _drain_ks():
                                ks_cnts0 = [
                                    sum(
                                        1
                                        for dl in range(min(eff_pw, n_tot - i * eff_pw))
                                        if (i * eff_pw + dl) >= n_swa_i
                                    )
                                    for i in range(n_waves)
                                    if (i & 1) == 0
                                ]
                                ks_cnts1 = [
                                    sum(
                                        1
                                        for dl in range(min(eff_pw, n_tot - i * eff_pw))
                                        if (i * eff_pw + dl) >= n_swa_i
                                    )
                                    for i in range(n_waves)
                                    if (i & 1) == 1
                                ]
                                if ks_cnts0 and ks_cnts0[-1] > 0:
                                    kw0 = ksum_w_vmem.at[pl.ds(0, ks_cnts0[-1] * n_seqs)]
                                    pltpu.make_async_copy(kw0, kw0, ksum_out_sem.at[0]).wait()
                                if ks_cnts1 and ks_cnts1[-1] > 0:
                                    kw1 = ksum_w_vmem.at[pl.ds(0, ks_cnts1[-1] * n_seqs)]
                                    pltpu.make_async_copy(kw1, kw1, ksum_out_sem.at[1]).wait()
            else:
                def _prep_unpacked_seq(seq_idx, a_cnt):
                    q_start, q_len, active, _pos, d_swa, d_ful, _pg_ful_v = _seq_meta(seq_idx)
                    is_act = active & (q_len == 1)

                    @pl.when(is_act)
                    def _rec_act():
                        act_q_smem[a_cnt] = q_start
                        dst_swa_smem[a_cnt] = d_swa
                        dst_ful_smem[a_cnt] = d_ful

                    return a_cnt + jnp.where(is_act, jnp.int32(1), jnp.int32(0))

                n_act = lax.fori_loop(0, n_seqs, _prep_unpacked_seq, jnp.int32(0))
                pltpu.make_async_copy(
                    kv_chunk_vmem.at[pl.ds(0, (n_stack_layers + n_extra) * t_tokens)],
                    kv_chunk_vmem.at[pl.ds(0, (n_stack_layers + n_extra) * t_tokens)],
                    kv_in_sem.at[0],
                ).wait()
                n_act8 = n_act // 8
                act8_end = n_act8 * 8

                @pl.when(n_act > 0)
                def _run_unpacked():
                    @pl.loop(0, n_tot)
                    def _li_u(li):
                        sr_base = src_row_smem[li]
                        lid_off = lid_off_smem[li]
                        is_f = li >= n_swa_i

                        def _emit_u(c_out, d_sm):
                            @pl.loop(0, n_act8)
                            def _bi_u(bi):
                                bs = bi * 8
                                for k in range(8):
                                    pltpu.make_async_copy(
                                        src_ref=kv_chunk_vmem.at[
                                            pl.ds(sr_base + act_q_smem[bs + k], 1)
                                        ],
                                        dst_ref=c_out.at[pl.ds(d_sm[bs + k] + lid_off, 1)],
                                        sem=out_sem.at[0],
                                    ).start()

                            @pl.loop(act8_end, n_act)
                            def _t_u(k):
                                pltpu.make_async_copy(
                                    src_ref=kv_chunk_vmem.at[pl.ds(sr_base + act_q_smem[k], 1)],
                                    dst_ref=c_out.at[pl.ds(d_sm[k] + lid_off, 1)],
                                    sem=out_sem.at[0],
                                ).start()

                        @pl.when(~is_f)
                        def _u_s():
                            _emit_u(c_swa_out, dst_swa_smem)

                        @pl.when(is_f)
                        def _u_f():
                            _emit_u(c_ful_out, dst_ful_smem)

                    src = kv_chunk_vmem.at[pl.ds(0, n_tot * n_act)]
                    pltpu.make_async_copy(src, src, out_sem.at[0]).wait()

        if is_packed:
            scratches = [
                pltpu.VMEM(((n_stack_layers + n_extra) * t_tokens, *kv_tail_shape), cache_dtype),
                pltpu.VMEM((2 * eff_pw * seq_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((2 * eff_pw * t_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((eff_pw, 8, 1, 4, 128), cache_dtype),
                pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype),
                pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype),
                *([pltpu.VMEM((t_pad, 1, 4, 128), cache_dtype)] if kv_pack_bd4 else []),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((n_tot,), jnp.int32),
                pltpu.SMEM((n_tot,), jnp.int32),
                *(
                    [
                        pltpu.VMEM((2 * eff_pw * seq_pad, ksum_n_sub, 256), jnp.float8_e4m3fn),
                        pltpu.VMEM((2 * eff_pw * seq_pad, ksum_n_sub, 256), jnp.float8_e4m3fn),
                        pltpu.VMEM((eff_pw * 8, ksum_n_sub, 256), jnp.float8_e4m3fn),
                        pltpu.VMEM((t_pad, 1, 4, 128), jnp.float8_e4m3fn),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SemaphoreType.DMA((2,)),
                        pltpu.SMEM((seq_pad,), jnp.int32),
                        pltpu.SMEM((seq_pad,), jnp.int32),
                        pltpu.SMEM((seq_pad,), jnp.int32),
                        pltpu.SMEM((n_ful_i,), jnp.int32),
                    ]
                    if has_ksum
                    else []
                ),
            ]
        else:
            scratches = [
                pltpu.VMEM(((n_stack_layers + n_extra) * t_tokens, *kv_tail_shape), cache_dtype),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((seq_pad,), jnp.int32),
                pltpu.SMEM((n_tot,), jnp.int32),
                pltpu.SMEM((n_tot,), jnp.int32),
            ]
        out_shape = (
            pltpu.HBM(shape=c_swa_flat.shape, dtype=c_swa_flat.dtype)
            if tpu_version >= 7
            else jax.ShapeDtypeStruct(shape=c_swa_flat.shape, dtype=c_swa_flat.dtype),
            pltpu.HBM(shape=c_ful_flat.shape, dtype=c_ful_flat.dtype)
            if tpu_version >= 7
            else jax.ShapeDtypeStruct(shape=c_ful_flat.shape, dtype=c_ful_flat.dtype),
            *(
                (
                    pltpu.HBM(shape=ksum_flat.shape, dtype=ksum_flat.dtype)
                    if tpu_version >= 7
                    else jax.ShapeDtypeStruct(shape=ksum_flat.shape, dtype=ksum_flat.dtype),
                )
                if has_ksum
                else ()
            ),
        )
        n_hbm_in = (4 if has_ksum else 3) + n_extra
        n_hbm_out = 3 if has_ksum else 2
        aliases = {2 + n_extra: 0, 3 + n_extra: 1}
        if has_ksum:
            aliases[4 + n_extra] = 2
        pallas_kwargs = {
            "grid_spec": pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * n_hbm_in,
                out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * n_hbm_out,
                grid=(1,),
                scratch_shapes=scratches,
            ),
            "out_shape": out_shape,
            "input_output_aliases": aliases,
            "name": (
                f"StepC_write_kv_unified_6d_stack_{'bd4' if kv_pack_bd4 else ('d2' if kv_pack_dense2 else 'u')}"
                f"-p_{page_size}-s_{n_swa_i}-f_{n_ful_i}-e_{n_extra}"
                f"{f'-ks{ksum_n_sub}' if has_ksum else ''}"
            ),
        }
        if interpret_mode:
            pallas_kwargs["interpret"] = (
                pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
                if isinstance(interpret, bool)
                else interpret
            )
        else:
            pallas_kwargs["compiler_params"] = pltpu.CompilerParams(
                dimension_semantics=("arbitrary",),
                disable_bounds_checks=True,
                vmem_limit_bytes=48 * 1024 * 1024,
            )
        kernel = pl.pallas_call(_kernel, **pallas_kwargs)
        kv_s_arg = kv_stack_flat if interpret_mode else pltpu.with_memory_space_constraint(kv_stack_flat, pltpu.HBM)
        ext_args = tuple(
            e if interpret_mode else pltpu.with_memory_space_constraint(e, pltpu.HBM)
            for e in ext_in
        )
        cs_arg = c_swa_flat if interpret_mode else pltpu.with_memory_space_constraint(c_swa_flat, pltpu.HBM)
        cf_arg = c_ful_flat if interpret_mode else pltpu.with_memory_space_constraint(c_ful_flat, pltpu.HBM)
        if has_ksum:
            ks_arg = ksum_flat if interpret_mode else pltpu.with_memory_space_constraint(ksum_flat, pltpu.HBM)
            u_swa, u_ful, u_ks = kernel(meta_packed, kv_s_arg, *ext_args, cs_arg, cf_arg, ks_arg)
            return u_swa.reshape(cs_in.shape), u_ful.reshape(cf_in.shape), u_ks
        u_swa, u_ful = kernel(meta_packed, kv_s_arg, *ext_args, cs_arg, cf_arg)
        return u_swa.reshape(cs_in.shape), u_ful.reshape(cf_in.shape)

    if assume_decode_q1:
        return _run_unified_fast(kv_stack, extra_seq, c_swa, c_ful, k_summary_root)

    q_lens_vec = cu_q_lens[1:] - cu_q_lens[:-1]
    n_s = jnp.clip(distribution[2], 0, max_num_seqs)
    has_multi_q = jnp.any(
        jnp.where(jnp.arange(max_num_seqs) < n_s, q_lens_vec > 1, False)
    )
    return lax.cond(
        has_multi_q,
        lambda args: _fallback_two_pool(*args),
        lambda args: _run_unified_fast(*args),
        (kv_stack, extra_seq, c_swa, c_ful, k_summary_root),
    )
