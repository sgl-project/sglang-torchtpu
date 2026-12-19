# SPDX-License-Identifier: Apache-2.0
"""Unit & TPU7x AOT tests for Wave-148 (dec-rpa-w148, strict 0-ULP):

Under ``_ENABLE_W148_KN_META_HOIST = True`` across ``rpa_v3_decode_fast.py``,
``b1_moe_b2_kernel.py``, and ``b1_moe_b2_kn_kernel.py``:
- Hoist K-layer-invariant SWA sequence metadata & batch header
  (``populate_swa_hoist_smem``) and FULL sequence metadata
  (``populate_ful_hoist_smem``) once before ``@pl.loop(0, K)``.
- Cache FULL RPAd step schedules across K=16 FULL layers in ``ful_hoist_smem[1]``
  (supporting grouped ring4k, pg1 repack, non-grouped ring4k, and n_grp==1
  shared* while cleanly guarding n_grp>1 shared* and alt_source paths).
- Store 4-word metadata (including ``pb_blk``, ``cur_pg``, ``loc_end``) in
  ``_run_repacked_pg1`` whenever SMEM capacity allows.
- Keep ``pg_hbm_buf`` page-window cache warm across FULL layers when SWA does
  not share ``pg_hbm_buf`` inside the loop (``reset_pg_hbm_meta=False``).
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import gc
import os
import pathlib
import symtable
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _make_eager_nan_interpret():
    try:
        return pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            out_of_bounds_reads="raise",
            uninitialized_memory="nan",
        )
    except TypeError:
        return pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True)


def _set_w148_env(tp: int) -> None:
    is_tp16 = tp == 16
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "0" if is_tp16 else "1"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "1" if is_tp16 else "0"
    if not is_tp16:
        os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if is_tp16 else "weighted"
    )
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE"] = "adaptive"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES"] = "3"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE"] = "b64_all"
    os.environ["SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_V2"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_W8"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K"] = "0"


def _run_k4_core_harness(
    *,
    b_toks: int,
    n_act: int,
    kv_lens_arr: np.ndarray,
    cu_q_arr: np.ndarray,
    pps_swa: int,
    pps_ful: int,
    cfg_swa,
    cfg_ful,
    sliding_window: int,
    is_bd4: bool = False,
    use_swa_compact: bool = False,
    swa_compact_w_pg: int | None = None,
    use_pg_hbm_ful: bool = False,
    pg_stride_ful: int = 128,
    shared_dist: np.ndarray | None = None,
    prestart_swa: bool = True,
    enable_w148: bool = True,
    disable_fds: bool = False,
    seed: int = 14801,
):
    """Run a 4-layer (SWA, FULL, SWA, FULL) Pallas core harness under Interpret."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    ip = _make_eager_nan_interpret()
    rng = np.random.default_rng(seed)
    phys = 128 if is_bd4 else 256
    page_size = phys * (4 if is_bd4 else 2)
    q_h = 8 if is_bd4 else 16
    q_out = 8 if is_bd4 else 16
    out_cols = 512 if is_bd4 else 1024

    pool_swa = max(b_toks * pps_swa, n_act * pps_swa) + 8
    pool_ful = max(b_toks * pps_ful, n_act * pps_ful) + 8

    pg_swa_np = np.zeros((b_toks, pps_swa), dtype=np.int32)
    pg_ful_np = np.zeros((b_toks, pps_ful), dtype=np.int32)
    perm_swa = rng.permutation(pool_swa - 4).astype(np.int32)
    perm_ful = rng.permutation(pool_ful - 4).astype(np.int32)
    for s_i in range(n_act):
        # Assign per-seq page slices sequentially modulo pool to fit distinct indices.
        pg_swa_np[s_i] = np.roll(perm_swa, -s_i * pps_swa)[:pps_swa]
        pg_ful_np[s_i] = np.roll(perm_ful, -s_i * pps_ful)[:pps_ful]

    kvc_swa_u8 = rng.integers(
        0x30, 0x3D, size=(pool_swa, phys, 1, 4, 128), dtype=np.uint8
    )
    kvc_ful_u8 = rng.integers(
        0x30, 0x3D, size=(pool_ful, phys, 1, 4, 128), dtype=np.uint8
    )
    kvc_swa = jax.lax.bitcast_convert_type(
        jnp.asarray(kvc_swa_u8, jnp.uint8), jnp.float8_e4m3fn
    )
    kvc_ful = jax.lax.bitcast_convert_type(
        jnp.asarray(kvc_ful_u8, jnp.uint8), jnp.float8_e4m3fn
    )

    q_all = jnp.asarray(
        rng.standard_normal((4, b_toks, q_h, 128)) * 0.12, jnp.bfloat16
    )
    kv_m_all = jax.lax.bitcast_convert_type(
        jnp.asarray(
            rng.integers(0x30, 0x3D, size=(4, b_toks, 1, 4, 128), dtype=np.uint8)
        ),
        jnp.float8_e4m3fn,
    )
    gate_all = jnp.asarray(
        rng.standard_normal((4, b_toks, out_cols)) * 0.1, jnp.bfloat16
    )

    ckv_swa = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps_swa * page_size)
    ckv_ful = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps_ful * page_size)
    dt_swa = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    if shared_dist is None:
        dt_ful = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    else:
        dt_ful = jnp.asarray(shared_dist, dtype=jnp.int32)

    kvl_j = jnp.asarray(kv_lens_arr, dtype=jnp.int32)
    cuq_j = jnp.asarray(cu_q_arr, dtype=jnp.int32)
    pg_swa_flat = jnp.asarray(pg_swa_np.reshape(-1), dtype=jnp.int32)
    pg_ful_flat = jnp.asarray(pg_ful_np.reshape(-1), dtype=jnp.int32)

    grp_swa = cfg_swa.swabatch_group_size
    slot_pg_swa = max(grp_swa * cfg_swa.max_ring_pages, cfg_swa.max_ring_pages)
    if cfg_ful.loop_kind == "ring4k":
        slot_pg_ful = max(
            cfg_ful.ring_group_size * cfg_ful.max_ring_pages,
            cfg_ful.max_ring_pages,
        )
    else:
        p_g = max(cfg_ful.priv_group_size, 1)
        p_b = cfg_ful.priv_blk_pages if cfg_ful.priv_blk_pages > 0 else cfg_ful.max_ring_pages
        slot_pg_ful = max(cfg_ful.max_ring_pages, p_g * p_b)

    max_slots = max(cfg_swa.num_slots, cfg_ful.num_slots)
    max_slot_pg = max(slot_pg_swa, slot_pg_ful)

    sh_g_ful = cfg_ful.shared_group_size or (
        16 if cfg_ful.loop_kind == "shared16" else 0
    )
    rg_g_ful = (
        cfg_ful.ring_group_size if cfg_ful.loop_kind == "ring4k" else 1
    )
    state_rows = q_out * max(sh_g_ful, rg_g_ful, grp_swa, 1)
    init_sv_rows = ((b_toks + 31) // 32) * 32

    max_blks_4k = rpa_mod.cdiv(max(pps_ful, 1), cfg_ful.max_ring_pages)
    if cfg_ful.loop_kind == "ring4k":
        p1_safe = b_toks + (b_toks * pps_ful) // max(
            cfg_ful.ring_group_size * cfg_ful.max_ring_pages, 1
        )
        smem_cap = 2 + max_slots + 4 * max(b_toks * max_blks_4k, p1_safe)
    elif sh_g_ful > 0:
        p_g = max(cfg_ful.priv_group_size, 1)
        p_b = cfg_ful.priv_blk_pages if cfg_ful.priv_blk_pages > 0 else cfg_ful.max_ring_pages
        p1_safe = sh_g_ful + (b_toks * pps_ful) // max(p_g * p_b, 1)
        smem_cap = 2 + max_slots + 4 * max(sh_g_ful * max_blks_4k, p1_safe)
    else:
        smem_cap = 2 + max_slots + 4 * b_toks

    vmem = pltpu.VMEM
    smem = pltpu.SMEM
    sem = pltpu.SemaphoreType.DMA

    pg_swa_spc = pl.BlockSpec(memory_space=pltpu.HBM if use_swa_compact else pltpu.SMEM)
    pg_ful_spc = pl.BlockSpec(memory_space=pltpu.HBM if use_pg_hbm_ful else pltpu.SMEM)
    in_specs = (
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pg_swa_spc,
        pg_ful_spc,
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    out_shape = jax.ShapeDtypeStruct((4, b_toks, out_cols), jnp.bfloat16)
    out_spec = pl.BlockSpec(memory_space=pltpu.HBM)

    scratch_shapes = [
        vmem((b_toks, q_h, 128), jnp.bfloat16),
        vmem((b_toks, 1, 4, 128), jnp.float8_e4m3fn),
        vmem((b_toks, out_cols), jnp.bfloat16),
        vmem((b_toks, out_cols), jnp.bfloat16),
        vmem((max_slots, max_slot_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        vmem((3, state_rows, 128), jnp.float32),
        vmem((b_toks, q_out, 128), jnp.bfloat16),
        vmem((2, init_sv_rows, q_out, 128), jnp.float32),
        smem((smem_cap,), jnp.int32),
        sem((max_slots,)),
    ]
    if use_pg_hbm_ful or use_swa_compact:
        buf_words = 2 * pg_stride_ful
        scratch_shapes.extend([
            smem((buf_words,), jnp.int32),
            smem((4,), jnp.int32),
            sem((1,)),
        ])
    if use_swa_compact:
        scratch_shapes.append(smem((b_toks * swa_compact_w_pg,), jnp.int32))
    if enable_w148:
        scratch_shapes.append(smem((2 + 3 * b_toks,), jnp.int32))
        scratch_shapes.append(smem((2 + 4 * b_toks,), jnp.int32))

    def _kern(*refs):
        it = iter(refs)
        kvl_r, pg_s_hbm, pg_f_ref = next(it), next(it), next(it)
        cuq_r, ckv_s_r, ckv_f_r = next(it), next(it), next(it)
        dt_s_r, dt_f_r = next(it), next(it)
        q_hbm, km_hbm, gt_hbm = next(it), next(it), next(it)
        kvc_s_hbm, kvc_f_hbm = next(it), next(it)
        out_hbm = next(it)

        q_vm, km_vm, gt_vm, o_out_vm = next(it), next(it), next(it), next(it)
        bkv_vm, st_vm, o_vm, isv_vm = next(it), next(it), next(it), next(it)
        wr_sm, bkv_sems = next(it), next(it)

        if use_pg_hbm_ful or use_swa_compact:
            pg_buf, pg_meta, pg_sem = next(it), next(it), next(it)
        else:
            pg_buf = pg_meta = pg_sem = None
        if use_swa_compact:
            swa_cmp_sm = next(it)
            rpa_mod.compact_swa_page_indices_smem(
                kv_lens_ref=kvl_r,
                page_indices_hbm_ref=pg_s_hbm,
                cu_kv_lens_ref=ckv_s_r,
                distribution_ref=dt_s_r,
                compact_smem_ref=swa_cmp_sm,
                pg_hbm_buf=pg_buf,
                pg_hbm_meta=pg_meta,
                pg_hbm_sem=pg_sem,
                w_pg=swa_compact_w_pg,
                page_size=page_size,
                sliding_window=sliding_window,
                dq=1,
            )
            pg_s_use = swa_cmp_sm
        else:
            pg_s_use = pg_s_hbm

        if pg_meta is not None and use_pg_hbm_ful:
            pg_meta[0] = 0
            pg_meta[1] = 0
            pg_meta[2] = -1
            pg_meta[3] = -1

        if enable_w148:
            swa_h_sm, ful_h_sm = next(it), next(it)
            rpa_mod.populate_swa_hoist_smem(
                kv_lens_ref=kvl_r,
                cu_q_lens_ref=cuq_r,
                cu_kv_lens_ref=ckv_s_r,
                distribution_ref=dt_s_r,
                swa_hoist_smem=swa_h_sm,
                page_size=page_size,
                sliding_window=sliding_window,
                swa_compact_w_pg=swa_compact_w_pg,
                dq=1,
            )
            rpa_mod.populate_ful_hoist_smem(
                kv_lens_ref=kvl_r,
                cu_q_lens_ref=cuq_r,
                cu_kv_lens_ref=ckv_f_r,
                distribution_ref=dt_f_r,
                ful_hoist_smem=ful_h_sm,
                page_size=page_size,
                dq=1,
            )
        else:
            swa_h_sm = ful_h_sm = None

        for li in range(4):
            is_f = (li % 2) == 1
            pltpu.sync_copy(q_hbm.at[li], q_vm)
            pltpu.sync_copy(km_hbm.at[li], km_vm)
            pltpu.sync_copy(gt_hbm.at[li], gt_vm)
            cfg_l = cfg_ful if is_f else cfg_swa
            if is_f:
                st_rows_l = q_out * (
                    sh_g_ful
                    if cfg_ful.loop_kind.startswith("shared")
                    else (cfg_ful.ring_group_size if cfg_ful.loop_kind == "ring4k" else 1)
                )
            else:
                st_rows_l = q_out * grp_swa
            st_l = (
                st_vm
                if st_rows_l == state_rows
                else st_vm.at[:, pl.ds(0, st_rows_l), :]
            )
            bkv_l = (
                bkv_vm
                if cfg_l.num_slots == max_slots and bkv_vm.shape[1] == (slot_pg_ful if is_f else slot_pg_swa)
                else bkv_vm.at[pl.ds(0, cfg_l.num_slots), pl.ds(0, slot_pg_ful if is_f else slot_pg_swa)]
            )
            sems_l = (
                bkv_sems
                if cfg_l.num_slots == max_slots
                else bkv_sems.at[pl.ds(0, cfg_l.num_slots)]
            )
            pre_s = None
            if (not is_f) and prestart_swa:
                pre_s = rpa_mod.prepare_and_start_rpad_dmas(
                    kv_lens_ref=kvl_r,
                    page_indices_ref=pg_s_use,
                    cu_q_lens_ref=cuq_r,
                    cu_kv_lens_ref=ckv_s_r,
                    distribution_ref=dt_s_r,
                    kv_cache_hbm_ref=kvc_s_hbm,
                    bkv_vmem_ref=bkv_l,
                    bkv_sems=sems_l,
                    sliding_window=sliding_window,
                    cfg=cfg_swa,
                    one_block_per_seq=True,
                    decode_query_size=1,
                    kv_pack_dense2=(not is_bd4),
                    kv_pack_bd4=is_bd4,
                    interpret_mode=True,
                    b_tokens=b_toks,
                    init_sv_vmem_ref=isv_vm,
                    use_grp_vec=True,
                    swa_compact_w_pg=swa_compact_w_pg,
                    swa_hoist_smem=(swa_h_sm if enable_w148 else None),
                )
            rpa_mod._run_rpad_vmem_core(
                kv_lens_ref=kvl_r,
                page_indices_ref=(pg_f_ref if is_f else pg_s_use),
                cu_q_lens_ref=cuq_r,
                cu_kv_lens_ref=(ckv_f_r if is_f else ckv_s_r),
                distribution_ref=(dt_f_r if is_f else dt_s_r),
                q_vmem_ref=q_vm,
                kv_merged_vmem_ref=km_vm,
                gate_vmem_ref=gt_vm,
                kv_cache_hbm_ref=(kvc_f_hbm if is_f else kvc_s_hbm),
                o_out_vmem_ref=o_out_vm,
                updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_l,
                state_vmem_ref=st_l,
                o_vmem_ref=o_vm,
                kv_write_vmem_ref=None,
                init_sv_vmem_ref=isv_vm,
                written_cnt_smem_ref=wr_sm,
                bkv_sems=sems_l,
                cache_write_sem=None,
                sm_scale=128.0**-0.5,
                sliding_window=(None if is_f else sliding_window),
                k_scale=0.1,
                v_scale=0.13,
                cfg=cfg_l,
                one_block_per_seq=True,
                decode_query_size=1,
                in_kernel_pack2=True,
                has_gate=True,
                out_norm_eps=1e-5,
                kv_pack_dense2=(not is_bd4),
                interpret_mode=True,
                prestarted_bkv_state=pre_s,
                use_grp_vec=(
                    True
                    if (not is_f) or (cfg_l.loop_kind == "ring4k" and cfg_l.ring_group_size > 1)
                    else False
                ),
                skip_kv_write=True,
                kv_pack_bd4=is_bd4,
                swa_compact_w_pg=(None if is_f else swa_compact_w_pg),
                **(
                    dict(
                        pg_hbm_buf=pg_buf,
                        pg_hbm_meta=pg_meta,
                        pg_hbm_sem=pg_sem,
                        reset_pg_hbm_meta=(not enable_w148),
                    )
                    if (is_f and use_pg_hbm_ful)
                    else {}
                ),
                **(
                    dict(
                        swa_hoist_smem=swa_h_sm,
                        ful_hoist_smem=ful_h_sm,
                        cache_ful_sched=True,
                        ful_sched_meta_off=(2 + max_slots if is_f else None),
                    )
                    if enable_w148
                    else {}
                ),
            )
            pltpu.sync_copy(o_out_vm, out_hbm.at[li])

    with (
        mock.patch.object(rpa_mod, "_ENABLE_W148_KN_META_HOIST", enable_w148),
        mock.patch.object(
            rpa_mod,
            "_ENABLE_W124_PG1_TAIL_PIPE",
            (False if disable_fds else rpa_mod._ENABLE_W124_PG1_TAIL_PIPE),
        ),
    ):
        out = pl.pallas_call(
            _kern,
            out_shape=out_shape,
            in_specs=in_specs,
            out_specs=out_spec,
            grid=(1,),
            scratch_shapes=tuple(scratch_shapes),
            interpret=ip,
        )(
            kvl_j,
            pg_swa_flat,
            pg_ful_flat,
            cuq_j,
            ckv_swa,
            ckv_ful,
            dt_swa,
            dt_ful,
            q_all,
            kv_m_all,
            gate_all,
            kvc_swa,
            kvc_ful,
        )
    out_np = np.asarray(out)
    u16_np = np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))
    return out_np, u16_np


class TestMuseW9DecRpaW148(unittest.TestCase):
    def test_w148_ast_compile_recursive_symtable_and_zero_bare_env(self):
        """Verify AST compile, recursive symtable unbound=0, and 0 added prod bare os.environ."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertTrue(bool(rpa_mod._ENABLE_W148_KN_META_HOIST))
        for path_str in (rpa_mod.__file__, mkb.__file__, mkkn.__file__, __file__):
            src = pathlib.Path(path_str).read_text()
            tree = ast.parse(src, filename=path_str)
            compile(tree, path_str, "exec")

            root_tbl = symtable.symtable(src, path_str, "exec")
            top_names = (
                set(root_tbl.get_identifiers())
                | set(dir(builtins))
                | {"__file__", "__name__", "__package__", "__builtins__", "__doc__"}
            )
            unbound = []

            def _walk(tbl):
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top_names:
                        unbound.append((tbl.get_name(), sym.get_name()))
                for child in tbl.get_children():
                    _walk(child)

            _walk(root_tbl)
            self.assertEqual(unbound, [], f"Unbound globals in {path_str}: {unbound}")

            if path_str != __file__:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                    ):
                        self.fail(f"Unexpected bare os.environ in {path_str}")

    def test_w148_interpret_k4_swa_and_ful_hoist_0ulp_parity(self):
        """Race-checked eager NaN Interpret 0-ULP across 4-layer SWA+FULL cross-layer hoist."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        base_cfg = rpa_mod.DecodeFastConfig(
            num_slots=3,
            chunk_sz=8192,
            loop_kind="swabatch",
            max_ring_pages=4,
            lazy_slot_zero=True,
            pv_bf16=True,
            hoist_new_kv=True,
            fold_col=True,
            dense2_group=True,
            swabatch_group_size=4,
        )
        # Case 1: B=16 SWA g=4 + FULL ring4k g=2 (pg1_4w + ful_sched cache + SWA hoist).
        kvl_1 = np.array(
            [1800, 1, 0, 16384, 513, 3071, 8192, 4097, 2500, 512, 16384, 1024, 0, 17, 1500, 0],
            dtype=np.int32,
        )
        n_act_1 = 14
        cu_q_1 = np.arange(len(kvl_1) + 1, dtype=np.int32)
        cu_q_1[n_act_1:] = n_act_1
        cfg_swa_1 = dataclasses.replace(base_cfg, swabatch_group_size=4, max_ring_pages=4)
        cfg_ful_pg1 = dataclasses.replace(
            base_cfg,
            loop_kind="ring4k",
            chunk_sz=8192,
            max_ring_pages=16,
            ring_group_size=2,
            num_slots=3,
        )
        # Case 2: Non-grouped ring4k with inactive & zero-KV seqs + SWA compact + HBM pg cache.
        kvl_2 = np.array([1, 0, 3073, 4095, 8192, 12289, 2049, 0], dtype=np.int32)
        n_act_2 = 7
        cu_q_2 = np.arange(len(kvl_2) + 1, dtype=np.int32)
        cu_q_2[n_act_2:] = n_act_2
        cfg_ful_scalar = dataclasses.replace(
            base_cfg,
            loop_kind="ring4k",
            chunk_sz=4096,
            max_ring_pages=8,
            ring_group_size=1,
            num_slots=3,
        )
        # Case 3: shared16 n_grp=1 (cache_ful_sched=True) and n_grp=2 (cache guarded, seq hoist on).
        kvl_sh1 = np.full((16,), 6144, dtype=np.int32)
        kvl_sh1[3] = 2048
        kvl_sh1[7] = 10000
        cfg_ful_sh16 = dataclasses.replace(
            base_cfg,
            loop_kind="shared16",
            shared_group_size=16,
            chunk_sz=8192,
            max_ring_pages=16,
            priv_group_size=2,
            priv_blk_pages=8,
            num_slots=3,
        )
        kvl_sh2 = np.full((32,), 6144, dtype=np.int32)
        kvl_sh2[1] = 2048
        kvl_sh2[17] = 9217
        kvl_sh2[29] = 1536

        cfg_swa_4 = dataclasses.replace(base_cfg, swabatch_group_size=4, max_ring_pages=4, num_slots=4)
        kvl_1_k0 = kvl_1.copy()
        kvl_1_k0[0] = 1
        kvl_2_k0 = kvl_2.copy()
        kvl_2_k0[0] = 1
        kvl_sh1_s0 = kvl_sh1.copy()
        kvl_sh1_s0[0] = 2048
        cfg_ful_g4 = dataclasses.replace(
            base_cfg,
            loop_kind="ring4k",
            chunk_sz=4096,
            max_ring_pages=8,
            ring_group_size=4,
            num_slots=3,
        )

        cases = (
            (
                "d2_ring4k_pg1_4w_mix",
                dict(
                    b_toks=16,
                    n_act=n_act_1,
                    kv_lens_arr=kvl_1,
                    cu_q_arr=cu_q_1,
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_pg1,
                    sliding_window=1024,
                    prestart_swa=True,
                    seed=14801,
                ),
            ),
            (
                "d2_ring4k_pg1_4w_pghbm",
                dict(
                    b_toks=16,
                    n_act=n_act_1,
                    kv_lens_arr=kvl_1,
                    cu_q_arr=cu_q_1,
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_pg1,
                    sliding_window=1024,
                    use_pg_hbm_ful=True,
                    pg_stride_ful=128,
                    prestart_swa=True,
                    seed=14807,
                ),
            ),
            (
                "d2_ring4k_unif_cache",
                dict(
                    b_toks=16,
                    n_act=16,
                    kv_lens_arr=np.full((16,), 16384, dtype=np.int32),
                    cu_q_arr=np.arange(17, dtype=np.int32),
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_pg1,
                    sliding_window=1024,
                    prestart_swa=True,
                    seed=14806,
                ),
            ),
            (
                "d2_swa_compact_scalar4k_pghbm",
                dict(
                    b_toks=8,
                    n_act=n_act_2,
                    kv_lens_arr=kvl_2,
                    cu_q_arr=cu_q_2,
                    pps_swa=26,
                    pps_ful=26,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_scalar,
                    sliding_window=1024,
                    use_swa_compact=True,
                    swa_compact_w_pg=3,
                    use_pg_hbm_ful=True,
                    pg_stride_ful=128,
                    prestart_swa=True,
                    seed=14802,
                ),
            ),
            (
                "d2_shared16_ngrp1",
                dict(
                    b_toks=16,
                    n_act=16,
                    kv_lens_arr=kvl_sh1,
                    cu_q_arr=np.arange(17, dtype=np.int32),
                    pps_swa=6,
                    pps_ful=24,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_sh16,
                    sliding_window=1024,
                    shared_dist=np.array([16, 16, 16, 4], dtype=np.int32),
                    prestart_swa=False,
                    seed=14803,
                ),
            ),
            (
                "d2_shared16_ngrp2_guard",
                dict(
                    b_toks=32,
                    n_act=32,
                    kv_lens_arr=kvl_sh2,
                    cu_q_arr=np.arange(33, dtype=np.int32),
                    pps_swa=6,
                    pps_ful=24,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_sh16,
                    sliding_window=1024,
                    shared_dist=np.array([32, 32, 32, 4, 2], dtype=np.int32),
                    prestart_swa=True,
                    seed=14804,
                ),
            ),
            (
                "bd4_ring4k_pg1_4w",
                dict(
                    b_toks=8,
                    n_act=7,
                    kv_lens_arr=np.array([1800, 1, 16384, 513, 3071, 8192, 4097, 0], dtype=np.int32),
                    cu_q_arr=np.array([0, 1, 2, 3, 4, 5, 6, 7, 7], dtype=np.int32),
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_1,
                    cfg_ful=cfg_ful_pg1,
                    sliding_window=1024,
                    is_bd4=True,
                    prestart_swa=True,
                    seed=14805,
                ),
            ),
            (
                "d2_ring4k_swa4_ful3_kvl0_1",
                dict(
                    b_toks=16,
                    n_act=n_act_1,
                    kv_lens_arr=kvl_1_k0,
                    cu_q_arr=cu_q_1,
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_4,
                    cfg_ful=cfg_ful_pg1,
                    sliding_window=1024,
                    prestart_swa=True,
                    seed=14808,
                ),
            ),
            (
                "d2_scalar4k_swa4_ful3_kvl0_1",
                dict(
                    b_toks=8,
                    n_act=n_act_2,
                    kv_lens_arr=kvl_2_k0,
                    cu_q_arr=cu_q_2,
                    pps_swa=26,
                    pps_ful=26,
                    cfg_swa=cfg_swa_4,
                    cfg_ful=cfg_ful_scalar,
                    sliding_window=1024,
                    use_swa_compact=True,
                    swa_compact_w_pg=3,
                    use_pg_hbm_ful=True,
                    pg_stride_ful=128,
                    prestart_swa=True,
                    seed=14809,
                ),
            ),
            (
                "d2_shared16_ngrp1_swa4_ful3_sh0",
                dict(
                    b_toks=16,
                    n_act=16,
                    kv_lens_arr=kvl_sh1_s0,
                    cu_q_arr=np.arange(17, dtype=np.int32),
                    pps_swa=6,
                    pps_ful=24,
                    cfg_swa=cfg_swa_4,
                    cfg_ful=cfg_ful_sh16,
                    sliding_window=1024,
                    shared_dist=np.array([16, 16, 16, 4], dtype=np.int32),
                    prestart_swa=False,
                    seed=14810,
                ),
            ),
            (
                "d2_ring4k_g4_pg1_repack_no_fds",
                dict(
                    b_toks=16,
                    n_act=n_act_1,
                    kv_lens_arr=kvl_1_k0,
                    cu_q_arr=cu_q_1,
                    pps_swa=6,
                    pps_ful=34,
                    cfg_swa=cfg_swa_4,
                    cfg_ful=cfg_ful_g4,
                    sliding_window=1024,
                    prestart_swa=True,
                    disable_fds=True,
                    seed=14811,
                ),
            ),
        )
        for lbl, kw in cases:
            with self.subTest(lbl=lbl):
                o0, u0 = _run_k4_core_harness(enable_w148=False, **kw)
                o1, u1 = _run_k4_core_harness(enable_w148=True, **kw)
                n_a = kw["n_act"]
                neq = int(np.sum(u0[:, :n_a] != u1[:, :n_a]))
                md = float(np.max(np.abs(o0[:, :n_a].astype(np.float32) - o1[:, :n_a].astype(np.float32))))
                self.assertTrue(np.all(np.isfinite(o1[:, :n_a])), lbl)
                print(f"W148_K4_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
                self.assertEqual(neq, 0, lbl)
                self.assertEqual(md, 0.0, lbl)
                gc.collect()

    def test_w148_k62_tpu7x_aot_hoist_smem_guards(self):
        """Verify K=62 TPU7x AOT wires hoist buffers cleanly while guarding 960 KiB SMEM."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(
                sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
            ),
            ("model",),
        )
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(
                sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
            ),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        orig_pc = pl.pallas_call
        k_vecs, k_moe, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = (
            63,
            62,
            256,
            4096,
            4096,
            8192,
            512,
            4,
            8192,
        )

        def _compile_case(tp: int, b_w: int, pps_f: int, sh_g: int, *, aot: bool):
            _set_w148_env(tp)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            phys = 256 if tp == 8 else 128
            pfx = "tp16," if tp == 16 else ""
            if sh_g > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                rm_f = (
                    f"{pfx}w8,c4096,shared{sh_g},q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
                )
                dist_f_len = 3 + (b_w // sh_g)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                dist_f_len = 3
            r_pair = b_w // (tp // 2)
            wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
            vcols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols,
                            post_cols=h_dim,
                            qkv_cols=qkv_cols,
                            gate_cols=gate_cols,
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            pps_s = 64
            raw_args = [
                s((k_moe, 4), jnp.int32),
                s((r_pair, hidden), jnp.float32),
                s((b_w,), jnp.int32),
                s((b_w * pps_s,), jnp.int32),
                s((b_w * pps_f,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((dist_f_len,), jnp.int32),
                s(wo_sh, jnp.float8_e4m3fn),
                s((k_moe, hidden, pre_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, e_tot), jnp.bfloat16),
                s((k_moe, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, e_loc, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
                s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
                s((k_vecs, 2, vcols), jnp.float32),
                s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32),
                s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, 4, tp * n_rep), jnp.int32),
            ]
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "rpa_cfg_ful" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
                low = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1],
                            None,
                            a[0],
                            a[2],
                            a[3],
                            a[4],
                            a[5],
                            a[6],
                            a[7],
                            a[8],
                            a[9],
                            a[10],
                            a[11],
                            a[12],
                            a[13],
                            a[14],
                            a[15],
                            a[16],
                            a[17],
                            a[18],
                            a[19],
                            a[20],
                            a[21],
                            cos_sin_step=a[22],
                            rep_w1_stack=a[23],
                            rep_s1_stack=a[24],
                            rep_w2_stack=a[25],
                            rep_s2_stack=a[26],
                            replica_meta_stack=a[27],
                            world_size=tp,
                            has_rope_any=True,
                            swa_has_rope=True,
                            ful_has_rope=False,
                            rpa_sliding_window_swa=2047,
                            rpa_mode_str_swa=rm_s,
                            rpa_mode_str_ful=rm_f,
                            kv_pack_dense2=(tp == 8),
                            kv_pack_bd4=(tp == 16),
                            replica_cost_mode=("tiles" if tp == 16 else "weighted"),
                            ep_axis_name="model",
                            allow_large_b=(b_w >= 128),
                            final_norm_only_last=True,
                            final_eps=1e-6,
                            final_scale_input=True,
                            l0_attn_first=True,
                        ),
                        mesh=mesh,
                        in_specs=(P(),) * len(raw_args),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*sh)
                im_kb = None
                if aot:
                    comp = low.compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        aot_cases = (
            (8, 64, 128, 0, True, 5600.0),
            (8, 128, 128, 0, True, 6500.0),
            (8, 256, 256, 0, True, 6500.0),
            (8, 256, 256, 64, False, None),
            (8, 384, 128, 0, False, None),
            (8, 512, 128, 0, True, 7200.0),
            (16, 128, 128, 0, True, 6500.0),
        )
        for tp, bw, pf, sg, aot, cap_kb in aot_cases:
            kw, im_kb = _compile_case(tp, bw, pf, sg, aot=aot)
            want_ful = (
                ((bw <= 384) and ((sg == 0) or (bw <= 128) or (bw <= sg)))
                or (tp == 8 and bw == 512 and sg == 0 and bool(kw["pg_ful_in_hbm"]))
            )
            want_swa = (bw <= 384) or want_ful
            self.assertEqual(bool(kw["use_swa_hoist"]), want_swa, (tp, bw, pf, sg))
            self.assertEqual(bool(kw["use_ful_hoist"]), want_ful, (tp, bw, pf, sg))
            if aot:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (tp, bw, pf, im_kb, cap_kb))
                print(
                    f"W148_AOT TP={tp} B={bw} pps={pf} sh={sg} swa_h={kw['use_swa_hoist']} "
                    f"ful_h={kw['use_ful_hoist']} imem={im_kb:.1f}KB",
                    flush=True,
                )

    def test_w148_cache_ful_sched_guard_for_non_swabatch_is_full0(self):
        """Verify cache_ful_sched is guarded off when is_full=0 layers use ring4k/shared*."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(
                sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
            ),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        orig_core = rpa_mod._run_rpad_vmem_core
        tp, b_w, r_pair, k_moe, k_vecs = 8, 64, 16, 62, 63
        e_loc, h_dim, i_dim, n1_dim, sb, n_rep, hidden = 32, 4096, 4096, 8192, 512, 4, 8192
        o_in, qkv_cols, gate_cols, pre_cols, phys = 1024, 1280, 1024, 4096, 256
        vcols = (
            (
                sum(
                    w
                    for _, _, w in mkk2.step_c_vecs_f32_layout(
                        pre_cols=pre_cols,
                        post_cols=h_dim,
                        qkv_cols=qkv_cols,
                        gate_cols=gate_cols,
                    )
                )
                + 127
            )
            // 128
        ) * 128

        def _spy_cache_flags(sw_swa: int | None, rm_swa: str) -> list[bool]:
            _set_w148_env(tp)
            rm_ful = "w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
            pps_s = 128 if sw_swa is None else 64
            raw_args = [
                s((k_moe, 4), jnp.int32),
                s((r_pair, hidden), jnp.float32),
                s((b_w,), jnp.int32),
                s((b_w * pps_s,), jnp.int32),
                s((b_w * 128,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((3,), jnp.int32),
                s((k_moe, o_in, hidden), jnp.float8_e4m3fn),
                s((k_moe, hidden, pre_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, 256), jnp.bfloat16),
                s((k_moe, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, e_loc, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
                s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
                s((k_vecs, 2, vcols), jnp.float32),
                s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32),
                s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, 4, tp * n_rep), jnp.int32),
            ]
            seen_flags: list[bool] = []

            def _core_spy(*pa, **pkw):
                if pkw.get("sliding_window") is None:
                    seen_flags.append(bool(pkw.get("cache_ful_sched", False)))
                return orig_core(*pa, **pkw)

            with mock.patch.object(rpa_mod, "_run_rpad_vmem_core", side_effect=_core_spy), jax.set_mesh(mesh8):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in raw_args)
                jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1],
                            None,
                            a[0],
                            a[2],
                            a[3],
                            a[4],
                            a[5],
                            a[6],
                            a[7],
                            a[8],
                            a[9],
                            a[10],
                            a[11],
                            a[12],
                            a[13],
                            a[14],
                            a[15],
                            a[16],
                            a[17],
                            a[18],
                            a[19],
                            a[20],
                            a[21],
                            cos_sin_step=a[22],
                            rep_w1_stack=a[23],
                            rep_s1_stack=a[24],
                            rep_w2_stack=a[25],
                            rep_s2_stack=a[26],
                            replica_meta_stack=a[27],
                            world_size=tp,
                            has_rope_any=True,
                            swa_has_rope=True,
                            ful_has_rope=False,
                            rpa_sliding_window_swa=sw_swa,
                            rpa_mode_str_swa=rm_swa,
                            rpa_mode_str_ful=rm_ful,
                            kv_pack_dense2=True,
                            kv_pack_bd4=False,
                            replica_cost_mode="weighted",
                            ep_axis_name="model",
                            allow_large_b=False,
                            final_norm_only_last=True,
                            final_eps=1e-6,
                            final_scale_input=True,
                            l0_attn_first=True,
                        ),
                        mesh=mesh8,
                        in_specs=(P(),) * len(raw_args),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                ).lower(*sh)
            jax.clear_caches()
            gc.collect()
            return seen_flags

        sw_flags = _spy_cache_flags(2047, "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest")
        self.assertTrue(sw_flags and all(sw_flags), sw_flags)
        rg_flags = _spy_cache_flags(None, "w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest")
        self.assertTrue(rg_flags and not any(rg_flags), rg_flags)


if __name__ == "__main__":
    unittest.main()
