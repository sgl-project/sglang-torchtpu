"""Unit tests for dec-rpa-w157: SWA compaction + BD4 compacted keep_pg_smem + W2 SWA g=4s3 (0-ULP).

Covers:
1. Lowering SWA page-table compaction threshold (`min_pgs=8192`) on TP=16 BD4 `B=256`
   and `B=128` (`pg_ful > 260 KiB`), plus capping compact staging stride `pg_swa_stride`
   to `O(1) align_to(w_pg + 128, 128) = 256` (`2 KiB` vs `11..40 KiB` when SGLang sets
   `pps_swa == pps_ful`), unlocking `keep_pg_smem` up to `274 KiB` at `B=256` (`128K..136K`
   incl. `+1`-page `P273`: `-6.18%`, `140K P281` guarded in HBM) and `289 KiB` at `B=128`
   (`272K..288K` incl. `+1`-page `P577`: `-5.94%`, `280K P561` `-96.77%` spill rescue),
   with combined SMEM `<= 320 KiB` when compacted (preserving `260/232/252 KiB` & `295 KiB`
   when uncompacted).
2. W2 (`lhs_fp8=False`, Policy #27838) I-cache SWA `swabatch g=4, s=3`:
   - TP=16 BD4 `B=256` `SH32` (`sh_grp_ful == 32`) `pps_ful >= 96` (`48K..256K`: `-0.55%..-0.61%`
     vs `g=8,s=4` on `w_pg=5`, `-219..-235KB` IMEM; stacks with `swa_compact` to `-6.93% / -296KB`
     at `128K` & `+3.23%/+1.72%/+1.67%` `u222` E2E; keeps `RG`, `SH64`, and `< 48K` at `g=8,s=4`).
   - TP=8 D2 `B=512` shared (`sh_grp_ful > 0`) `pps_ful >= 64` (`64K/128K`: `-0.39%..-0.71%`,
     `-538..-540KB` IMEM; keeps non-shared `RG`, `W4`, and `< 64K` untouched).
3. Race-detected eager NaN Interpret `0-ULP` parity + `K=62` TPU7x AOT contracts & guards.
"""
from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
import gc
import io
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


def _set_w157_env(tp: int, *, lhs_fp8: str = "0") -> None:
    is_tp16 = tp == 16
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "0" if is_tp16 else "1"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "1" if is_tp16 else "0"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "0" if is_tp16 else "1"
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = lhs_fp8
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE"] = "statx"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = "128"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M"] = "32"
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
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "0"


def _run_bd4_k4_pg_harness(
    *,
    b_toks: int,
    n_act: int,
    kv_lens_arr: np.ndarray,
    cu_q_arr: np.ndarray,
    pps_swa: int,
    pps_ful: int,
    cfg_swa,
    cfg_ful,
    shared_dist: np.ndarray | None,
    use_pg_hbm_ful: bool,
    use_swa_compact: bool = False,
    seed: int,
):
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    ip = _make_eager_nan_interpret()
    rng = np.random.default_rng(seed)
    phys, page_size, q_h, q_out, out_cols, sliding_window = 128, 512, 8, 8, 512, 1024
    pool_swa = max(b_toks * pps_swa, n_act * pps_swa) + 8
    pool_ful = max(b_toks * pps_ful, n_act * pps_ful) + 8
    sh_g_ful = cfg_ful.shared_group_size or 0

    pg_swa_np = np.zeros((b_toks, pps_swa), dtype=np.int32)
    pg_ful_np = np.zeros((b_toks, pps_ful), dtype=np.int32)
    perm_swa = rng.permutation(pool_swa - 4).astype(np.int32)
    perm_ful = rng.permutation(pool_ful - 4).astype(np.int32)
    sh_pgs = int(shared_dist[3]) if (shared_dist is not None and sh_g_ful > 0) else 0
    for s_i in range(n_act):
        pg_swa_np[s_i] = np.roll(perm_swa, -s_i * pps_swa)[:pps_swa]
        if sh_pgs > 0:
            pg_ful_np[s_i, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            priv_pool = np.arange(sh_pgs, pool_ful - 2, dtype=np.int32)
            pg_ful_np[s_i, sh_pgs:] = np.roll(priv_pool, -s_i * (pps_ful - sh_pgs))[: pps_ful - sh_pgs]
        else:
            pg_ful_np[s_i] = np.roll(perm_ful, -s_i * pps_ful)[:pps_ful]

    kvc_swa = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_swa, phys, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    kvc_ful = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_ful, phys, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    q_all = jnp.asarray(rng.standard_normal((4, b_toks, q_h, 128)) * 0.12, jnp.bfloat16)
    km_all = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(4, b_toks, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gate_all = jnp.asarray(rng.standard_normal((4, b_toks, out_cols)) * 0.1, jnp.bfloat16)
    ckv_swa = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps_swa * page_size)
    ckv_ful = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps_ful * page_size)
    dt_swa = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    dt_ful = jnp.asarray(
        ([n_act, n_act, n_act] if shared_dist is None else shared_dist), dtype=jnp.int32
    )
    kvl_j = jnp.asarray(kv_lens_arr, dtype=jnp.int32)
    cuq_j = jnp.asarray(cu_q_arr, dtype=jnp.int32)
    pg_swa_flat = jnp.asarray(pg_swa_np.reshape(-1), dtype=jnp.int32)
    pg_ful_flat = jnp.asarray(pg_ful_np.reshape(-1), dtype=jnp.int32)

    grp_swa = cfg_swa.swabatch_group_size
    slot_pg_swa = max(grp_swa * cfg_swa.max_ring_pages, cfg_swa.max_ring_pages)
    if cfg_ful.loop_kind == "ring4k":
        slot_pg_ful = max(cfg_ful.ring_group_size * cfg_ful.max_ring_pages, cfg_ful.max_ring_pages)
    else:
        p_g = max(cfg_ful.priv_group_size, 1)
        p_b = cfg_ful.priv_blk_pages if cfg_ful.priv_blk_pages > 0 else cfg_ful.max_ring_pages
        slot_pg_ful = max(cfg_ful.max_ring_pages, p_g * p_b)
    max_slots = max(cfg_swa.num_slots, cfg_ful.num_slots)
    max_slot_pg = max(slot_pg_swa, slot_pg_ful)

    rg_g_ful = cfg_ful.ring_group_size if cfg_ful.loop_kind == "ring4k" else 1
    state_rows = q_out * max(sh_g_ful, rg_g_ful, grp_swa, 1)
    init_sv_rows = ((b_toks + 31) // 32) * 32
    max_blks_4k = rpa_mod.cdiv(max(pps_ful, 1), cfg_ful.max_ring_pages)
    if cfg_ful.loop_kind == "ring4k":
        p1_safe = b_toks + (b_toks * pps_ful) // max(rg_g_ful * cfg_ful.max_ring_pages, 1)
        smem_cap = 2 + max_slots + 4 * max(b_toks * max_blks_4k, p1_safe)
    else:
        p_g = max(cfg_ful.priv_group_size, 1)
        p_b = cfg_ful.priv_blk_pages if cfg_ful.priv_blk_pages > 0 else cfg_ful.max_ring_pages
        p1_safe = sh_g_ful + (b_toks * pps_ful) // max(p_g * p_b, 1)
        smem_cap = 2 + max_slots + 4 * max(sh_g_ful * max_blks_4k, p1_safe)

    vmem, smem, sem = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    span_seqs_ful = max(4, cfg_ful.ring_group_size, cfg_ful.priv_group_size)
    pg_stride_ful = min(b_toks * pps_ful, rpa_mod.align_to(span_seqs_ful * pps_ful + 256, 128))
    in_specs = (
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=(pltpu.HBM if use_swa_compact else pltpu.SMEM)),
        pl.BlockSpec(memory_space=(pltpu.HBM if use_pg_hbm_ful else pltpu.SMEM)),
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
        smem((2 + 3 * b_toks,), jnp.int32),
        smem((2 + 4 * b_toks,), jnp.int32),
    ]
    swa_c_w_pg = rpa_mod.cdiv(sliding_window + page_size - 1, page_size) if use_swa_compact else None
    pg_stride_swa = rpa_mod.align_to(swa_c_w_pg + 128, 128) if use_swa_compact else 0
    pg_buf_stride = max(pg_stride_ful if use_pg_hbm_ful else 0, pg_stride_swa)
    if use_swa_compact:
        scratch_shapes.append(smem((b_toks * swa_c_w_pg,), jnp.int32))
    if pg_buf_stride > 0:
        scratch_shapes.extend([smem((2 * pg_buf_stride,), jnp.int32), smem((4,), jnp.int32), sem((1,))])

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
        swa_h_sm, ful_h_sm = next(it), next(it)
        swa_c_sm = next(it) if use_swa_compact else None
        if pg_buf_stride > 0:
            pg_buf, pg_meta, pg_sem = next(it), next(it), next(it)
            pg_meta[0] = 0
            pg_meta[1] = 0
            pg_meta[2] = -1
            pg_meta[3] = -1
        else:
            pg_buf = pg_meta = pg_sem = None
        if use_swa_compact:
            rpa_mod.compact_swa_page_indices_smem(
                kv_lens_ref=kvl_r,
                page_indices_hbm_ref=pg_s_hbm,
                cu_kv_lens_ref=ckv_s_r,
                distribution_ref=dt_s_r,
                compact_smem_ref=swa_c_sm,
                pg_hbm_buf=pg_buf,
                pg_hbm_meta=pg_meta,
                pg_hbm_sem=pg_sem,
                w_pg=swa_c_w_pg,
                page_size=page_size,
                sliding_window=sliding_window,
            )
            if use_pg_hbm_ful:
                pg_meta[0] = 0
                pg_meta[1] = 0
                pg_meta[2] = -1
                pg_meta[3] = -1

        rpa_mod.populate_swa_hoist_smem(
            kv_lens_ref=kvl_r,
            cu_q_lens_ref=cuq_r,
            cu_kv_lens_ref=ckv_s_r,
            distribution_ref=dt_s_r,
            swa_hoist_smem=swa_h_sm,
            page_size=page_size,
            sliding_window=sliding_window,
            swa_compact_w_pg=swa_c_w_pg,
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
        for li in range(4):
            is_f = (li % 2) == 1
            pltpu.sync_copy(q_hbm.at[li], q_vm)
            pltpu.sync_copy(km_hbm.at[li], km_vm)
            pltpu.sync_copy(gt_hbm.at[li], gt_vm)
            cfg_l = cfg_ful if is_f else cfg_swa
            st_rows_l = q_out * (
                sh_g_ful
                if (is_f and sh_g_ful > 0)
                else (rg_g_ful if is_f else grp_swa)
            )
            st_l = st_vm if st_rows_l == state_rows else st_vm.at[:, pl.ds(0, st_rows_l), :]
            sp_l = slot_pg_ful if is_f else slot_pg_swa
            bkv_l = (
                bkv_vm
                if cfg_l.num_slots == max_slots and bkv_vm.shape[1] == sp_l
                else bkv_vm.at[pl.ds(0, cfg_l.num_slots), pl.ds(0, sp_l)]
            )
            sems_l = (
                bkv_sems
                if cfg_l.num_slots == max_slots
                else bkv_sems.at[pl.ds(0, cfg_l.num_slots)]
            )
            rpa_mod._run_rpad_vmem_core(
                kv_lens_ref=kvl_r,
                page_indices_ref=(pg_f_ref if is_f else (swa_c_sm if use_swa_compact else pg_s_hbm)),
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
                kv_pack_dense2=False,
                interpret_mode=True,
                use_grp_vec=(
                    (not is_f) or (cfg_l.loop_kind == "ring4k" and cfg_l.ring_group_size > 1)
                ),
                skip_kv_write=True,
                kv_pack_bd4=True,
                swa_compact_w_pg=(None if is_f else swa_c_w_pg),
                swa_hoist_smem=swa_h_sm,
                ful_hoist_smem=ful_h_sm,
                cache_ful_sched=True,
                ful_sched_meta_off=(2 + max_slots if is_f else None),
                **(
                    dict(
                        pg_hbm_buf=pg_buf,
                        pg_hbm_meta=pg_meta,
                        pg_hbm_sem=pg_sem,
                        reset_pg_hbm_meta=False,
                    )
                    if (is_f and use_pg_hbm_ful)
                    else {}
                ),
            )
            pltpu.sync_copy(o_out_vm, out_hbm.at[li])

    out = pl.pallas_call(
        _kern,
        out_shape=jax.ShapeDtypeStruct((4, b_toks, out_cols), jnp.bfloat16),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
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
        km_all,
        gate_all,
        kvc_swa,
        kvc_ful,
    )
    return np.asarray(out), np.asarray(jax.lax.bitcast_convert_type(out, jnp.uint16))



class TestMuseW9DecRpaW157(unittest.TestCase):
    def test_w157_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile, recursive symtable zero unbound globals, and zero bare os.environ."""
        repo = pathlib.Path(__file__).resolve().parents[5]
        targets = [
            repo / "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py",
            pathlib.Path(__file__).resolve(),
        ]
        tot_tables = 0
        for p in targets:
            src = p.read_text()
            tree = ast.parse(src, filename=str(p))
            compile(tree, str(p), "exec")
            st = symtable.symtable(src, str(p), "exec")
            top = (
                set(st.get_identifiers())
                | set(dir(builtins))
                | {"__name__", "__file__", "__package__", "__builtins__", "__doc__", "__class__"}
            )
            bad: list[tuple[str, str]] = []

            def _walk(tbl):
                nonlocal tot_tables
                tot_tables += 1
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top:
                        bad.append((tbl.get_name(), sym.get_name()))
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(st)
            self.assertEqual(bad, [], f"{p}: unbound globals {bad}")
            if p.name == "b1_moe_b2_kn_kernel.py":
                self.assertIn("_bd4_smem_tot_w157", src)
                self.assertIn("_align_swa_157_c", src)
                self.assertIn("_cs_157", src)
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr == "environ"
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "os"
                    ):
                        self.fail(f"{p}:{node.lineno}: bare os.environ access")
        print(f"W157_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w157_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for SWA compaction + keep_pg_smem + SWA g=4,s=3."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(2026157)
        rm_swa = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh32 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_swa = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            # 1. K=4 BD4: uncompacted HBM + SWA g=8,s=4 vs O(1) stride=256 compacted SMEM + SWA g=4,s=3 (0-ULP)
            b_t, n_a, ps, pf = 64, 60, 24, 24
            sh_kvl = np.array(
                [(4 * 512 + ([1, 517, 4096 + 137, 8192 + 7][i % 4])) if i < n_a else 0 for i in range(b_t)],
                dtype=np.int32,
            )
            sh_cuq = np.minimum(np.arange(b_t + 1, dtype=np.int32), n_a)
            cfg_swa_base = dataclasses.replace(
                rpa_mod.parse_decode_fast_config(
                    rm_swa,
                    sliding_window=1024,
                    pages_per_seq=ps,
                    page_size=512,
                    shared_group=0,
                    kv_pack_dense2=False,
                    kv_pack_bd4=True,
                    b_tokens=b_t,
                ),
                swabatch_group_size=8,
                num_slots=4,
            )
            cfg_swa_new = dataclasses.replace(cfg_swa_base, swabatch_group_size=4, num_slots=3)
            cfg_ful = rpa_mod.parse_decode_fast_config(
                rm_sh32,
                sliding_window=None,
                pages_per_seq=pf,
                page_size=512,
                shared_group=32,
                kv_pack_dense2=False,
                kv_pack_bd4=True,
                b_tokens=b_t,
            )
            sd = np.array([n_a, n_a, n_a, 4, 4], np.int32)
            f_old, u_old = _run_bd4_k4_pg_harness(
                b_toks=b_t, n_act=n_a, kv_lens_arr=sh_kvl, cu_q_arr=sh_cuq,
                pps_swa=ps, pps_ful=pf, cfg_swa=cfg_swa_base, cfg_ful=cfg_ful,
                shared_dist=sd, use_pg_hbm_ful=True, use_swa_compact=False, seed=15701,
            )
            f_new, u_new = _run_bd4_k4_pg_harness(
                b_toks=b_t, n_act=n_a, kv_lens_arr=sh_kvl, cu_q_arr=sh_cuq,
                pps_swa=ps, pps_ful=pf, cfg_swa=cfg_swa_new, cfg_ful=cfg_ful,
                shared_dist=sd, use_pg_hbm_ful=False, use_swa_compact=True, seed=15701,
            )
            self.assertTrue(np.all(np.isfinite(f_new[:, :n_a].astype(np.float32))), "BD4_SWAC_G4S3")
            self.assertTrue(np.array_equal(u_old[:, :n_a], u_new[:, :n_a]), "BD4_SWAC_G4S3")
            print("W157_INTERP_BD4_SWAC_G4S3_0ULP_OK", flush=True)

            # 2. Standalone D2 SWA (g=4,s=4 vs g=4,s=3) 0-ULP parity
            orig_parse = rpa_mod.parse_decode_fast_config
            bs_s, pps_s, phys_r, pg_sz = 32, 20, 256, 512
            pool_s = bs_s * pps_s + 8
            kvl_s = jnp.asarray(
                ([0, 1, 511, 512, 1024, 2047, 2048, 4096 + 17, 6144 + 33, 8192 + 5] * 4)[:bs_s],
                dtype=jnp.int32,
            )
            pg_s = jnp.asarray(rng.permutation(pool_s)[: bs_s * pps_s], dtype=jnp.int32)
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_s, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_s = jnp.asarray(rng.standard_normal((1, bs_s, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km_s = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(bs_s, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_s = jnp.asarray(rng.standard_normal((bs_s, 1024)) * 0.1, jnp.bfloat16)
            cq_s = jnp.arange(bs_s + 1, dtype=jnp.int32)
            ckv_s = jnp.arange(bs_s + 1, dtype=jnp.int32) * (pps_s * pg_sz)
            dt_s = jnp.asarray([bs_s, bs_s, bs_s], dtype=jnp.int32)

            def _run_d2(s_v: int):
                def _pp(*pa, **pkw):
                    return dataclasses.replace(orig_parse(*pa, **pkw), swabatch_group_size=4, num_slots=s_v)

                with mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_pp):
                    o_v, kv_v = rpa_mod.run_decode_fast_rpa(
                        q_s, km_s, None, kvc_s, kvl_s, pg_s, cq_s, ckv_s, dt_s,
                        sm_scale=128.0 ** -0.5, sliding_window=2047,
                        k_scale=0.1, v_scale=0.1, mode_str=rm_d2_swa,
                        decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt_s, out_norm_eps=1e-5, kv_pack_bd4=False, kv_pack_dense2=True,
                        interpret=ip_race,
                    )
                    return np.asarray(o_v), np.asarray(jax.lax.bitcast_convert_type(kv_v, jnp.uint8))

            o0, kv0 = _run_d2(4)
            o1, kv1 = _run_d2(3)
            self.assertTrue(np.all(np.isfinite(o1.astype(np.float32))), "D2_SWA_G4S3")
            self.assertTrue(np.array_equal(o0.view(np.uint16), o1.view(np.uint16)), "D2_SWA_G4S3")
            self.assertTrue(np.array_equal(kv0, kv1), "D2_SWA_G4S3_KV")
            print("W157_INTERP_D2_SWA_G4S3_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w157_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts, IMEM caps, swa_compact, and isolation guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        s = jax.ShapeDtypeStruct
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        orig_pc = pl.pallas_call

        def _aot_case(
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            *,
            pps_swa: int = 64,
            rm_s: str | None = None,
            lhs_fp8: str = "0",
            compile_aot: bool = True,
        ):
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            e_loc = 16 if is_tp16 else 32
            o_in = 512 if is_tp16 else 1024
            qkv_c = 640 if is_tp16 else 1280
            phys_r = 128 if is_tp16 else 256
            pre_cols = 4096 if (lhs_fp8 == "1") else 2048
            v_cols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            rm_s_use = rm_s or (
                "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if is_tp16
                else "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
            df_len = 3 + (max(1, b_a // sh_g) if sh_g > 0 else 0)
            r_pair = b_a // (8 if is_tp16 else 4)
            pool_pg = max(pps_a, pps_swa, 360) + 16
            wo_shape = (
                (62, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (62, o_in, 8192)
            )
            args_kn = (
                s((1,), jnp.int32),
                s((r_pair, 8192), jnp.float32),
                s((b_a, o_in), jnp.bfloat16),
                s((61, 4), jnp.int32),
                s((b_a,), jnp.int32),
                s((b_a * pps_swa,), jnp.int32),
                s((b_a * pps_a,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s(wo_shape, jnp.float8_e4m3fn),
                s((62, 8192, pre_cols), jnp.float8_e4m3fn),
                s((62, 8192, 256), jnp.bfloat16),
                s((62, e_loc, 4096, 8192), jnp.float4_e2m1fn),
                s((62, e_loc, 8, 8192), jnp.bfloat16),
                s((62, e_loc, 4096, 4096), jnp.float4_e2m1fn),
                s((62, e_loc, 8, 4096), jnp.bfloat16),
                s((62, 4096, 4096), jnp.float8_e4m3fn),
                s((61, 8192, qkv_c), jnp.float8_e4m3fn),
                s((61, 8192, o_in), jnp.float8_e4m3fn),
                s((62, 2, v_cols), jnp.float32),
                s((46, pool_pg, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, pool_pg, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_a, 2, 128), jnp.float32),
                s((62, 4), jnp.float32),
                s((62, 4, 4096, 8192), jnp.float4_e2m1fn),
                s((62, 4, 8, 8192), jnp.bfloat16),
                s((62, 4, 4096, 4096), jnp.float4_e2m1fn),
                s((62, 4, 8, 4096), jnp.bfloat16),
                s((62, 4, tp * 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            seen = []

            def _wrap_pc(fn, *pa, **pkw):
                if getattr(fn, "keywords", None) and "rpa_cfg_ful" in fn.keywords:
                    seen.append(fn.keywords)
                return orig_pc(fn, *pa, **pkw)

            def _call(*xs):
                (
                    rk, sc, ga, lm, kvl_, pgs, pgf, cq, ckv, ds, df, wo,
                    wp, wr, w1, s1, w2, s2, wpo, wqkv, wgt, vecs, kvs, kvf,
                    cs, fp, rw1, rs1, rw2, rs2, rmeta,
                ) = xs
                return mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    rk[0], sc, ga, lm, kvl_, pgs, pgf, cq, ckv, ds, df,
                    wo, wp, wr, w1, s1, w2, s2, wpo, wqkv, wgt, vecs, kvs, kvf,
                    cos_sin_step=cs, free_params_stack=fp,
                    rep_w1_stack=rw1, rep_s1_stack=rs1, rep_w2_stack=rw2, rep_s2_stack=rs2,
                    replica_meta_stack=rmeta, k_summary_full=None,
                    world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s_use, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=(not is_tp16), kv_pack_bd4=is_tp16,
                    replica_cost_mode=("tiles" if is_tp16 else "weighted"),
                    ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w157_env(tp, lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh):
                    low = jax.jit(
                        jax.shard_map(
                            _call,
                            mesh=mesh,
                            in_specs=(P(),) * len(args_kn),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    ).lower(*sh_a)
                    im_kb = None
                    if compile_aot:
                        comp = low.compile()
                        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                        del comp
            gc.collect()
            jax.clear_caches()
            return seen[0], im_kb

        rm32_sh = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_sh = "tp16,w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_sh = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg16 = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_tp8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Promoted TPU7x K=62 AOT contracts (O(1) pg_swa_stride=256 SWAC w/ real SGLang
        #    pps_swa=pps_ful +1 page + keep_pg_smem + W2 SWA g=4,s=3 + 140K spill guard;
        #    caps accommodate both pre-w152 and post-w152 SH32 IMEM).
        for lbl, tp, b_a, pps_a, pps_s, sh_g, rm_f, exp_swac, exp_hbm, exp_swa, exp_pgs, cap_kb in (
            ("TP16_B256_W2_128K_SH32_SWAC_G4S3", 16, 256, 257, 257, 32, rm32_sh, True, False, (4, 3), 256, 4850.0),
            ("TP16_B256_W2_136K_P273_SH32_SWAC_G4S3", 16, 256, 273, 273, 32, rm32_sh, True, False, (4, 3), 256, 4850.0),
            ("TP16_B256_W2_140K_P281_SH32_PGHBM_G4S3", 16, 256, 281, 281, 32, rm32_sh, True, True, (4, 3), 256, 4900.0),
            ("TP16_B256_W2_64K_RG_SWAC_G8S4", 16, 256, 128, 128, 0, rm_rg16, True, False, (8, 4), 256, 4950.0),
            ("TP16_B128_W2_280K_P561_SH32_SWAC", 16, 128, 561, 561, 32, rm32_sh, True, False, (8, 4), 256, 4600.0),
            ("TP16_B128_W2_288K_P577_SH32_SWAC", 16, 128, 577, 577, 32, rm32_sh, True, False, (8, 4), 256, 4600.0),
            ("TP8_B512_W2_64K_SH32_G4S3", 8, 512, 64, 64, 32, rm32_tp8, True, False, (4, 3), 256, 5800.0),
        ):
            kw, im_kb = _aot_case(tp, b_a, pps_a, sh_g, rm_f, pps_swa=pps_s, lhs_fp8="0", compile_aot=True)
            self.assertEqual(bool(kw["swa_compact_w_pg"] is not None), exp_swac, lbl)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(int(kw["pg_swa_stride"]), exp_pgs, lbl)
            self.assertEqual(
                (kw["rpa_cfg_swa"].swabatch_group_size, kw["rpa_cfg_swa"].num_slots),
                exp_swa,
                lbl,
            )
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W157_AOT {lbl}: swac={kw['swa_compact_w_pg'] is not None} "
                f"pg_swa_stride={kw['pg_swa_stride']} pg_hbm={kw['pg_ful_in_hbm']} "
                f"swa=({kw['rpa_cfg_swa'].swabatch_group_size},"
                f"{kw['rpa_cfg_swa'].num_slots}) imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Boundary, uncompacted, W4, and opt-out guards (lower-only).
        rm_s16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        for lbl, tp, b_a, pps_a, pps_s, sh_g, rm_f, rm_s_o, lhs_f, exp_swac, exp_hbm, exp_swa in (
            ("GUARD_TP16_B256_W2_8K_RG_G8", 16, 256, 16, 64, 0, rm_rg16, None, "0", True, False, (8, 4)),
            ("GUARD_TP16_B256_W2_32K_SH32_G8", 16, 256, 64, 64, 32, rm32_sh, None, "0", True, False, (8, 4)),
            ("GUARD_TP16_B256_W2_64K_SH64_G8", 16, 256, 128, 64, 64, rm64_sh, None, "0", True, False, (8, 4)),
            ("GUARD_TP16_B256_W4_64K_SH32_G8", 16, 256, 128, 64, 32, rm32_sh, None, "1", True, False, (8, 4)),
            ("GUARD_TP16_B256_W2_64K_OPT_B8", 16, 256, 128, 64, 32, rm32_sh, f"{rm_s16},batch8", "0", True, False, (8, 4)),
            ("GUARD_TP16_B256_W2_64K_OPT_S4", 16, 256, 128, 64, 32, rm32_sh, f"{rm_s16},s4", "0", True, False, (8, 4)),
            ("GUARD_TP16_B256_UNCOMP_120K_HBM", 16, 256, 240, 5, 32, rm32_sh, None, "0", False, True, (4, 3)),
            ("GUARD_TP16_B128_64K_NO_SWAC", 16, 128, 128, 64, 32, rm32_sh, None, "0", False, False, (8, 4)),
            ("GUARD_TP16_B128_296K_PG_HBM", 16, 128, 592, 64, 32, rm32_sh, None, "0", True, True, (8, 4)),
            ("GUARD_TP16_B128_256K_SH128_HBM", 16, 128, 512, 64, 128, rm128_sh, None, "0", False, True, (8, 4)),
            ("GUARD_TP8_B512_W2_64K_RG_G4S4", 8, 512, 64, 64, 0, rm_rg8, None, "0", True, False, (4, 4)),
            ("GUARD_TP8_B512_W4_64K_SH32_G4S4", 8, 512, 64, 64, 32, rm32_tp8, None, "1", True, False, (4, 4)),
            ("GUARD_TP8_B512_W2_32K_SH32_G4S4", 8, 512, 32, 64, 32, rm32_tp8, None, "0", True, False, (4, 4)),
        ):
            kw, _ = _aot_case(
                tp, b_a, pps_a, sh_g, rm_f, pps_swa=pps_s, rm_s=rm_s_o, lhs_fp8=lhs_f, compile_aot=False
            )
            self.assertEqual(bool(kw["swa_compact_w_pg"] is not None), exp_swac, lbl)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(
                (kw["rpa_cfg_swa"].swabatch_group_size, kw["rpa_cfg_swa"].num_slots),
                exp_swa,
                lbl,
            )
            print(
                f"W157_GUARD {lbl}: swac={kw['swa_compact_w_pg'] is not None} "
                f"pg_hbm={kw['pg_ful_in_hbm']} swa=({kw['rpa_cfg_swa'].swabatch_group_size},"
                f"{kw['rpa_cfg_swa'].num_slots})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
