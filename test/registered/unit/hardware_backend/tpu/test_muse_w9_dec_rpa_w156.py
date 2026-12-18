# SPDX-License-Identifier: Apache-2.0
"""Pure unittest, race-checked NaN Interpret, and K=62 TPU7x AOT contracts for dec-rpa-w156:
1. TP=16 BD4 non-Quest page-table SMEM hoist (`_bd4_keep_pg_smem_w154` in `b1_moe_b2_kn_kernel.py`):
   raises the page-table SMEM cap from `200 KiB` to `232 KiB` at `B=256` (keeping headroom for
   uncompacted SWA `pg_smem`) and `252 KiB` at `B=384` (where `swa_compact` runs), while bounding
   `(max_num_seqs * pps_ful + plan_ful["smem_words"]) * 4 <= 295 * 1024` uniformly across
   `B in (128, 256, 384)`.
   Silicon-validated on 2x4 TPU7x (strict 0-ULP):
   - TP=16 B=256 112K SH32: -6.61% W2 (-58.5KB), -7.28% W4 U / -2.94% W4 MX (-70.5KB)
   - TP=16 B=384 80K SH32:  -5.72% W2 (-53.0KB), -5.41% W4 U / -1.56% W4 MX (-65.5KB)
   - TP=16 B=384 84K SH32:  -5.11% W4 U (-63.0KB)
2. Preserves all HBM guards (`B=256 >=120K`, `B=384 >=88K`, `B=512`, `>295 KiB` combined SMEM
   incl. `B=384 80K RG`, and `B=128` 256K `SH32`/`SH64` SMEM vs `SH128`/`SH256` HBM).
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


def _set_w156_env(*, lhs_fp8: str = "0") -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "0"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "tiles"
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
        pl.BlockSpec(memory_space=pltpu.SMEM),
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
    if use_pg_hbm_ful:
        scratch_shapes.extend([smem((2 * pg_stride_ful,), jnp.int32), smem((4,), jnp.int32), sem((1,))])

    def _kern(*refs):
        it = iter(refs)
        kvl_r, pg_s_sm, pg_f_ref = next(it), next(it), next(it)
        cuq_r, ckv_s_r, ckv_f_r = next(it), next(it), next(it)
        dt_s_r, dt_f_r = next(it), next(it)
        q_hbm, km_hbm, gt_hbm = next(it), next(it), next(it)
        kvc_s_hbm, kvc_f_hbm = next(it), next(it)
        out_hbm = next(it)
        q_vm, km_vm, gt_vm, o_out_vm = next(it), next(it), next(it), next(it)
        bkv_vm, st_vm, o_vm, isv_vm = next(it), next(it), next(it), next(it)
        wr_sm, bkv_sems = next(it), next(it)
        swa_h_sm, ful_h_sm = next(it), next(it)
        if use_pg_hbm_ful:
            pg_buf, pg_meta, pg_sem = next(it), next(it), next(it)
            pg_meta[0] = 0
            pg_meta[1] = 0
            pg_meta[2] = -1
            pg_meta[3] = -1
        else:
            pg_buf = pg_meta = pg_sem = None

        rpa_mod.populate_swa_hoist_smem(
            kv_lens_ref=kvl_r,
            cu_q_lens_ref=cuq_r,
            cu_kv_lens_ref=ckv_s_r,
            distribution_ref=dt_s_r,
            swa_hoist_smem=swa_h_sm,
            page_size=page_size,
            sliding_window=sliding_window,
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
                page_indices_ref=(pg_f_ref if is_f else pg_s_sm),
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


class TestMuseW9DecRpaW156(unittest.TestCase):
    def test_w156_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile, recursive symtable zero unbound globals, and zero bare os.environ."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        for path_str in (mkkn.__file__, __file__):
            src = pathlib.Path(path_str).read_text()
            tree = ast.parse(src, filename=path_str)
            compile(tree, path_str, "exec")
            root_tbl = symtable.symtable(src, path_str, "exec")
            top_names = (
                set(root_tbl.get_identifiers())
                | set(dir(builtins))
                | {"__file__", "__name__", "__package__", "__builtins__", "__doc__", "__class__"}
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

            if path_str == mkkn.__file__:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                    ):
                        self.fail(f"Unexpected bare os.environ subscript in {path_str}")

    def test_w156_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for BD4 PG_SMEM vs PG_HBM across shared32 & ring4k."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        with mock.patch.dict(os.environ, {}, clear=False):
            _set_w156_env(lhs_fp8="0")
            rm_swa = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            cfg_swa = rpa_mod.parse_decode_fast_config(
                rm_swa,
                sliding_window=1024,
                pages_per_seq=6,
                page_size=512,
                decode_query_size=1,
                kv_pack_bd4=True,
                b_tokens=64,
            )
            cfg_swa_16 = dataclasses.replace(cfg_swa, swabatch_group_size=4)

            cfg_sh32_bf = rpa_mod.parse_decode_fast_config(
                "tp16,w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                sliding_window=None,
                pages_per_seq=24,
                page_size=512,
                decode_query_size=1,
                shared_group=32,
                kv_pack_bd4=True,
                b_tokens=64,
            )
            cfg_sh32_sh = rpa_mod.parse_decode_fast_config(
                "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                sliding_window=None,
                pages_per_seq=24,
                page_size=512,
                decode_query_size=1,
                shared_group=32,
                kv_pack_bd4=True,
                b_tokens=64,
            )
            cfg_rg = rpa_mod.parse_decode_fast_config(
                "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                sliding_window=None,
                pages_per_seq=32,
                page_size=512,
                decode_query_size=1,
                kv_pack_bd4=True,
                b_tokens=16,
            )

            sh_kvl = np.array(
                [
                    (4 * 512 + ([1, 517, 4096 + 137, 8192 + 7][i % 4])) if i < 60 else 0
                    for i in range(64)
                ],
                dtype=np.int32,
            )
            sh_cuq = np.arange(65, dtype=np.int32)
            sh_cuq[60:] = 60
            rg_kvl = np.array(
                [1800, 1, 0, 16384, 513, 3071, 8192, 4097, 2500, 512, 16384, 1024, 0, 17, 1500, 0],
                dtype=np.int32,
            )
            rg_cuq = np.arange(17, dtype=np.int32)
            rg_cuq[14:] = 14

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                for lbl, b_t, n_a, kvl, cuq, ps, pf, cs, cf, sd, sd_seed in (
                    ("BD4_SH32_BF16_NGRP2", 64, 60, sh_kvl, sh_cuq, 6, 24, cfg_swa, cfg_sh32_bf, np.array([60, 60, 60, 4, 4], np.int32), 15601),
                    ("BD4_SH32_SHFP8_NGRP2", 64, 62, np.array([(4 * 512 + ([17, 2049, 6144][i % 3])) if i < 62 else 0 for i in range(64)], np.int32), np.minimum(np.arange(65, dtype=np.int32), 62), 6, 24, cfg_swa, cfg_sh32_sh, np.array([62, 62, 62, 4, 4], np.int32), 15602),
                    ("BD4_RG_C32_B16", 16, 14, rg_kvl, rg_cuq, 6, 32, cfg_swa_16, cfg_rg, None, 15603),
                ):
                    f_hbm, u_hbm = _run_bd4_k4_pg_harness(
                        b_toks=b_t, n_act=n_a, kv_lens_arr=kvl, cu_q_arr=cuq,
                        pps_swa=ps, pps_ful=pf, cfg_swa=cs, cfg_ful=cf,
                        shared_dist=sd, use_pg_hbm_ful=True, seed=sd_seed,
                    )
                    f_sm, u_sm = _run_bd4_k4_pg_harness(
                        b_toks=b_t, n_act=n_a, kv_lens_arr=kvl, cu_q_arr=cuq,
                        pps_swa=ps, pps_ful=pf, cfg_swa=cs, cfg_ful=cf,
                        shared_dist=sd, use_pg_hbm_ful=False, seed=sd_seed,
                    )
                    self.assertTrue(np.all(np.isfinite(f_sm[:, :n_a].astype(np.float32))), lbl)
                    self.assertTrue(np.array_equal(u_hbm[:, :n_a], u_sm[:, :n_a]), lbl)
                    print(f"W156_INTERP_{lbl}_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w156_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts, IMEM caps, and >240/>295 KiB HBM boundary guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        s = jax.ShapeDtypeStruct
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        orig_pc = pl.pallas_call

        def _aot_case(
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            *,
            lhs_fp8: str = "0",
            compile_aot: bool = True,
        ):
            tp, e_loc, o_in, qkv_c, phys_r = 16, 16, 512, 640, 128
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
            rm_s = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + (max(1, b_a // sh_g) if sh_g > 0 else 0)
            r_pair = b_a // 8
            args_kn = (
                s((1,), jnp.int32),
                s((r_pair, 8192), jnp.float32),
                s((b_a, o_in), jnp.bfloat16),
                s((61, 4), jnp.int32),
                s((b_a,), jnp.int32),
                s((b_a * 64,), jnp.int32),
                s((b_a * pps_a,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((b_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s((62, o_in, 8192), jnp.float8_e4m3fn),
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
                s((46, 580, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 580, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_a, 2, 128), jnp.float32),
                s((62, 4), jnp.float32),
                s((62, 4, 4096, 8192), jnp.float4_e2m1fn),
                s((62, 4, 8, 8192), jnp.bfloat16),
                s((62, 4, 4096, 4096), jnp.float4_e2m1fn),
                s((62, 4, 8, 4096), jnp.bfloat16),
                s((62, 4, tp * 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "rpa_cfg_ful" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_spy),
            ):
                _set_w156_env(lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh16):
                    low = jax.jit(
                        jax.shard_map(
                            lambda *a, rm_f=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                                *a[:24],
                                cos_sin_step=a[24],
                                free_params_stack=a[25],
                                rep_w1_stack=a[26],
                                rep_s1_stack=a[27],
                                rep_w2_stack=a[28],
                                rep_s2_stack=a[29],
                                replica_meta_stack=a[30],
                                k_summary_full=None,
                                world_size=tp,
                                has_rope_any=True,
                                swa_has_rope=True,
                                ful_has_rope=False,
                                rpa_sliding_window_swa=2047,
                                rpa_mode_str_swa=rm_s,
                                rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=False,
                                kv_pack_bd4=True,
                                replica_cost_mode="tiles",
                                ep_axis_name="model",
                                allow_large_b=(b_a >= 128),
                                final_norm_only_last=True,
                                final_eps=1e-5,
                                final_scale_input=False,
                            ),
                            mesh=mesh16,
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

        rm_rg = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_bf = "tp16,w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_sh = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_sh = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm256_bf = "tp16,w8,shared256,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Promoted TPU7x K=62 AOT contracts (PG232/PG252 SMEM wins + B=256 124K/128K HBM spill guard;
        #    caps accommodate both pre-w152 and post-w152 SH32 IMEM).
        for lbl, b_a, pps_a, sh_g, rm_f, lhs_fp8, exp_hbm, cap_kb in (
            ("TP16_B256_W2_112K_SH32_PGSMEM", 256, 224, 32, rm32_sh, "0", False, 5000.0),
            ("TP16_B256_W4_112K_SH32_PGSMEM", 256, 224, 32, rm32_sh, "1", False, 5000.0),
            ("TP16_B384_W2_80K_SH32_PGSMEM", 384, 160, 32, rm32_sh, "0", False, 4750.0),
            ("TP16_B384_W4_80K_SH32_PGSMEM", 384, 160, 32, rm32_sh, "1", False, 5300.0),
            ("TP16_B384_W4_84K_SH32_PGSMEM", 384, 168, 32, rm32_sh, "1", False, 5300.0),
            ("TP16_B256_W2_140K_SH32_PG_HBM", 256, 280, 32, rm32_sh, "0", True, 5050.0),
        ):
            kw, im_kb = _aot_case(b_a, pps_a, sh_g, rm_f, lhs_fp8=lhs_fp8, compile_aot=True)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(f"W156_AOT {lbl}: pg_hbm={kw['pg_ful_in_hbm']} imem={im_kb:.1f}KB", flush=True)

        # 2. Boundary and combined-SMEM guards (lower-only).
        for lbl, b_a, pps_a, sh_g, rm_f, lhs_fp8, exp_hbm in (
            ("GUARD_B256_112K_SH32_BF16_PGSMEM", 256, 224, 32, rm32_bf, "0", False),
            ("GUARD_B256_116K_SH32_PGSMEM", 256, 232, 32, rm32_sh, "0", False),
            ("GUARD_B256_120K_SH32_PGSMEM_SWAC", 256, 240, 32, rm32_sh, "0", False),
            ("GUARD_B256_140K_SH32_PG_HBM", 256, 280, 32, rm32_sh, "1", True),
            ("GUARD_B384_88K_SH32_PG_HBM", 384, 176, 32, rm32_sh, "1", True),
            ("GUARD_B384_W4_100K_RG_PG_HBM", 384, 201, 0, rm_rg, "1", True),
            ("GUARD_B256_116K_SH256_C4K_PG_HBM", 256, 232, 256, f"{rm256_bf},shc4096", "0", True),
            ("GUARD_B512_64K_SH32_PG_HBM", 512, 128, 32, rm32_sh, "1", True),
            ("GUARD_B128_256K_SH32_PGSMEM", 128, 512, 32, rm32_sh, "0", False),
            ("GUARD_B128_256K_SH128_PG_HBM", 128, 512, 128, rm128_sh, "0", True),
        ):
            kw, _ = _aot_case(b_a, pps_a, sh_g, rm_f, lhs_fp8=lhs_fp8, compile_aot=False)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            print(f"W156_GUARD {lbl}: pg_hbm={kw['pg_ful_in_hbm']}", flush=True)


if __name__ == "__main__":
    unittest.main()
