# SPDX-License-Identifier: Apache-2.0
"""Pure unittest, race-checked NaN Interpret, and K=62 TPU7x AOT contracts for dec-rpa-w154:
1. TP=16 BD4 shared16 (256K+ shfp8/shfp8pv, B in (64, 128, 256, 384)): promotes c=16384 sub=0
   num_slots=2 -> 3 (-15.17%..-15.45% latency across K=62, +3.0..+8.0KB IMEM, strict 0-ULP).
2. TP=16 BD4 keep_pg_smem (pg_ful_in_hbm=False, non-Quest): keeps page_indices in SMEM for
   B=128 (<=260 KiB and (pg_ful + smem_words)*4 <= 295 KiB, e.g. 256K SH32 -6.01% / SH64
   -1.38%) and B in (256, 384) (<=200 KiB, e.g. B=384 64K SH32 -4.75%, B=256 64K RG -0.58%),
   while keeping B>=256 >=128K and B=128 256K SH128/SH256 (SMEM spill) in HBM.
3. TP=16 BD4 B=384 W4 (lhs_fp8=True) 64K/128K+ ring4k (pps_ful >= 100): promotes c=32768 s=3 -> s=4 g=2 (-1.39%/-2.55% K=62, 0-ULP).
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


def _set_w154_env(tp: int, *, lhs_fp8: str = "0") -> None:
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


def _build_bd4_fixture(
    rng: np.random.Generator,
    *,
    b_toks: int,
    n_act: int,
    pps: int,
    sh_grp: int,
    shared_pgs: int,
    dist_mode: str = "MX",
):
    priv_pool_sz = shared_pgs + n_act * (pps - shared_pgs) + 32
    max_priv = (pps - shared_pgs) * 512
    if dist_mode == "U":
        priv_toks = [max_priv - 13]
    else:
        priv_toks = [
            max_priv - 137,
            16 * 512 + 3 * 512 + 29,
            16 * 512,
            12 * 512 + 17,
            513,
            1,
            0,
            8 * 512 + 7,
        ]
    kvl = np.array(
        [
            (shared_pgs * 512 + priv_toks[i % len(priv_toks)]) if i < n_act else 0
            for i in range(b_toks)
        ],
        dtype=np.int32,
    )
    pg_mat = np.zeros((b_toks, pps), dtype=np.int32)
    ro_base = np.arange(shared_pgs, dtype=np.int32)
    priv_perm = rng.permutation(np.arange(shared_pgs, priv_pool_sz - 16, dtype=np.int32))
    for s_i in range(n_act):
        pg_mat[s_i, :shared_pgs] = ro_base
        pg_mat[s_i, shared_pgs:] = priv_perm[
            s_i * (pps - shared_pgs) : (s_i + 1) * (pps - shared_pgs)
        ]

    kvc_u8 = rng.integers(0x30, 0x3D, size=(priv_pool_sz, 128, 1, 4, 128), dtype=np.uint8)
    for s_i in range(n_act):
        hi_p = max(int(kvl[s_i]) - 1, 0) // 512
        for p_i in range(shared_pgs, pps):
            if kvl[s_i] == 0 or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, b_toks, 8, 1, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(b_toks, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((b_toks, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.arange(b_toks + 1, dtype=np.int32)
    ckv = jnp.arange(b_toks + 1, dtype=np.int32) * (pps * 512)
    dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
    sh_pgs = (
        jnp.asarray([shared_pgs] * (b_toks // sh_grp), dtype=np.int32)
        if sh_grp > 0
        else None
    )
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt, sh_pgs


class TestMuseW9DecRpaW154(unittest.TestCase):
    def test_w154_ast_symtable_and_no_bare_environ(self):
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

    def test_w154_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for SH16 s=3, keep_pg_smem, and ring4k c=32k s=4 g=2."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(15418)

        def _pack_q(q):
            lane_lt = jnp.arange(128)[None, :] < 64
            q8 = q[0, :, :, 0, :]
            z8 = jnp.zeros_like(q8)
            return jnp.concatenate(
                [jnp.where(lane_lt, q8, z8), jnp.where(lane_lt, z8, jnp.roll(q8, 64, axis=-1))],
                axis=1,
            ).reshape(q.shape[1], 16, 128)

        def _run_vmem_core(
            *,
            q_in,
            km,
            gt,
            kvc,
            kvl,
            pg_f,
            cq,
            ckv,
            dt_full,
            cfg_ful,
            pg_in_hbm: bool,
            sh_grp: int,
            rg_grp: int,
            one_blk: bool,
        ):
            b_toks = q_in.shape[0]
            pps = pg_f.shape[0] // b_toks
            slot_pg = max(cfg_ful.max_ring_pages, cfg_ful.priv_group_size * cfg_ful.priv_blk_pages)
            if sh_grp == 0 and rg_grp > 1:
                slot_pg = max(slot_pg, rg_grp * cfg_ful.max_ring_pages)
            st_rows = 8 * max(sh_grp, rg_grp if (sh_grp == 0 and rg_grp > 1) else 1)
            blks = (pps + cfg_ful.max_ring_pages - 1) // cfg_ful.max_ring_pages
            smem_cap = 2 + cfg_ful.num_slots + (4 * sh_grp * blks if sh_grp > 0 else 4 * b_toks * blks)
            pg_stride = 256
            vmem, smem, sem = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
            h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

            use_init_sv = (sh_grp == 0 and rg_grp > 1) or bool(cfg_ful.hoist_new_kv)
            def _kern(*refs):
                if pg_in_hbm:
                    (
                        kvl_r, cuq_r, ckv_r, dt_r, pg_hbm_r,
                        q_hbm, km_hbm, gt_hbm, kvc_hbm, out_hbm,
                        q_vm, km_vm, gt_vm, o_out_vm,
                        bkv_vm, st_vm, o_vm, *rest
                    ) = refs
                    pg_ref = pg_hbm_r
                else:
                    (
                        kvl_r, pg_sm_r, cuq_r, ckv_r, dt_r,
                        q_hbm, km_hbm, gt_hbm, kvc_hbm, out_hbm,
                        q_vm, km_vm, gt_vm, o_out_vm,
                        bkv_vm, st_vm, o_vm, *rest
                    ) = refs
                    pg_ref = pg_sm_r
                idx_r = 0
                init_sv_vm = rest[idx_r] if use_init_sv else None
                if use_init_sv:
                    idx_r += 1
                wr_sm = rest[idx_r]
                bkv_sems = rest[idx_r + 1]
                if pg_in_hbm:
                    pg_buf, pg_meta, pg_sem = rest[idx_r + 2 : idx_r + 5]
                else:
                    pg_buf = pg_meta = pg_sem = None
                pltpu.sync_copy(q_hbm, q_vm)
                pltpu.sync_copy(km_hbm, km_vm)
                pltpu.sync_copy(gt_hbm, gt_vm)
                rpa_mod._run_rpad_vmem_core(
                    kv_lens_ref=kvl_r,
                    page_indices_ref=pg_ref,
                    cu_q_lens_ref=cuq_r,
                    cu_kv_lens_ref=ckv_r,
                    distribution_ref=dt_r,
                    q_vmem_ref=q_vm,
                    kv_merged_vmem_ref=km_vm,
                    gate_vmem_ref=gt_vm,
                    kv_cache_hbm_ref=kvc_hbm,
                    o_out_vmem_ref=o_out_vm,
                    updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_vm,
                    state_vmem_ref=st_vm,
                    o_vmem_ref=o_vm,
                    kv_write_vmem_ref=None,
                    init_sv_vmem_ref=init_sv_vm,
                    written_cnt_smem_ref=wr_sm,
                    bkv_sems=bkv_sems,
                    cache_write_sem=None,
                    sm_scale=128.0 ** -0.5,
                    sliding_window=None,
                    k_scale=0.1,
                    v_scale=0.13,
                    cfg=cfg_ful,
                    one_block_per_seq=one_blk,
                    decode_query_size=1,
                    in_kernel_pack2=True,
                    has_gate=True,
                    out_norm_eps=1e-5,
                    kv_pack_dense2=False,
                    interpret_mode=True,
                    skip_kv_write=True,
                    kv_pack_bd4=True,
                    pg_hbm_buf=pg_buf,
                    pg_hbm_meta=pg_meta,
                    pg_hbm_sem=pg_sem,
                )
                pltpu.sync_copy(o_out_vm, out_hbm)

            init_sv_scratch = (
                (vmem((2, ((b_toks + 31) // 32) * 32, 8, 128), jnp.float32),)
                if use_init_sv
                else ()
            )
            pg_scratch = (
                (smem((2 * pg_stride,), jnp.int32), smem((4,), jnp.int32), sem((1,)))
                if pg_in_hbm
                else ()
            )
            in_sp = (h_sp, h_sp, h_sp, h_sp, h_sp) if pg_in_hbm else (h_sp, h_sp, h_sp, h_sp)
            pref = (kvl, cq, ckv, dt_full, pg_f) if pg_in_hbm else (kvl, pg_f, cq, ckv, dt_full)
            out = pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((b_toks, 512), jnp.bfloat16),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=(4 if pg_in_hbm else 5),
                    in_specs=in_sp,
                    out_specs=h_sp,
                    grid=(1,),
                    scratch_shapes=(
                        vmem((b_toks, 16, 128), jnp.bfloat16),
                        vmem((b_toks, 1, 4, 128), jnp.float8_e4m3fn),
                        vmem((b_toks, 512), jnp.bfloat16),
                        vmem((b_toks, 512), jnp.bfloat16),
                        vmem((cfg_ful.num_slots, slot_pg, 128, 1, 4, 128), jnp.float8_e4m3fn),
                        vmem((3, st_rows, 128), jnp.float32),
                        vmem((b_toks, 8, 128), jnp.bfloat16),
                        *init_sv_scratch,
                        smem((smem_cap,), jnp.int32),
                        sem((cfg_ful.num_slots,)),
                        *pg_scratch,
                    ),
                ),
                interpret=ip_race,
            )(*pref, q_in, km, gt, kvc)
            return np.asarray(out)

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            # 1. SH16 s=2 vs s=3 (U and MX)
            for lbl, dist_m in (("SH16_U", "U"), ("SH16_MX", "MX")):
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_arr = _build_bd4_fixture(
                    rng, b_toks=64, n_act=61, pps=64, sh_grp=16, shared_pgs=16, dist_mode=dist_m
                )
                q_in = _pack_q(q)
                dt_full = jnp.concatenate([dt, sh_arr])
                base_cfg = dataclasses.replace(
                    rpa_mod.parse_decode_fast_config(
                        "tp16,w8,shared16,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                        kv_pack_dense2=False,
                        kv_pack_bd4=True,
                        decode_query_size=1,
                        b_tokens=64,
                        page_size=512,
                        shared_group=16,
                        pages_per_seq=64,
                        sliding_window=None,
                    ),
                    chunk_sz=16384,
                    max_ring_pages=32,
                    sh_sub_chunk=0,
                    priv_group_size=4,
                    priv_blk_pages=8,
                )
                o_s2 = _run_vmem_core(
                    q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt_full,
                    cfg_ful=dataclasses.replace(base_cfg, num_slots=2),
                    pg_in_hbm=True, sh_grp=16, rg_grp=1, one_blk=True,
                )
                o_s3 = _run_vmem_core(
                    q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt_full,
                    cfg_ful=dataclasses.replace(base_cfg, num_slots=3),
                    pg_in_hbm=True, sh_grp=16, rg_grp=1, one_blk=True,
                )
                self.assertTrue(np.all(np.isfinite(o_s3.astype(np.float32))), lbl)
                self.assertTrue(np.array_equal(o_s2.view(np.uint16), o_s3.view(np.uint16)), lbl)
                print(f"W154_INTERP_{lbl}_0ULP_OK", flush=True)

            # 2. keep_pg_smem (HBM vs SMEM page_indices on SH32 MX and RG MX)
            q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_arr = _build_bd4_fixture(
                rng, b_toks=64, n_act=59, pps=64, sh_grp=32, shared_pgs=32, dist_mode="MX"
            )
            q_in = _pack_q(q)
            dt_full = jnp.concatenate([dt, sh_arr])
            cfg_sh32 = dataclasses.replace(
                rpa_mod.parse_decode_fast_config(
                    "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                    kv_pack_dense2=False, kv_pack_bd4=True, decode_query_size=1,
                    b_tokens=64, page_size=512, shared_group=32, pages_per_seq=64, sliding_window=None,
                ),
                chunk_sz=4096, max_ring_pages=8, num_slots=4, sh_sub_chunk=0,
                priv_group_size=4, priv_blk_pages=4,
            )
            o_hbm = _run_vmem_core(
                q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt_full,
                cfg_ful=cfg_sh32, pg_in_hbm=True, sh_grp=32, rg_grp=1, one_blk=True,
            )
            o_smem = _run_vmem_core(
                q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt_full,
                cfg_ful=cfg_sh32, pg_in_hbm=False, sh_grp=32, rg_grp=1, one_blk=True,
            )
            self.assertTrue(np.all(np.isfinite(o_smem.astype(np.float32))), "PG_SMEM_SH32")
            self.assertTrue(np.array_equal(o_hbm.view(np.uint16), o_smem.view(np.uint16)), "PG_SMEM_SH32")
            print("W154_INTERP_PG_SMEM_SH32_0ULP_OK", flush=True)

            # 3. ring4k c=32768 g=2 s=3 vs s=4 (and HBM vs SMEM)
            q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, _ = _build_bd4_fixture(
                rng, b_toks=64, n_act=61, pps=128, sh_grp=0, shared_pgs=0, dist_mode="MX"
            )
            q_in = _pack_q(q)
            cfg_rg = dataclasses.replace(
                rpa_mod.parse_decode_fast_config(
                    "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                    kv_pack_dense2=False, kv_pack_bd4=True, decode_query_size=1,
                    b_tokens=64, page_size=512, shared_group=0, pages_per_seq=128, sliding_window=None,
                ),
                chunk_sz=32768, max_ring_pages=64, ring_group_size=2,
            )
            o_rg3 = _run_vmem_core(
                q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt,
                cfg_ful=dataclasses.replace(cfg_rg, num_slots=3),
                pg_in_hbm=True, sh_grp=0, rg_grp=2, one_blk=False,
            )
            o_rg4 = _run_vmem_core(
                q_in=q_in, km=km, gt=gt, kvc=kvc, kvl=kvl, pg_f=pg_f, cq=cq, ckv=ckv, dt_full=dt,
                cfg_ful=dataclasses.replace(cfg_rg, num_slots=4),
                pg_in_hbm=False, sh_grp=0, rg_grp=2, one_blk=False,
            )
            self.assertTrue(np.all(np.isfinite(o_rg4.astype(np.float32))), "RG_C32S4")
            self.assertTrue(np.array_equal(o_rg3.view(np.uint16), o_rg4.view(np.uint16)), "RG_C32S4")
            print("W154_INTERP_RG_C32S4_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w154_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts, IMEM/VMEM caps, and SMEM spill/opt-out guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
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
            lhs_fp8: str = "0",
            compile_aot: bool = True,
        ):
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is_tp16 else 1280
            pre_cols = 4096 if (lhs_fp8 == "1") else 2048
            phys_r = 128 if is_tp16 else 256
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
            pfx = "tp16," if is_tp16 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + ((b_a // sh_g) if sh_g > 0 else 0)
            r_pair = b_a // n_ch
            wo_shape = (
                (62, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (62, o_in, 8192)
            )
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
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "rpa_cfg_ful" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_spy),
            ):
                _set_w154_env(tp, lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh):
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
                                kv_pack_dense2=(not is_tp16),
                                kv_pack_bd4=is_tp16,
                                replica_cost_mode=("tiles" if is_tp16 else "weighted"),
                                ep_axis_name="model",
                                allow_large_b=(b_a >= 128),
                                final_norm_only_last=True,
                                final_eps=1e-5,
                                final_scale_input=False,
                            ),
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

        rm_rg = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm16_bf = "tp16,w8,shared16,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm16_sh = "tp16,w8,shared16,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_bf = "tp16,w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_bf = "tp16,w8,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_sh = "tp16,w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_sh = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm256_sh = "tp16,w8,shared256,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Active AOT promotions + IMEM caps (shared32 c/s checked w152-agnostically)
        for lbl, b_a, pps_a, sh_g, rm_f, lhs_fp8, exp_pg_hbm, exp_c_set, exp_sub_set, exp_s_set, exp_g, cap_kb in (
            ("TP16_B64_256K_SH16_S3", 64, 512, 16, rm16_sh, "0", False, (16384,), (0,), (3,), 1, 4400.0),
            ("TP16_B128_256K_SH16_S3", 128, 512, 16, rm16_sh, "0", False, (16384,), (0,), (3,), 1, 4600.0),
            ("TP16_B256_W4_256K_SH16_S3", 256, 512, 16, rm16_sh, "1", True, (16384,), (0,), (3,), 1, 5200.0),
            ("TP16_B384_W4_256K_SH16_S3", 384, 512, 16, rm16_sh, "1", True, (16384,), (0,), (3,), 1, 5400.0),
            ("TP16_B128_256K_SH32_PGSMEM", 128, 512, 32, rm32_bf, "0", False, (4096, 8192), (1024,), (3, 4), 1, 4100.0),
            ("TP16_B256_W4_64K_SH32_PGSMEM", 256, 128, 32, rm32_bf, "1", False, (4096, 8192), (1024,), (3, 4), 1, 4700.0),
            ("TP16_B384_W4_64K_SH32_PGSMEM", 384, 128, 32, rm32_bf, "1", False, (4096, 8192), (1024,), (3, 4), 1, 4700.0),
            ("TP16_B384_W4_64K_RG_C32S4", 384, 128, 0, rm_rg, "1", False, (32768,), (0,), (4,), 2, 5950.0),
            ("TP16_B384_W4_128K_RG_C32S4", 384, 256, 0, rm_rg, "1", True, (32768,), (0,), (4,), 2, 5950.0),
            ("TP16_B128_256K_SH128_PG_HBM", 128, 512, 128, rm128_sh, "0", True, (4096,), (0,), (4,), 1, 4500.0),
        ):
            kw, im_kb = _aot_case(16, b_a, pps_a, sh_g, rm_f, lhs_fp8=lhs_fp8, compile_aot=True)
            cfg_f = kw["rpa_cfg_ful"]
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_pg_hbm, lbl)
            self.assertIn(cfg_f.chunk_sz, exp_c_set, lbl)
            self.assertIn(cfg_f.sh_sub_chunk, exp_sub_set, lbl)
            self.assertIn(cfg_f.num_slots, exp_s_set, lbl)
            self.assertEqual(cfg_f.ring_group_size, exp_g, lbl)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W154_AOT {lbl}: pg_hbm={kw['pg_ful_in_hbm']} c={cfg_f.chunk_sz} sub={cfg_f.sh_sub_chunk} "
                f"s={cfg_f.num_slots} g={cfg_f.ring_group_size} imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Boundary, SMEM-spill, and opt-out guards (w151/w152-agnostic)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, lhs_fp8, exp_pg_hbm, exp_c_set, exp_s_set, exp_g in (
            ("GUARD_B256_140K_SH32_PG_HBM", 16, 256, 281, 32, rm32_bf, "0", True, (4096, 8192), (3, 4), 1),
            ("GUARD_B384_128K_SH32_PG_HBM", 16, 384, 256, 32, rm32_bf, "1", True, (4096, 8192), (3, 4), 1),
            ("GUARD_B128_384K_SH32_PG_HBM", 16, 128, 768, 32, rm32_bf, "0", True, (4096, 8192), (3, 4), 1),
            ("GUARD_B128_256K_SH64_BF16_PGSMEM", 16, 128, 512, 64, rm64_bf, "0", False, (8192,), (3, 4), 1),
            ("GUARD_B128_256K_SH64_SHFP8_PG_HBM", 16, 128, 512, 64, rm64_sh, "0", True, (4096,), (3, 4), 1),
            ("GUARD_B512_SH16_S2", 16, 512, 512, 16, rm16_sh, "1", True, (16384,), (2,), 1),
            ("GUARD_EXPLICIT_SH16_S2", 16, 64, 512, 16, "tp16,w8,shared16,shfp8,s2,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", False, (16384,), (2,), 1),
            ("GUARD_EXPLICIT_SH16_C8192", 16, 64, 512, 16, "tp16,w8,shared16,shfp8,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", False, (8192,), (4,), 1),
            ("GUARD_SH16_BF16", 16, 64, 512, 16, rm16_bf, "0", False, (8192,), (4,), 1),
            ("GUARD_B384_W2_64K_RG", 16, 384, 128, 0, rm_rg, "0", False, (32768,), (3,), 2),
            ("GUARD_B384_W2_128K_RG", 16, 384, 256, 0, rm_rg, "0", True, (32768,), (3,), 2),
            ("GUARD_B128_128K_RG", 16, 128, 256, 0, rm_rg, "0", False, (32768,), (3,), 2),
            ("GUARD_TP8_D2_B256_256K_PGSMEM", 8, 256, 256, 0, "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "1", False, (16384,), (4,), 2),
        ):
            kw, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, lhs_fp8=lhs_fp8, compile_aot=False)
            cfg_g = kw["rpa_cfg_ful"]
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_pg_hbm, lbl)
            self.assertIn(cfg_g.chunk_sz, exp_c_set, lbl)
            self.assertIn(cfg_g.num_slots, exp_s_set, lbl)
            self.assertEqual(cfg_g.ring_group_size, exp_g, lbl)
            print(f"W154_GUARD {lbl}: pg_hbm={kw['pg_ful_in_hbm']} c={cfg_g.chunk_sz} s={cfg_g.num_slots} g={cfg_g.ring_group_size}", flush=True)


if __name__ == "__main__":
    unittest.main()
