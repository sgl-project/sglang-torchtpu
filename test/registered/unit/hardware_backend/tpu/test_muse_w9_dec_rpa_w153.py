# SPDX-License-Identifier: Apache-2.0
"""Pure unittest, race-checked NaN Interpret, and K=62 TPU7x AOT contracts for dec-rpa-w153:
1. `_ENABLE_W153_BD4_SH32_REPACK = True` in `rpa_v3_decode_fast.py`:
   - Enables `_skip0_en` / `_use_pg1_repack` (`short_pg=0`) for `TP=16 BD4 shared32`
     (`not init_from_hoist`, `kv_pack_bd4`, `max_num_tokens <= 384`, `blk_pg >= 4`) with an
     active-page efficiency guard (`tot_act * 10 < tot_grp * 7` when `blk_pg < 8`).
   - Preserves `_pipe_uniform` on Uniform and lightly skewed (`>=70%` active) batches while
     routing sparse/mixed (`<70%` active) batches to `_run_repacked_pg1(16, 4)` (strict
     `#16701` `0-ULP`, `0` extra VMEM, `-47.4%..-58.9%` `MX` and `-1.7%..-3.3%` `U/SKEW85`).
2. Strict `0-ULP` bitwise parity vs baseline (`_ENABLE_W153_BD4_SH32_REPACK = False`) across
   `BD4 B=64 BF32/SH32` (`MX`, `U`, `SKEW85` + `pg_hbm_buf=True`) and `K=62` TPU7x AOT guards.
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


def _set_w153_env(tp: int, *, lhs_fp8: str = "0") -> None:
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


def _build_bd4_sh32_fixture(
    rng: np.random.Generator,
    *,
    b_toks: int,
    n_act: int,
    pps: int,
    shared_pgs: int,
    dist_mode: str = "MX",
):
    priv_pool_sz = shared_pgs + n_act * (pps - shared_pgs) + 32
    max_priv = (pps - shared_pgs) * 512
    if dist_mode == "U":
        priv_toks = [max_priv - 13]
    elif dist_mode == "SKEW85":
        priv_toks = [max_priv - 4 * 512, max_priv - 2 * 512 + 17, max_priv, max_priv]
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
    if dist_mode == "SKEW85" and n_act >= 2:
        kvl[0] = shared_pgs * 512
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
    sh_pgs = jnp.asarray([shared_pgs] * (b_toks // 32), dtype=np.int32)
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt, sh_pgs


class TestMuseW9DecRpaW153(unittest.TestCase):
    def test_w153_ast_symtable_and_flag_default(self):
        """Verify AST compile, recursive symtable zero unbound globals, and default-ON flag."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        self.assertIs(rpa_mod._ENABLE_W153_BD4_SH32_REPACK, True)
        for path_str in (rpa_mod.__file__, __file__):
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

    def test_w153_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for BD4 shared32 MX/U/SKEW85 + pg_hbm_buf."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(15318)
        rm_bf32 = "tp16,w8,c4096,s4,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh32 = "tp16,w8,c4096,s4,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl, b_toks, n_act, pps, sh_pgs, mode_str, dist_mode in (
                ("BD4_B64_BF32_MX", 64, 61, 64, 32, rm_bf32, "MX"),
                ("BD4_B64_SH32_MX", 64, 61, 64, 32, rm_sh32, "MX"),
                ("BD4_B64_BF32_U_REM2", 64, 64, 62, 32, rm_bf32, "U"),
                ("BD4_B64_SH32_SKEW85", 64, 64, 64, 32, rm_sh32, "SKEW85"),
            ):
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_pgs_arr = _build_bd4_sh32_fixture(
                    rng, b_toks=b_toks, n_act=n_act, pps=pps, shared_pgs=sh_pgs, dist_mode=dist_mode
                )

                def _run_standalone(enabled: bool):
                    with mock.patch.object(rpa_mod, "_ENABLE_W153_BD4_SH32_REPACK", enabled):
                        o, kvc_out = rpa_mod.run_decode_fast_rpa(
                            q,
                            km,
                            None,
                            kvc,
                            kvl,
                            pg_f,
                            cq,
                            ckv,
                            dt,
                            sm_scale=128.0 ** -0.5,
                            sliding_window=None,
                            k_scale=0.1,
                            v_scale=0.13,
                            mode_str=mode_str,
                            decode_query_size=1,
                            fused_out_pack=2,
                            prepared_inputs=True,
                            gate=gt,
                            out_norm_eps=1e-5,
                            kv_pack_bd4=True,
                            kv_pack_dense2=False,
                            shared_pages=sh_pgs_arr,
                            interpret=ip_race,
                        )
                        return np.asarray(o), np.asarray(jax.lax.bitcast_convert_type(kvc_out, jnp.uint8))

                o_off, kv_off = _run_standalone(False)
                o_on, kv_on = _run_standalone(True)
                self.assertTrue(np.all(np.isfinite(o_on.astype(np.float32))), lbl)
                self.assertTrue(np.array_equal(o_off.view(np.uint16), o_on.view(np.uint16)), lbl)
                self.assertTrue(np.array_equal(kv_off, kv_on), lbl)
                print(f"W153_INTERP_{lbl}_0ULP_OK", flush=True)

            # Direct _run_rpad_vmem_core with pg_hbm_buf=True for BD4 MX priv=(4,4).
            b_toks, pps, sh_pgs = 64, 64, 32
            q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_pgs_arr = _build_bd4_sh32_fixture(
                rng, b_toks=b_toks, n_act=59, pps=pps, shared_pgs=sh_pgs, dist_mode="MX"
            )
            dt_full = jnp.concatenate([dt, sh_pgs_arr])
            lane_lt = jnp.arange(128)[None, :] < 64
            q8 = q[0, :, :, 0, :]
            z8 = jnp.zeros_like(q8)
            q_in = jnp.concatenate(
                [jnp.where(lane_lt, q8, z8), jnp.where(lane_lt, z8, jnp.roll(q8, 64, axis=-1))],
                axis=1,
            ).reshape(b_toks, 16, 128)

            def _run_pg_hbm(mode_base: str, sh_sub: int, enabled: bool):
                cfg_ful = dataclasses.replace(
                    rpa_mod.parse_decode_fast_config(
                        mode_base,
                        kv_pack_dense2=False,
                        kv_pack_bd4=True,
                        decode_query_size=1,
                        b_tokens=b_toks,
                        page_size=512,
                        shared_group=32,
                        pages_per_seq=pps,
                        sliding_window=None,
                    ),
                    chunk_sz=4096,
                    max_ring_pages=8,
                    num_slots=4,
                    sh_sub_chunk=sh_sub,
                    priv_group_size=4,
                    priv_blk_pages=4,
                )
                pg_stride = 256
                smem_cap = 2 + 4 + 4 * 32 * 8
                vmem, smem, sem = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
                h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

                def _kern(*refs):
                    (
                        kvl_r, cuq_r, ckv_r, dt_r, pg_hbm_r,
                        q_hbm, km_hbm, gt_hbm, kvc_hbm, out_hbm,
                        q_vm, km_vm, gt_vm, o_out_vm,
                        bkv_vm, st_vm, o_vm, wr_sm, bkv_sems, pg_buf, pg_meta, pg_sem,
                    ) = refs
                    pltpu.sync_copy(q_hbm, q_vm)
                    pltpu.sync_copy(km_hbm, km_vm)
                    pltpu.sync_copy(gt_hbm, gt_vm)
                    rpa_mod._run_rpad_vmem_core(
                        kv_lens_ref=kvl_r,
                        page_indices_ref=pg_hbm_r,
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
                        init_sv_vmem_ref=None,
                        written_cnt_smem_ref=wr_sm,
                        bkv_sems=bkv_sems,
                        cache_write_sem=None,
                        sm_scale=128.0 ** -0.5,
                        sliding_window=None,
                        k_scale=0.1,
                        v_scale=0.13,
                        cfg=cfg_ful,
                        one_block_per_seq=True,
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

                with mock.patch.object(rpa_mod, "_ENABLE_W153_BD4_SH32_REPACK", enabled):
                    out = pl.pallas_call(
                        _kern,
                        out_shape=jax.ShapeDtypeStruct((b_toks, 512), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=4,
                            in_specs=(h_sp, h_sp, h_sp, h_sp, h_sp),
                            out_specs=h_sp,
                            grid=(1,),
                            scratch_shapes=(
                                vmem((b_toks, 16, 128), jnp.bfloat16),
                                vmem((b_toks, 1, 4, 128), jnp.float8_e4m3fn),
                                vmem((b_toks, 512), jnp.bfloat16),
                                vmem((b_toks, 512), jnp.bfloat16),
                                vmem((4, 16, 128, 1, 4, 128), jnp.float8_e4m3fn),
                                vmem((3, 32 * 8, 128), jnp.float32),
                                vmem((b_toks, 8, 128), jnp.bfloat16),
                                smem((smem_cap,), jnp.int32),
                                sem((4,)),
                                smem((2 * pg_stride,), jnp.int32),
                                smem((4,), jnp.int32),
                                sem((1,)),
                            ),
                        ),
                        interpret=ip_race,
                    )(kvl, cq, ckv, dt_full, pg_f, q_in, km, gt, kvc)
                return np.asarray(out)

            for pg_lbl, mode_b, sh_sub in (
                ("BF32_GRP4_MX", rm_bf32, 1024),
                ("SH32_GRP4_MX", rm_sh32, 0),
            ):
                pg_off = _run_pg_hbm(mode_b, sh_sub, False)
                pg_on = _run_pg_hbm(mode_b, sh_sub, True)
                self.assertTrue(np.all(np.isfinite(pg_on.astype(np.float32))), pg_lbl)
                self.assertTrue(np.array_equal(pg_off.view(np.uint16), pg_on.view(np.uint16)), pg_lbl)
                print(f"W153_INTERP_PG_HBM_{pg_lbl}_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w153_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x TP=16 AOT contracts for BD4 shared32 repack and +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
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

        def _aot_imem(
            tp: int, b_a: int, pps_a: int, sh_g: int, shfp8: bool, *, enabled: bool, lhs_fp8: str = "0"
        ) -> float:
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is_tp16 else 1280
            pre_cols = 4096 if (lhs_fp8 == "1" or not is_tp16) else 2048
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
            if sh_g > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                fp8_tok = "shfp8," if shfp8 else ""
                rm_f = (
                    f"{pfx}w8,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                )
                df_len = 3 + max(1, b_a // sh_g)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                df_len = 3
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
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(rpa_mod, "_ENABLE_W153_BD4_SH32_REPACK", enabled),
            ):
                _set_w153_env(tp, lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh):
                    comp = (
                        jax.jit(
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
                        )
                        .lower(*sh_a)
                        .compile()
                    )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        for lbl, tp, b_a, pps_a, sh_g, shfp8, lhs_fp8, cap_kb, is_guard in (
            ("TP16_B64_256K_BF32", 16, 64, 512, 32, False, "0", 4000.0, False),
            ("TP16_B128_256K_BF32", 16, 128, 512, 32, False, "0", 4200.0, False),
            ("TP16_B128_256K_SH32", 16, 128, 512, 32, True, "0", 4500.0, False),
            ("TP16_B256_256K_W4_BF32", 16, 256, 512, 32, False, "1", 4600.0, False),
            ("TP16_B384_256K_W4_SH32", 16, 384, 512, 32, True, "1", 5200.0, False),
            ("GUARD_TP16_B128_256K_SH64", 16, 128, 512, 64, False, "0", 5200.0, True),
            ("GUARD_TP16_B128_11K_NS", 16, 128, 32, 0, False, "0", 4500.0, True),
            ("GUARD_TP8_B128_256K_BF32", 8, 128, 512, 32, False, "0", 4600.0, True),
        ):
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, shfp8, enabled=True, lhs_fp8=lhs_fp8)
            self.assertGreater(im_on, 0.0)
            self.assertLessEqual(im_on, cap_kb, (lbl, im_on, cap_kb))
            if is_guard:
                im_off = _aot_imem(tp, b_a, pps_a, sh_g, shfp8, enabled=False, lhs_fp8=lhs_fp8)
                self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=(lbl, im_off, im_on))
                print(f"W153_AOT {lbl}: off={im_off:.1f}KB on={im_on:.1f}KB (+0.0KB GUARD)", flush=True)
            else:
                print(f"W153_AOT {lbl}: on={im_on:.1f}KB <= {cap_kb:.1f}KB", flush=True)


if __name__ == "__main__":
    unittest.main()
