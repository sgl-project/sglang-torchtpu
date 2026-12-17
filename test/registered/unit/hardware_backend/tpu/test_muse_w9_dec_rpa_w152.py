# SPDX-License-Identifier: Apache-2.0
"""Pure unittest, race-checked NaN Interpret, and K=62 TPU7x AOT contracts for dec-rpa-w152:
1. TP=16 BD4 shared32 SH32 promotion in `b1_moe_b2_kn_kernel.py` (`pps_ful > 32`,
   `B in (64, 128, 256, 384)`, `2 <= priv_group_size * priv_blk_pages <= 16`,
   `shared_fp8_qkpv=True`): promotes `SH32` `c=8192 s=3` -> `c=4096 s=4`
   (`sh_sub_chunk=0`), preserving strict `#16701` `0-ULP` across both multiple-of-16
   and non-multiple-of-16 `shared_pgs` while cutting `-361.0..-472.5 KB` IMEM; `BF32`
   (`not shared_fp8_qkpv`) stays isolated at `c=8192 s=3`.
2. Strict `0-ULP` bitwise parity vs `c=8192 s=3` (`run_decode_fast_rpa` + `pg_hbm_buf` K4 core),
   plus `K=62` TPU7x `TP=16` AOT baseline-IMEM (`im_new <= im_old`) and isolation guards.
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


def _set_w152_env(tp: int, *, lhs_fp8: str = "0") -> None:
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
):
    priv_pool_sz = shared_pgs + n_act * (pps - shared_pgs) + 32
    priv_toks = [
        (pps - shared_pgs) * 512 - 137,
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
    dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    sh_pgs = jnp.asarray([shared_pgs] * (b_toks // 32), dtype=jnp.int32)
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt, sh_pgs


class TestMuseW9DecRpaW152(unittest.TestCase):
    def test_w152_ast_symtable_and_no_bare_environ(self):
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

    def test_w152_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for TP=16 BD4 shared32 SH32 c=4096 s=4 vs c=8192 s=3."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(15218)
        rm_sh_def = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh_c4s4 = "tp16,w8,shc4096,s4,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl, b_toks, n_act, pps, sh_pgs, m_def, m_c4s4 in (
                ("BD4_B64_SH8_SH32_C4_S4", 64, 61, 64, 8, rm_sh_def, rm_sh_c4s4),
                ("BD4_B64_SH12_SH32_C4_S4", 64, 61, 64, 12, rm_sh_def, rm_sh_c4s4),
                ("BD4_B64_SH24_SH32_C4_S4", 64, 61, 64, 24, rm_sh_def, rm_sh_c4s4),
                ("BD4_B64_SH29_SH32_C4_S4", 64, 61, 64, 29, rm_sh_def, rm_sh_c4s4),
                ("BD4_B64_SH32_SH32_C4_S4", 64, 61, 64, 32, rm_sh_def, rm_sh_c4s4),
            ):
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_pgs_arr = _build_bd4_sh32_fixture(
                    rng, b_toks=b_toks, n_act=n_act, pps=pps, shared_pgs=sh_pgs
                )

                def _run_mode(m_str: str):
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
                        mode_str=m_str,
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

                o_def, kv_def = _run_mode(m_def)
                o_new, kv_new = _run_mode(m_c4s4)
                self.assertTrue(np.all(np.isfinite(o_new.astype(np.float32))), lbl)
                self.assertTrue(np.array_equal(o_def.view(np.uint16), o_new.view(np.uint16)), lbl)
                self.assertTrue(np.array_equal(kv_def, kv_new), lbl)
                print(f"W152_INTERP_{lbl}_0ULP_OK", flush=True)

            # Direct _run_rpad_vmem_core with pg_hbm_buf=True for BD4 SH32 c=4096 s=4 vs c=8192 s=3.
            for pg_lbl, sh_pgs in (
                ("SH32_GRP4_SH12", 12),
                ("SH32_GRP4_SH32", 32),
            ):
                b_toks, pps = 64, 64
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_pgs_arr = _build_bd4_sh32_fixture(
                    rng, b_toks=b_toks, n_act=59, pps=pps, shared_pgs=sh_pgs
                )
                pg_sh_s = sh_pgs_arr
                lane_lt = jnp.arange(128)[None, :] < 64
                q8 = q[0, :, :, 0, :]
                z8 = jnp.zeros_like(q8)
                q_in = jnp.concatenate(
                    [jnp.where(lane_lt, q8, z8), jnp.where(lane_lt, z8, jnp.roll(q8, 64, axis=-1))],
                    axis=1,
                ).reshape(b_toks, 16, 128)
                dt_full = jnp.concatenate([dt, pg_sh_s])

                def _run_pg_hbm(
                    mode_base: str,
                    chunk_sz: int,
                    slots: int,
                    sh_sub: int,
                    priv_g: int,
                    priv_b: int,
                ):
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
                        chunk_sz=chunk_sz,
                        max_ring_pages=chunk_sz // 512,
                        num_slots=slots,
                        sh_sub_chunk=sh_sub,
                        priv_group_size=priv_g,
                        priv_blk_pages=priv_b,
                    )
                    slot_pg = max(cfg_ful.max_ring_pages, priv_g * priv_b)
                    pg_stride = 256
                    smem_cap = 2 + slots + 4 * 32 * 8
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
                                vmem((slots, slot_pg, 128, 1, 4, 128), jnp.float8_e4m3fn),
                                vmem((3, 32 * 8, 128), jnp.float32),
                                vmem((b_toks, 8, 128), jnp.bfloat16),
                                smem((smem_cap,), jnp.int32),
                                sem((slots,)),
                                smem((2 * pg_stride,), jnp.int32),
                                smem((4,), jnp.int32),
                                sem((1,)),
                            ),
                        ),
                        interpret=ip_race,
                    )(kvl, cq, ckv, dt_full, pg_f, q_in, km, gt, kvc)
                    return np.asarray(out)

                pg_c8s3 = _run_pg_hbm(rm_sh_def, 8192, 3, 4096, 4, 4)
                pg_c4s4 = _run_pg_hbm(rm_sh_def, 4096, 4, 0, 4, 4)
                self.assertTrue(np.all(np.isfinite(pg_c4s4.astype(np.float32))), pg_lbl)
                self.assertTrue(np.array_equal(pg_c8s3.view(np.uint16), pg_c4s4.view(np.uint16)), pg_lbl)
                print(f"W152_INTERP_PG_HBM_{pg_lbl}_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w152_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x TP=16 AOT contracts for shared32 c=4096 s=4 and all opt-outs."""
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
            df_len = 3 + max(1, b_a // sh_g)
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
                _set_w152_env(tp, lhs_fp8=lhs_fp8)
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
            return seen[0]["rpa_cfg_ful"], im_kb

        rm_bf_def = "tp16,w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh_def = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_sh_c8s3 = "tp16,w8,shared32,shfp8,c8192,s3,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Active TP=16 BD4 SH32 promotions (compile TPU7x AOT vs c8192,s3 baseline IMEM).
        for lbl, b_a, pps_a, rm_f, lhs_fp8, exp_sub, cap_kb in (
            ("TP16_B64_256K_SH32_DEF", 64, 512, rm_sh_def, "0", 0, 3900.0),
            ("TP16_B128_256K_SH32_DEF", 128, 512, rm_sh_def, "0", 0, 4100.0),
            ("TP16_B256_256K_W4_SH32", 256, 512, rm_sh_def, "1", 0, 4450.0),
            ("TP16_B384_256K_SH32_DEF", 384, 512, rm_sh_def, "0", 0, 4250.0),
        ):
            cfg_f, im_kb = _aot_case(16, b_a, pps_a, 32, rm_f, lhs_fp8=lhs_fp8, compile_aot=True)
            cfg_base, im_old = _aot_case(16, b_a, pps_a, 32, rm_sh_c8s3, lhs_fp8=lhs_fp8, compile_aot=True)
            self.assertEqual((cfg_base.chunk_sz, cfg_base.num_slots), (8192, 3), lbl)
            self.assertEqual(
                (cfg_f.chunk_sz, cfg_f.sh_sub_chunk, cfg_f.num_slots, cfg_f.priv_group_size, cfg_f.priv_blk_pages),
                (4096, exp_sub, 4, 4, 4),
                lbl,
            )
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            self.assertLessEqual(im_kb, im_old, (lbl, im_kb, im_old))
            print(
                f"W152_AOT {lbl}: c={cfg_f.chunk_sz} sub={cfg_f.sh_sub_chunk} s={cfg_f.num_slots} "
                f"pg={cfg_f.priv_group_size} pbp={cfg_f.priv_blk_pages} imem={im_kb:.1f}KB (base={im_old:.1f}KB)",
                flush=True,
            )

        # 2. BF32 isolation and opt-out guards (lowering verification).
        for lbl, tp, b_a, pps_a, sh_g, rm_f, lhs_fp8, exp_c, exp_sub, exp_s in (
            ("GUARD_B64_BF32_ISOLATED", 16, 64, 512, 32, rm_bf_def, "0", 8192, 1024, 3),
            ("GUARD_B128_BF32_ISOLATED", 16, 128, 512, 32, rm_bf_def, "0", 8192, 1024, 3),
            ("GUARD_B256_W4_BF32_ISOLATED", 16, 256, 512, 32, rm_bf_def, "1", 8192, 1024, 3),
            ("GUARD_B384_BF32_ISOLATED", 16, 384, 512, 32, rm_bf_def, "0", 8192, 1024, 3),
            ("GUARD_EXPLICIT_S3", 16, 64, 512, 32, "tp16,w8,c4096,s3,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 4096, 0, 3),
            ("GUARD_EXPLICIT_C8192", 16, 64, 512, 32, "tp16,w8,c8192,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 8192, 4096, 3),
            ("GUARD_EXPLICIT_SHC4096_SH", 16, 64, 512, 32, "tp16,w8,shc4096,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 4096, 0, 4),
            ("GUARD_EXPLICIT_SHSUB2K", 16, 64, 512, 32, "tp16,w8,shared32,shfp8,shsub2k,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 8192, 2048, 3),
            ("GUARD_EXPLICIT_NOPRIVGRP", 16, 64, 512, 32, "tp16,w8,shared32,shfp8,noprivgrp,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 8192, 4096, 3),
            ("GUARD_B512_SH32", 16, 512, 512, 32, rm_sh_def, "0", 8192, 4096, 3),
            ("GUARD_PPS_LE_32", 16, 64, 32, 32, rm_sh_def, "0", 2048, 0, 4),
            ("GUARD_BF64", 16, 64, 512, 64, "tp16,w8,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 16384, 2048, 3),
            ("GUARD_TP8_B256_SH32_BF", 8, 256, 512, 32, "w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 8192, 2048, 3),
            ("GUARD_TP8_B512_SH32", 8, 512, 512, 32, "w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest", "0", 8192, 2048, 3),
        ):
            cfg_g, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, lhs_fp8=lhs_fp8, compile_aot=False)
            self.assertEqual((cfg_g.chunk_sz, cfg_g.sh_sub_chunk, cfg_g.num_slots), (exp_c, exp_sub, exp_s), lbl)
            print(f"W152_GUARD {lbl}: c={cfg_g.chunk_sz} sub={cfg_g.sh_sub_chunk} s={cfg_g.num_slots}", flush=True)


if __name__ == "__main__":
    unittest.main()
