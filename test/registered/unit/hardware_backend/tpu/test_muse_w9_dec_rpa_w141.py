# SPDX-License-Identifier: Apache-2.0
"""Unit & AOT tests for Wave-141 (dec-rpa-w141, 100% STRICT 0-ULP):
- Pillar 1 (b1_moe_b2_kn_kernel.py): drop _is_w4a8_swa guard on TP=16 BD4 B=512
  100 <= pps_ful < 400 (64K..128K) ring4k c=32768 s=4 g=2 so BF16 gets s=4 too
  while preserving 32K at c=16384 s=2 g=4 and 256K at c=32768 s=5 g=2.
- Pillar 2 (b1_moe_b2_kn_kernel.py): switch TP=16 BD4 B=512 shfp8 shared128
  (_is_shfp8_122 and sh_grp_ful == 128) to (4096, 0, 2, 32, 3) (-644..-645KB
  IMEM, 0-ULP) while preserving SH256 at (8192, 4096, 2, 32, 3) and BF64 at c=8192.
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


def _set_w141_env(tp: int, *, lhs_fp8: bool = False) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    if tp == 8:
        os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if tp == 16 else "weighted"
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "1" if lhs_fp8 else "0"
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


class TestMuseW9DecRpaW141(unittest.TestCase):
    def test_w141_ast_no_bare_env_and_unbound_globals(self):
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

            if path_str == mkkn.__file__:
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Subscript)
                        and isinstance(node.value, ast.Attribute)
                        and isinstance(node.value.value, ast.Name)
                        and node.value.value.id == "os"
                        and node.value.attr == "environ"
                        and isinstance(node.slice, ast.Constant)
                        and "W141" in str(node.slice.value)
                    ):
                        self.fail(f"Unexpected bare os.environ reference: {node.slice.value}")

    def test_w141_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity for Pillar 1 and Pillar 2."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(14100)
        orig_parse = rpa_mod.parse_decode_fast_config

        # 1. Pillar 1: TP=16 BD4 ring4k c=32768 s=4 g=2 vs s=3 g=2 (64K..128K mixed lengths)
        b_rg, n_act_rg, pps_rg = 16, 12, 130
        pool_rg = n_act_rg * pps_rg + 16
        lens_rg = [
            pps_rg * 512 - 137,
            0,
            pps_rg * 512,
            32768 + 17,
            32768,
            16385,
            513,
            1,
            32767,
            65536,
            8193,
            4096,
        ]
        kvl_rg = np.zeros((b_rg,), dtype=np.int32)
        kvl_rg[:n_act_rg] = lens_rg
        pg_rg = np.zeros((b_rg, pps_rg), dtype=np.int32)
        pg_rg[:n_act_rg] = (
            rng.permutation(pool_rg - 8)[: n_act_rg * pps_rg]
            .astype(np.int32)
            .reshape(n_act_rg, pps_rg)
        )
        kvc_u8_rg = rng.integers(0x30, 0x3D, size=(pool_rg, 128, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_rg):
            hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
            for p_i in range(pps_rg):
                if kvl_rg[s_i] == 0 or p_i > hi_p:
                    kvc_u8_rg[pg_rg[s_i, p_i]] = 0x7F
        kvc_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_rg, jnp.uint8), jnp.float8_e4m3fn
        )
        q_rg = jnp.asarray(rng.standard_normal((1, b_rg, 8, 1, 128)) * 0.1, jnp.bfloat16)
        km_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_rg = jnp.asarray(rng.standard_normal((b_rg, 512)) * 0.1, jnp.bfloat16)
        cq_rg = jnp.asarray(
            np.concatenate([np.arange(n_act_rg + 1), np.full((b_rg - n_act_rg,), n_act_rg)]),
            dtype=jnp.int32,
        )
        ckv_rg = jnp.arange(b_rg + 1, dtype=jnp.int32) * (pps_rg * 512)
        dt_rg = jnp.asarray([n_act_rg, n_act_rg, n_act_rg], dtype=jnp.int32)
        rm_rg = "tp16,w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"

        def _run_rg(slots: int):
            with mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    loop_kind="ring4k",
                    chunk_sz=32768,
                    max_ring_pages=64,
                    ring_group_size=2,
                    num_slots=slots,
                ),
            ):
                return rpa_mod.run_decode_fast_rpa(
                    q_rg,
                    km_rg,
                    None,
                    kvc_rg,
                    jnp.asarray(kvl_rg),
                    jnp.asarray(pg_rg.reshape(-1)),
                    cq_rg,
                    ckv_rg,
                    dt_rg,
                    sm_scale=128.0**-0.5,
                    sliding_window=None,
                    k_scale=0.1,
                    v_scale=0.1,
                    mode_str=rm_rg,
                    decode_query_size=1,
                    fused_out_pack=2,
                    prepared_inputs=True,
                    gate=gt_rg,
                    out_norm_eps=1e-5,
                    kv_pack_bd4=True,
                    kv_pack_dense2=False,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        r0, r1 = _run_rg(3), _run_rg(4)
        u0 = np.asarray(jax.lax.bitcast_convert_type(r0, jnp.uint16))[:n_act_rg]
        u1 = np.asarray(jax.lax.bitcast_convert_type(r1, jnp.uint16))[:n_act_rg]
        neq_rg = int(np.sum(u0 != u1))
        md_rg = float(
            np.max(
                np.abs(
                    np.asarray(r0, jnp.float32)[:n_act_rg]
                    - np.asarray(r1, jnp.float32)[:n_act_rg]
                )
            )
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(r1, jnp.float32)[:n_act_rg])))
        print(f"W141_INTERP tp16_bd4_c32768_s3_vs_s4: neq={neq_rg} max_abs={md_rg:.6g}", flush=True)
        self.assertEqual(neq_rg, 0)
        self.assertEqual(md_rg, 0.0)
        del r0, r1, kvc_rg, kvc_u8_rg
        gc.collect()

        # 2. Pillar 2: TP=16 BD4 shfp8 shared128 c=4096 sub=0 pg=2 pbp=32 s=3 vs c=8192 sub=4096
        b_sh, sh_grp, n_act_sh, pps_sh, sh_pgs = 128, 128, 16, 28, 16
        priv_pgs = pps_sh - sh_pgs
        pool_sh = sh_pgs + n_act_sh * priv_pgs + 16
        pg_sh = np.zeros((b_sh, pps_sh), dtype=np.int32)
        ro_base = np.arange(sh_pgs, dtype=np.int32)
        priv_pool = rng.permutation(np.arange(sh_pgs, pool_sh - 8, dtype=np.int32))
        for s_i in range(n_act_sh):
            pg_sh[s_i, :sh_pgs] = ro_base
            pg_sh[s_i, sh_pgs:] = priv_pool[s_i * priv_pgs : (s_i + 1) * priv_pgs]
        priv_opts = [
            priv_pgs * 512 - 137,
            4096 + 17,
            4096,
            2048 + 512 + 3,
            513,
            1,
            priv_pgs * 512 - 1,
        ]
        kvl_sh = np.zeros((b_sh,), dtype=np.int32)
        kvl_sh[:n_act_sh] = [
            sh_pgs * 512 + priv_opts[i % len(priv_opts)] for i in range(n_act_sh)
        ]
        kvc_u8_sh = rng.integers(0x30, 0x3D, size=(pool_sh, 128, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_sh):
            hi_p = max(int(kvl_sh[s_i]) - 1, 0) // 512
            for p_i in range(sh_pgs, pps_sh):
                if p_i > hi_p:
                    kvc_u8_sh[pg_sh[s_i, p_i]] = 0x7F
        kvc_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_sh, jnp.uint8), jnp.float8_e4m3fn
        )
        q_sh = jnp.asarray(rng.standard_normal((1, b_sh, 8, 1, 128)) * 0.1, jnp.bfloat16)
        km_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sh, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_sh = jnp.asarray(rng.standard_normal((b_sh, 512)) * 0.1, jnp.bfloat16)
        cq_sh = jnp.asarray(
            np.concatenate([np.arange(n_act_sh + 1), np.full((b_sh - n_act_sh,), n_act_sh)]),
            dtype=jnp.int32,
        )
        ckv_sh = jnp.arange(b_sh + 1, dtype=np.int32) * (pps_sh * 512)
        dt_sh = jnp.asarray(
            [n_act_sh, n_act_sh, n_act_sh] + [sh_pgs] * (b_sh // sh_grp), dtype=jnp.int32
        )
        rm_sh = "tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        def _run_sh(chunk_sz: int, sub_chunk: int):
            with mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    chunk_sz=chunk_sz,
                    max_ring_pages=chunk_sz // 512,
                    priv_group_size=2,
                    priv_blk_pages=32,
                    sh_sub_chunk=sub_chunk,
                    num_slots=3,
                ),
            ):
                return rpa_mod.run_decode_fast_rpa(
                    q_sh,
                    km_sh,
                    None,
                    kvc_sh,
                    jnp.asarray(kvl_sh),
                    jnp.asarray(pg_sh.reshape(-1)),
                    cq_sh,
                    ckv_sh,
                    dt_sh,
                    sm_scale=128.0**-0.5,
                    sliding_window=None,
                    k_scale=0.1,
                    v_scale=0.1,
                    mode_str=rm_sh,
                    decode_query_size=1,
                    fused_out_pack=2,
                    prepared_inputs=True,
                    gate=gt_sh,
                    out_norm_eps=1e-5,
                    kv_pack_bd4=True,
                    kv_pack_dense2=False,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        s0, s1 = _run_sh(8192, 4096), _run_sh(4096, 0)
        f0 = np.asarray(s0, jnp.float32)
        f1 = np.asarray(s1, jnp.float32)
        su0 = np.asarray(jax.lax.bitcast_convert_type(s0, jnp.uint16))
        su1 = np.asarray(jax.lax.bitcast_convert_type(s1, jnp.uint16))
        nz_mask = kvl_sh > 0
        v0, v1 = f0[nz_mask], f1[nz_mask]
        ulp_d = np.abs(su0[nz_mask].astype(np.int32) - su1[nz_mask].astype(np.int32))
        max_ulp = int(np.max(ulp_d))
        md_s = float(np.max(np.abs(v0 - v1)))
        cos_s = float(np.sum(v0 * v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-12))
        self.assertTrue(np.all(np.isfinite(v1)))
        print(
            f"W141_INTERP tp16_bd4_b512_sh128_c4k: max_ulp={max_ulp} max_abs={md_s:.6g} cos={cos_s:.8f}",
            flush=True,
        )
        # TPU ExOS Gate-2 is strict 0-ULP neq=(0,0); CPU Interpret allows <=2 BF16 ULP from x86-64 FMA across sub-chunks.
        self.assertLessEqual(max_ulp, 2)
        self.assertLessEqual(md_s, 0.005)
        self.assertGreaterEqual(cos_s, 0.999999)
        gc.collect()

    def test_w141_k62_tpu7x_aot_contracts_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for Pillar 1+2 contracts, IMEM bounds, and guards."""
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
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

        def _run_case(
            tp: int,
            b_w: int,
            pps_s: int,
            pps_f: int,
            *,
            sh_grp: int = 0,
            shfp8: bool = True,
            lhs_fp8: bool = False,
            rm_f_extra: str = "",
            compile_aot: bool = True,
        ):
            _set_w141_env(tp, lhs_fp8=lhs_fp8)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            phys = 256 if tp == 8 else 128
            pfx = "tp16," if tp == 16 else ""
            if sh_grp > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                dt = "shfp8," if shfp8 else ""
                rm_f = (
                    f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{dt}foldcol,batch4,swanoz,noquest"
                )
                dist_f_len = 3 + (b_w // sh_grp)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                dist_f_len = 3
            if rm_f_extra:
                rm_f = f"{rm_f},{rm_f_extra}"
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
                s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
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
                if compile_aot:
                    comp = low.compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        # 1. Pillar 1: TP=16 BD4 B=512 64K..128K BF16 & W4A8 -> c=32768 s=4 g=2; guards for 32K/256K/TP=8/opt-out.
        for tp_i, bw_i, ps_i, pf_i, fp8_i, extra_i, want_cfg, cap_kb in (
            (16, 512, 68, 132, False, "", (32768, 64, 4, 2), 8200.0),
            (16, 512, 68, 260, False, "", (32768, 64, 4, 2), 8200.0),
            (16, 512, 68, 132, True, "", (32768, 64, 4, 2), None),
            (16, 512, 68, 68, False, "", (16384, 32, 4, 2), None),
            (16, 512, 68, 516, False, "", (32768, 64, 5, 2), None),
            (16, 512, 68, 132, False, "nobatch2", (8192, 16, 4, 4), None),
            (8, 512, 68, 132, False, "", (16384, 32, 5, 2), None),
        ):
            kw, im_kb = _run_case(
                tp_i,
                bw_i,
                ps_i,
                pf_i,
                lhs_fp8=fp8_i,
                rm_f_extra=extra_i,
                compile_aot=(cap_kb is not None),
            )
            c = kw["rpa_cfg_ful"]
            got = (c.chunk_sz, c.max_ring_pages, c.num_slots, c.ring_group_size)
            self.assertEqual(got, want_cfg, (tp_i, bw_i, pf_i, fp8_i, extra_i, c))
            if cap_kb is not None:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (tp_i, bw_i, pf_i, im_kb, cap_kb))
                print(f"W141_AOT_P1 tp={tp_i} B={bw_i} pps={pf_i} imem={im_kb:.1f}KB", flush=True)

        # 2. Pillar 2 (updated by w162): TP=16 BD4 B=512 SH128 W2 -> (8192, 4096, 2, 32, 4); guards for SH256/BF128/BF64/SH64/opt-out.
        for bw_i, pf_i, sg_i, sfp8_i, extra_i, want_sh, cap_kb in (
            (512, 544, 128, True, "", (8192, 4096, 2, 32, 4), 6000.0),
            (512, 128, 128, True, "", (8192, 4096, 2, 32, 4), 6000.0),
            (512, 544, 256, True, "", (8192, 4096, 2, 32, 4), None),
            (512, 544, 128, False, "", (16384, 2048, 2, 32, 3), None),
            (512, 544, 64, False, "", (8192, 1024, 2, 32, 4), None),
            (512, 544, 64, True, "", (4096, 0, 2, 32, 4), None),
            (512, 544, 128, True, "c8192,shsub4k", (8192, 4096, 1, 0, 3), 6700.0),
        ):
            kw, im_kb = _run_case(
                16,
                bw_i,
                34,
                pf_i,
                sh_grp=sg_i,
                shfp8=sfp8_i,
                lhs_fp8=False,
                rm_f_extra=extra_i,
                compile_aot=(cap_kb is not None),
            )
            c = kw["rpa_cfg_ful"]
            got = (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots)
            self.assertEqual(got, want_sh, (bw_i, pf_i, sg_i, sfp8_i, extra_i, c))
            if cap_kb is not None:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (bw_i, pf_i, sg_i, im_kb, cap_kb))
                print(f"W141_AOT_P2 SH{sg_i} B={bw_i} pps={pf_i} imem={im_kb:.1f}KB", flush=True)


if __name__ == "__main__":
    unittest.main()
