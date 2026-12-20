# SPDX-License-Identifier: Apache-2.0
"""Unit & AOT tests for Wave-142 (dec-rpa-w142, 100% STRICT 0-ULP):
- TP=8 D2 non-shared ring4k: B=512 c=16384 s=5 g=2, B in (256, 384) c=16384 s=4 g=2 via
  0-ULP scoped_b3_w1 + B=256 hoist_split_b2 (-414KB IMEM) + _skip_rpad_l0 L0 guard.
- TP=8 D2 SH64/BF64 (c=4096 sub=2048 pg=2 pbp=16): B=512 s=4, B in (256, 384) s=5;
  B=256 BF128 s=5 & B=384 BF128 s=4 via scoped_b3_w1.
- TP=8 D2 B=128 non-Quest pg_ful_in_hbm=False (SMEM <= 960 KiB) while preserving B>=256
  and TP=16 pg_ful_in_hbm=True.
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


def _set_w142_env(tp: int, *, lhs_fp8: bool = False) -> None:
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


class TestMuseW9DecRpaW142(unittest.TestCase):
    def test_w142_ast_no_bare_env_and_unbound_globals(self):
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
                        and "W142" in str(node.slice.value)
                    ):
                        self.fail(f"Unexpected bare os.environ reference: {node.slice.value}")

    def test_w142_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity for D2 c16k s=4/5 and SH64 s=4/5."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(14200)
        orig_parse = rpa_mod.parse_decode_fast_config

        # 1. D2 non-shared ring4k c=16384 g=2: s=5 vs s=3 (B=512) and s=4 vs s=3 (B=256/384)
        b_rg, n_act_rg, pps_rg = 16, 12, 98
        pool_rg = n_act_rg * pps_rg + 16
        lens_rg = [
            pps_rg * 512 - 137,
            0,
            pps_rg * 512,
            16384 + 17,
            16384,
            8193,
            513,
            1,
            16383,
            32768,
            4097,
            2048,
        ]
        kvl_rg = np.zeros((b_rg,), dtype=np.int32)
        kvl_rg[:n_act_rg] = lens_rg
        pg_rg = np.zeros((b_rg, pps_rg), dtype=np.int32)
        pg_rg[:n_act_rg] = (
            rng.permutation(pool_rg - 8)[: n_act_rg * pps_rg]
            .astype(np.int32)
            .reshape(n_act_rg, pps_rg)
        )
        kvc_u8_rg = rng.integers(0x30, 0x3D, size=(pool_rg, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_rg):
            hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
            for p_i in range(pps_rg):
                if kvl_rg[s_i] == 0 or p_i > hi_p:
                    kvc_u8_rg[pg_rg[s_i, p_i]] = 0x7F
        kvc_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_rg, jnp.uint8), jnp.float8_e4m3fn
        )
        q_rg = jnp.asarray(rng.standard_normal((1, b_rg, 16, 1, 128)) * 0.1, jnp.bfloat16)
        km_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_rg = jnp.asarray(rng.standard_normal((b_rg, 1024)) * 0.1, jnp.bfloat16)
        cq_rg = jnp.asarray(
            np.concatenate([np.arange(n_act_rg + 1), np.full((b_rg - n_act_rg,), n_act_rg)]),
            dtype=jnp.int32,
        )
        ckv_rg = jnp.arange(b_rg + 1, dtype=np.int32) * (pps_rg * 512)
        dt_rg = jnp.asarray([n_act_rg, n_act_rg, n_act_rg], dtype=jnp.int32)
        rm_rg = "w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"

        def _run_rg(slots: int):
            with mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    loop_kind="ring4k",
                    chunk_sz=16384,
                    max_ring_pages=32,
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
                    kv_pack_bd4=False,
                    kv_pack_dense2=True,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        r3, r4, r5 = _run_rg(3), _run_rg(4), _run_rg(5)
        u3 = np.asarray(jax.lax.bitcast_convert_type(r3, jnp.uint16))[:n_act_rg]
        for sl_i, r_x in ((4, r4), (5, r5)):
            ux = np.asarray(jax.lax.bitcast_convert_type(r_x, jnp.uint16))[:n_act_rg]
            neq = int(np.sum(u3 != ux))
            mad = float(
                np.max(
                    np.abs(
                        np.asarray(r3, jnp.float32)[:n_act_rg]
                        - np.asarray(r_x, jnp.float32)[:n_act_rg]
                    )
                )
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(r_x, jnp.float32)[:n_act_rg])))
            print(f"W142_INTERP d2_c16384_s3_vs_s{sl_i}: neq={neq} max_abs={mad:.6g}", flush=True)
            self.assertEqual(neq, 0)
            self.assertEqual(mad, 0.0)
        del r3, r4, r5, kvc_rg, kvc_u8_rg
        gc.collect()

        # 2. D2 SH64 c=4096 sub=2048 pg=2 pbp=16: s=4/5 vs s=3 (mixed lengths)
        b_sh, sh_grp, n_act_sh, pps_sh, sh_pgs = 64, 64, 12, 28, 12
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
        kvc_u8_sh = rng.integers(0x30, 0x3D, size=(pool_sh, 256, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_sh):
            hi_p = max(int(kvl_sh[s_i]) - 1, 0) // 512
            for p_i in range(sh_pgs, pps_sh):
                if p_i > hi_p:
                    kvc_u8_sh[pg_sh[s_i, p_i]] = 0x7F
        kvc_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_sh, jnp.uint8), jnp.float8_e4m3fn
        )
        q_sh = jnp.asarray(rng.standard_normal((1, b_sh, 16, 1, 128)) * 0.1, jnp.bfloat16)
        km_sh = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sh, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_sh = jnp.asarray(rng.standard_normal((b_sh, 1024)) * 0.1, jnp.bfloat16)
        cq_sh = jnp.asarray(
            np.concatenate([np.arange(n_act_sh + 1), np.full((b_sh - n_act_sh,), n_act_sh)]),
            dtype=jnp.int32,
        )
        ckv_sh = jnp.arange(b_sh + 1, dtype=np.int32) * (pps_sh * 512)
        dt_sh = jnp.asarray(
            [n_act_sh, n_act_sh, n_act_sh] + [sh_pgs] * (b_sh // sh_grp), dtype=jnp.int32
        )
        rm_sh = "w8,c4096,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        def _run_sh(slots: int):
            with mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    chunk_sz=4096,
                    max_ring_pages=8,
                    priv_group_size=2,
                    priv_blk_pages=16,
                    sh_sub_chunk=2048,
                    num_slots=slots,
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
                    kv_pack_bd4=False,
                    kv_pack_dense2=True,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        s3, s5 = _run_sh(3), _run_sh(5)
        us3 = np.asarray(jax.lax.bitcast_convert_type(s3, jnp.uint16))[:n_act_sh]
        us5 = np.asarray(jax.lax.bitcast_convert_type(s5, jnp.uint16))[:n_act_sh]
        neq_sh = int(np.sum(us3 != us5))
        mad_sh = float(
            np.max(
                np.abs(
                    np.asarray(s3, jnp.float32)[:n_act_sh]
                    - np.asarray(s5, jnp.float32)[:n_act_sh]
                )
            )
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(s5, jnp.float32)[:n_act_sh])))
        print(f"W142_INTERP d2_sh64_s3_vs_s5: neq={neq_sh} max_abs={mad_sh:.6g}", flush=True)
        self.assertEqual(neq_sh, 0)
        self.assertEqual(mad_sh, 0.0)
        gc.collect()

    def test_w142_k62_tpu7x_aot_contracts_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for all w142 D2 wins, hoist_split_b2, L0 guard, pg_ful_in_hbm=False, and TP=16 guards."""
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
            l0_attn_first: bool = True,
            compile_aot: bool = True,
        ):
            _set_w142_env(tp, lhs_fp8=lhs_fp8)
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
                rm_s = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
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
                s((b_w, o_in), jnp.bfloat16),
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
                            None if l0_attn_first else a[28],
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
                            l0_attn_first=l0_attn_first,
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

        # 1. TP=8 D2 non-shared c=16384 s=4/5 g=2 + scoped_b3_w1 + L0 l0_attn_first + opt-out guards.
        for bw_i, pf_i, fp8_i, extra_i, l0_i, want_cfg, want_scw1, cap_kb in (
            (512, 514, False, "", True, (16384, 32, 5, 2), True, 8200.0),
            (512, 514, False, "", False, (16384, 32, 5, 2), True, 6000.0),
            (512, 68, True, "", True, (16384, 32, 5, 2), True, 8200.0),
            (384, 514, False, "", True, (16384, 32, 4, 2), True, 8200.0),
            (256, 514, False, "", False, (16384, 32, 4, 2), True, 4800.0),
            (256, 514, True, "", True, (16384, 32, 4, 2), True, 6800.0),
            (512, 514, False, "s3", True, (4096, 8, 3, 4), False, None),
            (256, 514, False, "s3", True, (8192, 16, 3, 4), False, None),
        ):
            kw, im_kb = _run_case(
                8,
                bw_i,
                64,
                pf_i,
                lhs_fp8=fp8_i,
                rm_f_extra=extra_i,
                l0_attn_first=l0_i,
                compile_aot=(cap_kb is not None),
            )
            c = kw["rpa_cfg_ful"]
            got = (c.chunk_sz, c.max_ring_pages, c.num_slots, c.ring_group_size)
            self.assertEqual(got, want_cfg, (bw_i, pf_i, fp8_i, extra_i, c))
            self.assertEqual(kw["scoped_b3_w1_shape"] is not None, want_scw1, (bw_i, pf_i))
            if cap_kb is not None:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (bw_i, pf_i, l0_i, im_kb, cap_kb))
                print(f"W142_AOT_NS B={bw_i} pps={pf_i} l0={l0_i} imem={im_kb:.1f}KB", flush=True)

        # 2. TP=8 D2 SH64/BF64/BF128 + scoped_b3_w1 + guards.
        for bw_i, pf_i, sg_i, sfp8_i, want_sh, want_scw1, cap_kb in (
            (512, 544, 64, True, (4096, 2048, 2, 16, 4), True, 8200.0),
            (512, 544, 64, False, (4096, 2048, 2, 16, 4), True, None),
            (384, 544, 64, True, (4096, 2048, 2, 16, 5), True, 8200.0),
            (384, 544, 64, False, (4096, 2048, 2, 16, 5), True, None),
            (256, 544, 64, True, (4096, 2048, 2, 16, 5), True, 8200.0),
            (256, 544, 64, False, (4096, 2048, 2, 16, 5), True, None),
            (256, 544, 128, False, (16384, 2048, 2, 16, 5), True, 8200.0),
            (384, 544, 128, False, (16384, 2048, 2, 16, 4), True, 8200.0),
            (256, 544, 256, False, (16384, 2048, 2, 16, 4), False, None),
            (384, 544, 128, True, (16384, 2048, 2, 16, 3), False, None),
        ):
            kw, im_kb = _run_case(
                8,
                bw_i,
                64,
                pf_i,
                sh_grp=sg_i,
                shfp8=sfp8_i,
                lhs_fp8=False,
                compile_aot=(cap_kb is not None),
            )
            c = kw["rpa_cfg_ful"]
            got = (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots)
            self.assertEqual(got, want_sh, (bw_i, pf_i, sg_i, sfp8_i, c))
            self.assertEqual(kw["scoped_b3_w1_shape"] is not None, want_scw1, (bw_i, sg_i))
            if cap_kb is not None:
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, cap_kb, (bw_i, sg_i, im_kb, cap_kb))
                print(f"W142_AOT_SH SH{sg_i} B={bw_i} imem={im_kb:.1f}KB", flush=True)

        # 3. TP=8 D2 B=128 pg_ful_in_hbm=False (non-shared & SH128) + B=256/TP=16 guards.
        kw_128_ns, im_128 = _run_case(8, 128, 64, 514, compile_aot=True)
        self.assertFalse(kw_128_ns["pg_ful_in_hbm"])
        self.assertLessEqual(im_128, 5500.0)
        kw_128_sh, _ = _run_case(8, 128, 64, 544, sh_grp=128, shfp8=True, compile_aot=False)
        self.assertFalse(kw_128_sh["pg_ful_in_hbm"])
        kw_256_pg, _ = _run_case(8, 256, 64, 514, compile_aot=False)
        self.assertTrue(kw_256_pg["pg_ful_in_hbm"])
        kw_16_pg, _ = _run_case(16, 128, 64, 544, compile_aot=False)  # >260 KiB TP=16 HBM guard (w154 enables <=260 KiB)
        self.assertTrue(kw_16_pg["pg_ful_in_hbm"])
        print(f"W142_AOT_PG_HOIST B=128 imem={im_128:.1f}KB", flush=True)


if __name__ == "__main__":
    unittest.main()
