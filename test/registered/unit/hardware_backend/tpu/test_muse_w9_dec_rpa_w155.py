# SPDX-License-Identifier: Apache-2.0
"""Pure unittest, race-checked NaN Interpret, and K=62 TPU7x AOT contracts for dec-rpa-w155:
1. TP=8 D2 B=64 >=256K (pps_ful > 160) SH64 promotion in `b1_moe_b2_kn_kernel.py`:
   shrinks `chunk_sz=8192 -> 4096` (preserving `sh_sub_chunk=2048, priv_group_size=2,
   priv_blk_pages=16, num_slots=4`), unlocking `_use_pg1_always` (`_run_repacked_pg1(32, 16)`)
   with `-593 KB` IMEM and `-0.55%..-0.95%` K=62 latency across 27K/64K/256K U/MX (`+1.62%` E2E)
   at strict 0-ULP.
2. Preserves `BF64` at `c=8192, s=4`, `pps_ful <= 160` (`64K`/`128K`), `B != 64`, `TP=16`,
   and explicit opt-outs.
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


def _set_w155_env(tp: int, *, lhs_fp8: str = "0") -> None:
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


def _build_d2_sh64_fixture(
    rng: np.random.Generator,
    *,
    b_toks: int,
    n_act: int,
    pps: int,
    shared_pgs: int,
):
    page_size = 512  # phys_rows=256 * dense2(2) = 512 tokens/page
    priv_pool_sz = shared_pgs + n_act * (pps - shared_pgs) + 32
    priv_toks = [
        (pps - shared_pgs) * page_size - 137,
        16 * page_size + 3 * page_size + 29,
        16 * page_size,
        8 * page_size + 17,
        page_size + 1,
        1,
        0,
    ]
    kvl = np.array(
        [
            (shared_pgs * page_size + priv_toks[i % len(priv_toks)]) if i < n_act else 0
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

    kvc_u8 = rng.integers(0x30, 0x3D, size=(priv_pool_sz, 256, 1, 4, 128), dtype=np.uint8)
    for s_i in range(n_act):
        hi_p = max(int(kvl[s_i]) - 1, 0) // page_size
        for p_i in range(shared_pgs, pps):
            if kvl[s_i] == 0 or p_i > hi_p:
                kvc_u8[pg_mat[s_i, p_i]] = 0x7F
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, b_toks, 16, 1, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(b_toks, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((b_toks, 1024)) * 0.1, jnp.bfloat16)
    cq = jnp.arange(b_toks + 1, dtype=np.int32)
    ckv = jnp.arange(b_toks + 1, dtype=np.int32) * (pps * page_size)
    dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
    sh_pgs = jnp.asarray([shared_pgs] * max(1, b_toks // 64), dtype=np.int32)
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt, sh_pgs


class TestMuseW9DecRpaW155(unittest.TestCase):
    def test_w155_ast_symtable_and_no_bare_environ(self):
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

    def test_w155_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for TP=8 D2 B=64 pps>160 SH64 c=4096 vs c=8192."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(15518)
        orig_parse = rpa_mod.parse_decode_fast_config
        rm_sh = "w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl, rm_str, n_act, pps, sh_pgs in (
                ("D2_B64_SH64_1QT_SH12_PPS168", rm_sh, 10, 168, 12),
                ("D2_B64_SH64_1QT_SH17_PPS168", rm_sh, 10, 168, 17),
                ("D2_B64_SH64_2QT_SH32_PPS168", rm_sh, 40, 168, 32),
            ):
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_arr = _build_d2_sh64_fixture(
                    rng, b_toks=64, n_act=n_act, pps=pps, shared_pgs=sh_pgs
                )

                def _run_c(chunk_sz: int):
                    def _patched_parse(*pa, **pkw):
                        return dataclasses.replace(
                            orig_parse(*pa, **pkw),
                            chunk_sz=chunk_sz,
                            max_ring_pages=chunk_sz // 512,
                            sh_sub_chunk=2048,
                            priv_group_size=2,
                            priv_blk_pages=16,
                            num_slots=4,
                        )

                    with mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_patched_parse):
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
                            v_scale=0.1,
                            mode_str=rm_str,
                            decode_query_size=1,
                            fused_out_pack=2,
                            prepared_inputs=True,
                            gate=gt,
                            out_norm_eps=1e-5,
                            kv_pack_bd4=False,
                            kv_pack_dense2=True,
                            shared_pages=sh_arr,
                            interpret=ip_race,
                        )
                        return np.asarray(o[:n_act]), np.asarray(
                            jax.lax.bitcast_convert_type(kvc_out, jnp.uint8)
                        )

                o_old, kv_old = _run_c(8192)
                o_new, kv_new = _run_c(4096)
                self.assertTrue(np.all(np.isfinite(o_new.astype(np.float32))), lbl)
                self.assertTrue(np.array_equal(o_old.view(np.uint16), o_new.view(np.uint16)), lbl)
                self.assertTrue(np.array_equal(kv_old, kv_new), lbl)
                print(f"W155_INTERP_{lbl}_0ULP_OK", flush=True)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        jax.clear_caches()
        gc.collect()

    def test_w155_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts, IMEM drop (im_new <= im_old), and isolation guards."""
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
                _set_w155_env(tp, lhs_fp8=lhs_fp8)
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

        rm_sh64 = "w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_bf64 = "w8,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Active TP=8 D2 B=64 >=256K SH64 promotions vs shc8192 baseline IMEM.
        for lbl, rm_f, rm_old, lhs_fp8, cap_kb in (
            ("TP8_B64_256K_SH64_W2", rm_sh64, f"{rm_sh64},shc8192", "0", 5600.0),
            ("TP8_B64_256K_SH64_W4", rm_sh64, f"{rm_sh64},shc8192", "1", 5600.0),
        ):
            cfg_new, im_new = _aot_case(8, 64, 256, 64, rm_f, lhs_fp8=lhs_fp8, compile_aot=True)
            cfg_old, im_old = _aot_case(8, 64, 256, 64, rm_old, lhs_fp8=lhs_fp8, compile_aot=True)
            self.assertEqual((cfg_old.chunk_sz, cfg_old.num_slots), (8192, 4), lbl)
            self.assertEqual(
                (cfg_new.chunk_sz, cfg_new.sh_sub_chunk, cfg_new.priv_group_size, cfg_new.priv_blk_pages, cfg_new.num_slots),
                (4096, 2048, 2, 16, 4),
                lbl,
            )
            self.assertGreater(im_new, 0.0)
            self.assertLessEqual(im_new, cap_kb, (lbl, im_new, cap_kb))
            self.assertLessEqual(im_new, im_old - 400.0, (lbl, im_new, im_old))
            print(
                f"W155_AOT {lbl}: c={cfg_new.chunk_sz} sub={cfg_new.sh_sub_chunk} s={cfg_new.num_slots} "
                f"pg={cfg_new.priv_group_size} pbp={cfg_new.priv_blk_pages} imem={im_new:.1f}KB (base={im_old:.1f}KB)",
                flush=True,
            )

        # 2. Boundary (pps<=160) and opt-out isolation guards.
        for lbl, tp, b_a, pps_a, sh_g_a, rm_f, exp_c, exp_sub, exp_pg, exp_pbp, exp_s in (
            ("GUARD_64K_SH64", 8, 64, 64, 64, rm_sh64, 8192, 2048, 4, 8, 3),
            ("GUARD_128K_SH64", 8, 64, 128, 64, rm_sh64, 8192, 2048, 4, 8, 3),
            ("GUARD_128K_BF64", 8, 64, 128, 64, rm_bf64, 8192, 2048, 4, 8, 3),
            ("GUARD_256K_BF64_STAYS_C8S4", 8, 64, 256, 64, rm_bf64, 8192, 2048, 2, 16, 4),
            ("GUARD_EXPLICIT_SHC8192", 8, 64, 256, 64, f"{rm_sh64},shc8192", 8192, 2048, 2, 16, 4),
            ("GUARD_EXPLICIT_SHC4096", 8, 64, 256, 64, f"{rm_sh64},shc4096", 4096, 2048, 1, 0, 4),
            ("GUARD_EXPLICIT_S5", 8, 64, 256, 64, f"{rm_sh64},s5", 8192, 2048, 4, 8, 5),
            ("GUARD_EXPLICIT_S3", 8, 64, 256, 64, f"{rm_sh64},s3", 8192, 2048, 4, 8, 3),
            ("GUARD_EXPLICIT_PRIVG4", 8, 64, 256, 64, f"{rm_sh64},privg4", 8192, 2048, 4, 8, 3),
            ("GUARD_EXPLICIT_NOPRIVGRP", 8, 64, 256, 64, f"{rm_sh64},noprivgrp", 8192, 2048, 1, 0, 3),
            ("GUARD_B128_SH64", 8, 128, 256, 64, rm_sh64, 4096, 2048, 2, 16, 4),
            ("GUARD_TP16_B64_SH64", 16, 64, 512, 64, f"tp16,{rm_sh64}", 4096, 0, 2, 32, 4),
        ):
            cfg_g, _ = _aot_case(tp, b_a, pps_a, sh_g_a, rm_f, compile_aot=False)
            self.assertEqual(
                (cfg_g.chunk_sz, cfg_g.sh_sub_chunk, cfg_g.priv_group_size, cfg_g.priv_blk_pages, cfg_g.num_slots),
                (exp_c, exp_sub, exp_pg, exp_pbp, exp_s),
                lbl,
            )
            print(
                f"W155_GUARD {lbl}: c={cfg_g.chunk_sz} sub={cfg_g.sh_sub_chunk} s={cfg_g.num_slots} "
                f"pg={cfg_g.priv_group_size} pbp={cfg_g.priv_blk_pages}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
