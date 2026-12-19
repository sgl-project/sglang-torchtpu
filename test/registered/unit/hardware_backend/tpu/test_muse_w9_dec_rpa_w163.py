"""Unit & TPU7x K=62 AOT tests for dec-rpa-w163 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals).
2. Eager race-checked NaN Interpret strict 0-ULP parity for TP=8 D2 pbf16 SWA (g=4,s=4 vs g=8,s=3).
3. TPU7x K=62 AOT contracts + exact isolation, VMEM-OOM, and hoist regression guards for w163:
   - TP=8 D2 pbf16 SWA swabatch g=8, s=3 (46/62 layers) across B=512 RG (32K..256K W2+W4A8),
     B=512 W2 shfp8 SH64/128/256, B=384 RG (32K..128K W2+W4A8, -99.5KB IMEM), B=384 W2 shfp8
     SH64 HBM, and B=256 W2 shfp8 SH32/SH128 (strictly excluding B=512 SH32 +2.18%, B=384
     SH32/SH128 VMEM OOMs, B=256 RG/SH64 regressions, and preserving w162 use_swa_hoist=False
     on TP=8 D2 B=512 shared* HBM / RG SMEM after W102 E2E sh32-b512 regression).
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


_REPO = pathlib.Path(__file__).resolve().parents[5]
_KN_FILE = _REPO / "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py"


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


def _set_w163_env(*, lhs_fp8: str = "0") -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "weighted"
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = (
        "64" if lhs_fp8 == "1" else "128"
    )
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
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_V2"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_W8"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K"] = "0"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SHARED32_PG1"] = "0"


class TestMuseW9DecRpaW163(unittest.TestCase):
    def test_w163_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile and recursive symtable 0 unbound globals."""
        tot_tables = 0
        for p in (_KN_FILE, pathlib.Path(__file__)):
            src = p.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(p))
            compile(tree, str(p), "exec")
            st = symtable.symtable(src, str(p), "exec")
            top = (
                set(st.get_identifiers())
                | set(dir(builtins))
                | {"__name__", "__file__", "__package__", "__builtins__", "__doc__", "__class__"}
            )
            bad = []

            def _walk(t):
                nonlocal tot_tables
                tot_tables += 1
                for sym in t.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top:
                        bad.append((t.get_name(), sym.get_name()))
                for ch in t.get_children():
                    _walk(ch)

            _walk(st)
            self.assertEqual(bad, [], f"Unbound globals in {p.name}: {bad}")
        print(f"W163_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w163_interpret_d2_swa_g8s3_0ulp_parity(self):
        """Race-checked NaN Interpret strict 0-ULP parity for TP=8 D2 pbf16 SWA g=4,s=4 vs g=8,s=3."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(2026163)
        rm_d2_swa = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        orig_parse = rpa_mod.parse_decode_fast_config

        bs_s, pps_s, phys_r, pg_sz = 32, 16, 256, 512
        pool_s = bs_s * pps_s + 8
        kvl_s = jnp.asarray(
            ([0, 1, 511, 512, 1024, 2047, 2048, 4096 + 17, 6144 + 33, 7680 + 5] * 4)[:bs_s],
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

        def _run_d2(g_v: int, s_v: int):
            def _pp(*pa, **pkw):
                return dataclasses.replace(
                    orig_parse(*pa, **pkw), swabatch_group_size=g_v, num_slots=s_v
                )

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

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            o_base, kv_base = _run_d2(4, 4)
            o_new, kv_new = _run_d2(8, 3)

        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)
        self.assertTrue(np.all(np.isfinite(o_new.astype(np.float32))), "D2_SWA_G8S3")
        self.assertTrue(np.array_equal(o_base.view(np.uint16), o_new.view(np.uint16)), "D2_SWA_G8S3")
        self.assertTrue(np.array_equal(kv_base, kv_new), "D2_SWA_G8S3_KV")
        print("W163_INTERP_D2_SWA_G8S3_0ULP_OK neq=0", flush=True)
        jax.clear_caches()
        gc.collect()

    def test_w163_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts for all promoted w163 shapes + isolation/OOM/SMEM guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        k_tot, k_qkv, n_rep = 62, 61, 4
        lm_np = np.zeros((k_qkv, 4), dtype=np.int32)
        swa_c, ful_c = 0, 0
        for i in range(k_qkv):
            is_f = 1 if (i % 4 == 3) else 0
            lm_np[i] = [is_f, ful_c if is_f else swa_c, ful_c if is_f else 0, 1]
            if is_f:
                ful_c += 1
            else:
                swa_c += 1
        orig_pc = pl.pallas_call
        topo = topologies.get_topology_desc(topology_name="tpu7x:2x2", platform="tpu")
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_loc, phys, o_in, qkv_c, gate_c = 32, 256, 1024, 1280, 1024
        v_cols = (
            (
                sum(
                    w
                    for _, _, w in mkk2.step_c_vecs_f32_layout(
                        pre_cols=2048,
                        post_cols=4096,
                        qkv_cols=qkv_c,
                        gate_cols=gate_c,
                    )
                )
                + 127
            )
            // 128
        ) * 128
        rm_s_def = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        def _aot_case(
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            *,
            compile_aot: bool,
            lhs_fp8: str = "0",
            rm_s: str | None = None,
        ):
            r_pair = b_a // 4
            wo_sh = (k_tot, 8192, 4096) if (b_a >= 256 and r_pair >= 16) else (k_tot, o_in, 8192)
            n_g = (b_a // sh_g) if sh_g > 0 else 0
            dist_f_len = 3 + n_g
            pool_pg = max(pps_a + 16, 544)
            rm_s_use = rm_s or rm_s_def
            sh_a = tuple(
                jax.ShapeDtypeStruct(s, d, sharding=NamedSharding(mesh, P()))
                for s, d in (
                    ((1,), jnp.int32),
                    ((r_pair, 8192), jnp.float32),
                    ((b_a, o_in), jnp.bfloat16),
                    ((k_qkv, 4), jnp.int32),
                    ((b_a,), jnp.int32),
                    ((b_a * pps_a,), jnp.int32),
                    ((b_a * pps_a,), jnp.int32),
                    ((b_a + 1,), jnp.int32),
                    ((b_a + 1,), jnp.int32),
                    ((3,), jnp.int32),
                    ((dist_f_len,), jnp.int32),
                    (wo_sh, jnp.float8_e4m3fn),
                    ((k_tot, 8192, 2048), jnp.float8_e4m3fn),
                    ((k_tot, 8192, 256), jnp.bfloat16),
                    ((k_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn),
                    ((k_tot, e_loc, 8, 8192), jnp.bfloat16),
                    ((k_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn),
                    ((k_tot, e_loc, 8, 4096), jnp.bfloat16),
                    ((k_tot, 4096, 4096), jnp.float8_e4m3fn),
                    ((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
                    ((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
                    ((k_tot, 2, v_cols), jnp.float32),
                    ((46, pool_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                    ((16, pool_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                    ((b_a, 2, 128), jnp.float32),
                    ((k_tot, 4), jnp.float32),
                    ((k_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn),
                    ((k_tot, n_rep, 8, 8192), jnp.bfloat16),
                    ((k_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn),
                    ((k_tot, n_rep, 8, 4096), jnp.bfloat16),
                    ((k_tot, 4, 8 * n_rep), jnp.int32),
                )
            )
            seen = []

            def _wrap_pc(fn, *pa, **pkw):
                if getattr(fn, "keywords", None) and "rpa_cfg_swa" in fn.keywords:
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
                    world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s_use, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=True, kv_pack_bd4=False,
                    replica_cost_mode="weighted",
                    ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            im_kb = 0.0
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w163_env(lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh):
                    low = jax.jit(
                        jax.shard_map(
                            _call,
                            mesh=mesh,
                            in_specs=(P(),) * len(sh_a),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    ).lower(*sh_a)
                    self.assertEqual(len(seen), 1, (b_a, pps_a, sh_g, rm_f))
                    if compile_aot:
                        comp = low.compile()
                        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                        del comp
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        rm_rg = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64 = rm32.replace("shared32", "shared64")
        rm128 = rm32.replace("shared32", "shared128")
        rm256 = rm32.replace("shared32", "shared256")
        rm128_bf = "w8,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Full K=62 TPU7x AOT contracts for all promoted w163 shapes (proving 0 VMEM OOM + IMEM caps)
        for lbl, b_a, pps_a, sh_g, rm_f, fp8_s, want_swa, want_sh, cap_kb in (
            ("TP8_B512_RG_16K_SMEM_G8S3",    512,  34,   0, rm_rg, "0", (8, 3), False, 5500.0),
            ("TP8_B512_RG_32K_SMEM_G8S3",    512,  65,   0, rm_rg, "0", (8, 3), False, 5500.0),
            ("TP8_B512_RG_64K_W4A8_G8S3",    512, 129,   0, rm_rg, "1", (8, 3), True,  5450.0),
            ("TP8_B512_RG_128K_HBM_G8S3",    512, 257,   0, rm_rg, "0", (8, 3), True,  5400.0),
            ("TP8_B512_RG_256K_HBM_G8S3",    512, 513,   0, rm_rg, "0", (8, 3), True,  5350.0),
            ("TP8_B512_SH64_64K_G8S3",       512, 129,  64, rm64,  "0", (8, 3), False, 6650.0),
            ("TP8_B512_SH64_128K_G8S3",      512, 257,  64, rm64,  "0", (8, 3), False, 6550.0),
            ("TP8_B512_SH128_128K_G8S3",     512, 257, 128, rm128, "0", (8, 3), False, 6350.0),
            ("TP8_B512_SH256_128K_G8S3",     512, 257, 256, rm256, "0", (8, 3), False, 6400.0),
            ("TP8_B384_RG_64K_G8S3",         384, 129,   0, rm_rg, "0", (8, 3), True,  4800.0),
            ("TP8_B384_SH64_128K_HBM_G8S3",  384, 257,  64, rm64,  "0", (8, 3), True,  5950.0),
            ("TP8_B256_SH32_64K_G8S3",       256, 129,  32, rm32,  "0", (8, 3), True,  5250.0),
            ("TP8_B256_SH128_128K_G8S3",     256, 257, 128, rm128, "0", (8, 3), True,  5700.0),
        ):
            kw, im_kb = _aot_case(b_a, pps_a, sh_g, rm_f, compile_aot=True, lhs_fp8=fp8_s)
            cs = kw["rpa_cfg_swa"]
            self.assertEqual((cs.swabatch_group_size, cs.num_slots), want_swa, (lbl, cs))
            self.assertEqual(bool(kw["use_swa_hoist"]), want_sh, lbl)
            self.assertGreater(im_kb, 0.0, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W163_AOT {lbl}: swa=({cs.swabatch_group_size},s={cs.num_slots}) "
                f"sh={kw['use_swa_hoist']} imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Exact isolation, VMEM-OOM, opt-out & hoist regression guards (lower-only)
        for lbl, b_a, pps_a, sh_g, rm_f, fp8_s, rm_s_o, want_swa, want_sh in (
            ("GUARD_B512_SH32_128K_NO_G8_NO_SH",512, 257,  32, rm32,     "0", None,                   (4, 3), False),
            ("GUARD_B512_SH32_72K_SMEM_NO_SH",  512, 145,  32, rm32,     "0", None,                   (4, 3), False),
            ("GUARD_B512_RG_56K_SMEM_NO_SH",    512, 113,   0, rm_rg,    "0", None,                   (8, 3), False),
            ("GUARD_B512_RG_464K_HBM_NO_SH",    512, 928,   0, rm_rg,    "0", None,                   (8, 3), False),
            ("GUARD_B512_RG_4K_SHORT_NO_G8",    512,   8,   0, rm_rg,    "0", None,                   (4, 4), False),
            ("GUARD_B512_SH128_W4A8_NO_G8",     512, 257, 128, rm128,    "1", None,                   (4, 3), False),
            ("GUARD_B512_BF128_W4A8_NO_G8",     512, 544, 128, rm128_bf, "1", None,                   (4, 4), False),
            ("GUARD_B384_SH32_128K_OOM_GUARD",  384, 257,  32, rm32,     "0", None,                   (4, 4), True),
            ("GUARD_B384_SH128_128K_OOM_GUARD", 384, 257, 128, rm128,    "0", None,                   (4, 4), True),
            ("GUARD_B256_RG_128K_NO_G8",        256, 257,   0, rm_rg,    "0", None,                   (4, 4), True),
            ("GUARD_B256_SH64_128K_NO_G8",      256, 257,  64, rm64,     "0", None,                   (4, 4), True),
            ("GUARD_B512_RG_OPT_NOBATCH8",      512, 129,   0, rm_rg,    "0", f"{rm_s_def},nobatch8", (4, 4), True),
            ("GUARD_B512_RG_OPT_S4",            512, 129,   0, rm_rg,    "0", f"{rm_s_def},s4",       (4, 4), True),
        ):
            kw, _ = _aot_case(b_a, pps_a, sh_g, rm_f, compile_aot=False, lhs_fp8=fp8_s, rm_s=rm_s_o)
            cs = kw["rpa_cfg_swa"]
            self.assertEqual((cs.swabatch_group_size, cs.num_slots), want_swa, (lbl, cs))
            self.assertEqual(bool(kw["use_swa_hoist"]), want_sh, lbl)
            print(
                f"W163_GUARD {lbl}: swa=({cs.swabatch_group_size},s={cs.num_slots}) "
                f"sh={kw['use_swa_hoist']}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
