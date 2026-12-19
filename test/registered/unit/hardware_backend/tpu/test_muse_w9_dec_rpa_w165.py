"""Unit & TPU7x K=62 AOT tests for dec-rpa-w165 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals) + default-ON flag check.
2. Eager race-checked NaN Interpret strict 0-ULP parity for TP=8 D2 shfp8 shared32 M=512
   (_ENABLE_W165_D2_SH32_M512=True vs False) across all 3 batch-tiered schedules:
   - M5 (B in {256, 512}: SM0||QK1 + PV0||SM1, lazy cl/ca, early stores) on partial group + tail.
   - M4 (B in {64, 384}: sequential 2x unroll, lazy cl/ca) on aligned, unaligned (>sub_w) tail,
     tail-only (<8192), and zero-shared (n_blocks=0) cases.
   - M6 (B == 128: rolled lax.fori_loop(0, 2), -7.0KB IMEM) on partial group + tail.
3. TPU7x K=62 AOT contracts + strict +0.0KB byte-identical isolation guards:
   - All 5 TP=8 D2 SH32 batch tiers (B=64/128/256/384/512) across W4A16 & W4A8 + 256K context.
   - Strict +0.0KB IMEM isolation for RG, SH64, BF32, TP=16 BD4 SH32, and B=32.
"""
from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stderr, redirect_stdout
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
_RPAD_FILE = _REPO / "sglang_tpu/attention/pallas/rpa_v3_decode_fast.py"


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


def _set_w165_env(*, tp: int = 8, lhs_fp8: str = "0") -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "0" if tp == 8 else "1"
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


def _build_sh32_d2_fixture(
    rng: np.random.Generator,
    *,
    b_toks: int,
    n_act: int,
    pps: int,
    shared_pgs: int,
):
    priv_pgs = pps - shared_pgs
    assert priv_pgs >= 2
    priv_pool_sz = shared_pgs + n_act * priv_pgs + 16
    max_priv = priv_pgs * 512 - 1
    priv_toks = [
        min(max_priv, 2 * 512 - 73),
        min(max_priv, 513),
        min(max_priv, 512),
        min(max_priv, 129),
        1,
        0 if shared_pgs > 0 else 17,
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
    priv_perm = rng.permutation(np.arange(shared_pgs, priv_pool_sz - 8, dtype=np.int32))
    for s_i in range(n_act):
        if shared_pgs > 0:
            pg_mat[s_i, :shared_pgs] = ro_base
        pg_mat[s_i, shared_pgs:] = priv_perm[s_i * priv_pgs : (s_i + 1) * priv_pgs]

    kvc_u8 = rng.integers(0x30, 0x3D, size=(priv_pool_sz, 256, 1, 4, 128), dtype=np.uint8)
    for s_i in range(n_act):
        hi_p = max(int(kvl[s_i]) - 1, 0) // 512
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
    cq = jnp.arange(b_toks + 1, dtype=jnp.int32)
    ckv = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps * 512)
    dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    sh_pgs = jnp.asarray([shared_pgs] * (b_toks // 32), dtype=jnp.int32)
    return q, km, gt, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt, sh_pgs


class TestMuseW9DecRpaW165(unittest.TestCase):
    def test_w165_ast_symtable_and_flag_default(self):
        """Pure-fs AST compile, recursive symtable (0 unbound globals), and default-ON flag."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        self.assertIs(rpa_mod._ENABLE_W165_D2_SH32_M512, True)
        for p in (_RPAD_FILE, pathlib.Path(__file__)):
            src = p.read_text()
            tree = ast.parse(src, filename=str(p))
            compile(tree, str(p), "exec")
            top = symtable.symtable(src, str(p), "exec")
            top_names = set(dir(builtins)) | {s.get_name() for s in top.get_symbols()}
            unbound = []

            def _walk(tbl):
                for s in tbl.get_symbols():
                    if s.is_global() and s.is_referenced() and s.get_name() not in top_names:
                        unbound.append((tbl.get_name(), s.get_name()))
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)
            self.assertEqual(unbound, [], f"Unbound globals in {p}: {unbound}")
        print("W165_AST_SYMTABLE_OK", flush=True)

    def test_w165_interpret_race_and_0ulp_parity(self):
        """Eager race-checked NaN Interpret strict 0-ULP across M5, M4, M6 + tail/partial edges."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(2026165)
        rm_sh32 = "w8,c8192,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        cases = (
            # M4 (B=64): exact 2x8192, unaligned (>4096) tail + partial group n_act%32=23,
            # tail-only (<8192), and zero-shared (n_blocks=0).
            ("B64_M4_ALIGNED_16K", 64, 64, 34, 32),
            ("B64_M4_PARTIAL_TAIL_22K", 64, 55, 46, 44),
            ("B64_M4_TAIL_ONLY_5K", 64, 64, 14, 10),
            ("B64_M4_ZERO_SHARED", 64, 55, 4, 0),
            # M6 (B=128): rolled lax.fori_loop(0, 2) + partial last group + tail.
            ("B128_M6_PARTIAL_TAIL_18K", 128, 119, 38, 36),
            # M5 (B=256): SM0||QK1 + PV0||SM1 + lazy cl/ca + partial last group + tail (>4096).
            ("B256_M5_PARTIAL_TAIL_22K", 256, 247, 46, 44),
        )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl, b_toks, n_act, pps, sh_pgs in cases:
                cfg_chk = rpa_mod.parse_decode_fast_config(
                    rm_sh32,
                    kv_pack_dense2=True,
                    kv_pack_bd4=False,
                    page_size=512,
                    pages_per_seq=pps,
                    b_tokens=b_toks,
                    shared_group=32,
                    sliding_window=None,
                    decode_query_size=1,
                )
                self.assertEqual(
                    (cfg_chk.chunk_sz, cfg_chk.sh_sub_chunk, cfg_chk.shared_group_size, cfg_chk.shared_fp8_qkpv),
                    (8192, 4096, 32, True),
                    (lbl, cfg_chk),
                )
                q, km, gt, kvc, kvl, pg_f, cq, ckv, dt, sh_arr = _build_sh32_d2_fixture(
                    rng, b_toks=b_toks, n_act=n_act, pps=pps, shared_pgs=sh_pgs
                )

                def _run(enabled: bool):
                    with mock.patch.object(rpa_mod, "_ENABLE_W165_D2_SH32_M512", enabled):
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
                            mode_str=rm_sh32,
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
                        return np.asarray(o), np.asarray(jax.lax.bitcast_convert_type(kvc_out, jnp.uint8))

                o_off, kv_off = _run(False)
                o_on, kv_on = _run(True)
                self.assertTrue(np.all(np.isfinite(o_on[:n_act].astype(np.float32))), lbl)
                self.assertTrue(
                    np.array_equal(o_off[:n_act].view(np.uint16), o_on[:n_act].view(np.uint16)),
                    lbl,
                )
                self.assertTrue(np.array_equal(kv_off, kv_on), lbl)
                print(f"W165_INTERP_{lbl}_0ULP_OK", flush=True)
                gc.collect()

    def test_w165_tpu7x_k62_aot_contracts_and_isolation(self):
        """TPU7x K=62 AOT contracts (all 5 batch tiers W4A16 & W4A8 + 256K) & +0.0KB isolation."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        topo8 = topologies.get_topology_desc(topology_name="tpu7x:2x2", platform="tpu")
        mesh8 = Mesh(np.array(topo8.devices), ("model",))
        topo16 = topologies.get_topology_desc(topology_name="tpu7x:2x4", platform="tpu")
        mesh16 = Mesh(np.array(topo16.devices), ("model",))

        k_tot, k_qkv = 62, 61
        pool_pg, n_rep = 2048, 4

        def _compile_kn(
            *,
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            lhs_fp8: str = "0",
            w165_en: bool = True,
        ) -> float:
            mesh = mesh8 if tp == 8 else mesh16
            sh = NamedSharding(mesh, P())
            e_loc = 32 if tp == 8 else 16
            phys = 256 if tp == 8 else 128
            o_in = 1024 if tp == 8 else 512
            qkv_c = 1280 if tp == 8 else 640
            gate_c = 1024 if tp == 8 else 512
            pre_cols = 2048
            v_cols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols,
                            post_cols=4096,
                            qkv_cols=qkv_c,
                            gate_cols=gate_c,
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            r_pair = b_a // (4 if tp == 8 else 8)
            wo_sh = (
                (k_tot, 8192, 4096)
                if (b_a >= 256 and r_pair >= 16)
                else (k_tot, o_in, 8192)
            )
            dist_f_len = 3 + ((b_a // sh_g) if sh_g > 0 else 0)
            rm_s = (
                "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if tp == 8
                else "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
            sh_a = tuple(
                jax.ShapeDtypeStruct(sp, dt, sharding=sh)
                for sp, dt in (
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
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=(tp == 8), kv_pack_bd4=(tp == 16),
                    replica_cost_mode=("weighted" if tp == 8 else "tiles"),
                    ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(rpa_mod, "_ENABLE_W165_D2_SH32_M512", w165_en),
            ):
                _set_w165_env(tp=tp, lhs_fp8=lhs_fp8)
                with jax.set_mesh(mesh):
                    comp = jax.jit(
                        jax.shard_map(
                            _call,
                            mesh=mesh,
                            in_specs=(P(),) * len(sh_a),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    ).lower(*sh_a).compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
            jax.clear_caches()
            gc.collect()
            return im_kb

        rm32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_8 = rm32_8.replace("shared32", "shared64")
        rmrg_8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rmbf32_8 = "w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_16 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. All 5 TP=8 D2 SH32 batch tiers across W4A16 & W4A8 + 256K (0 VMEM OOM + IMEM caps)
        for lbl, b_a, pps_a, fp8_s, cap_kb in (
            ("TP8_B512_128K_SH32_W2_M5",   512, 257, "0", 5700.0),
            ("TP8_B512_256K_SH32_W2_M5",   512, 513, "0", 5700.0),
            ("TP8_B512_128K_SH32_W4A8_M5", 512, 257, "1", 6400.0),
            ("TP8_B384_128K_SH32_W2_M4",   384, 257, "0", 5200.0),
            ("TP8_B384_128K_SH32_W4A8_M4", 384, 257, "1", 5150.0),
            ("TP8_B256_128K_SH32_W2_M5",   256, 257, "0", 5450.0),
            ("TP8_B256_128K_SH32_W4A8_M5", 256, 257, "1", 5200.0),
            ("TP8_B128_128K_SH32_W2_M6",   128, 257, "0", 5050.0),
            ("TP8_B128_128K_SH32_W4A8_M6", 128, 257, "1", 5200.0),
            ("TP8_B64_64K_SH32_W2_M4",      64, 129, "0", 4850.0),
            ("TP8_B64_64K_SH32_W4A8_M4",    64, 129, "1", 5100.0),
        ):
            im_kb = _compile_kn(tp=8, b_a=b_a, pps_a=pps_a, sh_g=32, rm_f=rm32_8, lhs_fp8=fp8_s, w165_en=True)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb))
            print(f"W165_AOT_{lbl}: imem={im_kb:.1f}KB", flush=True)

        # 2. Strict +0.0KB IMEM byte-identical isolation guards (w165_en=True == False)
        for lbl, tp, b_a, pps_a, sh_g, rm_f in (
            ("ISO_TP8_B512_128K_RG",         8, 512, 257,  0, rmrg_8),
            ("ISO_TP8_B512_128K_SH64",       8, 512, 257, 64, rm64_8),
            ("ISO_TP8_B512_128K_BF32",       8, 512, 257, 32, rmbf32_8),
            ("ISO_TP16_B512_128K_SH32_BD4", 16, 512, 257, 32, rm32_16),
            ("ISO_TP8_B32_64K_SH32",         8,  32, 129, 32, rm32_8),
        ):
            im_off = _compile_kn(tp=tp, b_a=b_a, pps_a=pps_a, sh_g=sh_g, rm_f=rm_f, w165_en=False)
            im_on = _compile_kn(tp=tp, b_a=b_a, pps_a=pps_a, sh_g=sh_g, rm_f=rm_f, w165_en=True)
            self.assertEqual(im_on, im_off, f"{lbl}: {im_off:.1f}KB -> {im_on:.1f}KB")
            print(f"W165_ISO_{lbl}: imem={im_on:.1f}KB (+0.0KB)", flush=True)


if __name__ == "__main__":
    unittest.main()
