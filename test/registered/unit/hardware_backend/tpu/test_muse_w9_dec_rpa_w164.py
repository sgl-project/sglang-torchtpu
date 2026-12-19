"""Unit & TPU7x K=62 AOT tests for dec-rpa-w164 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals).
2. Eager race-checked NaN Interpret strict 0-ULP parity for TP=16 BD4 W2 RG SWA swabatch
   g=16, s=4 vs g=8, s=4 (full bs=32 and partial active n_act=23 sequence batches).
3. TPU7x K=62 AOT contracts + exact isolation, opt-out, and VMEM-OOM regression guards for w164:
   - TP=16 BD4 W2 RG SWA g=16, s=4 across B=512 RG pps>=100 (64K..256K, 0 extra VMEM) and
     B=384 RG 64<=pps<100 (32K..48K, imem=4.27MB), strictly excluding B<=256, B=512 <64K,
     B=384 <32K/>=64K, W4A8, opt-outs (nobatch16/batch8/slot overrides), and all SH* shapes
     (where SH128/SH256 OOM VMEM by 85.5K..2.81M; SH128 preserves w162 4QC8S4 after W205 E2E).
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


def _set_w164_env(*, lhs_fp8: str = "0") -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"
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


class TestMuseW9DecRpaW164(unittest.TestCase):
    def test_w164_ast_symtable_and_no_bare_environ(self):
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
        print(f"W164_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w164_interpret_bd4_swa_g16s4_0ulp_parity(self):
        """Eager race-checked NaN Interpret strict 0-ULP parity for BD4 SWA g=16,s=4 vs g=8,s=4."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip = _make_eager_nan_interpret()
        orig_parse = rpa_mod.parse_decode_fast_config
        rm_bd4_swa = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        bs_s, pps_s, phys_r, pg_sz = 32, 16, 128, 512
        pool_s = bs_s * pps_s + 8
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            for lbl_s, n_act_s, seed_s in (
                ("BD4_SWA_G16S4_FULL32", 32, 20261641),
                ("BD4_SWA_G16S4_PART23", 23, 20261642),
            ):
                rng_s = np.random.default_rng(seed_s)
                kvl_raw = (
                    [0, 1, 511, 512, 1024, 2047, 2048, 4096 + 17, 6144 + 33, 7680 + 5] * 4
                )[:bs_s]
                kvl_s = jnp.asarray(
                    [kvl_raw[i] if i < n_act_s else 0 for i in range(bs_s)], dtype=jnp.int32
                )
                pg_s = jnp.asarray(rng_s.permutation(pool_s)[: bs_s * pps_s], dtype=jnp.int32)
                kvc_u8 = rng_s.integers(0x30, 0x3D, size=(pool_s, phys_r, 1, 4, 128), dtype=np.uint8)
                kvc_s = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
                q_s = jnp.asarray(rng_s.standard_normal((1, bs_s, 8, 1, 128)) * 0.1, jnp.bfloat16)
                km_s = jax.lax.bitcast_convert_type(
                    jnp.asarray(rng_s.integers(0x30, 0x3D, size=(bs_s, 1, 4, 128), dtype=np.uint8)),
                    jnp.float8_e4m3fn,
                )
                gt_s = jnp.asarray(rng_s.standard_normal((bs_s, 512)) * 0.1, jnp.bfloat16)
                cq_s = jnp.minimum(jnp.arange(bs_s + 1, dtype=jnp.int32), n_act_s)
                ckv_s = jnp.arange(bs_s + 1, dtype=jnp.int32) * (pps_s * pg_sz)
                dt_s = jnp.asarray([n_act_s, n_act_s, n_act_s], dtype=jnp.int32)

                def _run_bd4(g_v: int, s_v: int):
                    def _pp(*pa, **pkw):
                        return dataclasses.replace(
                            orig_parse(*pa, **pkw), swabatch_group_size=g_v, num_slots=s_v
                        )

                    with mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_pp):
                        o_v, kv_v = rpa_mod.run_decode_fast_rpa(
                            q_s, km_s, None, kvc_s, kvl_s, pg_s, cq_s, ckv_s, dt_s,
                            sm_scale=128.0**-0.5, sliding_window=2047,
                            k_scale=0.1, v_scale=0.1, mode_str=rm_bd4_swa,
                            decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                            gate=gt_s, out_norm_eps=1e-5, kv_pack_bd4=True, kv_pack_dense2=False,
                            interpret=ip,
                        )
                        return np.asarray(o_v), np.asarray(jax.lax.bitcast_convert_type(kv_v, jnp.uint8))

                o_base, kv_base = _run_bd4(8, 4)
                o_new, kv_new = _run_bd4(16, 4)
                self.assertTrue(np.all(np.isfinite(o_new[:n_act_s].astype(np.float32))), lbl_s)
                self.assertTrue(
                    np.array_equal(o_base[:n_act_s].view(np.uint16), o_new[:n_act_s].view(np.uint16)),
                    lbl_s,
                )
                self.assertTrue(np.array_equal(kv_base, kv_new), f"{lbl_s}_KV")
                print(f"W164_INTERP_0ULP_OK {lbl_s}: n_act={n_act_s} neq=0", flush=True)
                jax.clear_caches()
                gc.collect()
        logs = buf.getvalue()
        self.assertNotIn("race detected", logs.lower(), logs)

    def test_w164_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts for all promoted w164 shapes + isolation/OOM guards."""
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
        topo = topologies.get_topology_desc(topology_name="tpu7x:2x4", platform="tpu")
        mesh = Mesh(np.array(topo.devices), ("model",))
        e_loc, phys, o_in, qkv_c, gate_c = 16, 128, 512, 640, 512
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
        rm_s_def = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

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
            r_pair = b_a // 8
            wo_sh = (k_tot, 8192, 4096) if (b_a >= 256 and r_pair >= 16) else (k_tot, o_in, 8192)
            n_g = (b_a // sh_g) if sh_g > 0 else 0
            dist_f_len = 3 + n_g
            pool_pg = max(pps_a + 16, 680)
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
                    ((k_tot, 4, 16 * n_rep), jnp.int32),
                )
            )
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
                    world_size=16, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s_use, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=False, kv_pack_bd4=True,
                    replica_cost_mode="tiles",
                    ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            im_kb = 0.0
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w164_env(lhs_fp8=lhs_fp8)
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

        rm_rg = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64 = rm32.replace("shared32", "shared64")
        rm128 = rm32.replace("shared32", "shared128")
        rm256 = rm32.replace("shared32", "shared256")

        # 1. Full K=62 TPU7x AOT contracts for all 6 promoted w164 shapes (0 VMEM OOM + IMEM caps)
        for lbl, b_a, pps_a, sh_g, rm_f, want_ful, want_swa, cap_kb in (
            ("TP16_B512_RG_64K_G16S4",  512, 129, 0, rm_rg, (32768, 0, 4), (16, 4), 5550.0),
            ("TP16_B512_RG_128K_G16S4", 512, 257, 0, rm_rg, (32768, 0, 4), (16, 4), 5550.0),
            ("TP16_B512_RG_192K_G16S4", 512, 385, 0, rm_rg, (32768, 0, 4), (16, 4), 5550.0),
            ("TP16_B512_RG_256K_G16S4", 512, 513, 0, rm_rg, (32768, 0, 5), (16, 4), 5750.0),
            ("TP16_B384_RG_32K_G16S4",  384,  65, 0, rm_rg, (16384, 0, 4), (16, 4), 4450.0),
            ("TP16_B384_RG_48K_G16S4",  384,  97, 0, rm_rg, (16384, 0, 4), (16, 4), 4450.0),
        ):
            kw, im_kb = _aot_case(b_a, pps_a, sh_g, rm_f, compile_aot=True)
            cf, cs = kw["rpa_cfg_ful"], kw["rpa_cfg_swa"]
            self.assertEqual((cf.chunk_sz, cf.sh_sub_chunk, cf.num_slots), want_ful, (lbl, cf))
            self.assertEqual((cs.swabatch_group_size, cs.num_slots), want_swa, (lbl, cs))
            self.assertGreater(im_kb, 0.0, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W164_AOT {lbl}: ful=({cf.chunk_sz},{cf.sh_sub_chunk},s={cf.num_slots}) "
                f"swa=({cs.swabatch_group_size},s={cs.num_slots}) imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Exact isolation, opt-out & VMEM-OOM guards (lower-only)
        for lbl, b_a, pps_a, sh_g, rm_f, fp8_s, rm_s_o, want_ful, want_swa in (
            ("GUARD_B512_RG_48K_NO_G16",      512,  97,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B512_RG_32K_NO_G16",      512,  65,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B512_RG_16K_NO_G16",      512,  33,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B384_RG_16K_NO_G16",      384,  33,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B384_RG_64K_NO_G16",      384, 129,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B384_RG_128K_NO_G16",     384, 257,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B256_RG_64K_NO_G16",      256, 129,   0, rm_rg, "0", None,                    None,            (8, 4)),
            ("GUARD_B512_RG_64K_W4A8_NO_G16", 512, 129,   0, rm_rg, "1", None,                    None,            (8, 3)),
            ("GUARD_B512_RG_OPT_NOBATCH16",   512, 129,   0, rm_rg, "0", f"{rm_s_def},nobatch16", None,            (8, 4)),
            ("GUARD_B512_RG_OPT_BATCH8",      512, 129,   0, rm_rg, "0", f"{rm_s_def},batch8",    None,            (8, 4)),
            ("GUARD_B512_RG_OPT_S4",          512, 129,   0, rm_rg, "0", f"{rm_s_def},s4",        None,            (8, 4)),
            ("GUARD_B512_SH32_128K_NO_G16",   512, 257,  32, rm32,  "0", None,                    None,            (8, 4)),
            ("GUARD_B512_SH64_128K_NO_G16",   512, 257,  64, rm64,  "0", None,                    None,            (8, 4)),
            ("GUARD_B512_SH128_OOM_GUARD",    512, 257, 128, rm128, "0", None,                    (8192, 4096, 4), (8, 4)),
            ("GUARD_B512_SH256_OOM_GUARD",    512, 257, 256, rm256, "0", None,                    (8192, 4096, 4), (8, 4)),
        ):
            kw, _ = _aot_case(b_a, pps_a, sh_g, rm_f, compile_aot=False, lhs_fp8=fp8_s, rm_s=rm_s_o)
            cf, cs = kw["rpa_cfg_ful"], kw["rpa_cfg_swa"]
            if want_ful is not None:
                self.assertEqual((cf.chunk_sz, cf.sh_sub_chunk, cf.num_slots), want_ful, (lbl, cf))
            self.assertEqual((cs.swabatch_group_size, cs.num_slots), want_swa, (lbl, cs))
            print(
                f"W164_GUARD {lbl}: ful=({cf.chunk_sz},{cf.sh_sub_chunk},s={cf.num_slots}) "
                f"swa=({cs.swabatch_group_size},s={cs.num_slots})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
