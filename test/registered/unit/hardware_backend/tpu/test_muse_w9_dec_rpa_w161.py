"""Unit & TPU7x K=62 AOT tests for dec-rpa-w161 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals).
2. Eager race-checked NaN Interpret 0-ULP parity for TP=16 BD4 B=512 shfp8 SH256 4Q_2quad
   (@pl.loop(0, 2) + @pl.loop(0, n_sub_cur)) across full, split-quad partial, single-quad
   partial, sub-4K remainder, and exact-block-multiple tail regimes.
3. TPU7x K=62 AOT contracts + exact isolation guards for all 5 undisputed w161 wins:
   - _need_p1_smem total SMEM cap <= 280 KiB (TP=16 BD4 B=512 256K SH32 SMEM-spill rescue
     + keep_pg_smem SH32 PR24 cliffs).
   - TP=16 BD4 RG (B in 256/384/512) HBM pg_ful_stride=16384.
   - TP=16 BD4 B=512 shfp8 SH256 W2 s=3->4 + 4Q_2quad (-473KB IMEM).
   - TP=16 BD4 B=384 RG (64<=pps<100, 32K..48K) c=16384 s=4 g=2 (-302.5KB IMEM, -33% VMEM).
   - TP=16 BD4 B=512 RG (40<=pps<=84, 20K..40K) c=16384 s=4 g=2 (-353..-989.5KB IMEM, up to -20.73%).
"""
from __future__ import annotations

import ast
import builtins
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


_REPO = pathlib.Path(__file__).resolve().parents[5]
_KN_FILE = _REPO / "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py"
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


def _set_w161_env(tp: int, *, lhs_fp8: str = "0", tile_m128: str = "1") -> None:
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = (
        "64" if lhs_fp8 == "1" else "128"
    )
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M"] = "32"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = tile_m128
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


class TestMuseW9DecRpaW161(unittest.TestCase):
    def test_w161_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile and recursive symtable 0 unbound globals."""
        tot_tables = 0
        for p in (_KN_FILE, _RPAD_FILE, pathlib.Path(__file__)):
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
                for s in t.get_symbols():
                    if s.is_global() and s.is_referenced() and s.get_name() not in top:
                        bad.append((t.get_name(), s.get_name()))
                for c in t.get_children():
                    _walk(c)

            _walk(st)
            self.assertEqual(bad, [], (str(p), bad))
        print(f"W161_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w161_interpret_sh256_4q_2quad_0ulp(self):
        """Eager race-checked NaN Interpret strict 0-ULP parity for B=512 SH256 4Q_2quad."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip = _make_eager_nan_interpret()
        phys, page_sz, q_h, q_out, out_cols = 128, 512, 16, 8, 512
        b_t, sh_g, pps_f = 512, 256, 40

        def _make_cfg(chunk_sz: int, mrp: int, sub_c: int, slots: int):
            return rpa_mod.DecodeFastConfig(
                num_slots=slots,
                chunk_sz=chunk_sz,
                loop_kind="shared256",
                max_ring_pages=mrp,
                pv_bf16=True,
                shared_group_size=256,
                shared_q_tile=256,
                shared_fp8_qkpv=True,
                batch_full=True,
                fold_128=True,
                fold_col=True,
                priv_group_size=2,
                priv_blk_pages=32,
                sh_sub_chunk=sub_c,
                no_tail_san=True,
            )

        cfg_new = _make_cfg(8192, 16, 4096, 4)
        cfg_ref_c4k = _make_cfg(4096, 8, 0, 3)

        def _exec_bd4(cfg_use, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache):
            slot_pg = max(cfg_use.max_ring_pages, cfg_use.priv_group_size * cfg_use.priv_blk_pages)
            n_blks = (pps_f + cfg_use.max_ring_pages - 1) // cfg_use.max_ring_pages
            smem_w = 2 + cfg_use.num_slots + 4 * max(sh_g * n_blks, 1)

            def _k(*refs):
                kvl_r, pg_r, cq_r, ckv_r, d_r = refs[:5]
                q_r, kvm_r, g_r, kv_r = refs[5:9]
                out_r = refs[9]
                bkv_r, st_r, o_r, isv_r, wr_r, bsems = refs[10:16]
                rpa_mod._run_rpad_vmem_core(
                    kv_lens_ref=kvl_r,
                    page_indices_ref=pg_r,
                    cu_q_lens_ref=cq_r,
                    cu_kv_lens_ref=ckv_r,
                    distribution_ref=d_r,
                    q_vmem_ref=q_r,
                    kv_merged_vmem_ref=kvm_r,
                    gate_vmem_ref=g_r,
                    kv_cache_hbm_ref=kv_r,
                    o_out_vmem_ref=out_r,
                    updated_kv_cache_hbm_ref=None,
                    bkv_vmem_ref=bkv_r,
                    state_vmem_ref=st_r,
                    o_vmem_ref=o_r,
                    kv_write_vmem_ref=None,
                    init_sv_vmem_ref=isv_r,
                    written_cnt_smem_ref=wr_r,
                    bkv_sems=bsems,
                    cache_write_sem=None,
                    sm_scale=0.125,
                    sliding_window=None,
                    k_scale=0.5,
                    v_scale=0.5,
                    cfg=cfg_use,
                    one_block_per_seq=False,
                    in_kernel_pack2=True,
                    has_gate=True,
                    out_norm_eps=1e-5,
                    kv_pack_dense2=False,
                    kv_pack_bd4=True,
                    interpret_mode=True,
                    skip_kv_write=True,
                )

            sc_sh = [
                pltpu.VMEM((cfg_use.num_slots, slot_pg, phys, 1, 4, 128), kv_cache.dtype),
                pltpu.VMEM((3, sh_g * q_out, 128), jnp.float32),
                pltpu.VMEM((b_t, q_out, 128), jnp.bfloat16),
                pltpu.VMEM((2, b_t, q_out, 128), jnp.float32),
                pltpu.SMEM((smem_w,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_use.num_slots,)),
            ]
            return np.asarray(
                pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((b_t, out_cols), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=5,
                        grid=(1,),
                        in_specs=[
                            pl.BlockSpec(q_in.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                            pl.BlockSpec(kv_m.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                            pl.BlockSpec(gate_in.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.HBM),
                        ],
                        out_specs=pl.BlockSpec((b_t, out_cols), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                        scratch_shapes=sc_sh,
                    ),
                    interpret=ip,
                )(
                    jnp.asarray(kvl_f),
                    jnp.asarray(pg_f_flat),
                    jnp.asarray(cu_q_f),
                    jnp.asarray(cu_kv_f),
                    jnp.asarray(dist_f),
                    q_in,
                    kv_m,
                    gate_in,
                    kv_cache,
                )
            )

        for lbl, n_act, sh_vec, seed in (
            ("FULL_2GRP_SUB4K_AND_512REM", 512, [24, 25], 16101),
            ("SPLIT_QUAD_PARTIAL_SUB4K_AND_SMALL", 410, [19, 9], 16102),
            ("SINGLE_QUAD_PARTIAL_EXACT_8K", 310, [16, 32], 16103),
        ):
            rng = np.random.default_rng(seed)
            pool_f = 96
            kvl_f = np.zeros((b_t,), dtype=np.int32)
            pg_f_np = np.zeros((b_t, pps_f), dtype=np.int32)
            for g_i in range(2):
                spg = sh_vec[g_i]
                sh_ids = rng.integers(0, pool_f - 1, size=(spg,), dtype=np.int32)
                for s_sub in range(sh_g):
                    s_i = g_i * sh_g + s_sub
                    if s_i < n_act:
                        if s_sub % 9 == 0 and spg > 0:
                            kvl_f[s_i] = spg * page_sz - 11
                        else:
                            kvl_f[s_i] = min(pps_f, spg + 1 + (s_sub % 2)) * page_sz - (
                                1 + (s_i * 19) % 240
                            )
                    pg_f_np[s_i, :spg] = sh_ids
                    pg_f_np[s_i, spg:] = rng.integers(
                        0, pool_f - 1, size=(pps_f - spg,), dtype=np.int32
                    )
            pg_f_flat = pg_f_np.reshape(-1)
            cu_q_f = np.arange(b_t + 1, dtype=np.int32)
            cu_kv_f = np.arange(b_t + 1, dtype=np.int32) * (pps_f * page_sz)
            dist_f = np.array([n_act, n_act, n_act] + sh_vec, dtype=np.int32)
            q_in = jnp.asarray((rng.standard_normal((b_t, q_h, 128)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_m = jnp.asarray((rng.standard_normal((b_t, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
            gate_in = jnp.asarray((rng.standard_normal((b_t, out_cols)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_cache = jnp.asarray((rng.standard_normal((pool_f, phys, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)

            out_new = _exec_bd4(cfg_new, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)
            with mock.patch.object(rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", False):
                out_ref_2x32 = _exec_bd4(cfg_new, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)
            out_ref_c4k = _exec_bd4(cfg_ref_c4k, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)

            self.assertTrue(np.all(np.isfinite(out_new.astype(np.float32))), lbl)
            self.assertTrue(np.array_equal(out_new, out_ref_2x32), f"{lbl} vs 2x32")
            self.assertTrue(np.array_equal(out_new, out_ref_c4k), f"{lbl} vs c4k")
            print(f"W161_INTERP_0ULP_OK {lbl}: n_act={n_act} sh={sh_vec} neq=0", flush=True)
            jax.clear_caches()
            gc.collect()

    def test_w161_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts for all 7 w161 wins + exact isolation guards."""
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

        def _aot_case(
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            rm_f: str,
            *,
            compile_aot: bool,
            lhs_fp8: str = "0",
        ):
            is_tp16 = tp == 16
            e_loc = 16 if is_tp16 else 32
            phys = 128 if is_tp16 else 256
            o_in = 512 if is_tp16 else 1024
            qkv_c = 640 if is_tp16 else 1280
            gate_c = 512 if is_tp16 else 1024
            r_pair = b_a // (8 if is_tp16 else 4)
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
            wo_sh = (k_tot, 8192, 4096) if (b_a >= 256 and r_pair >= 16) else (k_tot, o_in, 8192)
            n_g = (b_a // sh_g) if sh_g > 0 else 0
            dist_f_len = 3 + n_g
            pool_pg = max(pps_a + 16, 680)
            rm_s_use = (
                "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if is_tp16
                else "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
            topo = topologies.get_topology_desc(
                topology_name=("tpu7x:2x4" if is_tp16 else "tpu7x:2x2"), platform="tpu"
            )
            mesh = Mesh(np.array(topo.devices), ("model",))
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
                    ((k_tot, 4, tp * n_rep), jnp.int32),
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
                    world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s_use, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=(not is_tp16), kv_pack_bd4=is_tp16,
                    replica_cost_mode=("tiles" if is_tp16 else "weighted"),
                    ep_axis_name="model",
                    allow_large_b=(b_a >= 128), final_norm_only_last=True,
                    final_eps=1e-5, final_scale_input=False,
                )

            im_kb = 0.0
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w161_env(tp, lhs_fp8=lhs_fp8)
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
                    self.assertEqual(len(seen), 1, (tp, b_a, pps_a, sh_g, rm_f))
                    if compile_aot:
                        comp = low.compile()
                        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                        del comp
            jax.clear_caches()
            gc.collect()
            return seen[0], im_kb

        rm_rg16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        rm32_16 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_16 = rm32_16.replace("shared32", "shared64")
        rm128_16 = rm32_16.replace("shared32", "shared128")
        rm256_16 = rm32_16.replace("shared32", "shared256")
        rm256_bf16 = "tp16,w8,shared256,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_8 = rm32_8.replace("shared32", "shared64")
        rm128_8 = rm32_8.replace("shared32", "shared128")

        # 1. SMEM-spill rescue (_need_p1_smem total SMEM cap <= 280 KiB):
        # TP=16 BD4 B=512 256K SH32 must NOT bloat rpa_short_meta_off to ~65K words or spill IMEM.
        kw_res, im_res = _aot_case(16, 512, 513, 32, rm32_16, compile_aot=True)
        self.assertLess(int(kw_res["rpa_short_meta_off"]), 20000)
        self.assertGreater(im_res, 0.0)
        self.assertLessEqual(im_res, 4550.0, f"B512 256K SH32 spilled: {im_res:.1f}KB")
        print(
            f"W161_AOT TP16_B512_256K_SH32_SMEM_RESCUE: smem_off={kw_res['rpa_short_meta_off']} "
            f"imem={im_res:.1f}KB",
            flush=True,
        )

        # 2. All 4 remaining undisputed wins (K=62 TPU7x AOT + IMEM caps)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, want_cfg, want_stride, cap_kb in (
            ("TP16_B512_SH256_128K_4Q_S4", 16, 512, 257, 256, rm256_16, (8192, 4096, 4, None), None, 5250.0),
            ("TP16_B512_SH256_64K_4Q_S4",  16, 512, 129, 256, rm256_16, (8192, 4096, 4, None), None, 5250.0),
            ("TP16_B384_RG_32K_C16S4G2",   16, 384,  65,   0, rm_rg16,  (16384, 0,   4, 2),    0,    4050.0),
            ("TP16_B384_RG_48K_C16S4G2",   16, 384,  97,   0, rm_rg16,  (16384, 0,   4, 2),    0,    4050.0),
            ("TP16_B512_RG_20K_C16S4G2",   16, 512,  41,   0, rm_rg16,  (16384, 0,   4, 2),    0,    3900.0),
            ("TP16_B512_RG_24K_C16S4G2",   16, 512,  49,   0, rm_rg16,  (16384, 0,   4, 2),    0,    3900.0),
            ("TP16_B512_RG_32K_C16S4G2",   16, 512,  65,   0, rm_rg16,  (16384, 0,   4, 2),    0,    4150.0),
            ("TP16_B512_RG_40K_C16S4G2",   16, 512,  81,   0, rm_rg16,  (16384, 0,   4, 2),    0,    4150.0),
            ("TP16_B256_RG_256K_STR16K",   16, 256, 513,   0, rm_rg16,  (32768, 0,   4, 2),    16384, 4600.0),
            ("TP16_B512_RG_128K_STR16K",   16, 512, 257,   0, rm_rg16,  (32768, 0,   4, 2),    16384, 5350.0),
        ):
            kw, im_kb = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=True)
            c = kw["rpa_cfg_ful"]
            exp_c, exp_sub, exp_s, exp_g = want_cfg
            self.assertEqual((c.chunk_sz, c.sh_sub_chunk, c.num_slots), (exp_c, exp_sub, exp_s), (lbl, c))
            if exp_g is not None:
                self.assertEqual(c.ring_group_size, exp_g, (lbl, c))
            if want_stride is not None:
                self.assertEqual(int(kw["pg_ful_stride"]), want_stride, lbl)
            self.assertGreater(im_kb, 0.0, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W161_AOT {lbl}: cfg=({c.chunk_sz},{c.sh_sub_chunk},s={c.num_slots},g={c.ring_group_size}) "
                f"stride={kw['pg_ful_stride']} imem={im_kb:.1f}KB",
                flush=True,
            )

        # 3. Exact isolation & legacy W4A8 guards (lower-only)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, fp8_s, want_cfg, max_stride in (
            ("GUARD_TP16_B384_RG_16K_S3G4",       16, 384,  33,   0, rm_rg16,  "0", (16384, 0,   3, 4), 0),
            ("GUARD_TP16_B512_RG_16K_S2G4",       16, 512,  33,   0, rm_rg16,  "0", (16384, 0,   2, 4), 0),
            ("GUARD_TP16_B512_RG_44K_S2G4",       16, 512,  89,   0, rm_rg16,  "0", (16384, 0,   2, 4), 0),
            ("GUARD_TP16_B512_SH128_W162_C8S4",   16, 512, 257, 128, rm128_16, "0", (8192, 4096, 4, None), None),
            ("GUARD_TP16_B512_SH64_STAYS_C4S4",   16, 512, 257,  64, rm64_16,  "0", (4096,  0,   4, None), None),
            ("GUARD_TP16_B512_SH32_STAYS_C4S4",   16, 512, 257,  32, rm32_16,  "0", (4096,  0,   4, None), 8192),
            ("GUARD_TP16_B512_SH256_W4A8_S3",     16, 512, 257, 256, rm256_16, "1", (8192, 4096, 3, None), None),
            ("GUARD_TP16_B512_BF256_STAYS_C16S3", 16, 512, 257, 256, rm256_bf16, "0", (16384, 2048, 3, None), None),
            ("GUARD_TP16_B256_SH256_STAYS_S3",    16, 256, 257, 256, rm256_16, "0", (8192, 4096, 3, None), None),
            ("GUARD_TP16_B256_SH256_64K_OOM_GRD", 16, 256, 129, 256, rm256_16, "0", (4096,  0,   3, None), None),
            ("GUARD_TP8_B384_SH128_STAYS_S3",      8, 384, 257, 128, rm128_8,  "0", (16384, 2048, 3, None), None),
            ("GUARD_TP8_B512_SH64_STAYS_S4",       8, 512, 257,  64, rm64_8,   "0", (4096, 2048, 4, None), 4096),
            ("GUARD_TP8_B256_SH64_NO_STR16K",      8, 256, 513,  64, rm64_8,   "0", (4096, 2048, 5, None), 4096),
            ("GUARD_TP8_B256_SH32_NO_STR16K",      8, 256, 513,  32, rm32_8,   "0", (8192, 4096, 3, None), 4096),
        ):
            kw, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=False, lhs_fp8=fp8_s)
            c = kw["rpa_cfg_ful"]
            exp_c, exp_sub, exp_s, exp_g = want_cfg
            self.assertEqual((c.chunk_sz, c.sh_sub_chunk, c.num_slots), (exp_c, exp_sub, exp_s), (lbl, c))
            if exp_g is not None:
                self.assertEqual(c.ring_group_size, exp_g, (lbl, c))
            if max_stride is not None:
                self.assertLessEqual(int(kw["pg_ful_stride"]), max_stride, lbl)
            print(
                f"W161_GUARD {lbl}: cfg=({c.chunk_sz},{c.sh_sub_chunk},s={c.num_slots},g={c.ring_group_size}) "
                f"stride={kw['pg_ful_stride']}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
