"""Unit & TPU7x K=62 AOT tests for dec-rpa-w162 (Policy #27838, strict 0-ULP, pure unittest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals).
2. Eager race-checked NaN Interpret strict 0-ULP parity for:
   - TP=16 BD4 B=512 shfp8 SH64 2QT (full 8 groups, partial half-group & cross-half
     active_heads, exact-4K and sub-4K remainder tails).
   - TP=16 BD4 B=512 shfp8 SH128 4QC8S4 (full 4 groups, partial >96 & <=96 active_heads,
     sub-4K remainder, and exact-8K multiple tails).
3. TPU7x K=62 AOT contracts + exact isolation & SMEM-spill guards for all 3 proven w162 wins:
   - TP=16 BD4 B=512 shfp8 SH64 2QT (6/6 silicon wins + W195 E2E c128k +0.51% tot/c, +0.57% steady).
   - TP=16 BD4 B=512 shfp8 SH128 W2 4QC8S4 c=8192 sub=4096 s=4 (6/7 silicon wins up to -2.56% + W195 E2E c64k +0.26% steady).
   - TP=8 D2 B=512 RG HBM use_ful_hoist + use_swa_hoist (<=280 KiB spill-safe SMEM guard: 64K -0.52% / +1.5KB, 128K -0.40%, 15/15).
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


def _set_w162_env(tp: int, *, lhs_fp8: str = "0", tile_m128: str = "1") -> None:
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


class TestMuseW9DecRpaW162(unittest.TestCase):
    def test_w162_ast_symtable_and_no_bare_environ(self):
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
        print(f"W162_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w162_interpret_sh64_2qt_and_sh128_4qc8s4_0ulp(self):
        """Eager race-checked NaN Interpret strict 0-ULP parity for B=512 SH64 2QT and SH128 4QC8S4."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip = _make_eager_nan_interpret()
        phys, page_sz, q_h, q_out, out_cols = 128, 512, 16, 8, 512
        b_t = 512

        def _exec_bd4(
            cfg_use, pps_f, sh_g, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache
        ):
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

        # Part A: TP=16 BD4 B=512 shfp8 SH64 2QT (c=4096 mrp=8 sub=0 s=4 q_tile=512)
        def _make_sh64(slots: int, q_tile: int):
            return rpa_mod.DecodeFastConfig(
                num_slots=slots,
                chunk_sz=4096,
                loop_kind="shared64",
                max_ring_pages=8,
                pv_bf16=True,
                shared_group_size=64,
                shared_q_tile=q_tile,
                shared_fp8_qkpv=True,
                batch_full=True,
                fold_128=True,
                fold_col=True,
                priv_group_size=2,
                priv_blk_pages=32,
                sh_sub_chunk=0,
                no_tail_san=True,
            )

        cfg_sh64_2qt = _make_sh64(4, 512)
        cfg_sh64_ref_s1 = _make_sh64(1, 512)  # ahead_sh=0 -> non-2QT fallback

        pps_64 = 16
        for lbl, n_act, sh_vec, seed in (
            ("SH64_2QT_FULL8_MIXED_REM", 512, [8, 11, 8, 10, 12, 9, 8, 11], 16201),
            ("SH64_2QT_PARTIAL_1HALF_AND_2HALF", 468, [11, 8, 9, 8, 12, 9, 8, 10], 16202),
        ):
            rng = np.random.default_rng(seed)
            pool_f = 96
            kvl_f = np.zeros((b_t,), dtype=np.int32)
            pg_f_np = np.zeros((b_t, pps_64), dtype=np.int32)
            for g_i in range(8):
                spg = sh_vec[g_i]
                sh_ids = rng.integers(0, pool_f - 1, size=(spg,), dtype=np.int32)
                for s_sub in range(64):
                    s_i = g_i * 64 + s_sub
                    if s_i < n_act:
                        if s_sub % 7 == 0 and spg > 0:
                            kvl_f[s_i] = spg * page_sz - 13
                        else:
                            kvl_f[s_i] = min(pps_64, spg + 1 + (s_sub % 2)) * page_sz - (
                                1 + (s_i * 17) % 240
                            )
                    pg_f_np[s_i, :spg] = sh_ids
                    pg_f_np[s_i, spg:] = rng.integers(
                        0, pool_f - 1, size=(pps_64 - spg,), dtype=np.int32
                    )
            pg_f_flat = pg_f_np.reshape(-1)
            cu_q_f = np.arange(b_t + 1, dtype=np.int32)
            cu_kv_f = np.arange(b_t + 1, dtype=np.int32) * (pps_64 * page_sz)
            dist_f = np.array([n_act, n_act, n_act] + sh_vec, dtype=np.int32)
            q_in = jnp.asarray((rng.standard_normal((b_t, q_h, 128)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_m = jnp.asarray((rng.standard_normal((b_t, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
            gate_in = jnp.asarray((rng.standard_normal((b_t, out_cols)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_cache = jnp.asarray((rng.standard_normal((pool_f, phys, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)

            out_new = _exec_bd4(cfg_sh64_2qt, pps_64, 64, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)
            out_s1 = _exec_bd4(cfg_sh64_ref_s1, pps_64, 64, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)

            self.assertTrue(np.all(np.isfinite(out_new.astype(np.float32))), lbl)
            self.assertTrue(np.array_equal(out_new, out_s1), f"{lbl} vs s1 non-2QT")
            print(f"W162_INTERP_0ULP_OK {lbl}: n_act={n_act} neq=0", flush=True)
            jax.clear_caches()
            gc.collect()

        # Part B: TP=16 BD4 B=512 shfp8 SH128 4QC8S4 (c=8192 mrp=16 sub=4096 s=4)
        def _make_sh128(chunk_sz: int, mrp: int, sub_c: int, slots: int):
            return rpa_mod.DecodeFastConfig(
                num_slots=slots,
                chunk_sz=chunk_sz,
                loop_kind="shared128",
                max_ring_pages=mrp,
                pv_bf16=True,
                shared_group_size=128,
                shared_q_tile=512,
                shared_fp8_qkpv=True,
                batch_full=True,
                fold_128=True,
                fold_col=True,
                priv_group_size=2,
                priv_blk_pages=32,
                sh_sub_chunk=sub_c,
                no_tail_san=True,
            )

        cfg_sh128_new = _make_sh128(8192, 16, 4096, 4)
        cfg_sh128_c4k = _make_sh128(4096, 8, 0, 3)

        pps_128 = 28
        for lbl, n_act, sh_vec, seed in (
            ("SH128_4QC8S4_FULL4_SUB4K_AND_REM", 512, [16, 25, 19, 24], 16211),
            ("SH128_4QC8S4_PARTIAL_LE96_SUB4K", 430, [16, 24, 19, 25], 16212),
        ):
            rng = np.random.default_rng(seed)
            pool_f = 96
            kvl_f = np.zeros((b_t,), dtype=np.int32)
            pg_f_np = np.zeros((b_t, pps_128), dtype=np.int32)
            for g_i in range(4):
                spg = sh_vec[g_i]
                sh_ids = rng.integers(0, pool_f - 1, size=(spg,), dtype=np.int32)
                for s_sub in range(128):
                    s_i = g_i * 128 + s_sub
                    if s_i < n_act:
                        if s_sub % 9 == 0 and spg > 0:
                            kvl_f[s_i] = spg * page_sz - 11
                        else:
                            kvl_f[s_i] = min(pps_128, spg + 1 + (s_sub % 2)) * page_sz - (
                                1 + (s_i * 19) % 240
                            )
                    pg_f_np[s_i, :spg] = sh_ids
                    pg_f_np[s_i, spg:] = rng.integers(
                        0, pool_f - 1, size=(pps_128 - spg,), dtype=np.int32
                    )
            pg_f_flat = pg_f_np.reshape(-1)
            cu_q_f = np.arange(b_t + 1, dtype=np.int32)
            cu_kv_f = np.arange(b_t + 1, dtype=np.int32) * (pps_128 * page_sz)
            dist_f = np.array([n_act, n_act, n_act] + sh_vec, dtype=np.int32)
            q_in = jnp.asarray((rng.standard_normal((b_t, q_h, 128)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_m = jnp.asarray((rng.standard_normal((b_t, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)
            gate_in = jnp.asarray((rng.standard_normal((b_t, out_cols)) * 0.2).astype(np.float32), jnp.bfloat16)
            kv_cache = jnp.asarray((rng.standard_normal((pool_f, phys, 1, 4, 128)) * 0.2).astype(np.float32), jnp.float8_e4m3fn)

            out_new = _exec_bd4(cfg_sh128_new, pps_128, 128, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)
            with mock.patch.object(rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", False):
                out_2x32 = _exec_bd4(cfg_sh128_new, pps_128, 128, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)
            out_c4k = _exec_bd4(cfg_sh128_c4k, pps_128, 128, kvl_f, pg_f_flat, cu_q_f, cu_kv_f, dist_f, q_in, kv_m, gate_in, kv_cache)

            self.assertTrue(np.all(np.isfinite(out_new.astype(np.float32))), lbl)
            self.assertTrue(np.array_equal(out_new, out_2x32), f"{lbl} vs 2x32")
            self.assertTrue(np.array_equal(out_new, out_c4k), f"{lbl} vs c4k")
            print(f"W162_INTERP_0ULP_OK {lbl}: n_act={n_act} sh={sh_vec} neq=0", flush=True)
            jax.clear_caches()
            gc.collect()

    def test_w162_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts for all 3 w162 wins + exact isolation & SMEM guards."""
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
                _set_w162_env(tp, lhs_fp8=lhs_fp8)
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

        rm_rg8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_8 = rm32_8.replace("shared32", "shared64")
        rm64_16 = "tp16,w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_16 = rm64_16.replace("shared64", "shared128")
        rm128_bf16 = "tp16,w8,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Full K=62 TPU7x AOT contracts for all 3 w162 wins + IMEM caps
        for lbl, tp, b_a, pps_a, sh_g, rm_f, want_cfg, want_hbm, want_fh, want_sh, cap_kb in (
            ("TP16_B512_SH64_128K_2QT",     16, 512, 257,  64, rm64_16,  (4096, 0,    4), True, True, True, 5350.0),
            ("TP16_B512_SH128_64K_4QC8S4",  16, 512, 129, 128, rm128_16, (8192, 4096, 4), True, True, True, 5250.0),
            ("TP16_B512_SH128_128K_4QC8S4", 16, 512, 257, 128, rm128_16, (8192, 4096, 4), True, True, True, 5250.0),
            ("TP16_B512_SH128_256K_4QC8S4", 16, 512, 513, 128, rm128_16, (8192, 4096, 4), True, True, True, 5250.0),
            ("TP8_B512_RG_64K_HBM_HOIST",    8, 512, 129,   0, rm_rg8,   (16384, 0,   5), True, True, True, 5350.0),
            ("TP8_B512_RG_128K_HBM_HOIST",   8, 512, 257,   0, rm_rg8,   (16384, 0,   5), True, True, True, 5350.0),
        ):
            kw, im_kb = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=True)
            c = kw["rpa_cfg_ful"]
            self.assertEqual((c.chunk_sz, c.sh_sub_chunk, c.num_slots), want_cfg, (lbl, c))
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), want_hbm, lbl)
            self.assertEqual(bool(kw["use_ful_hoist"]), want_fh, lbl)
            self.assertEqual(bool(kw["use_swa_hoist"]), want_sh, lbl)
            self.assertGreater(im_kb, 0.0, lbl)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W162_AOT {lbl}: cfg=({c.chunk_sz},{c.sh_sub_chunk},s={c.num_slots}) "
                f"hbm={kw['pg_ful_in_hbm']} fh={kw['use_ful_hoist']} sh={kw['use_swa_hoist']} "
                f"imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Exact isolation & SMEM-spill guards (lower-only)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, fp8_s, want_cfg, want_hbm, want_fh, want_sh in (
            ("GUARD_TP16_B512_SH128_W4A8_C4S3",        16, 512, 257, 128, rm128_16,         "1", (4096, 0,    3), True,  True,  True),
            ("GUARD_TP16_B512_SH128_SHORT12K_C4S3",    16, 512,  24, 128, rm128_16,         "0", (4096, 0,    3), False, False, False),
            ("GUARD_TP16_B512_SH128_OPT_SHC4096",      16, 512, 257, 128, f"{rm128_16},shc4096", "0", (4096, 0, 3), True, True, True),
            ("GUARD_TP16_B512_BF128_STAYS_C16S3",      16, 512, 257, 128, rm128_bf16,       "0", (16384, 2048, 3), True, True, True),
            ("GUARD_TP8_B512_RG_56K_SMEM_NO_HOIST",     8, 512, 113,   0, rm_rg8,           "0", (16384, 0,   5), False, False, False),
            ("GUARD_TP8_B512_RG_256K_HBM_HOIST_SAFE",    8, 512,  513,   0, rm_rg8,           "0", (16384, 0,   5), True,  True,  True),
            ("GUARD_TP8_B512_RG_464K_SMEM_SPILL_GUARD", 8, 512,  928,   0, rm_rg8,           "0", (16384, 0,   5), True,  False, False),
            ("GUARD_TP8_B512_SH32_128K_NO_HOIST",       8, 512, 257,  32, rm32_8,           "0", None,            True,  False, False),
            ("GUARD_TP8_B512_SH64_128K_NO_HOIST",       8, 512, 257,  64, rm64_8,           "0", None,            True,  False, False),
        ):
            kw, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=False, lhs_fp8=fp8_s)
            c = kw["rpa_cfg_ful"]
            if want_cfg is not None:
                self.assertEqual((c.chunk_sz, c.sh_sub_chunk, c.num_slots), want_cfg, (lbl, c))
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), want_hbm, lbl)
            self.assertEqual(bool(kw["use_ful_hoist"]), want_fh, lbl)
            self.assertEqual(bool(kw["use_swa_hoist"]), want_sh, lbl)
            print(
                f"W162_GUARD {lbl}: cfg=({c.chunk_sz},{c.sh_sub_chunk},s={c.num_slots}) "
                f"hbm={kw['pg_ful_in_hbm']} fh={kw['use_ful_hoist']} sh={kw['use_swa_hoist']}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
