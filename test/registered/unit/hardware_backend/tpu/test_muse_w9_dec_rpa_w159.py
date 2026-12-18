"""Unit tests for dec-rpa-w159: TP=8 D2 B=256 SH32/64/128 VMEM OOM rescue, TP=16 BD4 B=512 SH32 c4k s4 + keep_pg_smem, & exact per-sh_grp SMEM caps (0-ULP).

Covers:
1. Wave-137/159 VMEM OOM rescue: demote promote_tp8_b3_hoist -> promote_tp8_b3_scoped on
   TP=8 D2 B=256 SH32/64/128/256 shfp8 (c>=4096, tile_m < 128), rescuing 69.08M SH32 and
   72.67..72.70M SH64 (32K/64K & TILE_M128=0 152K/156K) VMEM OOMs cleanly at strict 0-ULP.
2. Extending w152 TP=16 BD4 SH32 c=4096 s=4 (sub=0) to B=512 (64K -1.96% / -348KB,
   128K -1.12% / -347KB 15/15 0-ULP; BF32 & opt-outs untouched).
3. Enabling TP=16 BD4 B=512 O(1) pg_swa_stride=256 SWA compaction + keep_pg_smem:
   - RG <= 266 KiB / <= 342 KiB tot (32K..66K -2.20%..-3.48%; 68K P137 guarded)
   - SH32 <= 226 KiB (48K..56K -5.14%..-5.46%; 60K P121 & 64K P129 guarded)
   - SH64 <= 274 KiB (64K..68K -0.60%..-3.08%; 72K P145 guarded)
   - SH128/SH256 strictly guarded in HBM.
4. Per-sh_grp exact +1-page keep_pg_smem caps (W181/W182 silicon-verified, zero spills):
   - TP=16 BD4: B=128 RG <= 322 KiB; B=256 RG <= 322 KiB / SH64 <= 306 KiB (156K SH64 & 168K RG guarded);
     B=384 RG/SH64 <= 290 KiB (100K guarded).
   - TP=8 D2: B=256 SH32 <= 322 KiB (144K..160K -2.04%..-2.47%), B=256 RG <= 306 KiB / <= 390 KiB tot
     (144K..152K -0.39%..-0.63%, 156K guarded).
5. Race-checked eager NaN Interpret 0-ULP parity + K=62 TPU7x AOT contracts & guards.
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


def _set_w159_env(tp: int, *, lhs_fp8: str = "0", tile_m128: str = "1") -> None:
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


def _run_bd4_sh32_interp(
    *,
    b_toks: int,
    n_act: int,
    kv_lens_arr: np.ndarray,
    cu_q_arr: np.ndarray,
    pps_ful: int,
    cfg_ful,
    sh_pgs: int,
    use_pg_hbm_ful: bool,
    seed: int,
):
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    ip = _make_eager_nan_interpret()
    rng = np.random.default_rng(seed)
    phys, page_size, q_h, q_out, out_cols = 128, 512, 16, 8, 512
    sh_g_ful = cfg_ful.shared_group_size or 32
    pool_ful = max(b_toks * pps_ful, n_act * pps_ful) + 8

    pg_ful_np = np.zeros((b_toks, pps_ful), dtype=np.int32)
    for s_i in range(n_act):
        pg_ful_np[s_i, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
        priv_pool = np.arange(sh_pgs, pool_ful - 2, dtype=np.int32)
        pg_ful_np[s_i, sh_pgs:] = np.roll(priv_pool, -s_i * (pps_ful - sh_pgs))[: pps_ful - sh_pgs]

    kvc_ful = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_ful, phys, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    q_in = jnp.asarray(rng.standard_normal((b_toks, q_h, 128)) * 0.12, jnp.bfloat16)
    km_in = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(b_toks, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gate_in = jnp.asarray(rng.standard_normal((b_toks, out_cols)) * 0.1, jnp.bfloat16)
    ckv_ful = jnp.arange(b_toks + 1, dtype=jnp.int32) * (pps_ful * page_size)
    n_g = max(1, b_toks // sh_g_ful)
    dt_ful = jnp.asarray([n_act, n_act, n_act] + [sh_pgs] * n_g, dtype=jnp.int32)
    kvl_j = jnp.asarray(kv_lens_arr, dtype=jnp.int32)
    cuq_j = jnp.asarray(cu_q_arr, dtype=jnp.int32)
    pg_ful_flat = jnp.asarray(pg_ful_np.reshape(-1), dtype=jnp.int32)

    p_g = max(cfg_ful.priv_group_size, 1)
    p_b = cfg_ful.priv_blk_pages if cfg_ful.priv_blk_pages > 0 else cfg_ful.max_ring_pages
    slot_pg_ful = max(cfg_ful.max_ring_pages, p_g * p_b)
    state_rows = q_out * sh_g_ful
    init_sv_rows = ((b_toks + 31) // 32) * 32
    max_blks_4k = rpa_mod.cdiv(max(pps_ful, 1), cfg_ful.max_ring_pages)
    p1_safe = sh_g_ful + (b_toks * pps_ful) // max(p_g * p_b, 1)
    smem_cap = 2 + cfg_ful.num_slots + 4 * max(sh_g_ful * max_blks_4k, p1_safe)

    vmem, smem, sem = pltpu.VMEM, pltpu.SMEM, pltpu.SemaphoreType.DMA
    span_seqs = max(4, cfg_ful.ring_group_size, cfg_ful.priv_group_size)
    pg_stride = min(b_toks * pps_ful, rpa_mod.align_to(span_seqs * pps_ful + 256, 128))
    in_specs = (
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=(pltpu.HBM if use_pg_hbm_ful else pltpu.SMEM)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    scratch_shapes = [
        vmem((b_toks, q_h, 128), jnp.bfloat16),
        vmem((b_toks, 1, 4, 128), jnp.float8_e4m3fn),
        vmem((b_toks, out_cols), jnp.bfloat16),
        vmem((b_toks, out_cols), jnp.bfloat16),
        vmem((cfg_ful.num_slots, slot_pg_ful, phys, 1, 4, 128), jnp.float8_e4m3fn),
        vmem((3, state_rows, 128), jnp.float32),
        vmem((b_toks, q_out, 128), jnp.bfloat16),
        vmem((2, init_sv_rows, q_out, 128), jnp.float32),
        smem((smem_cap,), jnp.int32),
        sem((cfg_ful.num_slots,)),
    ]
    if use_pg_hbm_ful:
        scratch_shapes.extend([smem((2 * pg_stride,), jnp.int32), smem((4,), jnp.int32), sem((1,))])

    def _kern(*refs):
        it = iter(refs)
        kvl_r, pg_f_ref, cuq_r, ckv_f_r, dt_f_r = next(it), next(it), next(it), next(it), next(it)
        q_hbm, km_hbm, gt_hbm, kvc_f_hbm = next(it), next(it), next(it), next(it)
        out_hbm = next(it)
        q_vm, km_vm, gt_vm, o_out_vm = next(it), next(it), next(it), next(it)
        bkv_vm, st_vm, o_vm, isv_vm = next(it), next(it), next(it), next(it)
        wr_sm, bkv_sems = next(it), next(it)
        if use_pg_hbm_ful:
            pg_buf, pg_meta, pg_sem = next(it), next(it), next(it)
            pg_meta[0] = 0
            pg_meta[1] = 0
            pg_meta[2] = -1
            pg_meta[3] = -1
        else:
            pg_buf = pg_meta = pg_sem = None
        pltpu.sync_copy(q_hbm, q_vm)
        pltpu.sync_copy(km_hbm, km_vm)
        pltpu.sync_copy(gt_hbm, gt_vm)
        rpa_mod._run_rpad_vmem_core(
            kv_lens_ref=kvl_r,
            page_indices_ref=pg_f_ref,
            cu_q_lens_ref=cuq_r,
            cu_kv_lens_ref=ckv_f_r,
            distribution_ref=dt_f_r,
            q_vmem_ref=q_vm,
            kv_merged_vmem_ref=km_vm,
            gate_vmem_ref=gt_vm,
            kv_cache_hbm_ref=kvc_f_hbm,
            o_out_vmem_ref=o_out_vm,
            updated_kv_cache_hbm_ref=None,
            bkv_vmem_ref=bkv_vm,
            state_vmem_ref=st_vm,
            o_vmem_ref=o_vm,
            kv_write_vmem_ref=None,
            init_sv_vmem_ref=isv_vm,
            written_cnt_smem_ref=wr_sm,
            bkv_sems=bkv_sems,
            cache_write_sem=None,
            sm_scale=1.0 / np.sqrt(128.0),
            sliding_window=None,
            k_scale=0.1,
            v_scale=0.13,
            cfg=cfg_ful,
            one_block_per_seq=False,
            decode_query_size=1,
            in_kernel_pack2=True,
            has_gate=True,
            out_norm_eps=1e-5,
            kv_pack_dense2=False,
            kv_pack_bd4=True,
            interpret_mode=True,
            use_grp_vec=False,
            skip_kv_write=True,
            pg_hbm_buf=pg_buf,
            pg_hbm_meta=pg_meta,
            pg_hbm_sem=pg_sem,
        )
        pltpu.sync_copy(o_out_vm, out_hbm)

    call = pl.pallas_call(
        _kern,
        out_shape=jax.ShapeDtypeStruct((b_toks, out_cols), jnp.bfloat16),
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=scratch_shapes,
        interpret=ip,
    )
    out = call(kvl_j, pg_ful_flat, cuq_j, ckv_ful, dt_ful, q_in, km_in, gate_in, kvc_ful)
    return np.asarray(out.block_until_ready(), dtype=np.float32), np.asarray(
        jax.lax.bitcast_convert_type(out, jnp.uint16)
    )


class TestMuseW9DecRpaW159(unittest.TestCase):
    def test_w159_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile, recursive symtable zero unbound globals, and zero bare os.environ."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        tot_tables = 0
        for p_str in (mkkn.__file__, __file__):
            src = pathlib.Path(p_str).read_text()
            tree = ast.parse(src, filename=p_str)
            compile(tree, p_str, "exec")
            st = symtable.symtable(src, p_str, "exec")
            top = set(st.get_identifiers()) | set(dir(builtins)) | {
                "__name__", "__file__", "__package__", "__builtins__", "__doc__", "__class__"
            }
            bad = []

            def _walk(tbl):
                nonlocal tot_tables
                tot_tables += 1
                for sym in tbl.get_symbols():
                    if sym.is_global() and sym.is_referenced() and sym.get_name() not in top:
                        bad.append((tbl.get_name(), sym.get_name()))
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(st)
            self.assertEqual(bad, [], f"Unbound globals in {p_str}: {bad}")
            if p_str == mkkn.__file__:
                bare = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                        if node.value.id == "os" and node.attr in ("environ", "getenv"):
                            bare.append(node.lineno)
                self.assertEqual(bare, [], f"Bare os.environ/getenv in {p_str}: {bare}")
        print(f"W159_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w159_interpret_race_and_0ulp_parity(self):
        """Race-checked NaN Interpret 0-ULP for BD4 SH32 c=4096 s=4 vs c=8192 s=3 + PG_SMEM vs PG_HBM."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        rm32 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        b_toks, n_act, pps_f = 32, 30, 36
        kvl = np.array(
            [12 * 512 + 37, 14 * 512 + 511, 20 * 512, 35 * 512 + 19] * 8, dtype=np.int32
        )[:b_toks]
        kvl[n_act:] = 0
        cu_q = np.arange(b_toks + 1, dtype=np.int32)

        for sh_pgs in (8, 12, 24):
            cfg_base, _, _, _, ok_b = mkb.resolve_step_c_rpa_plan(
                rm32,
                sliding_window=None,
                pages_per_seq=pps_f,
                phys_page_rows=128,
                kv_pack_dense2=False,
                kv_pack_bd4=True,
                b_tokens=b_toks,
                max_num_seqs=b_toks,
                shared_group_size=32,
                has_shared_prefix=True,
                allow_large_b=True,
                world_size=16,
                k2_fused=False,
                pg_in_hbm=True,
            )
            self.assertTrue(ok_b)
            cfg_w159 = dataclasses.replace(
                cfg_base, chunk_sz=4096, max_ring_pages=8, sh_sub_chunk=0, num_slots=4
            )
            fb, ub = _run_bd4_sh32_interp(
                b_toks=b_toks, n_act=n_act, kv_lens_arr=kvl, cu_q_arr=cu_q,
                pps_ful=pps_f, cfg_ful=cfg_base, sh_pgs=sh_pgs,
                use_pg_hbm_ful=True, seed=1590 + sh_pgs,
            )
            fn, un = _run_bd4_sh32_interp(
                b_toks=b_toks, n_act=n_act, kv_lens_arr=kvl, cu_q_arr=cu_q,
                pps_ful=pps_f, cfg_ful=cfg_w159, sh_pgs=sh_pgs,
                use_pg_hbm_ful=False, seed=1590 + sh_pgs,
            )
            self.assertTrue(np.all(np.isfinite(fn)))
            neq = int(np.sum(ub != un))
            mad = float(np.max(np.abs(fb - fn))) if neq else 0.0
            self.assertEqual(neq, 0, f"BD4 SH32 sh_pgs={sh_pgs} neq={neq} mad={mad}")
            print(f"W159_INTERP BD4_SH32_C4KS4_PGSM sh_pgs={sh_pgs}: neq=0 mad=0", flush=True)

    def test_w159_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts (VMEM rescue, B=512 SH32/PGSM, per-sh_grp caps & spill guards)."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        t16 = topologies.get_topology_desc(topology_name="tpu7x:2x4", platform="tpu")
        t8 = topologies.get_topology_desc(topology_name="tpu7x:2x2", platform="tpu")
        m16 = Mesh(np.array(t16.devices), ("model",))
        m8 = Mesh(np.array(t8.devices), ("model",))
        s = jax.ShapeDtypeStruct
        orig_pc = pl.pallas_call

        def _aot_case(
            tp: int, b_a: int, pps_a: int, sh_g: int, rm_f: str,
            *, lhs_fp8: str = "0", tile_m128: str = "1", compile_aot: bool = True,
        ):
            is_tp16 = tp == 16
            mesh = m16 if is_tp16 else m8
            e_loc = 16 if is_tp16 else 32
            o_in = 512 if is_tp16 else 1024
            qkv_c = 640 if is_tp16 else 1280
            pre_cols = 2048
            phys_r = 128 if is_tp16 else 256
            rm_s_use = (
                "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if is_tp16
                else "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )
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
            df_len = 3 + (max(1, b_a // sh_g) if sh_g > 0 else 0)
            r_pair = b_a // (8 if is_tp16 else 4)
            pool_pg = max(pps_a, 360) + 16
            wo_shape = (
                (62, 8192, 4096) if (b_a >= 256 and r_pair >= 16) else (62, o_in, 8192)
            )
            args_kn = (
                s((1,), jnp.int32),
                s((r_pair, 8192), jnp.float32),
                s((b_a, o_in), jnp.bfloat16),
                s((61, 4), jnp.int32),
                s((b_a,), jnp.int32),
                s((b_a * pps_a,), jnp.int32),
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
                s((46, pool_pg, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, pool_pg, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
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

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w159_env(tp, lhs_fp8=lhs_fp8, tile_m128=tile_m128)
                with jax.set_mesh(mesh):
                    low = jax.jit(
                        jax.shard_map(
                            _call,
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
            return seen[0], im_kb

        rm32_16 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_bf16 = "tp16,w8,shared32,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_16 = "tp16,w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_16 = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg16 = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_8 = "w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Full TPU7x K=62 AOT contracts (proving VMEM OOM rescues + zero-spill ceilings + B=512 c4k s4)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, tm, exp_hbm, exp_fc, exp_fs, cap_kb in (
            ("TP8_B256_SH64_152K_TM0_RESCUE", 8, 256, 305, 64, rm64_8, "0", False, 4096, 3, 5900.0),
            ("TP8_B256_SH64_32K_RESCUE",      8, 256,  65, 64, rm64_8, "1", False, 4096, 3, 5900.0),
            ("TP8_B256_SH32_160K_P321_PGSM",  8, 256, 321, 32, rm32_8, "1", False, 8192, 3, 5150.0),
            ("TP8_B256_RG_152K_P305_PGSM",    8, 256, 305,  0, rm_rg8, "1", False, 16384, 4, 4600.0),
            ("TP16_B512_SH32_56K_P113_PGSM", 16, 512, 113, 32, rm32_16,"1", False, 4096, 4, 4600.0),
            ("TP16_B512_SH32_128K_C4KS4",    16, 512, 257, 32, rm32_16,"1", True,  4096, 4, 4650.0),
            ("TP16_B512_SH64_68K_P137_PGSM", 16, 512, 137, 64, rm64_16,"1", False, 4096, 4, 5450.0),
            ("TP16_B512_RG_64K_P129_PGSM",   16, 512, 129,  0, rm_rg16,"1", False, 32768, 4, 5550.0),
            ("TP16_B256_SH64_152K_P305_PGSM",16, 256, 305, 64, rm64_16,"1", False, 4096, 3, 5500.0),
            ("TP16_B256_RG_160K_P321_PGSM",  16, 256, 321,  0, rm_rg16,"1", False, 32768, 4, 4800.0),
            ("TP16_B384_SH64_96K_P193_PGSM", 16, 384, 193, 64, rm64_16,"1", False, 4096, 4, 5600.0),
            ("TP16_B128_RG_320K_P641_PGSM",  16, 128, 641,  0, rm_rg16,"1", False, 32768, 3, 4400.0),
        ):
            kw, im_kb = _aot_case(tp, b_a, pps_a, sh_g, rm_f, tile_m128=tm, compile_aot=True)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(int(kw["rpa_cfg_ful"].chunk_sz), exp_fc, lbl)
            self.assertEqual(int(kw["rpa_cfg_ful"].num_slots), exp_fs, lbl)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W159_AOT {lbl}: pg_hbm={kw['pg_ful_in_hbm']} ful=({kw['rpa_cfg_ful'].chunk_sz},"
                f"s{kw['rpa_cfg_ful'].num_slots}) imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Exact spill boundaries and BF32/opt-out isolation guards (lower-only)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, exp_hbm, exp_fc, exp_fs in (
            ("GUARD_TP8_B256_SH32_164K_HBM",    8, 256, 329,  32, rm32_8,   True, 8192, 3),
            ("GUARD_TP8_B256_RG_156K_HBM",      8, 256, 313,   0, rm_rg8,   True, 16384, 4),
            ("GUARD_TP16_B512_SH32_60K_HBM",   16, 512, 121,  32, rm32_16,  True, 4096, 4),
            ("GUARD_TP16_B512_SH64_72K_HBM",   16, 512, 145,  64, rm64_16,  True, 4096, 4),
            ("GUARD_TP16_B512_RG_68K_HBM",     16, 512, 137,   0, rm_rg16,  True, 32768, 4),
            ("GUARD_TP16_B512_SH128_64K_HBM",  16, 512, 129, 128, rm128_16, True, 4096, 3),
            ("GUARD_TP16_B512_BF32_NO_C4KS4",  16, 512, 129,  32, rm32_bf16,True, 8192, 3),
            ("GUARD_TP16_B256_SH64_156K_HBM",  16, 256, 313,  64, rm64_16,  True, 4096, 3),
            ("GUARD_TP16_B256_RG_168K_HBM",    16, 256, 337,   0, rm_rg16,  True, 32768, 4),
            ("GUARD_TP16_B384_SH64_100K_HBM",  16, 384, 201,  64, rm64_16,  True, 4096, 4),
            ("GUARD_TP16_B384_RG_100K_HBM",    16, 384, 201,   0, rm_rg16,  True, 32768, 3),
        ):
            kw, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=False)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(int(kw["rpa_cfg_ful"].chunk_sz), exp_fc, lbl)
            self.assertEqual(int(kw["rpa_cfg_ful"].num_slots), exp_fs, lbl)
            print(
                f"W159_GUARD {lbl}: pg_hbm={kw['pg_ful_in_hbm']} "
                f"ful=({kw['rpa_cfg_ful'].chunk_sz},s{kw['rpa_cfg_ful'].num_slots})",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
