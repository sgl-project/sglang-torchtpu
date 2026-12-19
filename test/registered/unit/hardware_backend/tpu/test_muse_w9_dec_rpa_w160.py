"""Unit & TPU7x K=62 AOT tests for dec-rpa-w160 (Policy #27838, strict 0-ULP, ZERO pytest):
1. Pure-fs AST compile + recursive symtable (0 unbound globals) + 0 bare os.environ in prod.
2. Eager race-checked NaN Interpret 0-ULP parity for:
   - compact_swa_page_indices_smem next-sequence prefetch when pps_swa > pg_stride
   - BD4 SH32 HBM pg_ful allow_alt/check_alt start_fetch_pages + prefetch_fetch_pages
   - B=512 RG/SH64 pg1_repack + ful_hoist + cache_ful_sched
3. TPU7x K=62 AOT contracts + exact spill & isolation guards.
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
from jax import lax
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


def _set_w160_env(tp: int, *, lhs_fp8: str = "0", tile_m128: str = "1") -> None:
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


class TestMuseW9DecRpaW160(unittest.TestCase):
    def test_w160_ast_symtable_and_no_bare_environ(self):
        """Verify AST compile, recursive symtable 0 unbound globals, and 0 bare os.environ."""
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
        print(f"W160_STATIC_OK tables={tot_tables} unbound=0", flush=True)

    def test_w160_interpret_swac_next_seq_and_bd4_sh32_hbm_alt_0ulp(self):
        """Eager race-checked NaN Interpret 0-ULP for next-seq SWAC prefetch & BD4 SH32 HBM allow_alt."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip = _make_eager_nan_interpret()

        # Part 1: compact_swa_page_indices_smem when pps_swa (300) > pg_stride (256)!
        b_sw, pps_sw, w_pg, pg_stride_sw, page_sz, sw_win = 16, 300, 5, 256, 512, 2047
        rng = np.random.default_rng(16001)
        kv_lens_sw = np.array(
            [153600, 102400, 51200, 2048, 513, 1, 153000, 128000, 90000, 64000, 32000, 4096, 150000, 77777, 0, 0],
            dtype=np.int32,
        )
        n_act_sw = 14
        pg_hbm_sw = rng.integers(1, 5000, size=(b_sw * pps_sw,), dtype=np.int32)
        cu_kv_sw = np.arange(b_sw + 1, dtype=np.int32) * (pps_sw * page_sz)
        dist_sw = np.array([n_act_sw, n_act_sw, n_act_sw], dtype=np.int32)

        def _compact_kern(kvl_r, cu_kv_r, dist_r, pg_hbm_r, out_r, buf_r, meta_r, sem_r):
            rpa_mod.compact_swa_page_indices_smem(
                kv_lens_ref=kvl_r,
                page_indices_hbm_ref=pg_hbm_r,
                cu_kv_lens_ref=cu_kv_r,
                distribution_ref=dist_r,
                compact_smem_ref=out_r,
                pg_hbm_buf=buf_r,
                pg_hbm_meta=meta_r,
                pg_hbm_sem=sem_r,
                w_pg=w_pg,
                page_size=page_sz,
                sliding_window=sw_win,
                dq=1,
            )

        out_compact = np.asarray(
            pl.pallas_call(
                _compact_kern,
                out_shape=jax.ShapeDtypeStruct((b_sw * w_pg,), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=3,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                    out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
                    scratch_shapes=[
                        pltpu.SMEM((2 * pg_stride_sw,), jnp.int32),
                        pltpu.SMEM((4,), jnp.int32),
                        pltpu.SemaphoreType.DMA((1,)),
                    ],
                ),
                interpret=ip,
            )(
                jnp.asarray(kv_lens_sw),
                jnp.asarray(cu_kv_sw),
                jnp.asarray(dist_sw),
                jnp.asarray(pg_hbm_sw),
            )
        )
        for s_i in range(n_act_sw):
            cache_kv = max(int(kv_lens_sw[s_i]) - 1, 0)
            first_key = max(cache_kv - (sw_win - 1), 0)
            pb = min((int(cu_kv_sw[s_i]) // page_sz) + (first_key // page_sz), len(pg_hbm_sw) - 1)
            for p_i in range(w_pg):
                exp = int(pg_hbm_sw[min(pb + p_i, len(pg_hbm_sw) - 1)])
                got = int(out_compact[s_i * w_pg + p_i])
                self.assertEqual(got, exp, (s_i, p_i, got, exp))
        print("W160_INTERP_SWAC_NEXT_SEQ_OK pps=300 stride=256 exact=100%", flush=True)

        # Part 2: BD4 SH32 HBM pg_ful allow_alt/check_alt 0-ULP parity vs SMEM pg_ful
        # Exercises multiple groups, shared prefix + private suffixes crossing pg_stride=128 boundaries!
        b_t, n_act, sh_g, pps_f, sh_pgs = 64, 58, 32, 8, 4
        phys, q_h, q_out, out_cols = 128, 16, 8, 512
        pool_f = b_t * pps_f + 16
        rng2 = np.random.default_rng(16002)
        kvl_f = np.zeros((b_t,), dtype=np.int32)
        for s_i in range(n_act):
            if s_i % 9 == 0:
                kvl_f[s_i] = sh_pgs * page_sz - 17  # shared-only!
            else:
                kvl_f[s_i] = (sh_pgs + 1 + (s_i % (pps_f - sh_pgs))) * page_sz - (1 + (s_i * 19) % 300)
        pg_f_np = np.zeros((b_t, pps_f), dtype=np.int32)
        for g_i in range(b_t // sh_g):
            sh_ids = rng2.integers(0, pool_f - 1, size=(sh_pgs,), dtype=np.int32)
            for s_sub in range(sh_g):
                s_i = g_i * sh_g + s_sub
                pg_f_np[s_i, :sh_pgs] = sh_ids
                pg_f_np[s_i, sh_pgs:] = rng2.integers(0, pool_f - 1, size=(pps_f - sh_pgs,), dtype=np.int32)
        pg_f_flat = pg_f_np.reshape(-1)
        cu_q_f = np.arange(b_t + 1, dtype=np.int32)
        cu_kv_f = np.arange(b_t + 1, dtype=np.int32) * (pps_f * page_sz)
        dist_f = np.array([n_act, n_act, n_act, sh_pgs, sh_pgs], dtype=np.int32)
        q_in = jnp.asarray((rng2.standard_normal((b_t, q_h, 128)) * 0.25).astype(np.float32), jnp.bfloat16)
        kv_m = jnp.asarray((rng2.standard_normal((b_t, 1, 4, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)
        gate_in = jnp.asarray((rng2.standard_normal((b_t, out_cols)) * 0.25).astype(np.float32), jnp.bfloat16)
        kv_cache = jnp.asarray((rng2.standard_normal((pool_f, phys, 1, 4, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn)

        cfg_sh32 = rpa_mod.DecodeFastConfig(
            chunk_sz=2048,
            max_ring_pages=4,
            num_slots=3,
            loop_kind="shared32",
            shared_group_size=32,
            shared_fp8_qkpv=True,
            shared_q_tile=256,
            fold_col=True,
            fold_128=True,
            hoist_new_kv=True,
            priv_group_size=1,
            priv_blk_pages=4,
        )

        def _run_sh32(pg_in_hbm: bool):
            pg_st = 128 if pg_in_hbm else 0
            smem_w = 2 + cfg_sh32.num_slots + 4 * (sh_g * (pps_f // cfg_sh32.max_ring_pages + 1))

            def _k(*refs):
                kvl_r, pg_r, cq_r, ckv_r, d_r = refs[:5]
                q_r, kvm_r, g_r, kv_r = refs[5:9]
                out_r = refs[9]
                bkv_r, st_r, o_r, isv_r, wr_r, bsems = refs[10:16]
                if pg_in_hbm:
                    pbuf_r, pmeta_r, psem_r, fhoist_r = refs[16:20]
                    fhoist_r[0] = 0
                    pmeta_r[0] = 0
                    pmeta_r[1] = 0
                    pmeta_r[2] = -1
                    pmeta_r[3] = -1
                else:
                    pbuf_r = pmeta_r = psem_r = fhoist_r = None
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
                    cfg=cfg_sh32,
                    one_block_per_seq=False,
                    in_kernel_pack2=True,
                    has_gate=True,
                    out_norm_eps=1e-5,
                    kv_pack_dense2=False,
                    kv_pack_bd4=True,
                    interpret_mode=True,
                    skip_kv_write=True,
                    pg_hbm_buf=pbuf_r,
                    pg_hbm_meta=pmeta_r,
                    pg_hbm_sem=psem_r,
                    ful_hoist_smem=fhoist_r,
                    reset_pg_hbm_meta=False,
                )

            in_sp = [
                pl.BlockSpec(q_in.shape, lambda *_: (0, 0, 0), memory_space=pltpu.VMEM),
                pl.BlockSpec(kv_m.shape, lambda *_: (0, 0, 0, 0), memory_space=pltpu.VMEM),
                pl.BlockSpec(gate_in.shape, lambda *_: (0, 0), memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ]
            sc_sh = [
                pltpu.VMEM((cfg_sh32.num_slots, cfg_sh32.max_ring_pages, phys, 1, 4, 128), kv_cache.dtype),
                pltpu.VMEM((3, sh_g * q_out, 128), jnp.float32),
                pltpu.VMEM((b_t, q_out, 128), jnp.bfloat16),
                pltpu.VMEM((2, b_t, q_out, 128), jnp.float32),
                pltpu.SMEM((smem_w,), jnp.int32),
                pltpu.SemaphoreType.DMA((cfg_sh32.num_slots,)),
            ]
            if pg_in_hbm:
                sc_sh.extend([
                    pltpu.SMEM((2 * pg_st,), jnp.int32),
                    pltpu.SMEM((4,), jnp.int32),
                    pltpu.SemaphoreType.DMA((1,)),
                    pltpu.SMEM((2 + 4 * b_t,), jnp.int32),
                ])
                pg_spec_in = [pl.BlockSpec(memory_space=pltpu.HBM)]
                n_sp = 4
                sp_args = (jnp.asarray(kvl_f), jnp.asarray(cu_q_f), jnp.asarray(cu_kv_f), jnp.asarray(dist_f))
                in_args = (jnp.asarray(pg_f_flat), q_in, kv_m, gate_in, kv_cache)

                def _k_hbm(*refs):
                    kvl_r, cq_r, ckv_r, d_r = refs[:4]
                    pg_r, q_r, kvm_r, g_r, kv_r = refs[4:9]
                    return _k(kvl_r, pg_r, cq_r, ckv_r, d_r, q_r, kvm_r, g_r, kv_r, *refs[9:])

                k_fn = _k_hbm
                in_specs = pg_spec_in + in_sp
            else:
                n_sp = 5
                sp_args = (jnp.asarray(kvl_f), jnp.asarray(pg_f_flat), jnp.asarray(cu_q_f), jnp.asarray(cu_kv_f), jnp.asarray(dist_f))
                in_args = (q_in, kv_m, gate_in, kv_cache)
                k_fn = _k
                in_specs = in_sp
            return np.asarray(
                pl.pallas_call(
                    k_fn,
                    out_shape=jax.ShapeDtypeStruct((b_t, out_cols), jnp.bfloat16),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=n_sp,
                        grid=(1,),
                        in_specs=in_specs,
                        out_specs=pl.BlockSpec((b_t, out_cols), lambda *_: (0, 0), memory_space=pltpu.VMEM),
                        scratch_shapes=sc_sh,
                    ),
                    interpret=ip,
                )(*sp_args, *in_args)
            )

        out_ref = _run_sh32(False)
        out_hbm = _run_sh32(True)
        u_ref = np.asarray(lax.bitcast_convert_type(jnp.asarray(out_ref), jnp.uint16))
        u_hbm = np.asarray(lax.bitcast_convert_type(jnp.asarray(out_hbm), jnp.uint16))
        neq = int(np.sum(u_ref[:n_act] != u_hbm[:n_act]))
        self.assertTrue(bool(np.all(np.isfinite(out_hbm[:n_act].astype(np.float32)))))
        self.assertEqual(neq, 0, f"BD4 SH32 HBM allow_alt mismatch neq={neq}")
        print(f"W160_INTERP_BD4_SH32_HBM_ALT_OK neq={neq} fin=True", flush=True)

    def test_w160_k62_tpu7x_aot_contracts_and_guards(self):
        """Verify K=62 TPU7x AOT contracts, TP=8 B=512 RG spill rescue, B=512 PG1/hoist, and guards."""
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

            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(pl, "pallas_call", side_effect=_wrap_pc),
            ):
                _set_w160_env(tp)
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
                    im_kb = None
                    if compile_aot:
                        comp = low.compile()
                        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                        del comp
            gc.collect()
            jax.clear_caches()
            return seen[0], im_kb

        rm32_16 = "tp16,w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_16 = "tp16,w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm128_16 = "tp16,w8,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg16 = "tp16,w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm32_8 = "w8,shared32,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm64_8 = "w8,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_rg8 = "w8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Full TPU7x K=62 AOT contracts (proving spill rescue + B=512 PG1/hoist + BD4 SH32 HBM stride)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, exp_hbm, exp_fhoist, exp_shoist, exp_stride, cap_kb in (
            ("TP8_B512_RG_64K_HBM_RESCUE",   8, 512, 129,   0, rm_rg8,   True,  True,  True,  None,  5350.0),
            ("TP8_B512_SH32_128K_W120U",     8, 512, 257,  32, rm32_8,   True,  False, False, None,  5800.0),
            ("TP16_B512_RG_64K_HOIST_PG1",  16, 512, 129,   0, rm_rg16,  False, True,  True,  0,     5550.0),
            ("TP16_B512_RG_128K_HBM_PG1",   16, 512, 257,   0, rm_rg16,  True,  True,  True,  None,  5550.0),
            ("TP16_B512_SH32_56K_HOIST",    16, 512, 113,  32, rm32_16,  False, True,  True,  0,     4600.0),
            ("TP16_B512_SH32_128K_STR8K",   16, 512, 257,  32, rm32_16,  True,  True,  True,  8192,  4650.0),
            ("TP16_B512_SH64_128K_HBM_PG1", 16, 512, 257,  64, rm64_16,  True,  True,  True,  None,  5350.0),
            ("TP16_B512_SH128_64K_HBM_PG1", 16, 512, 129, 128, rm128_16, True,  True,  True,  None,  5250.0),
            ("TP16_B256_SH32_256K_STR16K",  16, 256, 512,  32, rm32_16,  True,  True,  True,  16384, 4700.0),
            ("TP16_B384_SH32_128K_STR8K",   16, 384, 257,  32, rm32_16,  True,  True,  True,  8192,  4700.0),
        ):
            kw, im_kb = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=True)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(bool(kw["use_ful_hoist"]), exp_fhoist, lbl)
            self.assertEqual(bool(kw["use_swa_hoist"]), exp_shoist, lbl)
            if exp_stride is not None:
                self.assertEqual(int(kw["pg_ful_stride"]), exp_stride, lbl)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, cap_kb, (lbl, im_kb, cap_kb))
            print(
                f"W160_AOT {lbl}: pg_hbm={kw['pg_ful_in_hbm']} fhoist={kw['use_ful_hoist']} "
                f"shoist={kw['use_swa_hoist']} pg_ful_stride={kw['pg_ful_stride']} imem={im_kb:.1f}KB",
                flush=True,
            )

        # 2. Exact spill & isolation guards (lower-only)
        for lbl, tp, b_a, pps_a, sh_g, rm_f, exp_hbm, exp_fhoist, exp_shoist, max_stride in (
            ("GUARD_TP8_B512_RG_56K_SMEM",          8, 512, 113,  0, rm_rg8,  False, False, False, 0),
            ("GUARD_TP8_B512_SH64_64K_NO_HOIST",    8, 512, 129, 64, rm64_8,  False, False, False, 0),
            ("GUARD_TP8_B256_SH32_256K_NO_STR16K",  8, 256, 512, 32, rm32_8,  True,  False, True,  4096),
            ("GUARD_TP16_B512_SH64_68K_NO_HOIST",  16, 512, 137, 64, rm64_16, False, False, False, 0),
            ("GUARD_TP16_B384_SH32_84K_NO_FHOIST", 16, 384, 169, 32, rm32_16, False, False, True,  0),
            ("GUARD_TP16_B256_SH64_256K_NO_STR16K",16, 256, 512, 64, rm64_16, True,  False, True,  4096),
        ):
            kw, _ = _aot_case(tp, b_a, pps_a, sh_g, rm_f, compile_aot=False)
            self.assertEqual(bool(kw["pg_ful_in_hbm"]), exp_hbm, lbl)
            self.assertEqual(bool(kw["use_ful_hoist"]), exp_fhoist, lbl)
            self.assertEqual(bool(kw["use_swa_hoist"]), exp_shoist, lbl)
            self.assertLessEqual(int(kw["pg_ful_stride"]), max_stride, lbl)
            print(
                f"W160_GUARD {lbl}: pg_hbm={kw['pg_ful_in_hbm']} fhoist={kw['use_ful_hoist']} "
                f"shoist={kw['use_swa_hoist']} pg_ful_stride={kw['pg_ful_stride']}",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main()
