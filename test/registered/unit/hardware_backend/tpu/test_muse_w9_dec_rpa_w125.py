"""Unit tests for dec-rpa-w125 (STRICT 0-ULP PG1 4-Stage Quad, 4-Strip QK, BD4 SH128 c16k & D2 BF128 Q-Hoist):
- Pillar 1 (_ENABLE_W125_PG1_QUAD_SH_LEAN, _run_repacked_pg1 n_sub_1==4):
  - Continuous 4-stage overlapped _full_quad (PV(k-1) || QK(k) across all 4 sub-chunks) +
    lax.cond(n_f_sub >= 2, ...) in _do_tail, eliminating mid-block loop drain & dynamic row_start.
- Pillar 2 (_ENABLE_W125_PG1_QUAD_SH_LEAN, _run_repacked_pg1 _pg1_qk):
  - 4-strip K unpack + QK along output column axis N (strip_tok = sub_tok_1 // 4) on BD4 shared*
    private tails, D2 shfp8 shared* private tails, and D2 n_sub_1==4 ring4k (exact column order).
- Pillar 3 (_ENABLE_W125_PG1_QUAD_SH_LEAN, b1_moe_b2_kernel + rpa_v3_decode_fast):
  - Promote K>2 TP=16 BD4 shfp8 shared128 B=384 from c=4096 mrp=8 sub=0 to c=16384 mrp=32 sub=4096
    (0 extra VMEM since bkv_slot_pages=64>=32, -85KB IMEM) with @pl.loop(0, n_sub_cur) and
    0x7F-safe _trem_bd4m remainder handling; strictly preserves B=256 (VMEM guard) and B=512.
- Pillar 4 (_ENABLE_W125_PG1_QUAD_SH_LEAN, _bp_d2_m4):
  - Hoist pre-scaled BF16 Q tiles outside @pl.loop(0, _ns_c) on TP=8 D2 BF16 shared128 B=384.
"""
from __future__ import annotations

import dataclasses
import gc
import os
import unittest
from unittest import mock

import jax
from jax import lax
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


class TestMuseDecRpaW125(unittest.TestCase):
    """Verify w125 strict 0-ULP race-detected Interpret parity, kill-switch, and K=60 TPU7x AOT."""

    def test_w125_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across Pillars 1-4."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261225)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_rpa_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            B_i: int,
            n_act: int,
            pps_i: int,
            rm: str,
            sw: int | None,
            sh_grp: int = 0,
            sh_pgs: int = 0,
            lens_override: list[int] | None = None,
            force_slots: int | None = None,
            force_ring_grp: int | None = None,
            force_blk_pg: int | None = None,
            force_priv_grp: int | None = None,
            force_priv_blk: int | None = None,
            force_sh_sub: int | None = None,
            c16k_on_only: bool = False,
        ):
            phys_r = 128 if is_tp16 else 256
            kvl = np.zeros((B_i,), dtype=np.int32)
            lens = (
                lens_override
                if lens_override is not None
                else [1, 137, 2049, 5120, 8192, 10241, 14000, 16383, 16384, 30000]
            )
            for i in range(n_act):
                kvl[i] = min(sh_pgs * 512 + lens[i % len(lens)], pps_i * 512)
            ro_base = sh_pgs
            n_ro = 20
            wr_base = ro_base + n_ro
            poison_pg = wr_base + B_i
            pool = poison_pg + 1
            pg_mat = np.full((B_i, pps_i), poison_pg, dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            for i in range(n_act):
                if kvl[i] <= 0:
                    continue
                hi_p = (int(kvl[i]) - 1) // 512
                if hi_p > sh_pgs:
                    pg_mat[i, sh_pgs:hi_p] = ro_base + (
                        (np.arange(hi_p - sh_pgs, dtype=np.int32) + i * 3) % n_ro
                    )
                if hi_p >= sh_pgs:
                    pg_mat[i, hi_p] = wr_base + i
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_u8[poison_pg] = 0x7F
            kvc = lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, B_i, 8, 2, 128) if is_tp16 else (1, B_i, 16, 1, 128)
            q = jnp.asarray((rng.standard_normal(q_shape) * 0.15).astype(np.float32), jnp.bfloat16)
            km = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B_i, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((B_i, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((B_i - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(B_i + 1, dtype=np.int32) * (pps_i * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B_i // sh_grp), dtype=jnp.int32) if sh_grp > 0 else None

            def _run(enable_w125: bool):
                def _parse_wrap(*a, **kw):
                    c = orig_parse(*a, **kw)
                    upd = {}
                    if force_slots is not None:
                        upd["num_slots"] = force_slots
                    if force_ring_grp is not None:
                        upd["ring_group_size"] = force_ring_grp
                    if force_blk_pg is not None:
                        upd["max_ring_pages"] = force_blk_pg
                        upd["chunk_sz"] = force_blk_pg * 512
                    if force_priv_grp is not None:
                        upd["priv_group_size"] = force_priv_grp
                    if force_priv_blk is not None:
                        upd["priv_blk_pages"] = force_priv_blk
                    if force_sh_sub is not None:
                        upd["sh_sub_chunk"] = force_sh_sub
                    if c16k_on_only:
                        if enable_w125:
                            upd["chunk_sz"] = 16384
                            upd["max_ring_pages"] = 32
                            upd["sh_sub_chunk"] = 4096
                        else:
                            upd["chunk_sz"] = 4096
                            upd["max_ring_pages"] = 8
                            upd["sh_sub_chunk"] = 0
                    return dataclasses.replace(c, **upd) if upd else c

                with mock.patch.object(
                    rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", enable_w125
                ), mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_parse_wrap):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt,
                        sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=0.1, v_scale=0.1,
                        mode_str=rm, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt, out_norm_eps=1e-5, kv_pack_bd4=is_tp16, kv_pack_dense2=(not is_tp16),
                        shared_pages=sp, interpret=ip_race,
                    )

            o_ref, kv_ref = _run(False)
            o_new, kv_new = _run(True)
            u_ref = np.asarray(lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            kv_neq = int(
                np.sum(
                    np.asarray(lax.bitcast_convert_type(kv_ref, jnp.uint8))
                    != np.asarray(lax.bitcast_convert_type(kv_new, jnp.uint8))
                )
            )
            md = (
                float(
                    np.max(
                        np.abs(np.asarray(o_ref, np.float32)[:n_act] - np.asarray(o_new, np.float32)[:n_act])
                    )
                )
                if n_act > 0
                else 0.0
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(o_new, np.float32)[:n_act])), f"{lbl}: non-finite")
            print(f"W125_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # 1. Pillar 1: BD4 n_sub_1=4 (_full_quad + tail lax.cond across full blocks + n_f_sub in {0,1,2,3})
        lens_n4 = [1, 2049, 8192, 10241, 16384, 24576, 30500, 32768, 45000, 65536]
        _check_rpa_0ulp(
            "p1_bd4_n4_quad_full_and_tail",
            is_tp16=True, B_i=128, n_act=99, pps_i=170,
            rm="tp16,w8,ring4k,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, lens_override=lens_n4, force_slots=3,
        )
        # 2. Pillar 1 + Pillar 2: D2 n_sub_1=4 (_full_quad + 4-strip QK strip=1024)
        lens_d2_n4 = [1, 137, 2049, 4096, 6144, 8192, 12288, 16384, 24576, 32768]
        _check_rpa_0ulp(
            "p12_d2_n4_quad_and_qk_st4",
            is_tp16=False, B_i=128, n_act=101, pps_i=170,
            rm="w8,ring4k,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, lens_override=lens_d2_n4, force_slots=3,
        )
        # 3. Pillar 2: 4-strip K unpack + QK on BD4 BF16, BD4 SHFP8, and D2 SHFP8 shared* private tails
        lens_sh = [0, 1, 137, 2049, 8192, 10241, 16384, 24576, 32768]
        _check_rpa_0ulp(
            "p2_bd4_sh128_bf16_qk_st4",
            is_tp16=True, B_i=128, n_act=102, pps_i=170,
            rm="tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=8, lens_override=lens_sh,
            force_slots=3, force_priv_grp=2, force_priv_blk=16,
        )
        _check_rpa_0ulp(
            "p2_bd4_sh128_shfp8_qk_st4",
            is_tp16=True, B_i=128, n_act=104, pps_i=170,
            rm="tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=8, lens_override=lens_sh,
            force_slots=3, force_priv_grp=2, force_priv_blk=16,
        )
        _check_rpa_0ulp(
            "p2_d2_sh128_shfp8_qk_st4",
            is_tp16=False, B_i=128, n_act=105, pps_i=170,
            rm="w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=8, lens_override=lens_sh,
            force_slots=3, force_priv_grp=2, force_priv_blk=16,
        )
        # 4. Pillar 3: BD4 shfp8 shared128 B=384 c=16384 mrp=32 sub=4096 vs c=4096 sub=0
        #    (a) sh_pgs=43 = 32 + 8 + 3 remainder pages, n_act=311 (2 full groups + 1 partial group)
        #    (b) sh_pgs=5  = 0 full sub-chunks + 5 remainder pages (< 8 pages edge case)
        _check_rpa_0ulp(
            "p3_bd4_sh128_b384_c16k_rem_part",
            is_tp16=True, B_i=384, n_act=311, pps_i=52,
            rm="tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=43, lens_override=[0, 137],
            force_slots=4, force_priv_grp=2, force_priv_blk=32, c16k_on_only=True,
        )
        _check_rpa_0ulp(
            "p3_bd4_sh128_b384_c16k_short_rem",
            is_tp16=True, B_i=384, n_act=384, pps_i=16,
            rm="tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=5, lens_override=[0, 137],
            force_slots=4, force_priv_grp=2, force_priv_blk=32, c16k_on_only=True,
        )
        # 5. Pillar 4: TP=8 D2 BF16 shared128 B=384 hoisted Q scaling in _bp_d2_m4 (full + partial groups)
        _check_rpa_0ulp(
            "p4_d2_bf128_b384_qhoist",
            is_tp16=False, B_i=384, n_act=315, pps_i=44,
            rm="w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=36, lens_override=[0, 137],
            force_slots=3, force_blk_pg=32, force_sh_sub=2048,
            force_priv_grp=2, force_priv_blk=16,
        )

    def test_w125_k60_aot_and_guards(self):
        """Kill-switch, routing contract, K=60 TPU7x AOT bounded IMEM / zero VMEM OOM, and +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mk_b2
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertTrue(bool(rpa_mod._ENABLE_W125_PG1_QUAD_SH_LEAN))

        # 0. Pillar 3 routing contract in resolve_step_c_rpa_plan (B=384 ON; B=256, B=512, kill-switch, opt-outs OFF)
        rm_sh128_fp8 = "tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        c_384_on, _, spg_384_on, _, _ = mk_b2.resolve_step_c_rpa_plan(
            rm_sh128_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=384, max_num_seqs=384, shared_group_size=128,
            has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False, pg_in_hbm=True,
        )
        self.assertEqual((c_384_on.chunk_sz, c_384_on.max_ring_pages, c_384_on.sh_sub_chunk), (16384, 32, 4096))
        self.assertEqual(spg_384_on, 64)
        with mock.patch.object(rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", False):
            c_384_off, _, spg_384_off, _, _ = mk_b2.resolve_step_c_rpa_plan(
                rm_sh128_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=384, max_num_seqs=384, shared_group_size=128,
                has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False, pg_in_hbm=True,
            )
        self.assertEqual((c_384_off.chunk_sz, c_384_off.max_ring_pages, c_384_off.sh_sub_chunk), (4096, 8, 0))
        self.assertEqual(spg_384_off, spg_384_on)  # 0 extra VMEM!
        c_256, _, _, _, _ = mk_b2.resolve_step_c_rpa_plan(
            rm_sh128_fp8, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, shared_group_size=128,
            has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False, pg_in_hbm=True,
        )
        self.assertEqual((c_256.chunk_sz, c_256.max_ring_pages, c_256.sh_sub_chunk), (4096, 8, 0))
        c_optout, _, _, _, _ = mk_b2.resolve_step_c_rpa_plan(
            rm_sh128_fp8 + ",shc4096", sliding_window=None, pages_per_seq=544, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=384, max_num_seqs=384, shared_group_size=128,
            has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=False, pg_in_hbm=True,
        )
        self.assertEqual(c_optout.chunk_sz, 4096)
        print("W125_ROUTING_CONTRACT_OK", flush=True)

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

        def _aot_imem(
            is_tp16: bool,
            B_a: int,
            pps_a: int,
            sh_g: int,
            fp8: bool,
            *,
            enable_w125: bool = True,
            live_rg: bool = False,
            pps_s: int | None = None,
            lhs_fp8: bool = False,
        ) -> float:
            tp = 16 if is_tp16 else 8
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = (5120 if is_tp16 else 10240) // 8
            phys_r = 128 if is_tp16 else 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            pfx = "tp16," if is_tp16 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            if live_rg:
                rm_f = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
                df_len = 3
            elif sh_g > 0:
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3 + max(1, B_a // sh_g)
            else:
                rm_f = f"{pfx}w8,ring4k,{'c8192' if is_tp16 else 'c4096'},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
                "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
                "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
                "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
                "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
                "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
                **({} if is_tp16 else {"SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1"}),
            }
            r_pair = B_a // n_ch
            wo_shape = (60, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (60, o_in, 8192)
            eff_pps_s = pps_a if pps_s is None else pps_s
            args_kn = (
                s((1,), jnp.int32),
                s((B_a // n_ch, 8192), jnp.float32),
                s((B_a, o_in), jnp.bfloat16),
                s((60, 4), jnp.int32),
                s((B_a,), jnp.int32),
                s((B_a * eff_pps_s,), jnp.int32),
                s((B_a * pps_a,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s(wo_shape, jnp.float8_e4m3fn),
                s((60, 8192, 2048), jnp.float8_e4m3fn),
                s((60, 8192, 256), jnp.bfloat16),
                s((60, e_loc, 512, 8192), jnp.uint32),
                s((60, e_loc, 16, 8192), jnp.bfloat16),
                s((60, e_loc, 512, 4096), jnp.uint32),
                s((60, e_loc, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn),
                s((60, 8192, qkv_c), jnp.float8_e4m3fn),
                s((60, 8192, o_in), jnp.float8_e4m3fn),
                s((60, 2, v_cols), jnp.float32),
                s((45, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_a, 2, 128), jnp.float32),
                s((60, 4), jnp.float32),
                s((60, 4, 512, 8192), jnp.uint32),
                s((60, 4, 16, 8192), jnp.bfloat16),
                s((60, 4, 512, 4096), jnp.uint32),
                s((60, 4, 16, 4096), jnp.bfloat16),
                s((60, 4, 4), jnp.int32),
            )
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            with mock.patch.object(
                rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", enable_w125
            ), mock.patch.dict(os.environ, env_a):
                comp = (
                    jax.jit(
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
                                swa_has_rope=True,
                                ful_has_rope=False,
                                rpa_mode_str_swa=rm_s,
                                rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=(not is_tp16),
                                kv_pack_bd4=is_tp16,
                                allow_large_b=(B_a >= 128),
                            )[:2],
                            mesh=mesh,
                            in_specs=(P(),) * len(args_kn),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .lower(*sh_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        def _aot_rpa_guard(
            rm_g: str,
            *,
            is_tp16: bool,
            B_g: int,
            pps_g: int,
            sw: int | None,
            enable_w125: bool,
            packed: bool = True,
        ) -> float:
            mesh = mesh16 if is_tp16 else mesh8
            o_in = 8192 // (16 if is_tp16 else 8)
            phys_r = (128 if is_tp16 else 256) if packed else 512
            q_shape = (1, B_g, 8, 2, 128) if (is_tp16 and packed) else (1, B_g, 16, 1, 128)
            args_g = (
                s(q_shape, jnp.bfloat16),
                s((B_g, 1, 4, 128), jnp.float8_e4m3fn),
                s((516, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
                s((B_g,), jnp.int32),
                s((B_g * pps_g,), jnp.int32),
                s((B_g + 1,), jnp.int32),
                s((B_g + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((B_g, o_in), jnp.bfloat16),
            )
            sh_g_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_g)
            with mock.patch.object(rpa_mod, "_ENABLE_W125_PG1_QUAD_SH_LEAN", enable_w125):
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda q_, km_, kvc_, kvl_, pg_, cq_, ckv_, dt_, gt_: rpa_mod.run_decode_fast_rpa(
                                q_, km_, None, kvc_, kvl_, pg_, cq_, ckv_, dt_,
                                sm_scale=128.0 ** -0.5, sliding_window=sw, k_scale=0.1, v_scale=0.1,
                                mode_str=rm_g, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                                gate=gt_, out_norm_eps=1e-5,
                                kv_pack_bd4=(is_tp16 and packed),
                                kv_pack_dense2=((not is_tp16) and packed),
                            )[0],
                            mesh=mesh,
                            in_specs=(P(),) * len(args_g),
                            out_specs=P(),
                            check_vma=False,
                        )
                    )
                    .lower(*sh_g_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        # 1. Target K=60 regimes: bounded IMEM delta (negative on SH_BD4_SH128_B384, SH_BD4_BF128, SH_D2_SH128!)
        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, live_rg, pps_s, lhs_fp8, max_add_kb in (
            ("tp16_exprg_b384_p544",  True,  384, 544, 0,   False, False, None, False, 75.0),
            ("tp8_exprg_b256_p544",   False, 256, 544, 0,   False, False, None, False, 75.0),
            ("tp16_sh128_b384_p544",  True,  384, 544, 128, True,  False, None, False, -50.0),
            ("tp16_bf128_b384_p544",  True,  384, 544, 128, False, False, None, False, 2.0),
            ("tp8_sh128_b384_p544",   False, 384, 544, 128, True,  False, None, False, 2.0),
            ("tp8_bf128_b384_p544",   False, 384, 544, 128, False, False, None, False, 15.0),
            ("tp8_bf64_b64_p544",     False, 64,  544, 64,  False, False, None, False, 2.0),
        ):
            im_off = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w125=False, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            im_on = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w125=True, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            add_kb = im_on - im_off
            print(
                f"W125_AOT {lbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={add_kb:+.1f}KB)",
                flush=True,
            )
            self.assertGreater(im_on, 0.0)
            self.assertLessEqual(
                add_kb, max_add_kb, f"{lbl}: expected IMEM delta <= {max_add_kb:+.1f}KB, got {add_kb:+.1f}KB"
            )

        # 2. Exact +0.0KB IMEM guards on LIVERG_BD4, LIVERG_D2, SH_D2_SH128_B256, and untouched SWA (TP=8 D2 BF64 B=64 promoted in w137)
        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, live_rg, pps_s, lhs_fp8 in (
            ("guard_tp16_liverg_b384", True,  384, 514, 0,   False, True,  68,   True),
            ("guard_tp8_liverg_b384",  False, 384, 514, 0,   False, True,  68,   False),
            ("guard_tp8_sh128_b256",   False, 256, 544, 128, True,  False, None, False),
        ):
            im_off = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w125=False, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            im_on = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w125=True, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            print(
                f"W125_GUARD {lbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{lbl}: expected exact +0.0KB guard")

        for glbl, rm_g, is_tp16, B_g, pps_g, sw, packed in (
            ("guard_tp8_swa_nobatch4", "w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", False, 64, 16, 2047, True),
            ("guard_tp16_swa_nobatch4", "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", True, 64, 16, 2047, True),
            ("guard_tp8_swa_u4flat", "w8,u4flat,c2048,q256,pbf16,batchfull,swanoz,noquest", False, 64, 16, 1535, False),
        ):
            im_off = _aot_rpa_guard(
                rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w125=False, packed=packed
            )
            im_on = _aot_rpa_guard(
                rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w125=True, packed=packed
            )
            print(
                f"W125_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
