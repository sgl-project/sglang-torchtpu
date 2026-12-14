"""Unit & AOT tests for Wave-134 (dec-rpa-w134):
- Pillar 1 (_ENABLE_W134_8QT_DFMAX, rpa_v3_decode_fast._sm_h1_d2m):
  Allow depth-first _fold128_max_df when _n_qt == 8 (TP=8 D2 BF16 shared256), cutting
  -1.0KB IMEM and -0.015..-0.018ms at strict 0-ULP while preserving _n_qt == 4.
- Pillar 2 (d2_kn_b128_lc_c4k_s4, b1_moe_b2_kernel.resolve_step_c_rpa_plan):
  Widen K>2 (not k2_fused) TP=8 D2 ring4k B=128 from LC (pps>=64) to pps>=16 (8K/1K..16K),
  promoting c=4096 s=3->4 g=4 (-0.340ms -2.90% g4k / -0.297ms -2.35% ring4k, +0.0KB IMEM, 0-ULP).
- Pillar 3 (bd4_8k_s4 & bd4_kn_lrg_c8k_s4, b1_moe_b2_kernel.resolve_step_c_rpa_plan):
  Widen K>2 (not k2_fused) TP=16 BD4 non-shared (sh_grp==0) B=128 to pps>=16 (8K/1K..16K),
  promoting c=8192 s=3->4 g=4 (-0.070..-0.382ms -0.75%..-3.70%, +0.0KB IMEM, 0-ULP) across
  both g4k and ring4k+c8192, preserving 1K (pps<16), B=384 guards, K=2, and explicit opt-outs.
"""

import dataclasses
import gc
import os
import unittest
from unittest import mock

import jax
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


class TestMuseW9DecRpaW134(unittest.TestCase):
    def test_w134_plan_contracts_and_guards(self):
        """Verify TP=8 D2 & TP=16 BD4 B=128 8K/1K..16K s=4 promotion and negative guards."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

        rm_16_rg = "tp16,w8,ring4k,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_16_g4k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        rm_8_rg = "w8,ring4k,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_g4k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        rm_16_sh128 = "tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. TP=16 BD4 B=128 8K/1K..16K (16 <= pps < 64) across both ring4k+c8192 and g4k
        for rm_i in (rm_16_rg, rm_16_g4k):
            for pps_i in (16, 23, 24, 40):
                c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
                    rm_i,
                    sliding_window=None,
                    pages_per_seq=pps_i,
                    phys_page_rows=128,
                    kv_pack_bd4=True,
                    b_tokens=128,
                    max_num_seqs=128,
                    allow_large_b=True,
                    world_size=16,
                    k2_fused=False,
                    pg_in_hbm=False,
                )
                self.assertTrue(ok and (not ob) and gv, (rm_i, pps_i, c, spg))
                self.assertEqual(
                    (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg),
                    ("ring4k", 8192, 4, 4, 64),
                    (rm_i, pps_i, c, spg),
                )

        # 2. TP=8 D2 B=128 8K/1K..16K (16 <= pps < 64) across both ring4k+c4096 and g4k
        for rm_i in (rm_8_rg, rm_8_g4k):
            for pps_i in (16, 24, 40):
                c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
                    rm_i,
                    sliding_window=None,
                    pages_per_seq=pps_i,
                    phys_page_rows=256,
                    kv_pack_dense2=True,
                    b_tokens=128,
                    max_num_seqs=128,
                    allow_large_b=True,
                    world_size=8,
                    k2_fused=False,
                    pg_in_hbm=False,
                )
                self.assertTrue(ok and (not ob) and gv, (rm_i, pps_i, c, spg))
                self.assertEqual(
                    (c.loop_kind, c.chunk_sz, c.num_slots, c.ring_group_size, spg),
                    ("ring4k", 4096, 4, 4, 32),
                    (rm_i, pps_i, c, spg),
                )

        # 3. Negative guards: K=2, s3/s2/c8192/c4k opt-outs, B=384 TP=8 D2, shared*
        for lbl, rm_g, b_g, pps_g, sh_g, d2_g, bd4_g, ws_g, k2_g, want in (
            ("tp16_ring_b128_k2_8k", rm_16_rg, 128, 24, 0, False, True, 16, True, ("ring4k", 8192, 4, 4)),
            ("tp16_g4k_b128_k2_8k", rm_16_g4k, 128, 24, 0, False, True, 16, True, ("ring4k", 8192, 4, 4)),
            ("tp16_ring_b128_opt_s3", f"{rm_16_rg},s3", 128, 24, 0, False, True, 16, False, ("ring4k", 8192, 3, 4)),
            ("tp16_g4k_b128_opt_s3", f"{rm_16_g4k},s3", 128, 24, 0, False, True, 16, False, ("ring4k", 8192, 3, 4)),
            ("tp16_g4k_b128_opt_c4k", f"{rm_16_g4k},c4k", 128, 24, 0, False, True, 16, False, ("ring4k", 4096, 3, 4)),
            ("tp8_ring_b128_k2_8k", rm_8_rg, 128, 24, 0, True, False, 8, True, ("ring4k", 4096, 3, 4)),
            ("tp8_g4k_b128_k2_8k", rm_8_g4k, 128, 24, 0, True, False, 8, True, ("ring4k", 4096, 3, 4)),
            ("tp8_g4k_b128_opt_s3", f"{rm_8_g4k},s3", 128, 24, 0, True, False, 8, False, ("ring4k", 4096, 3, 4)),
            ("tp8_g4k_b128_opt_c8k", f"{rm_8_g4k},c8192", 128, 24, 0, True, False, 8, False, ("ring4k", 8192, 3, 2)),
            ("tp8_g4k_b384_8k_guard", rm_8_g4k, 384, 24, 0, True, False, 8, False, ("ring4k", 4096, 3, 4)),
            ("tp16_sh128_b128_guard", rm_16_sh128, 128, 24, 128, False, True, 16, False, ("shared128", 4096, 4, 1)),
        ):
            cg, _, _, _, okg = mkb.resolve_step_c_rpa_plan(
                rm_g,
                sliding_window=None,
                pages_per_seq=pps_g,
                phys_page_rows=(128 if bd4_g else 256),
                kv_pack_dense2=d2_g,
                kv_pack_bd4=bd4_g,
                b_tokens=b_g,
                max_num_seqs=b_g,
                shared_group_size=sh_g,
                has_shared_prefix=(sh_g > 0),
                allow_large_b=(b_g >= 128),
                world_size=ws_g,
                k2_fused=k2_g,
                pg_in_hbm=False,
            )
            self.assertTrue(okg, lbl)
            self.assertEqual(
                (cg.loop_kind, cg.chunk_sz, cg.num_slots, cg.ring_group_size),
                want,
                (lbl, cg),
            )

    def test_w134_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity across 8-QT DFMax & D2/BD4 4-slot."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(13411)
        orig_parse = rpa_mod.parse_decode_fast_config
        self.assertTrue(bool(rpa_mod._ENABLE_W134_8QT_DFMAX))

        def _check_shared_8qt(lbl: str, *, b_sz: int, n_act: int, sh_grp: int, ns: int, rm: str):
            phys_r, pps, sh_pgs, chunk_sz, sub_chunk = 256, 24, 19, 8192, 2048
            tails = [0, 1, 137, 512, 1025, 4096]
            kvl = np.array(
                [sh_pgs * 512 + min(tails[i % len(tails)], (pps - sh_pgs) * 512) for i in range(b_sz)],
                dtype=np.int32,
            )
            kvl[n_act:] = 0
            pg_mat = np.zeros((b_sz, pps), dtype=np.int32)
            pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (
                sh_pgs + rng.permutation(b_sz * (pps - sh_pgs)).astype(np.int32)
            ).reshape(b_sz, pps - sh_pgs)
            pool = sh_pgs + b_sz * (pps - sh_pgs) + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(b_sz):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_pgs, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q = jnp.asarray(rng.standard_normal((1, b_sz, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sz, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((b_sz, 1024)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((b_sz - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(b_sz + 1, dtype=np.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, b_sz // sh_grp), dtype=np.int32)

            def _run(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W134_8QT_DFMAX", on):
                    with mock.patch.object(
                        rpa_mod,
                        "parse_decode_fast_config",
                        lambda *a, **kw: dataclasses.replace(
                            orig_parse(*a, **kw),
                            chunk_sz=chunk_sz,
                            max_ring_pages=16,
                            sh_sub_chunk=sub_chunk,
                            priv_group_size=2,
                            priv_blk_pages=16,
                            num_slots=ns,
                            shared_q_tile=512,
                        ),
                    ):
                        return rpa_mod.run_decode_fast_rpa(
                            q,
                            km,
                            None,
                            kvc,
                            jnp.asarray(kvl),
                            jnp.asarray(pg_mat.reshape(-1)),
                            cq,
                            ckv,
                            dt,
                            sm_scale=128.0 ** -0.5,
                            sliding_window=None,
                            k_scale=0.1,
                            v_scale=0.1,
                            mode_str=rm,
                            decode_query_size=1,
                            fused_out_pack=2,
                            prepared_inputs=True,
                            gate=gt,
                            out_norm_eps=1e-5,
                            kv_pack_bd4=False,
                            kv_pack_dense2=True,
                            shared_pages=sp,
                            interpret=ip_race,
                        )[0]

            ref = _run(False)
            new = _run(True)
            r_np = np.asarray(ref, dtype=np.float32)[:n_act]
            n_np = np.asarray(new, dtype=np.float32)[:n_act]
            ru = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16))[:n_act]
            nu = np.asarray(jax.lax.bitcast_convert_type(new, jnp.uint16))[:n_act]
            neq = int(np.sum(ru != nu))
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite")
            print(f"W134_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
            self.assertEqual(neq, 0)
            self.assertEqual(md, 0.0)

        _check_shared_8qt(
            "tp8_d2_bf256_b256_8qt_dfmax",
            b_sz=256,
            n_act=211,
            sh_grp=256,
            ns=3,
            rm="w8,c4096,shared256,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
        )
        _check_shared_8qt(
            "tp8_d2_bf128_b128_guard",
            b_sz=128,
            n_act=99,
            sh_grp=128,
            ns=5,
            rm="w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
        )

        # Pillar 2/3: TP=8 D2 (c=4096 s=4 vs s=3) and TP=16 BD4 (c=8192 s=4 vs s=3) ring4k 8K parity
        for lbl_rg, is_tp16, chunk_rg in (
            ("tp8_d2_lrg_8k_s4_vs_s3", False, 4096),
            ("tp16_bd4_lrg_8k_s4_vs_s3", True, 8192),
        ):
            b_rg, pps_rg = 16, 24
            lens_rg = [9216, 4097, 8192, 513, 12000, 1, 8193, 4096]
            kvl_rg = np.array([lens_rg[i % len(lens_rg)] for i in range(b_rg)], dtype=np.int32)
            pool_rg = b_rg * pps_rg + 16
            pg_rg = rng.permutation(pool_rg - 8)[: b_rg * pps_rg].astype(np.int32).reshape(b_rg, pps_rg)
            phys_rg = 128 if is_tp16 else 256
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_rg, phys_rg, 1, 4, 128), dtype=np.uint8)
            for s_i in range(b_rg):
                hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
                for p_i in range(pps_rg):
                    if p_i > hi_p:
                        kvc_u8[pg_rg[s_i, p_i]] = 0x7F
            kvc_rg = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_rg = jnp.asarray(
                rng.standard_normal((1, b_rg, 8, 1 if is_tp16 else 2, 128)) * 0.1, jnp.bfloat16
            )
            km_rg = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_rg = jnp.asarray(rng.standard_normal((b_rg, 512 if is_tp16 else 1024)) * 0.1, jnp.bfloat16)
            cq_rg = jnp.arange(b_rg + 1, dtype=np.int32)
            ckv_rg = jnp.arange(b_rg + 1, dtype=np.int32) * (pps_rg * 512)
            dt_rg = jnp.asarray([b_rg, b_rg, b_rg], dtype=np.int32)
            rm_rg = (
                "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
                if is_tp16
                else "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
            )

            def _run_rg(ns_rg: int):
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=chunk_rg,
                        max_ring_pages=chunk_rg // 512,
                        ring_group_size=4,
                        num_slots=ns_rg,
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
                        sm_scale=128.0 ** -0.5,
                        sliding_window=None,
                        k_scale=0.1,
                        v_scale=0.1,
                        mode_str=rm_rg,
                        decode_query_size=1,
                        fused_out_pack=2,
                        prepared_inputs=True,
                        gate=gt_rg,
                        out_norm_eps=1e-5,
                        kv_pack_bd4=is_tp16,
                        kv_pack_dense2=(not is_tp16),
                        shared_pages=None,
                        interpret=ip_race,
                    )[0]

            ref_rg = _run_rg(3)
            new_rg = _run_rg(4)
            ru_rg = np.asarray(jax.lax.bitcast_convert_type(ref_rg, jnp.uint16))
            nu_rg = np.asarray(jax.lax.bitcast_convert_type(new_rg, jnp.uint16))
            neq_rg = int(np.sum(ru_rg != nu_rg))
            md_rg = float(np.max(np.abs(np.asarray(ref_rg, jnp.float32) - np.asarray(new_rg, jnp.float32))))
            self.assertTrue(np.all(np.isfinite(np.asarray(new_rg, jnp.float32))))
            print(f"W134_INTERP {lbl_rg}: neq={neq_rg} max_abs={md_rg:.6g}", flush=True)
            self.assertEqual(neq_rg, 0)
            self.assertEqual(md_rg, 0.0)

    def test_w134_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for 8-QT DFMax IMEM cut, 8K s=4 caps, and +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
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

        def _aot_imem(
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            fp8: bool,
            *,
            enable_w134: bool,
            g4k_mode: bool = False,
        ) -> float:
            is_tp16 = tp == 16
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is_tp16 else 1280
            phys_r = 128 if is_tp16 else 256
            v_cols = (
                (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in)) + 127)
                // 128
            ) * 128
            pfx = "tp16," if is_tp16 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            if sh_g > 0:
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3 + max(1, b_a // sh_g)
            elif g4k_mode:
                rm_f = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
                df_len = 3
            else:
                rm_f = f"{pfx}w8,ring4k,{'c8192' if is_tp16 else 'c4096'},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
                "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if fp8 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
                "SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT": "1",
                "SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS": "1",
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
            r_pair = b_a // n_ch
            wo_shape = (62, 8192, 4096) if not is_tp16 else (62, o_in, 8192)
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
                s((62, 8192, 2048), jnp.float8_e4m3fn),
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
            with mock.patch.object(rpa_mod, "_ENABLE_W134_8QT_DFMAX", enable_w134), mock.patch.dict(
                os.environ, env_a
            ):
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
                    )
                    .lower(*sh_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
            gc.collect()
            jax.clear_caches()
            return im_kb

        for lbl, tp, b_a, pps_a, sh_g, fp8, max_d_kb in (
            ("TP8_SH_D2_BF256_B256", 8, 256, 544, 256, False, -0.5),
            ("TP8_SH_D2_BF128_B384_GUARD", 8, 384, 544, 128, False, 0.0),
            ("TP16_SH_BD4_SH256_B256_GUARD", 16, 256, 544, 256, True, 0.0),
        ):
            im_off = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w134=False)
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w134=True)
            d_kb = im_on - im_off
            print(f"W134_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
            self.assertLessEqual(d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB")

        for lbl, tp, b_a, pps_a, g4k_m, cap_kb in (
            ("TP8_LRG_D2_B128_8K_G4K", 8, 128, 24, True, 3660.0),
            ("TP8_LRG_D2_B128_8K_RING", 8, 128, 24, False, 3660.0),
            ("TP16_LRG_BD4_B128_8K_G4K", 16, 128, 24, True, 3470.0),
            ("TP16_LRG_BD4_B128_8K_RING", 16, 128, 24, False, 3470.0),
        ):
            im_kb = _aot_imem(tp, b_a, pps_a, 0, False, enable_w134=True, g4k_mode=g4k_m)
            print(f"W134_AOT {lbl}: {im_kb:.1f}KB <= {cap_kb:.1f}KB", flush=True)
            self.assertLessEqual(im_kb, cap_kb, f"{lbl}: {im_kb:.1f}KB > {cap_kb:.1f}KB")


if __name__ == "__main__":
    unittest.main()
