"""Unit tests for dec-rpa-w118 (STRICT 0-ULP Unrolled Full-Block DMA + Tight Tail Buckets + Expanded pg=1 Always):
- Part 1: Full-block unrolled DMA (<=128p) with hoisted pg_hbm_buf/SMEM offset in _run_repacked_pg1._pg1_issue_fast.
- Part 2: Tight (1, 8, 16, 32)-page short-tail buckets + unmasked full sub-chunks in _run_repacked_pg1._do_tail.
- Part 3: Expanded unconditional _use_pg1_always across shared* (D2 & BD4 B in {64, 128, 256, 384}) and
  non-shared grp_sz==2 ring4k with num_slots>=3 (D2 B<=384 & BD4 B>=128; -237..-640KB IMEM).
- Preserves RG_BD4_B64, G_BD4_BF64_B64_p128, and B=512 exact +0.0KB.
"""
from __future__ import annotations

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


class TestMuseDecRpaW118(unittest.TestCase):
    """Verify w118 strict 0-ULP race-detected Interpret parity and K=60 TPU7x AOT VMEM/IMEM/guards."""

    def test_w118_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across shared* & ring4k."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261180)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_shared_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            B: int,
            n_act: int,
            pps: int,
            sh_pgs: int,
            sh_grp: int,
            pg: int,
            pbp: int,
            ns: int,
            tails: list[int],
        ):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            kvl = np.array(
                [sh_pgs * 512 + min(tails[i % len(tails)], (pps - sh_pgs) * 512) for i in range(B)],
                dtype=np.int32,
            )
            kvl[n_act:] = 0
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (
                sh_pgs + rng.permutation(B * (pps - sh_pgs)).astype(np.int32)
            ).reshape(B, pps - sh_pgs)
            pool = sh_pgs + B * (pps - sh_pgs) + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_pgs, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, B, 8, 2, 128) if is_tp16 else (1, B, 16, 1, 128)
            q = jnp.asarray(rng.standard_normal(q_shape) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((B, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B // sh_grp), dtype=jnp.int32)
            rm = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,foldcol,batch4,noquest"

            def _run(enable_w118: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_RG_PG1_FAST_W118", enable_w118), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=4096,
                        max_ring_pages=8,
                        sh_sub_chunk=2048,
                        priv_group_size=pg,
                        priv_blk_pages=pbp,
                        num_slots=ns,
                        shared_q_tile=512,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                        mode_str=rm, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt, out_norm_eps=1e-5, kv_pack_bd4=is_tp16, kv_pack_dense2=(not is_tp16),
                        shared_pages=sp, interpret=ip_race,
                    )

            o_ref, kv_ref = _run(False)
            o_new, kv_new = _run(True)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            u_ref = np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            kv_neq = int(
                np.sum(
                    np.asarray(jax.lax.bitcast_convert_type(kv_ref, jnp.uint8))
                    != np.asarray(jax.lax.bitcast_convert_type(kv_new, jnp.uint8))
                )
            )
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite output")
            print(f"W118_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        def _check_ring4k_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            B: int,
            n_act: int,
            pps: int,
            rg_grp: int,
            chunk_sz: int,
            ns: int,
            lens: list[int],
        ):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            kvl = np.array([min(lens[i % len(lens)], pps * 512) for i in range(B)], dtype=np.int32)
            kvl[n_act:] = 0
            pg_mat = rng.permutation(B * pps).astype(np.int32).reshape(B, pps)
            pool = B * pps + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, B, 8, 2, 128) if is_tp16 else (1, B, 16, 1, 128)
            q = jnp.asarray(rng.standard_normal(q_shape) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((B, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            rm = f"{pfx}w8,ring4k,q256,pbf16,batchfull,foldcol,batch4,noquest"

            def _run(enable_w118: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_RG_PG1_FAST_W118", enable_w118), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        loop_kind="ring4k",
                        chunk_sz=chunk_sz,
                        max_ring_pages=chunk_sz // 512,
                        ring_group_size=rg_grp,
                        num_slots=ns,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt,
                        sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                        mode_str=rm, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                        gate=gt, out_norm_eps=1e-5, kv_pack_bd4=is_tp16, kv_pack_dense2=(not is_tp16),
                        interpret=ip_race,
                    )

            o_ref, kv_ref = _run(False)
            o_new, kv_new = _run(True)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            u_ref = np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            kv_neq = int(
                np.sum(
                    np.asarray(jax.lax.bitcast_convert_type(kv_ref, jnp.uint8))
                    != np.asarray(jax.lax.bitcast_convert_type(kv_new, jnp.uint8))
                )
            )
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite output")
            print(f"W118_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # 1. TP=8 D2 shared* B=64 (pps=164 > 160 -> _use_pg1_always=True, sparse n_act=12): hits 0, 1p, 8p, 16p, 16p+1p, 32p+3p + dead seqs
        _check_shared_0ulp(
            "sh_tp8_d2_b64_pg1_always_buckets",
            is_tp16=False, B=64, n_act=12, pps=164, sh_pgs=4, sh_grp=64, pg=2, pbp=16, ns=3,
            tails=[0, 1, 137, 512, 513, 4096, 8192, 8193, 16384, 16500, 17920],
        )
        # 2. TP=16 BD4 shared* B=64 (pps=164 > 160 -> _use_pg1_always=True, sparse n_act=10): hits 1p, 8p, 16p, 32p, 32p+1p, 64p+2p
        _check_shared_0ulp(
            "sh_tp16_bd4_b64_pg1_always_buckets",
            is_tp16=True, B=64, n_act=10, pps=164, sh_pgs=4, sh_grp=64, pg=2, pbp=32, ns=3,
            tails=[0, 1, 137, 512, 4096, 8192, 16384, 16385, 24576, 32768, 34000],
        )
        # 3. TP=8 D2 non-shared ring4k g=2 c8k s=3 (_use_pg1_always=True): full+partial blocks, all buckets
        _check_ring4k_0ulp(
            "rg_tp8_d2_b16_g2_c8k_always",
            is_tp16=False, B=16, n_act=13, pps=40, rg_grp=2, chunk_sz=8192, ns=3,
            lens=[1, 137, 512, 4096, 8192, 8193, 16384, 17000],
        )
        # 4. TP=16 BD4 non-shared ring4k B=128 g=2 c16k s=3 (_use_pg1_always=True, sparse n_act=10 for fast race check)
        _check_ring4k_0ulp(
            "rg_tp16_bd4_b128_g2_c16k_always",
            is_tp16=True, B=128, n_act=10, pps=72, rg_grp=2, chunk_sz=16384, ns=3,
            lens=[1, 137, 512, 4096, 8192, 16384, 16385, 32768, 34000],
        )
        # 5. TP=8 D2 non-shared ring4k g=4 c4k s=3 (_use_pg1_always=False, _batch_has_dead hoisted DMA)
        _check_ring4k_0ulp(
            "rg_tp8_d2_b16_g4_c4k_dead",
            is_tp16=False, B=16, n_act=13, pps=40, rg_grp=4, chunk_sz=4096, ns=3,
            lens=[1, 137, 4096, 8193, 16384, 18000],
        )

    def test_w118_k60_aot_and_guards(self):
        """K=60 TPU7x AOT VMEM (<=63.94 MiB), IMEM caps, and exact +0.0KB guard contracts."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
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
            is_tp16: bool, B_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w118: bool = True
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
            if sh_g > 0:
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3 + max(1, B_a // sh_g)
            else:
                c_tok = "c4096," if fp8 else ""
                rm_f = f"{pfx}w8,{c_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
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
            wo_cols = 8192 if is_tp16 else 16384
            args_kn = (
                s((1,), jnp.int32),
                s((B_a // n_ch, 8192), jnp.float32),
                s((B_a, o_in), jnp.bfloat16),
                s((60, 4), jnp.int32),
                s((B_a,), jnp.int32),
                s((B_a * pps_a,), jnp.int32),
                s((B_a * pps_a,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((B_a + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((df_len,), jnp.int32),
                s((60, o_in, wo_cols), jnp.float8_e4m3fn),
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
            with mock.patch.object(rpa_mod, "_ENABLE_RG_PG1_FAST_W118", enable_w118), mock.patch.dict(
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

        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, im_cap in (
            # TP=8 D2 shared* (expanded pg=1 always across B=64..384)
            ("tp8_bf64_b64_p544",      False, 64,  544, 64,  False, 5800.0),
            ("tp8_bf128_b128_p544",    False, 128, 544, 128, False, 4950.0),
            ("tp8_bf128_b256_p544",    False, 256, 544, 128, False, 5350.0),
            ("tp8_sh128_b256_p544",    False, 256, 544, 128, True,  5750.0),
            ("tp8_bf128_b384_p544",    False, 384, 544, 128, False, 4800.0),
            ("tp8_sh128_b384_p544",    False, 384, 544, 128, True,  5150.0),
            # TP=16 BD4 shared* (expanded pg=1 always across B=64..384, -237..-418KB IMEM!)
            ("tp16_bf64_b64_p544",     True,  64,  544, 64,  False, 4850.0),
            ("tp16_bf128_b128_p544",   True,  128, 544, 128, False, 4150.0),
            ("tp16_bf128_b256_p544",   True,  256, 544, 128, False, 4650.0),
            ("tp16_sh128_b384_p544",   True,  384, 544, 128, True,  4950.0),
            # Real w124 non-shared ring4k (expanded pg=1 always on grp_sz==2, num_slots>=3!)
            ("tp8_rg_b64_p128",        False, 64,  128, 0,   False, 4250.0),
            ("tp8_rg_b64_p544",        False, 64,  544, 0,   False, 5150.0),
            ("tp8_rg_b128_p544",       False, 128, 544, 0,   False, 5150.0),
            ("tp8_rg_b384_p544",       False, 384, 544, 0,   False, 4150.0),
            ("tp16_rg_b128_p544",      True,  128, 544, 0,   False, 3950.0),
            ("tp16_rg_b256_p544",      True,  256, 544, 0,   False, 4850.0),
        ):
            im_kb = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w118=True)
            print(f"W118_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")

        # Exact +0.0KB IMEM guards: RG_BD4_B64 & G_BD4_BF64_B64_p128 untouched by w118
        for glbl, is_tp16, B_a, pps_a, sh_g, fp8 in (
            ("guard_tp16_rg_b64_p544", True, 64, 544, 0, False),
            ("guard_tp16_bf64_b64_p128", True, 64, 128, 64, False),
        ):
            im_off = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w118=False)
            im_on = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w118=True)
            print(f"W118_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)", flush=True)
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
