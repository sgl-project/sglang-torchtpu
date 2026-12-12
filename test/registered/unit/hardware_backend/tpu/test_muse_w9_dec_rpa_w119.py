"""Unit tests for dec-rpa-w119 (STRICT 0-ULP c16k Shared-Prefix + u32 Hoisted-Offset DMA + Unified 4-QT Fast Tail):
- Promotes chunk_sz=8192 -> 16384 (max_ring_pages=32, 0 extra VMEM since bkv_slot_pages>=32,
  preserving sh_sub_chunk=2048 for STRICT 0-ULP!) across 8 TPU7x-proven K>2 regimes:
  * TP=8 D2: SH128 B=128/256/384, SH256 B=256, BF128 B=256/384 (-129..-290KB IMEM).
  * TP=16 BD4: BF128 B=256/384 (-65KB IMEM).
- Pairs c16k with u32 hoisted-offset unrolled full-block shared DMA + 4x-unrolled tail DMA,
  @pl.loop(0, ahead_sh) init prefetch, and unified 4-QT sub-chunked tails in _blk_pl_4qt_m,
  _bp_d2_m4, and _bpb_bd4_m4 (gated by _ENABLE_SH_C16K_W119 = True).
- Preserves all non-target regimes (shared64, D2 BF128 B=128, D2 BF256, BD4 BF128 B=128,
  BD4 BF256, BD4 SH128/SH256, K=2, B=64/512, explicit opt-outs) at exact +0.0KB IMEM.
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


class TestMuseDecRpaW119(unittest.TestCase):
    """Verify w119 strict 0-ULP race-detected Interpret parity, planner contracts, and K=60 TPU7x AOT."""

    def test_w119_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across all 3 4-QT tail paths."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261190)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_c16k_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            fp8: bool,
            B: int,
            n_act: int,
            pps: int,
            sh_pgs: int,
            sh_grp: int,
            ns: int,
            q_tile: int,
        ):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            fp8_tok = "shfp8," if fp8 else ""
            tails = [0, 1, 137, 512, 1025, 2048]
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
            ckv = jnp.arange(B + 1, dtype=np.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B // sh_grp), dtype=jnp.int32)
            rm = f"{pfx}w8,c4096,shared{sh_grp},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

            def _run(enable_w119: bool):
                c_sz = 16384 if enable_w119 else 8192
                mrp = 32 if enable_w119 else 16
                pbp = 32 if is_tp16 else 16
                with mock.patch.object(rpa_mod, "_ENABLE_SH_C16K_W119", enable_w119), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=c_sz,
                        max_ring_pages=mrp,
                        sh_sub_chunk=2048,
                        priv_group_size=2,
                        priv_blk_pages=pbp,
                        num_slots=ns,
                        shared_q_tile=q_tile,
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
                        kv_pack_bd4=is_tp16,
                        kv_pack_dense2=(not is_tp16),
                        shared_pages=sp,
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
            print(f"W119_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # 1. TP=8 D2 SHFP8 shared128: partial batch + full 32p + 20p unified 4-QT + 3p masked remainder
        _check_c16k_0ulp(
            "d2_sh128_part98_p55",
            is_tp16=False, fp8=True, B=128, n_act=98, pps=60, sh_pgs=55, sh_grp=128, ns=3, q_tile=1024,
        )
        # 2. TP=8 D2 SHFP8 shared128: full batch + 32p + 3p (n_sub_cur == 0 skip + masked remainder)
        _check_c16k_0ulp(
            "d2_sh128_full128_p35",
            is_tp16=False, fp8=True, B=128, n_act=128, pps=40, sh_pgs=35, sh_grp=128, ns=3, q_tile=1024,
        )
        # 3. TP=8 D2 SHFP8 shared128: full batch + 32p + 20p (rem_v_t == 0 exact 4p multiple)
        _check_c16k_0ulp(
            "d2_sh128_full128_p52",
            is_tp16=False, fp8=True, B=128, n_act=128, pps=56, sh_pgs=52, sh_grp=128, ns=3, q_tile=1024,
        )
        # 4. TP=8 D2 BF16 shared128 B=256: group 0 full 4-QT + group 1 partial + 20p unified + 3p _pg_lp
        _check_c16k_0ulp(
            "d2_bf128_b256_part222_p55",
            is_tp16=False, fp8=False, B=256, n_act=222, pps=60, sh_pgs=55, sh_grp=128, ns=3, q_tile=512,
        )
        # 5. TP=16 BD4 BF16 shared128 B=256: group 0 full 4x32 + group 1 partial + 20p unified + 3p _pg_lp
        _check_c16k_0ulp(
            "bd4_bf128_b256_part226_p55",
            is_tp16=True, fp8=False, B=256, n_act=226, pps=60, sh_pgs=55, sh_grp=128, ns=4, q_tile=512,
        )
        # 6. TP=16 BD4 BF16 shared128 B=256: _ns_b4 == 0 skip + partial batch + 3p _pg_lp
        _check_c16k_0ulp(
            "bd4_bf128_b256_part98_p35",
            is_tp16=True, fp8=False, B=256, n_act=98, pps=40, sh_pgs=35, sh_grp=128, ns=4, q_tile=512,
        )

    def test_w119_k60_aot_and_guards(self):
        """Planner contracts, kill-switch/opt-out/negative guards, K=60 TPU7x AOT VMEM/IMEM, and exact +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_8_bf128 = "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_sh128 = "w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_bf256 = rm_8_bf128.replace("shared128", "shared256")
        rm_8_sh256 = rm_8_sh128.replace("shared128", "shared256")
        rm_8_sh64 = rm_8_sh128.replace("shared128", "shared64")
        rm_16_bf128 = "tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_16_bf256 = rm_16_bf128.replace("shared128", "shared256")
        rm_16_sh128 = "tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Planner contract & opt-out/negative guard matrix
        for lbl, rm, bd4, d2, ws, B_c, sh_c, pps, k2, want in (
            # 8 promoted regimes -> c=16384, max_ring_pages=32, sh_sub_chunk=2048, 0 extra bkv_slot_pages
            ("p_d2_sh128_b128",   rm_8_sh128,  False, True,  8,  128, 128, 544, False, (16384, 32, 5, 2, 16, 2048, 32)),
            ("p_d2_sh128_b256",   rm_8_sh128,  False, True,  8,  256, 128, 544, False, (16384, 32, 3, 2, 16, 2048, 32)),
            ("p_d2_sh128_b384",   rm_8_sh128,  False, True,  8,  384, 128, 544, False, (16384, 32, 3, 2, 16, 2048, 32)),
            ("p_d2_sh256_b256",   rm_8_sh256,  False, True,  8,  256, 256, 544, False, (16384, 32, 3, 2, 16, 2048, 32)),
            ("p_d2_bf128_b256",   rm_8_bf128,  False, True,  8,  256, 128, 544, False, (16384, 32, 3, 2, 16, 2048, 32)),
            ("p_d2_bf128_b384",   rm_8_bf128,  False, True,  8,  384, 128, 544, False, (16384, 32, 3, 2, 16, 2048, 32)),
            ("p_bd4_bf128_b256",  rm_16_bf128, True,  False, 16, 256, 128, 544, False, (16384, 32, 4, 2, 32, 2048, 64)),
            ("p_bd4_bf128_b384",  rm_16_bf128, True,  False, 16, 384, 128, 544, False, (16384, 32, 4, 2, 32, 2048, 64)),
            # Explicit opt-outs & negative guards (MUST stay <= 8192)
            ("opt_d2_c8192",      f"{rm_8_sh128},c8192",   False, True,  8,  256, 128, 544, False, (8192, 16, 3, 2, 16, 2048, 32)),
            ("opt_d2_shc4096",    f"{rm_8_sh128},shc4096", False, True,  8,  256, 128, 544, False, (4096, 8,  4, 1, 0,  2048, 8)),
            ("opt_bd4_c8192",     f"{rm_16_bf128},c8192",  True,  False, 16, 256, 128, 544, False, (8192, 16, 4, 2, 32, 2048, 64)),
            ("opt_bd4_privg4",    f"{rm_16_bf128},privg4", True,  False, 16, 256, 128, 544, False, (8192, 16, 3, 4, 8,  2048, 32)),
            ("opt_bd4_shsub1k",   f"{rm_16_bf128},shsub1k", True, False, 16, 256, 128, 544, False, (8192, 16, 4, 2, 32, 1024, 64)),
            ("g_d2_bf128_b128",   rm_8_bf128,  False, True,  8,  128, 128, 544, False, (8192, 16, 5, 2, 16, 2048, 32)),
            ("g_d2_bf256_b256",   rm_8_bf256,  False, True,  8,  256, 256, 544, False, (8192, 16, 3, 2, 16, 2048, 32)),
            ("g_d2_sh64_b128",    rm_8_sh64,   False, True,  8,  128, 64,  544, False, (4096, 8,  5, 2, 16, 2048, 32)),
            ("g_d2_sh128_k2",     rm_8_sh128,  False, True,  8,  256, 128, 544, True,  (8192, 16, 3, 2, 8,  2048, 16)),
            ("g_bd4_bf128_b128",  rm_16_bf128, True,  False, 16, 128, 128, 544, False, (8192, 16, 4, 2, 32, 2048, 64)),
            ("g_bd4_bf256_b256",  rm_16_bf256, True,  False, 16, 256, 256, 544, False, (8192, 16, 4, 2, 32, 1024, 64)),
            ("g_bd4_sh128_b384",  rm_16_sh128, True,  False, 16, 384, 128, 544, False, (4096, 8,  4, 2, 32, 0,    64)),
            ("g_bd4_bf128_b512",  rm_16_bf128, True,  False, 16, 512, 128, 544, False, (8192, 16, 3, 1, 0,  1024, 16)),
        ):
            with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1"}):
                c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                    rm,
                    sliding_window=None,
                    pages_per_seq=pps,
                    phys_page_rows=(128 if bd4 else 256),
                    kv_pack_bd4=bd4,
                    kv_pack_dense2=d2,
                    b_tokens=B_c,
                    max_num_seqs=B_c,
                    shared_group_size=sh_c,
                    has_shared_prefix=True,
                    allow_large_b=(B_c >= 128),
                    world_size=ws,
                    k2_fused=k2,
                )
            self.assertTrue(ok, lbl)
            got = (c.chunk_sz, c.max_ring_pages, c.num_slots, c.priv_group_size, c.priv_blk_pages, c.sh_sub_chunk, spg)
            self.assertEqual(got, want, f"{lbl}: got={got} want={want}")

        # Kill-switch verification: _ENABLE_SH_C16K_W119=False reverts c=16384 -> 8192 cleanly
        with mock.patch.object(rpa_mod, "_ENABLE_SH_C16K_W119", False), mock.patch.dict(
            os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1"}
        ):
            for lbl, rm, bd4, d2, ws, B_c, sh_c in (
                ("ks_d2_sh128_b256", rm_8_sh128, False, True, 8, 256, 128),
                ("ks_bd4_bf128_b256", rm_16_bf128, True, False, 16, 256, 128),
            ):
                c_ks, _, _, _, ok_ks = mkb.resolve_step_c_rpa_plan(
                    rm,
                    sliding_window=None,
                    pages_per_seq=544,
                    phys_page_rows=(128 if bd4 else 256),
                    kv_pack_bd4=bd4,
                    kv_pack_dense2=d2,
                    b_tokens=B_c,
                    max_num_seqs=B_c,
                    shared_group_size=sh_c,
                    has_shared_prefix=True,
                    allow_large_b=True,
                    world_size=ws,
                    k2_fused=False,
                )
                self.assertTrue(ok_ks, lbl)
                self.assertEqual((c_ks.chunk_sz, c_ks.max_ring_pages), (8192, 16), f"{lbl}: {c_ks}")

        # 2. K=60 TPU7x AOT VMEM (<=63.94 MiB), IMEM caps, and exact +0.0KB guard contracts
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
            is_tp16: bool, B_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w119: bool = True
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
            fp8_tok = "shfp8," if fp8 else ""
            rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + max(1, B_a // sh_g)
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
            with mock.patch.object(rpa_mod, "_ENABLE_SH_C16K_W119", enable_w119), mock.patch.dict(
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
            ("tp8_sh128_b128_p544",  False, 128, 544, 128, True,  5700.0),
            ("tp8_sh128_b256_p544",  False, 256, 544, 128, True,  5450.0),
            ("tp8_sh128_b384_p544",  False, 384, 544, 128, True,  5050.0),
            ("tp8_sh256_b256_p544",  False, 256, 544, 256, True,  5500.0),
            ("tp8_bf128_b256_p544",  False, 256, 544, 128, False, 5200.0),
            ("tp8_bf128_b384_p544",  False, 384, 544, 128, False, 4850.0),
            ("tp16_bf128_b256_p544", True,  256, 544, 128, False, 4800.0),
            ("tp16_bf128_b384_p544", True,  384, 544, 128, False, 4650.0),
        ):
            im_kb = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w119=True)
            print(f"W119_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")

        # Exact +0.0KB IMEM guards: non-promoted regimes untouched by w119
        for glbl, is_tp16, B_a, pps_a, sh_g, fp8 in (
            ("guard_tp8_sh64_b128",   False, 128, 544, 64,  True),
            ("guard_tp8_bf128_b128",  False, 128, 544, 128, False),
            ("guard_tp8_bf256_b256",  False, 256, 544, 256, False),
            ("guard_tp16_bf128_b128", True,  128, 544, 128, False),
            ("guard_tp16_bf256_b256", True,  256, 544, 256, False),
            ("guard_tp16_sh128_b384", True,  384, 544, 128, True),
        ):
            im_off = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w119=False)
            im_on = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w119=True)
            print(f"W119_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)", flush=True)
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
