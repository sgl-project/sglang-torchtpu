"""Unit tests for dec-rpa-w115 (STRICT 0-ULP Pair-QT K/V-Split in rpa_v3_decode_fast.py):
- Part 1: TP=8 D2 shfp8 shared128/256 (B<=384) @pl.loop pair-QT 2x-unrolled K/V-split.
- Part 2: TP=8 D2 BF16 shared128/256 (B<=384) @pl.loop pair-QT K/V-split (-60KB IMEM).
- Part 3: TP=16 BD4 BF16 shared128/256 (B<=384) @pl.loop pair-QT 2x-unrolled K/V-split (-108KB IMEM).
- Part 4a: TP=16 BD4 shfp8 shared64 B=64 (c<=4096 w111 regime) 2-half K/V-split (-3.5%..-6.1%).
- Part 4b: TP=16 BD4 shfp8 shared128 (B<=384) 2x32 pair-QT K/V-split (preserves shared256 & B=512).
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


class TestMuseDecRpaW115(unittest.TestCase):
    """Verify w115 strict 0-ULP race-detected Interpret parity and K=60 TPU7x AOT VMEM/IMEM."""

    def test_w115_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests for all 5 paths."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261150)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            fp8: bool,
            B: int,
            n_act: int,
            pps: int,
            sh_pgs: int,
            ref_sh_grp: int,
            new_sh_grp: int,
            chunk_sz: int,
            sub_chunk: int,
            ns: int,
            ref_q_tile: int = 512,
            new_q_tile: int = 512,
        ):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            fp8_tok = "shfp8," if fp8 else ""
            tails = [0, 1, 137, 512, 1025, 4096]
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

            def _run(sh_grp: int, q_tile: int):
                rm = f"{pfx}w8,c4096,shared{sh_grp},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                sp = jnp.asarray([sh_pgs] * max(1, B // sh_grp), dtype=jnp.int32)
                mrp = chunk_sz // 512
                pg = 2
                pbp = 32 if is_tp16 else 16
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=chunk_sz,
                        max_ring_pages=mrp,
                        sh_sub_chunk=sub_chunk,
                        priv_group_size=pg,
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
                    )[0]

            o_ref = _run(ref_sh_grp, ref_q_tile)
            o_new = _run(new_sh_grp, new_q_tile)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            u_ref = np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite output")
            print(f"W115_INTERP {lbl}: neq={neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # Part 1: TP=8 D2 SHFP8 shared128 (full 16p chunks + 3p odd tail, partial n_act=98 -> 1 full pair + 1 half pair!)
        _check_0ulp(
            "p1_tp8_d2_shfp8_sh128_part98_tail35",
            is_tp16=False, fp8=True, B=128, n_act=98, pps=56, sh_pgs=35,
            ref_sh_grp=64, new_sh_grp=128, chunk_sz=8192, sub_chunk=2048, ns=3,
            ref_q_tile=1024, new_q_tile=1024,
        )
        # Part 2: TP=8 D2 BF16 shared128 (full 16p chunks + 3p odd tail, partial n_act=98 -> 1 full pair + 1 half pair!)
        _check_0ulp(
            "p2_tp8_d2_bf16_sh128_part98_tail35",
            is_tp16=False, fp8=False, B=128, n_act=98, pps=56, sh_pgs=35,
            ref_sh_grp=64, new_sh_grp=128, chunk_sz=8192, sub_chunk=2048, ns=3,
            ref_q_tile=512, new_q_tile=512,
        )
        # Part 3: TP=16 BD4 BF16 shared128 (full 16p chunks + 3p odd tail, partial n_act=98 -> 1 full pair + 1 half pair!)
        _check_0ulp(
            "p3_tp16_bd4_bf16_sh128_part98_tail35",
            is_tp16=True, fp8=False, B=128, n_act=98, pps=56, sh_pgs=35,
            ref_sh_grp=64, new_sh_grp=128, chunk_sz=8192, sub_chunk=2048, ns=3,
            ref_q_tile=512, new_q_tile=512,
        )
        # Part 4a: TP=16 BD4 SHFP8 shared64 B=64 c=4096 (both full n_act=62 & 1-half partial n_act=24, 19p = 2x8p + 3p tail!)
        # ref_q_tile=256 causes q.shape[0](1024) > shared_q_tile*2(512) -> exercises exact BASE fallback!
        _check_0ulp(
            "p4a_tp16_bd4_shfp8_sh64_b64_full62_tail19",
            is_tp16=True, fp8=True, B=64, n_act=62, pps=40, sh_pgs=19,
            ref_sh_grp=64, new_sh_grp=64, chunk_sz=4096, sub_chunk=0, ns=3,
            ref_q_tile=256, new_q_tile=512,
        )
        _check_0ulp(
            "p4a_tp16_bd4_shfp8_sh64_b64_part24_tail19",
            is_tp16=True, fp8=True, B=64, n_act=24, pps=40, sh_pgs=19,
            ref_sh_grp=64, new_sh_grp=64, chunk_sz=4096, sub_chunk=0, ns=3,
            ref_q_tile=256, new_q_tile=512,
        )
        # Part 4b: TP=16 BD4 SHFP8 shared128 c=4096 (2x8p + 3p odd tail, partial n_act=98 -> 1 full 2x32 pair + 1 half 1x32!)
        _check_0ulp(
            "p4b_tp16_bd4_shfp8_sh128_part98_tail19",
            is_tp16=True, fp8=True, B=128, n_act=98, pps=40, sh_pgs=19,
            ref_sh_grp=64, new_sh_grp=128, chunk_sz=4096, sub_chunk=0, ns=3,
            ref_q_tile=512, new_q_tile=512,
        )

    def test_w115_k60_aot_and_guards(self):
        """K=60 TPU7x AOT VMEM (<=63.94 MiB) & IMEM cap verification across all 4 parts + guards."""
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

        def _aot(lbl: str, is_tp16: bool, B_a: int, pps_a: int, sh_g: int, fp8: bool, im_cap: float):
            tp = 16 if is_tp16 else 8
            mesh = mesh16 if is_tp16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = (5120 if is_tp16 else 10240) // 8
            phys_r = 128 if is_tp16 else 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            pfx = "tp16," if is_tp16 else ""
            fp8_tok = "shfp8," if fp8 else ""
            rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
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
            with mock.patch.dict(os.environ, env_a):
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
            print(f"W115_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, im_cap in (
            # Part 1: TP=8 D2 SHFP8 shared128/256
            ("p1_tp8_sh128_b128_p544", False, 128, 544, 128, True,  6250.0),
            ("p1_tp8_sh256_b256_p544", False, 256, 544, 256, True,  5700.0),
            ("p1_tp8_sh128_b384_p544", False, 384, 544, 128, True,  5300.0),
            # Part 2: TP=8 D2 BF16 shared128/256 (-60KB IMEM!)
            ("p2_tp8_bf128_b128_p544", False, 128, 544, 128, False, 5450.0),
            ("p2_tp8_bf256_b256_p544", False, 256, 544, 256, False, 4900.0),
            ("p2_tp8_bf128_b384_p544", False, 384, 544, 128, False, 4550.0),
            # Part 3: TP=16 BD4 BF16 shared128/256
            ("p3_tp16_bf128_b128_p544", True, 128, 544, 128, False, 4550.0),
            ("p3_tp16_bf128_b256_p544", True, 256, 544, 128, False, 4950.0),
            ("p3_tp16_bf256_b256_p544", True, 256, 544, 256, False, 4850.0),
            ("p3_tp16_bf128_b384_p544", True, 384, 544, 128, False, 4750.0),
            # Part 4a: TP=16 BD4 SHFP8 shared64 B=64 c=4096 (+ p128 c=8192 guard)
            ("p4a_tp16_sh64_b64_p544",  True, 64,  544, 64,  True,  5400.0),
            ("p4a_guard_sh64_b64_p128", True, 64,  128, 64,  True,  5350.0),
            # Part 4b: TP=16 BD4 SHFP8 shared128 (+ shared256 VMEM-safe guard)
            ("p4b_tp16_sh128_b128_p544", True, 128, 544, 128, True, 4800.0),
            ("p4b_tp16_sh128_b256_p544", True, 256, 544, 128, True, 5200.0),
            ("p4b_tp16_sh128_b384_p544", True, 384, 544, 128, True, 5100.0),
            ("p4b_guard_sh256_b256",     True, 256, 544, 256, True, 4950.0),
        ):
            _aot(lbl, is_tp16, B_a, pps_a, sh_g, fp8, im_cap)


if __name__ == "__main__":
    unittest.main()
