"""Unit tests for dec-rpa-w114 (#23315 approved under #22526/#22839):
TP=16 BD4 BF16 (K>2, not k2_fused) online-softmax sh_sub_chunk associativity:
- Part A: shared128 B in (128, 256, 384) -> sh_sub_chunk=2048 (-18..-19KB IMEM, -1.5%..-2.9% SH480P).
- Part B: shared64 B=64 pps>160 (w109 pg=2/pbp=32/s=3 regime) -> sh_sub_chunk=4096 (-2.1%..-5.5% 8/8).
Preserves shared64 B=64 pps<=160, shared64 B>=128, shared256, SHFP8, K=2, TP=8, B=512, and explicit opt-outs.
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


class TestMuseDecRpaW114(unittest.TestCase):
    """Verify w114 planner contracts, opt-outs, K=60 TPU7x AOT, and race-checked Interpret parity."""

    def test_w114_guards_and_k60_aot(self):
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_16_bf64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_16_bf128 = rm_16_bf64.replace("shared64", "shared128")
        rm_16_bf256 = rm_16_bf64.replace("shared64", "shared256")
        rm_16_sh64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_16_sh128 = rm_16_sh64.replace("shared64", "shared128")
        rm_8_bf128 = "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. Planner contract & negative opt-out guard matrix.
        # tuple: (chunk_sz, max_ring_pages, num_slots, priv_group_size, priv_blk_pages, sh_sub_chunk, shared_q_tile)
        for lbl, rm, bd4, d2, ws, B_c, sh_c, pps, k2, want in (
            # Part A: promoted TP=16 BD4 BF16 shared128 B=128/256/384 -> sub=2048
            ("tp16_bf128_b128_p96",  rm_16_bf128, True, False, 16, 128, 128, 96,  False, (8192, 16, 4, 2, 32, 2048, 512)),
            ("tp16_bf128_b128_p544", rm_16_bf128, True, False, 16, 128, 128, 544, False, (8192, 16, 4, 2, 32, 2048, 512)),
            ("tp16_bf128_b256_p128", rm_16_bf128, True, False, 16, 256, 128, 128, False, (16384, 32, 4, 2, 32, 2048, 512)),
            ("tp16_bf128_b256_p544", rm_16_bf128, True, False, 16, 256, 128, 544, False, (16384, 32, 4, 2, 32, 2048, 512)),
            ("tp16_bf128_b384_p96",  rm_16_bf128, True, False, 16, 384, 128, 96,  False, (16384, 32, 4, 2, 32, 2048, 512)),
            ("tp16_bf128_b384_p544", rm_16_bf128, True, False, 16, 384, 128, 544, False, (16384, 32, 4, 2, 32, 2048, 512)),
            # Part B: promoted TP=16 BD4 BF16 shared64 B=64 pps>160 -> sub=4096
            ("tp16_bf64_b64_p161",   rm_16_bf64,  True, False, 16, 64,  64,  161, False, (8192, 16, 3, 2, 32, 4096, 512)),
            ("tp16_bf64_b64_p272",   rm_16_bf64,  True, False, 16, 64,  64,  272, False, (8192, 16, 3, 2, 32, 4096, 512)),
            ("tp16_bf64_b64_p544",   rm_16_bf64,  True, False, 16, 64,  64,  544, False, (8192, 16, 3, 2, 32, 4096, 512)),
            # Explicit opt-outs (MUST stay sub=1024 / requested sub!)
            ("opt_bf128_shsub1k",    f"{rm_16_bf128},shsub1k", True, False, 16, 256, 128, 544, False, (8192, 16, 4, 2, 32, 1024, 512)),
            ("opt_bf128_noshsub",    f"{rm_16_bf128},noshsub", True, False, 16, 256, 128, 544, False, (8192, 16, 4, 2, 32, 0,    512)),
            ("opt_bf64_b64_shsub1k", f"{rm_16_bf64},shsub1k",  True, False, 16, 64,  64,  544, False, (8192, 16, 3, 2, 32, 1024, 512)),
            ("opt_bf64_b64_shsub2k", f"{rm_16_bf64},shsub2k",  True, False, 16, 64,  64,  544, False, (8192, 16, 3, 2, 32, 2048, 1024)),
            ("opt_bf64_b64_privg4",  f"{rm_16_bf64},privg4",   True, False, 16, 64,  64,  544, False, (8192, 16, 4, 4, 8,  1024, 512)),
            ("opt_bf64_b64_s4",      f"{rm_16_bf64},s4",       True, False, 16, 64,  64,  544, False, (8192, 16, 4, 4, 8,  1024, 512)),
            ("opt_bf64_b64_nopg",    f"{rm_16_bf64},noprivgrp", True, False, 16, 64, 64,  544, False, (8192, 16, 4, 1, 0,  1024, 512)),
            # Negative guards (MUST remain untouched!)
            ("guard_bf64_b64_p160",  rm_16_bf64,  True, False, 16, 64,  64,  160, False, (8192, 16, 4, 4, 8,  1024, 512)),
            ("guard_bf64_b64_p96",   rm_16_bf64,  True, False, 16, 64,  64,  96,  False, (8192, 16, 4, 4, 8,  1024, 512)),
            ("guard_bf64_b128",      rm_16_bf64,  True, False, 16, 128, 64,  544, False, (8192, 16, 4, 2, 32, 1024, 512)),
            ("guard_bf64_b256",      rm_16_bf64,  True, False, 16, 256, 64,  544, False, (8192, 16, 3, 2, 32, 1024, 512)),
            ("guard_bf64_b384",      rm_16_bf64,  True, False, 16, 384, 64,  544, False, (8192, 16, 4, 2, 32, 1024, 512)),
            ("guard_bf256_b256",     rm_16_bf256, True, False, 16, 256, 256, 544, False, (8192, 16, 4, 2, 32, 1024, 512)),
            ("guard_bf128_b512",     rm_16_bf128, True, False, 16, 512, 128, 544, False, (8192, 16, 3, 1, 0,  1024, 512)),
            ("guard_k2_bf64_b64",    rm_16_bf64,  True, False, 16, 64,  64,  544, True,  (8192, 16, 3, 4, 8,  1024, 512)),
            ("guard_k2_bf128_b256",  rm_16_bf128, True, False, 16, 256, 128, 544, True,  (8192, 16, 3, 1, 0,  1024, 512)),
            ("guard_shfp8_sh64_b64", rm_16_sh64,  True, False, 16, 64,  64,  544, False, (4096, 8,  4, 2, 32, 0,    512)),
            ("guard_shfp8_sh128",    rm_16_sh128, True, False, 16, 256, 128, 544, False, (4096, 8,  3, 2, 32, 0,    512)),
            ("guard_tp8_bf128",      rm_8_bf128,  False, True, 8,  256, 128, 544, False, (4096, 8,  3, 2, 16, 2048, 512)),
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
            if lbl == "guard_tp8_bf128":
                # w113 may promote TP=8 shared128 c=4096 -> 8192 independently; assert sh_sub_chunk stays 2048.
                self.assertEqual(c.sh_sub_chunk, 2048, f"{lbl}: {c}")
                continue
            self.assertEqual(
                (c.chunk_sz, c.max_ring_pages, c.num_slots, c.priv_group_size, c.priv_blk_pages, c.sh_sub_chunk, c.shared_q_tile),
                want,
                f"{lbl}: {c}",
            )
            self.assertEqual(spg, max(want[1], want[3] * want[4]), f"{lbl}: spg={spg}")

        # 2. K=60 TPU7x AOT VMEM (<=63.94 MiB) & IMEM checks for all promoted TP=16 BD4 BF16 shapes.
        s = jax.ShapeDtypeStruct
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )

        def _aot_check(lbl, B_a, pps_a, rm_f, sh_g, im_cap):
            n_ch, e_loc, o_in, qkv_c, phys_r = 8, 16, 512, 640, 128
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            rm_s = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + max(1, B_a // sh_g)
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1",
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
            }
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
                s((60, o_in, 8192), jnp.float8_e4m3fn),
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
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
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
                                world_size=16,
                                swa_has_rope=True,
                                ful_has_rope=False,
                                rpa_mode_str_swa=rm_s,
                                rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=False,
                                kv_pack_bd4=True,
                                allow_large_b=(B_a >= 128),
                            )[:2],
                            mesh=mesh16,
                            in_specs=(P(),) * len(args_kn),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .lower(*sh_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            print(f"W114_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        for lbl, B_a, pps_a, rm_f, sh_g, im_cap in (
            ("tp16_bf64_b64_p272_sub4k",   64,  272, rm_16_bf64,  64,  5600.0),
            ("tp16_bf64_b64_p544_sub4k",   64,  544, rm_16_bf64,  64,  5600.0),
            ("tp16_bf128_b128_p544_sub2k", 128, 544, rm_16_bf128, 128, 4500.0),
            ("tp16_bf128_b256_p544_sub2k", 256, 544, rm_16_bf128, 128, 5200.0),
            ("tp16_bf128_b384_p544_sub2k", 384, 544, rm_16_bf128, 128, 5000.0),
            ("tp16_bf128_b256_g4_sub2k",   256, 544, f"{rm_16_bf128},privg4", 128, 5200.0),
        ):
            _aot_check(lbl, B_a, pps_a, rm_f, sh_g, im_cap)

    def test_w114_interpret_race_and_1ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret parity for w114 (#22526/#22839)."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261140)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check(lbl, rm_str, B, sh_grp, pps, sh_pgs, ns, sub_new, strict_0ulp=False):
            n_act = B - 2
            tails = [0, 1, 137, 512, 1025, 4096, 8192, 12289]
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
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, 128, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_pgs, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((B, 512)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B // sh_grp), dtype=jnp.int32)

            def _run(sub_v):
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=8192,
                        max_ring_pages=16,
                        sh_sub_chunk=sub_v,
                        priv_group_size=2,
                        priv_blk_pages=32,
                        num_slots=ns,
                        shared_q_tile=512,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt, sm_scale=128.0 ** -0.5, sliding_window=None,
                        k_scale=0.1, v_scale=0.1, mode_str=rm_str, decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_bd4=True, kv_pack_dense2=False, shared_pages=sp, interpret=ip_race,
                    )[0]

            o_ref = _run(1024)
            o_new = _run(sub_new)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            u_ref = np.asarray(jax.lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act]
            u_new = np.asarray(jax.lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]
            neq = int(np.sum(u_ref != u_new))
            md = float(np.max(np.abs(r_np - n_np)))
            af, bf = r_np.reshape(-1).astype(np.float64), n_np.reshape(-1).astype(np.float64)
            cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl} non-finite")
            print(f"W114_INTERP {lbl}: neq={neq} md={md:.6g} cos={cos:.9f}", flush=True)
            if strict_0ulp:
                self.assertEqual(neq, 0, f"{lbl}: neq={neq} md={md}")
                self.assertEqual(md, 0.0, f"{lbl}: neq={neq} md={md}")
            else:
                self.assertLessEqual(md, 0.00390625, f"{lbl}: md={md} > 1 BF16 ULP (0.00390625)")
                self.assertGreaterEqual(cos, 0.999999, f"{lbl}: cos={cos} < 0.999999")

        rm_16_bf64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_16_bf128 = rm_16_bf64.replace("shared64", "shared128")
        # sh_pgs=35 exercises full 16-page chunks + odd partial 3-page shared tail (<8 & <16)!
        _check("tp16_bf128_b128_sub2k_tail35", rm_16_bf128, 128, 128, 72, 35, 4, 2048)
        _check("tp16_bf64_b64_sub4k_tail35",   rm_16_bf64,  64,  64,  72, 35, 3, 4096)
        _check("tp16_bf64_b64_sub4k_d3_0_0ulp", rm_16_bf64, 64,  64,  72, 0,  3, 4096, strict_0ulp=True)


if __name__ == "__main__":
    unittest.main()
