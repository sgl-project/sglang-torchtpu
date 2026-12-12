"""Unit tests for dec-rpa-w112:
1. TP=16 BD4 SHFP8 shared64 B=128 c=4096 sub=0 s=4 pg=2/pbp=32 (fixes live 70.21M VMEM OOM on c8k s=4,
   -5.22%..-28.46% & -223..-281KB IMEM across P96..256K + SH256P).
2. TP=8 D2 B=256 shared64/128/256 (BF16 & SHFP8) pps>160 pg=2/pbp=16/s=3 (-16.3% MIX_P272, -1.8..-1.9% 128K,
   -20.1%..-20.5% MIX_P544, -1.3..-1.6% 256K 9/9 on top of w110; pps<=160 stays pg=4/pbp=8/s=3).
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


class TestMuseDecRpaW112(unittest.TestCase):
    """Verify w112 planner contracts, opt-outs, K=60 TPU7x AOT, and race-free Interpret parity."""

    def test_w112_guards_and_k60_aot(self):
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_16_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_16_bf = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_bf = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_sh = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"

        # 1. Planner contract & negative opt-out guard matrix.
        for lbl, rm, bd4, d2, ws, B_c, sh_c, pps, k2, tm128, want in (
            # TP16 BD4 SHFP8 shared64 B=128 promoted all pps (independent of TILE_M128)
            ("tp16_sh_b128_p96", rm_16_sh, True, False, 16, 128, 64, 96, False, "0", (4096, 4, 2, 32, 0)),
            ("tp16_sh_b128_p160", rm_16_sh, True, False, 16, 128, 64, 160, False, "0", (4096, 4, 2, 32, 0)),
            ("tp16_sh_b128_p272", rm_16_sh, True, False, 16, 128, 64, 272, False, "0", (4096, 4, 2, 32, 0)),
            ("tp16_sh_b128_p544", rm_16_sh, True, False, 16, 128, 64, 544, False, "0", (4096, 4, 2, 32, 0)),
            # TP16 B=128 explicit opt-outs & guards
            ("tp16_sh_b128_c8192", f"{rm_16_sh},c8192", True, False, 16, 128, 64, 544, False, "0", (8192, 4, 2, 32, 0)),
            ("tp16_sh_b128_privg4", f"{rm_16_sh},privg4", True, False, 16, 128, 64, 544, False, "0", (8192, 3, 4, 8, 0)),
            ("tp16_sh_b128_privg2", f"{rm_16_sh},privg2", True, False, 16, 128, 64, 544, False, "0", (8192, 4, 2, 8, 0)),
            ("tp16_sh_b128_nopg", f"{rm_16_sh},noprivgrp", True, False, 16, 128, 64, 544, False, "0", (8192, 4, 1, 0, 0)),
            ("tp16_sh_b128_s3", f"{rm_16_sh},s3", True, False, 16, 128, 64, 544, False, "0", (8192, 3, 4, 8, 0)),
            ("tp16_sh_b128_s4", f"{rm_16_sh},s4", True, False, 16, 128, 64, 544, False, "0", (8192, 3, 4, 8, 0)),
            ("tp16_sh_b128_k2", rm_16_sh, True, False, 16, 128, 64, 544, True, "0", (8192, 3, 2, 8, 0)),
            ("tp16_bf_b128_unch", rm_16_bf, True, False, 16, 128, 64, 544, False, "0", (8192, 4, 2, 32, 1024)),
            # TP8 D2 B=256 shared64/128/256 pps>160 & TILE_M128=1 promoted to pg=2/pbp=16/s=3
            ("tp8_bf_b256_p272", rm_8_bf, False, True, 8, 256, 64, 272, False, "1", (4096, 3, 2, 16, 2048)),
            ("tp8_bf_b256_p544", rm_8_bf, False, True, 8, 256, 64, 544, False, "1", (4096, 3, 2, 16, 2048)),
            ("tp8_sh_b256_p272", rm_8_sh, False, True, 8, 256, 64, 272, False, "1", (4096, 3, 2, 16, 2048)),
            ("tp8_sh_b256_p544", rm_8_sh, False, True, 8, 256, 64, 544, False, "1", (4096, 3, 2, 16, 2048)),
            ("tp8_bf_sh128_b256", rm_8_bf.replace("shared64", "shared128"), False, True, 8, 256, 128, 544, False, "1", (16384, 3, 2, 16, 2048)),
            ("tp8_bf_sh256_b256", rm_8_bf.replace("shared64", "shared256"), False, True, 8, 256, 256, 544, False, "1", (8192, 3, 2, 16, 2048)),
            ("tp8_sh_sh128_b256", rm_8_sh.replace("shared64", "shared128"), False, True, 8, 256, 128, 544, False, "1", (16384, 3, 2, 16, 2048)),
            ("tp8_sh_sh256_b256", rm_8_sh.replace("shared64", "shared256"), False, True, 8, 256, 256, 544, False, "1", (16384, 3, 2, 16, 2048)),
            # TP8 D2 B=256 TILE_M128=0 (legacy 18 MiB outer-hoist VMEM guard), short-ctx guards & opt-outs
            ("tp8_bf_b256_tm0", rm_8_bf, False, True, 8, 256, 64, 544, False, "0", (4096, 3, 4, 8, 2048)),
            ("tp8_sh_b256_tm0", rm_8_sh, False, True, 8, 256, 64, 544, False, "0", (4096, 3, 4, 8, 2048)),
            ("tp8_bf_b256_p96", rm_8_bf, False, True, 8, 256, 64, 96, False, "1", (4096, 3, 4, 8, 2048)),
            ("tp8_bf_b256_p160", rm_8_bf, False, True, 8, 256, 64, 160, False, "1", (4096, 3, 4, 8, 2048)),
            ("tp8_sh_b256_p160", rm_8_sh, False, True, 8, 256, 64, 160, False, "1", (4096, 3, 4, 8, 2048)),
            ("tp8_bf_b256_g4", f"{rm_8_bf},privg4", False, True, 8, 256, 64, 544, False, "1", (4096, 3, 4, 8, 2048)),
            ("tp8_sh_b256_s4", f"{rm_8_sh},s4", False, True, 8, 256, 64, 544, False, "1", (4096, 3, 4, 8, 2048)),
            ("tp8_bf_b256_nopg", f"{rm_8_bf},noprivgrp", False, True, 8, 256, 64, 544, False, "1", (4096, 4, 1, 0, 2048)),
            ("tp8_bf_b256_c8k", f"{rm_8_bf},c8192", False, True, 8, 256, 64, 544, False, "1", (8192, 3, 2, 16, 2048)),
            ("tp8_bf_b256_k2", rm_8_bf, False, True, 8, 256, 64, 544, True, "1", (8192, 4, 2, 8, 2048)),
        ):
            with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": tm128}):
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
            self.assertEqual(
                (c.chunk_sz, c.num_slots, c.priv_group_size, c.priv_blk_pages, c.sh_sub_chunk),
                want,
                f"{lbl}: {c}",
            )
            self.assertEqual(spg, max(c.max_ring_pages, want[2] * want[3]), f"{lbl}: spg={spg}")

        # 2. K=60 TPU7x AOT VMEM (<=63.94 MiB) & IMEM checks for all promoted w112 shapes.
        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(
            np.array(
                sorted(
                    tpu16,
                    key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip),
                )
            ),
            ("model",),
        )

        def _aot_check(lbl, tp, B_a, pps_a, rm_f, sh_g, im_cap):
            is16 = tp == 16
            mesh = mesh16 if is16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is16 else 1280
            phys_r = 128 if is16 else 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            rm_s = ("tp16," if is16 else "") + "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + max(1, B_a // sh_g)
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is16 else "0",
                **({} if is16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if is16 else "1",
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
                s((60, o_in, 8192 if is16 else 16384), jnp.float8_e4m3fn),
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
                                kv_pack_dense2=(not is16),
                                kv_pack_bd4=is16,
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
            print(f"W112_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        for lbl, tp, B_a, pps_a, rm_f, sh_g, im_cap in (
            ("tp16_sh_b128_64k", 16, 128, 160, rm_16_sh, 64, 4900.0),
            ("tp16_sh_b128_256k", 16, 128, 544, rm_16_sh, 64, 5000.0),
            ("tp8_bf_b256_256k", 8, 256, 544, rm_8_bf, 64, 5400.0),
            ("tp8_sh_b256_256k", 8, 256, 544, rm_8_sh, 64, 5800.0),
            ("tp8_bf_sh128_b256", 8, 256, 544, rm_8_bf.replace("shared64", "shared128"), 128, 5450.0),
            ("tp8_sh_sh256_b256", 8, 256, 544, rm_8_sh.replace("shared64", "shared256"), 256, 5950.0),
        ):
            _aot_check(lbl, tp, B_a, pps_a, rm_f, sh_g, im_cap)

    def test_w112_interpret_race_free_parity(self):
        """Eager detect_races=True NaN-poisoned Interpret parity for w112 TP16 SHFP8 c4k+pg2/pbp32 & TP8 D2 pg2/pbp16."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261120)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check(lbl, bd4, d2, rm_str, pps, sh_g, ref_ov, new_ov, max_md):
            B, n_act = 64, 62
            tails = [0, 1, 137, 512, 1025, 4096, 8192, 16385]
            kvl = np.array([sh_g * 512 + min(tails[i % len(tails)], (pps - sh_g) * 512) for i in range(B)], dtype=np.int32)
            kvl[n_act:] = 0
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            pg_mat[:, :sh_g] = np.arange(sh_g, dtype=np.int32)
            pg_mat[:, sh_g:] = (sh_g + rng.permutation(B * (pps - sh_g)).astype(np.int32)).reshape(B, pps - sh_g)
            pool = sh_g + B * (pps - sh_g) + 8
            phys_r = 128 if bd4 else 256
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q = jnp.asarray(rng.standard_normal((1, B, 8 if bd4 else 16, 2 if bd4 else 1, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((B, 512 if bd4 else 1024)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
            sp = jnp.asarray([sh_g], dtype=jnp.int32)

            def _run(ov):
                c_sz, mrp, sub, pg, pbp, ns = ov
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=c_sz,
                        max_ring_pages=mrp,
                        sh_sub_chunk=sub,
                        priv_group_size=pg,
                        priv_blk_pages=pbp,
                        num_slots=ns,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt, sm_scale=128.0 ** -0.5, sliding_window=None,
                        k_scale=0.1, v_scale=0.1, mode_str=rm_str, decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_bd4=bd4, kv_pack_dense2=d2, shared_pages=sp, interpret=ip_race,
                    )[0]

            o_ref = _run(ref_ov)
            o_new = _run(new_ov)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            neq = int(np.sum(np.asarray(o_ref)[:n_act].view(np.uint16) != np.asarray(o_new)[:n_act].view(np.uint16)))
            md = float(np.max(np.abs(r_np - n_np)))
            cos = float(np.sum(r_np * n_np) / (np.linalg.norm(r_np) * np.linalg.norm(n_np) + 1e-12))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl} non-finite")
            print(f"W112_INTERP {lbl}: neq={neq} md={md} cos={cos}", flush=True)
            self.assertLessEqual(md, max_md, f"{lbl}: neq={neq} md={md} cos={cos}")
            if max_md == 0.0:
                self.assertEqual(neq, 0, f"{lbl}: neq={neq} md={md} cos={cos}")
            else:
                self.assertGreaterEqual(cos, 0.99999, f"{lbl}: cos={cos}")

        rm_16_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_8_bf = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_sh = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        _check("tp16_sh_c4k_s4_vs_s3_0ulp", True, False, rm_16_sh, 96, 20, (4096, 8, 0, 2, 32, 3), (4096, 8, 0, 2, 32, 4), 0.0)
        _check("tp16_sh_c4k_pg2p32_1ulp", True, False, rm_16_sh, 96, 20, (8192, 16, 0, 4, 8, 4), (4096, 8, 0, 2, 32, 4), 0.00390625)
        _check("tp8_bf_pg2p16_s3_1ulp", False, True, rm_8_bf, 64, 20, (4096, 8, 2048, 4, 8, 3), (4096, 8, 2048, 2, 16, 3), 0.00390625)
        _check("tp8_sh_pg2p16_s3_1ulp", False, True, rm_8_sh, 64, 20, (4096, 8, 2048, 4, 8, 3), (4096, 8, 2048, 2, 16, 3), 0.00390625)


if __name__ == "__main__":
    unittest.main()
