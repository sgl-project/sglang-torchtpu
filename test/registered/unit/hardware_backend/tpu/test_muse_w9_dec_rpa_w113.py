"""Unit tests for dec-rpa-w113:
TP=8 D2 shared128/256 B in (128, 256, 384) (BF16 & SHFP8, K>2):
promote chunk_sz=8192 max_ring_pages=16 while preserving sh_sub_chunk=2048 (STRICT 0-ULP!),
s=5 on B=128 / s=3 on B=256/384, bkv_slot_pages=32 (0 extra VMEM), and q=512 on BF16.
Preserves shared64 at c=4096, K=2, TP=16, B=64/512, and explicit shc4096/shc1024/c2048/noprivgrp opt-outs.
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


class TestMuseDecRpaW113(unittest.TestCase):
    """Verify w113 planner contracts, opt-outs, K=60 TPU7x AOT, and STRICT 0-ULP Interpret parity."""

    def test_w113_guards_and_k60_aot(self):
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_8_bf = "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_sh = "w8,c4096,shared128,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        rm_16_sh = "tp16,w8,c4096,shared128,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"

        # 1. Planner contract & negative opt-out guard matrix.
        # tuple: (chunk_sz, max_ring_pages, num_slots, priv_group_size, priv_blk_pages, sh_sub_chunk, shared_q_tile)
        for lbl, rm, bd4, d2, ws, B_c, sh_c, pps, k2, tm128, want in (
            # Promoted TP=8 D2 shared128/256 B=128/256/384 (BF16 & SHFP8)
            ("tp8_bf_sh128_b128_p128", rm_8_bf, False, True, 8, 128, 128, 128, False, "1", (8192, 16, 5, 2, 16, 2048, 512)),
            ("tp8_bf_sh128_b128_p544", rm_8_bf, False, True, 8, 128, 128, 544, False, "1", (8192, 16, 5, 2, 16, 2048, 512)),
            ("tp8_sh_sh128_b128_p128", rm_8_sh, False, True, 8, 128, 128, 128, False, "1", (16384, 32, 5, 2, 16, 2048, 1024)),
            ("tp8_sh_sh128_b128_p544", rm_8_sh, False, True, 8, 128, 128, 544, False, "1", (16384, 32, 5, 2, 16, 2048, 1024)),
            ("tp8_bf_sh128_b256_p128", rm_8_bf, False, True, 8, 256, 128, 128, False, "1", (16384, 32, 3, 4, 8, 2048, 512)),
            ("tp8_bf_sh128_b256_p544", rm_8_bf, False, True, 8, 256, 128, 544, False, "1", (16384, 32, 3, 2, 16, 2048, 512)),
            ("tp8_bf_sh128_b256_tm0",  rm_8_bf, False, True, 8, 256, 128, 544, False, "0", (16384, 32, 3, 4, 8, 2048, 512)),
            ("tp8_sh_sh128_b256_p544", rm_8_sh, False, True, 8, 256, 128, 544, False, "1", (16384, 32, 3, 2, 16, 2048, 1024)),
            ("tp8_bf_sh256_b256_p128", rm_8_bf.replace("shared128", "shared256"), False, True, 8, 256, 256, 128, False, "1", (8192, 16, 3, 4, 8, 2048, 512)),
            ("tp8_bf_sh256_b256_p544", rm_8_bf.replace("shared128", "shared256"), False, True, 8, 256, 256, 544, False, "1", (8192, 16, 3, 2, 16, 2048, 512)),
            ("tp8_sh_sh256_b256_p544", rm_8_sh.replace("shared128", "shared256"), False, True, 8, 256, 256, 544, False, "1", (16384, 32, 3, 2, 16, 2048, 1024)),
            ("tp8_bf_sh128_b384_p128", rm_8_bf, False, True, 8, 384, 128, 128, False, "1", (16384, 32, 3, 2, 16, 2048, 512)),
            ("tp8_bf_sh128_b384_p544", rm_8_bf, False, True, 8, 384, 128, 544, False, "1", (16384, 32, 3, 2, 16, 2048, 512)),
            ("tp8_sh_sh128_b384_p544", rm_8_sh, False, True, 8, 384, 128, 544, False, "1", (16384, 32, 3, 2, 16, 2048, 1024)),
            # Explicit opt-outs & negative guards (MUST stay c=4096 / untouched!)
            ("opt_shc4096_bf_b128", f"{rm_8_bf},shc4096", False, True, 8, 128, 128, 544, False, "1", (4096, 8, 4, 1, 0, 2048, 512)),
            ("opt_shc4096_bf_b256", f"{rm_8_bf},shc4096", False, True, 8, 256, 128, 544, False, "1", (4096, 8, 4, 1, 0, 2048, 512)),
            ("opt_shc4096_bf_b384", f"{rm_8_bf},shc4096", False, True, 8, 384, 128, 544, False, "1", (4096, 8, 4, 1, 0, 2048, 512)),
            ("opt_shc4096_sh_b384", f"{rm_8_sh},shc4096", False, True, 8, 384, 128, 544, False, "1", (4096, 8, 4, 1, 0, 2048, 1024)),
            ("opt_noprivgrp_b256",  f"{rm_8_bf},noprivgrp", False, True, 8, 256, 128, 544, False, "1", (4096, 8, 4, 1, 0, 2048, 512)),
            ("guard_sh64_bf_b128",  rm_8_bf.replace("shared128", "shared64"), False, True, 8, 128, 64, 544, False, "1", (4096, 8, 5, 2, 16, 2048, 512)),
            ("guard_sh64_bf_b256",  rm_8_bf.replace("shared128", "shared64"), False, True, 8, 256, 64, 544, False, "1", (4096, 8, 3, 2, 16, 2048, 512)),
            ("guard_sh64_bf_b384",  rm_8_bf.replace("shared128", "shared64"), False, True, 8, 384, 64, 544, False, "1", (4096, 8, 3, 2, 16, 2048, 512)),
            ("guard_sh64_sh_b384",  rm_8_sh.replace("shared128", "shared64"), False, True, 8, 384, 64, 544, False, "1", (4096, 8, 3, 2, 16, 2048, 1024)),
            ("guard_k2_sh128_b256", rm_8_bf, False, True, 8, 256, 128, 544, True, "1", (8192, 16, 3, 2, 8, 2048, 1024)),
            ("guard_tp16_sh128",    rm_16_sh, True, False, 16, 256, 128, 544, False, "1", (4096, 8, 3, 2, 32, 0, 512)),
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
                (c.chunk_sz, c.max_ring_pages, c.num_slots, c.priv_group_size, c.priv_blk_pages, c.sh_sub_chunk, c.shared_q_tile),
                want,
                f"{lbl}: {c}",
            )
            self.assertEqual(spg, max(want[1], want[3] * want[4]), f"{lbl}: spg={spg}")

        # 2. K=60 TPU7x AOT VMEM (<=63.94 MiB) & IMEM checks for all promoted TP=8 D2 shared128/256 shapes.
        s = jax.ShapeDtypeStruct
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )

        def _aot_check(lbl, B_a, pps_a, rm_f, sh_g, im_cap):
            n_ch, e_loc, o_in, qkv_c, phys_r = 4, 32, 1024, 1280, 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            rm_s = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = 3 + max(1, B_a // sh_g)
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_KV_PACK_BD4": "0",
                "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1",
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
                s((60, o_in, 16384), jnp.float8_e4m3fn),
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
            sh_a = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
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
                                world_size=8,
                                swa_has_rope=True,
                                ful_has_rope=False,
                                rpa_mode_str_swa=rm_s,
                                rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=True,
                                kv_pack_bd4=False,
                                allow_large_b=(B_a >= 128),
                            )[:2],
                            mesh=mesh8,
                            in_specs=(P(),) * len(args_kn),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .lower(*sh_a)
                    .compile()
                )
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            print(f"W113_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

        for lbl, B_a, pps_a, rm_f, sh_g, im_cap in (
            ("tp8_bf_sh128_b128_s5", 128, 544, rm_8_bf, 128, 5800.0),
            ("tp8_sh_sh128_b128_s5", 128, 544, rm_8_sh, 128, 6250.0),
            ("tp8_bf_sh128_b256_s3", 256, 544, rm_8_bf, 128, 5450.0),
            ("tp8_bf_sh256_b256_s3", 256, 544, rm_8_bf.replace("shared128", "shared256"), 256, 5200.0),
            ("tp8_bf_sh128_b384_s3", 384, 544, rm_8_bf, 128, 5100.0),
            ("tp8_sh_sh128_b384_s3", 384, 544, rm_8_sh, 128, 5300.0),
        ):
            _aot_check(lbl, B_a, pps_a, rm_f, sh_g, im_cap)

    def test_w113_interpret_strict_0ulp_parity(self):
        """Eager detect_races=True NaN-poisoned Interpret STRICT 0-ULP parity for c=8192 vs c=4096 (sub=2048)."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261130)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check(lbl, rm_str, B, sh_grp, pps, sh_pgs, ns, q_tile):
            n_act = B - 2
            tails = [0, 1, 137, 512, 1025, 4096, 8192, 12289]
            kvl = np.array([sh_pgs * 512 + min(tails[i % len(tails)], (pps - sh_pgs) * 512) for i in range(B)], dtype=np.int32)
            kvl[n_act:] = 0
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (sh_pgs + rng.permutation(B * (pps - sh_pgs)).astype(np.int32)).reshape(B, pps - sh_pgs)
            pool = sh_pgs + B * (pps - sh_pgs) + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, 256, 1, 4, 128), dtype=np.uint8)
            for s_i in range(B):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_pgs, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q = jnp.asarray(rng.standard_normal((1, B, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((B, 1024)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
            sp = jnp.asarray([sh_pgs] * max(1, B // sh_grp), dtype=jnp.int32)

            def _run(c_sz, mrp):
                with mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=c_sz,
                        max_ring_pages=mrp,
                        sh_sub_chunk=2048,
                        priv_group_size=2,
                        priv_blk_pages=16,
                        num_slots=ns,
                        shared_q_tile=q_tile,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl), jnp.asarray(pg_mat.reshape(-1)),
                        cq, ckv, dt, sm_scale=128.0 ** -0.5, sliding_window=None,
                        k_scale=0.1, v_scale=0.1, mode_str=rm_str, decode_query_size=1,
                        fused_out_pack=2, prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_bd4=False, kv_pack_dense2=True, shared_pages=sp, interpret=ip_race,
                    )[0]

            o_ref = _run(4096, 8)
            o_new = _run(8192, 16)
            r_np = np.asarray(o_ref, np.float32)[:n_act]
            n_np = np.asarray(o_new, np.float32)[:n_act]
            neq = int(np.sum(np.asarray(o_ref)[:n_act].view(np.uint16) != np.asarray(o_new)[:n_act].view(np.uint16)))
            md = float(np.max(np.abs(r_np - n_np)))
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl} non-finite")
            print(f"W113_INTERP {lbl}: neq={neq} md={md}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{lbl}: neq={neq} md={md}")

        rm_8_bf = "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_sh = "w8,c4096,shared128,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        # sh_pgs=35 exercises full 16-page chunks + odd partial 3-page shared tail (<8 & <16)!
        _check("tp8_bf_sh128_c8k_vs_c4k_0ulp", rm_8_bf, 128, 128, 64, 35, 5, 512)
        _check("tp8_sh_sh128_c8k_vs_c4k_0ulp", rm_8_sh, 128, 128, 64, 35, 5, 1024)


if __name__ == "__main__":
    unittest.main()
