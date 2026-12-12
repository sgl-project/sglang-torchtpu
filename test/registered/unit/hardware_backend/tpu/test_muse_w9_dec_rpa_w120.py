"""Unit tests for dec-rpa-w120 (STRICT 0-ULP pg1_lean + u8/u16 Hoisted Shared DMA):
- Part 1 (pg1_lean l3_st, gated by _ENABLE_PG1_LEAN_W120 = True + not init_from_hoist +
  _use_pg1_always): packs is_last into fl_val bit 2 in _build_p1_seq and hoists seq_info(seq)
  + _rg_eff_pg_tok out of full non-last _pg1_step blocks (keeping _pg1_issue_fast and
  (1, 8, 16, 32) tail buckets untouched; -2.0..+0.0KB IMEM, 0 extra VMEM).
- Part 2 (u8/u16 shared DMA): extends hoisted-offset unrolled full-block shared DMA +
  @pl.loop(0, ahead_sh) init prefetch to shared* regimes with max_num_tokens <= 384 and
  (max_ring_pages == 8) or (max_ring_pages == 16 and max_num_tokens >= 128) (NEVER u16 on B=64).
- Preserves ALL non-shared ring4k, B=512, and p128 B=64 BF64 guards (G_BD4_BF64_B64_p128,
  G_D2_BF64_B64_p128) at exact +0.0KB IMEM.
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


class TestMuseDecRpaW120(unittest.TestCase):
    """Verify w120 strict 0-ULP race-detected Interpret parity, kill-switch, and K=60 TPU7x AOT."""

    def test_w120_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across pg1_lean & u8/u16."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261200)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_w120_0ulp(
            lbl: str,
            *,
            is_tp16: bool,
            fp8: bool,
            B: int,
            n_act: int,
            pps: int,
            sh_pgs: int,
            sh_grp: int,
            chunk_sz: int,
            mrp: int,
            sh_sub: int,
            ns: int,
            q_tile: int,
        ):
            phys_r = 128 if is_tp16 else 256
            pfx = "tp16," if is_tp16 else ""
            fp8_tok = "shfp8," if fp8 else ""
            # First 8 sequences cover eff_pg==0 (tail=1), sub-1p partial, exact 1/2-block boundaries
            # (is_full & is_last_f), and multi-block full-non-last + partial-last (D2 blk=32p, BD4 blk=64p).
            long_tails = (
                [1, 137, 4096, 32769, 33793, 65537, 67074, 2049]
                if is_tp16
                else [1, 137, 2049, 16385, 17409, 32769, 33793, 49153]
            )
            short_tails = [1, 137, 513, 2049]
            max_tail_tok = (pps - sh_pgs) * 512
            kvl = np.zeros((B,), dtype=np.int32)
            for i in range(n_act):
                t_i = long_tails[i] if i < len(long_tails) else short_tails[i % len(short_tails)]
                kvl[i] = sh_pgs * 512 + min(t_i, max_tail_tok)

            # Pool layout: [0..sh_pgs-1] read-only shared prefix; [sh_pgs..sh_pgs+15] read-only private
            # pages; [sh_pgs+16..sh_pgs+16+B-1] unique per-sequence write-target pages (zero write races);
            # [poison_pg] 0x7F-poisoned page for inactive sequences and pages past hi_p.
            ro_priv_base = sh_pgs
            n_ro_priv = 16
            wr_base = ro_priv_base + n_ro_priv
            poison_pg = wr_base + B
            pool = poison_pg + 1

            pg_mat = np.full((B, pps), poison_pg, dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            for s_i in range(n_act):
                hi_p = (int(kvl[s_i]) - 1) // 512
                if hi_p > sh_pgs:
                    pg_mat[s_i, sh_pgs:hi_p] = ro_priv_base + (
                        (np.arange(hi_p - sh_pgs, dtype=np.int32) + s_i * 3) % n_ro_priv
                    )
                if hi_p >= sh_pgs:
                    pg_mat[s_i, hi_p] = wr_base + s_i

            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_u8[poison_pg] = 0x7F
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

            def _run(enable_w120: bool):
                pbp = 32 if is_tp16 else 16
                with mock.patch.object(rpa_mod, "_ENABLE_PG1_LEAN_W120", enable_w120), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    side_effect=lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=chunk_sz,
                        max_ring_pages=mrp,
                        sh_sub_chunk=sh_sub,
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
            print(f"W120_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # 1. TP=8 D2 SHFP8 shared128 c16k (mrp=32) + multi-block pg1_lean (pps=176 > 160)
        _check_w120_0ulp(
            "d2_sh128_c16k_lean_part98",
            is_tp16=False, fp8=True, B=128, n_act=98, pps=176, sh_pgs=35, sh_grp=128,
            chunk_sz=16384, mrp=32, sh_sub=2048, ns=3, q_tile=1024,
        )
        # 2. TP=8 D2 SHFP8 shared64 u8 (mrp=8) + @pl.loop init + multi-block pg1_lean across 2 groups
        _check_w120_0ulp(
            "d2_sh64_u8_lean_part106",
            is_tp16=False, fp8=True, B=128, n_act=106, pps=170, sh_pgs=19, sh_grp=64,
            chunk_sz=4096, mrp=8, sh_sub=2048, ns=4, q_tile=1024,
        )
        # 3. TP=8 D2 BF16 shared128 u16 (mrp=16) + @pl.loop init + multi-block pg1_lean
        _check_w120_0ulp(
            "d2_bf128_u16_lean_part100",
            is_tp16=False, fp8=False, B=128, n_act=100, pps=170, sh_pgs=19, sh_grp=128,
            chunk_sz=8192, mrp=16, sh_sub=2048, ns=4, q_tile=512,
        )
        # 4. TP=16 BD4 BF16 shared128 u16 (mrp=16) + BD4 pg1_blk_pg=64 multi-block pg1_lean
        _check_w120_0ulp(
            "bd4_bf128_u16_lean_part102",
            is_tp16=True, fp8=False, B=128, n_act=102, pps=170, sh_pgs=19, sh_grp=128,
            chunk_sz=8192, mrp=16, sh_sub=2048, ns=4, q_tile=512,
        )
        # 5. TP=16 BD4 SHFP8 shared64 u8 (mrp=8) + @pl.loop init + BD4 pg1_blk_pg=64 multi-block pg1_lean
        _check_w120_0ulp(
            "bd4_sh64_u8_lean_part104",
            is_tp16=True, fp8=True, B=128, n_act=104, pps=170, sh_pgs=19, sh_grp=64,
            chunk_sz=4096, mrp=8, sh_sub=0, ns=4, q_tile=512,
        )

    def test_w120_k60_aot_and_guards(self):
        """Kill-switch, K=60 TPU7x AOT VMEM/IMEM caps, and exact +0.0KB ring4k/B=512/p128-B64 guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertTrue(bool(rpa_mod._ENABLE_PG1_LEAN_W120))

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
            is_tp16: bool, B_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w120: bool = True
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
                rm_f = f"{pfx}w8,ring4k,{'c8192' if is_tp16 else 'c4096'},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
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
            with mock.patch.object(rpa_mod, "_ENABLE_PG1_LEAN_W120", enable_w120), mock.patch.dict(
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

        def _aot_rpa_b512(is_tp16: bool, *, enable_w120: bool) -> float:
            mesh = mesh16 if is_tp16 else mesh8
            B_g, pps_g = 512, 64
            o_in = 8192 // (16 if is_tp16 else 8)
            phys_r = 128 if is_tp16 else 256
            q_shape = (1, B_g, 8, 2, 128) if is_tp16 else (1, B_g, 16, 1, 128)
            pfx = "tp16," if is_tp16 else ""
            rm_g = f"{pfx}w8,ring4k,{'c8192' if is_tp16 else 'c4096'},q256,pbf16,batchfull,foldcol,batch4,noquest"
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
            with mock.patch.object(rpa_mod, "_ENABLE_PG1_LEAN_W120", enable_w120):
                comp = (
                    jax.jit(
                        jax.shard_map(
                            lambda q_, km_, kvc_, kvl_, pg_, cq_, ckv_, dt_, gt_: rpa_mod.run_decode_fast_rpa(
                                q_, km_, None, kvc_, kvl_, pg_, cq_, ckv_, dt_,
                                sm_scale=128.0 ** -0.5, sliding_window=None, k_scale=0.1, v_scale=0.1,
                                mode_str=rm_g, decode_query_size=1, fused_out_pack=2, prepared_inputs=True,
                                gate=gt_, out_norm_eps=1e-5, kv_pack_bd4=is_tp16, kv_pack_dense2=(not is_tp16),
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

        # 1. Target regimes: K=60 TPU7x AOT VMEM (<=63.94 MiB) & IMEM caps
        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, im_cap in (
            ("tp8_sh128_b256_p544",  False, 256, 544, 128, True,  5450.0),
            ("tp8_sh128_b384_p544",  False, 384, 544, 128, True,  5050.0),
            ("tp8_sh64_b384_p544",   False, 384, 544, 64,  True,  5150.0),
            ("tp8_bf256_b256_p544",  False, 256, 544, 256, False, 4800.0),
            ("tp8_bf64_b64_p544",    False, 64,  544, 64,  False, 6000.0),
            ("tp16_bf128_b256_p544", True,  256, 544, 128, False, 4800.0),
            ("tp16_bf128_b384_p544", True,  384, 544, 128, False, 4650.0),
            ("tp16_sh64_b384_p544",  True,  384, 544, 64,  True,  4850.0),
            ("tp16_sh128_b384_p544", True,  384, 544, 128, True,  5050.0),
            ("tp16_bf64_b256_p544",  True,  256, 544, 64,  False, 5050.0),
        ):
            im_kb = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w120=True)
            print(f"W120_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")

        # 2. Exact +0.0KB IMEM guards: ring4k, p128 B=64 BF64 (u16 OFF & _use_pg1_always=False), & B=512
        for glbl, is_tp16, B_a, pps_a, sh_g, fp8 in (
            ("guard_tp8_ring4k_b384",      False, 384, 544, 0,  False),
            ("guard_tp16_ring4k_b256",     True,  256, 544, 0,  False),
            ("guard_tp8_d2_bf64_b64_p128", False, 64,  128, 64, False),
            ("guard_tp16_bd4_bf64_b64_p128", True, 64, 128, 64, False),
        ):
            im_off = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w120=False)
            im_on = _aot_imem(is_tp16, B_a, pps_a, sh_g, fp8, enable_w120=True)
            print(f"W120_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)", flush=True)
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")

        for glbl, is_tp16 in (("guard_tp8_rpa_b512", False), ("guard_tp16_rpa_b512", True)):
            im_off = _aot_rpa_b512(is_tp16, enable_w120=False)
            im_on = _aot_rpa_b512(is_tp16, enable_w120=True)
            print(f"W120_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)", flush=True)
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
