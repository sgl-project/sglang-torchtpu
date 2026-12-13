"""Unit tests for dec-rpa-w123 (STRICT 0-ULP PG1/Group/SWA DMA No-Clip + BD4 Per-128-Col F32 Interleave):
- Part 1 (_ENABLE_W123_DMA_BD4_LEAN, _run_repacked_pg1):
  - Drops redundant per-page ``jnp.clip(..., 0, n_phys_1 - 1)`` inside ``_pg1_dma_full`` and
    ``_pg1_dma_part`` (matching w119 ``_dma_sh_full``; all pages < cur_pg are active valid pages),
    hoists ``_rb_p`` / ``bkv_sl`` / ``blk_off_pg``, leans ``_seq_pg_win``, and gates ``_pf_p1_nxt``
    on ``is_last_i`` when ``_pg1_lean_sh`` is active (strict 0-ULP, -16..-27.5KB IMEM).
- Part 2 (_ENABLE_W123_DMA_BD4_LEAN, _start_grp_dmas):
  - Fast ``is_full`` group DMA path (hoisted per-sub ``rb_f`` / ``pb_c_f``, zero per-page clips,
    zero ``p_i < cur_pg``, lean ``cu_kv_lens_ref``) paired with a compact ``@pl.loop(0, w_pg)`` cold
    tail for ``~is_full_g`` (strict 0-ULP, -10.5KB IMEM, -6.2% on uniform g=4 ring4k).
- Part 3 (_ENABLE_W123_DMA_BD4_LEAN, _start_swabatch_group_dmas):
  - Drops redundant per-page ``jnp.clip(raw_p, 0, n_phys - 1)`` inside ``jnp.where(act_seq & (p_i < npg), ...)``
    when ``alt_source is None`` across all 45 SWA layers (strict 0-ULP, -10..-11KB IMEM).
- Part 4 (_ENABLE_W123_DMA_BD4_LEAN, TP=16 BD4 shared-prefix):
  - ``_exp2_fold_col_bd4`` performs per-128-col F32 8-row interleave before casting immediately to
    FP8 (``_bd4_sm_q`` / ``_bd4_softmax``, ``scale_fp8=448.0``) or BF16 (``_sm_h1_bd4m``, w/
    ``_fold128_max_df`` + depth-first binary sum tree) with 128-aligned column concat (zero sublane
    repack, strict 0-ULP, up to -59.0KB total IMEM).
- Preserves untouched paths (nobatch4 single-seq SWA, u4_flat) at exact +0.0KB.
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


class TestMuseDecRpaW123(unittest.TestCase):
    """Verify w123 strict 0-ULP race-detected Interpret parity, kill-switch, and K=60 TPU7x AOT."""

    def test_w123_interpret_race_and_0ulp_parity(self):
        """Eager detect_races=True NaN/0x7F-poisoned Interpret strict 0-ULP tests across Parts 1-4."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261223)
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
            uniform_len: int | None = None,
            force_slots: int | None = None,
            force_sub: int | None = None,
        ):
            phys_r = 128 if is_tp16 else 256
            kvl = np.zeros((B_i,), dtype=np.int32)
            if uniform_len is not None:
                for i in range(n_act):
                    kvl[i] = min(sh_pgs * 512 + uniform_len, pps_i * 512)
            else:
                if sw is not None:
                    lens = [0, 1, 257, 512, 513, 1500, 2047, 2048, 2559, 4096, 4607, 8192]
                else:
                    lens = [1, 137, 2049, 4096, 8193, 16384, 24577]
                for i in range(n_act):
                    base_tok = sh_pgs * 512
                    if sw is not None:
                        kvl[i] = min(lens[i % len(lens)], pps_i * 512)
                    else:
                        kvl[i] = min(base_tok + lens[i % len(lens)], pps_i * 512)
            ro_base = sh_pgs
            n_ro = 16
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

            def _parse_wrap(*a, **kw):
                c = orig_parse(*a, **kw)
                if force_slots is not None:
                    c = dataclasses.replace(c, num_slots=force_slots)
                if force_sub is not None:
                    c = dataclasses.replace(c, sh_sub_chunk=force_sub)
                return c

            def _run(enable_w123: bool):
                with mock.patch.object(
                    rpa_mod, "_ENABLE_W123_DMA_BD4_LEAN", enable_w123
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
            print(f"W123_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(kv_neq, 0, f"{lbl}: expected bit-exact KV write, got kv_neq={kv_neq}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        # Part 1: Repacked PG1 full + part DMA no-clip & part-hoist (D2 + BD4 mixed lengths)
        _check_rpa_0ulp(
            "p1_bd4_pg1_mixed_b128_nact27",
            is_tp16=True, B_i=128, n_act=27, pps_i=170,
            rm="tp16,w8,ring4k,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, force_slots=3,
        )
        _check_rpa_0ulp(
            "p1_d2_pg1_mixed_b128_nact29",
            is_tp16=False, B_i=128, n_act=29, pps_i=170,
            rm="w8,ring4k,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, force_slots=3,
        )
        # Part 2: Uniform g=4 ring4k _start_grp_dmas fast is_full + @pl.loop cold tail (D2 + BD4, pps>32)
        _check_rpa_0ulp(
            "p2_d2_grp4_unif_b64_nact64",
            is_tp16=False, B_i=64, n_act=64, pps_i=36,
            rm="w8,ring4k,c4096,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, uniform_len=10000, force_slots=3,
        )
        _check_rpa_0ulp(
            "p2_bd4_grp4_unif_b64_nact64",
            is_tp16=True, B_i=64, n_act=64, pps_i=40,
            rm="tp16,w8,ring4k,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, uniform_len=18000, force_slots=3,
        )
        # Part 2b: Short-ctx (pps<=32) g=4 ring4k unrolled no-clip path (8K guard!)
        _check_rpa_0ulp(
            "p2b_bd4_grp4_8k_b64_nact64",
            is_tp16=True, B_i=64, n_act=64, pps_i=18,
            rm="tp16,w8,ring4k,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, uniform_len=7500, force_slots=3,
        )
        # Part 3: SWA swabatch DMA no-clip (BD4 + D2 partial batch + poison pages + short/full seqs)
        _check_rpa_0ulp(
            "p3_bd4_swa_noclip_b64_nact51",
            is_tp16=True, B_i=64, n_act=51, pps_i=20,
            rm="tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=2047,
        )
        _check_rpa_0ulp(
            "p3_d2_swa_noclip_b64_nact53",
            is_tp16=False, B_i=64, n_act=53, pps_i=20,
            rm="w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=2047,
        )
        # Part 4: BD4 shared-prefix _exp2_fold_col_bd4 (shfp8 _bd4_sm_q/_bd4_softmax + BF16 _sm_h1_bd4m)
        _check_rpa_0ulp(
            "p4_bd4_shfp8_sh128_b128_nact102",
            is_tp16=True, B_i=128, n_act=102, pps_i=32,
            rm="tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=10, force_slots=3, force_sub=2048,
        )
        _check_rpa_0ulp(
            "p4_bd4_bf16_sh128_b128_nact102",
            is_tp16=True, B_i=128, n_act=102, pps_i=32,
            rm="tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=10, force_slots=3, force_sub=2048,
        )
        _check_rpa_0ulp(
            "p4_bd4_shfp8_sh64_b64_nact52",
            is_tp16=True, B_i=64, n_act=52, pps_i=32,
            rm="tp16,w8,c4096,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=64, sh_pgs=10, force_slots=3, force_sub=2048,
        )

    def test_w123_k60_aot_and_guards(self):
        """Kill-switch, K=60 TPU7x AOT strict IMEM reductions, and exact +0.0KB guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

        self.assertTrue(bool(rpa_mod._ENABLE_W123_DMA_BD4_LEAN))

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
            enable_w123: bool = True,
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
                rpa_mod, "_ENABLE_W123_DMA_BD4_LEAN", enable_w123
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
            enable_w123: bool,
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
            with mock.patch.object(rpa_mod, "_ENABLE_W123_DMA_BD4_LEAN", enable_w123):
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

        # 1. Target K=60 regimes: strict IMEM reductions vs kill-switch OFF (zero extra VMEM)
        for lbl, is_tp16, B_a, pps_a, sh_g, fp8, live_rg, pps_s, lhs_fp8, min_save_kb in (
            ("tp8_liverg_b384_p514", False, 384, 514, 0,   False, True,  68,   False, 20.0),
            ("tp8_exprg_b256_p544",  False, 256, 544, 0,   False, False, None, False, 20.0),
            ("tp8_sh128_b384_p544",  False, 384, 544, 128, True,  False, None, False, 15.0),
            ("tp8_bf128_b384_p544",  False, 384, 544, 128, False, False, None, False, 15.0),
            ("tp8_rg8k_b384_p18",    False, 384, 18,  0,   False, True,  18,   False, 6.0),
            ("tp16_liverg_b384_p514",True,  384, 514, 0,   False, True,  68,   True,  20.0),
            ("tp16_sh128_b384_p544", True,  384, 544, 128, True,  False, None, False, 25.0),
            ("tp16_bf128_b384_p544", True,  384, 544, 128, False, False, None, False, 35.0),
            ("tp16_bf128_b256_p544", True,  256, 544, 128, False, False, None, False, 35.0),
        ):
            im_off = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w123=False, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            im_on = _aot_imem(
                is_tp16, B_a, pps_a, sh_g, fp8,
                enable_w123=True, live_rg=live_rg, pps_s=pps_s, lhs_fp8=lhs_fp8,
            )
            save_kb = im_off - im_on
            print(
                f"W123_AOT {lbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertGreater(im_on, 0.0)
            self.assertGreaterEqual(
                save_kb, min_save_kb, f"{lbl}: expected >= {min_save_kb:.1f}KB IMEM reduction, got {save_kb:.1f}KB"
            )

        # 2. Exact +0.0KB IMEM guards on untouched non-grouped SWA (nobatch4) & u4_flat
        for glbl, rm_g, is_tp16, B_g, pps_g, sw, packed in (
            ("guard_tp8_swa_nobatch4", "w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", False, 64, 16, 2047, True),
            ("guard_tp16_swa_nobatch4", "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,nobatch4,swanoz,noquest", True, 64, 16, 2047, True),
            ("guard_tp8_swa_u4flat", "w8,u4flat,c2048,q256,pbf16,batchfull,swanoz,noquest", False, 64, 16, 1535, False),
        ):
            im_off = _aot_rpa_guard(
                rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w123=False, packed=packed
            )
            im_on = _aot_rpa_guard(
                rm_g, is_tp16=is_tp16, B_g=B_g, pps_g=pps_g, sw=sw, enable_w123=True, packed=packed
            )
            print(
                f"W123_GUARD {glbl}: off={im_off:.1f}KB -> on={im_on:.1f}KB (d={im_on - im_off:+.1f}KB)",
                flush=True,
            )
            self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{glbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
