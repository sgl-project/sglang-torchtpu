"""Unit & AOT tests for Wave-138 (dec-rpa-w138):
Under single atomic kill-switch `_ENABLE_W138_BD4_PG1 = True` in `rpa_v3_decode_fast.py`:
- Pillar 1 (TP=16 BD4 B=384 32K c16384 g=4 _use_pg1_always):
  Enable unconditional `_use_pg1_always` when `kv_pack_bd4 and init_from_hoist and
  grp_sz == 4 and num_slots >= 3 and blk_pg >= 32 and max_num_tokens >= 384`,
  cutting -701.0..-701.5KB IMEM and winning -0.404ms (-1.33%..-1.34%) uniform and
  -0.224..-0.236ms (-0.76%..-0.78%) mix across BF16 & W4A8 at strict 0-ULP while
  preserving B=128 (W4A8 +1.16%..+1.24%), 16K, and B=512.
- Pillar 2 (TP=16 BD4 shared* 32K..80K B>=128 _use_pg1_always):
  Lower `_pps_rg > 160` threshold to `_pps_rg >= 64` for `not init_from_hoist and
  kv_pack_bd4 and grp_sz == 2 and blk_pg == 32 and max_num_tokens in (64, 128, 256, 384)`,
  cutting -370.0..-400.0KB IMEM and winning -0.221..-1.359ms (-1.76%..-4.15%, 14-15/15)
  uniform and -0.095..-0.280ms (-0.49%..-2.34%, 15/15) mix across B=128/256/384 BF16 &
  W4A8 at strict 0-ULP while preserving B=64 (priv_blk=8) and TP=8 D2 untouched (+0.0KB).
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


class TestMuseW9DecRpaW138(unittest.TestCase):
    def test_w138_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity across Pillars 1 and 2."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(13818)
        orig_parse = rpa_mod.parse_decode_fast_config
        self.assertTrue(bool(rpa_mod._ENABLE_W138_BD4_PG1))

        # 1. Pillar 1: TP=16 BD4 B=384 32K ring4k c16384 g=4 (subslice B=384 -> n_act=12)
        b_rg, n_act_rg, pps_rg = 384, 12, 64
        pool_rg = n_act_rg * pps_rg + 16
        lens_rg = [
            pps_rg * 512 - 137,
            0,
            pps_rg * 512,
            1025,
            (pps_rg - 1) * 512 + 1,
            513,
            16384 + 17,
            16384,
            1,
            32767,
            8193,
            2048,
        ]
        kvl_rg = np.zeros((b_rg,), dtype=np.int32)
        kvl_rg[:n_act_rg] = [lens_rg[i % len(lens_rg)] for i in range(n_act_rg)]
        pg_rg = np.zeros((b_rg, pps_rg), dtype=np.int32)
        pg_rg[:n_act_rg] = (
            rng.permutation(pool_rg - 8)[: n_act_rg * pps_rg]
            .astype(np.int32)
            .reshape(n_act_rg, pps_rg)
        )
        kvc_u8_rg = rng.integers(0x30, 0x3D, size=(pool_rg, 128, 1, 4, 128), dtype=np.uint8)
        for s_i in range(n_act_rg):
            hi_p = max(int(kvl_rg[s_i]) - 1, 0) // 512
            for p_i in range(pps_rg):
                if kvl_rg[s_i] == 0 or p_i > hi_p:
                    kvc_u8_rg[pg_rg[s_i, p_i]] = 0x7F
        kvc_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(kvc_u8_rg, jnp.uint8), jnp.float8_e4m3fn
        )
        q_rg = jnp.asarray(rng.standard_normal((1, b_rg, 8, 1, 128)) * 0.1, jnp.bfloat16)
        km_rg = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_rg, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt_rg = jnp.asarray(rng.standard_normal((b_rg, 512)) * 0.1, jnp.bfloat16)
        cq_rg = jnp.asarray(
            np.concatenate([np.arange(n_act_rg + 1), np.full((b_rg - n_act_rg,), n_act_rg)]),
            dtype=jnp.int32,
        )
        ckv_rg = jnp.arange(b_rg + 1, dtype=np.int32) * (pps_rg * 512)
        dt_rg = jnp.asarray([n_act_rg, n_act_rg, n_act_rg], dtype=np.int32)
        rm_rg = "tp16,w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"

        def _run_rg(on: bool):
            with mock.patch.object(rpa_mod, "_ENABLE_W138_BD4_PG1", on), mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    loop_kind="ring4k",
                    chunk_sz=16384,
                    max_ring_pages=32,
                    ring_group_size=4,
                    num_slots=3,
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
                    sm_scale=128.0**-0.5,
                    sliding_window=None,
                    k_scale=0.1,
                    v_scale=0.1,
                    mode_str=rm_rg,
                    decode_query_size=1,
                    fused_out_pack=2,
                    prepared_inputs=True,
                    gate=gt_rg,
                    out_norm_eps=1e-5,
                    kv_pack_bd4=True,
                    kv_pack_dense2=False,
                    shared_pages=None,
                    interpret=ip_race,
                )[0]

        r0, r1 = _run_rg(False), _run_rg(True)
        u0 = np.asarray(jax.lax.bitcast_convert_type(r0, jnp.uint16))[:n_act_rg]
        u1 = np.asarray(jax.lax.bitcast_convert_type(r1, jnp.uint16))[:n_act_rg]
        neq_rg = int(np.sum(u0 != u1))
        md_rg = float(
            np.max(np.abs(np.asarray(r0, jnp.float32)[:n_act_rg] - np.asarray(r1, jnp.float32)[:n_act_rg]))
        )
        self.assertTrue(np.all(np.isfinite(np.asarray(r1, jnp.float32)[:n_act_rg])))
        print(f"W138_INTERP tp16_bd4_b384_c16k_g4: neq={neq_rg} max_abs={md_rg:.6g}", flush=True)
        self.assertEqual(neq_rg, 0)
        self.assertEqual(md_rg, 0.0)

        # 2. Pillar 2: TP=16 BD4 shared* 64K (pps=128 in [64, 160], B=128 SH128 & B=256 BF256)
        for lbl, b_sh, sh_grp, fp8_sh in (
            ("tp16_bd4_b128_64k_sh128", 128, 128, True),
            ("tp16_bd4_b256_64k_bf256", 256, 256, False),
        ):
            n_act_sh, pps_sh, sh_pgs = 8, 128, 8
            pool_sh = sh_pgs + n_act_sh * (pps_sh - sh_pgs) + 16
            priv_lens = [
                (pps_sh - sh_pgs) * 512 - 137,
                16384 + 512 * 3 + 17,
                8192 + 512 * 5 + 17,
                2048,
                513,
                1,
                0,
                32768,
            ]
            kvl_sh = np.zeros((b_sh,), dtype=np.int32)
            kvl_sh[:n_act_sh] = [
                (sh_pgs * 512 + pl_v) if (i != 6) else 0 for i, pl_v in enumerate(priv_lens)
            ]
            pg_sh = np.zeros((b_sh, pps_sh), dtype=np.int32)
            ro_base = np.arange(sh_pgs, dtype=np.int32)
            priv_pool = rng.permutation(np.arange(sh_pgs, pool_sh - 8, dtype=np.int32))
            for s_i in range(n_act_sh):
                pg_sh[s_i, :sh_pgs] = ro_base
                pg_sh[s_i, sh_pgs:] = priv_pool[
                    s_i * (pps_sh - sh_pgs) : (s_i + 1) * (pps_sh - sh_pgs)
                ]
            kvc_u8_sh = rng.integers(0x30, 0x3D, size=(pool_sh, 128, 1, 4, 128), dtype=np.uint8)
            for s_i in range(n_act_sh):
                hi_p = max(int(kvl_sh[s_i]) - 1, 0) // 512
                for p_i in range(sh_pgs, pps_sh):
                    if kvl_sh[s_i] == 0 or p_i > hi_p:
                        kvc_u8_sh[pg_sh[s_i, p_i]] = 0x7F
            kvc_sh = jax.lax.bitcast_convert_type(
                jnp.asarray(kvc_u8_sh, jnp.uint8), jnp.float8_e4m3fn
            )
            q_sh = jnp.asarray(rng.standard_normal((1, b_sh, 8, 1, 128)) * 0.1, jnp.bfloat16)
            km_sh = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sh, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_sh = jnp.asarray(rng.standard_normal((b_sh, 512)) * 0.1, jnp.bfloat16)
            cq_sh = jnp.asarray(
                np.concatenate([np.arange(n_act_sh + 1), np.full((b_sh - n_act_sh,), n_act_sh)]),
                dtype=jnp.int32,
            )
            ckv_sh = jnp.arange(b_sh + 1, dtype=np.int32) * (pps_sh * 512)
            dt_sh = jnp.asarray(
                [n_act_sh, n_act_sh, n_act_sh] + [sh_pgs] * (b_sh // sh_grp), dtype=np.int32
            )
            fp8_tok = "shfp8," if fp8_sh else ""
            rm_sh = (
                f"tp16,w8,c4096,shared{sh_grp},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            )

            def _run_sh(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W138_BD4_PG1", on), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        chunk_sz=16384,
                        max_ring_pages=32,
                        priv_group_size=2,
                        priv_blk_pages=32,
                        sh_sub_chunk=2048,
                        num_slots=3,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q_sh,
                        km_sh,
                        None,
                        kvc_sh,
                        jnp.asarray(kvl_sh),
                        jnp.asarray(pg_sh.reshape(-1)),
                        cq_sh,
                        ckv_sh,
                        dt_sh,
                        sm_scale=128.0**-0.5,
                        sliding_window=None,
                        k_scale=0.1,
                        v_scale=0.1,
                        mode_str=rm_sh,
                        decode_query_size=1,
                        fused_out_pack=2,
                        prepared_inputs=True,
                        gate=gt_sh,
                        out_norm_eps=1e-5,
                        kv_pack_bd4=True,
                        kv_pack_dense2=False,
                        shared_pages=None,
                        interpret=ip_race,
                    )[0]

            s0, s1 = _run_sh(False), _run_sh(True)
            su0 = np.asarray(jax.lax.bitcast_convert_type(s0, jnp.uint16))[:n_act_sh]
            su1 = np.asarray(jax.lax.bitcast_convert_type(s1, jnp.uint16))[:n_act_sh]
            neq_s = int(np.sum(su0 != su1))
            md_s = float(
                np.max(
                    np.abs(np.asarray(s0, jnp.float32)[:n_act_sh] - np.asarray(s1, jnp.float32)[:n_act_sh])
                )
            )
            self.assertTrue(np.all(np.isfinite(np.asarray(s1, jnp.float32)[:n_act_sh])), lbl)
            print(f"W138_INTERP {lbl}: neq={neq_s} max_abs={md_s:.6g}", flush=True)
            self.assertEqual(neq_s, 0)
            self.assertEqual(md_s, 0.0)

    def test_w138_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for Pillar 1-2 IMEM cuts and +0.0KB guards."""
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

        def _aot_imem(tp: int, b_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w138: bool) -> float:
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
            else:
                rm_f = f"{pfx}w8,noadapt,hoistkv,foldcol,batch2,batch4,swanoz,noquest"
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
                "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles" if is_tp16 else "weighted",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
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
                **({"SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS": "1"} if is_tp16 else {}),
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
            wo_shape = (62, 8192, 4096) if ((not is_tp16) and r_pair >= 16) else (62, o_in, 8192)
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
            with mock.patch.object(rpa_mod, "_ENABLE_W138_BD4_PG1", enable_w138), mock.patch.dict(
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
            ("TP16_BD4_32K_B384", 16, 384, 64, 0, False, -600.0),
            ("TP16_BD4_64K_SH128_B128", 16, 128, 128, 128, True, -300.0),
            ("TP16_BD4_64K_BF256_B256", 16, 256, 128, 256, False, -300.0),
            ("TP16_BD4_64K_SH128_B384", 16, 384, 128, 128, True, -300.0),
            ("GUARD_TP16_BD4_32K_B128", 16, 128, 64, 0, False, 0.0),
            ("GUARD_TP16_BD4_16K_B384", 16, 384, 32, 0, False, 0.0),
            ("GUARD_TP16_BD4_64K_BF64_B64", 16, 64, 128, 64, False, 0.0),
            ("GUARD_TP8_D2_64K_BF64_B64", 8, 64, 128, 64, False, 0.0),
            ("GUARD_TP8_D2_256K_B128", 8, 128, 512, 0, False, 0.0),
        ):
            im_off = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w138=False)
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w138=True)
            d_kb = im_on - im_off
            print(f"W138_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
            self.assertLessEqual(d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB")
            if lbl.startswith("GUARD_"):
                self.assertAlmostEqual(im_on, im_off, delta=0.05, msg=f"{lbl}: expected exact +0.0KB guard")


if __name__ == "__main__":
    unittest.main()
