# SPDX-License-Identifier: Apache-2.0
"""Unit tests, race-detected Interpret 0-ULP parity, and TPU7x K=62 AOT guards for dec-rpa-w129."""
from __future__ import annotations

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


class TestMuseW9DecRpaW129(unittest.TestCase):
    """Strict 0-ULP parity, race freedom, and TPU7x K=62 AOT guards for dec-rpa-w129."""

    def test_w129_interpret_race_and_0ulp_parity(self):
        """Race-detected Interpret 0-ULP parity for _exp2_fold_col_bd4(depth_first=True) & TP=8 B>=384 pk2 t64."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        self.assertTrue(bool(rpa_mod._ENABLE_W129_EXP2_DF_TP8_PK2_T64))
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261230)

        def _check(
            lbl: str,
            *,
            is_tp16: bool,
            b_sz: int,
            n_act: int,
            pps_i: int,
            rm: str,
            sw: int | None,
            sh_grp: int = 0,
            sh_pgs: int = 0,
        ):
            phys_r = 128 if is_tp16 else 256
            kvl = np.zeros((b_sz,), dtype=np.int32)
            lens = [1, 137, 2049, 4096, 8192]
            for i in range(n_act):
                kvl[i] = min(sh_pgs * 512 + lens[i % len(lens)], pps_i * 512)
            ro_base, n_ro = sh_pgs, 16
            wr_base = ro_base + n_ro
            poison_pg = wr_base + b_sz
            pool = poison_pg + 1
            pg_mat = np.full((b_sz, pps_i), poison_pg, dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            for i in range(n_act):
                if kvl[i] <= 0:
                    continue
                hi_p = (int(kvl[i]) - 1) // 512
                if hi_p > sh_pgs:
                    pg_mat[i, sh_pgs:hi_p] = ro_base + ((np.arange(hi_p - sh_pgs, dtype=np.int32) + i * 3) % n_ro)
                if hi_p >= sh_pgs:
                    pg_mat[i, hi_p] = wr_base + i
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            kvc_u8[poison_pg] = 0x7F
            kvc = lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, b_sz, 8, 2, 128) if is_tp16 else (1, b_sz, 16, 1, 128)
            q = jnp.asarray((rng.standard_normal(q_shape) * 0.15).astype(np.float32), jnp.bfloat16)
            km = lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sz, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((b_sz, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((b_sz - n_act,), n_act)], dtype=np.int32))
            ckv = jnp.arange(b_sz + 1, dtype=np.int32) * (pps_i * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, b_sz // sh_grp), dtype=np.int32) if sh_grp > 0 else None

            def _run(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W129_EXP2_DF_TP8_PK2_T64", on):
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
            neq = int(np.sum(np.asarray(lax.bitcast_convert_type(o_ref, jnp.uint16))[:n_act] != np.asarray(lax.bitcast_convert_type(o_new, jnp.uint16))[:n_act]))
            kv_neq = int(np.sum(np.asarray(lax.bitcast_convert_type(kv_ref, jnp.uint8)) != np.asarray(lax.bitcast_convert_type(kv_new, jnp.uint8))))
            md = float(np.max(np.abs(np.asarray(o_ref, np.float32)[:n_act] - np.asarray(o_new, np.float32)[:n_act])))
            self.assertTrue(np.all(np.isfinite(np.asarray(o_new, np.float32)[:n_act])))
            print(f"W129_INTERP {lbl}: neq={neq} kv_neq={kv_neq} md={md:.6g}", flush=True)
            self.assertEqual(neq, 0)
            self.assertEqual(kv_neq, 0)
            self.assertEqual(md, 0.0)

        _check(
            "tp16_bd4_sh64_b128_df",
            is_tp16=True, b_sz=128, n_act=107, pps_i=24,
            rm="tp16,w8,c4096,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=64, sh_pgs=8,
        )
        _check(
            "tp16_bd4_sh128_b128_df",
            is_tp16=True, b_sz=128, n_act=109, pps_i=24,
            rm="tp16,w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=8,
        )
        _check(
            "tp8_d2_b384_liverg_pk2t64",
            is_tp16=False, b_sz=384, n_act=317, pps_i=10,
            rm="w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest",
            sw=None,
        )
        _check(
            "tp8_d2_b128_sh128_pk2t32_guard",
            is_tp16=False, b_sz=128, n_act=111, pps_i=24,
            rm="w8,c4096,shared128,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
            sw=None, sh_grp=128, sh_pgs=8,
        )

    def test_w129_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 superkernel on TPU7x topology to verify IMEM and B=64/B=256 guards."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        self.assertTrue(rpa_mod._ENABLE_W129_EXP2_DF_TP8_PK2_T64)
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        s = jax.ShapeDtypeStruct

        base_env = {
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
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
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
            "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
            "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
            "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
            "SGLANG_TPU_RPA_V3_DECODE_QUEST_TOP_K": "0",
            "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0",
        }

        def _compile_k62(tp: int, b_w: int, pps_f: int, *, shfp8: bool, shared_ful: bool, on: bool) -> float:
            bd4 = tp == 16
            mesh = mesh16 if bd4 else mesh8
            pfx = "tp16," if bd4 else ""
            rm_swa = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest" if shared_ful else f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
            sh_tok = "shared128,shfp8," if shfp8 else "shared128,"
            rm_ful = f"{pfx}w8,c4096,{sh_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest" if shared_ful else f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
            e_loc, n_rep, phys, k_tot = 256 // tp, 4, (128 if bd4 else 256), 62
            o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
            r_pair = b_w // (tp // 2)
            wo_shape = (k_tot, 8192, 4096) if ((not bd4) and r_pair >= 16) else (k_tot, o_in, 8192)
            v_cols = (
                (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
                // 128
            ) * 128
            k_qkv = k_tot - 1
            dist_f_len = (3 + max(1, b_w // 128)) if shared_ful else 3
            raw_args = [
                s((k_qkv, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((b_w, o_in), jnp.bfloat16),
                s((b_w,), jnp.int32), s((b_w * pps_f,), jnp.int32), s((b_w * pps_f,), jnp.int32),
                s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
                s(wo_shape, jnp.float8_e4m3fn), s((k_tot, 8192, 2048), jnp.float8_e4m3fn),
                s((k_tot, 8192, 256), jnp.bfloat16),
                s((k_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((k_tot, e_loc, 8, 8192), jnp.bfloat16),
                s((k_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((k_tot, e_loc, 8, 4096), jnp.bfloat16),
                s((k_tot, 4096, 4096), jnp.float8_e4m3fn), s((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
                s((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
                s((k_tot, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32), s((k_tot, 4), jnp.float32),
                s((k_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((k_tot, n_rep, 8, 8192), jnp.bfloat16),
                s((k_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((k_tot, n_rep, 8, 4096), jnp.bfloat16),
                s((k_tot, 4, tp * n_rep), jnp.int32),
            ]
            env_case = {
                **base_env,
                "SGLANG_TPU_KV_PACK_HEADS": "0" if bd4 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if shfp8 else "0",
                **({} if bd4 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
            }
            jax.clear_caches()
            with mock.patch.dict(os.environ, env_case), mock.patch.object(
                rpa_mod, "_ENABLE_W129_EXP2_DF_TP8_PK2_T64", on
            ), jax.set_mesh(mesh):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
                comp = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1], a[2], a[0], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                            a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                            a[20], a[21], a[22],
                            cos_sin_step=a[23], free_params_stack=a[24],
                            rep_w1_stack=a[25], rep_s1_stack=a[26], rep_w2_stack=a[27], rep_s2_stack=a[28],
                            replica_meta_stack=a[29], k_summary_full=None,
                            world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_swa, rpa_mode_str_ful=rm_ful,
                            kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                            replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=(b_w >= 128),
                            final_norm_only_last=True, final_eps=1e-5, final_scale_input=False,
                        ),
                        mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(*sh).compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
            jax.clear_caches()
            gc.collect()
            return im_kb

        for lbl, tp, b_w, pps_f, shfp8, sh_ful, max_delta in (
            ("TP8_LIVERG_D2_B64_1K", 8, 64, 4, False, False, 0.0),
            ("TP8_SH_D2_SH128_B256", 8, 256, 544, True, True, 0.0),
            ("TP16_SH_BD4_SH128_B256", 16, 256, 544, True, True, 0.0),
            ("TP16_SH_BD4_SH128_B384", 16, 384, 544, True, True, 0.0),
            ("TP8_SH_D2_SH128_B384", 8, 384, 544, True, True, 50.0),
        ):
            im_off = _compile_k62(tp, b_w, pps_f, shfp8=shfp8, shared_ful=sh_ful, on=False)
            im_on = _compile_k62(tp, b_w, pps_f, shfp8=shfp8, shared_ful=sh_ful, on=True)
            print(f"W129_AOT {lbl}: off={im_off:.1f}KB on={im_on:.1f}KB delta={im_on - im_off:+.1f}KB", flush=True)
            self.assertLessEqual(im_on - im_off, max_delta, f"{lbl} IMEM delta exceeded: {im_off:.1f} -> {im_on:.1f}KB")


if __name__ == "__main__":
    unittest.main()
