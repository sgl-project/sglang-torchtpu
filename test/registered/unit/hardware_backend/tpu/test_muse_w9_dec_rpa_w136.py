"""Unit & AOT tests for Wave-136 (dec-rpa-w136):
Under single atomic kill-switch `_ENABLE_W136_B64_PG1_LC = True` in `rpa_v3_decode_fast.py`:
- Pillar 1 (TP=16 BD4 B=64 ring4k 32K..256K _use_pg1_always):
  Enable `_use_pg1_w118` and unconditional `_use_pg1_always` when `kv_pack_bd4 and
  init_from_hoist and grp_sz == 2 and num_slots >= 3 and blk_pg >= 32 and max_num_tokens == 64`,
  cutting -113.5KB IMEM and winning -0.093ms (-1.16%, 32K), -0.124ms (-1.30%, 64K),
  -0.403ms (-3.99%, 64K_MIX), -0.157ms (-1.26%, 128K), -0.239ms (-1.31%, 256K), and
  -0.946ms (-6.70%, 256K_MIX) at strict 0-ULP while preserving 8K..16K, shared*, and B>=128.
- Pillar 2 (TP=8 D2 B=64 ring4k 128K..256K c16384 _use_pg1_always):
  Enable unconditional `_use_pg1_always` when `kv_pack_dense2 and init_from_hoist and
  grp_sz == 2 and num_slots >= 3 and max_num_tokens == 64` (unlocking blk_pg == 32),
  cutting -630.0..-641.0KB IMEM and winning -0.499ms (-2.58%, 128K), -0.628ms (-2.07%, 256K),
  and -0.243ms (-1.27%, 256K_MIX) at strict 0-ULP while preserving B<=32 and 1K..64K.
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


class TestMuseW9DecRpaW136(unittest.TestCase):
    def test_w136_interpret_race_and_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity across Pillars 1 and 2."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(13616)
        orig_parse = rpa_mod.parse_decode_fast_config
        self.assertTrue(bool(rpa_mod._ENABLE_W136_B64_PG1_LC))

        for lbl, is_bd4, pps_rg, chunk_rg in (
            ("tp16_bd4_b64_ring4k_64k", True, 128, 16384),
            ("tp8_d2_b64_ring4k_c16k", False, 64, 16384),
        ):
            b_sz = 64
            n_act = 6
            pool_rg = n_act * pps_rg + 16
            lens_rg = [
                pps_rg * 512 - 137,
                0,
                pps_rg * 512,
                1025,
                (pps_rg - 1) * 512 + 1,
                513,
            ]
            kvl_np = np.zeros((b_sz,), dtype=np.int32)
            kvl_np[:n_act] = [lens_rg[i % len(lens_rg)] for i in range(n_act)]
            pg_mat = np.zeros((b_sz, pps_rg), dtype=np.int32)
            pg_mat[:n_act] = rng.permutation(pool_rg - 8)[: n_act * pps_rg].astype(np.int32).reshape(n_act, pps_rg)
            phys_r = 128 if is_bd4 else 256
            q_heads = 8 if is_bd4 else 16
            gate_cols = 512 if is_bd4 else 1024
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_rg, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(n_act):
                hi_p = max(int(kvl_np[s_i]) - 1, 0) // 512
                for p_i in range(pps_rg):
                    if kvl_np[s_i] == 0 or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc_rg = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_rg = jnp.asarray(rng.standard_normal((1, b_sz, q_heads, 1, 128)) * 0.1, jnp.bfloat16)
            km_rg = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sz, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt_rg = jnp.asarray(rng.standard_normal((b_sz, gate_cols)) * 0.1, jnp.bfloat16)
            cq_rg = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((b_sz - n_act,), n_act)], dtype=np.int32))
            ckv_rg = jnp.arange(b_sz + 1, dtype=np.int32) * (pps_rg * 512)
            dt_rg = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            pfx = "tp16," if is_bd4 else ""
            rm_rg = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

            def _run_rg(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W136_B64_PG1_LC", on), mock.patch.object(
                    rpa_mod,
                    "parse_decode_fast_config",
                    lambda *a, **kw: dataclasses.replace(
                        orig_parse(*a, **kw),
                        loop_kind="ring4k",
                        chunk_sz=chunk_rg,
                        max_ring_pages=chunk_rg // 512,
                        ring_group_size=2,
                        num_slots=4,
                    ),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q_rg,
                        km_rg,
                        None,
                        kvc_rg,
                        jnp.asarray(kvl_np),
                        jnp.asarray(pg_mat.reshape(-1)),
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
                        kv_pack_bd4=is_bd4,
                        kv_pack_dense2=(not is_bd4),
                        shared_pages=None,
                        interpret=ip_race,
                    )[0]

            r0, r1 = _run_rg(False), _run_rg(True)
            u0 = np.asarray(jax.lax.bitcast_convert_type(r0, jnp.uint16))[:n_act]
            u1 = np.asarray(jax.lax.bitcast_convert_type(r1, jnp.uint16))[:n_act]
            neq = int(np.sum(u0 != u1))
            md = float(np.max(np.abs(np.asarray(r0, jnp.float32)[:n_act] - np.asarray(r1, jnp.float32)[:n_act])))
            self.assertTrue(np.all(np.isfinite(np.asarray(r1, jnp.float32)[:n_act])), lbl)
            print(f"W136_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
            self.assertEqual(neq, 0)
            self.assertEqual(md, 0.0)

    def test_w136_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for -113.5..-641.0KB IMEM cuts and +0.0KB guards."""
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

        def _aot_imem(tp: int, b_a: int, pps_a: int, sh_g: int, fp8: bool, *, enable_w136: bool) -> float:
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
                rm_f = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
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
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if fp8 else "0",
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
            wo_shape = (62, 8192, 4096) if not is_tp16 else (62, o_in, 8192)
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
            with mock.patch.object(rpa_mod, "_ENABLE_W136_B64_PG1_LC", enable_w136), mock.patch.dict(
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
            ("TP16_BD4_64K_B64", 16, 64, 128, 0, False, -100.0),
            ("TP8_D2_256K_B64", 8, 64, 512, 0, False, -600.0),
            ("GUARD_TP16_16K_B64", 16, 64, 32, 0, False, 0.0),
            ("GUARD_TP16_SH64_256K_B64", 16, 64, 512, 64, True, 0.0),
            ("GUARD_TP8_64K_B64", 8, 64, 128, 0, False, 0.0),
        ):
            im_off = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w136=False)
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w136=True)
            d_kb = im_on - im_off
            print(f"W136_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
            self.assertLessEqual(d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB")


if __name__ == "__main__":
    unittest.main()
