"""Unit & AOT tests for Wave-130 (dec-rpa-w130):
- TP=8 D2 BF128 B=128 4-QT lazy-state K/V-split promotion (`max_num_tokens >= 128`).
- TP=16 BD4 `_exp2_fold_col_bd4(..., depth_first=True)` unification in `_use_h1_sh` `_tail_path_compact` & `_accum_blk`.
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


class TestMuseW9DecRpaW130(unittest.TestCase):
    def test_w130_interpret_0ulp_parity(self):
        """Race-detected eager NaN Interpret 0-ULP parity across all 3 dec-rpa-w130 optimizations."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = _make_eager_nan_interpret()
        rng = np.random.default_rng(13007)
        orig_parse = rpa_mod.parse_decode_fast_config
        self.assertTrue(bool(rpa_mod._ENABLE_W130_4QT_B128_TAIL_DF))

        def _check_shared(
            lbl: str,
            *,
            is_tp16: bool,
            b_sz: int,
            n_act: int,
            pps: int,
            sh_pgs: int,
            sh_grp: int,
            chunk_sz: int,
            sub_chunk: int,
            ns: int,
            rm: str,
        ):
            phys_r = 128 if is_tp16 else 256
            tails = [0, 1, 137, 512, 1025, 4096]
            kvl = np.array(
                [sh_pgs * 512 + min(tails[i % len(tails)], (pps - sh_pgs) * 512) for i in range(b_sz)],
                dtype=np.int32,
            )
            kvl[n_act:] = 0
            pg_mat = np.zeros((b_sz, pps), dtype=np.int32)
            if sh_pgs > 0:
                pg_mat[:, :sh_pgs] = np.arange(sh_pgs, dtype=np.int32)
            pg_mat[:, sh_pgs:] = (
                sh_pgs + rng.permutation(b_sz * (pps - sh_pgs)).astype(np.int32)
            ).reshape(b_sz, pps - sh_pgs)
            pool = sh_pgs + b_sz * (pps - sh_pgs) + 8
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            for s_i in range(b_sz):
                end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_pgs, pps):
                    if s_i >= n_act or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q_shape = (1, b_sz, 8, 2, 128) if is_tp16 else (1, b_sz, 16, 1, 128)
            q = jnp.asarray(rng.standard_normal(q_shape) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_sz, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            o_in = 512 if is_tp16 else 1024
            gt = jnp.asarray(rng.standard_normal((b_sz, o_in)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((b_sz - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(b_sz + 1, dtype=np.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            sp = jnp.asarray([sh_pgs] * max(1, b_sz // sh_grp), dtype=np.int32) if sh_grp > 0 else None
            mrp = chunk_sz // 512
            pg = 2 if sh_grp > 0 else 1
            pbp = (32 if is_tp16 else 16) if sh_grp > 0 else 0

            def _run(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W130_4QT_B128_TAIL_DF", on):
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
                            shared_q_tile=512,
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

            ref = _run(False)
            new = _run(True)
            r_np = np.asarray(ref, dtype=np.float32)
            n_np = np.asarray(new, dtype=np.float32)
            ru = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16))
            nu = np.asarray(jax.lax.bitcast_convert_type(new, jnp.uint16))
            neq = int(np.sum(ru != nu))
            md = float(np.max(np.abs(r_np - n_np)))
            print(f"W130_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
            self.assertTrue(np.all(np.isfinite(n_np)), f"{lbl}: non-finite output")
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        def _check_pk2(lbl: str, *, b_sz: int, n_act: int):
            rng_p = np.random.default_rng(13011 + b_sz)
            pps = 16
            kvl = np.array([15 * 512 + ((i * 73) % 512) + 1 for i in range(b_sz)], dtype=np.int32)
            kvl[n_act:] = 0
            pg_mat = rng_p.permutation(b_sz * pps).astype(np.int32).reshape(b_sz, pps)
            pool = b_sz * pps + 4
            kvc_u8 = rng_p.integers(0x30, 0x3D, size=(pool, 256, 1, 4, 128), dtype=np.uint8)
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            q = jnp.asarray(rng_p.standard_normal((1, b_sz, 16, 1, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng_p.integers(0x30, 0x3D, size=(b_sz, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng_p.standard_normal((b_sz, 1024)) * 0.1, jnp.bfloat16)
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((b_sz - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(b_sz + 1, dtype=np.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=np.int32)
            rm = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

            def _run(on: bool):
                with mock.patch.object(rpa_mod, "_ENABLE_W130_4QT_B128_TAIL_DF", on):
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
                        sliding_window=2047,
                        k_scale=0.1,
                        v_scale=0.1,
                        mode_str=rm,
                        decode_query_size=1,
                        fused_out_pack=2,
                        prepared_inputs=True,
                        gate=gt,
                        out_norm_eps=1e-5,
                        kv_pack_bd4=False,
                        kv_pack_dense2=True,
                        interpret=ip_race,
                    )[0]

            ref = _run(False)
            new = _run(True)
            ru = np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16))
            nu = np.asarray(jax.lax.bitcast_convert_type(new, jnp.uint16))
            neq = int(np.sum(ru != nu))
            md = float(np.max(np.abs(np.asarray(ref, dtype=np.float32) - np.asarray(new, dtype=np.float32))))
            print(f"W130_INTERP {lbl}: neq={neq} max_abs={md:.6g}", flush=True)
            self.assertEqual(neq, 0, f"{lbl}: expected strict 0-ULP, got neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{lbl}: expected md=0.0, got md={md}")

        _check_shared(
            "tp8_d2_bf128_b128_4qt",
            is_tp16=False,
            b_sz=128,
            n_act=99,
            pps=24,
            sh_pgs=19,
            sh_grp=128,
            chunk_sz=8192,
            sub_chunk=2048,
            ns=5,
            rm="w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
        )
        _check_shared(
            "tp16_bd4_bf128_b128_tail_df",
            is_tp16=True,
            b_sz=128,
            n_act=101,
            pps=23,
            sh_pgs=19,
            sh_grp=128,
            chunk_sz=8192,
            sub_chunk=2048,
            ns=4,
            rm="tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
        )
        _check_shared(
            "tp16_bd4_bf64_b128_accumblk_df",
            is_tp16=True,
            b_sz=128,
            n_act=95,
            pps=23,
            sh_pgs=19,
            sh_grp=64,
            chunk_sz=4096,
            sub_chunk=2048,
            ns=4,
            rm="tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
        )
        _check_pk2("tp8_d2_b256_pk2_t64", b_sz=256, n_act=213)

    def test_w130_k62_tpu7x_aot_imem_and_guards(self):
        """Compile K=62 TPU7x superkernel for IMEM delta & B=64/B=128-SH128 guard verification."""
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

        def _aot_imem(
            tp: int,
            b_a: int,
            pps_a: int,
            sh_g: int,
            fp8: bool,
            *,
            enable_w130: bool,
        ) -> float:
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
            if sh_g > 0:
                rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                fp8_tok = "shfp8," if fp8 else ""
                rm_f = f"{pfx}w8,c4096,shared{sh_g},{fp8_tok}q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                df_len = 3 + max(1, b_a // sh_g)
            else:
                rm_s = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
                rm_f = rm_s
                df_len = 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is_tp16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is_tp16 else "0",
                **({} if is_tp16 else {"SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1"}),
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
                "SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS": "1",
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
            with mock.patch.dict(os.environ, env_a), mock.patch.object(
                rpa_mod, "_ENABLE_W130_4QT_B128_TAIL_DF", enable_w130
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

        for lbl, tp, b_a, pps_a, sh_g, fp8, max_kb, max_d_kb in (
            ("TP8_SH_D2_BF128_B128", 8, 128, 544, 128, False, 5450.0, 540.0),
            ("TP8_PRV_D2_LIVERG_B256_GUARD", 8, 256, 512, 0, False, 4500.0, 0.0),
            ("TP16_SH_BD4_BF128_B128", 16, 128, 544, 128, False, 4200.0, 0.0),
            ("TP16_SH_BD4_BF64_B128", 16, 128, 544, 64, False, 4320.0, 0.0),
            ("TP8_SH_D2_SH128_B128_GUARD", 8, 128, 544, 128, True, 5670.0, 0.0),
            ("TP8_PRV_D2_B64_GUARD", 8, 64, 4, 0, False, 3960.0, 0.0),
        ):
            im_off = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w130=False)
            im_on = _aot_imem(tp, b_a, pps_a, sh_g, fp8, enable_w130=True)
            d_kb = im_on - im_off
            print(f"W130_AOT {lbl}: {im_off:.1f}->{im_on:.1f}KB ({d_kb:+.1f}KB)", flush=True)
            self.assertLessEqual(im_on, max_kb, f"{lbl}: IMEM {im_on:.1f}KB > {max_kb:.1f}KB")
            self.assertLessEqual(d_kb, max_d_kb + 0.05, f"{lbl}: delta {d_kb:+.1f}KB > {max_d_kb:+.1f}KB")


if __name__ == "__main__":
    unittest.main()
