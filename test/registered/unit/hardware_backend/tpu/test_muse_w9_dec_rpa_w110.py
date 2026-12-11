# SPDX-License-Identifier: Apache-2.0
"""Wave-110 (dec-rpa-w110): STRICT 0-ULP skip0_v4 Interpret race/NaN parity & TPU7x AOT tests."""

from __future__ import annotations

import dataclasses
import gc
import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


class TestMuseDecRpaW110Skip0(unittest.TestCase):
    """Verify w110 outer _batch_has_dead skip-dead dispatch in rpa_v3_decode_fast."""

    def test_w110_skip0_v4_interpret_0ulp_parity(self):
        """Eager race-checked NaN-poisoned Interpret STRICT 0-ULP parity across ring4k & shared64."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261100)
        orig_parse = rpa_mod.parse_decode_fast_config

        def _check_case(
            label: str,
            *,
            B: int,
            pps: int,
            sh_g: int,
            n_act: int,
            kvl_list: list[int],
            rm_str: str,
            kv_pack_bd4: bool,
            kv_pack_dense2: bool,
            cfg_ov: dict | None = None,
        ):
            kvl_np = np.array(kvl_list, dtype=np.int32)
            assert kvl_np.shape == (B,)
            kvl_np[n_act:] = 0
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            if sh_g > 0:
                pg_mat[:, :sh_g] = np.arange(sh_g, dtype=np.int32)
                pg_mat[:, sh_g:] = (
                    sh_g + rng.permutation(B * (pps - sh_g)).astype(np.int32)
                ).reshape(B, pps - sh_g)
                pool = sh_g + B * (pps - sh_g) + 8
            else:
                pool = B * pps + 16
                pg_mat = rng.permutation(pool - 8)[: B * pps].astype(np.int32).reshape(B, pps)

            phys_r = 128 if kv_pack_bd4 else 256
            kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, phys_r, 1, 4, 128), dtype=np.uint8)
            # Poison unused & out-of-range tail slots with FP8 NaN (0x7F) to prove zero leaked reads.
            for s_i in range(B):
                end_t = max(int(kvl_np[s_i]) - 1, 0) if s_i < n_act else 0
                hi_p = end_t // 512
                for p_i in range(sh_g, pps):
                    if s_i >= n_act or int(kvl_np[s_i]) <= 1 or p_i > hi_p:
                        kvc_u8[pg_mat[s_i, p_i]] = 0x7F
            kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
            if kv_pack_bd4:
                q = jnp.asarray(rng.standard_normal((1, B, 8, 1, 128)) * 0.1, jnp.bfloat16)
                gt = jnp.asarray(rng.standard_normal((B, 512)) * 0.1, jnp.bfloat16)
            else:
                q = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
                gt = jnp.asarray(rng.standard_normal((B, 1024)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            cq = jnp.asarray(
                np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32)
            )
            ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
            dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
            sp = jnp.asarray([sh_g] * max(1, B // 64), dtype=jnp.int32) if sh_g > 0 else None

            def _run(enable_skip0: bool):
                def _parse(*a, **kw):
                    c = orig_parse(*a, **kw)
                    return dataclasses.replace(c, **cfg_ov) if cfg_ov else c

                with (
                    mock.patch.object(rpa_mod, "_ENABLE_RG_SKIP0_V4", enable_skip0),
                    mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_parse),
                ):
                    return rpa_mod.run_decode_fast_rpa(
                        q,
                        km,
                        None,
                        kvc,
                        jnp.asarray(kvl_np),
                        jnp.asarray(pg_mat.reshape(-1)),
                        cq,
                        ckv,
                        dt,
                        sm_scale=128.0 ** -0.5,
                        sliding_window=None,
                        k_scale=0.1,
                        v_scale=0.1,
                        mode_str=rm_str,
                        decode_query_size=1,
                        fused_out_pack=2,
                        prepared_inputs=True,
                        gate=gt,
                        out_norm_eps=1e-5,
                        kv_pack_bd4=kv_pack_bd4,
                        kv_pack_dense2=kv_pack_dense2,
                        shared_pages=sp,
                        interpret=ip_race,
                    )[0]

            o_ref = _run(False)
            o_new = _run(True)
            r_u16 = np.asarray(o_ref).view(np.uint16)
            n_u16 = np.asarray(o_new).view(np.uint16)
            n_f32 = np.asarray(o_new, np.float32)
            r_f32 = np.asarray(o_ref, np.float32)
            neq = int(np.sum(r_u16[:n_act] != n_u16[:n_act]))
            md = float(np.max(np.abs(r_f32[:n_act] - n_f32[:n_act])))
            self.assertTrue(np.all(np.isfinite(n_f32[:n_act])), f"{label}: non-finite")
            self.assertEqual(neq, 0, f"{label}: non-0-ULP mismatch neq={neq} md={md}")
            self.assertEqual(md, 0.0, f"{label}: md={md}")
            print(f"W110_INTERP_0ULP_OK {label}: neq={neq} md={md}", flush=True)

        rm_bd4_rg = "tp16,w8,c8192,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_bd4_sh = "tp16,w8,c8192,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_d2_sh = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        # 1. TP16 BD4 ring4k heterogeneous mixed (dead seqs across blocks 0/1/2 + NaN poison)
        _check_case(
            "bd4_ring4k_mixed_b8",
            B=8,
            pps=64,
            sh_g=0,
            n_act=8,
            kvl_list=[24576 + 137, 8192 + 1, 16384 + 511, 513, 30000, 1, 16384, 4096],
            rm_str=rm_bd4_rg,
            kv_pack_bd4=True,
            kv_pack_dense2=False,
            cfg_ov={"chunk_sz": 8192, "max_ring_pages": 16, "ring_group_size": 4, "num_slots": 3},
        )
        # 2. TP16 BD4 ring4k partial batch (n_act=6 < B=8, padding lanes + zero-page active seq)
        _check_case(
            "bd4_ring4k_partial6_b8",
            B=8,
            pps=64,
            sh_g=0,
            n_act=6,
            kvl_list=[20000, 1, 12000, 8192, 26000, 2049, 0, 0],
            rm_str=rm_bd4_rg,
            kv_pack_bd4=True,
            kv_pack_dense2=False,
            cfg_ov={"chunk_sz": 8192, "max_ring_pages": 16, "ring_group_size": 4, "num_slots": 3},
        )
        # 3. TP16 BD4 ring4k uniform batch (~_batch_has_dead fast path)
        _check_case(
            "bd4_ring4k_uniform_b8",
            B=8,
            pps=64,
            sh_g=0,
            n_act=8,
            kvl_list=[25000] * 8,
            rm_str=rm_bd4_rg,
            kv_pack_bd4=True,
            kv_pack_dense2=False,
            cfg_ov={"chunk_sz": 8192, "max_ring_pages": 16, "ring_group_size": 4, "num_slots": 3},
        )
        # 4. TP16 BD4 shared64 pg=2/pbp=32 heterogeneous + zero-private-tail + partial batch
        sh_tails_bd4 = [0, 1, 513, 16384 + 17, 32768 + 300, 1024, 32768, 8192]
        _check_case(
            "bd4_sh64_pg2_p32_mixed_partial",
            B=64,
            pps=96,
            sh_g=16,
            n_act=61,
            kvl_list=[16 * 512 + sh_tails_bd4[i % len(sh_tails_bd4)] for i in range(64)],
            rm_str=rm_bd4_sh,
            kv_pack_bd4=True,
            kv_pack_dense2=False,
            cfg_ov={"priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 3},
        )
        # 5. TP8 D2 shared64 pg=2/pbp=16 heterogeneous + zero-private-tail
        sh_tails_d2 = [0, 137, 8192 + 5, 16384 + 311, 2048, 24576 + 1, 8192, 512]
        _check_case(
            "d2_sh64_pg2_p16_mixed",
            B=64,
            pps=72,
            sh_g=16,
            n_act=63,
            kvl_list=[16 * 512 + sh_tails_d2[i % len(sh_tails_d2)] for i in range(64)],
            rm_str=rm_d2_sh,
            kv_pack_bd4=False,
            kv_pack_dense2=True,
            cfg_ov={"priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 3},
        )
        # 6. TP8 D2 shared64 pg=4/pbp=8 heterogeneous (blk_pg==8 dense2 path)
        _check_case(
            "d2_sh64_pg4_p8_mixed",
            B=64,
            pps=72,
            sh_g=16,
            n_act=64,
            kvl_list=[16 * 512 + sh_tails_d2[i % len(sh_tails_d2)] for i in range(64)],
            rm_str=rm_d2_sh,
            kv_pack_bd4=False,
            kv_pack_dense2=True,
            cfg_ov={"priv_group_size": 4, "priv_blk_pages": 8, "num_slots": 3},
        )

    def test_w110_skip0_v4_tpu7x_aot(self):
        """Verify K=60 TPU7x AOT VMEM & IMEM cleanliness for w110 skip0_v4 across TP=8 & TP=16."""
        from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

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
        rm_16_rg = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        rm_16_bf = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_16_sh = "tp16,w8,c4096,shared64,shfp8,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_8_bf = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

        for lbl, tp, B_a, rm_f, sh_g, pps, im_cap in (
            ("tp16_rg_b64", 16, 64, rm_16_rg, 0, 544, 5200.0),
            ("tp16_rg_b256", 16, 256, rm_16_rg, 0, 520, 4600.0),
            ("tp16_bf_sh64_b128", 16, 128, rm_16_bf, 64, 544, 5400.0),
            ("tp16_sh_sh64_b384", 16, 384, rm_16_sh, 64, 544, 5400.0),
            ("tp8_bf_sh64_b64", 8, 64, rm_8_bf, 64, 544, 6300.0),
            ("tp8_bf_sh64_b128", 8, 128, rm_8_bf, 64, 544, 6000.0),
            ("tp8_bf_sh64_b256", 8, 256, rm_8_bf, 64, 544, 5500.0),
            ("tp8_bf_sh64_b384", 8, 384, rm_8_bf, 64, 544, 5200.0),
        ):
            is16 = tp == 16
            mesh = mesh16 if is16 else mesh8
            n_ch = tp // 2
            e_loc = 256 // tp
            o_in = 8192 // tp
            qkv_c = 640 if is16 else 1280
            phys_r = 128 if is16 else 256
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            rm_s = ("tp16," if is16 else "") + "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
            df_len = (3 + max(1, B_a // sh_g)) if sh_g > 0 else 3
            env_a = {
                "SGLANG_TPU_KV_PACK_HEADS": "0" if is16 else "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0" if is16 else "1",
                "SGLANG_TPU_KV_PACK_BD4": "1" if is16 else "0",
                **({} if is16 else {
                    "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                }),
                "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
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
                s((B_a * pps,), jnp.int32),
                s((B_a * pps,), jnp.int32),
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
            print(f"W110_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()


if __name__ == "__main__":
    unittest.main()
