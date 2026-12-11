# SPDX-License-Identifier: Apache-2.0
"""Wave-111 (dec-rpa-w111): TP=16 BD4 SHFP8 B=64 pps>160 c4k + pg=2/pbp=32/s=4 guards, Interpret & TPU7x AOT."""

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


class TestMuseDecRpaW111Bd4Shfp8B64(unittest.TestCase):
    """Verify w111 TP=16 BD4 SHFP8 B=64 c4k + pg=2/pbp=32/s=4 promotion & guards."""

    def test_w111_tp16_bd4_shfp8_b64_guards_and_aot(self):
        """Verify plan gates/opt-outs (pps=96/160/272/544) & K=60 TPU7x AOT for B=64 SHFP8."""
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_kernel as mkb,
            b1_moe_b2_kn_kernel as mkkn,
        )

        rm_16_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        for lbl, rm, pps, k2, want in (
            ("p544_promoted", rm_16_sh, 544, False, (4096, 4, 2, 32, 0)),
            ("p272_promoted", rm_16_sh, 272, False, (4096, 4, 2, 32, 0)),
            ("p160_short_guard", rm_16_sh, 160, False, (8192, 4, 4, 8, 0)),
            ("p96_short_guard", rm_16_sh, 96, False, (8192, 4, 4, 8, 0)),
            ("opt_c8192", f"{rm_16_sh},c8192", 544, False, (8192, 4, 4, 8, 0)),
            ("opt_privg4", f"{rm_16_sh},privg4", 544, False, (8192, 4, 4, 8, 0)),
            ("opt_privg2", f"{rm_16_sh},privg2", 544, False, (8192, 4, 4, 8, 0)),
            ("opt_noprivgrp", f"{rm_16_sh},noprivgrp", 544, False, (8192, 4, 1, 0, 0)),
            ("opt_s3", f"{rm_16_sh},s3", 544, False, (8192, 3, 4, 8, 0)),
            ("opt_s4", f"{rm_16_sh},s4", 544, False, (8192, 4, 4, 8, 0)),
            ("k2_guard", rm_16_sh, 544, True, (8192, 3, 2, 8, 0)),
        ):
            c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                rm,
                sliding_window=None,
                pages_per_seq=pps,
                phys_page_rows=128,
                kv_pack_bd4=True,
                kv_pack_dense2=False,
                b_tokens=64,
                max_num_seqs=64,
                shared_group_size=64,
                has_shared_prefix=True,
                allow_large_b=False,
                world_size=16,
                k2_fused=k2,
            )
            self.assertTrue(ok, lbl)
            self.assertEqual(
                (c.chunk_sz, c.num_slots, c.priv_group_size, c.priv_blk_pages, c.sh_sub_chunk),
                want,
                f"{lbl}: {c}",
            )
            self.assertEqual(spg, max(c.max_ring_pages, want[2] * want[3]), f"{lbl}: spg={spg}")

        # K=60 TPU7x AOT for pps=272 (128K) & pps=544 (256K)
        s = jax.ShapeDtypeStruct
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
        v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + 640 + 512
        rm_swa = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        env_a = {
            "SGLANG_TPU_KV_PACK_HEADS": "0",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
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
        for lbl, pps, im_cap in (("tp16_sh_b64_128k", 272, 4800.0), ("tp16_sh_b64_256k", 544, 4800.0)):
            args_kn = (
                s((1,), jnp.int32),
                s((8, 8192), jnp.float32),
                s((64, 512), jnp.bfloat16),
                s((60, 4), jnp.int32),
                s((64,), jnp.int32),
                s((64 * pps,), jnp.int32),
                s((64 * pps,), jnp.int32),
                s((65,), jnp.int32),
                s((65,), jnp.int32),
                s((3,), jnp.int32),
                s((4,), jnp.int32),
                s((60, 512, 8192), jnp.float8_e4m3fn),
                s((60, 8192, 2048), jnp.float8_e4m3fn),
                s((60, 8192, 256), jnp.bfloat16),
                s((60, 16, 512, 8192), jnp.uint32),
                s((60, 16, 16, 8192), jnp.bfloat16),
                s((60, 16, 512, 4096), jnp.uint32),
                s((60, 16, 16, 4096), jnp.bfloat16),
                s((60, 4096, 4096), jnp.float8_e4m3fn),
                s((60, 8192, 640), jnp.float8_e4m3fn),
                s((60, 8192, 512), jnp.float8_e4m3fn),
                s((60, 2, v_cols), jnp.float32),
                s((45, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((15, 516, 128, 1, 4, 128), jnp.float8_e4m3fn),
                s((64, 2, 128), jnp.float32),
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
                            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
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
                                rpa_mode_str_swa=rm_swa,
                                rpa_mode_str_ful=rm_16_sh,
                                kv_pack_dense2=False,
                                kv_pack_bd4=True,
                                allow_large_b=False,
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
            print(f"W111_AOT {lbl}: IMEM={im_kb:.1f}KB (cap={im_cap:.1f}KB)", flush=True)
            self.assertGreater(im_kb, 0.0)
            self.assertLessEqual(im_kb, im_cap, f"{lbl}: IMEM={im_kb:.1f}KB > {im_cap:.1f}KB")
            del comp
            gc.collect()
            jax.clear_caches()

    def test_w111_tp16_bd4_shfp8_b64_interpret_parity(self):
        """Race-checked NaN-poisoned Interpret parity for c4k+pg2/pbp32/s4 vs c8k+pg4/pbp8/s4 (<=1 BF16 ULP)."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
            skip_floating_point_ops=False,
        )
        rng = np.random.default_rng(20261110)
        orig_parse = rpa_mod.parse_decode_fast_config
        B, pps, sh_g, n_act = 64, 96, 20, 62
        tails = [0, 1, 137, 512, 1025, 4096, 8192, 16385]
        kvl = np.array([sh_g * 512 + tails[i % len(tails)] for i in range(B)], dtype=np.int32)
        kvl[n_act:] = 0
        pg_mat = np.zeros((B, pps), dtype=np.int32)
        pg_mat[:, :sh_g] = np.arange(sh_g, dtype=np.int32)
        pg_mat[:, sh_g:] = (sh_g + rng.permutation(B * (pps - sh_g)).astype(np.int32)).reshape(
            B, pps - sh_g
        )
        pool = sh_g + B * (pps - sh_g) + 8
        kvc_u8 = rng.integers(0x30, 0x3D, size=(pool, 128, 1, 4, 128), dtype=np.uint8)
        for s_i in range(B):
            end_t = max(int(kvl[s_i]) - 1, 0) if s_i < n_act else 0
            hi_p = end_t // 512
            for p_i in range(sh_g, pps):
                if s_i >= n_act or p_i > hi_p:
                    kvc_u8[pg_mat[s_i, p_i]] = 0x7F
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q = jnp.asarray(rng.standard_normal((1, B, 8, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((B, 512)) * 0.1, jnp.bfloat16)
        cq = jnp.asarray(
            np.concatenate([np.arange(n_act + 1), np.full((B - n_act,), n_act)], dtype=np.int32)
        )
        ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dt = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
        sp = jnp.asarray([sh_g], dtype=jnp.int32)
        rm_sh = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"

        def _run(ov):
            c_sz, mrp, pg, pbp, ns = ov
            with mock.patch.object(
                rpa_mod,
                "parse_decode_fast_config",
                side_effect=lambda *a, **kw: dataclasses.replace(
                    orig_parse(*a, **kw),
                    chunk_sz=c_sz,
                    max_ring_pages=mrp,
                    sh_sub_chunk=0,
                    priv_group_size=pg,
                    priv_blk_pages=pbp,
                    num_slots=ns,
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
                    mode_str=rm_sh,
                    decode_query_size=1,
                    fused_out_pack=2,
                    prepared_inputs=True,
                    gate=gt,
                    out_norm_eps=1e-5,
                    kv_pack_bd4=True,
                    kv_pack_dense2=False,
                    shared_pages=sp,
                    interpret=ip_race,
                )[0]

        o_ref = _run((8192, 16, 4, 8, 4))
        o_new = _run((4096, 8, 2, 32, 4))
        r_np = np.asarray(o_ref, np.float32)[:n_act]
        n_np = np.asarray(o_new, np.float32)[:n_act]
        md = float(np.max(np.abs(r_np - n_np)))
        cos = float(np.sum(r_np * n_np) / (np.linalg.norm(r_np) * np.linalg.norm(n_np) + 1e-12))
        self.assertTrue(np.all(np.isfinite(n_np)), "non-finite")
        print(f"W111_INTERP_PARITY: md={md} cos={cos}", flush=True)
        self.assertLessEqual(md, 0.00390625, f"md={md} cos={cos}")
        self.assertGreaterEqual(cos, 0.99999, f"cos={cos}")


if __name__ == "__main__":
    unittest.main()
