# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, guards, and race-checked Interpret parity tests for w128."""

from __future__ import annotations

import dataclasses
import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w128_kn_batchfull_2s_hoist_shared_fp1_and_oom_rescues_and_aot():
    """Verify w128: 5/5 OOM rescues, 1K/4K batchfull, 2-scope B2 hoisting, TP=8 B=384/512 & TP=16 B=256/128 shared, TP=8 B=256 fast_plan=1, guards & K=60 AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
        "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
        "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
        "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
        "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
    }

    def _run_kn(
        tp: int,
        B_w: int,
        pps_s: int,
        pps_f: int,
        *,
        rm_s: str,
        rm_f: str,
        sh_grp: int = 0,
        lhs_fp8: bool = False,
        tp2_wo_fp8_a2a: bool | None = None,
        compile_aot: bool = False,
    ):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        K60, e_loc, n_rep, phys = 60, 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        r_pair = B_w // (tp // 2)
        wo_shape = (K60, 8192, 4096) if r_pair >= 16 else (K60, o_in, 8192)
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        dist_f_len = 3 + (B_w // sh_grp) if sh_grp > 0 else 3
        raw_args = [
            s((K60, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_s,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((K60, 8192, 2048), jnp.float8_e4m3fn),
            s((K60, 8192, 256), jnp.bfloat16),
            s((K60, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K60, e_loc, 8, 8192), jnp.bfloat16),
            s((K60, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K60, e_loc, 8, 4096), jnp.bfloat16),
            s((K60, 4096, 4096), jnp.float8_e4m3fn), s((K60, 8192, qkv_c), jnp.float8_e4m3fn),
            s((K60, 8192, gate_c), jnp.float8_e4m3fn),
            s((K60, 15, v_cols), jnp.float32), s((45, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((15, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((K60, 4), jnp.float32),
            s((K60, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K60, n_rep, 8, 8192), jnp.bfloat16),
            s((K60, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K60, n_rep, 8, 4096), jnp.bfloat16),
            s((K60, 4, tp * n_rep), jnp.int32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles" if bd4 else "weighted",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
        }
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        im_kb = 0.0
        with (
            mock.patch.dict(os.environ, env_case),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            jax.set_mesh(mesh),
        ):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            lowered = jax.jit(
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
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                        replica_cost_mode=("tiles" if bd4 else "weighted"),
                        ep_axis_name="model", allow_large_b=(B_w >= 128),
                        tp2_wo_fp8_a2a=tp2_wo_fp8_a2a,
                    )[:2],
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                )
            ).lower(*sh)
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0, (tp, B_w, pps_f)
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], im_kb

    rm8 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm_swa8 = "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    rm_sh8 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    rm_bf8 = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    rm_swa16 = "tp16,w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    rm_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

    # 1. Part 1 (STRICT 0-ULP OOM rescues): TP=8 B=256 1K W4 (hw_off) & TP=8 B=384/512 4K pps=10 (compact_imem=True).
    kw_256_1k, im_256_1k = _run_kn(8, 256, 4, 4, rm_s=rm8, rm_f=rm8, lhs_fp8=True, compile_aot=True)
    assert kw_256_1k["step_b3_hoist_w_pre"] is False and kw_256_1k["rpa_cfg_ful"].loop_kind == "swabatch"
    assert im_256_1k <= 3900.0, im_256_1k
    for B_r, fp8_r, do_aot in ((384, True, True), (384, False, False), (512, True, True), (512, False, False)):
        kw_r, im_r = _run_kn(8, B_r, 10, 10, rm_s=rm8, rm_f=rm8, lhs_fp8=fp8_r, compile_aot=do_aot)
        assert kw_r["compact_imem"] is True and kw_r["rpa_cfg_ful"].loop_kind == "ring4k"
        if do_aot:
            assert im_r <= 4500.0, (B_r, im_r)

    # 2. Part 2 (1K/4K batchfull swabatch across TP=8 & TP=16 B=64..512 + opt-out guards + K=60 AOT).
    for tp_i, B_i, pps_i, rm_i, fp8_v, do_aot in (
        (16, 512, 4, rm16, True,  True),
        (16, 512, 8, rm16, False, True),
        (16, 384, 4, rm16, True,  False),
        (16, 256, 4, rm16, True,  True),
        (16, 128, 8, rm16, True,  False),
        (16, 64,  8, rm16, False, True),
        (8,  512, 4, rm8,  True,  True),
        (8,  512, 8, rm8,  True,  False),
        (8,  384, 8, rm8,  True,  True),
        (8,  128, 4, rm8,  True,  False),
        (8,  64,  8, rm8,  False, False),
    ):
        kw, _ = _run_kn(tp_i, B_i, pps_i, pps_i, rm_s=rm_i, rm_f=rm_i, lhs_fp8=fp8_v, compile_aot=do_aot)
        assert kw["rpa_cfg_ful"].loop_kind == "swabatch", (tp_i, B_i, pps_i, kw["rpa_cfg_ful"])
    # TP=16 B=64 1K (pps=4): w98 s3 re-resolve trims both SWA & FULL to s=3 (0-ULP -96.5us).
    kw_16_b64_1k, _ = _run_kn(16, 64, 4, 4, rm_s=rm16, rm_f=rm16, lhs_fp8=False, compile_aot=True)
    assert kw_16_b64_1k["rpa_cfg_swa"].num_slots == 3 and kw_16_b64_1k["rpa_cfg_ful"].num_slots == 3
    # Opt-out guards: explicit w7auto / nobatchfull preserve w7auto; B=32 untouched.
    kw_opt_w7, _ = _run_kn(16, 512, 4, 4, rm_s=rm16, rm_f=f"{rm16},w7auto", lhs_fp8=True)
    assert kw_opt_w7["rpa_cfg_ful"].loop_kind == "w7auto"
    kw_opt_nb, _ = _run_kn(8, 256, 4, 4, rm_s=rm8, rm_f=f"{rm8},nobatchfull", lhs_fp8=False)
    assert kw_opt_nb["rpa_cfg_ful"].loop_kind == "w7auto"
    kw_b32, _ = _run_kn(8, 32, 4, 4, rm_s=rm8, rm_f=rm8, lhs_fp8=False)
    assert kw_b32["rpa_cfg_ful"].loop_kind == "w7auto"

    # 3. Part 3 (STRICT 0-ULP 2-scope B2 hoisting on TP=8 D2 B=32/64/128 non-shared pps>5 + IMEM drop + guards).
    for B_i, pps_i, fp8_v, im_cap in (
        (128, 514, True,  4200.0),  # Wave-140 enabled su2=True on TP=8 B=128 256Kw4 (4127KB)
        (128, 68,  True,  4350.0),  # Wave-132 moved pps<=24 to 3-scope; 32K (pps=68) stays 2-scope hoist_2s_b2=True
        (64,  18,  False, 3980.0),
        (32,  514, False, 4300.0),
    ):
        kw, im = _run_kn(8, B_i, pps_i, pps_i, rm_s=rm8, rm_f=rm8, lhs_fp8=fp8_v, compile_aot=True)
        assert kw["use_3scope"] is False and kw["hoist_2s_b2"] is True
        assert im <= im_cap, (B_i, pps_i, im, im_cap)
    # Guards: B=128 1K (pps<=5) and TP=8 B=128 BF16 SH128 stay hoist_2s_b2=False; Wave-149 enables TP=8 B=64 1K and Wave-141 enables TP=8 B=128 BF64 W4A8 & TP=16 B=64 >5pps.
    kw_g1k, _ = _run_kn(8, 64, 4, 4, rm_s=rm8, rm_f=rm8, lhs_fp8=False)
    assert kw_g1k["hoist_2s_b2"] is True
    kw_g1k_128, _ = _run_kn(8, 128, 4, 4, rm_s=rm8, rm_f=rm8, lhs_fp8=False)
    assert kw_g1k_128["hoist_2s_b2"] is False
    kw_gsh, _ = _run_kn(8, 128, 544, 544, rm_s=rm_swa8, rm_f=rm_bf8, sh_grp=64, lhs_fp8=True)
    assert kw_gsh["hoist_2s_b2"] is True
    kw_gsh128_bf, _ = _run_kn(8, 128, 544, 544, rm_s=rm_swa8, rm_f=rm_sh8.replace("shared64", "shared128"), sh_grp=128, lhs_fp8=False)
    assert kw_gsh128_bf["hoist_2s_b2"] is False
    kw_g16, _ = _run_kn(16, 64, 514, 514, rm_s=rm16, rm_f=rm16, lhs_fp8=False)
    assert kw_g16["hoist_2s_b2"] is True

    # 4. Parts 4/5/6 (STRICT 0-ULP): TP=8 shared B=384/512 + TP=8 B=256 fast_plan=1 + K=60 AOT.
    for B_i, rm_f, shg, want_f, want_swas, want_scw1, want_b1w2, do_aot in (
        (384, rm_bf8.replace("shared64", "shared128"), 128, (16384, 2048, 2, 16, 4), 4, True,  False, True),
        (384, rm_sh8.replace("shared64", "shared128"), 128, (16384, 2048, 2, 16, 3), 4, False, False, False),
        (384, rm_sh8, 64, (4096, 2048, 2, 16, 5), 4, True, False, True),
        (384, rm_bf8, 64, (4096, 2048, 2, 16, 5), 4, True, False, True),
        (512, rm_bf8.replace("shared64", "shared128"), 128, (16384, 2048, 2, 16, 4), 4, True,  True,  True),
        (512, rm_sh8.replace("shared64", "shared128"), 128, (16384, 2048, 2, 16, 4), 3, True,  True,  True),
        (512, rm_bf8.replace("shared64", "shared256"), 256, (16384, 2048, 2, 16, 4), 3, True,  True,  True),
        (512, rm_sh8.replace("shared64", "shared256"), 256, (16384, 2048, 2, 16, 4), 3, True,  True,  False),
    ):
        kw, _ = _run_kn(8, B_i, 544, 544, rm_s=rm_swa8, rm_f=rm_f, sh_grp=shg, lhs_fp8=(B_i >= 128), compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots) == want_f, (B_i, shg, c)
        assert kw["rpa_cfg_swa"].num_slots == want_swas, (B_i, shg, kw["rpa_cfg_swa"])
        assert (kw["scoped_b3_w1_shape"] is not None) is want_scw1, (B_i, shg)
        assert kw["alias_b1_tp8_in_w2"] is want_b1w2, (B_i, shg)
    # B=512 tp2_wo_fp8_a2a guard preserves s=3 & scoped_b3_w1=None
    kw_512_fp8, _ = _run_kn(8, 512, 544, 544, rm_s=rm_swa8, rm_f=rm_bf8.replace("shared64", "shared128"), sh_grp=128, lhs_fp8=True, tp2_wo_fp8_a2a=True)
    assert kw_512_fp8["rpa_cfg_ful"].num_slots == 3 and kw_512_fp8["scoped_b3_w1_shape"] is None
    # TP=8 B=256 fast_plan=1 contracts & guards
    for pps_i, fp8_v, want_fp1 in ((68, True, True), (514, True, True), (68, False, True), (514, False, False), (34, True, False)):
        kw_fp, _ = _run_kn(8, 256, pps_i, pps_i, rm_s=rm8, rm_f=rm8, lhs_fp8=fp8_v)
        assert (getattr(kw_fp["cfg"], "fast_plan", 0) == 1) is want_fp1, (pps_i, fp8_v, kw_fp["cfg"])
    kw_fp_sh, _ = _run_kn(8, 256, 544, 544, rm_s=rm_swa8, rm_f=rm_bf8.replace("shared64", "shared128"), sh_grp=128, lhs_fp8=True)
    assert getattr(kw_fp_sh["cfg"], "fast_plan", 0) != 1

    # 5. Part 7: TP=16 BD4 shared BF256 (B=256), BF128 (B=128 pps>=400) + guards + K=60 AOT.
    for B_i, pps_i, rm_f, shg, want_f, want_spl, do_aot in (
        (256, 544, rm_bf16.replace("shared64", "shared256"), 256, (16384, 2048, 2, 32, 4), True,  True),
        (256, 128, rm_bf16.replace("shared64", "shared256"), 256, (16384, 2048, 2, 32, 4), True,  False),
        (128, 544, rm_bf16.replace("shared64", "shared128"), 128, (16384, 2048, 2, 32, 3), False, True),
        (128, 258, rm_bf16.replace("shared64", "shared128"), 128, (8192,  2048, 2, 32, 4), False, False),
    ):
        kw, _ = _run_kn(16, B_i, pps_i, pps_i, rm_s=rm_swa16, rm_f=rm_f, sh_grp=shg, lhs_fp8=(B_i >= 128), compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots) == want_f, (B_i, pps_i, shg, c)
        assert kw["split_b2_rpad_ful"] is want_spl, (B_i, pps_i, shg, kw["split_b2_rpad_ful"])


def test_w128_interpret_race_and_parity():
    """Verify race-checked NaN Interpret parity across w128 promotions (0-ULP shared s=4/c8k/c16k & <=1 BF16 ULP batchfull/sub2k)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    rng = np.random.default_rng(20261218)
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    orig_parse = rpa_mod.parse_decode_fast_config

    def _run_pair(
        is_bd4: bool,
        rm_a: str,
        rm_b: str,
        pps_p: int,
        kv_lo: int,
        kv_hi: int,
        *,
        exact_0ulp: bool,
        sh_grp: int = 0,
        sh_pg: int = 0,
        patch_a: dict | None = None,
        patch_b: dict | None = None,
    ):
        B_p = max(16, sh_grp) if sh_grp > 0 else 32
        n_act = B_p if sh_grp > 0 else 27
        phys = 128 if is_bd4 else 256
        n_qh = 4 if is_bd4 else 8
        gate_c = 512 if is_bd4 else 1024
        pool_p = B_p * pps_p + 16
        kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)
        if sh_grp > 0:
            pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
            sh_ids = np.arange(sh_pg, dtype=np.int32)
            for i in range(B_p):
                pg_mat[i, :sh_pg] = sh_ids
                if pps_p > sh_pg:
                    pg_mat[i, sh_pg:] = (np.arange(pps_p - sh_pg, dtype=np.int32) + sh_pg + i * (pps_p - sh_pg)) % pool_p
            kvl_np = rng.integers(sh_pg * 512 + 1, kv_hi, size=(B_p,), dtype=np.int32)
            sh_pages_arg = jnp.full((B_p // sh_grp,), sh_pg, jnp.int32)
        else:
            pg_mat = rng.permutation(pool_p)[: B_p * pps_p].astype(np.int32).reshape(B_p, pps_p)
            kvl_np = rng.integers(kv_lo, kv_hi, size=(B_p,), dtype=np.int32)
            kvl_np[n_act:] = 0
            sh_pages_arg = None
        dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q = jnp.asarray(rng.standard_normal((1, B_p, n_qh, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((B_p, gate_c)) * 0.1, jnp.bfloat16)
        cq = jnp.asarray(
            np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32)
        )
        ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)

        def _invoke(rm_u: str, pdict: dict | None):
            if pdict:
                def _p(*pa, **pkw):
                    cfg_out = dataclasses.replace(orig_parse(*pa, **pkw), **pdict)
                    if sh_grp > 0:
                        assert cfg_out.shared_group_size == sh_grp, (sh_grp, cfg_out)
                    return cfg_out
                with mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_p):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=rm_u, decode_query_size=1, fused_out_pack=2,
                        prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4,
                        shared_pages=sh_pages_arg, interpret=ip_eager,
                    )
            return rpa_mod.run_decode_fast_rpa(
                q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=rm_u, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4,
                shared_pages=sh_pages_arg, interpret=ip_eager,
            )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            ref_o, ref_k = _invoke(rm_a, patch_a)
            new_o, new_k = _invoke(rm_b, patch_b)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))
        a = np.asarray(ref_o[:n_act], np.float32)
        b = np.asarray(new_o[:n_act], np.float32)
        assert np.all(np.isfinite(b))
        if exact_0ulp:
            np.testing.assert_array_equal(
                np.asarray(ref_o[:n_act]).view(np.uint16),
                np.asarray(new_o[:n_act]).view(np.uint16),
            )
        else:
            md = float(np.max(np.abs(a - b)))
            cos = float(
                np.dot(a.ravel().astype(np.float64), b.ravel().astype(np.float64))
                / max(np.linalg.norm(a.ravel().astype(np.float64)) * np.linalg.norm(b.ravel().astype(np.float64)), 1e-30)
            )
            assert cos >= 0.999999 and md <= 0.00390625, (is_bd4, rm_a, rm_b, md, cos)

    # 1. Short-ctx 1K/4K w7auto -> swabatch (batchfull) on TP=8 D2 & TP=16 BD4: <=1 BF16 ULP, cos>=0.999999, 0 races!
    rm8_ns = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_ns = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    _run_pair(False, rm8_ns, f"{rm8_ns},batchfull", 4, 256, 1024, exact_0ulp=False)
    _run_pair(False, rm8_ns, f"{rm8_ns},batchfull", 8, 2200, 4096, exact_0ulp=False)
    _run_pair(True, rm16_ns, f"{rm16_ns},batchfull", 4, 256, 1024, exact_0ulp=False)
    _run_pair(True, rm16_ns, f"{rm16_ns},batchfull", 8, 2200, 4096, exact_0ulp=False)

    # 2. D2 shared64 BF64/SH64 c=4096 sub=2048 s=3 -> s=4 (B=384 BF64/SH64): STRICT 0-ULP!
    rm_sh64 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    _run_pair(
        False, rm_sh64, rm_sh64, 36, 16385, 18432, exact_0ulp=True, sh_grp=64, sh_pg=32,
        patch_a={"chunk_sz": 4096, "max_ring_pages": 8, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 3},
        patch_b={"chunk_sz": 4096, "max_ring_pages": 8, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 4},
    )
    # 3. D2 shared128 BF128 c=16384 sub=2048 s=3 -> s=4 (B=384/512 BF128): STRICT 0-ULP!
    rm_bf128 = "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    _run_pair(
        False, rm_bf128, rm_bf128, 36, 16385, 18432, exact_0ulp=True, sh_grp=128, sh_pg=32,
        patch_a={"chunk_sz": 16384, "max_ring_pages": 32, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 3},
        patch_b={"chunk_sz": 16384, "max_ring_pages": 32, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 4},
    )
    # 4. BD4 shared128 BF128 c=8192 sub=2048 s=4 -> c=16384 sub=2048 s=3 (B=128 BF128, STRICT 0-ULP)
    #    & BD4 shared64 BF c=8192 sub=1024 s=4 -> c=16384 sub=2048 s=4 (B=256 BF256, <=1 BF16 ULP, cos>=0.999999)!
    rm_bf128_16 = "tp16,w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    _run_pair(
        True, rm_bf128_16, rm_bf128_16, 36, 16385, 18432, exact_0ulp=True, sh_grp=128, sh_pg=32,
        patch_a={"chunk_sz": 8192,  "max_ring_pages": 16, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 4},
        patch_b={"chunk_sz": 16384, "max_ring_pages": 32, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 3},
    )
    rm_bf64_16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    _run_pair(
        True, rm_bf64_16, rm_bf64_16, 36, 16385, 18432, exact_0ulp=False, sh_grp=64, sh_pg=32,
        patch_a={"chunk_sz": 8192,  "max_ring_pages": 16, "sh_sub_chunk": 1024, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 4},
        patch_b={"chunk_sz": 16384, "max_ring_pages": 32, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 4},
    )
    jax.clear_caches()
    gc.collect()
