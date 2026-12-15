# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, guards, and race-checked Interpret parity tests for w129."""

from __future__ import annotations

import dataclasses
import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w129_kn_shared_guards_b32_4k_effmode_hoist2s_scqkv_and_aot():
    """Verify w129: TP=16 B=64 BF64/SH64/1K_effmode, TP=8 B=32 4K batchfull, TP=8 B=256 256K sc_qkv, TP=8 B=128/64 shared64, guards & K=60 AOT."""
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
    rm_sh16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    rm_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"

    # 1. TP=16 B=64 BF64 P544 (c=16384 sub=2048 s=3, -732us -593KB <4096KB) + 64K guard.
    kw_16_bf64, im_16_bf64 = _run_kn(16, 64, 544, 544, rm_s=rm_swa16, rm_f=rm_bf16, sh_grp=64, compile_aot=True)
    cf = kw_16_bf64["rpa_cfg_ful"]
    assert (cf.chunk_sz, cf.sh_sub_chunk, cf.num_slots) == (16384, 2048, 3), cf
    assert kw_16_bf64["hoist_2s_b2"] is True and im_16_bf64 <= 4100.0, im_16_bf64
    kw_16_bf64_64k, _ = _run_kn(16, 64, 128, 128, rm_s=rm_swa16, rm_f=rm_bf16, sh_grp=64)
    assert kw_16_bf64_64k["rpa_cfg_ful"].chunk_sz == 8192

    # 2. TP=16 B=64 1K eff_mode_ful fix (preserves swabatch + s=3, -346.7us) + 8K/opt-out guards.
    kw_16_1k, _ = _run_kn(16, 64, 4, 4, rm_s=rm16, rm_f=rm16, compile_aot=True)
    assert kw_16_1k["rpa_cfg_ful"].loop_kind == "swabatch" and kw_16_1k["rpa_cfg_ful"].num_slots == 3
    assert kw_16_1k["rpa_cfg_swa"].num_slots == 3
    kw_16_1k_opt, _ = _run_kn(16, 64, 4, 4, rm_s=rm16, rm_f=f"{rm16},w7auto")
    assert kw_16_1k_opt["rpa_cfg_ful"].loop_kind == "w7auto"

    # 3. TP=16 B=64 SH64 P544 hoist_2s_b2=True + non-shared 8K/256K (widened in Wave-141) + 1K guard.
    kw_16_sh64, im_16_sh64 = _run_kn(16, 64, 544, 544, rm_s=rm_swa16, rm_f=rm_sh16, sh_grp=64, compile_aot=True)
    assert kw_16_sh64["hoist_2s_b2"] is True and im_16_sh64 <= 4250.0, im_16_sh64
    for pps_g in (18, 514):
        kw_g, _ = _run_kn(16, 64, pps_g, pps_g, rm_s=rm16, rm_f=rm16)
        assert kw_g["hoist_2s_b2"] is True
    kw_g1k, _ = _run_kn(16, 64, 4, 4, rm_s=rm16, rm_f=rm16)
    assert kw_g1k["hoist_2s_b2"] is False

    # 4. TP=8 B=32 4K ONLY batchfull (5 < pps <= 8, -276us) + 1K / opt-out guards.
    kw_32_4k, _ = _run_kn(8, 32, 8, 8, rm_s=rm8, rm_f=rm8, compile_aot=True)
    assert kw_32_4k["rpa_cfg_ful"].loop_kind == "swabatch"
    kw_32_1k, _ = _run_kn(8, 32, 4, 4, rm_s=rm8, rm_f=rm8)
    assert kw_32_1k["rpa_cfg_ful"].loop_kind == "w7auto"
    kw_32_opt, _ = _run_kn(8, 32, 8, 8, rm_s=rm8, rm_f=f"{rm8},nobatchfull")
    assert kw_32_opt["rpa_cfg_ful"].loop_kind == "w7auto"

    # 5. TP=8 B=256 256K W4 non-shared scoped_qkv_only (pps>=400, 0-ULP -83.4us) + 64K / BF guards.
    kw_256_256k, _ = _run_kn(8, 256, 514, 514, rm_s=rm8, rm_f=rm8, lhs_fp8=True, compile_aot=True)
    assert kw_256_256k["scoped_b3_wpre_shape"] is not None and kw_256_256k["scoped_b3_wpre_shape"].shape == (8192, 2048)
    assert kw_256_256k["step_b3_hoist_w_pre"] is True and kw_256_256k["step_b3_hoist_w_gate"] is False
    for pps_g, fp8_g in ((128, True), (514, False)):
        kw_g, _ = _run_kn(8, 256, pps_g, pps_g, rm_s=rm8, rm_f=rm8, lhs_fp8=fp8_g)
        assert kw_g["scoped_b3_wpre_shape"] is None and kw_g["step_b3_hoist_w_pre"] is False

    # 6. TP=8 B=128 BF64/SH64 & B=64 SH64 P544 s=5->4 (0-ULP, unlocks outer_2s_l2) + B=64 BF64 guard.
    for B_i, rm_f, fp8_v, want_f, want_o2s, do_aot in (
        (128, rm_bf8, True,  (4096, 2048, 2, 16, 4), True, True),
        (128, rm_sh8, True,  (4096, 2048, 2, 16, 4), True, False),
        (64,  rm_sh8, False, (8192, 2048, 2, 16, 4), True, True),
    ):
        kw, _ = _run_kn(8, B_i, 544, 544, rm_s=rm_swa8, rm_f=rm_f, sh_grp=64, lhs_fp8=fp8_v, compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots) == want_f, (B_i, c)
        assert kw["outer_2s_l2"] is want_o2s
    kw_64_bf, _ = _run_kn(8, 64, 544, 544, rm_s=rm_swa8, rm_f=rm_bf8, sh_grp=64, lhs_fp8=False)
    assert kw_64_bf["rpa_cfg_ful"].shared_fp8_qkpv is False and kw_64_bf["rpa_cfg_ful"].chunk_sz == 8192


def test_w129_interpret_race_and_parity():
    """Verify race-checked NaN Interpret parity across w129 promotions (0-ULP SH64 s=4 & <=1 BF16 ULP B=32 4K / TP=16 B=64 1K & BF64)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    rng = np.random.default_rng(20261219)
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

    # 1. TP=8 B=32 4K batchfull & TP=16 B=64 1K swabatch s=3
    rm8_ns = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_ns = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    _run_pair(False, rm8_ns, f"{rm8_ns},batchfull", 8, 2200, 4096, exact_0ulp=False)
    _run_pair(True, f"{rm16_ns},s3", f"{rm16_ns},batchfull,s3", 4, 256, 1024, exact_0ulp=False)

    # 2. TP=16 B=64 BF64 c=8192 sub=4096 s=4 -> c=16384 sub=2048 s=3
    rm_bf64_16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
    _run_pair(
        True, rm_bf64_16, rm_bf64_16, 36, 16385, 18432, exact_0ulp=False, sh_grp=64, sh_pg=32,
        patch_a={"chunk_sz": 8192, "max_ring_pages": 16, "sh_sub_chunk": 4096, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 4},
        patch_b={"chunk_sz": 16384, "max_ring_pages": 32, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 32, "num_slots": 3},
    )

    # 3. TP=8 B=64 SH64 c=8192 sub=2048 s=5 -> s=4 (STRICT 0-ULP!)
    rm_sh64_8 = "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    _run_pair(
        False, rm_sh64_8, rm_sh64_8, 36, 16385, 18432, exact_0ulp=True, sh_grp=64, sh_pg=32,
        patch_a={"chunk_sz": 8192, "max_ring_pages": 16, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 5},
        patch_b={"chunk_sz": 8192, "max_ring_pages": 16, "sh_sub_chunk": 2048, "priv_group_size": 2, "priv_blk_pages": 16, "num_slots": 4},
    )
    jax.clear_caches()
    gc.collect()
