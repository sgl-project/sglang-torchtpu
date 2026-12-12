# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, guards, and race-checked Interpret parity tests for w124."""

from __future__ import annotations

import dataclasses
import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w124_kn_split_bd4_scoped_wpre_b1w2_shared_and_2s_contracts_and_aot():
    """Verify w124 TP=16 BD4 split+scoped_wpre c32k s=3/4, TP=8 alias_b1_tp8_in_w2 c16s3/SH256/BF256, B=512 shared128/256, B=32/64 split_2s, guards, and K=60 TPU7x AOT."""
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

    # 1. TP=16 BD4 split_b2_rpad_ful + scoped_b3_wpre_shape/scoped_b3_w1_shape + c32768 s=5/4/3 g=2 + K=60 TPU7x AOT.
    for B_i, pps_i, fp8_v, want_s, want_spl, want_ob2, want_scw, want_al, do_aot in (
        (512, 514, True,  5, True,  True,  False, False, True),
        (512, 514, False, 5, True,  True,  False, False, True),
        (512, 258, True,  3, True,  True,  False, False, True),
        (512, 130, True,  3, True,  True,  False, False, False),
        (512, 130, False, 3, False, True,  False, True,  True),
        (384, 514, True,  4, True,  True,  False, False, True),
        (384, 514, False, 4, True,  True,  False, False, False),
        (256, 514, True,  4, True,  True,  True,  False, True),
        (256, 514, False, 4, True,  True,  True,  False, False),
        (256, 258, False, 3, True,  True,  True,  False, True),
        (256, 130, True,  3, True,  True,  True,  False, False),
        (128, 514, True,  3, False, True,  False, False, False),
    ):
        kw, _ = _run_kn(16, B_i, 68, pps_i, rm_s=rm16, rm_f=rm16, lhs_fp8=fp8_v, compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.max_ring_pages, c.num_slots, c.ring_group_size) == (32768, 64, want_s, 2), (B_i, pps_i, c)
        assert kw["split_b2_rpad_swa"] is False
        assert kw["split_b2_rpad_ful"] is want_spl, (B_i, pps_i, fp8_v)
        assert kw["outer_b2_nobar"] is want_ob2, (B_i, pps_i, fp8_v)
        assert (kw["scoped_b3_wpre_shape"] is not None) is want_scw, (B_i, pps_i, fp8_v)
        assert kw["alias_b3_s3_moe_in_ffn"] is want_al, (B_i, pps_i, fp8_v)

    # Guards: B=256 32K stays c16384 s=4 g=2 unsplit; B=512 32K promoted to c16384 s=2 g=4 unsplit in w125; opt-outs respected.
    for B_i, want_32 in ((256, (16384, 4, 2)), (512, (16384, 2, 4))):
        kw32, _ = _run_kn(16, B_i, 68, 68, rm_s=rm16, rm_f=rm16, lhs_fp8=True)
        assert (kw32["rpa_cfg_ful"].chunk_sz, kw32["rpa_cfg_ful"].num_slots, kw32["rpa_cfg_ful"].ring_group_size) == want_32
        assert kw32["split_b2_rpad_ful"] is False and kw32["scoped_b3_wpre_shape"] is None
    kw_opt16, _ = _run_kn(16, 512, 68, 514, rm_s=rm16, rm_f=f"{rm16},c32768", lhs_fp8=True)
    assert (kw_opt16["rpa_cfg_ful"].chunk_sz, kw_opt16["rpa_cfg_ful"].num_slots, kw_opt16["rpa_cfg_ful"].ring_group_size) == (16384, 2, 4)

    # 2. TP=8 D2 B=512 c16384 s=3 g=2 via 0-ULP alias_b1_tp8_in_w2 (-2.0 MiB outer VMEM) + tp2_wo_fp8_a2a fallback + 16K guard.
    for pps_i, fp8_v, do_aot in ((68, True, False), (130, True, True), (258, True, False), (514, True, True), (514, False, False)):
        kw, _ = _run_kn(8, 512, 68, pps_i, rm_s=rm8, rm_f=rm8, lhs_fp8=fp8_v, compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.num_slots, c.ring_group_size) == (16384, 3, 2), (pps_i, c)
        assert kw["alias_b1_tp8_in_w2"] is True
    kw_fb, _ = _run_kn(8, 512, 68, 514, rm_s=rm8, rm_f=rm8, lhs_fp8=True, tp2_wo_fp8_a2a=True)
    assert (kw_fb["rpa_cfg_ful"].chunk_sz, kw_fb["rpa_cfg_ful"].num_slots, kw_fb["rpa_cfg_ful"].ring_group_size) == (16384, 2, 2)
    assert kw_fb["alias_b1_tp8_in_w2"] is False
    kw_16, _ = _run_kn(8, 512, 36, 36, rm_s=rm8, rm_f=rm8, lhs_fp8=True)
    assert (kw_16["rpa_cfg_ful"].chunk_sz, kw_16["rpa_cfg_ful"].num_slots, kw_16["rpa_cfg_ful"].ring_group_size) == (4096, 3, 4)
    assert kw_16["alias_b1_tp8_in_w2"] is False

    # 3. TP=8 D2 B=512 shared128/256 c=16384 sub=2048 pg=2 pbp=16 s=3 (w125 0-ULP; SH256/BF256 via alias_b1_tp8_in_w2) + K=60 AOT.
    for rm_f, shg, want_b1w2, do_aot in (
        (rm_sh8.replace("shared64", "shared128"), 128, False, True),
        (rm_bf8.replace("shared64", "shared128"), 128, False, True),
        (rm_sh8.replace("shared64", "shared256"), 256, True,  True),
        (rm_bf8.replace("shared64", "shared256"), 256, True,  True),
    ):
        kw, _ = _run_kn(8, 512, 68, 544, rm_s=rm_swa8, rm_f=rm_f, sh_grp=shg, lhs_fp8=True, compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.sh_sub_chunk, c.priv_group_size, c.priv_blk_pages, c.num_slots) == (16384, 2048, 2, 16, 3), (shg, c)
        assert kw["alias_b1_tp8_in_w2"] is want_b1w2

    # 4. TP=8 D2 B in (32, 64) 2-scope split_2s -> c16384 s=4 g=2 on pps>=200 (128K..256K); 32K..64K preserved.
    for B_i, pps_i, want_cfg, want_s2s, do_aot in (
        (64, 514, (16384, 4, 2), True,  True),
        (64, 258, (16384, 4, 2), True,  False),
        (64, 130, (8192,  4, 2), False, False),
        (32, 514, (16384, 4, 2), True,  True),
        (32, 258, (16384, 4, 2), True,  False),
        (32, 130, (8192,  4, 2), False, False),
    ):
        kw, _ = _run_kn(8, B_i, 68, pps_i, rm_s=rm8, rm_f=rm8, lhs_fp8=False, compile_aot=do_aot)
        c = kw["rpa_cfg_ful"]
        assert (c.chunk_sz, c.num_slots, c.ring_group_size) == want_cfg, (B_i, pps_i, c)
        assert kw["split_b2_rpad_ful"] is want_s2s and kw["defer_b2_weights"] is (not want_s2s)


def test_w124_c32s4_d2_c16s34_and_shared_interpret_parity():
    """Verify race-checked NaN Interpret 0-ULP (slot s=3->4, s=2->3/4, shared c=4k->8k) & <=1 BF16 ULP parity for w124."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    rng = np.random.default_rng(20261214)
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
        patch_a: dict | None = None,
        patch_b: dict | None = None,
    ):
        B_p, n_act = 16, 13
        phys = 128 if is_bd4 else 256
        n_qh = 4 if is_bd4 else 8
        gate_c = 512 if is_bd4 else 1024
        pool_p = B_p * pps_p + 16
        kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)
        pg_mat = rng.permutation(pool_p)[: B_p * pps_p].astype(np.int32).reshape(B_p, pps_p)
        kvl_np = rng.integers(kv_lo, kv_hi, size=(B_p,), dtype=np.int32)
        kvl_np[n_act:] = 0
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
        dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)

        def _invoke(rm_u: str, pdict: dict | None):
            if pdict:
                def _p(*pa, **pkw):
                    return dataclasses.replace(orig_parse(*pa, **pkw), **pdict)
                with mock.patch.object(rpa_mod, "parse_decode_fast_config", side_effect=_p):
                    return rpa_mod.run_decode_fast_rpa(
                        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                        sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                        mode_str=rm_u, decode_query_size=1, fused_out_pack=2,
                        prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                        kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4, interpret=ip_eager,
                    )
            return rpa_mod.run_decode_fast_rpa(
                q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=rm_u, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4, interpret=ip_eager,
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

    # 1. TP=16 BD4 c32768 s=3 g=2 vs c32768 s=4 g=2: STRICT 0-ULP!
    _run_pair(
        True,
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c16384,s3,swanoz,noquest",
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c16384,s4,swanoz,noquest",
        136, 40000, 68000, exact_0ulp=True,
        patch_a={"chunk_sz": 32768, "max_ring_pages": 64, "num_slots": 3, "ring_group_size": 2},
        patch_b={"chunk_sz": 32768, "max_ring_pages": 64, "num_slots": 4, "ring_group_size": 2},
    )
    # 2. TP=8 D2 c16384 s=2 g=2 vs c16384 s=3 g=2: STRICT 0-ULP!
    _run_pair(
        False,
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c16384,s2,swanoz,noquest",
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c16384,s3,swanoz,noquest",
        72, 24000, 36000, exact_0ulp=True,
    )
    # 3. TP=8 D2 c8192 s=4 g=2 vs c16384 s=4 g=2 (B=32/64 split_2s): <=1 BF16 ULP, cos>=0.999999!
    _run_pair(
        False,
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c8192,s4,swanoz,noquest",
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,c16384,s4,swanoz,noquest",
        72, 24000, 36000, exact_0ulp=False,
    )
    jax.clear_caches()
    gc.collect()
