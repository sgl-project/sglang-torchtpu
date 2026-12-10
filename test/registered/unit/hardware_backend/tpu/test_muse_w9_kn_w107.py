# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager/on_wait + detect_races + NaN) & TPU7x AOT tests for w107 (K=N megakernel)."""

from __future__ import annotations

import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w107_tp8_lc256k_s3_and_w4a8_8k_nc0_aot():
    """Verify w107 TPU7x AOT contracts & guards:
    1. TP=8 D2 B in (32, 64) 256K (pps_ful>=500) ring4k c8192 switches s=2,g=4 (split) -> s=3,g=2 (unsplit),
       unlocking step_b3_hoist_w_pre=True and cutting IMEM (~3.3-3.6 MB); 128K (pps<500), c4096, explicit
       s2/s4 opt-outs, and TP=16 B=64 stay guarded.
    2. TP=8 B=128 W4A8 (LHS_FP8=1) 8K (5 < pps < 64) sets nc1024_small_m=False (<4.4 MB);
       1K (pps<=5), 256K (pps>=64), and TP=16 B=128 8K W4A8 stay guarded at nc1024_small_m=True.
    """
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
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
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
        lhs_fp8: bool = False,
        compile_aot: bool = True,
    ):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        K60, e_loc, n_rep, phys = 60, 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        v_cols = (
            (
                sum(
                    w
                    for _, _, w in mkk2.step_c_vecs_f32_layout(
                        pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c
                    )
                )
                + 127
            )
            // 128
        ) * 128
        raw_args = [
            s((K60, 4), jnp.int32), s((B_w // (tp // 2), 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_s,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K60, o_in, 8192), jnp.float8_e4m3fn), s((K60, 8192, 2048), jnp.float8_e4m3fn),
            s((K60, 8192, 256), jnp.bfloat16),
            s((K60, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K60, e_loc, 8, 8192), jnp.bfloat16),
            s((K60, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K60, e_loc, 8, 4096), jnp.bfloat16),
            s((K60, 4096, 4096), jnp.float8_e4m3fn), s((K60, 8192, qkv_c), jnp.float8_e4m3fn),
            s((K60, 8192, gate_c), jnp.float8_e4m3fn),
            s((K60, 15, v_cols), jnp.float32), s((45, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((15, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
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
            **(
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                }
                if lhs_fp8
                else {}
            ),
        }
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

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
            im_kb = None
            if compile_aot:
                comp = lowered.compile()
                ma = comp.memory_analysis()
                im_kb = ma.generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0, (tp, B_w, pps_s, pps_f)
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], im_kb

    rm8_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm8_256k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_256k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"

    # 1. TP=8 D2 B in (32, 64) 256K (pps>=500) c8192 -> 2-scope (8192, s=3, g=2); B=64 keeps defer_b2_weights=True.
    for B_t, max_im in ((32, 3600.0), (64, 3800.0)):
        kw, im = _run_kn(8, B_t, 20, 544, rm_s=rm8_8k, rm_f=rm8_256k)
        cfg_f = kw["rpa_cfg_ful"]
        assert (cfg_f.chunk_sz, cfg_f.num_slots, cfg_f.ring_group_size) == (8192, 3, 2), (B_t, cfg_f)
        assert kw["use_3scope"] is False and kw["split_b2_rpad_ful"] is False
        assert kw["defer_b2_weights"] is (B_t == 64)
        assert im < max_im, (B_t, im)

    # Guards: 128K (pps<500), c4096 (no c8192), explicit s4/s2 opt-outs, and TP=16 B=64 stay unaffected.
    kw_128k, _ = _run_kn(8, 64, 20, 264, rm_s=rm8_8k, rm_f=rm8_256k, compile_aot=False)
    assert (kw_128k["rpa_cfg_ful"].chunk_sz, kw_128k["rpa_cfg_ful"].num_slots, kw_128k["rpa_cfg_ful"].ring_group_size) == (8192, 2, 4)

    kw_c4k, _ = _run_kn(8, 64, 20, 544, rm_s=rm8_8k, rm_f=rm8_8k, compile_aot=False)
    assert (kw_c4k["rpa_cfg_ful"].chunk_sz, kw_c4k["rpa_cfg_ful"].num_slots, kw_c4k["rpa_cfg_ful"].ring_group_size) == (4096, 4, 4)

    for opt_rm, exp_sg in ((f"{rm8_256k},s4", (4, 2)), (f"{rm8_256k}_s2", (2, 4))):
        kw_opt, _ = _run_kn(8, 64, 20, 544, rm_s=rm8_8k, rm_f=opt_rm, compile_aot=False)
        assert (kw_opt["rpa_cfg_ful"].num_slots, kw_opt["rpa_cfg_ful"].ring_group_size) == exp_sg, (opt_rm, kw_opt["rpa_cfg_ful"])

    kw_16, _ = _run_kn(16, 64, 20, 544, rm_s=rm16_8k, rm_f=rm16_256k, compile_aot=False)
    assert kw_16["rpa_cfg_ful"].ring_group_size == 4

    # 2. TP=8 B=128 W4A8 8K (5 < pps < 64) -> nc1024_small_m=False (<4400 KB); 1K, 256K, TP=16 guarded True.
    kw_w4_8k, im_w4_8k = _run_kn(8, 128, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, lhs_fp8=True)
    assert kw_w4_8k["cfg"].lhs_fp8 is True
    assert kw_w4_8k["cfg"].nc1024_small_m is False
    assert im_w4_8k < 4400.0, im_w4_8k

    for tp_g, pps_g, rs_g, rf_g in (
        (8, 5, rm8_1k, rm8_1k),
        (8, 544, rm8_8k, rm8_256k),
        (16, 20, rm16_8k, rm16_8k),
    ):
        kw_g, _ = _run_kn(tp_g, 128, pps_g, pps_g, rm_s=rs_g, rm_f=rf_g, lhs_fp8=True, compile_aot=False)
        assert kw_g["cfg"].lhs_fp8 is True
        assert kw_g["cfg"].nc1024_small_m is True, (tp_g, pps_g, kw_g["cfg"])


def test_w107_tp8_256k_s3_g2_and_w4a8_nc0_interpret_parity():
    """Verify eager/on_wait race-checked NaN Interpret 0-ULP parity for TP=8 D2 c8192 s3,g2 & nc=2048."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    rng = np.random.default_rng(20261070)

    # 1. TP=8 D2 B=32 multi-chunk ring4k c8192 s2,g4 vs s3,g2 eager race-checked NaN Interpret 0-ULP parity.
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    B_p, pps_p, n_act = 32, 36, 29
    pool_p = B_p * pps_p + 16
    kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_p, 256, 1, 4, 128), dtype=np.uint8)
    pg_mat = rng.permutation(pool_p)[: B_p * pps_p].astype(np.int32).reshape(B_p, pps_p)
    kvl_np = rng.integers(12000, 18000, size=(B_p,), dtype=np.int32)
    kvl_np[n_act:] = 0
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 1024)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    rm_base = "w8,noadapt,hoistkv,g4k,foldcol,c8192,swanoz,noquest"
    buf_rpa = io.StringIO()
    with redirect_stdout(buf_rpa), redirect_stderr(buf_rpa):
        ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
            q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_base},batch4,s2", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_eager,
        )
        new_o, new_k = rpa_mod.run_decode_fast_rpa(
            q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
            sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
            mode_str=f"{rm_base},batch2,s3", decode_query_size=1, fused_out_pack=2,
            prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_dense2=True, interpret=ip_eager,
        )
    assert "RACE DETECTED" not in buf_rpa.getvalue(), buf_rpa.getvalue()
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))

    # 2. GMM2 subtile nc=2048 vs nc=1024 on_wait race-checked NaN Interpret 0-ULP parity at m_rows=16 (B=128 TP=8).
    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    m_rows, k_dim, nc, sb = 16, 4096, 2048, 512
    x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
    w_u32 = rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32)
    s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)

    def _run_gmm(nc_val: int):
        def _kern(x_r, w_r, s_r, out_r):
            n_st = nc // nc_val
            for s_idx in range(n_st):
                c0 = pl.multiple_of(s_idx * nc_val, 128)
                y = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, c0, nc_val, True, sb,
                    hoist_scales=True, init_acc=None, nc_split512=True, k512_chain=False,
                )
                out_r[pl.ds(0, m_rows), pl.ds(c0, nc_val)] = y

        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            arr = pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                in_specs=(v_sp, v_sp, v_sp),
                out_specs=v_sp,
                interpret=ip_wait,
            )(
                jnp.asarray(x_np, jnp.bfloat16),
                jnp.asarray(w_u32, jnp.uint32),
                jnp.asarray(s_np, jnp.bfloat16),
            )
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(arr, np.float32)

    ref_nc = _run_gmm(1024)
    got_nc2k = _run_gmm(2048)
    np.testing.assert_array_equal(got_nc2k.view(np.uint32), ref_nc.view(np.uint32))
    jax.clear_caches()
    gc.collect()
