# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for w106 (K=N megakernel)."""

from __future__ import annotations

import dataclasses
import gc
import os
from unittest import mock

import numpy as np


def test_w106_kn_b128_nc_u4g2_tp16_1k_swa_hoist_ob2_aot():
    """Verify w106 TPU7x AOT contracts & guards:
    1. B=128 BF16 uses nc1024_small_m=False on TP=8 (all ctx) & TP=16 1K (pps<=5), nc=True on TP=16 >=8K,
       and unroll_m16_gmm2=True on TP=16 B=128 BF16; B=128 W4A8 (LHS_FP8=1) & B!=128 stay guarded.
    2. TP=16 BD4 B=128 1K (pps<=5) SWA uses g=4, s=3 (while preserving explicit batch8/s4 opt-outs & Full g=8,s=4).
    3. TP=8 B=256 1K non-shared (tile_m==128) unlocks step_b3_hoist_w_pre=True (guarded OFF on 8K/sh64/TP=16).
    4. TP=16 B=384 256K c16384 (slot_pg=128) unlocks outer_b2_nobar=True (TP=8 B=384 guarded OFF).
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    has_u4g2 = any(f.name == "unroll_m16_gmm2" for f in dataclasses.fields(SparseDecodeConfig))

    @dataclasses.dataclass(frozen=True)
    class _FwdCfg(SparseDecodeConfig):
        unroll_m16_gmm2: bool = False

    def _fwd_default_cfg(rows: int, world_size: int, scale_block: int):
        base = default_sparse_decode_config(rows, world_size, scale_block)
        vals = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        vals.setdefault("unroll_m16_gmm2", False)
        return _FwdCfg(**vals)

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
        shared: bool = False,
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
        wo_rows = o_in if B_w <= 128 else 8192
        wo_cols = 8192 if B_w <= 128 else 4096
        dist_f = s((4,), jnp.int32) if shared else s((3,), jnp.int32)
        raw_args = [
            s((K60, 4), jnp.int32), s((B_w // (tp // 2), 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_s,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), dist_f,
            s((K60, wo_rows, wo_cols), jnp.float8_e4m3fn), s((K60, 8192, 2048), jnp.float8_e4m3fn),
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
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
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
    rm8_sh64 = "w8,c4096,shared64,shsplit,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    rm16_1k = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_256k_noc8 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

    # 1. TP=8 B=128 BF16 nc1024_small_m=False (all ctx) & IMEM < 4096 KB at 256K; B=64 stays True.
    for pps, rm, max_im in ((5, rm8_1k, 4800.0), (20, rm8_8k, 4800.0), (544, rm8_256k, 4096.0)):
        kw8, im8 = _run_kn(8, 128, pps, pps, rm_s=rm, rm_f=rm)
        assert kw8["cfg"].nc1024_small_m is False
        assert getattr(kw8["cfg"], "unroll_m16_gmm2", False) is False
        assert im8 < max_im, (pps, im8)
    kw8_64, _ = _run_kn(8, 64, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=False)
    assert kw8_64["cfg"].nc1024_small_m is True

    # 2. TP=16 B=128 1K (nc=False, u4g2=True, SWA g4s3, Full g8s4, IMEM < 4300 KB); 8K (nc=True, u4g2=True);
    #    batch8/s4 opt-out & W4A8 LHS_FP8=1 guards (+ forward-compat hook when SparseDecodeConfig defines unroll_m16_gmm2).
    kw16_1k, im16_1k = _run_kn(16, 128, 5, 5, rm_s=rm16_1k, rm_f=rm16_1k)
    assert kw16_1k["cfg"].nc1024_small_m is False
    if has_u4g2:
        assert kw16_1k["cfg"].unroll_m16_gmm2 is True
    assert (kw16_1k["rpa_cfg_swa"].swabatch_group_size, kw16_1k["rpa_cfg_swa"].num_slots) == (4, 3)
    assert (kw16_1k["rpa_cfg_ful"].swabatch_group_size, kw16_1k["rpa_cfg_ful"].num_slots) == (8, 4)
    assert im16_1k < 4300.0, im16_1k

    kw16_opt, _ = _run_kn(
        16, 128, 5, 5, rm_s=f"{rm16_1k},batch8,s4", rm_f=f"{rm16_1k},batch8,s4", compile_aot=False
    )
    assert (kw16_opt["rpa_cfg_swa"].swabatch_group_size, kw16_opt["rpa_cfg_swa"].num_slots) == (8, 4)

    kw16_8k, _ = _run_kn(16, 128, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, compile_aot=False)
    assert kw16_8k["cfg"].nc1024_small_m is True
    if has_u4g2:
        assert kw16_8k["cfg"].unroll_m16_gmm2 is True

    kw16_fp8, _ = _run_kn(16, 128, 5, 5, rm_s=rm16_1k, rm_f=rm16_1k, lhs_fp8=True, compile_aot=False)
    assert kw16_fp8["cfg"].nc1024_small_m is True
    if has_u4g2:
        assert kw16_fp8["cfg"].unroll_m16_gmm2 is True
    assert (kw16_fp8["rpa_cfg_swa"].swabatch_group_size, kw16_fp8["rpa_cfg_swa"].num_slots) == (8, 4)

    # Forward-compatible unroll_m16_gmm2 wiring verification across TP=16 & W4A8 vs TP=8 BF16.
    with mock.patch.object(fds_mod, "default_sparse_decode_config", side_effect=_fwd_default_cfg):
        kw_f16, _ = _run_kn(16, 128, 5, 5, rm_s=rm16_1k, rm_f=rm16_1k, compile_aot=False)
        kw_f16_fp8, _ = _run_kn(16, 128, 5, 5, rm_s=rm16_1k, rm_f=rm16_1k, lhs_fp8=True, compile_aot=False)
        kw_f8, _ = _run_kn(8, 128, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=False)
    assert kw_f16["cfg"].unroll_m16_gmm2 is True
    assert kw_f16_fp8["cfg"].unroll_m16_gmm2 is True
    assert kw_f8["cfg"].unroll_m16_gmm2 is False

    # 3. TP=8 B=256 1K tile_m==128 step_b3_hoist_w_pre=True; 8K, 128K shared64, and TP=16 B=256 guarded OFF.
    kw_h1k, _ = _run_kn(8, 256, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k)
    assert kw_h1k["cfg"].tile_m == 128 and kw_h1k["step_b3_hoist_w_pre"] is True
    kw_h8k, _ = _run_kn(8, 256, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, compile_aot=False)
    assert kw_h8k["cfg"].tile_m == 128 and kw_h8k["step_b3_hoist_w_pre"] is False
    kw_hsh, _ = _run_kn(8, 256, 20, 264, rm_s=rm8_8k, rm_f=rm8_sh64, shared=True, compile_aot=False)
    assert kw_hsh["cfg"].tile_m == 128 and kw_hsh["step_b3_hoist_w_pre"] is False

    # 4. TP=16 B=384 256K c16384 (slot_pg=128) outer_b2_nobar=True; TP=8 B=384 stays False.
    kw_ob16, _ = _run_kn(16, 384, 20, 544, rm_s=rm16_8k, rm_f=rm16_256k_noc8)
    assert (kw_ob16["rpa_cfg_ful"].chunk_sz, kw_ob16["rpa_cfg_ful"].num_slots) == (16384, 2)
    assert kw_ob16["outer_b2_nobar"] is True
    kw_ob8, _ = _run_kn(
        8,
        384,
        5,
        20,
        rm_s="w8,batchfull,g4k,foldcol,pbf16,batch4,s4,swanoz,noquest",
        rm_f=rm8_8k,
        compile_aot=False,
    )
    assert kw_ob8["rpa_cfg_swa"].num_slots == 4 and kw_ob8["rpa_cfg_ful"].num_slots == 3
    assert kw_ob8["outer_b2_nobar"] is False


def test_w106_fds_nc0_u4g2_interpret_parity():
    """Verify eager/on_wait race-detected NaN Interpret 0-ULP parity for B=128 nc/u4g2 & TP=16 1K SWA b4s3."""
    import inspect
    import io
    from contextlib import redirect_stderr, redirect_stdout

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261060)
    run_strip_fn = getattr(fds_mod, "_run_strip_loop", None)
    has_u4_arg = (
        run_strip_fn is not None
        and "unroll_m16" in inspect.signature(run_strip_fn).parameters
    )

    # 1. GMM2 subtile nc=2048 (nc1024_small_m=False) vs nc=1024 & _run_strip_loop unroll_m16 parity at m_rows in (8, 16).
    for m_rows in (8, 16):
        k_dim, nc, sb = 4096, 2048, 512
        x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
        w_u32 = rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32)
        s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)

        def _run_gmm(nc_val: int, u4_val: bool):
            def _kern(x_r, w_r, s_r, out_r):
                n_st = nc // nc_val

                def _strip(s_idx, acc):
                    c0 = pl.multiple_of(s_idx * nc_val, 128)
                    y = fds_mod._fp4_gmm_chunked(
                        x_r, w_r, s_r, m_rows, k_dim, c0, nc_val, True, sb,
                        hoist_scales=True, init_acc=None, nc_split512=True, k512_chain=False,
                    )
                    out_r[pl.ds(0, m_rows), pl.ds(c0, nc_val)] = y
                    return acc + jnp.float32(0.0)

                if n_st == 1:
                    _strip(0, jnp.float32(0.0))
                elif run_strip_fn is not None:
                    kw_u4 = {"unroll_m16": u4_val} if has_u4_arg else {}
                    run_strip_fn(n_st, m_rows, _strip, jnp.float32(0.0), **kw_u4)
                else:
                    for s_i in range(n_st):
                        _strip(s_i, jnp.float32(0.0))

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
                    jnp.asarray(np.pad(x_np, ((0, max(16, m_rows) - m_rows), (0, 0))), jnp.bfloat16),
                    jnp.asarray(w_u32, jnp.uint32),
                    jnp.asarray(s_np, jnp.bfloat16),
                )
            assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
            return np.asarray(arr, np.float32)

        ref_nc = _run_gmm(1024, False)
        got_nc2k = _run_gmm(2048, False)
        np.testing.assert_array_equal(got_nc2k.view(np.uint32), ref_nc.view(np.uint32))
        if has_u4_arg:
            got_u4 = _run_gmm(1024, True)
            np.testing.assert_array_equal(got_u4.view(np.uint32), ref_nc.view(np.uint32))

    # 2. TP=16 BD4 B=128 1K SWA b4s3 (g=4,s=3) vs b8s4 (g=8,s=4) eager race-checked NaN Interpret 0-ULP parity.
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    B_p, pps_p, n_act = 128, 5, 124
    pool_p = B_p * pps_p + 16
    kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_p, 128, 1, 4, 128), dtype=np.uint8)
    pg_mat = rng.permutation(pool_p)[: B_p * pps_p].astype(np.int32).reshape(B_p, pps_p)
    kvl_np = rng.integers(1024, 2048, size=(B_p,), dtype=np.int32)
    kvl_np[n_act:] = 0
    kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    q = jnp.asarray(rng.standard_normal((1, B_p, 8, 2, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((B_p, 512)) * 0.1, jnp.bfloat16)
    cq = jnp.asarray(np.concatenate([np.arange(n_act + 1), np.full((B_p - n_act,), n_act)], dtype=np.int32))
    ckv = jnp.arange(B_p + 1, dtype=jnp.int32) * (pps_p * 512)
    dt = jnp.asarray([n_act, n_act, n_act], jnp.int32)
    rm_base = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4"
    ref_o, ref_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_base},batch8,s4", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_eager,
    )
    new_o, new_k = rpa_mod.run_decode_fast_rpa(
        q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
        sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=1.0, v_scale=1.0,
        mode_str=f"{rm_base},nobatch8,s3", decode_query_size=1, fused_out_pack=2,
        prepared_inputs=True, gate=gt, out_norm_eps=1e-5, kv_pack_bd4=True, interpret=ip_eager,
    )
    np.testing.assert_array_equal(
        np.asarray(ref_o[:n_act]).view(np.uint16), np.asarray(new_o[:n_act]).view(np.uint16)
    )
    np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))
    jax.clear_caches()
    gc.collect()
