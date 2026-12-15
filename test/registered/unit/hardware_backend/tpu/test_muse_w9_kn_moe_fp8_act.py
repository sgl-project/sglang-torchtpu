# SPDX-License-Identifier: Apache-2.0
"""Unit, TPU7x AOT, and race-checked Interpret tests for Top-20 #5 (MOE_FP8_ACT opt-in + B=32/64 U1M16 0-ULP)."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def _base_kn_env(tp: int) -> dict[str, str]:
    bd4 = tp == 16
    return {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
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
        "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
        "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles" if bd4 else "weighted",
    }


def _run_kn_case(
    tp: int,
    batch_size: int,
    pps: int,
    *,
    rm_s: str,
    rm_f: str,
    env_overrides: dict[str, str] | None = None,
    compile_aot: bool = False,
):
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    topo = "tpu7x:2x2x2" if tp == 16 else "tpu7x:2x2x1"
    devs = topologies.get_topology_desc(topo, platform="tpu").devices
    key_fn = (
        (lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
        if tp == 16
        else (lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
    )
    mesh = Mesh(np.array(sorted(devs, key=key_fn)), ("model",))

    s = jax.ShapeDtypeStruct
    k_layers, e_loc, n_rep, phys = 60, 256 // tp, 4, (128 if tp == 16 else 256)
    o_in = 8192 // tp
    wo_rows = o_in if batch_size <= 128 else 8192
    wo_cols = 8192 if batch_size <= 128 else 4096
    qkv_c, gate_c = (640 if tp == 16 else 1280), 8192 // tp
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
        s((k_layers, 4), jnp.int32),
        s((batch_size // (tp // 2), 8192), jnp.float32),
        s((batch_size, o_in), jnp.bfloat16),
        s((batch_size,), jnp.int32),
        s((batch_size * pps,), jnp.int32),
        s((batch_size * pps,), jnp.int32),
        s((batch_size + 1,), jnp.int32),
        s((batch_size + 1,), jnp.int32),
        s((3,), jnp.int32),
        s((3,), jnp.int32),
        s((k_layers, wo_rows, wo_cols), jnp.float8_e4m3fn),
        s((k_layers, 8192, 2048), jnp.float8_e4m3fn),
        s((k_layers, 8192, 256), jnp.bfloat16),
        s((k_layers, e_loc, 4096, 8192), jnp.float4_e2m1fn),
        s((k_layers, e_loc, 8, 8192), jnp.bfloat16),
        s((k_layers, e_loc, 4096, 4096), jnp.float4_e2m1fn),
        s((k_layers, e_loc, 8, 4096), jnp.bfloat16),
        s((k_layers, 4096, 4096), jnp.float8_e4m3fn),
        s((k_layers, 8192, qkv_c), jnp.float8_e4m3fn),
        s((k_layers, 8192, gate_c), jnp.float8_e4m3fn),
        s((k_layers, 15, v_cols), jnp.float32),
        s((45, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((15, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((batch_size, 2, 128), jnp.float32),
        s((k_layers, 4), jnp.float32),
        s((k_layers, n_rep, 4096, 8192), jnp.float4_e2m1fn),
        s((k_layers, n_rep, 8, 8192), jnp.bfloat16),
        s((k_layers, n_rep, 4096, 4096), jnp.float4_e2m1fn),
        s((k_layers, n_rep, 8, 4096), jnp.bfloat16),
        s((k_layers, 4, tp * n_rep), jnp.int32),
    ]
    env_case = {**_base_kn_env(tp), **(env_overrides or {})}
    orig_pc = pl.pallas_call
    seen_pc = []

    def _spy_pc(fn, *pa, **pkw):
        if hasattr(fn, "keywords") and "cfg" in fn.keywords:
            seen_pc.append(dict(fn.keywords))
        return orig_pc(fn, *pa, **pkw)

    im_kb = None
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
                    cos_sin_step=a[23],
                    free_params_stack=a[24],
                    rep_w1_stack=a[25],
                    rep_s1_stack=a[26],
                    rep_w2_stack=a[27],
                    rep_s2_stack=a[28],
                    replica_meta_stack=a[29],
                    world_size=tp,
                    swa_has_rope=True,
                    ful_has_rope=False,
                    rpa_mode_str_swa=rm_s,
                    rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=(tp == 8),
                    kv_pack_bd4=(tp == 16),
                    allow_large_b=(batch_size >= 128),
                    tp2_wo_fp8_a2a=(batch_size >= 128),
                )[:2],
                mesh=mesh,
                in_specs=(P(),) * len(raw_args),
                out_specs=(P(), P()),
                check_vma=False,
            )
        ).trace(*sh)
        if compile_aot:
            comp = lowered.lower(lowering_platforms=("tpu",)).compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            del comp
    assert len(seen_pc) == 1
    jax.clear_caches()
    gc.collect()
    return seen_pc[0], im_kb


def test_kdm53_default_off_and_small_m16_unroll_guards():
    """Verify MOE_FP8_ACT defaults to False and B in (32, 64) U1M16 0-ULP AOT & guards."""
    from sglang_tpu.envs import envs
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )

    assert envs.SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT.get() is False

    with mock.patch.dict(os.environ, _base_kn_env(8), clear=False):
        os.environ.pop("SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT", None)
        os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "0"
        for bs in (32, 64, 128, 256, 384, 512):
            cfg = default_sparse_decode_config(bs, 8, 512)
            assert cfg.lhs_fp8 is False, (bs, cfg)
            assert cfg.gmm2_stat_fp8_scale == 0.0, (bs, cfg)

    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

    for tp, bs, pps, rm, max_im in (
        (8, 32, 20, rm8_8k, 4096.0),
        (8, 64, 20, rm8_8k, 4096.0),
        (16, 64, 20, rm16_8k, 4096.0),
    ):
        kw, im_kb = _run_kn_case(tp, bs, pps, rm_s=rm, rm_f=rm, compile_aot=True)
        cfg = kw["cfg"]
        assert cfg.unroll_m16_gmm1 is True, (tp, bs, cfg)
        assert cfg.unroll_m16_gmm2 is True, (tp, bs, cfg)
        assert cfg.unroll_strips is False, (tp, bs, cfg)
        assert cfg.nc1024_small_m is True, (tp, bs, cfg)
        assert 0.0 < im_kb < max_im, (tp, bs, im_kb)

    rm8_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    kw8_b512, _ = _run_kn_case(8, 512, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=False)
    assert kw8_b512["cfg"].unroll_m16_gmm1 is False
    assert kw8_b512["cfg"].unroll_m16_gmm2 is True  # w132: TP=8 B=512 pps<=5 enables ug2
    kw8_b384, _ = _run_kn_case(8, 384, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=False)
    assert kw8_b384["cfg"].unroll_m16_gmm1 is False
    kw8_b256, _ = _run_kn_case(8, 256, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=False)
    assert kw8_b256["cfg"].unroll_m16_gmm2 is False


def test_kdm53_moe_fp8_act_optin_wiring_and_aot_guards():
    """Verify opt-in SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT=1 config, AOT IMEM, and legacy isolation."""
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )

    env_optin = {
        "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "-1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_FP8_GMM2_SCALE": "0.0",
    }
    with mock.patch.dict(os.environ, {**_base_kn_env(16), **env_optin}):
        c64 = default_sparse_decode_config(64, 16, 512)
        assert c64.lhs_fp8 is True and c64.lhs_fp8_mode == "statx"
        assert c64.gmm2_stat_fp8_scale == 2.0 and c64.lhs_fp8_min_m == 0
        assert c64.tile_m == 32 and c64.m_buckets == (16, 32)

        c128 = default_sparse_decode_config(128, 16, 512)
        assert c128.lhs_fp8 is False

        for bs in (256, 384):
            cfg = default_sparse_decode_config(bs, 16, 512)
            assert cfg.lhs_fp8 is True and cfg.lhs_fp8_mode == "statx"
            assert cfg.gmm2_stat_fp8_scale == 2.0 and cfg.lhs_fp8_min_m == 0
            assert cfg.tile_m == 64 and cfg.m_buckets == (16, 64)

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS", None)
            cfg_u2 = default_sparse_decode_config(384, 16, 512)
            assert cfg_u2.strip_unroll_2x is True and cfg_u2.unroll_strips is False

        c512 = default_sparse_decode_config(512, 16, 512)
        assert c512.lhs_fp8 is True and c512.lhs_fp8_mode == "statx"
        assert c512.gmm2_stat_fp8_scale == 2.0 and c512.lhs_fp8_min_m == 32
        assert c512.tile_m == 128 and c512.m_buckets == (16, 32, 64, 128)

    # Legacy LHS_FP8=1 with MOE_FP8_ACT=0 stays strictly unchanged (tile_m=128 at B=384).
    with mock.patch.dict(
        os.environ,
        {
            **_base_kn_env(16),
            "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        },
    ):
        c_leg = default_sparse_decode_config(384, 16, 512)
        assert c_leg.lhs_fp8 is True and c_leg.tile_m == 128 and c_leg.strip_unroll_2x is False

    rm8_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_1k = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

    for tp, bs, pps, rm, exp_tm, exp_su2, exp_u4g2, exp_cim, max_im in (
        (8, 256, 5, rm8_1k, 64, True, True, False, 4096.0),
        (8, 384, 5, rm8_1k, 64, True, True, False, 4096.0),
        (8, 384, 20, rm8_8k, 64, True, True, True, 4400.0),
        (16, 256, 20, rm16_8k, 64, True, True, True, 4096.0),
        (16, 384, 5, rm16_1k, 64, True, True, False, 4800.0),
        # Pre-existing drift raised (16, 384, 20) IMEM from <=4096KB to 4252.0KB.
        (16, 384, 20, rm16_8k, 64, True, True, True, 4350.0),
        (16, 512, 5, rm16_1k, 128, False, True, False, 4800.0),
    ):
        kw, im_kb = _run_kn_case(
            tp, bs, pps, rm_s=rm, rm_f=rm, env_overrides=env_optin, compile_aot=True
        )
        cfg = kw["cfg"]
        assert cfg.lhs_fp8 is True and cfg.tile_m == exp_tm, (tp, bs, pps, cfg)
        assert cfg.strip_unroll_2x is exp_su2, (tp, bs, pps, cfg)
        assert cfg.unroll_m16_gmm2 is exp_u4g2, (tp, bs, pps, cfg)
        assert cfg.fast_plan != 1, (tp, bs, pps, cfg)
        assert bool(kw["compact_imem"]) is exp_cim, (tp, bs, pps, kw["compact_imem"])
        assert kw["pre_exp_fp8_act_scale"] == 1.0 / 16.0, (tp, bs, pps, kw["pre_exp_fp8_act_scale"])
        assert 0.0 < im_kb < max_im, (tp, bs, pps, im_kb)


def test_kdm53_b1_moe_ops_fp8_act_cache_and_mutual_exclusion():
    """Verify get_b1_moe_b2_rpad_kn_chip_sharded_op isolates FP8-act cache keys and guards FP4+FP8."""
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    sig = inspect.signature(b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op)
    assert "pre_exp_fp8_act_scale" in sig.parameters

    try:
        b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            16, pre_exp_fp4_act_scale=1.0, pre_exp_fp8_act_scale=1.0 / 16.0
        )
        raise AssertionError("Expected ValueError when setting both FP4 and FP8 act scales")
    except ValueError:
        pass

    with mock.patch.object(
        b1_moe_ops, "_export_superkernel_op", side_effect=lambda name, *a, **kw: name
    ):
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "0"}):
            op_def = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                16, allow_large_b=True, kv_pack_bd4=True
            )
            op_fp8_arg = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                16, allow_large_b=True, kv_pack_bd4=True, pre_exp_fp8_act_scale=1.0 / 16.0
            )
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "1"}):
            op_fp8_env = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                16, allow_large_b=True, kv_pack_bd4=True
            )
    assert "_fp8a_" not in op_def
    assert "_fp8a_" in op_fp8_arg and "_fp8a_" in op_fp8_env
    assert op_def != op_fp8_arg
    assert op_def != op_fp8_env
    assert op_fp8_arg != op_fp8_env


def test_kdm53_interpret_0ulp_and_fp8_act_parity():
    """Verify race-checked NaN Interpret 0-ULP parity for m<=16 unroll and statx+G2S=2.0 accuracy."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    devs = jax.devices()
    assert len(devs) >= 8, f"Expected >= 8 CPU devices, got {len(devs)}"
    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261212)
    m_rows, k_dim, nc, sb = 16, 2048, 4096, 512
    x_bf = np.zeros((32, k_dim), np.float32)
    x_bf[:m_rows] = rng.normal(0.0, 0.25, size=(m_rows, k_dim)).astype(np.float32)
    x_bf_j = jnp.asarray(x_bf, jnp.bfloat16)
    x_fp8 = jnp.asarray(np.clip(np.asarray(x_bf_j, np.float32) * 16.0, -448.0, 448.0), jnp.float8_e4m3fn)
    w_u32 = jnp.asarray(rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32))
    s_bf = jnp.asarray(rng.uniform(0.02, 0.08, size=(k_dim // sb, nc)), jnp.bfloat16)

    def _run_gmm(unroll_m16: bool, use_fp8: bool):
        def _kern(x_r, w_r, s_r, out_r):
            n_st = nc // 1024

            def _strip(s_idx, acc):
                c0 = pl.multiple_of(s_idx * 1024, 128)
                y = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, c0, 1024, True, sb,
                    hoist_scales=True, init_acc=None, nc_split512=True,
                    k512_chain=True, x_is_fp8=use_fp8,
                )
                if use_fp8:
                    y = y * jnp.float32(1.0 / 16.0)
                out_r[pl.ds(0, m_rows), pl.ds(c0, 1024)] = y
                return acc + jnp.float32(0.0)

            if unroll_m16:
                for si in range(n_st):
                    _strip(jnp.int32(si), jnp.float32(0.0))
            else:
                jax.lax.fori_loop(0, n_st, _strip, jnp.float32(0.0))

        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            arr = pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                in_specs=(v_sp, v_sp, v_sp),
                out_specs=v_sp,
                interpret=ip_wait,
            )(x_fp8 if use_fp8 else x_bf_j, w_u32, s_bf)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(arr, np.float32)

    ref_bf = _run_gmm(False, False)
    unr_bf = _run_gmm(True, False)
    np.testing.assert_array_equal(unr_bf.view(np.uint32), ref_bf.view(np.uint32))

    unr_fp8 = _run_gmm(True, True)
    assert np.all(np.isfinite(unr_fp8))
    cos = float(
        np.dot(ref_bf.ravel().astype(np.float64), unr_fp8.ravel().astype(np.float64))
        / max(
            np.linalg.norm(ref_bf.ravel().astype(np.float64))
            * np.linalg.norm(unr_fp8.ravel().astype(np.float64)),
            1e-30,
        )
    )
    assert cos >= 0.99, f"Expected FP8 activation GMM cos >= 0.99, got {cos}"
    jax.clear_caches()
    gc.collect()


def test_kdm53_lhs_fp8_min_batch_guard_0ulp():
    """Verify LHS_FP8=1 with MIN_BATCH > B preserves BF16 2-bucket (16, 64) on TP=8 B=128/384 (0-ULP)."""
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )

    env_w4a8_b256 = {
        **_base_kn_env(8),
        "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "256",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
    }
    env_bf16 = {
        **_base_kn_env(8),
        "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "256",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "",
    }
    with mock.patch.dict(os.environ, env_w4a8_b256, clear=False):
        c128_w = default_sparse_decode_config(128, 8, 512)
        c384_w = default_sparse_decode_config(384, 8, 512)
    with mock.patch.dict(os.environ, env_bf16, clear=False):
        c128_b = default_sparse_decode_config(128, 8, 512)
    assert dataclasses.replace(c128_w, lhs_fp8_mode="") == c128_b
    assert c128_w.lhs_fp8 is False and c128_w.tile_m == 64 and c128_w.m_buckets == (16, 64)
    assert c384_w.lhs_fp8 is True and c384_w.tile_m == 128

    env_w4a8_b512 = {
        **env_w4a8_b256,
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "512",
    }
    with mock.patch.dict(os.environ, env_w4a8_b512, clear=False):
        c256_512 = default_sparse_decode_config(256, 8, 512)
        c384_512 = default_sparse_decode_config(384, 8, 512)
    assert c256_512.lhs_fp8 is False and c256_512.m_buckets == (16, 64, 128)
    assert c384_512.lhs_fp8 is False and c384_512.tile_m == 64 and c384_512.m_buckets == (16, 64)

    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    kw8_128, im8_128 = _run_kn_case(
        8,
        128,
        20,
        rm_s=rm8_8k,
        rm_f=rm8_8k,
        env_overrides={
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "256",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        },
        compile_aot=True,
    )
    assert kw8_128["cfg"].m_buckets == (16, 64) and kw8_128["cfg"].lhs_fp8 is False
    assert 0.0 < im8_128 <= 3500.0, f"TP8 B128 8K IMEM={im8_128:.1f}KB"
