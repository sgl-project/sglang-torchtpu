"""Unit tests for w136 (TP=8 B=512 W4A8 b2_nocim, TP=16 B=256 short-ctx BF16 b2_nocim, and TP=16 B=512 64w4 unroll_m16_gmm2)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import functools
import gc
import io
import os
import subprocess
import sys
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np


def _set_w136_env(tp: int) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "tiles"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE"] = "statx"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = "128"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M"] = "32"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE"] = "adaptive"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES"] = "3"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE"] = "b64_all"
    os.environ["SGLANG_TPU_MUSE_DECODE_BUG_C_ONESHOT"] = "1"
    os.environ["SGLANG_TPU_MUSE_DECODE_TP16_PARALLEL_RS"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_V2"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FAST_W8"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL"] = "1"
    os.environ["SGLANG_TPU_RPA_V3_DENSE2_GROUP"] = "1"


def test_w136_routing_contracts_and_aot():
    """Verify w136 b2_compact_imem and unroll_m16_gmm2 routing contracts + guards + TPU7x AOT IMEM."""
    from jax.experimental import topologies
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )

    orig_pc = pl.pallas_call
    orig_b2 = w8._run_chip_b2_vmem_core
    k_layers, e_tot, h_dim, i_dim, n1_dim, sb, n_rep = 62, 256, 4096, 4096, 8192, 512, 4
    hidden = 8192

    def _run_case(
        tp: int,
        b_w: int,
        pps: int,
        *,
        fnol: bool = False,
        lhs_fp8: bool = True,
        compile_aot: bool = False,
    ):
        _set_w136_env(tp)
        if not lhs_fp8:
            os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "0"
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys_rows = 256 if tp == 8 else 128

        r_pair = b_w // (tp // 2)
        rm = ("tp16," if tp == 16 else "") + "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        vcols = (
            (
                sum(
                    w
                    for _, _, w in mkk2.step_c_vecs_f32_layout(
                        pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols
                    )
                )
                + 127
            )
            // 128
        ) * 128
        kv_shape = (k_layers, max(pps + 8, 64), phys_rows, 1, 4, 128)
        raw_specs = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
            jax.ShapeDtypeStruct((b_w, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, 4), jnp.int32),
            jax.ShapeDtypeStruct((b_w,), jnp.int32),
            jax.ShapeDtypeStruct((b_w * pps,), jnp.int32),
            jax.ShapeDtypeStruct((b_w * pps,), jnp.int32),
            jax.ShapeDtypeStruct((b_w + 1,), jnp.int32),
            jax.ShapeDtypeStruct((b_w + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((k_layers, hidden, h_dim), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((k_layers, hidden, pre_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((k_layers, hidden, e_tot), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((k_layers, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, e_loc, i_dim, h_dim), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((k_layers, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, h_dim, h_dim), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((k_layers, hidden, qkv_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((k_layers, hidden, gate_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((k_layers, 2, vcols), jnp.float32),
            jax.ShapeDtypeStruct(kv_shape, jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct(kv_shape, jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((b_w, 2, 128), jnp.float32),
            jax.ShapeDtypeStruct((k_layers, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((k_layers, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, n_rep, i_dim, h_dim), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((k_layers, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, 4, e_tot), jnp.int32),
        )
        seen_kn = []
        seen_b2 = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "b2_compact_imem" in fn.keywords:
                seen_kn.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        @functools.wraps(orig_b2)
        def _spy_b2(*ba, **bkw):
            seen_b2.append({
                "compact_imem": bkw.get("compact_imem"),
                "qkv_gate_compact_imem": bkw.get("qkv_gate_compact_imem"),
            })
            return orig_b2(*ba, **bkw)

        with (
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            mock.patch.object(w8, "_run_chip_b2_vmem_core", new=_spy_b2),
        ):
            lowered = jax.jit(
                jax.shard_map(
                    lambda *a, _tp=tp, _rm=rm, _fnol=fnol: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24],
                        cos_sin_step=a[24],
                        rep_w1_stack=a[25],
                        rep_s1_stack=a[26],
                        rep_w2_stack=a[27],
                        rep_s2_stack=a[28],
                        replica_meta_stack=a[29],
                        world_size=_tp,
                        has_rope_any=True,
                        swa_has_rope=True,
                        ful_has_rope=False,
                        k_scale=0.1,
                        v_scale=0.1,
                        rpa_sm_scale_swa=float(64 ** -0.5),
                        rpa_sliding_window_swa=2047,
                        rpa_mode_str_swa=_rm,
                        rpa_sm_scale_ful=float(64 ** -0.5),
                        rpa_mode_str_ful=_rm,
                        kv_pack_dense2=(_tp == 8),
                        kv_pack_bd4=(_tp == 16),
                        replica_cost_mode="tiles",
                        ep_axis_name="model",
                        allow_large_b=True,
                        final_norm_only_last=_fnol,
                    )[:2],
                    mesh=mesh,
                    in_specs=(P(),) * len(raw_specs),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            ).trace(*raw_specs).lower(lowering_platforms=("tpu",))
        im_kb = None
        if compile_aot:
            comp = lowered.compile()
            im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert seen_kn, "Expected b1_moe_b2_kn_kernel pallas_call"
        jax.clear_caches()
        gc.collect()
        return seen_kn[0], seen_b2, im_kb

    # 1. TP=8 B=512 W4A8 8K & 32K: b2_compact_imem=False while keeping b1 compact_imem=True; BF16 stays True.
    # (TP=8 B=512 real Ghostfish 63.94M TPU7x silicon verified in Gate-2; trace/lower routing here + TP=8 B=384 AOT guard.)
    kw8_16, b2_8_16, _ = _run_case(8, 512, 16, lhs_fp8=True, compile_aot=False)
    assert kw8_16["compact_imem"] is True and kw8_16["b2_compact_imem"] is False
    assert kw8_16["b2_qkv_gate_compact_imem"] is None
    assert b2_8_16 and all(b["compact_imem"] is False for b in b2_8_16), b2_8_16

    kw8_64, _, _ = _run_case(8, 512, 64, lhs_fp8=True)
    assert kw8_64["compact_imem"] is True and kw8_64["b2_compact_imem"] is False

    kw8_bf, _, _ = _run_case(8, 512, 16, lhs_fp8=False)
    assert kw8_bf["compact_imem"] is True and kw8_bf["b2_compact_imem"] is True

    kw8_384, _, im8_384 = _run_case(8, 384, 16, lhs_fp8=True, compile_aot=True)
    assert kw8_384["compact_imem"] is True and kw8_384["b2_compact_imem"] is True
    assert im8_384 is not None and im8_384 <= 4500.0, f"TP=8 B=384 8K IMEM={im8_384:.1f}KB"

    # 2. TP=16 B=256 BF16 8K: b2_compact_imem=False (IMEM<=4300KB w/ w163 u4g1); 16K(pps=32) & fnol=True stay True.
    kw16_bf, b2_16_bf, im16_bf = _run_case(16, 256, 16, lhs_fp8=False, compile_aot=True)
    assert kw16_bf["compact_imem"] is True and kw16_bf["b2_compact_imem"] is False
    assert b2_16_bf and all(b["compact_imem"] is False for b in b2_16_bf), b2_16_bf
    assert im16_bf is not None and im16_bf <= 4300.0, f"TP=16 B=256 8K BF16 IMEM={im16_bf:.1f}KB"

    kw16_bf32, _, _ = _run_case(16, 256, 32, lhs_fp8=False)
    assert kw16_bf32["compact_imem"] is True and kw16_bf32["b2_compact_imem"] is True

    kw16_bff, _, _ = _run_case(16, 256, 16, lhs_fp8=False, fnol=True)
    assert kw16_bff["compact_imem"] is True and kw16_bff["b2_compact_imem"] is True

    # 3. TP=16 B=512 W4A8 32K(pps=64) & 16K(pps=32): unroll_m16_gmm2=True (w143 widens W4A8 all pps; w160 us1 IMEM<=5900KB).
    kw16_64, _, im16_64 = _run_case(16, 512, 64, lhs_fp8=True, compile_aot=True)
    assert kw16_64["cfg"].unroll_m16_gmm2 is True
    assert im16_64 is not None and im16_64 <= 5900.0, f"TP=16 B=512 32K W4A8 IMEM={im16_64:.1f}KB"

    kw16_32, _, _ = _run_case(16, 512, 32, lhs_fp8=True)
    assert kw16_32["cfg"].unroll_m16_gmm2 is True

    print(f"W136_ROUTING_AND_AOT_OK tp8_b384={im8_384:.1f}KB tp16_b256_bf={im16_bf:.1f}KB tp16_b512_64w4={im16_64:.1f}KB")


def _run_interpret_worker() -> None:
    """NaN-poisoned race-checked Interpret 0-ULP parity on 8-rank & 16-rank _run_chip_b2_vmem_core."""
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    os.environ["JAX_PLATFORMS"] = "cpu"
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _check_tp(tp: int, b_w: int):
        devs = jax.devices()[:tp]
        mesh = Mesh(np.array(devs), ("model",))
        r_pair = b_w // (tp // 2)
        rows_per_rank = b_w // tp
        hidden, half = 8192, 4096
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        rng = np.random.default_rng(13600 + tp)

        def _put(arr, dt, pspec):
            return jax.device_put(jnp.asarray(arr, dt), jax.sharding.NamedSharding(mesh, pspec))

        moe_sh = _put(rng.normal(0, 0.05, (tp, rows_per_rank, half)).astype(np.float32), jnp.bfloat16, P("model"))
        stream_all = _put(rng.normal(0, 0.05, (tp, r_pair, hidden)).astype(np.float32), jnp.float32, P("model"))
        w_post = _put(rng.normal(0, 0.05, (tp, half, half)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        w_qkv = _put(rng.normal(0, 0.05, (tp, hidden, qkv_cols)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        w_gate = _put(rng.normal(0, 0.05, (tp, hidden, gate_cols)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        v_h = _put(np.ones((1, hidden), np.float32), jnp.float32, P())
        v_h2 = _put(np.ones((1, half), np.float32), jnp.float32, P())
        v_qkv = _put(np.full((1, qkv_cols), 0.02, np.float32), jnp.float32, P())
        v_gate = _put(np.full((1, gate_cols), 0.02, np.float32), jnp.float32, P())

        def _run_mode(*, compact_imem: bool):
            n_ch = tp // 2

            def _k_wrap(
                ms_ref, s_in_ref, wp_hbm, wq_hbm, wg_hbm, vh_r, vh2_r, vq_r, vgt_r,
                out_s_ref, out_q_ref, out_g_ref,
                wp_buf, wq_buf, wg_buf, s_buf, ffn_bf, next_in_vmem, qkv_dst, gate_dst,
                mate_tok, moe_full, d_post, my_p, rec_p, d_cols,
                sem_wp, sem_wq, sem_wg, sem_si, sem_so, c1a_s, c1a_r, ts2_s, ts2_r,
                td2_s, td2_r, p_s, p_r, e_s, e_r, l_s, l_r, id2_s, id2_r,
            ):
                me_rk = jax.lax.axis_index("model").astype(jnp.int32)
                w8._signal_barrier(me_rk, tp)
                w8._wait_barrier(tp)
                pltpu.sync_copy(s_in_ref, s_buf)
                w8._run_chip_b2_vmem_core(
                    s_in_ref, ms_ref, wp_hbm, vh2_r,
                    vh_r, vh_r, vh_r, vh_r,
                    wq_hbm, vq_r, wg_hbm, vgt_r,
                    None, out_s_ref, out_q_ref, out_g_ref, None,
                    wp_buf, wq_buf, wg_buf, s_buf, ffn_bf, next_in_vmem,
                    qkv_dst, mate_tok, moe_full, d_post, my_p, rec_p, ffn_bf, d_cols, None,
                    sem_wp, sem_wq, sem_wg, sem_si, sem_so,
                    c1a_s, c1a_r, ts2_s, ts2_r, td2_s, td2_r, p_s, p_r, e_s, e_r, l_s, l_r, id2_s, id2_r,
                    world_size=tp, sharded_moe_in=True,
                    post_ff_eps=1e-5, post_ff_scale_input=False,
                    next_in_eps=1e-5, next_in_scale_input=False,
                    fuse_qkv_epi=False, qkv_norm_eps=1e-5, query_scale=1.0,
                    k_scale=0.1, v_scale=0.1, has_rope=False, interpret_mode=True,
                    skip_barrier_signal=True, skip_barrier_wait=True,
                    skip_stream_load=True, skip_stream_store=True,
                    next_in_fp8_act_scale=0.5,
                    compact_imem=compact_imem,
                    qkv_gate_compact_imem=None,
                )
                pltpu.sync_copy(s_buf, out_s_ref)
                w8._signal_barrier(me_rk, tp)
                w8._wait_barrier(tp)

            sc_w = (
                pltpu.VMEM((half, half), jnp.float8_e4m3fn),
                pltpu.VMEM((hidden, qkv_cols), jnp.float8_e4m3fn),
                pltpu.VMEM((hidden, gate_cols), jnp.float8_e4m3fn),
                pltpu.VMEM((r_pair, hidden), jnp.float32),
                pltpu.VMEM((r_pair, hidden), jnp.bfloat16),
                pltpu.VMEM((b_w, hidden // 512, 128), jnp.int32),
                pltpu.VMEM((b_w, qkv_cols), jnp.bfloat16),
                pltpu.VMEM((b_w, gate_cols), jnp.bfloat16),
                pltpu.VMEM((rows_per_rank, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((8, 128), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((8, 128), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            )
            with jax.set_mesh(mesh):
                fn = jax.jit(
                    jax.shard_map(
                        lambda ms, sa, wp, wq, wg, vh, vh2, vq, vgt: pl.pallas_call(
                            _k_wrap,
                            out_shape=(
                                jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
                                jax.ShapeDtypeStruct((b_w, qkv_cols), jnp.bfloat16),
                                jax.ShapeDtypeStruct((b_w, gate_cols), jnp.bfloat16),
                            ),
                            grid_spec=pltpu.PrefetchScalarGridSpec(
                                num_scalar_prefetch=0,
                                in_specs=[
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                ],
                                out_specs=(
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                ),
                                grid=(1,),
                                scratch_shapes=sc_w,
                            ),
                            compiler_params=pltpu.CompilerParams(collective_id=(0 if compact_imem else 1)),
                            interpret=ip,
                        )(ms[0], sa[0], wp[0], wq[0], wg[0], vh, vh2, vq, vgt),
                        mesh=mesh,
                        in_specs=(P("model"), P("model"), P("model"), P("model"), P("model"), P(), P(), P(), P()),
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )
                )
                return fn(moe_sh, stream_all, w_post, w_qkv, w_gate, v_h, v_h2, v_qkv, v_gate)

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            ref_out = _run_mode(compact_imem=True)
            jax.tree.map(lambda x: x.block_until_ready(), ref_out)
            new_out = _run_mode(compact_imem=False)
            jax.tree.map(lambda x: x.block_until_ready(), new_out)
        logs = buf.getvalue()
        assert "race detected" not in logs.lower(), logs
        for idx, (ra, na) in enumerate(zip(ref_out, new_out)):
            rn, nn = np.asarray(ra), np.asarray(na)
            assert np.all(np.isfinite(nn.astype(np.float32))), f"tp={tp} out[{idx}] non-finite!"
            if nn.dtype == jnp.bfloat16:
                np.testing.assert_array_equal(rn.view(np.uint16), nn.view(np.uint16), err_msg=f"tp={tp} out[{idx}] bf16 mismatch")
            else:
                np.testing.assert_array_equal(rn, nn, err_msg=f"tp={tp} out[{idx}] mismatch")

    _check_tp(8, 64)
    _check_tp(16, 128)
    print("W136_INTERPRET_0ULP_RACE_FREE_PASS")


def test_w136_b2_nocim_interpret_smoke():
    """Run NaN-poisoned race-checked Interpret 0-ULP parity on 8-rank & 16-rank _run_chip_b2_vmem_core."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=16").strip(),
    }
    proc = subprocess.run(
        [sys.executable, __file__, "--interpret-worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W136_INTERPRET_0ULP_RACE_FREE_PASS" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    if "--interpret-worker" in sys.argv:
        _run_interpret_worker()
    else:
        test_w136_routing_contracts_and_aot()
        test_w136_b2_nocim_interpret_smoke()
        print("PASS: test_muse_w9_kn_w136")
