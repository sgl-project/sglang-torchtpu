# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for dec-moe-w72 (B=128 3-scope)."""

from __future__ import annotations

import gc
import inspect
import os
from unittest import mock

import numpy as np


def test_w72_kn_b128_3scope_gates_compat_and_aot():
    """Verify dec-moe-w72 B=128 3-scope gating, force_3scope compat, short_full_cap/compact_imem guards, & AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    assert "force_3scope" in inspect.signature(mkb._prepare_chip_b1_moe_b2_setup).parameters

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
        wo_rows = o_in if B_w < 128 else 8192
        wo_cols = 8192 if B_w < 128 else 4096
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
        }
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "use_3scope" in fn.keywords:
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
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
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
    rm16_256k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"
    rm16_sh64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"

    # 1. TP=16 B=128: pps>=8 -> 3-scope ON (nobar OFF, alias_s1_tp16_b128 ON, compact_imem OFF, nc=True);
    #    pps<8 (1K) -> 3-scope OFF (w106 2-scope preserved).
    kw16_1k, _ = _run_kn(16, 128, 5, 5, rm_s=rm16_1k, rm_f=rm16_1k, compile_aot=False)
    assert kw16_1k["use_3scope"] is False and kw16_1k["alias_b3_s1_tp16_b128"] is False

    kw16_8k, im16_8k = _run_kn(16, 128, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, compile_aot=True)
    assert kw16_8k["use_3scope"] is True and kw16_8k["outer_b1_nobar"] is False
    assert kw16_8k["alias_b3_s1_tp16_b128"] is True and kw16_8k["compact_imem"] is False
    assert kw16_8k["cfg"].nc1024_small_m is False and im16_8k < 4400.0, im16_8k

    kw16_256k, im16_256k = _run_kn(16, 128, 5, 544, rm_s=rm16_1k, rm_f=rm16_256k, compile_aot=True)
    assert kw16_256k["use_3scope"] is True and kw16_256k["alias_b3_s1_tp16_b128"] is True
    assert im16_256k < 4400.0, im16_256k

    kw16_sh, _ = _run_kn(16, 128, 5, 264, rm_s=rm16_1k, rm_f=rm16_sh64, shared=True, compile_aot=False)
    assert kw16_sh["use_3scope"] is True and kw16_sh["alias_b3_s1_tp16_b128"] is True

    # 2. TP=8 B=128: pps<=5 & 8<pps<=24 non-shared -> 3-scope ON (w164); 4K (pps=8), >=16K & shared -> 3-scope OFF.
    kw8_1k, im8_1k = _run_kn(8, 128, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, compile_aot=True)
    assert kw8_1k["use_3scope"] is True and kw8_1k["alias_b3_s1_tp16_b128"] is False
    assert kw8_1k["cfg"].nc1024_small_m is False and im8_1k < 3600.0, im8_1k

    kw8_8k, _ = _run_kn(8, 128, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, compile_aot=False)
    assert kw8_8k["use_3scope"] is True
    kw8_16k, _ = _run_kn(8, 128, 32, 32, rm_s=rm8_8k, rm_f=rm8_8k, compile_aot=False)
    assert kw8_16k["use_3scope"] is False
    kw8_256k, _ = _run_kn(8, 128, 20, 544, rm_s=rm8_8k, rm_f=rm8_256k, compile_aot=False)
    assert kw8_256k["use_3scope"] is False
    kw8_sh, _ = _run_kn(8, 128, 5, 5, rm_s=rm8_1k, rm_f=rm8_sh64, shared=True, compile_aot=False)
    assert kw8_sh["use_3scope"] is False

    # 3. K=2 and B=64 stay untouched (use_3scope=False).
    kw16_64, _ = _run_kn(16, 64, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, compile_aot=False)
    assert kw16_64["use_3scope"] is False

    # 4. Backward-compat when older b2 lacks force_3scope parameter.
    orig_prep = mkb._prepare_chip_b1_moe_b2_setup

    def _legacy_prep(*pa, **pkw):
        assert "force_3scope" not in pkw
        return orig_prep(*pa, **pkw)

    with mock.patch.object(mkkn, "_prepare_chip_b1_moe_b2_setup", side_effect=_legacy_prep):
        kw_leg, _ = _run_kn(16, 128, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, compile_aot=False)
        assert kw_leg["use_3scope"] is False


def test_w72_kn_tp16_b128_3scope_s1_unpack_interpret_parity():
    """Verify eager race-detected NaN Interpret 0-ULP parity for single-memref _ni_s1 split & s1_it unpacking."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    if len(jax.devices("cpu")) < 16:
        return

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20260072)
    tp, rows, r_pair, h_itp, h_pre_itp = 16, 128, 16, 2048, 1024
    half, pre_cols, o_in, n_exp = h_itp // 2, h_pre_itp // 2, h_itp // tp, 256
    mesh = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))

    st_np = (rng.standard_normal((tp * r_pair, h_itp)) * 0.3).astype(np.float32)
    gat_np = (rng.standard_normal((rows, o_in)) * 0.25).astype(np.float32)
    wo_np = (rng.standard_normal((h_itp, h_itp)) * 0.03).astype(np.float32)
    wpre_np = (rng.standard_normal((h_itp, h_pre_itp)) * 0.03).astype(np.float32)
    wrtr_np = (rng.standard_normal((h_itp, n_exp)) * 0.02).astype(np.float32)
    vec1 = jnp.ones((1, h_itp), jnp.float32) * 1.05
    vec_pre = jnp.ones((1, h_pre_itp), jnp.float32) * 1.05
    sc_wo = jnp.ones((1, h_itp), jnp.float32) * 0.02
    sc_pre = jnp.ones((1, pre_cols), jnp.float32) * 0.02

    st_sh = jnp.asarray(st_np, jnp.float32)
    gat_j = jnp.asarray(gat_np, jnp.bfloat16)
    wo_j = jnp.asarray(wo_np, jnp.float8_e4m3fn)
    wpre_j = jnp.asarray(wpre_np, jnp.float8_e4m3fn)
    wrtr_j = jnp.asarray(wrtr_np, jnp.bfloat16)

    def _run_b1_split_itp(single_ni_s1: bool):
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA
        sems_shapes = [sem((2,))] + [sem((1,))] * 16 + [sem((7,))] * 6
        base_sc = [
            vmem((h_itp, pre_cols), jnp.float8_e4m3fn),
            vmem((h_itp, n_exp), jnp.bfloat16),
            vmem((r_pair, h_itp), jnp.float32),
            *(
                [vmem((rows, h_itp), jnp.bfloat16)]
                if single_ni_s1
                else [vmem((rows, half), jnp.bfloat16), vmem((rows, half), jnp.bfloat16)]
            ),
            vmem((rows, half), jnp.bfloat16),
            vmem((4 * r_pair, half), jnp.bfloat16),
            vmem((2 * r_pair, half), jnp.bfloat16),
            vmem((r_pair, half), jnp.bfloat16),
            vmem((8, 128), jnp.bfloat16),
            vmem((r_pair, half), jnp.bfloat16),
            vmem((r_pair, half), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, h_itp), jnp.bfloat16),
            vmem((r_pair, h_itp), jnp.float32),
            vmem((r_pair, pre_cols), jnp.bfloat16),
            vmem((r_pair, 128), jnp.float32),
            vmem((r_pair, 128), jnp.float32),
            vmem((8, 128), jnp.bfloat16),
            vmem((2, 2 * o_in, half), jnp.float8_e4m3fn),
            *sems_shapes,
        ]

        def _kern(st_r, gat_r, wo_r, wp_r, wr_r, sc_wo_r, vec1_r, sc_pre_r, vec_pre_r, out_rtr, out_exp, *sc):
            it_s = iter(sc)
            w_pre_b = next(it_s)
            w_rtr_b = next(it_s)
            s_b = next(it_s)
            if single_ni_s1:
                ni_s1 = next(it_s)
                send_h = ni_s1.at[:, pl.ds(0, half)]
                own_h = ni_s1.at[:, pl.ds(half, half)]
            else:
                own_h = next(it_s)
                send_h = next(it_s)
            mate_r = next(it_s)
            rs1_a, rs1_b, rs2_a, rs2_b = next(it_s), next(it_s), next(it_s), next(it_s)
            my_p, rec_p, sq_pa, ffnp, rtrp = next(it_s), next(it_s), next(it_s), next(it_s), next(it_s)
            pre_my, pre_m, sq_pre, exp3, wo_b = next(it_s), next(it_s), next(it_s), next(it_s), next(it_s)
            sm = [next(it_s) for _ in range(23)]
            me_i = jax.lax.axis_index("model").astype(jnp.int32)
            side_i = me_i & jnp.int32(1)
            wo_h_sl = wo_r.at[:, pl.ds(pl.multiple_of(side_i * half, 128), half)]
            wp_h_sl = wp_r.at[:, pl.ds(pl.multiple_of(side_i * pre_cols, 128), pre_cols)]
            w8._run_chip_b1_vmem_core(
                st_r, gat_r, wo_h_sl, sc_wo_r, vec1_r, vec1_r, vec1_r,
                wp_h_sl, sc_pre_r, wr_r, vec_pre_r, st_r, out_rtr, out_exp,
                wo_b, w_pre_b, w_rtr_b, s_b, send_h, mate_r, own_h,
                rs1_a, rs1_b, rs2_a, rs2_b, my_p, rec_p, sq_pa, ffnp, rtrp,
                pre_my, pre_m, sq_pre, exp3,
                *sm,
                world_size=tp, pa_eps=1e-5, pre_ff_eps=1e-5, pre_ff_scale_input=True,
                router_multiplier=1.0, pre_exp_eps=1e-5, pre_exp_scale_input=True,
                early_router_and_log_ag=True, parallel_rs=True,
                skip_stream_store=True, interpret_mode=True,
            )

        b_sp = pl.BlockSpec(memory_space=pltpu.HBM)
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh):
            res = jax.shard_map(
                lambda st_v, g_v, wo_v, wp_v, wr_v, scw_v, v1_v, scp_v, vp_v: pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((rows, n_exp), jnp.float32),
                        jax.ShapeDtypeStruct((rows, h_pre_itp), jnp.bfloat16),
                    ),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        in_specs=(b_sp, v_sp, b_sp, b_sp, b_sp, v_sp, v_sp, v_sp, v_sp),
                        out_specs=(v_sp, v_sp),
                        scratch_shapes=tuple(base_sc),
                    ),
                    compiler_params=pltpu.CompilerParams(collective_id=0),
                    interpret=ip_eager,
                )(st_v, g_v, wo_v, wp_v, wr_v, scw_v, v1_v, scp_v, vp_v),
                mesh=mesh,
                in_specs=(P("model", None), P(), P(), P(), P(), P(), P(), P(), P()),
                out_specs=(P(), P()),
                check_vma=False,
            )(st_sh, gat_j, wo_j, wpre_j, wrtr_j, sc_wo, vec1, sc_pre, vec_pre)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return res

    r_single = _run_b1_split_itp(True)
    r_split = _run_b1_split_itp(False)
    assert np.all(np.isfinite(np.asarray(r_single[0], np.float32)))
    assert np.all(np.isfinite(np.asarray(r_single[1], np.float32)))
    np.testing.assert_array_equal(
        np.asarray(r_single[0], np.float32).view(np.uint32),
        np.asarray(r_split[0], np.float32).view(np.uint32),
    )
    np.testing.assert_array_equal(
        np.asarray(r_single[1]).view(np.uint16),
        np.asarray(r_split[1]).view(np.uint16),
    )
    jax.clear_caches()
    gc.collect()
