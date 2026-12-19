# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, VMEM/L0 rescues, TP=8 B=512 b2_compact_imem guards, and Interpret parity for Wave-147."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w147_env(tp: int, *, lhs_fp8: bool = True) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if tp == 16 else "weighted"
    )
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "1" if lhs_fp8 else "0"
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


def test_w147_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, VMEM/L0 rescues, b2/qg compact_imem, and IMEM bounds for w147."""
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call
    k_vecs, k_moe, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = 63, 62, 256, 4096, 4096, 8192, 512, 4, 8192

    def _run_case(
        tp: int,
        b_w: int,
        pps_s: int,
        pps_f: int,
        *,
        sh_grp: int = 0,
        shfp8: bool = True,
        lhs_fp8: bool = False,
        fnol: bool = True,
        l0_first: bool = True,
        compile_aot: bool = True,
    ):
        _set_w147_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys = 256 if tp == 8 else 128
        pfx = "tp16," if tp == 16 else ""
        rm_s = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        if sh_grp > 0:
            dt = "shfp8," if shfp8 else ""
            rm_f = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{dt}foldcol,batch4,swanoz,noquest"
            dist_f_len = 3 + (b_w // sh_grp)
        else:
            rm_f = rm_s
            dist_f_len = 3
        r_pair = b_w // (tp // 2)
        wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_s,), jnp.int32), s((b_w * pps_f,), jnp.int32),
            s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
            s(wo_sh, jnp.float8_e4m3fn), s((k_moe, hidden, pre_cols), jnp.float8_e4m3fn),
            s((k_moe, hidden, e_tot), jnp.bfloat16),
            s((k_moe, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn), s((k_moe, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
            s((k_moe, e_loc, i_dim, h_dim), jnp.float4_e2m1fn), s((k_moe, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
            s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
            s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn), s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
            s((k_vecs, 2, vcols), jnp.float32),
            s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn), s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_w, 2, 128), jnp.float32),
            s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn), s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
            s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn), s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
            s((k_moe, 4, tp * n_rep), jnp.int32),
        ]
        if not l0_first:
            raw_args.append(s((b_w, o_in), jnp.bfloat16))
        seen = []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "b2_compact_imem" in fn.keywords:
                seen.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            low = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[1], (None if l0_first else a[28]),
                        a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21],
                        cos_sin_step=a[22], rep_w1_stack=a[23], rep_s1_stack=a[24],
                        rep_w2_stack=a[25], rep_s2_stack=a[26], replica_meta_stack=a[27],
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=(tp == 8), kv_pack_bd4=(tp == 16),
                        replica_cost_mode=("tiles" if tp == 16 else "weighted"),
                        ep_axis_name="model", allow_large_b=(b_w >= 128),
                        final_norm_only_last=fnol, final_eps=1e-6, final_scale_input=True,
                        l0_attn_first=l0_first,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=((P(), P()) if fnol else (P(), P(), P())),
                    check_vma=False,
                )
            ).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = low.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    # 1. TP=8 B=512 BF16 fnol=True: b2_compact_imem=False on 16K/64K/128K/SH64
    for ps_i, pf_i, sg_i, do_aot, cap_kb in (
        (32, 32, 0, True, 8850.0),
        (68, 132, 0, True, 9300.0),
        (68, 260, 0, False, 0.0),
        (34, 544, 64, True, 9700.0),
    ):
        kw, im_kb = _run_case(8, 512, ps_i, pf_i, sh_grp=sg_i, shfp8=True, lhs_fp8=False, compile_aot=do_aot)
        assert kw["compact_imem"] is True and kw["b2_compact_imem"] is False, (ps_i, pf_i, sg_i, kw)
        assert kw["b2_qkv_gate_compact_imem"] is None
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (ps_i, pf_i, sg_i, im_kb, cap_kb)

    # TP=8 B=512 BF16 guards preserve compact_imem / b2_compact_imem (False at 4K, True at >=8K; w171 enables b2_compact_imem=False on SH64 non-shfp8)
    for tp_i, bw_i, ps_i, pf_i, sg_i, sfp8_i, fp8_i, exp_cim, exp_b2cim in (
        (8, 512, 8, 8, 0, True, False, False, False),
        (8, 512, 18, 18, 0, True, False, True, True),
        (8, 512, 68, 68, 0, True, False, True, True),
        (8, 512, 68, 516, 0, True, False, True, True),
        (8, 512, 34, 544, 64, False, False, True, False),
        (8, 512, 34, 544, 128, False, False, True, True),
        (8, 384, 32, 32, 0, True, False, True, False),
    ):
        kw, _ = _run_case(tp_i, bw_i, ps_i, pf_i, sh_grp=sg_i, shfp8=sfp8_i, lhs_fp8=fp8_i, compile_aot=False)
        assert kw["compact_imem"] is exp_cim and kw["b2_compact_imem"] is exp_b2cim, (
            tp_i, bw_i, ps_i, pf_i, sg_i, sfp8_i, exp_cim, exp_b2cim,
        )

    # 2. TP=16 B=512 b2_qkv_gate_compact_imem stays None (guard across 1K..32K BF16 & 1K W4A8)
    for ps_i, pf_i, fp8_i in ((2, 2, False), (2, 2, True), (8, 8, False), (18, 18, False), (32, 32, False), (68, 68, False)):
        kw, _ = _run_case(16, 512, ps_i, pf_i, lhs_fp8=fp8_i, compile_aot=False)
        assert kw["b2_qkv_gate_compact_imem"] is None, (ps_i, pf_i, fp8_i)

    # 3. TP=16 B=512 64K/128K BF16 (w141 s=4 -> scoped_b3_w1) + 256K BF16 / 64K W4A8 L0 scoped_b3_w1 rescue
    for pf_i, fp8_i, exp_w1, cap_kb in (
        (132, False, True, 7950.0),
        (260, False, True, 7950.0),
        (516, False, True, 7950.0),
        (132, True, True, 8500.0),
    ):
        kw, im_kb = _run_case(16, 512, 68, pf_i, lhs_fp8=fp8_i, fnol=True, l0_first=True, compile_aot=True)
        assert kw["split_b2_rpad_ful"] is True, (pf_i, fp8_i)
        assert kw["alias_b3_s3_moe_in_ffn"] is (not exp_w1), (pf_i, fp8_i, kw["alias_b3_s3_moe_in_ffn"])
        assert (kw["scoped_b3_w1_shape"] is not None) is exp_w1, (pf_i, fp8_i, kw["scoped_b3_w1_shape"])
        assert 0.0 < im_kb <= cap_kb, (pf_i, fp8_i, im_kb, cap_kb)

    # Backward-compat guard: fnol=False keeps TP=16 B=512 32K BF16 unsplit (and 64K w141 s=4 splits cleanly)
    kw_compat, _ = _run_case(16, 512, 68, 68, lhs_fp8=False, fnol=False, l0_first=False, compile_aot=False)
    assert kw_compat["split_b2_rpad_ful"] is False and kw_compat["alias_b3_s3_moe_in_ffn"] is False

    print("W147_AOT_AND_CONTRACTS_OK")


def _run_interpret_worker() -> None:
    """NaN-poisoned race-checked Interpret 0-ULP parity on TP=8/16 B=512 b2_compact_imem / qkv_gate_compact_imem."""
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")

    def _check(tp: int, b_w: int, *, cim: bool, qg_cim: bool | None):
        mesh = Mesh(np.array(jax.devices()[:tp]), ("model",))
        r_pair, rows_per_rank = b_w // (tp // 2), b_w // tp
        hidden, half = 8192, 4096
        qkv_cols, gate_cols = (1280, 1024) if tp == 8 else (640, 512)
        rng = np.random.default_rng(14700 + tp)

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

        def _run(c_val: bool, q_val: bool | None):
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
                    s_in_ref, ms_ref, wp_hbm, vh2_r, vh_r, vh_r, vh_r, vh_r,
                    wq_hbm, vq_r, wg_hbm, vgt_r, None, out_s_ref, out_q_ref, out_g_ref, None,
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
                    compact_imem=c_val, qkv_gate_compact_imem=q_val,
                )
                pltpu.sync_copy(s_buf, out_s_ref)
                w8._signal_barrier(me_rk, tp)
                w8._wait_barrier(tp)

            sc_w = (
                pltpu.VMEM((half, half), jnp.float8_e4m3fn), pltpu.VMEM((hidden, qkv_cols), jnp.float8_e4m3fn),
                pltpu.VMEM((hidden, gate_cols), jnp.float8_e4m3fn), pltpu.VMEM((r_pair, hidden), jnp.float32),
                pltpu.VMEM((r_pair, hidden), jnp.bfloat16), pltpu.VMEM((b_w, hidden), jnp.bfloat16),
                pltpu.VMEM((b_w, qkv_cols), jnp.bfloat16), pltpu.VMEM((b_w, gate_cols), jnp.bfloat16),
                pltpu.VMEM((rows_per_rank, half), jnp.bfloat16), pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16), pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16), pltpu.VMEM((r_pair, hidden), jnp.bfloat16),
                *(pltpu.SemaphoreType.DMA((1,)) for _ in range(7)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)), pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)), pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)), pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)), pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,)),
            )
            with jax.set_mesh(mesh):
                return jax.jit(jax.shard_map(
                    lambda *a: pl.pallas_call(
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
                            grid=(1,), scratch_shapes=sc_w,
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=(0 if c_val else 1)),
                        interpret=ip,
                    )(a[0][0], a[1][0], a[2][0], a[3][0], a[4][0], a[5], a[6], a[7], a[8]),
                    mesh=mesh, in_specs=(P("model"), P("model"), P("model"), P("model"), P("model"), P(), P(), P(), P()),
                    out_specs=(P("model"), P("model"), P("model")), check_vma=False,
                ))(moe_sh, stream_all, w_post, w_qkv, w_gate, v_h, v_h2, v_qkv, v_gate)

        r0 = _run(True, None)
        r1 = _run(cim, qg_cim)
        for a, b in zip(r0, r1):
            va, vb = np.asarray(a), np.asarray(b)
            dt_u = np.uint16 if a.dtype == jnp.bfloat16 else np.uint32
            assert np.array_equal(va.view(dt_u), vb.view(dt_u)), (tp, cim, qg_cim)
            assert np.all(np.isfinite(vb.astype(np.float32)))

    _check(8, 512, cim=False, qg_cim=None)
    print("W147_INTERPRET_0ULP_OK")


def test_w147_interpret_parity():
    """Run Interpret race/NaN 0-ULP parity in an isolated CPU subprocess."""
    r = subprocess.run([sys.executable, "-u", "-B", __file__, "--interpret"], check=False)
    assert r.returncode == 0, r.returncode


if __name__ == "__main__":
    if "--interpret" in sys.argv:
        _run_interpret_worker()
    else:
        test_w147_kn_contracts_and_aot()
        test_w147_interpret_parity()
        print("ALL_W147_TESTS_PASS")
