"""Unit tests for w135 (TP=16 B=384/512 b2_nocim, r_pair==64 QKV/Gate unroll, and during_in_ici_early B=384)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import functools
import gc
import inspect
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


def _set_w135_env(tp: int) -> None:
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


def test_w135_b2_nocim_and_ie1_routing_contracts():
    """Verify w135 b2_compact_imem, b2_qkv_gate_compact_imem, and during_in_ici_early contracts + TPU7x AOT IMEM."""
    from jax.experimental import topologies
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    sig_b2 = inspect.signature(w8._run_chip_b2_vmem_core).parameters
    assert "qkv_gate_compact_imem" in sig_b2
    assert sig_b2["qkv_gate_compact_imem"].default is None

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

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
        _set_w135_env(tp)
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
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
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
                "during_in_ici_early": bool(bkw.get("during_in_ici_early", False)),
                "force_tp8_during_ici_early": bool(bkw.get("force_tp8_during_ici_early", True)),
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

    # 1. TP=16 B=384 8K: fnol=False enables b2_compact_imem=False + during_in_ici_early=True (fnol=True keeps b2_compact_imem=True).
    kw384, b2_384, im384 = _run_case(16, 384, 16, fnol=False, compile_aot=True)
    assert kw384["compact_imem"] is True
    assert kw384["b2_compact_imem"] is False
    assert kw384["b2_qkv_gate_compact_imem"] is None
    assert im384 is not None and im384 <= 4600.0, f"TP=16 B=384 8K IMEM={im384:.1f}KB"
    assert b2_384 and all(
        b["compact_imem"] is False and b["qkv_gate_compact_imem"] is None and b["during_in_ici_early"] is True
        for b in b2_384
    ), b2_384

    kw384_f, _, _ = _run_case(16, 384, 16, fnol=True)
    assert kw384_f["compact_imem"] is True and kw384_f["b2_compact_imem"] is True

    # 2. TP=16 B=512 8K: fnol=False enables qkv_gate_compact_imem=False; fnol=True keeps it None; both set b2_compact_imem=False.
    kw512, b2_512, im512 = _run_case(16, 512, 16, fnol=False, compile_aot=True)
    assert kw512["compact_imem"] is True
    assert kw512["b2_compact_imem"] is False
    assert kw512["b2_qkv_gate_compact_imem"] is False
    assert im512 is not None and im512 <= 4600.0, f"TP=16 B=512 8K IMEM={im512:.1f}KB"
    assert b2_512 and all(
        b["compact_imem"] is False and b["qkv_gate_compact_imem"] is False and b["during_in_ici_early"] is False
        for b in b2_512
    ), b2_512

    kw512_f, b2_512_f, _ = _run_case(16, 512, 16, fnol=True)
    assert kw512_f["b2_compact_imem"] is False and kw512_f["b2_qkv_gate_compact_imem"] is None

    # 3. TP=16 B=512 16K (pps=32, c16384): b2_compact_imem=False, b2_qkv_gate_compact_imem=None.
    kw512_32, _, _ = _run_case(16, 512, 32, fnol=False)
    assert kw512_32["b2_compact_imem"] is False and kw512_32["b2_qkv_gate_compact_imem"] is None

    # 4. Negative guards: TP=16 B=256, TP=16 B=384 pps=32, TP=16 B=384 BF16, TP=16 B=384 split, and TP=8 B=384 remain unchanged.
    kw256, b2_256, _ = _run_case(16, 256, 16, fnol=False)
    assert kw256["b2_compact_imem"] is kw256["compact_imem"] and kw256["b2_qkv_gate_compact_imem"] is None
    assert all(b["during_in_ici_early"] is False for b in b2_256)

    kw384_32, _, _ = _run_case(16, 384, 32, fnol=False)
    assert kw384_32["b2_compact_imem"] is kw384_32["compact_imem"] and kw384_32["b2_qkv_gate_compact_imem"] is None

    kw384_bf16, _, _ = _run_case(16, 384, 16, fnol=False, lhs_fp8=False)
    assert kw384_bf16["b2_compact_imem"] is kw384_bf16["compact_imem"] and kw384_bf16["b2_qkv_gate_compact_imem"] is None

    kw384_spl, _, _ = _run_case(16, 384, 512, fnol=False)
    assert kw384_spl["split_b2_rpad_ful"] is True
    assert kw384_spl["b2_compact_imem"] is kw384_spl["compact_imem"] and kw384_spl["b2_qkv_gate_compact_imem"] is None

    kw_tp8, b2_tp8, _ = _run_case(8, 384, 16, fnol=False)
    assert kw_tp8["b2_compact_imem"] is kw_tp8["compact_imem"] and kw_tp8["b2_qkv_gate_compact_imem"] is None
    assert b2_tp8 and all(b["force_tp8_during_ici_early"] is False and b["during_in_ici_early"] is False for b in b2_tp8)
    print("W135_ROUTING_CONTRACTS_PASS")


def _run_interpret_worker() -> None:
    """16-rank CPU Interpret parity + race detection for _run_chip_b2_vmem_core r_pair=64 unroll."""
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        _run_chip_b2_vmem_core,
        _signal_barrier,
        _wait_barrier,
    )

    assert jax.device_count() == 16, jax.devices()
    mesh16 = Mesh(np.array(jax.devices()), ("model",))
    tp, b_w, r_pair, hidden = 16, 512, 64, 8192
    half = hidden // 2
    rows_per_rank = b_w // tp
    qkv_cols, gate_cols = 640, 512

    rng = np.random.default_rng(13516)
    moe_sh = jnp.asarray(rng.normal(0, 0.05, (tp, rows_per_rank, half)), jnp.bfloat16)
    stream_all = jnp.asarray(rng.normal(0, 0.05, (tp, r_pair, hidden)), jnp.float32)
    w_post = jnp.asarray(rng.normal(0, 0.05, (tp, half, half)), jnp.float32).astype(jnp.float8_e4m3fn)
    w_qkv = jnp.asarray(rng.normal(0, 0.05, (tp, hidden, qkv_cols)), jnp.float32).astype(jnp.float8_e4m3fn)
    w_gate = jnp.asarray(rng.normal(0, 0.05, (tp, hidden, gate_cols)), jnp.float32).astype(jnp.float8_e4m3fn)
    v_h = jnp.ones((1, hidden), jnp.float32)
    v_h2 = jnp.ones((1, half), jnp.float32)
    v_qkv = jnp.full((1, qkv_cols), 0.02, jnp.float32)
    v_gate = jnp.full((1, gate_cols), 0.02, jnp.float32)

    ip = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_mode(*, compact_imem: bool, qkv_gate_compact_imem: bool | None):
        def _kern(
            moe_ref, stream_ref, wpost_ref, wqkv_ref, wgate_ref,
            vh_ref, vh2_ref, vq_ref, vg_ref,
            out_s_ref, out_q_ref, out_g_ref,
            wpost_buf, wqkv_buf, wgate_buf, s_buf, ffn_pair, next_in_vmem,
            qkv_dst, gate_dst, mate_tok, moe_full, d_post, my_p, rec_p, d_cols,
            sem_wp, sem_wq, sem_wg, sem_si, sem_so,
            c1a_s, c1a_r, ts2_s, ts2_r, td2_s, td2_r, p_s, p_r, e_s, e_r, l_s, l_r, id2_s, id2_r,
        ):
            me_rk = jax.lax.axis_index("model").astype(jnp.int32)
            _signal_barrier(me_rk, tp)
            _wait_barrier(tp)
            pltpu.sync_copy(stream_ref, s_buf)
            _run_chip_b2_vmem_core(
                stream_ref, moe_ref, wpost_ref, vh2_ref,
                vh_ref, vh_ref, vh_ref, vh_ref,
                wqkv_ref, vq_ref, wgate_ref, vg_ref,
                None, out_s_ref, out_q_ref, out_g_ref, None,
                wpost_buf, wqkv_buf, wgate_buf, s_buf, ffn_pair, next_in_vmem,
                qkv_dst, mate_tok, moe_full, d_post, my_p, rec_p, ffn_pair, d_cols, None,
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
                qkv_gate_compact_imem=qkv_gate_compact_imem,
            )
            pltpu.sync_copy(s_buf, out_s_ref)
            _signal_barrier(me_rk, tp)
            _wait_barrier(tp)

        scratch = (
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
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((7,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
        )
        with jax.set_mesh(mesh16):
            fn = jax.jit(
                jax.shard_map(
                    lambda ms, sa, wp, wq, wg, vh, vh2, vq, vgt: pl.pallas_call(
                        _kern,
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
                            scratch_shapes=scratch,
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=(0 if compact_imem else 1)),
                        interpret=ip,
                    )(ms[0], sa[0], wp[0], wq[0], wg[0], vh, vh2, vq, vgt),
                    mesh=mesh16,
                    in_specs=(P("model"), P("model"), P("model"), P("model"), P("model"), P(), P(), P(), P()),
                    out_specs=(P("model"), P("model"), P("model")),
                    check_vma=False,
                )
            )
            return fn(moe_sh, stream_all, w_post, w_qkv, w_gate, v_h, v_h2, v_qkv, v_gate)

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        ref_out = _run_mode(compact_imem=True, qkv_gate_compact_imem=None)
        jax.tree.map(lambda x: x.block_until_ready(), ref_out)
        new_out = _run_mode(compact_imem=False, qkv_gate_compact_imem=False)
        jax.tree.map(lambda x: x.block_until_ready(), new_out)
    logs = buf.getvalue()
    assert "race detected" not in logs.lower(), logs
    for idx, (ra, na) in enumerate(zip(ref_out, new_out)):
        rn, nn = np.asarray(ra), np.asarray(na)
        assert np.all(np.isfinite(nn.astype(np.float32))), f"out[{idx}] non-finite!"
        if nn.dtype == jnp.bfloat16:
            np.testing.assert_array_equal(rn.view(np.uint16), nn.view(np.uint16), err_msg=f"out[{idx}] bf16 mismatch")
        else:
            np.testing.assert_array_equal(rn, nn, err_msg=f"out[{idx}] mismatch")
    print("W135_INTERPRET_0ULP_RACE_FREE_PASS")


def test_w135_b2_nocim_interpret_smoke():
    """Run NaN-poisoned race-checked Interpret 0-ULP parity on 16-rank _run_chip_b2_vmem_core."""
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
    assert "W135_INTERPRET_0ULP_RACE_FREE_PASS" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    if "--interpret-worker" in sys.argv:
        _run_interpret_worker()
    else:
        test_w135_b2_nocim_and_ie1_routing_contracts()
        test_w135_b2_nocim_interpret_smoke()
        print("PASS: test_muse_w9_kn_w135")
