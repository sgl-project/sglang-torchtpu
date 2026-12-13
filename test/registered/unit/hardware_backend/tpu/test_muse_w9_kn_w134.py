# SPDX-License-Identifier: Apache-2.0
"""Unit tests + TPU7x K=62 AOT + Interpret race/0-ULP parity for w134 (TP=8 B=64 outer_b1_nobar_2s)."""

from __future__ import annotations

import gc
import io
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def _base_env() -> dict[str, str]:
    return {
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


def test_w134_tp8_b64_outer_b1_nobar_2s_guards_and_aot():
    """Verify w134 TP=8 B=64 outer_b1_nobar_2s dispatch, negative guards, scratch shapes, and K=62 AOT IMEM."""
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
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _run_case(B_w: int, pps_f: int, *, compile_aot: bool = False):
        tp, K_tot, phys = 8, 62, 256
        e_loc, n_rep = 256 // tp, 4
        o_in, qkv_c, gate_c = 8192 // tp, 1280, 8192 // tp
        r_pair = B_w // (tp // 2)
        pps_s = min(pps_f, 68)
        n_swa, n_ful = 46, 16
        rm = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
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
        lm = np.zeros((K_tot, 4), dtype=np.int32)
        si, fi = 0, 0
        for li in range(K_tot):
            is_f = 1 if (li % 4 == 3 and fi < n_ful) or si >= n_swa else 0
            if is_f:
                lm[li] = [1, fi, fi, 1]
                fi += 1
            else:
                lm[li] = [0, si, 0, 1]
                si += 1
        specs = [
            ((r_pair, 8192), jnp.float32),
            ((B_w, o_in), jnp.bfloat16),
            ((B_w,), jnp.int32),
            ((B_w * pps_s,), jnp.int32),
            ((B_w * pps_f,), jnp.int32),
            ((B_w + 1,), jnp.int32),
            ((B_w + 1,), jnp.int32),
            ((3,), jnp.int32),
            ((3,), jnp.int32),
            ((K_tot, o_in, 8192), jnp.float8_e4m3fn),
            ((K_tot, 8192, 2048), jnp.float8_e4m3fn),
            ((K_tot, 8192, 256), jnp.bfloat16),
            ((K_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn),
            ((K_tot, e_loc, 8, 8192), jnp.bfloat16),
            ((K_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn),
            ((K_tot, e_loc, 8, 4096), jnp.bfloat16),
            ((K_tot, 4096, 4096), jnp.float8_e4m3fn),
            ((K_tot, 8192, qkv_c), jnp.float8_e4m3fn),
            ((K_tot, 8192, gate_c), jnp.float8_e4m3fn),
            ((K_tot, 2, v_cols), jnp.float32),
            ((n_swa, 128 + B_w * 4, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ((n_ful, 128 + B_w * 4, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ((B_w, 2, 128), jnp.float32),
            ((K_tot, 4), jnp.float32),
            ((K_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn),
            ((K_tot, n_rep, 8, 8192), jnp.bfloat16),
            ((K_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn),
            ((K_tot, n_rep, 8, 4096), jnp.bfloat16),
            ((K_tot, 4, tp * n_rep), jnp.int32),
        ]
        sh_args = tuple(s(shp, dt, sharding=NamedSharding(mesh8, P())) for shp, dt in specs)
        seen: dict = {}

        def _cap(fn, *pa, **pkw):
            seen["kw"] = dict(fn.keywords)
            seen["pkw"] = dict(pkw)
            return orig_pc(fn, *pa, **pkw)

        env_case = {
            **_base_env(),
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "weighted",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        }
        with mock.patch.dict(os.environ, env_case), mock.patch.object(pl, "pallas_call", side_effect=_cap), jax.set_mesh(mesh8):
            lowered = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[0], a[1], jnp.asarray(lm), a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18],
                        a[19], a[20], a[21],
                        cos_sin_step=a[22],
                        free_params_stack=a[23],
                        rep_w1_stack=a[24],
                        rep_s1_stack=a[25],
                        rep_w2_stack=a[26],
                        rep_s2_stack=a[27],
                        replica_meta_stack=a[28],
                        world_size=tp,
                        has_rope_any=True,
                        swa_has_rope=True,
                        ful_has_rope=False,
                        rpa_sliding_window_swa=2047,
                        rpa_mode_str_swa=rm,
                        rpa_mode_str_ful=rm,
                        kv_pack_dense2=True,
                        kv_pack_bd4=False,
                        replica_cost_mode="weighted",
                        ep_axis_name="model",
                        allow_large_b=(B_w >= 128),
                        final_norm_only_last=True,
                    )[:2],
                    mesh=mesh8,
                    in_specs=(P(),) * len(specs),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            ).lower(*sh_args)
            im_kb = None
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen["kw"], seen["pkw"], im_kb

    # Positive contracts + K=62 TPU7x AOT IMEM checks
    kw_1k, pkw_1k, im_1k = _run_case(64, 4, compile_aot=True)
    assert kw_1k["use_3scope"] is False and kw_1k["defer_b2_weights"] is True
    assert kw_1k["split_b2_rpad_swa"] is False and kw_1k["split_b2_rpad_ful"] is False
    assert kw_1k["outer_b1_nobar_2s"] is True
    assert im_1k is not None and im_1k <= 3760.0, f"TP8 B64 1K IMEM={im_1k:.1f}KB"
    # Verify outer_b1_2s_mate + 4x outer_b1_2s_rs buffers exist in scratch_shapes
    all_shapes = [getattr(x, "shape", None) for x in pkw_1k["grid_spec"].scratch_shapes]
    assert (64, 4096) in all_shapes and all_shapes.count((32, 2048)) >= 2 and all_shapes.count((16, 2048)) >= 2, all_shapes[-8:]

    kw_8k, _, im_8k = _run_case(64, 18, compile_aot=True)
    assert kw_8k["use_3scope"] is False and kw_8k["defer_b2_weights"] is True
    assert kw_8k["hoist_2s_b2"] is True and kw_8k["outer_b1_nobar_2s"] is True
    assert im_8k is not None and im_8k <= 3820.0, f"TP8 B64 8K IMEM={im_8k:.1f}KB"

    kw_16k, _, _ = _run_case(64, 34, compile_aot=False)
    assert kw_16k["outer_b1_nobar_2s"] is True

    # Negative guards: B=64 split_2s (256K), B=32, B=128 keep outer_b1_nobar_2s=False
    kw_256k, _, _ = _run_case(64, 512, compile_aot=False)
    assert kw_256k["split_b2_rpad_ful"] is True and kw_256k["outer_b1_nobar_2s"] is False

    kw_32, _, _ = _run_case(32, 18, compile_aot=False)
    assert kw_32["outer_b1_nobar_2s"] is False

    kw_128, _, _ = _run_case(128, 18, compile_aot=False)
    assert kw_128["use_3scope"] is True and kw_128["outer_b1_nobar_2s"] is False


def _run_interpret_worker() -> None:
    """Subprocess entry for 8-rank CPU Interpret parity + race detection of w134 outer_b1_nobar_2s."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.decode_collective_bridges_w8 import _run_chip_b1_vmem_core

    assert jax.device_count() == 8, jax.devices()
    mesh8 = Mesh(np.array(jax.devices()), ("model",))
    tp, B_w, r_pair, hidden, o_in, pre_c = 8, 64, 16, 8192, 1024, 2048
    half = hidden // 2
    q_rs = half // 2

    rng = np.random.default_rng(13464)
    stream_all = jnp.asarray(rng.normal(0, 0.05, (tp, r_pair, hidden)), dtype=jnp.float32)
    gated_in = jnp.asarray(rng.normal(0, 0.05, (B_w, o_in)), dtype=jnp.bfloat16)
    wo_all = jnp.asarray(rng.normal(0, 0.05, (tp, o_in, hidden)), dtype=jnp.float32).astype(jnp.float8_e4m3fn)
    wpre_all = jnp.asarray(rng.normal(0, 0.05, (tp, hidden, pre_c)), dtype=jnp.float32).astype(jnp.float8_e4m3fn)
    wrtr = jnp.asarray(rng.normal(0, 0.1, (hidden, 256)), dtype=jnp.bfloat16)
    v_one_h = jnp.ones((1, hidden), dtype=jnp.float32)
    v_one_p = jnp.ones((1, pre_c), dtype=jnp.float32)
    v_one_e = jnp.ones((1, 4096), dtype=jnp.float32)

    ip = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _run_mode(*, nobar_2s: bool):
        def _kern(
            stream_ref, gated_ref, wo_ref, wpre_ref, wrtr_ref,
            v_h_ref, v_p_ref, v_e_ref,
            out_exp_ref, out_log_ref, out_s_ref,
            # scratch
            wo_buf, wpre_buf, wrtr_buf, s_buf, next_in_outer,
            mate_recv, my_p, rec_p, sq_pa, ffnp, rtrp, pre_my, pre_mate, sq_pre,
            outer_mate, r1a, r1b, r2a, r2b,
            sem_wo, sem_wpre, sem_wrtr, sem_si, sem_so,
            c1a_s, c1a_r, rs1_s, rs1_r, rs2_s, rs2_r, rs3_s, rs3_r,
            c1c_s, c1c_r, pre_s, pre_r, age_s, age_r, agd_s, agd_r, agl_s, agl_r,
        ):
            from sglang_tpu.kernels.decode_collective_bridges_w8 import _signal_barrier, _wait_barrier

            me_rk = jax.lax.axis_index("model").astype(jnp.int32)
            # Outer-scope lifetime guard in Interpret (mimics pallas_call outer entry/exit).
            _signal_barrier(me_rk, tp)
            _wait_barrier(tp)
            pltpu.sync_copy(stream_ref, s_buf)
            send_h = next_in_outer.at[:, pl.ds(0, half)]
            own_h = next_in_outer.at[:, pl.ds(half, half)]
            for _step in range(2):
                _run_chip_b1_vmem_core(
                    stream_ref, gated_ref, wo_ref, v_h_ref,
                    v_h_ref, v_h_ref, v_h_ref,
                    wpre_ref, v_p_ref, wrtr_ref, v_e_ref,
                    out_s_ref, out_log_ref, None,
                    wo_buf, wpre_buf, wrtr_buf, s_buf,
                    send_h, (outer_mate if nobar_2s else mate_recv), own_h,
                    r1a, r1b, r2a, r2b,
                    my_p, rec_p, sq_pa, ffnp, rtrp,
                    pre_my, pre_mate, sq_pre, out_exp_ref,
                    sem_wo, sem_wpre, sem_wrtr, sem_si, sem_so,
                    c1a_s, c1a_r, rs1_s, rs1_r, rs2_s, rs2_r, rs3_s, rs3_r,
                    c1c_s, c1c_r, pre_s, pre_r, age_s, age_r, agd_s, agd_r, agl_s, agl_r,
                    world_size=tp, pa_eps=1e-5, pre_ff_eps=1e-5, pre_ff_scale_input=False,
                    router_multiplier=1.0, pre_exp_eps=1e-5, pre_exp_scale_input=False,
                    skip_barrier_signal=nobar_2s, skip_barrier_wait=nobar_2s,
                    allow_wors_1shot_nobar=nobar_2s,
                    skip_stream_load=True, skip_stream_store=True,
                    early_router_and_log_ag=True,
                    out_expert_3d_ref=out_exp_ref,
                    prestarted_wo_dma=False,
                    interpret_mode=True,
                )
            pltpu.sync_copy(s_buf, out_s_ref)
            _signal_barrier(me_rk, tp)
            _wait_barrier(tp)

        scratch = (
            pltpu.VMEM((2, o_in, half), jnp.float8_e4m3fn),
            pltpu.VMEM((hidden, pre_c), jnp.float8_e4m3fn),
            pltpu.VMEM((hidden, 256), jnp.bfloat16),
            pltpu.VMEM((r_pair, hidden), jnp.float32),
            pltpu.VMEM((B_w, hidden), jnp.bfloat16),
            pltpu.VMEM((B_w, half), jnp.bfloat16),
            pltpu.VMEM((r_pair, half), jnp.bfloat16),
            pltpu.VMEM((r_pair, half), jnp.bfloat16),
            pltpu.VMEM((r_pair, 128), jnp.float32),
            pltpu.VMEM((r_pair, hidden), jnp.bfloat16),
            pltpu.VMEM((r_pair, hidden), jnp.float32),
            pltpu.VMEM((r_pair, pre_c), jnp.bfloat16),
            pltpu.VMEM((r_pair, 128), jnp.float32),
            pltpu.VMEM((r_pair, 128), jnp.float32),
            pltpu.VMEM((B_w, half), jnp.bfloat16),
            pltpu.VMEM((2 * r_pair, q_rs), jnp.bfloat16),
            pltpu.VMEM((2 * r_pair, q_rs), jnp.bfloat16),
            pltpu.VMEM((r_pair, q_rs), jnp.bfloat16),
            pltpu.VMEM((r_pair, q_rs), jnp.bfloat16),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((1,)), pltpu.SemaphoreType.DMA((1,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
            pltpu.SemaphoreType.DMA((3,)), pltpu.SemaphoreType.DMA((3,)),
        )
        with jax.set_mesh(mesh8):
            fn = jax.jit(
                jax.shard_map(
                    lambda s_rk, g, wo, wp, wr, vh, vp, ve: pl.pallas_call(
                        _kern,
                        out_shape=(
                            jax.ShapeDtypeStruct((B_w, 32, 128), jnp.bfloat16),
                            jax.ShapeDtypeStruct((B_w, 256), jnp.float32),
                            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
                        ),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=0,
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                            ],
                            out_specs=(
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.HBM),
                            ),
                            grid=(1,),
                            scratch_shapes=scratch,
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=(1 if nobar_2s else 0)),
                        interpret=ip,
                    )(s_rk[0], g, wo[0], wp[0], wr, vh, vp, ve),
                    mesh=mesh8,
                    in_specs=(P("model"), P(), P("model"), P("model"), P(), P(), P(), P()),
                    out_specs=(P("model"), P("model"), P("model")),
                    check_vma=False,
                )
            )
            return fn(stream_all, gated_in, wo_all, wpre_all, wrtr, v_one_h, v_one_p, v_one_e)

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        ref_out = _run_mode(nobar_2s=False)
        jax.tree.map(lambda x: x.block_until_ready(), ref_out)
        new_out = _run_mode(nobar_2s=True)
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
    print("W134_INTERPRET_0ULP_RACE_FREE_PASS")


def test_w134_tp8_b64_interpret_smoke():
    """Run NaN-poisoned race-checked Interpret sanity on TP=8 B=64 2-layer K=2."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8").strip(),
    }
    proc = subprocess.run(
        [sys.executable, __file__, "--interpret-worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W134_INTERPRET_0ULP_RACE_FREE_PASS" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    if "--interpret-worker" in sys.argv:
        _run_interpret_worker()
    else:
        test_w134_tp8_b64_outer_b1_nobar_2s_guards_and_aot()
        test_w134_tp8_b64_interpret_smoke()
        print("PASS: test_muse_w9_kn_w134")
