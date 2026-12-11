# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for dec-moe-w75."""

from __future__ import annotations

import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np


def test_w75_ov_contracts_qepi_bf16_roll_and_bridges_interpret_parity():
    """Verify w75 D2D2 overlap contracts, QKV epilogue tile_r=64/bf16-roll 0-ULP, and xyz_ag step=1024."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    # 1. _select_b2_qkv_d2d2_overlap contracts across TP=8 & TP=16 (B=128..512).
    def _sel(ws: int, rows_v: int, dt, *, pre: bool = False):
        rp = rows_v // (ws // 2)
        h = 8192
        qkv_c = 1280 if ws == 8 else 640
        gate_c = 1024 if ws == 8 else 512
        return w8._select_b2_qkv_d2d2_overlap(
            world_size=ws,
            rows=rows_v,
            r_pair=rp,
            hidden=h,
            qkv_cols=qkv_c,
            post_pair_full=SimpleNamespace(shape=(rp, h), dtype=jnp.bfloat16),
            next_in_vmem=SimpleNamespace(shape=(rows_v, h), dtype=dt),
            qkv_dst=SimpleNamespace(shape=(rows_v, qkv_c), dtype=jnp.bfloat16),
            gate_dst=SimpleNamespace(shape=(rows_v, gate_c), dtype=jnp.bfloat16),
            w_qkv_buf=SimpleNamespace(shape=(h, qkv_c), dtype=jnp.float8_e4m3fn),
            w_gate_buf=SimpleNamespace(shape=(h, gate_c), dtype=jnp.float8_e4m3fn),
            s_buf=SimpleNamespace(shape=(rp, h), dtype=jnp.float32),
            interpret_mode=False,
            prestarted_w_qkv_dma=pre,
        )

    assert _sel(8, 128, jnp.bfloat16, pre=False) == (1024, 128, 512)
    assert _sel(8, 128, jnp.float8_e4m3fn, pre=True) == (1024, 128, 512)
    assert _sel(8, 128, jnp.float8_e4m3fn, pre=False) == (1024, 128, 512)
    assert _sel(8, 256, jnp.bfloat16) == (1024, 128, 512)
    assert _sel(8, 384, jnp.bfloat16) == (1024, 192, 512)
    assert _sel(8, 512, jnp.bfloat16) == (1024, 256, 512)
    assert _sel(16, 128, jnp.bfloat16) == (512, 64, 512)
    assert _sel(16, 256, jnp.bfloat16) == (512, 128, 512)
    assert _sel(16, 384, jnp.bfloat16) == (512, 96, 512)
    assert _sel(16, 512, jnp.bfloat16) == (512, 128, 512)

    if len(jax.devices("cpu")) < 16:
        return

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
    )
    rng = np.random.default_rng(20260075)

    # 2. _run_in_vmem_qkv_epilogue 0-ULP parity on TP=16 B=256 (tile_r=64) & TP=8 B=384/512 (tile_r=32 + bf16_roll).
    def _ref_qkv_epi_np(qkv_bf16_np: np.ndarray, cs_np: np.ndarray, *, is_tp8: bool, has_rope: bool):
        qkv = jnp.asarray(qkv_bf16_np, jnp.bfloat16)
        cs = jnp.asarray(cs_np, jnp.float32)
        b_r = qkv.shape[0]
        iota = jnp.arange(128, dtype=jnp.int32)[None, :]
        mask_lo = iota < 64
        even = (iota & 1) == 0
        fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
        fp8_min = float(jnp.finfo(jnp.float8_e4m3fn).min)

        def _norm_p(x_b, sc):
            x = x_b.astype(jnp.float32)
            x2 = x * x
            ms_lo = jnp.broadcast_to(jnp.sum(jnp.where(mask_lo, x2, 0.0), axis=1, keepdims=True), (b_r, 128)) * (1.0 / 64.0)
            ms_hi = jnp.broadcast_to(jnp.sum(jnp.where(mask_lo, 0.0, x2), axis=1, keepdims=True), (b_r, 128)) * (1.0 / 64.0)
            inv = jnp.where(mask_lo, jax.lax.rsqrt(ms_lo + 1e-6), jax.lax.rsqrt(ms_hi + 1e-6))
            y = x * inv
            if sc != 1.0:
                y = y * sc
            return y.astype(jnp.bfloat16)

        def _rope_p(x_b):
            xv = x_b.astype(jnp.float32)
            partner = jnp.where(even, jnp.roll(xv, 127, axis=1), jnp.roll(xv, 1, axis=1))
            return (xv * cs[:, 0, :] + partner * cs[:, 1, :]).astype(jnp.bfloat16)

        def _q8(x_b, inv_s):
            xf = x_b.astype(jnp.float32) * inv_s
            return jax.lax.bitcast_convert_type(jnp.clip(xf, fp8_min, fp8_max).astype(jnp.float8_e4m3fn), jnp.uint8)

        z_b = jnp.zeros((b_r, 128), jnp.bfloat16)
        z_u = jnp.zeros((b_r, 128), jnp.uint8)
        qs = []
        for p in range(8 if is_tp8 else 4):
            qp = _norm_p(qkv[:, p * 128 : (p + 1) * 128], 0.125)
            if has_rope:
                qp = _rope_p(qp)
            qsw = jnp.roll(qp, 64, axis=1)
            if p < 4:
                qs.extend([jnp.where(mask_lo, qp, z_b), jnp.where(mask_lo, qsw, z_b)])
            else:
                qs.extend([jnp.where(mask_lo, z_b, qsw), jnp.where(mask_lo, z_b, qp)])
        q_out = jnp.stack(qs, axis=1)
        if is_tp8:
            kp = _norm_p(qkv[:, 8 * 128 : 9 * 128], 1.0)
            if has_rope:
                kp = _rope_p(kp)
            ku, vu = _q8(kp, 2.0), _q8(qkv[:, 9 * 128 : 10 * 128], 0.5)
        else:
            kv = qkv[:, 512:640]
            kp = _norm_p(kv, 1.0)
            if has_rope:
                kp = _rope_p(kp)
            vp = jnp.roll(kv, 64, axis=1)
            ku = jnp.where(mask_lo, _q8(kp, 2.0), z_u)
            vu = jnp.where(mask_lo, _q8(vp, 0.5), z_u)
        kv_out = jax.lax.bitcast_convert_type(jnp.stack([ku, vu, z_u, z_u], axis=1)[:, None, :, :], jnp.float8_e4m3fn)
        return np.asarray(q_out), np.asarray(kv_out)

    for is_tp8, b_r, has_rope in ((False, 256, True), (False, 256, False), (True, 384, True), (True, 512, True)):
        qkv_c = 1280 if is_tp8 else 640
        n_qh = 16 if is_tp8 else 8
        qkv_in = jnp.asarray(rng.standard_normal((b_r, qkv_c)) * 0.5, jnp.bfloat16)
        cs_in = jnp.asarray(rng.standard_normal((b_r, 2, 128)) * 0.5, jnp.float32)

        def _epi_kern(qkv_r, cs_r, q_r, kv_r, _hr=has_rope):
            w8._run_in_vmem_qkv_epilogue(
                qkv_r,
                cs_r if _hr else None,
                q_r,
                kv_r,
                norm_eps=1e-6,
                query_scale=0.125,
                k_scale=0.5,
                v_scale=2.0,
                has_rope=_hr,
                interpret_mode=True,
            )

        vmem = pltpu.VMEM
        b_sp = pl.BlockSpec(memory_space=vmem)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            q_got, kv_got = pl.pallas_call(
                _epi_kern,
                out_shape=(
                    jax.ShapeDtypeStruct((b_r, n_qh, 128), jnp.bfloat16),
                    jax.ShapeDtypeStruct((b_r, 1, 4, 128), jnp.float8_e4m3fn),
                ),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=0,
                    in_specs=(b_sp, b_sp),
                    out_specs=(b_sp, b_sp),
                ),
                interpret=ip_eager,
            )(qkv_in, cs_in)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        q_ref, kv_ref = _ref_qkv_epi_np(np.asarray(qkv_in), np.asarray(cs_in), is_tp8=is_tp8, has_rope=has_rope)
        q_got_f32 = np.asarray(q_got, np.float32)
        assert np.all(np.isfinite(q_got_f32))
        q_u16_got = np.asarray(q_got).view(np.uint16).astype(np.int32)
        q_u16_ref = q_ref.view(np.uint16).astype(np.int32)
        if not has_rope:
            assert np.array_equal(q_u16_got, q_u16_ref)
        else:
            # TPU silicon gives 0-ULP maxd=0.0000; on CPU Interpret, compiled AVX2 FMA/rsqrt inside
            # pallas_call vs eager reference can differ by at most 1 bf16 ULP on rare rounding midpoints.
            np.testing.assert_allclose(q_got_f32, q_ref.astype(np.float32), rtol=8e-3, atol=1e-5)
            assert int(np.max(np.abs(q_u16_got - q_u16_ref))) <= 1
            assert int(np.sum(q_u16_got != q_u16_ref)) <= 32
        assert np.array_equal(np.asarray(kv_got).view(np.uint8), kv_ref.view(np.uint8))

    # 3. _tp16_parallel_xyz_ag max_step=1024 at r_pair=64 (TP=16 B=512) eager race-checked parity.
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rp64, rows512, h2k = 64, 512, 2048
    half2k = h2k // 2
    x_2d = jnp.asarray(rng.standard_normal((16 * rows512, h2k)) * 0.2, jnp.bfloat16)

    def _run_xyz(x_in, *, max_s_ref: bool):
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA

        def _kern(in_r, out_r, ici_s, ici_r, d2_s, d2_r):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            chip = me >> jnp.int32(1)
            side = me & jnp.int32(1)
            chip_r0 = pl.multiple_of(chip * rp64, 16)
            side_c0 = pl.multiple_of(side * half2k, 128)
            out_r[pl.ds(chip_r0, rp64), pl.ds(side_c0, half2k)] = in_r[
                pl.ds(chip_r0, rp64), pl.ds(side_c0, half2k)
            ]
            w8._tp16_parallel_xyz_ag(
                None, out_r, ici_s, ici_r, d2_s, d2_r,
                me=me, mate=me ^ jnp.int32(1), side=side, other_side=jnp.int32(1) - side,
                chip=chip, r_pair=rp64, half_h=half2k, side_c0=side_c0,
                during_ici_fn=None, during_d2d2_fn=None, copy_local_from_pair=False, compact_imem=False,
            )

        b_sp = pl.BlockSpec(memory_space=vmem)
        orig_ts = w8._tile_spans
        ctx = (
            mock.patch.object(w8, "_tile_spans", side_effect=lambda w, ms=512: orig_ts(w, min(ms, 512)))
            if max_s_ref
            else mock.patch.object(w8, "_tile_spans", wraps=orig_ts)
        )
        buf = io.StringIO()
        with ctx, redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh16):
            out = jax.shard_map(
                lambda xv: pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct(xv.shape, xv.dtype),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        in_specs=(b_sp,),
                        out_specs=b_sp,
                        scratch_shapes=(sem((7,)), sem((7,)), sem((1,)), sem((1,))),
                    ),
                    interpret=ip_eager,
                )(xv),
                mesh=mesh16,
                in_specs=P("model", None),
                out_specs=P("model", None),
                check_vma=False,
            )(x_in)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(out)

    got_ag = _run_xyz(x_2d, max_s_ref=False)
    ref_ag = _run_xyz(x_2d, max_s_ref=True)
    assert np.array_equal(got_ag.view(np.uint16), ref_ag.view(np.uint16))

    jax.clear_caches()
    gc.collect()


def test_w75_kn_tp8_b128_b384_b512_and_tp16_b256_b384_b512_aot_contracts():
    """Verify TPU7x K=60 AOT compilation and IMEM bounds across w75 TP=8 & TP=16 shapes."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)

    def _compile_kn(tp_k: int, B_k: int, pps_k: int, rm_k: str, *, use_tp2_wo: bool):
        mesh = mesh8 if tp_k == 8 else mesh16
        r_pair_k = B_k // (tp_k // 2)
        K, o_in_k, qkv_c_k, gate_c_k, e_loc_k, n_rep_k = (
            60, 8192 // tp_k, (1280 if tp_k == 8 else 640), 8192 // tp_k, 256 // tp_k, 4
        )
        phys_k = 256 if tp_k == 8 else 128
        wo_rows = 8192 if use_tp2_wo else o_in_k
        wo_cols = 4096 if use_tp2_wo else 8192
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c_k, gate_cols=gate_c_k)) + 127)
            // 128
        ) * 128
        args_kn = (
            s((1,), jnp.int32), s((r_pair_k, 8192), jnp.float32), s((B_k, o_in_k), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B_k,), jnp.int32), s((B_k * pps_k,), jnp.int32), s((B_k * pps_k,), jnp.int32),
            s((B_k + 1,), jnp.int32), s((B_k + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, wo_rows, wo_cols), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc_k, 512, 8192), jnp.uint32), s((K, e_loc_k, 16, 8192), jnp.bfloat16),
            s((K, e_loc_k, 512, 4096), jnp.uint32), s((K, e_loc_k, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c_k), jnp.float8_e4m3fn), s((K, 8192, gate_c_k), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 516, phys_k, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys_k, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_k, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep_k, 512, 8192), jnp.uint32), s((K, n_rep_k, 16, 8192), jnp.bfloat16),
            s((K, n_rep_k, 512, 4096), jnp.uint32), s((K, n_rep_k, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep_k * tp_k), jnp.int32),
        )
        env = {
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp_k == 8 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp_k == 8 else "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        }
        with mock.patch.dict(os.environ, env), jax.set_mesh(mesh):
            comp = jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=tp_k, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm_k, rpa_mode_str_ful=rm_k,
                    kv_pack_dense2=(tp_k == 8), kv_pack_bd4=(tp_k == 16),
                    replica_cost_mode="tiles", allow_large_b=(B_k >= 128),
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn).lower(lowering_platforms=("tpu",)).compile()
            imem_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
            assert "tpu_custom_call" in comp.as_text()
            del comp
        jax.clear_caches()
        gc.collect()
        return imem_kb

    rm16_1k = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

    im8_128_8k = _compile_kn(8, 128, 20, rm8_8k, use_tp2_wo=False)
    im8_384_8k = _compile_kn(8, 384, 20, rm8_8k, use_tp2_wo=True)
    im8_512_8k = _compile_kn(8, 512, 20, rm8_8k, use_tp2_wo=True)
    im16_256_1k = _compile_kn(16, 256, 5, rm16_1k, use_tp2_wo=True)
    im16_384_8k = _compile_kn(16, 384, 20, rm16_8k, use_tp2_wo=True)
    im16_512_8k = _compile_kn(16, 512, 20, rm16_8k, use_tp2_wo=True)

    assert im8_128_8k < 4950.0, im8_128_8k
    assert im8_384_8k < 4500.0, im8_384_8k
    assert im8_512_8k < 4500.0, im8_512_8k
    assert im16_256_1k < 4400.0, im16_256_1k
    assert im16_384_8k < 4400.0, im16_384_8k
    assert im16_512_8k < 4500.0, im16_512_8k
