# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (eager + detect_races + NaN) & TPU7x AOT tests for dec-moe-w74."""

from __future__ import annotations

import gc
import io
import os
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np


def test_w74_ov_bm_ag_bm64_and_xk_pair_384_interpret_parity():
    """Verify w74 D2D2 overlap strip contracts, ag_xyz bm=64, r96 post_epi, and rows=384 xk_pair."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

    # 1. _select_b2_qkv_d2d2_overlap strip contracts across r_pair in {16, 32, 48, 96}.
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

    assert _sel(16, 128, jnp.bfloat16) == (512, 64, 512)
    assert _sel(16, 256, jnp.bfloat16) == (512, 128, 512)
    assert _sel(16, 256, jnp.float8_e4m3fn, pre=False) == (512, 128, 512)
    assert _sel(8, 128, jnp.bfloat16, pre=False) == (1024, 128, 512)
    assert _sel(8, 128, jnp.float8_e4m3fn, pre=True) == (1024, 128, 512)
    assert _sel(8, 128, jnp.float8_e4m3fn, pre=False) == (1024, 128, 512)
    assert _sel(16, 384, jnp.bfloat16) == (512, 96, 512)
    assert _sel(8, 384, jnp.bfloat16) == (1024, 192, 512)

    if len(jax.devices("cpu")) < 16:
        return

    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
    )
    rng = np.random.default_rng(20260074)

    # 2. _tp16_parallel_xyz_ag bm=48/64 parity at r_pair=48 (2D bf16 & 3D int32 packed FP8).
    tp16 = 16
    mesh16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    rp48, rows384, h2k = 48, 384, 2048
    half2k = h2k // 2
    assert w8._pick_strip(rp48, 64) == 48
    x_2d = jnp.asarray(rng.standard_normal((tp16 * rows384, h2k)) * 0.2, jnp.bfloat16)
    x_3d = jnp.asarray(rng.integers(-(2**30), 2**30, (tp16 * rows384, 8, 128), dtype=np.int32))

    def _run_xyz_ag(x_in, *, is_3d: bool, compact_v: bool, force_bm32: bool):
        vmem = pltpu.VMEM
        sem = pltpu.SemaphoreType.DMA

        def _kern(in_r, out_r, ici_s, ici_r, d2_s, d2_r):
            me = jax.lax.axis_index("model").astype(jnp.int32)
            chip = me >> jnp.int32(1)
            side = me & jnp.int32(1)
            chip_r0 = pl.multiple_of(chip * rp48, 8 if is_3d else 16)
            if is_3d:
                ht = out_r.shape[1] // 2
                side_t0 = pl.multiple_of(side * ht, 4)
                out_r[pl.ds(chip_r0, rp48), pl.ds(side_t0, ht), :] = in_r[
                    pl.ds(chip_r0, rp48), pl.ds(side_t0, ht), :
                ]
            else:
                side_c0 = pl.multiple_of(side * half2k, 128)
                out_r[pl.ds(chip_r0, rp48), pl.ds(side_c0, half2k)] = in_r[
                    pl.ds(chip_r0, rp48), pl.ds(side_c0, half2k)
                ]
            w8._tp16_parallel_xyz_ag(
                None,
                out_r,
                ici_s,
                ici_r,
                d2_s,
                d2_r,
                me=me,
                mate=me ^ jnp.int32(1),
                side=side,
                other_side=jnp.int32(1) - side,
                chip=chip,
                r_pair=rp48,
                half_h=half2k,
                side_c0=pl.multiple_of(side * half2k, 128),
                during_ici_fn=None,
                during_d2d2_fn=None,
                copy_local_from_pair=False,
                compact_imem=compact_v,
            )

        b_sp = pl.BlockSpec(memory_space=vmem)
        orig_pick = w8._pick_strip
        ctx = (
            mock.patch.object(w8, "_pick_strip", side_effect=lambda tot, cap=64: orig_pick(tot, 32))
            if force_bm32
            else nullcontext()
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
                in_specs=P("model", *(None,) * (x_in.ndim - 1)),
                out_specs=P("model", *(None,) * (x_in.ndim - 1)),
                check_vma=False,
            )(x_in)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(out)

    for cmp_v in (False, True):
        got_2d = _run_xyz_ag(x_2d, is_3d=False, compact_v=cmp_v, force_bm32=False)
        ref_2d = _run_xyz_ag(x_2d, is_3d=False, compact_v=cmp_v, force_bm32=True)
        assert np.array_equal(got_2d.view(np.uint16), ref_2d.view(np.uint16))

        got_3d = _run_xyz_ag(x_3d, is_3d=True, compact_v=cmp_v, force_bm32=False)
        ref_3d = _run_xyz_ag(x_3d, is_3d=True, compact_v=cmp_v, force_bm32=True)
        assert np.array_equal(got_3d.view(np.uint32), ref_3d.view(np.uint32))

    # 3. End-to-end Bridge 2b eager race-checked parity at rows=384 across TP=16 (r_pair=48) & TP=8 (r_pair=96).
    for ws_v in (16, 8):
        mesh_v = mesh16 if ws_v == 16 else Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
        rp_v = 384 // (ws_v // 2)
        qkv_c, gate_c = (128, 128) if ws_v == 8 else (256, 256)
        post_c = h2k // ws_v
        b2_args = (
            jnp.asarray(rng.standard_normal((ws_v * rp_v, h2k)) * 0.2, jnp.float32),
            jnp.asarray(rng.standard_normal((384, 256)) * 0.2, jnp.bfloat16),
            jnp.asarray(rng.standard_normal((256, post_c * ws_v)) * 0.1, jnp.float8_e4m3fn),
            jnp.ones((post_c * ws_v,), jnp.float32),
            jnp.ones((h2k,), jnp.float32),
            jnp.ones((h2k,), jnp.float32),
            jnp.ones((h2k,), jnp.float32),
            jnp.ones((h2k,), jnp.float32),
            jnp.asarray(rng.standard_normal((h2k, qkv_c * ws_v)) * 0.1, jnp.float8_e4m3fn),
            jnp.ones((qkv_c * ws_v,), jnp.float32),
            jnp.asarray(rng.standard_normal((h2k, gate_c * ws_v)) * 0.1, jnp.float8_e4m3fn),
            jnp.ones((gate_c * ws_v,), jnp.float32),
            None,
        )
        in_sp = (
            P("model", None), P(), P(None, "model"), P("model"),
            P(), P(), P(), P(), P(None, "model"), P("model"), P(None, "model"), P("model"), None,
        )
        out_sp = (P("model", None), P(None, "model"), P(None, "model"))
        modes = ((False, None, False), (True, 1.0 / 32.0, True))
        if ws_v == 8:
            modes = (*modes, (False, 1.0 / 32.0, False))
        with jax.set_mesh(mesh_v):
            for packed_v, sc_v, cmp_v in modes:
                buf = io.StringIO()
                with redirect_stdout(buf), redirect_stderr(buf):
                    o_b2 = jax.shard_map(
                        lambda *a, _ws=ws_v, _pk=packed_v, _sc=sc_v, _cm=cmp_v: w8.moe_to_attn_chip_sharded_bridge_jax(
                            *a, world_size=_ws, sharded_moe_in=False, fuse_qkv_epi=False,
                            next_in_fp8_act_scale=_sc, next_in_packed_i32=_pk,
                            compact_imem=_cm, interpret=ip_eager,
                        ),
                        mesh=mesh_v, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                    )(*b2_args)
                assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
                assert all(bool(jnp.all(jnp.isfinite(x))) for x in o_b2[:3])
    jax.clear_caches()
    gc.collect()


def test_w74_kn_tp16_b128_b256_b384_and_tp8_b384_aot_contracts():
    """Verify TPU7x K=60 AOT compilation and IMEM bounds across w74 TP=16 & TP=8 shapes."""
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

    def _compile_kn(tp_k: int, B_k: int, pps_k: int, rm_k: str):
        mesh = mesh8 if tp_k == 8 else mesh16
        r_pair_k = B_k // (tp_k // 2)
        K, o_in_k, qkv_c_k, gate_c_k, e_loc_k, n_rep_k = (
            60, 8192 // tp_k, (1280 if tp_k == 8 else 640), 8192 // tp_k, 256 // tp_k, 4
        )
        phys_k = 256 if tp_k == 8 else 128
        wo_rows = o_in_k if B_k < 128 else 8192
        wo_cols = 8192 if B_k < 128 else 4096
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
    rm16_256k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"
    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm8_256k = "w8,noadapt,hoistkv,g4k,foldcol,c8192,batch2,batch4,swanoz,noquest"

    im16_128_1k = _compile_kn(16, 128, 5, rm16_1k)
    im16_256_8k = _compile_kn(16, 256, 20, rm16_8k)
    im16_384_256k = _compile_kn(16, 384, 544, rm16_256k)
    im8_128_8k = _compile_kn(8, 128, 20, rm8_8k)
    im8_384_256k = _compile_kn(8, 384, 544, rm8_256k)

    assert im16_128_1k < 4600.0, im16_128_1k
    assert im16_256_8k < 4400.0, im16_256_8k
    assert im16_384_256k < 4400.0, im16_384_256k
    assert im8_128_8k < 4950.0, im8_128_8k
    assert im8_384_256k < 4100.0, im8_384_256k
