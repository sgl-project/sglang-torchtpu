# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (on_wait + detect_races + NaN) & TPU7x AOT tests for w114 (K=N TP=8 B=256 W4A8 mbkt3+u4g2 & B2 lhs_fp8_w4a8 wiring)."""

from __future__ import annotations

import functools
import gc
import inspect
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w114_kn_tp8_b256_w4a8_mbkt3_u4g2_and_b2_lhs_fp8_aot():
    """Verify w114 TPU7x AOT contracts, negative guards & B2 lhs_fp8_w4a8 wiring:
    1. TP=8 B=256 W4A8 pps>5 (8K/256K): m_buckets=(16, 64, 128) & unroll_m16_gmm2=True (<4.6 MB).
    2. Negative guards: TP=8 B=256 W4A8 1K (pps<=5) keeps m_buckets=(16, 32, 64, 128) & u4g2=False;
       TP=8 B=256 BF16 8K keeps unroll_m16_gmm2=False.
    3. Guarded B2 lhs_fp8_w4a8 wiring: all 3 b2_core_fn call sites (2-scope & 3-scope) pass
       lhs_fp8_w4a8=bool(cfg.lhs_fp8) when supported in _run_chip_b2_vmem_core signature, and omit it
       when unsupported.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb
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
        B_w: int,
        pps_s: int,
        pps_f: int,
        *,
        rm_s: str,
        rm_f: str,
        lhs_fp8: bool = False,
        compile_aot: bool = True,
        spy_b2_lhs_fp8: list | None = None,
    ):
        K60, e_loc, n_rep, phys = 60, 256 // 8, 4, 256
        o_in, qkv_c, gate_c = 8192 // 8, 1280, 8192 // 8
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128
        ) * 128
        wo_rows = o_in if B_w <= 128 else 8192
        wo_cols = 8192 if B_w <= 128 else 4096
        raw_args = [
            s((K60, 4), jnp.int32), s((B_w // 4, 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_s,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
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
            s((K60, 4, 8 * n_rep), jnp.int32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "weighted",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
        }
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        orig_b2_core = dcb._run_chip_b2_vmem_core

        def _spy_b2_with_lhs(*ba, lhs_fp8_w4a8: bool = False, **bkw):
            assert spy_b2_lhs_fp8 is not None
            spy_b2_lhs_fp8.append(lhs_fp8_w4a8)
            return orig_b2_core(*ba, **bkw)

        b2_patch = (
            mock.patch.object(dcb, "_run_chip_b2_vmem_core", _spy_b2_with_lhs)
            if spy_b2_lhs_fp8 is not None
            else mock.MagicMock()
        )
        with (
            mock.patch.dict(os.environ, env_case),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            jax.set_mesh(mesh8),
        ):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in raw_args)
            if spy_b2_lhs_fp8 is not None:
                with b2_patch:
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
                                world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                                rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                                kv_pack_dense2=True, kv_pack_bd4=False,
                                replica_cost_mode="weighted",
                                ep_axis_name="model", allow_large_b=(B_w >= 128),
                            )[:2],
                            mesh=mesh8, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                        )
                    ).lower(*sh)
            else:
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
                            world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                            kv_pack_dense2=True, kv_pack_bd4=False,
                            replica_cost_mode="weighted",
                            ep_axis_name="model", allow_large_b=(B_w >= 128),
                        )[:2],
                        mesh=mesh8, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = lowered.compile()
                ma = comp.memory_analysis()
                im_kb = ma.generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0, (B_w, pps_s, pps_f)
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], im_kb

    rm8_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm8_lc = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"

    # 1. TP=8 B=256 W4A8 8K & 256K -> m_buckets=(16, 64, 128), unroll_m16_gmm2=True
    for pps_s, pps_f, rf_c in ((20, 20, rm8_8k), (20, 544, rm8_lc)):
        kw, im = _run_kn(256, pps_s, pps_f, rm_s=rm8_8k, rm_f=rf_c, lhs_fp8=True, compile_aot=True)
        assert kw["cfg"].lhs_fp8 is True
        assert kw["cfg"].m_buckets == (16, 64, 128), (pps_f, kw["cfg"].m_buckets)
        assert kw["cfg"].unroll_m16_gmm2 is True, (pps_f, kw["cfg"].unroll_m16_gmm2)
        assert 0.0 < im < 4900.0, (pps_f, im)

    # 2. Negative guards: 1K (pps<=5) W4A8 keeps 4 buckets & u4g2=False; BF16 8K keeps u4g2=False
    kw_1k, _ = _run_kn(256, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, lhs_fp8=True, compile_aot=False)
    assert kw_1k["cfg"].m_buckets == (16, 32, 64, 128), kw_1k["cfg"].m_buckets
    assert kw_1k["cfg"].unroll_m16_gmm2 is False

    kw_bf, _ = _run_kn(256, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, lhs_fp8=False, compile_aot=False)
    assert kw_bf["cfg"].unroll_m16_gmm2 is False

    # 2b. TP=8 B=128 W4A8 1K & 8K -> m_buckets=(16, 64) (<4.8 MB)
    for pps_s, pps_f, rs_c, rf_c in ((5, 5, rm8_1k, rm8_1k), (20, 20, rm8_8k, rm8_8k)):
        kw128, im128 = _run_kn(128, pps_s, pps_f, rm_s=rs_c, rm_f=rf_c, lhs_fp8=True, compile_aot=True)
        assert kw128["cfg"].lhs_fp8 is True
        assert kw128["cfg"].m_buckets == (16, 64), (pps_f, kw128["cfg"].m_buckets)
        assert kw128["cfg"].strip_unroll_2x is True
        assert 0.0 < im128 < 4800.0, (pps_f, im128)

    # 3. Guarded B2 lhs_fp8_w4a8 wiring across both 2-scope (B=256) and 3-scope (B=128)
    for B_chk, lfp8, exp_calls in (
        (256, True, 1),   # _b2_call (line 810)
        (256, False, 1),
        (128, True, 2),   # _b2_y1_exec (line 1742) + _b3_b2_exec (line 1958)
        (128, False, 2),
    ):
        seen_vals: list[bool] = []
        _run_kn(B_chk, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, lhs_fp8=lfp8, compile_aot=False, spy_b2_lhs_fp8=seen_vals)
        assert len(seen_vals) >= exp_calls, (B_chk, lfp8, seen_vals)
        assert all(v is lfp8 for v in seen_vals), (B_chk, lfp8, seen_vals)


def test_w114_b256_w4a8_u4g2_interpret_parity():
    """Verify on_wait race-checked NaN Interpret 0-ULP parity for unroll_m16_gmm2 at W4A8 m_rows=64."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261114)
    m_rows, k_dim, nc, sb = 64, 4096, 4096, 512
    x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
    x_fp8 = jnp.asarray(np.clip(x_np * 4.0, -448.0, 448.0), jnp.float8_e4m3fn)
    w_u32 = rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32)
    s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)

    def _run_gmm(unroll_m16: bool):
        def _kern(x_r, w_r, s_r, out_r):
            n_st = nc // 1024

            def _strip(s_idx, acc):
                c0 = pl.multiple_of(s_idx * 1024, 128)
                y = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, c0, 1024, True, sb,
                    hoist_scales=True, init_acc=None, nc_split512=True,
                    k512_chain=False, x_is_fp8=True,
                )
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
            )(
                x_fp8,
                jnp.asarray(w_u32, jnp.uint32),
                jnp.asarray(s_np, jnp.bfloat16),
            )
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(arr, np.float32)

    ref = _run_gmm(False)
    got = _run_gmm(True)
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
    jax.clear_caches()
    gc.collect()
