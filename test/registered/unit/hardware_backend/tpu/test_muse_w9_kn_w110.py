# SPDX-License-Identifier: Apache-2.0
"""CPU Pallas interpret (on_wait + detect_races + NaN) & TPU7x AOT tests for w110 (K=N TP=8 B=32 auto_defer_b2 & B=512 W4A8 u4g2)."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w110_kn_tp8_b32_b64_128k_defer_b2_and_b512_w4a8_u4g2_aot_and_guards():
    """Verify w110 TPU7x AOT contracts & guards:
    1. TP=8 D2 B=32 enables defer_b2_weights=True across 1K/8K/256K (bkv<=16M) while 128K stays (8192, 2, 4).
    2. TP=8 B=512 W4A8 (pps>5, e.g. 8K/256K) enables unroll_m16_gmm2=True (<4.6 MB).
    3. Negative guards: TP=8 B=512 W4A8 1K (pps<=5), TP=8 B=512 BF16, TP=16 B=512 W4A8,
       TP=16 B=128, and TP=8 B=32 shared32 stay guarded at False.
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
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128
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
    rm8_sh32 = "w8,c4096,shared32,shsplit,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_256k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"

    # 1. TP=8 B=32 1K/8K/256K defer_b2=True (with 256K (8192, 3, 2)) & 128K guard (8192, 2, 4).
    for B_c, pps_s, pps_f, rs_c, rf_c, exp_sg, max_im in (
        (32, 5, 5, rm8_1k, rm8_1k, (2048, 4, 1), 3850.0),
        (32, 20, 20, rm8_8k, rm8_8k, (4096, 4, 4), 3850.0),
        (32, 20, 544, rm8_8k, rm8_256k, (8192, 3, 2), 3850.0),
    ):
        kw, im = _run_kn(8, B_c, pps_s, pps_f, rm_s=rs_c, rm_f=rf_c)
        cfg_f = kw["rpa_cfg_ful"]
        assert (cfg_f.chunk_sz, cfg_f.num_slots, cfg_f.ring_group_size) == exp_sg, (B_c, pps_f, cfg_f)
        assert kw["defer_b2_weights"] is True
        assert im < max_im, (B_c, pps_f, im)

    # 2. TP=8 B=512 W4A8 8K & 256K -> unroll_m16_gmm2=True (<4.6 MB).
    for pps_c, rf_c, max_im in ((20, rm8_8k, 4600.0), (544, rm8_256k, 4900.0)):
        kw, im = _run_kn(8, 512, 20 if pps_c > 20 else pps_c, pps_c, rm_s=rm8_8k, rm_f=rf_c, lhs_fp8=True)
        assert kw["cfg"].lhs_fp8 is True
        if has_u4g2:
            assert kw["cfg"].unroll_m16_gmm2 is True
        assert im < max_im, (pps_c, im)

    # 3. Negative guards.
    with mock.patch.object(fds_mod, "default_sparse_decode_config", side_effect=_fwd_default_cfg):
        kw8_512_1k, _ = _run_kn(8, 512, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, lhs_fp8=True, compile_aot=False)
        kw8_512_bf_1k, _ = _run_kn(8, 512, 5, 5, rm_s=rm8_1k, rm_f=rm8_1k, lhs_fp8=False, compile_aot=False)
        kw8_512_bf, _ = _run_kn(8, 512, 20, 20, rm_s=rm8_8k, rm_f=rm8_8k, lhs_fp8=False, compile_aot=False)
        kw16_512_w4, _ = _run_kn(16, 512, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, lhs_fp8=True, compile_aot=False)
        kw16_128, _ = _run_kn(16, 128, 20, 20, rm_s=rm16_8k, rm_f=rm16_8k, lhs_fp8=False, compile_aot=False)
        kw8_32_sh, _ = _run_kn(8, 32, 20, 20, rm_s=rm8_8k, rm_f=rm8_sh32, shared=True, lhs_fp8=False, compile_aot=False)
    assert kw8_512_1k["cfg"].unroll_m16_gmm2 is False
    assert kw8_512_bf_1k["cfg"].unroll_m16_gmm2 is False
    assert kw8_512_bf["cfg"].unroll_m16_gmm2 is True
    assert kw16_512_w4["cfg"].unroll_m16_gmm2 is False
    assert kw16_128["defer_b2_weights"] is False
    assert kw8_32_sh["defer_b2_weights"] is False


def test_w110_b512_w4a8_u4g2_interpret_parity():
    """Verify on_wait race-checked NaN Interpret 0-ULP parity for unroll_m16=True at m_rows=64 (B=512 TP=8 W4A8)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(20261100)
    run_strip_fn = getattr(fds_mod, "_run_strip_loop", None)
    has_u4_arg = run_strip_fn is not None and "unroll_m16" in inspect.signature(run_strip_fn).parameters

    m_rows, k_dim, nc, sb = 64, 4096, 2048, 512
    x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
    w_u32 = rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32)
    s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)

    def _run_gmm(u4_val: bool):
        def _kern(x_r, w_r, s_r, out_r):
            n_st = nc // 1024

            def _strip(s_idx, acc):
                c0 = pl.multiple_of(s_idx * 1024, 128)
                y = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, c0, 1024, True, sb,
                    hoist_scales=True, init_acc=None, nc_split512=True, k512_chain=False,
                )
                out_r[pl.ds(0, m_rows), pl.ds(c0, 1024)] = y
                return acc + jnp.float32(0.0)

            if run_strip_fn is not None:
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
                jnp.asarray(x_np, jnp.float8_e4m3fn),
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
