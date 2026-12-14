"""Unit tests for w138 (B=512 shared128/256 _use_d2_shfp8_kvsplit & _use_bd4_shfp8_sh128_2x32 0-ULP unlocks)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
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


def _set_w138_env(tp: int) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "tiles" if tp == 16 else "weighted"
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


def test_w138_b512_shared_aot():
    """Verify w138 K=60 TPU7x AOT compilation for TP=8 B=512 SH128/SH256 & TP=16 B=512 SH128."""
    from jax.experimental import topologies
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
    k_layers, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = 60, 256, 4096, 4096, 8192, 512, 4, 8192

    def _run_aot(tp: int, b_w: int, sh_grp: int, pps_s: int, pps_f: int):
        _set_w138_env(tp)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys_rows = 256 if tp == 8 else 128
        pfx = "tp16," if tp == 16 else ""
        rm_s = f"{pfx}w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
        rm_f = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
        r_pair = b_w // (tp // 2)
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
        kv_shape = (k_layers, max(pps_f + 8, 64), phys_rows, 1, 4, 128)
        raw_specs = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
            jax.ShapeDtypeStruct((b_w, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((k_layers, 4), jnp.int32),
            jax.ShapeDtypeStruct((b_w,), jnp.int32),
            jax.ShapeDtypeStruct((b_w * pps_s,), jnp.int32),
            jax.ShapeDtypeStruct((b_w * pps_f,), jnp.int32),
            jax.ShapeDtypeStruct((b_w + 1,), jnp.int32),
            jax.ShapeDtypeStruct((b_w + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((3 + b_w // sh_grp,), jnp.int32),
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
        comp = (
            jax.jit(
                jax.shard_map(
                    lambda *a, _tp=tp, _rms=rm_s, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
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
                        rpa_mode_str_swa=_rms,
                        rpa_sm_scale_ful=float(64 ** -0.5),
                        rpa_mode_str_ful=_rmf,
                        kv_pack_dense2=(_tp == 8),
                        kv_pack_bd4=(_tp == 16),
                        replica_cost_mode=("tiles" if _tp == 16 else "weighted"),
                        ep_axis_name="model",
                        allow_large_b=True,
                    )[:2],
                    mesh=mesh,
                    in_specs=(P(),) * len(raw_specs),
                    out_specs=(P(), P()),
                    check_vma=False,
                )
            )
            .trace(*raw_specs)
            .lower(lowering_platforms=("tpu",))
            .compile()
        )
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        del comp
        jax.clear_caches()
        gc.collect()
        return im_kb

    im8_128 = _run_aot(8, 512, 128, 68, 544)
    im8_256 = _run_aot(8, 512, 256, 68, 544)
    im16_128 = _run_aot(16, 512, 128, 68, 544)
    assert 0.0 < im8_128 <= 6600.0, im8_128
    assert 0.0 < im8_256 <= 6600.0, im8_256
    assert 0.0 < im16_128 <= 6500.0, im16_128
    print(f"W138_AOT_OK tp8_sh128={im8_128:.1f}KB tp8_sh256={im8_256:.1f}KB tp16_sh128={im16_128:.1f}KB")


def _run_interpret_worker() -> None:
    """NaN-poisoned race-checked Interpret 0-ULP parity for B=512 _use_d2_shfp8_kvsplit & _use_bd4_shfp8_sh128_2x32."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    os.environ["JAX_PLATFORMS"] = "cpu"
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026138)
    orig_src = open(rpa_mod.__file__, "r").read()

    def _check_case(tp: int, sh_grp: int, rm: str):
        is_bd4 = tp == 16
        B_p = 512
        pps_p = 18 if is_bd4 else 10
        sh_pg = 16 if is_bd4 else 8
        phys = 128 if is_bd4 else 256
        n_qh = 4 if is_bd4 else 8
        gate_c = 512 if is_bd4 else 1024
        pool_p = B_p * 4 + 32

        kvc_u8 = rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)
        pg_mat = np.zeros((B_p, pps_p), dtype=np.int32)
        sh_ids = np.arange(sh_pg, dtype=np.int32)
        pg_mat[:, :sh_pg] = sh_ids[None, :]
        pg_mat[:, sh_pg:] = sh_pg + (np.arange(B_p * (pps_p - sh_pg), dtype=np.int32).reshape(B_p, pps_p - sh_pg) % (pool_p - sh_pg))
        kvl_np = rng.integers(sh_pg * 512 + 1, pps_p * 512 - 1, size=(B_p,), dtype=np.int32)
        dt = jnp.asarray([B_p, B_p, B_p], jnp.int32)
        sh_pages_arg = jnp.full((B_p // sh_grp,), sh_pg, jnp.int32)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        q = jnp.asarray(rng.standard_normal((1, B_p, n_qh, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(B_p, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((B_p, gate_c)) * 0.1, jnp.bfloat16)
        cq = jnp.arange(B_p + 1, dtype=np.int32)
        ckv = jnp.arange(B_p + 1, dtype=np.int32) * (pps_p * 512)

        def _invoke(use_384_guard: bool):
            if use_384_guard:
                ns = {
                    "__name__": rpa_mod.__name__,
                    "__file__": rpa_mod.__file__,
                    "__package__": rpa_mod.__package__,
                }
                exec(compile(orig_src.replace("(max_num_tokens <= 512)", "(max_num_tokens <= 384)"), rpa_mod.__file__, "exec"), ns)
                fn = ns["run_decode_fast_rpa"]
            else:
                fn = rpa_mod.run_decode_fast_rpa
            return fn(
                q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)),
                jnp.asarray(cq), jnp.asarray(ckv), dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=rm, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4,
                shared_pages=sh_pages_arg, interpret=ip,
            )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            ref_o, ref_k = _invoke(True)
            new_o, new_k = _invoke(False)
        assert "RACE DETECTED" not in buf.getvalue().upper(), buf.getvalue()
        np.testing.assert_array_equal(np.asarray(ref_k).view(np.uint8), np.asarray(new_k).view(np.uint8))
        assert np.all(np.isfinite(np.asarray(new_o, np.float32)))
        np.testing.assert_array_equal(np.asarray(ref_o).view(np.uint16), np.asarray(new_o).view(np.uint16))

    _check_case(8, 128, "w8,c8192,shsub2k,shared128,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest")
    _check_case(8, 256, "w8,c8192,shsub2k,shared256,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest")
    _check_case(16, 128, "tp16,w8,c8192,shsub4k,shared128,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest")
    print("W138_INTERPRET_0ULP_RACE_FREE_PASS")


def test_w138_interpret_0ulp_smoke():
    """Run NaN-poisoned race-checked Interpret 0-ULP parity for w138 B=512 shared128/256 kernels."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    proc = subprocess.run(
        [sys.executable, __file__, "--interpret-worker"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W138_INTERPRET_0ULP_RACE_FREE_PASS" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    if "--interpret-worker" in sys.argv:
        _run_interpret_worker()
    else:
        test_w138_b512_shared_aot()
        test_w138_interpret_0ulp_smoke()
        print("PASS: test_muse_w9_kn_w138")
