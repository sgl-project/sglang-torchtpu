# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, IMEM bounds, guards, and race-checked NaN Interpret tests for Wave-150."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import gc
import io
import subprocess
import sys
import unittest

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np
import torch

from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as k2
from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _H, _I, _N1


def _set_kn_e2e_env(tp: int, *, lhs_fp8: bool) -> None:
    import os

    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8"] = "1" if lhs_fp8 else "0"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE"] = "statx"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = "128"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M"] = "32"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = "1"
    # Intentionally omit DECODE_STRIP_MODE and DECODE_FAST_GS (matching E2E server defaults).
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE", None)
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS", None)
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS"] = "1"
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


def test_w150_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, IMEM caps, and negative guards for Wave-150."""
    from jax.experimental import topologies

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    def _s(shape, dt):
        return jax.ShapeDtypeStruct(shape, dt)

    def _run_case(
        tp: int,
        b_w: int,
        pps_s: int,
        pps_f: int,
        *,
        rm_swa: str | None = None,
        lhs_fp8: bool = False,
        compile_aot: bool = False,
    ):
        _set_kn_e2e_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        k_moe = 62
        e_loc = _E_TOTAL // tp
        o_in = _H * 2 // tp
        r_pair = b_w // (tp // 2)
        hidden = _H * 2
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        wpc_cols = _H if tp == 8 else (_H // 2)
        vcols = ((sum(w for _, _, w in k2.step_c_vecs_f32_layout(pre_cols=wpc_cols, post_cols=_H, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        rm_s = rm_swa if rm_swa is not None else (
            "w8,c1024,batchfull,dyn4k" if tp == 8 else ""
        )
        kv_phys = 256 if tp == 8 else 128
        raw_args = [
            _s((k_moe, 4), jnp.int32),
            _s((r_pair, hidden), jnp.float32),
            _s((b_w,), jnp.int32),
            _s((b_w * pps_s,), jnp.int32),
            _s((b_w * pps_f,), jnp.int32),
            _s((b_w + 1,), jnp.int32),
            _s((b_w + 1,), jnp.int32),
            _s((3,), jnp.int32),
            _s((3,), jnp.int32),
            _s((k_moe, o_in, hidden), jnp.float8_e4m3fn),
            _s((k_moe, hidden, wpc_cols), jnp.float8_e4m3fn),
            _s((k_moe, hidden, _E_TOTAL), jnp.bfloat16),
            _s((k_moe, e_loc, _H, _N1), jnp.float4_e2m1fn),
            _s((k_moe, e_loc, _H // 512, _N1), jnp.bfloat16),
            _s((k_moe, e_loc, _I, _H), jnp.float4_e2m1fn),
            _s((k_moe, e_loc, _I // 512, _H), jnp.bfloat16),
            _s((k_moe, _H, _H), jnp.float8_e4m3fn),
            _s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn),
            _s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
            _s((k_moe + 1, 2, vcols), jnp.float32),
            _s((46, 76, kv_phys, 1, 4, 128), jnp.float8_e4m3fn),
            _s((16, 560, kv_phys, 1, 4, 128), jnp.float8_e4m3fn),
            _s((b_w, 2, 128), jnp.float32),
            _s((k_moe, 4, _H, _N1), jnp.float4_e2m1fn),
            _s((k_moe, 4, _H // 512, _N1), jnp.bfloat16),
            _s((k_moe, 4, _I, _H), jnp.float4_e2m1fn),
            _s((k_moe, 4, _I // 512, _H), jnp.bfloat16),
            _s((k_moe, 8, 128), jnp.int32),
        ]
        sh = [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=jax.sharding.NamedSharding(mesh, P())) for s in raw_args]
        seen = []
        orig_pc = pl.pallas_call

        def _cap_pc(fn, **kw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen.append(dict(fn.keywords))
            return orig_pc(fn, **kw)

        pl.pallas_call = _cap_pc
        try:
            with jax.set_mesh(mesh):
                low = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1], None,
                            a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                            a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21],
                            cos_sin_step=a[22], rep_w1_stack=a[23], rep_s1_stack=a[24],
                            rep_w2_stack=a[25], rep_s2_stack=a[26], replica_meta_stack=a[27],
                            world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_s,
                            kv_pack_dense2=(tp == 8), kv_pack_bd4=(tp == 16),
                            replica_cost_mode=("tiles" if tp == 16 else "weighted"),
                            ep_axis_name="model", allow_large_b=(b_w >= 128),
                            final_norm_only_last=True, final_eps=1e-6, final_scale_input=True,
                            l0_attn_first=True,
                        ),
                        mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(*sh)
                im_kb = None
                if compile_aot:
                    comp = low.compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
        finally:
            pl.pallas_call = orig_pc
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    # Positive contracts + IMEM bounds:
    # - TP=8 B=32/64 -> fast_gs=True, k256_strip_mode="adaptive", k256_dual_mode="dual"
    # - TP=16 B=64   -> fast_gs=True, k256_strip_mode="adaptive", k256_dual_mode="hybrid"
    for tp_i, bw_i, ps_i, pf_i, exp_fgs, exp_strip, exp_dual, do_aot, cap_kb in (
        (8, 64, 2, 2, True, "adaptive", "dual", True, 5000.0),
        (8, 32, 2, 2, True, "adaptive", "dual", True, 5800.0),
        (16, 64, 2, 2, True, "adaptive", "hybrid", True, 4800.0),
        (16, 64, 32, 32, True, "adaptive", "hybrid", False, 0.0),
        # Negative guard: B=128 keeps k256_dual_mode="hybrid"
        (8, 128, 2, 2, True, "adaptive", "hybrid", False, 0.0),
        (16, 128, 2, 2, True, "adaptive", "hybrid", False, 0.0),
    ):
        kw, im_kb = _run_case(tp_i, bw_i, ps_i, pf_i, lhs_fp8=(bw_i >= 128), compile_aot=do_aot)
        cfg = kw["cfg"]
        assert cfg.fast_gs is exp_fgs, (tp_i, bw_i, cfg)
        assert cfg.k256_strip_mode == exp_strip, (tp_i, bw_i, cfg)
        assert cfg.k256_dual_mode == exp_dual, (tp_i, bw_i, cfg)
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (tp_i, bw_i, ps_i, im_kb, cap_kb)

    print("W150_AOT_AND_CONTRACTS_OK")


def _run_interpret_worker() -> None:
    """Verify race-checked NaN Interpret 0-ULP parity between _fp4_dual_gmm_chunked and 2x _fp4_gmm_chunked at m=32."""
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

    ip_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(1502026)
    m_rows, k_dim, nc, sb = 32, 2048, 512, 512
    x_bf = jnp.asarray(rng.normal(0.0, 0.25, size=(m_rows, k_dim)).astype(np.float32), jnp.bfloat16)
    w_u32 = jnp.asarray(rng.integers(0, 0x33333333, size=(k_dim // 8, 2 * nc), dtype=np.uint32))
    s_bf = jnp.asarray(rng.uniform(0.02, 0.08, size=(k_dim // sb, 2 * nc)), jnp.bfloat16)

    def _run_one(use_dual: bool):
        def _kern(x_r, w_r, s_r, out_r):
            if use_dual:
                g, u = fds_mod._fp4_dual_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, 0, nc, nc, True, sb,
                    nc_split512=True, k512_chain=True, x_is_fp8=False,
                )
            else:
                g = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, 0, nc, True, sb,
                    nc_split512=True, k512_chain=True, x_is_fp8=False,
                )
                u = fds_mod._fp4_gmm_chunked(
                    x_r, w_r, s_r, m_rows, k_dim, nc, nc, True, sb,
                    nc_split512=True, k512_chain=True, x_is_fp8=False,
                )
            h_f32 = jax.nn.silu(g).astype(jnp.bfloat16).astype(jnp.float32) * u
            out_r[...] = h_f32.astype(jnp.bfloat16)

        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            arr = pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.bfloat16),
                in_specs=(v_sp, v_sp, v_sp),
                out_specs=v_sp,
                interpret=ip_wait,
            )(x_bf, w_u32, s_bf)
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        return np.asarray(arr)

    ref_out = _run_one(False)
    dual_out = _run_one(True)
    np.testing.assert_array_equal(dual_out.view(np.uint16), ref_out.view(np.uint16))
    assert np.all(np.isfinite(dual_out.astype(np.float32)))
    print("W150_INTERPRET_0ULP_OK")


def test_w150_interpret_parity():
    """Run Interpret race/NaN 0-ULP parity in an isolated CPU subprocess."""
    r = subprocess.run([sys.executable, "-u", "-B", __file__, "--interpret"], check=False)
    assert r.returncode == 0, r.returncode


if __name__ == "__main__":
    if "--interpret" in sys.argv:
        _run_interpret_worker()
    else:
        test_w150_kn_contracts_and_aot()
        test_w150_interpret_parity()
        print("ALL_W150_TESTS_PASS")
