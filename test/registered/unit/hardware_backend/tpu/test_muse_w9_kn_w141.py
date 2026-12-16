# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, IMEM caps, and race-checked NaN Interpret tests for Wave-141 (B=64/128 hoist_2s_b2 & TP=16 B=64 defer_b2_weights)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import gc
import io
import os
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w141_env(tp: int, *, lhs_fp8: bool = True) -> None:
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


def test_w141_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, IMEM bounds, and guards for Wave-141."""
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
        lhs_fp8: bool = True,
        compile_aot: bool = True,
    ):
        _set_w141_env(tp, lhs_fp8=lhs_fp8)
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
        seen = []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "hoist_2s_b2" in fn.keywords:
                seen.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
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
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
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
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    # (tp, b, pps_s, pps_f, sh_grp, shfp8, lhs_fp8, exp_hoist2s, exp_deferb2, aot, cap_kb)
    cases = [
        # Pillar 1: TP=16 B=64 hoist_2s_b2=True (pps_ful>5) & defer_b2_weights=True across all non-Quest B=64
        (16, 64, 18, 18, 0, True, True, True, True, True, 4150.0),
        (16, 64, 68, 68, 0, True, True, True, True, True, 4350.0),
        (16, 64, 68, 544, 0, True, False, True, True, True, 4350.0),
        (16, 64, 34, 544, 64, True, True, True, True, True, 4850.0),
        (16, 64, 34, 544, 64, False, False, True, True, True, 4450.0),
        (16, 64, 34, 544, 128, True, True, True, True, True, 4350.0),
        # TP=16 guards: B=64 1K (pps<=5) keeps hoist_2s=False & defer_b2=True; Wave-149 enables B=128 1K hoist_2s=True
        (16, 64, 4, 4, 0, True, True, False, True, False, 0.0),
        (16, 128, 4, 4, 0, True, True, True, False, False, 0.0),
        # Pillar 2: TP=8 B=64/128 shared hoist_2s_b2=True
        (8, 64, 34, 544, 64, True, True, True, True, True, 6450.0),
        (8, 64, 34, 544, 64, True, False, True, True, False, 0.0),
        (8, 64, 34, 544, 128, True, True, True, True, True, 6450.0),
        (8, 128, 34, 544, 64, True, True, True, True, True, 6450.0),
        (8, 128, 34, 544, 64, False, True, True, True, False, 0.0),
        (8, 128, 34, 544, 128, True, True, True, True, True, 6250.0),
        # TP=8 guards: B=64 BF64 bf & B=128 SH128 bf stay hoist_2s=False; Wave-149 enables B=64 1K hoist_2s=True
        (8, 64, 34, 544, 64, False, False, False, True, False, 0.0),
        (8, 128, 34, 544, 128, True, False, False, True, False, 0.0),
        (8, 64, 4, 4, 0, True, True, True, True, False, 0.0),
    ]
    for tp_i, b_i, ps_i, pf_i, sg_i, shfp8_i, fp8_i, exp_h2s, exp_db2, do_aot, cap_kb in cases:
        kw, im_kb = _run_case(
            tp_i, b_i, ps_i, pf_i,
            sh_grp=sg_i, shfp8=shfp8_i, lhs_fp8=fp8_i, compile_aot=do_aot,
        )
        assert kw["use_3scope"] is False, (tp_i, b_i, pf_i, sg_i)
        assert kw["hoist_2s_b2"] is exp_h2s, (tp_i, b_i, pf_i, sg_i, shfp8_i, fp8_i, kw["hoist_2s_b2"])
        assert kw["defer_b2_weights"] is exp_db2, (tp_i, b_i, pf_i, sg_i, shfp8_i, fp8_i, kw["defer_b2_weights"])
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (tp_i, b_i, pf_i, sg_i, im_kb, cap_kb)
    print("W141_AOT_AND_CONTRACTS_OK")


def test_w141_rpad_interpret_race_and_0ulp():
    """Verify race-checked NaN Interpret 0-ULP parity on BD4/D2 shared and non-shared RPAd paths."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    rng = np.random.default_rng(1412026)
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    for is_bd4, sh_grp, rm in (
        (True, 0, "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"),
        (True, 64, "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"),
        (False, 64, "w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"),
    ):
        b_p = max(16, sh_grp) if sh_grp > 0 else 32
        phys = 128 if is_bd4 else 256
        n_qh = 4 if is_bd4 else 8
        gate_c = 512 if is_bd4 else 1024
        pps_p = 36 if sh_grp > 0 else 18
        sh_pg = 28 if sh_grp > 0 else 0
        pool_p = b_p * pps_p + 16
        if sh_grp > 0:
            pg_mat = np.zeros((b_p, pps_p), dtype=np.int32)
            sh_ids = np.arange(sh_pg, dtype=np.int32)
            for i in range(b_p):
                pg_mat[i, :sh_pg] = sh_ids
                pg_mat[i, sh_pg:] = sh_pg + i * (pps_p - sh_pg) + np.arange(pps_p - sh_pg, dtype=np.int32)
            kvl_np = rng.integers(sh_pg * 512 + 1, pps_p * 512 - 16, size=(b_p,), dtype=np.int32)
            dt = jnp.asarray([b_p, b_p, b_p] + [sh_pg] * (b_p // sh_grp), jnp.int32)
            sh_pages_arg = jnp.asarray(np.full((b_p // sh_grp,), sh_pg, dtype=np.int32))
            n_pages = pool_p
        else:
            pg_mat = rng.permutation(pool_p)[: b_p * pps_p].astype(np.int32).reshape(b_p, pps_p)
            kvl_np = rng.integers(4096, pps_p * 512 - 16, size=(b_p,), dtype=np.int32)
            dt = jnp.asarray([b_p, b_p, b_p], jnp.int32)
            sh_pages_arg = None
            n_pages = pool_p
        kvc = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(n_pages, phys, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        q = jnp.asarray(rng.standard_normal((1, b_p, n_qh, 2, 128)) * 0.1, jnp.bfloat16)
        km = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(b_p, 1, 4, 128), dtype=np.uint8)),
            jnp.float8_e4m3fn,
        )
        gt = jnp.asarray(rng.standard_normal((b_p, gate_c)) * 0.1, jnp.bfloat16)
        cq = jnp.arange(b_p + 1, dtype=np.int32)
        ckv = jnp.arange(b_p + 1, dtype=np.int32) * (pps_p * 512)

        def _invoke():
            return rpa_mod.run_decode_fast_rpa(
                q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                mode_str=rm, decode_query_size=1, fused_out_pack=2,
                prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                kv_pack_dense2=(not is_bd4), kv_pack_bd4=is_bd4,
                shared_pages=sh_pages_arg, interpret=ip_eager,
            )

        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            o0, k0 = _invoke()
            o1, k1 = _invoke()
        assert "RACE DETECTED" not in buf.getvalue(), buf.getvalue()
        np.testing.assert_array_equal(np.asarray(o0).view(np.uint16), np.asarray(o1).view(np.uint16))
        np.testing.assert_array_equal(np.asarray(k0).view(np.uint8), np.asarray(k1).view(np.uint8))
    jax.clear_caches()
    gc.collect()
    print("W141_INTERPRET_0ULP_OK")


if __name__ == "__main__":
    test_w141_kn_contracts_and_aot()
    test_w141_rpad_interpret_race_and_0ulp()
    print("ALL_W141_TESTS_PASS")
