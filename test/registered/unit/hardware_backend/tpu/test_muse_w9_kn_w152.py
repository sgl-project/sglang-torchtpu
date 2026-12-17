# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, muse_spark B=32 lmh_tn=1024 routing, and TP=8 B=256 W4A8 u1g2 for Wave-152."""

from __future__ import annotations

import gc
import os
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w152_env(tp: int, *, lhs_fp8: bool = True) -> None:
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
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE", None)
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS", None)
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


def test_w152_b32_lmh_routing():
    """Verify _select_kn_fused_lm_head_tn uses tn=1024 on TP=8 B=32 non-shared 8 < pps_ful <= 32."""
    from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn

    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=0, is_shared_ful=False) is None
    for pps_v in (1, 2, 4):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False) == 256, pps_v
    for pps_v in (8, 40, 48, 64, 128, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False) == 512, pps_v
    for pps_v in (10, 12, 16, 24, 32):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False) == 1024, pps_v
    for pps_v in (2, 12, 16, 32, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=True) == 512, pps_v
    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=32, pps_ful=16, is_shared_ful=False) is None
    print("W152_B32_LMH_ROUTING_OK")


def test_w152_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, IMEM bounds, and guards for Wave-152."""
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
        lhs_fp8: bool = True,
        with_lmh: bool = False,
        lmh_tn: int = 1024,
        compile_aot: bool = True,
    ):
        _set_w152_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys = 256 if tp == 8 else 128
        rm_s = "w8,c1024,batchfull,dyn4k" if tp == 8 else ""
        rm_f = rm_s
        r_pair = b_w // (tp // 2)
        wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        vp = 25600 if tp == 8 else 12800
        lw = 25256 if tp == 8 else 12628
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_s,), jnp.int32), s((b_w * pps_f,), jnp.int32),
            s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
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
            s((hidden, vp), jnp.float8_e4m3fn), s((vp,), jnp.float32),
        ]
        seen, names = [], []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen.append(dict(fn.keywords))
                names.append(pkw.get("name", ""))
            return orig_pc(fn, *pa, **pkw)

        out_sp = (P(), P(), P()) if with_lmh else (P(), P())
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
                        lmh_w8k=(a[28] if with_lmh else None),
                        lmh_scale=(a[29] if with_lmh else None),
                        lmh_local_width=lw,
                        lmh_org_vocab_size=202048,
                        lmh_global_vocab_size=202048,
                        lmh_org_vocab_padded_count=lw,
                        lmh_logit_scale=0.5,
                        lmh_tn=lmh_tn,
                        lmh_prefetch=True,
                        lmh_compact_imem=True,
                        l0_attn_first=True,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=out_sp, check_vma=False,
                )
            ).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = low.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], names[0], im_kb

    # 1. TP=8 B=256 W4A8 1K/2K -> unroll_m16_gmm2=True; BF16 1K negative guard -> False
    for bw_i, ps_i, pf_i, fp8_i, exp_ug2, do_aot, cap_kb in (
        (256, 2, 2, True, True, True, 6500.0),
        (256, 4, 4, True, True, False, 0.0),
        (256, 2, 2, False, False, False, 0.0),
        (256, 32, 32, True, True, False, 0.0),
    ):
        kw, _, im_kb = _run_case(8, bw_i, ps_i, pf_i, lhs_fp8=fp8_i, with_lmh=False, compile_aot=do_aot)
        assert kw["cfg"].unroll_m16_gmm2 is exp_ug2, (bw_i, ps_i, fp8_i, kw["cfg"].unroll_m16_gmm2)
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (bw_i, ps_i, im_kb, cap_kb)

    # 2. TP=8 B=32 _fnlmh_ tn=1024 at 16K (pps=32) K=62 TPU7x AOT
    kw32, nm32, im32 = _run_case(8, 32, 32, 32, lhs_fp8=False, with_lmh=True, lmh_tn=1024, compile_aot=True)
    assert kw32["use_3scope"] is False and kw32["fuse_lm_head_argmax"] is True and kw32["lmh_tn"] == 1024
    assert "_fnlmh_" in nm32, nm32
    assert 0.0 < im32 <= 6700.0, im32

    print("W152_AOT_AND_CONTRACTS_OK")


if __name__ == "__main__":
    test_w152_b32_lmh_routing()
    test_w152_kn_contracts_and_aot()
    print("ALL_W152_TESTS_PASS")
