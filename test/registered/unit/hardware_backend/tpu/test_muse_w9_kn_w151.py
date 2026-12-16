# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, IMEM bounds, guards, and spec_home_slot_stack (K, 1) regression for Wave-151."""

from __future__ import annotations

import gc
import os
import unittest

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np

from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as k2
from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn
from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _E_TOTAL, _H, _I, _N1


def _set_kn_e2e_env(tp: int, *, lhs_fp8: bool) -> None:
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


def test_w151_kn_contracts_and_aot():
    """Verify TP=16 B=64 spec_prime_parts=2 + spec_home_slot_stack (K, 1) fix & AOT."""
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
        shared_ful: bool = False,
        spec_shape: tuple[int, ...] | None = None,
        spec_prime_env: bool = False,
        lhs_fp8: bool = False,
        compile_aot: bool = False,
    ):
        _set_kn_e2e_env(tp, lhs_fp8=lhs_fp8)
        if spec_prime_env:
            os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME"] = "2"
            os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST"] = "1"
        else:
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME", None)
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_SPEC_PRIME_FAST", None)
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
        rm_s = "w8,c1024,batchfull,dyn4k" if tp == 8 else ""
        rm_f = (
            "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
            if shared_ful else rm_s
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
            _s((6 if shared_ful else 3,), jnp.int32),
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
        if spec_shape is not None:
            raw_args.append(_s(spec_shape, jnp.int32))
        sh = [jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=jax.sharding.NamedSharding(mesh, P())) for s in raw_args]
        seen = []
        seen_spec_shapes = []
        orig_pc = pl.pallas_call

        def _cap_pc(fn, **kw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen.append(dict(fn.keywords))

            def _wrap(*call_args):
                for ca in call_args:
                    if hasattr(ca, "shape") and ca.shape in ((k_moe,), (k_moe, 1)):
                        seen_spec_shapes.append(tuple(ca.shape))
                return pc_obj(*call_args)

            pc_obj = orig_pc(fn, **kw)
            return _wrap if spec_shape is not None else pc_obj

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
                            spec_home_slot_stack=(a[28] if spec_shape is not None else None),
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
        finally:
            pl.pallas_call = orig_pc
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb, seen_spec_shapes

    # 1. Regression: SPEC_PRIME=2 + STEP_C_KN=1 with (K, 1) and (K,) spec_home_slot_stack
    #    must keep scalar arg shape (K, 1) so spec_slot_stack.at[post_li] is 1D (1,), not 0D ().
    for tp_i, bw_i, sp_sh in (
        (8, 64, (62, 1)),
        (8, 64, (62,)),
        (16, 64, (62, 1)),
        (16, 64, (62,)),
    ):
        kw, im_kb, s_shapes = _run_case(
            tp_i, bw_i, 2, 2, spec_shape=sp_sh, spec_prime_env=True, compile_aot=True
        )
        assert (62, 1) in s_shapes, (tp_i, bw_i, sp_sh, s_shapes)
        assert (62,) not in s_shapes, (tp_i, bw_i, sp_sh, s_shapes)
        assert 0.0 < im_kb <= 5100.0, (tp_i, bw_i, sp_sh, im_kb)
        assert kw["cfg"].spec_prime_parts == 2

    # 2. TP=16 B=64 non-shared 1K..64K -> spec_prime_parts=2, spec_skip_replicated=False (+7.0KB IMEM);
    #    Negative guards: TP=8 B=64, TP=16 B=64 SH64/128K, TP=16 B=128 BF16 keep spec_prime_parts=0.
    for tp_i, bw_i, ps_i, pf_i, sh_f, fp8_i, exp_sp, do_aot, cap_kb in (
        (16, 64, 2, 2, False, False, 2, True, 4800.0),
        (16, 64, 32, 32, False, False, 2, True, 4800.0),
        (16, 64, 128, 128, False, False, 2, False, 0.0),
        (8, 64, 2, 2, False, False, 0, False, 0.0),
        (16, 64, 34, 544, True, False, 0, False, 0.0),
        (16, 128, 2, 2, False, False, 0, False, 0.0),
    ):
        kw, im_kb, _ = _run_case(
            tp_i, bw_i, ps_i, pf_i, shared_ful=sh_f, lhs_fp8=fp8_i, compile_aot=do_aot
        )
        cfg = kw["cfg"]
        assert cfg.spec_prime_parts == exp_sp, (tp_i, bw_i, ps_i, pf_i, sh_f, cfg)
        if exp_sp == 2:
            assert cfg.spec_skip_replicated is False
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (tp_i, bw_i, ps_i, im_kb, cap_kb)

    print("W151_AOT_AND_CONTRACTS_OK")


if __name__ == "__main__":
    test_w151_kn_contracts_and_aot()
    print("ALL_W151_TESTS_PASS")
