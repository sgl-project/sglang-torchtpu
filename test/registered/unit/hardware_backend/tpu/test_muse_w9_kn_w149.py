# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, IMEM bounds, guards, and race-checked NaN Interpret tests for Wave-149."""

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


def _set_kn_env(tp: int, *, lhs_fp8: bool) -> None:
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE"] = "adaptive"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS"] = "1"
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


def test_w149_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, IMEM caps, and negative guards for Wave-149."""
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
        rm_ful: str | None = None,
        lhs_fp8: bool = True,
        compile_aot: bool = False,
    ):
        _set_kn_env(tp, lhs_fp8=lhs_fp8)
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
        rm_s = rm_swa or (
            ("tp16," if tp == 16 else "") + "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        )
        rm_f = rm_ful or rm_s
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
            if hasattr(fn, "keywords") and "hoist_2s_b2" in fn.keywords:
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
        return seen[0], im_kb

    # Positive contracts + IMEM bounds:
    # 1) TP=8 B=64 1K/2K (both rm_s and E2E "w8,c1024,batchfull,dyn4k") -> hoist_2s_b2=True + can_share_2s_y3
    # 2) TP=8 B=32 1K E2E ("w8,c1024,batchfull,dyn4k") -> hoist_2s_b2=True + can_share_2s_y3
    # 3) TP=16 B=128 1K (W4A8 & BF16) -> hoist_2s_b2=True
    rm_e2e_8 = "w8,c1024,batchfull,dyn4k"
    for tp_i, bw_i, ps_i, pf_i, rm_i, fp8_i, exp_h2s, exp_y3, do_aot, cap_kb in (
        (8, 64, 2, 2, None, False, True, True, True, 4400.0),
        (8, 64, 4, 4, None, False, True, True, False, 0.0),
        (8, 64, 2, 2, rm_e2e_8, False, True, True, True, 5000.0),
        (8, 32, 2, 2, rm_e2e_8, False, True, True, True, 5800.0),
        (16, 128, 2, 2, None, True, True, False, True, 4300.0),
        (16, 128, 2, 2, None, False, True, False, True, 4450.0),
        (16, 64, 2, 2, None, False, True, False, False, 0.0),   # Wave-155 enables TP=16 B=64 1K hoist_2s=True
        # Negative guards:
        (8, 32, 2, 2, None, False, False, False, False, 0.0),    # TP=8 B=32 1K non-e2e stays off
        (8, 128, 2, 2, None, True, False, False, False, 0.0),    # TP=8 B=128 1K stays off
    ):
        kw, im_kb = _run_case(
            tp_i, bw_i, ps_i, pf_i, rm_swa=rm_i, rm_ful=rm_i, lhs_fp8=fp8_i, compile_aot=do_aot,
        )
        if exp_h2s:
            assert kw["use_3scope"] is False, (tp_i, bw_i, pf_i)
        assert kw["hoist_2s_b2"] is exp_h2s, (tp_i, bw_i, pf_i, rm_i, kw["hoist_2s_b2"])
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (tp_i, bw_i, pf_i, rm_i, im_kb, cap_kb)
        if exp_h2s:
            y3_ok = (kw["world_size"] == 8) and mkkn._can_share_swabatch_y3_cfg(
                rpa_cfg_swa=kw["rpa_cfg_swa"],
                rpa_cfg_ful=kw["rpa_cfg_ful"],
                rpa_grp_vec_swa=kw["rpa_grp_vec_swa"],
                rpa_grp_vec_ful=kw["rpa_grp_vec_ful"],
                rpa_one_blk_swa=kw["rpa_one_blk_swa"],
                rpa_one_blk_ful=kw["rpa_one_blk_ful"],
                rpa_short_cfg_swa=kw["rpa_short_cfg_swa"],
                rpa_short_cfg_ful=kw["rpa_short_cfg_ful"],
                rpa_has_quest_swa=kw["rpa_has_quest_swa"],
                rpa_has_quest_ful=kw["rpa_has_quest_ful"],
                rpa_sliding_window_swa=kw["rpa_sliding_window_swa"],
                step_c_scope2_swa=kw["step_c_scope2_swa"],
                step_c_scope2_ful=kw["step_c_scope2_ful"],
                rpa_sm_scale_swa=kw["rpa_sm_scale_swa"],
                rpa_sm_scale_ful=kw["rpa_sm_scale_ful"],
                rpa_out_norm_eps_swa=kw["rpa_out_norm_eps_swa"],
                rpa_out_norm_eps_ful=kw["rpa_out_norm_eps_ful"],
                kv_swa_phys_rows=256 if tp_i == 8 else 128,
                kv_ful_phys_rows=256 if tp_i == 8 else 128,
                pg_ful_in_hbm=kw["pg_ful_in_hbm"],
                pg_swa_in_hbm=kw["pg_swa_in_hbm"],
                use_swa_compact=(kw["swa_compact_w_pg"] is not None),
                bkv_swa_sp=int(kw["step_c_scope2_swa"][2].shape[1]),
            )
            assert y3_ok is exp_y3, (tp_i, bw_i, pf_i, rm_i, y3_ok, exp_y3)

    print("W149_AOT_AND_CONTRACTS_OK")


def _run_interpret_worker() -> None:
    """NaN-poisoned race-checked Interpret 0-ULP parity for 2-scope TP=8 swabatch alt_source sharing."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

    rng = np.random.default_rng(1492026)
    ip_eager = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    b_p, pps_p, phys, n_qh, gate_c = 32, 4, 256, 16, 1024
    pool_p = b_p * pps_p + 16
    rm_s = "w8,c1024,batchfull,dyn4k"
    plan_swa = k2._build_rpad_scope_plan(
        world_size=8, rows=b_p, qkv_cols=1280, max_num_seqs=b_p,
        pages_per_seq=pps_p, phys_page_rows=phys, kv_dtype=jnp.float8_e4m3fn,
        sliding_window=2047, rpa_mode_str=rm_s, kv_pack_dense2=True, kv_pack_bd4=False,
        shared_group_size=0, has_shared_prefix=False, allow_large_b=False, replicated=False,
        short_full_cap=0, k_summary=None, k2_fused=False,
    )
    cfg = plan_swa["cfg"]
    assert cfg.loop_kind == "swabatch" and plan_swa["grp_vec"] and plan_swa["one_blk"]

    kvc_swa = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    kvc_ful = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    pg_swa = jnp.asarray(rng.permutation(pool_p)[: b_p * pps_p].astype(np.int32))
    pg_ful = jnp.asarray(rng.permutation(pool_p)[: b_p * pps_p].astype(np.int32))
    kvl = jnp.asarray(rng.integers(128, pps_p * 512 - 16, size=(b_p,), dtype=np.int32))
    dt = jnp.asarray([b_p, b_p, b_p], jnp.int32)
    cq = jnp.arange(b_p + 1, dtype=np.int32)
    ckv = jnp.arange(b_p + 1, dtype=np.int32) * (pps_p * 512)
    q = jnp.asarray(rng.standard_normal((b_p, n_qh, 128)) * 0.1, jnp.bfloat16)
    km = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(b_p, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    gt = jnp.asarray(rng.standard_normal((b_p, gate_c)) * 0.1, jnp.bfloat16)

    def _run_one(is_full_flag: bool, use_alt: bool):
        sc_sh = (
            plan_swa["scope2_shapes"][2],
            *plan_swa["scope2_shapes"][3:],
            pltpu.SMEM((2 + cfg.num_slots,), jnp.int32),
            pltpu.SemaphoreType.DMA((cfg.num_slots,)),
        )

        def _kern(
            kvl_r, pgs_r, pgf_r, cq_r, ckv_r, ds_r, df_r,
            q_r, km_r, g_r, kvs_r, kvf_r, o_out_r,
            bkv_v, state_v, o_v, init_sv_v, wc_s, bkv_sems,
        ):
            alt_src = (jnp.bool_(is_full_flag), kvf_r, pgf_r, df_r) if use_alt else None
            kv_ref = kvs_r if (use_alt or not is_full_flag) else kvf_r
            pg_ref = pgs_r if (use_alt or not is_full_flag) else pgf_r
            dist_ref = ds_r if (use_alt or not is_full_flag) else df_r
            sw_val = 2047 if (use_alt or not is_full_flag) else None
            pre_st = rpa_mod.prepare_and_start_rpad_dmas(
                kv_lens_ref=kvl_r, page_indices_ref=pg_ref, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=dist_ref, kv_cache_hbm_ref=kv_ref, bkv_vmem_ref=bkv_v,
                bkv_sems=bkv_sems, sliding_window=sw_val, cfg=cfg, one_block_per_seq=True,
                decode_query_size=1, kv_pack_dense2=True, interpret_mode=True, b_tokens=b_p,
                init_sv_vmem_ref=bkv_v, use_grp_vec=True, kv_pack_bd4=False,
                alt_source=alt_src, swabatch_thresh=None,
            )
            rpa_mod._run_rpad_vmem_core(
                kv_lens_ref=kvl_r, page_indices_ref=pg_ref, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=dist_ref, q_vmem_ref=q_r, kv_merged_vmem_ref=km_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=kv_ref, o_out_vmem_ref=o_out_r, updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_v, state_vmem_ref=state_v, o_vmem_ref=o_v, kv_write_vmem_ref=None,
                init_sv_vmem_ref=init_sv_v, written_cnt_smem_ref=wc_s, bkv_sems=bkv_sems,
                cache_write_sem=None, sm_scale=64.0 ** -0.5, k_scale=0.1, v_scale=0.1,
                decode_query_size=1, in_kernel_pack2=True, has_gate=True, out_norm_eps=1e-5,
                kv_pack_dense2=True, interpret_mode=True, skip_kv_write=True, kv_pack_bd4=False,
                sliding_window=sw_val, cfg=cfg, one_block_per_seq=True, prestarted_bkv_state=pre_st,
                use_grp_vec=True, alt_source=alt_src, swabatch_thresh=None,
            )

        return pl.pallas_call(
            _kern,
            out_shape=jax.ShapeDtypeStruct((b_p, 1024), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=7,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                grid=(1,),
                scratch_shapes=sc_sh,
            ),
            interpret=ip_eager,
        )(kvl, pg_swa, pg_ful, cq, ckv, dt, dt, q, km, gt, kvc_swa, kvc_ful)

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        for is_f in (False, True):
            r_ref = _run_one(is_f, False)
            r_alt = _run_one(is_f, True)
            va, vb = np.asarray(r_ref), np.asarray(r_alt)
            assert np.array_equal(va.view(np.uint16), vb.view(np.uint16)), is_f
            assert np.all(np.isfinite(vb.astype(np.float32))), is_f
    assert "race detected" not in buf.getvalue().lower(), buf.getvalue()
    print("W149_INTERPRET_0ULP_OK")


def test_w149_interpret_parity():
    """Run Interpret race/NaN 0-ULP parity in an isolated CPU subprocess."""
    r = subprocess.run([sys.executable, "-u", "-B", __file__, "--interpret"], check=False)
    assert r.returncode == 0, r.returncode


if __name__ == "__main__":
    if "--interpret" in sys.argv:
        _run_interpret_worker()
    else:
        test_w149_kn_contracts_and_aot()
        test_w149_interpret_parity()
        print("ALL_W149_TESTS_PASS")
