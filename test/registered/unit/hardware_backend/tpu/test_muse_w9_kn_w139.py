"""Unit tests for w139 (TP=16 l0_bypass_swa_gears on 4K & 2-scope)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import gc
import io
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w139_env(tp: int, *, lhs_fp8: bool = True) -> None:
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


def test_w139_l0_bypass_contracts_and_aot():
    """Verify K=63 TPU7x AOT contracts & guards for w139 l0_bypass_swa_gears."""
    from jax.experimental import topologies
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

    def _run_aot(tp: int, b_w: int, pps_f: int, *, lhs_fp8: bool = True, l0_attn_first: bool = True):
        _set_w139_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys = 256 if tp == 8 else 128
        pfx = "tp16," if tp == 16 else ""
        rm = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        r_pair = b_w // (tp // 2)
        wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_f,), jnp.int32), s((b_w * pps_f,), jnp.int32),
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
            s((b_w, o_in), jnp.bfloat16),
        ]
        seen = []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "l0_bypass_swa_gears" in fn.keywords:
                seen.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            comp = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[1], None if l0_attn_first else a[28],
                        a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                        a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21],
                        cos_sin_step=a[22], rep_w1_stack=a[23], rep_s1_stack=a[24],
                        rep_w2_stack=a[25], rep_s2_stack=a[26], replica_meta_stack=a[27],
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                        kv_pack_dense2=(tp == 8), kv_pack_bd4=(tp == 16),
                        replica_cost_mode=("tiles" if tp == 16 else "weighted"),
                        ep_axis_name="model", allow_large_b=(b_w >= 128),
                        final_norm_only_last=True, final_eps=1e-6, final_scale_input=True,
                        l0_attn_first=l0_attn_first,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                )
            ).lower(*sh).compile()
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    # TP=16 4K (pps=8) 3-scope, 2-scope B=64, 1K B=128 enable bypass; l0_attn_first=False & TP=8 stay False
    for tp_i, b_i, pps_i, fp8_i, l0_i, exp_byp, cap_kb in (
        (16, 128, 8, True, True, True, 4450.0),
        (16, 256, 8, True, True, True, 5000.0),
        (16, 64, 18, False, True, True, 4400.0),
        (16, 128, 4, True, True, True, 4100.0),
        (16, 256, 8, True, False, False, 5350.0),
        (8, 384, 8, True, True, False, 6200.0),
    ):
        kw, im_kb = _run_aot(tp_i, b_i, pps_i, lhs_fp8=fp8_i, l0_attn_first=l0_i)
        assert kw["l0_bypass_swa_gears"] is exp_byp, (tp_i, b_i, pps_i, l0_i, kw["l0_bypass_swa_gears"])
        assert 0.0 < im_kb <= cap_kb, (tp_i, b_i, pps_i, im_kb, cap_kb)
    print("W139_AOT_AND_CONTRACTS_OK")


def _run_interpret_worker() -> None:
    """NaN-poisoned race-checked Interpret 0-ULP parity for swabatch_thresh=(1<<30,)."""
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    os.environ["JAX_PLATFORMS"] = "cpu"
    _set_w139_env(16, lhs_fp8=False)
    ip = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(1392026)

    # 1. Verify _should_l0_bypass_swa contracts
    dummy_cfg = SimpleNamespace(loop_kind="swabatch", max_ring_pages=5)
    assert mkkn._should_l0_bypass_swa(
        skip_post_ff=True, l0_bypass_swa_gears=True, is_full=False,
        rpa_cfg=dummy_cfg, rpa_short_cfg=None, interpret_mode=False,
    ) is True
    assert mkkn._should_l0_bypass_swa(
        skip_post_ff=False, l0_bypass_swa_gears=True, is_full=False,
        rpa_cfg=dummy_cfg, rpa_short_cfg=None, interpret_mode=False,
    ) is False
    assert mkkn._should_l0_bypass_swa(
        skip_post_ff=True, l0_bypass_swa_gears=True, is_full=True,
        rpa_cfg=dummy_cfg, rpa_short_cfg=None, interpret_mode=False,
    ) is False
    assert mkkn._should_l0_bypass_swa(
        skip_post_ff=True, l0_bypass_swa_gears=True, is_full=False,
        rpa_cfg=SimpleNamespace(loop_kind="swabatch", max_ring_pages=3),
        rpa_short_cfg=None, interpret_mode=False,
    ) is False

    # 2. NaN-poisoned race-checked TP=16 BD4 0-ULP parity for swabatch_thresh=(1<<30,) vs default
    B_s, pps_s = 64, 18
    rm = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    plan = mkk2._build_rpad_scope_plan(
        world_size=16, rows=B_s, qkv_cols=640, max_num_seqs=B_s, pages_per_seq=pps_s,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=2047,
        rpa_mode_str=rm, kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=False, replicated=False,
    )
    cfg_s = plan["cfg"]
    s2 = plan["scope2_shapes"]
    one_blk_s = bool(plan["one_blk"])
    grp_vec_s = bool(plan["grp_vec"])
    kvc = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(76, 128, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    kvm = jax.lax.bitcast_convert_type(
        jnp.asarray(rng.integers(0x30, 0x3D, size=(B_s, 1, 4, 128), dtype=np.uint8)),
        jnp.float8_e4m3fn,
    )
    q = jnp.asarray(rng.standard_normal((B_s, 16, 128)) * 0.1, jnp.bfloat16)
    gt = jnp.asarray(rng.standard_normal((B_s, 512)) * 0.1, jnp.bfloat16)
    kvl = jnp.full((B_s,), (pps_s - 1) * 512 + 128, jnp.int32)
    pg = jnp.asarray(np.arange(B_s * pps_s, dtype=np.int32) % 36)
    cq = jnp.arange(B_s + 1, dtype=jnp.int32)
    ckv = jnp.arange(B_s + 1, dtype=jnp.int32) * (pps_s * 512)
    dt = jnp.asarray([B_s, B_s, B_s], jnp.int32)

    def _run_swa(thresh):
        def _k(kvl_r, pg_r, cq_r, ckv_r, d_r, q_r, kvh, g_r, kvm_r, o_r, bkv, st, ov, isv, wc, bsem):
            pre = rpa.prepare_and_start_rpad_dmas(
                kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=d_r, kv_cache_hbm_ref=kvh, bkv_vmem_ref=bkv, bkv_sems=bsem,
                sliding_window=2047, cfg=cfg_s, one_block_per_seq=one_blk_s, decode_query_size=1,
                kv_pack_dense2=False, interpret_mode=True, b_tokens=B_s,
                init_sv_vmem_ref=isv, use_grp_vec=grp_vec_s, kv_pack_bd4=True,
                swabatch_thresh=thresh,
            )
            rpa._run_rpad_vmem_core(
                kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=d_r, q_vmem_ref=q_r, kv_merged_vmem_ref=kvm_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=kvh, o_out_vmem_ref=o_r, updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv, state_vmem_ref=st, o_vmem_ref=ov, kv_write_vmem_ref=None,
                init_sv_vmem_ref=isv, written_cnt_smem_ref=wc, bkv_sems=bsem, cache_write_sem=None,
                sm_scale=64.0 ** -0.5, sliding_window=2047, k_scale=0.1, v_scale=0.1,
                decode_query_size=1, in_kernel_pack2=True, has_gate=True, out_norm_eps=1e-5,
                kv_pack_dense2=False, interpret_mode=True, skip_kv_write=True, kv_pack_bd4=True,
                cfg=cfg_s, one_block_per_seq=one_blk_s, prestarted_bkv_state=pre, use_grp_vec=grp_vec_s,
                swabatch_thresh=thresh,
            )

        sm = pl.BlockSpec(memory_space=pltpu.SMEM)
        vm = pl.BlockSpec(memory_space=pltpu.VMEM)
        hm = pl.BlockSpec(memory_space=pltpu.HBM)
        return pl.pallas_call(
            _k,
            out_shape=jax.ShapeDtypeStruct((B_s, 512), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, in_specs=[sm, sm, sm, sm, sm, vm, hm, vm, vm],
                out_specs=vm, grid=(1,),
                scratch_shapes=(*s2[2:], pltpu.SMEM((16,), jnp.int32), pltpu.SemaphoreType.DMA((cfg_s.num_slots,))),
            ),
            interpret=ip,
        )(kvl, pg, cq, ckv, dt, q, kvc, gt, kvm)

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        o0 = _run_swa((1024, 1536, 2048, 3072))
        o1 = _run_swa((1 << 30,))
    assert "race detected" not in buf.getvalue().lower(), buf.getvalue()
    assert np.all(np.isfinite(np.asarray(o1, np.float32)))
    np.testing.assert_array_equal(np.asarray(o0).view(np.uint16), np.asarray(o1).view(np.uint16))
    print("W139_INTERPRET_0ULP_RACE_FREE_PASS")


def test_w139_interpret_0ulp_smoke():
    """Run NaN-poisoned race-checked Interpret 0-ULP parity for w139."""
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=16").strip(),
    }
    proc = subprocess.run(
        [sys.executable, __file__, "--interpret-worker"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W139_INTERPRET_0ULP_RACE_FREE_PASS" in proc.stdout, proc.stdout + proc.stderr


if __name__ == "__main__":
    if "--interpret-worker" in sys.argv:
        _run_interpret_worker()
    else:
        test_w139_l0_bypass_contracts_and_aot()
        test_w139_interpret_0ulp_smoke()
