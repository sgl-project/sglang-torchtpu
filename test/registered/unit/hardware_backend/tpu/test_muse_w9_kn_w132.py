# SPDX-License-Identifier: Apache-2.0
"""Unit tests + TPU7x K=62 AOT + Interpret race/0-ULP parity for w132 (100% STRICT 0-ULP):
  1. TP=8 B=128 non-shared 8 < pps <= 24 (6K/8K/12K W4A8 & BF16): force_3scope=True + unroll_strips=True
     (beats w131 2-scope fused #19 lm_head by -435..-542us at K=62; muse_spark drops non-shared B=128 8<pps<=24).
  2. TP=8 B=128 unroll_strips=True across all ctx (W4A8 & BF16) + spec_prime_parts=2 with
     spec_skip_replicated=False on TP=8 B=128 W4A8 non-shared pps < 200 (0-ULP across all replica maps).
  3. TP=8 B=512 pps <= 5 (1K W4A8 & BF16): unroll_m16_gmm2=True (-614..-650us at K=62).
  4. TP=16 B=128 W4A8 non-shared 8 < pps < 60 (6K..16K): nc1024_small_m=False (-74..-144us, -215KB IMEM).
"""

from __future__ import annotations

import dataclasses
import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w132_kn_routing_and_k62_tpu7x_aot_and_guards():
    """Verify all 4 w132 pillars, strict negative guards, muse_spark alignment, and K=62 TPU7x AOT IMEM."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    # 1. muse_spark _select_kn_fused_lm_head_tn alignment with w132/w142/w153 routing
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=544, is_shared_ful=True) == 1024
    for p_3s in (1, 2):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=p_3s, is_shared_ful=False) is None
    for p_1k in (3, 4, 5, 6, 8):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=p_1k, is_shared_ful=False) == 1024
    for p_2s in (9, 12, 18, 24, 32, 128, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=p_2s, is_shared_ful=False) == 512
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=18, is_shared_ful=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=128, is_shared_ful=False) == 1024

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
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
        "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
        "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
        "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
        "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
        "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
    }

    def _run_case(
        tp: int,
        B_w: int,
        pps_f: int,
        *,
        K_tot: int = 62,
        lhs_fp8: bool = True,
        shared_ful: bool = False,
        with_spec_slot_arg: bool = False,
        compile_aot: bool = False,
    ):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        rm_swa = (
            ("tp16," if bd4 else "")
            + (
                "w8,c2048,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if shared_ful
                else "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
            )
        )
        rm_ful = (
            ("tp16," if bd4 else "")
            + (
                f"w8,c4096,shared{128 if bd4 else 64},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"
                if shared_ful
                else "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
            )
        )
        e_loc, n_rep, phys = 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        r_pair = B_w // (tp // 2)
        wo_shape = (K_tot, 8192, 4096) if (B_w >= 256 and r_pair >= 16) else (K_tot, o_in, 8192)
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        k_qkv = K_tot - 1
        dist_f_len = (3 + max(1, B_w // (128 if bd4 else 64))) if shared_ful else 3
        raw_args = [
            s((k_qkv, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_f,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((K_tot, 8192, 2048), jnp.float8_e4m3fn),
            s((K_tot, 8192, 256), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 8192), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 4096), jnp.bfloat16),
            s((K_tot, 4096, 4096), jnp.float8_e4m3fn), s((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
            s((K_tot, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((K_tot, 4), jnp.float32),
            s((K_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 8192), jnp.bfloat16),
            s((K_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 4096), jnp.bfloat16),
            s((K_tot, 4, tp * n_rep), jnp.int32),
            s((K_tot,), jnp.int32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
        }
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
            return orig_pc(fn, *pa, **pkw)

        im_kb = 0.0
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
                        replica_meta_stack=a[29],
                        spec_home_slot_stack=(a[30] if with_spec_slot_arg else None),
                        k_summary_full=None,
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_swa, rpa_mode_str_ful=rm_ful,
                        kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                        replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=(B_w >= 128),
                        final_norm_only_last=True, final_eps=1e-5, final_scale_input=False,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                )
            ).lower(*sh)
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], im_kb

    # Pillar 1 + Pillar 2 (updated in w164): TP=8 B=128 non-shared 6K..12K (8 < pps <= 24) -> 3-scope,
    # while 3K..4K (5 < pps <= 8) & >=16K (pps >= 32) stay 2-scope; unroll_strips=True up to 16K & False >=20K;
    # W4A8 pps < 200 gets spec_prime_parts=2.
    kw_8k_w4, im_8k_w4 = _run_case(8, 128, 18, lhs_fp8=True, compile_aot=True)
    assert kw_8k_w4["use_3scope"] is True
    assert kw_8k_w4["cfg"].unroll_strips is True
    assert kw_8k_w4["cfg"].spec_prime_parts == 2 and kw_8k_w4["cfg"].spec_skip_replicated is False
    assert im_8k_w4 <= 3860.0, f"TP8 B128 8K_w4 IMEM={im_8k_w4:.1f}KB"

    kw_8k_bf, im_8k_bf = _run_case(8, 128, 18, lhs_fp8=False, compile_aot=True)
    assert kw_8k_bf["use_3scope"] is True
    assert kw_8k_bf["cfg"].unroll_strips is True
    assert kw_8k_bf["cfg"].spec_prime_parts == 0
    assert im_8k_bf <= 3800.0, f"TP8 B128 8K_bf IMEM={im_8k_bf:.1f}KB"

    kw_12k_w4, _ = _run_case(8, 128, 24, lhs_fp8=True, compile_aot=False)
    assert kw_12k_w4["use_3scope"] is True and kw_12k_w4["cfg"].unroll_strips is True
    assert kw_12k_w4["cfg"].spec_prime_parts == 2 and kw_12k_w4["cfg"].spec_skip_replicated is False

    kw_4k_w4, _ = _run_case(8, 128, 8, lhs_fp8=True, compile_aot=False)
    assert kw_4k_w4["use_3scope"] is False and kw_4k_w4["cfg"].unroll_strips is True

    # Upper-bound & negative guards on TP=8 B=128 (w166 promoted 13K..16K W4A8 pps=32 to 3-scope)
    kw_16k_w4, _ = _run_case(8, 128, 32, lhs_fp8=True, compile_aot=False)
    assert kw_16k_w4["use_3scope"] is True and kw_16k_w4["cfg"].unroll_strips is True
    assert kw_16k_w4["cfg"].spec_prime_parts == 2 and kw_16k_w4["cfg"].spec_skip_replicated is False

    kw_64k_w4, im_64k_w4 = _run_case(8, 128, 128, lhs_fp8=True, compile_aot=True)
    assert kw_64k_w4["use_3scope"] is False and kw_64k_w4["cfg"].unroll_strips is False
    assert kw_64k_w4["cfg"].spec_prime_parts == 2 and kw_64k_w4["cfg"].spec_skip_replicated is False
    # w82 #136 (l0_attn_first) added +6.5KB -> 3956.5KB (< 4096KB)
    assert im_64k_w4 <= 3970.0, f"TP8 B128 64K_w4 IMEM={im_64k_w4:.1f}KB"

    kw_1k_w4, _ = _run_case(8, 128, 4, lhs_fp8=True, compile_aot=False)
    assert kw_1k_w4["use_3scope"] is True and kw_1k_w4["cfg"].unroll_strips is True
    assert kw_1k_w4["cfg"].spec_prime_parts == 2 and kw_1k_w4["cfg"].spec_skip_replicated is False

    kw_128k_w4, _ = _run_case(8, 128, 256, lhs_fp8=True, compile_aot=False)
    assert kw_128k_w4["cfg"].spec_prime_parts == 0  # pps >= 200 guard

    kw_sh_w4, _ = _run_case(8, 128, 544, lhs_fp8=True, shared_ful=True, compile_aot=False)
    assert kw_sh_w4["use_3scope"] is False and kw_sh_w4["cfg"].spec_prime_parts == 0  # shared guard

    kw_explicit_sp, _ = _run_case(8, 128, 18, lhs_fp8=True, with_spec_slot_arg=True, compile_aot=False)
    assert kw_explicit_sp["cfg"].spec_prime_parts == 0  # explicit spec_home_slot_stack guard

    kw_b256, _ = _run_case(8, 256, 18, lhs_fp8=True, compile_aot=False)
    assert kw_b256["cfg"].spec_prime_parts == 0  # B != 128 guard

    # Pillar 3: TP=8 B=512 1K (pps<=5) W4A8 & BF16 -> unroll_m16_gmm2=True; TP=16 B=512 1K stays False
    kw_512_w4, im_512_w4 = _run_case(8, 512, 4, lhs_fp8=True, compile_aot=True)
    assert kw_512_w4["cfg"].unroll_m16_gmm2 is True and kw_512_w4["cfg"].spec_prime_parts == 0
    assert im_512_w4 <= 4280.0, f"TP8 B512 1K_w4 IMEM={im_512_w4:.1f}KB"

    kw_512_bf, _ = _run_case(8, 512, 4, lhs_fp8=False, compile_aot=False)
    assert kw_512_bf["cfg"].unroll_m16_gmm2 is True

    kw_tp16_512, _ = _run_case(16, 512, 4, lhs_fp8=True, compile_aot=False)
    # w143 promoted TP=16 B=512 W4A8 all pps to unroll_m16_gmm2=True (-96.1us 17/17 at 1K).
    assert kw_tp16_512["cfg"].unroll_m16_gmm2 is True

    # Pillar 4: TP=16 B=128 W4A8 non-shared 8 < pps < 60 (6K..16K) -> nc1024_small_m=False (-215KB IMEM),
    # keeping unroll_strips=False; 4K (pps=8), 32K (pps=64), 64K (pps=128), and shared stay nc1024_small_m=True!
    kw_tp16_8k, im_tp16_8k = _run_case(16, 128, 18, lhs_fp8=True, compile_aot=True)
    assert kw_tp16_8k["cfg"].nc1024_small_m is False and kw_tp16_8k["cfg"].unroll_strips is False
    # Pre-existing w134..w141 drift raised TP16 B128 8K_w4 IMEM to 3248.5KB, and w145 enabled
    # unroll_m16_gmm1=True (+221.5KB -> 3469.5KB, -206.3us 17/17 0-ULP; still < 4096KB).
    assert kw_tp16_8k["cfg"].unroll_m16_gmm1 is True
    assert im_tp16_8k <= 3500.0, f"TP16 B128 8K_w4 IMEM={im_tp16_8k:.1f}KB"

    kw_tp16_16k, _ = _run_case(16, 128, 32, lhs_fp8=True, compile_aot=False)
    assert kw_tp16_16k["cfg"].nc1024_small_m is False and kw_tp16_16k["cfg"].unroll_strips is False

    kw_tp16_4k, _ = _run_case(16, 128, 8, lhs_fp8=True, compile_aot=False)
    assert kw_tp16_4k["cfg"].nc1024_small_m is True and kw_tp16_4k["cfg"].unroll_strips is False

    kw_tp16_32k, _ = _run_case(16, 128, 64, lhs_fp8=True, compile_aot=False)
    assert kw_tp16_32k["cfg"].nc1024_small_m is True and kw_tp16_32k["cfg"].unroll_strips is False

    kw_tp16_64k, _ = _run_case(16, 128, 128, lhs_fp8=True, compile_aot=False)
    assert kw_tp16_64k["cfg"].nc1024_small_m is True and kw_tp16_64k["cfg"].unroll_strips is False

    kw_tp16_sh, _ = _run_case(16, 128, 544, lhs_fp8=True, shared_ful=True, compile_aot=False)
    assert kw_tp16_sh["cfg"].nc1024_small_m is True and kw_tp16_sh["cfg"].unroll_strips is False


def test_w132_spec_prime_noskip_interpret_race_and_0ulp_parity():
    """Verify race-checked NaN Interpret strict 0-ULP parity for spec_prime_parts=2 + spec_skip_replicated=False.

    Directly exercises plan_and_prime_muse_sparse_from_vmem + stream3 DMA waits across:
      1. spec_hit_rep_kept: slot 0 outgoing-replicated AND kept on owner rank 0 -> identical exec order & DMAs
         (also proves spec_skip_replicated=True WOULD reorder slot 1 ahead of slot 0, motivating noskip!).
      2. spec_miss_rep_suppressed: slot 0 suppressed by replica planner -> _drain_spec_miss + _prime_after_miss.
      3. spec_miss_zero_cnt: slot 0 has 0 routed tokens -> _drain_spec_miss + _prime_after_miss.
    Verifies 0 races, 0 NaNs, and bit-exact parity of exec plan, packed tokens, and primed w1/s1/w2/s2 VMEM!
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _E_TOTAL,
        _H,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
        plan_and_prime_muse_sparse_from_vmem,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
    )

    ws, B, sb, n_rep = 8, 128, 512, 2
    e_loc = _E_TOTAL // ws
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(132007)

    # Replica metadata where rank 0's local slot 0 (global eid=0) IS outgoing-replicated to rank 1!
    rep_meta = np.full((4, ws * n_rep), -1, dtype=np.int32)
    rep_meta[0, 0] = 0   # global eid 0 (owner=0, local slot=0)
    rep_meta[1, 0] = 0   # owner rank 0
    rep_meta[2, 0] = 1   # holder rank 1
    rep_meta[3, 0] = 0   # holder slot 0
    rep_meta_j = jnp.asarray(rep_meta)

    norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.1)
    # Distinct per-local-slot u32 FP4 weight banks (~770 MiB total on 1 CPU device -> <3 GiB Interpret RAM!).
    k_w1, k_w2 = jax.random.split(jax.random.PRNGKey(132007))
    w1_loc = jax.random.randint(k_w1, (e_loc, _H // 8, 2 * _H), 0, 2**30, dtype=jnp.uint32)
    s1_loc = jnp.asarray(rng.uniform(0.02, 0.06, size=(e_loc, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16)
    w2_loc = jax.random.randint(k_w2, (e_loc, _H // 8, _H), 0, 2**30, dtype=jnp.uint32)
    s2_loc = jnp.asarray(rng.uniform(0.02, 0.06, size=(e_loc, _H // sb, _H)).astype(np.float32), jnp.bfloat16)
    rep_w1 = jnp.broadcast_to(w1_loc[0:1], (n_rep, _H // 8, 2 * _H))
    rep_s1 = jnp.broadcast_to(s1_loc[0:1], (n_rep, _H // sb, 2 * _H))
    rep_w2 = jnp.broadcast_to(w2_loc[0:1], (n_rep, _H // 8, _H))
    rep_s2 = jnp.broadcast_to(s2_loc[0:1], (n_rep, _H // sb, _H))

    base_cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, sb),
        weight_mode="stream3",
        tile_m=64,
        m_buckets=(16, 64),
        nc1024_small_m=False,
        unroll_strips=True,
        strip_unroll_2x=True,
        unroll_m16_gmm2=True,
        lhs_fp8=True,
        lhs_fp8_min_m=32,
        lhs_fp8_mode="statx",
        fast_plan=1,
        route_fast=True,
        fast_gs=True,
        pair_rs=True,
        bridge_ag=False,
        spec_prime_parts=0,
        spec_skip_replicated=False,
    )

    logits_base = np.full((B, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(0, 0.1, (B, _E_TOTAL)).astype(np.float32)
    # Scenario A: rank 0 runs eid=0 and eid=1 on same tokens; rank 1 busy -> rank 0 keeps eid=0 (spec_hit!)
    lg_hit = logits_base.copy()
    for e_act in (0, 1, 32, 33, 64, 96, 128, 160, 192, 224):
        lg_hit[:, e_act] += 12.0
    lg_hit[:32, 0] += 2.0
    lg_hit[:32, 1] += 1.5
    lg_hit[:, 32] += 2.5
    lg_hit[:, 33] += 2.2
    # Scenario B: rank 0 overloaded (all top-8 on rank 0: eid=0..7), rank 1 idle -> eid=0 suppressed (spec_miss!)
    lg_sup = logits_base.copy()
    lg_sup[:, 0] += 14.0
    for j in range(1, 8):
        lg_sup[:, j] += 13.0 - 0.1 * j
    # Scenario C: eid=0 completely dead (cnt==0), rank 0 runs eid=1 -> spec_miss via zero count!
    lg_zero = logits_base.copy()
    lg_zero[:, 0] = -100.0
    for e_act in (1, 32, 64, 96, 128, 160, 192, 224):
        lg_zero[:, e_act] += 12.0
    bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

    def _run_plan_and_wait(rank_id: int, logits_arr, spec_parts: int, skip_rep: bool):
        cfg = dataclasses.replace(base_cfg, spec_prime_parts=spec_parts, spec_skip_replicated=skip_rep)
        sc_shapes = list(
            build_muse_sparse_scratch_shapes(
                ep=ws, batch_size=B, scale_block=sb, s1_dtype=s1_loc.dtype, s2_dtype=s2_loc.dtype,
                num_replicas=n_rep, return_sharded=True, config=cfg, interpret=True,
            )
        ) + [pltpu.SMEM((8, 128), jnp.int32)]
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _kern(*refs):
            it = iter(refs)
            rk_r, rm_r = next(it), next(it)
            lg_r, bs_r = next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
            out_meta_hbm, out_w1p0, out_w1p1, out_w2, out_s1, out_s2 = (
                next(it), next(it), next(it), next(it), next(it), next(it)
            )
            msc = _unpack_muse_sparse_scratch(
                it, ep=ws, scale_block=sb, num_replicas=n_rep, return_sharded=True, cfg=cfg
            )
            meta_smem = next(it)
            me = rk_r[0]
            plan = plan_and_prime_muse_sparse_from_vmem(
                me, lg_r, bs_r, nm_r, w1_r, s1_r, w2_r, s2_r,
                d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                gain_f32_buf=msc["gain_f32_buf"],
                accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"], accum_2d=msc["accum_2d"],
                rep_w1_u32=rw1_r, rep_s1_ref=rs1_r, rep_w2_u32=rw2_r, rep_s2_ref=rs2_r,
                replica_meta_ref=rm_r,
                owner_load_smem=msc["owner_load_smem"], moved_flag_smem=msc["moved_flag_smem"],
                local_suppress_smem=msc["local_suppress_smem"],
                holder_slot_expert_smem=msc["holder_slot_expert_smem"],
                holder_cand_smem=msc["holder_cand_smem"],
                ep=ws, batch_size=B, scale_block=sb, num_replicas=n_rep,
                replica_cost_mode="tiles", cfg=cfg, zero_and_pack=True,
            )

            @pl.loop(0, 8)
            def _z_r(r):
                @pl.loop(0, 128)
                def _z_c(c):
                    meta_smem[r, c] = jnp.int32(-9)

            out_w1p0[...] = jnp.zeros((8, 128), dtype=jnp.uint32)
            out_w1p1[...] = jnp.zeros((8, 128), dtype=jnp.uint32)
            out_w2[...] = jnp.zeros((8, 128), dtype=jnp.uint32)
            out_s1[...] = jnp.zeros((8, 128), dtype=jnp.bfloat16)
            out_s2[...] = jnp.zeros((8, 128), dtype=jnp.bfloat16)
            meta_smem[0, 0] = plan.num_exec
            rs = msc["r_scratch"]

            @pl.loop(0, plan.num_exec)
            def _copy_plan(i):
                meta_smem[1, i] = rs.exec_expert_id[i]
                meta_smem[2, i] = rs.exec_weight_src[i]
                meta_smem[3, i] = rs.exec_weight_slot[i]
                meta_smem[4, i] = rs.exec_start[i]

            meta_smem[4, plan.num_exec] = rs.exec_start[plan.num_exec]

            @pl.loop(0, jnp.minimum(rs.exec_start[plan.num_exec], jnp.int32(128)))
            def _copy_toks(i):
                meta_smem[5, i] = rs.packed_tok_ids[i]
                meta_smem[6, i] = jax.lax.bitcast_convert_type(rs.packed_tok_w[i], jnp.int32)

            cp_m = pltpu.make_async_copy(meta_smem, out_meta_hbm, msc["misc_sem"].at[0])
            cp_m.start()
            cp_m.wait()

            @pl.when(plan.num_exec > 0)
            def _wait_and_read_primed():
                plan.dma_ops.wait_s3_part(0)
                plan.dma_ops.wait_s3_part(1)
                plan.dma_ops.wait_s3_down()
                out_w1p0[...] = msc["w1_buf"][0, pl.ds(0, 8), pl.ds(0, 128)]
                out_w1p1[...] = msc["w1_buf"][1, pl.ds(0, 8), pl.ds(0, 128)]
                out_w2[...] = msc["w2_buf"][pl.ds(0, 8), pl.ds(0, 128)]
                out_s1[...] = msc["s1_buf"][0, pl.ds(0, 8), pl.ds(0, 128)]
                out_s2[...] = msc["s2_buf"][pl.ds(0, 8), pl.ds(0, 128)]

        return pl.pallas_call(
            _kern,
            out_shape=(
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
                jax.ShapeDtypeStruct((8, 128), jnp.uint32),
                jax.ShapeDtypeStruct((8, 128), jnp.uint32),
                jax.ShapeDtypeStruct((8, 128), jnp.uint32),
                jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                in_specs=[v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp, h_sp, h_sp, h_sp, h_sp],
                out_specs=(h_sp, v_sp, v_sp, v_sp, v_sp, v_sp),
                grid=(1,),
                scratch_shapes=sc_shapes,
            ),
            interpret=ip,
        )(
            jnp.asarray([rank_id], dtype=jnp.int32), rep_meta_j,
            jnp.asarray(logits_arr, jnp.bfloat16), bias_z,
            w1_loc, s1_loc, w2_loc, s2_loc, norm_v,
            rep_w1, rep_s1, rep_w2, rep_s2,
        )

    # Check BOTH owner rank 0 (replicated slot 0) AND holder rank 1 across all 3 scenarios!
    for nm, lg_np in (("spec_hit_rep_kept", lg_hit), ("spec_miss_rep_suppressed", lg_sup), ("spec_miss_zero_cnt", lg_zero)):
        for rk in (0, 1):
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                ref = _run_plan_and_wait(rk, lg_np, 0, False)
                sp2 = _run_plan_and_wait(rk, lg_np, 2, False)
            logs = buf.getvalue()
            assert "race" not in logs.lower(), f"{nm} rk={rk}: race detected:\n{logs}"
            for idx, (r_a, s_a) in enumerate(zip(ref, sp2)):
                rn, sn = np.asarray(r_a), np.asarray(s_a)
                if sn.dtype == jnp.bfloat16:
                    assert np.all(np.isfinite(sn.astype(np.float32))), f"{nm} rk={rk} out[{idx}] NaN!"
                    np.testing.assert_array_equal(rn.view(np.uint16), sn.view(np.uint16), err_msg=f"{nm} rk={rk} out[{idx}]")
                else:
                    np.testing.assert_array_equal(rn, sn, err_msg=f"{nm} rk={rk} out[{idx}]")
            # Confirm our stress regimes actually hit the intended branch on owner rank 0!
            m0 = np.asarray(sp2[0])
            if rk == 0 and nm == "spec_hit_rep_kept":
                assert int(m0[0, 0]) >= 2 and int(m0[1, 0]) == 0 and int(m0[1, 1]) == 1, m0[:4, :4]
                # Negative proof: spec_skip_replicated=True WOULD reorder eid=1 ahead of eid=0!
                sp2_skip = _run_plan_and_wait(0, lg_np, 2, True)
                assert int(np.asarray(sp2_skip[0])[1, 0]) == 1, "Expected spec_skip_replicated=True to reorder slot 1 first!"
            elif rk == 0 and nm == "spec_miss_rep_suppressed":
                assert int(m0[0, 0]) >= 1 and int(m0[1, 0]) != 0, m0[:4, :4]
            elif rk == 0 and nm == "spec_miss_zero_cnt":
                assert int(m0[0, 0]) >= 1 and int(m0[1, 0]) == 1, m0[:4, :4]
            del ref, sp2
            jax.clear_caches()
            gc.collect()
