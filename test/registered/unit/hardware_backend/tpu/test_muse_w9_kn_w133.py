# SPDX-License-Identifier: Apache-2.0
"""Unit tests + TPU7x K=62 AOT + Interpret race/0-ULP parity for w133 (100% STRICT 0-ULP):
  1. B in {256, 384} W4A8 (lhs_fp8_min_m <= 32) & B == 512 (W4A8 & BF16), TP in {8, 16}: shrink execution
     tile_m 128 -> 64 with 2-bucket (16, 64) + strip_unroll_2x=True + fast_plan=1 while pinning
     replica_tile_m=128 (exact planner + base-tile FP8/BF16 bucket parity across all seeds & cnt > 64).
  2. TP=16 2-scope (B in {64, 128}): outer_b1_nobar_2s=True with outer w1_buf[1] mate_recv_s1,
     dedicated outer rs1_a/b+rs2_a/b at r_pair==8 (512 KB, race-free vs Scope-2 RPAd),
     dedicated c1c_send/recv semaphore, prologue barrier, and allow_wors_1shot_nobar=True.
  3. TP=16 B=128 3-scope: outer_b1_nobar_b128=True (plain Scope-1 own/send + outer w1_buf[1]
     remote-copy targets) + spec_prime_parts=2, spec_skip_replicated=False on non-shared W4A8 pps < 200.
"""

from __future__ import annotations

import dataclasses
import gc
import inspect
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import numpy as np


def test_w133_kn_routing_and_k62_tpu7x_aot_and_guards():
    """Verify all 4 w133 pillars, negative guards, l0_attn_first composition, and K=62 TPU7x AOT IMEM."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    sig_b1 = inspect.signature(w8._run_chip_b1_vmem_core)
    assert "allow_wors_1shot_nobar" in sig_b1.parameters
    assert sig_b1.parameters["allow_wors_1shot_nobar"].default is False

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
        l0_attn_first: bool = False,
        lhs_fp8_min_m: int | None = 32,
        moe_fp8_act: bool = False,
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
        k_wo = K_tot - 1 if l0_attn_first else K_tot
        wo_shape = (k_wo, 8192, 4096) if (B_w >= 256 and r_pair >= 16) else (k_wo, o_in, 8192)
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
            s(wo_shape, jnp.float8_e4m3fn), s((k_wo, 8192, 2048), jnp.float8_e4m3fn),
            s((k_wo, 8192, 256), jnp.bfloat16),
            s((k_wo, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((k_wo, e_loc, 8, 8192), jnp.bfloat16),
            s((k_wo, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((k_wo, e_loc, 8, 4096), jnp.bfloat16),
            s((k_wo, 4096, 4096), jnp.float8_e4m3fn), s((k_qkv, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_qkv, 8192, gate_c), jnp.float8_e4m3fn),
            s((K_tot, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((k_wo, 4), jnp.float32),
            s((k_wo, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((k_wo, n_rep, 8, 8192), jnp.bfloat16),
            s((k_wo, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((k_wo, n_rep, 8, 4096), jnp.bfloat16),
            s((k_wo, 4, tp * n_rep), jnp.int32),
            s((k_wo,), jnp.int32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
            "SGLANG_TPU_MUSE_DECODE_MOE_FP8_ACT": "1" if moe_fp8_act else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **(
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128",
                    **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": str(lhs_fp8_min_m)} if lhs_fp8_min_m is not None else {}),
                }
                if lhs_fp8
                else {}
            ),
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
                        a[1], (None if l0_attn_first else a[2]), a[0], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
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
                        l0_attn_first=l0_attn_first,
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

    # Pillar 1: B in {256, 384} W4A8 & B == 512 (W4A8 & BF16), TP in {8, 16} ->
    # tile_m=64, m_buckets=(16, 64), replica_tile_m=128, strip_unroll_2x=True, fast_plan=1!
    for tp_v, b_v, pps_v, fp8_v, im_cap, do_aot in (
        (8,  256,  4, True,  3800.0, True),
        (8,  384, 18, True,  4260.0, True),
        (8,  512,  4, True,  4320.0, True),
        (8,  512,  4, False, 4280.0, False),
        (16, 256,  4, True,  4150.0, True),
        (16, 384, 18, True,  4200.0, True),
        (16, 512,  4, True,  4200.0, True),
        (16, 512,  4, False, 4180.0, False),
    ):
        kw, im = _run_case(tp_v, b_v, pps_v, lhs_fp8=fp8_v, compile_aot=do_aot)
        cfg = kw["cfg"]
        assert cfg.tile_m == 64, (tp_v, b_v, fp8_v, cfg.tile_m)
        assert cfg.m_buckets == (16, 64), (tp_v, b_v, fp8_v, cfg.m_buckets)
        assert cfg.replica_tile_m == 128, (tp_v, b_v, fp8_v, cfg.replica_tile_m)
        assert cfg.strip_unroll_2x is True, (tp_v, b_v, fp8_v, cfg.strip_unroll_2x)
        exp_fp = 2 if (tp_v == 8 and b_v == 512 and pps_v <= 8) else 1
        assert cfg.fast_plan == exp_fp, (tp_v, b_v, fp8_v, cfg.fast_plan)
        if do_aot:
            assert im <= im_cap, f"TP={tp_v} B={b_v} fp8={fp8_v} IMEM={im:.1f}KB > {im_cap}"

    # l0_attn_first=True composition on TP=8 B=384 8K W4A8 (baseline 6032KB -> 5383.5KB under w133!)
    kw_l0, im_l0 = _run_case(8, 384, 18, K_tot=63, lhs_fp8=True, l0_attn_first=True, compile_aot=True)
    assert kw_l0["cfg"].tile_m == 64 and kw_l0["cfg"].replica_tile_m == 128 and kw_l0["cfg"].strip_unroll_2x is True
    assert im_l0 <= 5500.0, f"TP8 B384 8K l0_attn_first IMEM={im_l0:.1f}KB"

    # Negative guards for Pillar 1: TP=16 B=256 BF16 & B=384 W4A8 w/ lhs_fp8_min_m in {None(128), 64} keep replica_tile_m == 0;
    # TP=8 B=256 BF16 shrinks tile_m 128->64 w/ replica_tile_m=128 under w153.
    for tp_v in (8, 16):
        kw_256_bf, _ = _run_case(tp_v, 256, 18, lhs_fp8=False, compile_aot=False)
        assert kw_256_bf["cfg"].replica_tile_m == (128 if tp_v == 8 else 0)
    for min_m_bad in (None, 64):
        kw_minm_bad, _ = _run_case(8, 384, 18, lhs_fp8=True, lhs_fp8_min_m=min_m_bad, compile_aot=False)
        assert kw_minm_bad["cfg"].tile_m == 128 and kw_minm_bad["cfg"].replica_tile_m == 0, (min_m_bad, kw_minm_bad["cfg"])
    kw_fp8_act, _ = _run_case(16, 512, 4, lhs_fp8=True, moe_fp8_act=True, compile_aot=False)
    assert kw_fp8_act["cfg"].tile_m == 128 and kw_fp8_act["cfg"].replica_tile_m == 0 and kw_fp8_act["cfg"].gmm2_stat_fp8_scale == 2.0

    # Pillar 2: TP=16 2-scope outer_b1_nobar_2s (B=64 all ctx & B=128 1K)
    kw_16_64, im_16_64 = _run_case(16, 64, 18, lhs_fp8=False, compile_aot=True)
    assert kw_16_64["use_3scope"] is False and kw_16_64["outer_b1_nobar_2s"] is True and kw_16_64["outer_b1_nobar_b128"] is False
    assert im_16_64 <= 4250.0, f"TP16 B64 8K IMEM={im_16_64:.1f}KB"

    kw_16_128_1k, _ = _run_case(16, 128, 4, lhs_fp8=True, compile_aot=False)
    assert kw_16_128_1k["use_3scope"] is False and kw_16_128_1k["outer_b1_nobar_2s"] is True
    assert kw_16_128_1k["cfg"].spec_prime_parts == 2 and kw_16_128_1k["cfg"].spec_skip_replicated is False

    # Wave-134: TP=8 B=64 (eff_defer_b2 and not split_2s) enables outer_b1_nobar_2s
    kw_8_64, _ = _run_case(8, 64, 18, lhs_fp8=False, compile_aot=False)
    assert kw_8_64["outer_b1_nobar_2s"] is True

    # Pillar 3: TP=16 B=128 3-scope outer_b1_nobar_b128 + sp2_noskip
    kw_16_128_8k, im_16_128_8k = _run_case(16, 128, 18, lhs_fp8=True, compile_aot=True)
    assert kw_16_128_8k["use_3scope"] is True and kw_16_128_8k["outer_b1_nobar_b128"] is True
    assert kw_16_128_8k["alias_b3_s1_tp16_b128"] is False
    assert kw_16_128_8k["cfg"].spec_prime_parts == 2 and kw_16_128_8k["cfg"].spec_skip_replicated is False
    assert im_16_128_8k <= 3550.0, f"TP16 B128 8K IMEM={im_16_128_8k:.1f}KB"

    kw_16_128_bf, _ = _run_case(16, 128, 18, lhs_fp8=False, compile_aot=False)
    assert kw_16_128_bf["outer_b1_nobar_b128"] is True and kw_16_128_bf["cfg"].spec_prime_parts == 0

    kw_8_128_8k, _ = _run_case(8, 128, 18, lhs_fp8=True, compile_aot=False)
    assert kw_8_128_8k["outer_b1_nobar_b128"] is False

    kw_16_128_sh, _ = _run_case(16, 128, 544, lhs_fp8=True, shared_ful=True, compile_aot=False)
    assert kw_16_128_sh["cfg"].spec_prime_parts == 0
    kw_16_128_ex, _ = _run_case(16, 128, 18, lhs_fp8=True, with_spec_slot_arg=True, compile_aot=False)
    assert kw_16_128_ex["cfg"].spec_prime_parts == 0

    # Wave-155 enables fast_plan=1 on TP=16 B=384 BF16 pps<=32 while 64K (pps=128) keeps fast_plan!=1
    kw_16_384_bf, _ = _run_case(16, 384, 18, lhs_fp8=False, compile_aot=False)
    assert kw_16_384_bf["cfg"].replica_tile_m == 0 and kw_16_384_bf["cfg"].fast_plan == 1
    kw_16_384_bf_64k, _ = _run_case(16, 384, 128, lhs_fp8=False, compile_aot=False)
    assert kw_16_384_bf_64k["cfg"].replica_tile_m == 0 and kw_16_384_bf_64k["cfg"].fast_plan != 1


def test_w133_replica_tile_m_interpret_race_and_0ulp_parity():
    """Race-checked NaN Interpret 0-ULP proof for replica_tile_m=128 under tile_m=64 (incl. negative proof!).

    Constructs B=256 logits where outgoing-replicated expert eid=0 receives cnt=80 tokens (64 < cnt <= 128):
      - Under tile_m=128 (baseline): ceil(80/128) = 1 tile.
      - Under tile_m=64, replica_tile_m=128 (w133): planner still sees ceil(80/128) = 1 tile ->
        100% bit-exact 0-ULP exec plan, owner loads, moved flags, and packed tokens, 0 races, 0 NaNs!
      - Negative proof: tile_m=64, replica_tile_m=0 sees ceil(80/64) = 2 tiles and alters the offload
        decision on the exact same inputs!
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
    rng = np.random.default_rng(133009)

    rep_meta = np.full((4, ws * n_rep), -1, dtype=np.int32)
    rep_meta[0, 0] = 0   # global eid 0 (owner=0, local slot=0) -> holder rank 2 (disjoint chip!)
    rep_meta[1, 0] = 0
    rep_meta[2, 0] = 2
    rep_meta[3, 0] = 0
    rep_meta_j = jnp.asarray(rep_meta)

    norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.1)
    w1_loc = jnp.zeros((e_loc, _H // 8, 2 * _H), dtype=jnp.uint32)
    s1_loc = jnp.ones((e_loc, _H // sb, 2 * _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.05)
    w2_loc = jnp.zeros((e_loc, _H // 8, _H), dtype=jnp.uint32)
    s2_loc = jnp.ones((e_loc, _H // sb, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.05)
    rep_w1 = w1_loc[:n_rep]
    rep_s1 = s1_loc[:n_rep]
    rep_w2 = w2_loc[:n_rep]
    rep_s2 = s2_loc[:n_rep]

    # Boundary load (B=128) where owner 0 has eid=0,1,2 (cnt=80 each), holder 2 has eid=64,65 (cnt=16 each),
    # chipmates 1 & 3 have load 0, and ranks 4..7 hold remaining neutral top-8 experts:
    # - tile_m=128 (and w133 tile_m=64 w/ replica_tile_m=128): lh=3, c=1, ld=2 -> (lh-c)=2 < (ld+c)=3 -> moved_flag == 0.
    # - tile_m=64 w/ replica_tile_m=0: lh=6, c=2, ld=2 -> (lh-c)=4 >= (ld+c)=4 -> moved_flag == 1 (offloads eid=0!).
    logits = np.full((B, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(0, 0.05, (B, _E_TOTAL)).astype(np.float32)
    for e_neu in (128, 160, 192, 224, 129):
        logits[:, e_neu] += 14.0
    logits[:80, 0] += 13.0
    logits[:80, 1] += 12.8
    logits[:80, 2] += 12.6
    logits[80:96, 64] += 13.0
    logits[80:96, 65] += 12.8
    logits[80:96, 161] += 12.6
    logits[96:, 161] += 13.0
    logits[96:, 193] += 12.8
    logits[96:, 225] += 12.6
    bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

    base_cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, sb),
        weight_mode="stream3",
        tile_m=128,
        m_buckets=(16, 64, 128),
        replica_tile_m=0,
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

    def _run_plan(rank_id: int, tile_m_v: int, m_bkts: tuple[int, ...], rep_tm: int):
        cfg = dataclasses.replace(base_cfg, tile_m=tile_m_v, m_buckets=m_bkts, replica_tile_m=rep_tm)
        sc_shapes = list(
            build_muse_sparse_scratch_shapes(
                ep=ws, batch_size=B, scale_block=sb, s1_dtype=s1_loc.dtype, s2_dtype=s2_loc.dtype,
                num_replicas=n_rep, return_sharded=True, config=cfg, interpret=True,
            )
        ) + [pltpu.SMEM((8, 256), jnp.int32)]
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _kern(*refs):
            it = iter(refs)
            rk_r, rm_r = next(it), next(it)
            lg_r, bs_r = next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            rw1_r, rs1_r, rw2_r, rs2_r = next(it), next(it), next(it), next(it)
            out_meta_hbm = next(it)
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
                @pl.loop(0, 256)
                def _z_c(c):
                    meta_smem[r, c] = jnp.int32(-9)

            rs = msc["r_scratch"]
            meta_smem[0, 0] = plan.num_exec
            meta_smem[0, 1] = msc["owner_load_smem"][0]
            meta_smem[0, 2] = msc["owner_load_smem"][2]
            meta_smem[0, 3] = msc["moved_flag_smem"][0]

            @pl.loop(0, plan.num_exec)
            def _copy_plan(i):
                meta_smem[1, i] = rs.exec_expert_id[i]
                meta_smem[2, i] = rs.exec_weight_src[i]
                meta_smem[3, i] = rs.exec_weight_slot[i]
                meta_smem[4, i] = rs.exec_start[i]

            meta_smem[4, plan.num_exec] = rs.exec_start[plan.num_exec]

            @pl.loop(0, jnp.minimum(rs.exec_start[plan.num_exec], jnp.int32(256)))
            def _copy_toks(i):
                meta_smem[5, i] = rs.packed_tok_ids[i]
                meta_smem[6, i] = jax.lax.bitcast_convert_type(rs.packed_tok_w[i], jnp.int32)

            cp_m = pltpu.make_async_copy(meta_smem, out_meta_hbm, msc["misc_sem"].at[0])
            cp_m.start()
            cp_m.wait()

            @pl.when(plan.num_exec > 0)
            def _drain_primed():
                plan.dma_ops.wait_s3_part(0)
                plan.dma_ops.wait_s3_part(1)
                plan.dma_ops.wait_s3_down()

        return np.asarray(
            pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((8, 256), jnp.int32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=2,
                    in_specs=[v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp, h_sp, h_sp, h_sp, h_sp],
                    out_specs=h_sp,
                    grid=(1,),
                    scratch_shapes=sc_shapes,
                ),
                interpret=ip,
            )(
                jnp.asarray([rank_id], dtype=jnp.int32), rep_meta_j,
                jnp.asarray(logits, jnp.bfloat16), bias_z,
                w1_loc, s1_loc, w2_loc, s2_loc, norm_v,
                rep_w1, rep_s1, rep_w2, rep_s2,
            )
        )

    for rk in (0, 2):
        buf = io.StringIO()
        with redirect_stdout(buf), redirect_stderr(buf):
            ref_128 = _run_plan(rk, 128, (16, 64, 128), 0)
            w133_64 = _run_plan(rk, 64, (16, 64), 128)
        logs = buf.getvalue()
        assert "race" not in logs.lower(), f"rk={rk}: race detected:\n{logs}"
        np.testing.assert_array_equal(ref_128, w133_64, err_msg=f"rk={rk}: replica_tile_m=128 mismatch!")
        # Positive check: under tile_m=128 (and w133 replica_tile_m=128), owner 0 keeps eid=0 (moved_flag==0)
        assert int(w133_64[0, 3]) == 0, f"rk={rk}: expected moved_flag==0 under replica_tile_m=128, got {w133_64[0, :4]}"
        # Negative proof: without replica_tile_m=128 (replica_tile_m=0), tile_m=64 WOULD offload eid=0!
        unpinned_64 = _run_plan(rk, 64, (16, 64), 0)
        assert int(unpinned_64[0, 3]) == 1, f"rk={rk}: expected unpinned tile_m=64 to offload eid=0, got {unpinned_64[0, :4]}"
        assert not np.array_equal(ref_128, unpinned_64), f"rk={rk}: expected unpinned tile_m=64 to differ!"
        jax.clear_caches()
        gc.collect()


def test_w133_bkt_rows_remainder_tile_fp8_0ulp_parity():
    """Race-checked NaN Interpret 0-ULP proof for bkt_rows base-tile FP8/BF16 parity on remainder tiles.

    Constructs B=128 with rank 0 executing a single active expert eid=0 of cnt=70 tokens (64 + 6):
      - Baseline tile_m=128, m_buckets=(16, 64, 128), lhs_fp8_min_m=32: all 70 rows run in FP8 (70 > 16).
      - w133 tile_m=64, m_buckets=(16, 64), replica_tile_m=128: Tile 0 (64 rows) and remainder Tile 1
        (6 rows, _base_cur=70 > 16 -> bkt_rows=17 > 16) BOTH stay in FP8 -> 100% bit-exact 0-ULP across
        all 70 rows, 0 races, 0 NaNs!
      - Negative proof: without replica_tile_m=128 (replica_tile_m=0), Tile 1 (cur_rows=6 <= 16) drops
        into the BF16 m=16 bucket and produces a non-zero diff on rows 64..69!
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
        run_muse_sparse_experts_and_rs_from_vmem,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
    )

    ws, B, sb = 8, 128, 512
    e_loc = _E_TOTAL // ws
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(133070)

    x_in = jnp.asarray(rng.normal(0.0, 0.35, (B, _H)).astype(np.float32), jnp.bfloat16)
    norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.25)
    w1_loc = jnp.asarray(
        rng.integers(0, 1 << 32, size=(e_loc, _H // 8, 2 * _H), dtype=np.uint32),
        dtype=jnp.uint32,
    )
    s1_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16)
    w2_loc = jnp.asarray(
        rng.integers(0, 1 << 32, size=(e_loc, _H // 8, _H), dtype=np.uint32),
        dtype=jnp.uint32,
    )
    s2_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, _H)).astype(np.float32), jnp.bfloat16)

    # Rank 0 owns eids 0..31. Route exactly 70 tokens to eid=0 and 0 tokens to eids 1..31;
    # remaining top-8 slots go to ranks 4..7 so rank 0 executes num_exec == 1 (eid=0, cnt=70).
    logits = np.full((B, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(0, 0.02, (B, _E_TOTAL)).astype(np.float32)
    for e_neu in (128, 160, 192, 224, 129, 161, 193):
        logits[:, e_neu] += 14.0
    logits[:70, 0] += 13.0
    logits[70:, 225] += 13.0
    bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

    base_cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, sb),
        weight_mode="stream3",
        tile_m=128,
        m_buckets=(16, 64, 128),
        replica_tile_m=0,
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

    def _run_experts(tile_m_v: int, m_bkts: tuple[int, ...], rep_tm: int) -> np.ndarray:
        cfg = dataclasses.replace(base_cfg, tile_m=tile_m_v, m_buckets=m_bkts, replica_tile_m=rep_tm)
        sc_shapes = list(
            build_muse_sparse_scratch_shapes(
                ep=ws, batch_size=B, scale_block=sb, s1_dtype=s1_loc.dtype, s2_dtype=s2_loc.dtype,
                num_replicas=0, return_sharded=True, config=cfg, interpret=True,
            )
        )
        v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
        h_sp = pl.BlockSpec(memory_space=pltpu.HBM)

        def _kern(*refs):
            it = iter(refs)
            rk_r = next(it)
            x_r, lg_r, bs_r = next(it), next(it), next(it)
            w1_r, s1_r, w2_r, s2_r, nm_r = next(it), next(it), next(it), next(it), next(it)
            out_acc_hbm = next(it)
            msc = _unpack_muse_sparse_scratch(
                it, ep=ws, scale_block=sb, num_replicas=0, return_sharded=True, cfg=cfg
            )
            me = rk_r[0]
            plan = plan_and_prime_muse_sparse_from_vmem(
                me, lg_r, bs_r, nm_r, w1_r, s1_r, w2_r, s2_r,
                d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                w1_sem=msc["w1_sem"], w2_sem=msc["w2_sem"], misc_sem=msc["misc_sem"],
                gain_f32_buf=msc["gain_f32_buf"],
                accum_3d=msc["accum_3d"], io_3d_buf=msc["io_3d_buf"], accum_2d=msc["accum_2d"],
                ep=ws, batch_size=B, scale_block=sb, num_replicas=0,
                replica_cost_mode="tiles", cfg=cfg, zero_and_pack=True,
            )

            def _dump_accum():
                cp = pltpu.make_async_copy(msc["accum_3d"], out_acc_hbm, msc["misc_sem"].at[0])
                cp.start()
                cp.wait()

            run_muse_sparse_experts_and_rs_from_vmem(
                me, x_r, plan,
                d_scratch=msc["d_scratch"], r_scratch=msc["r_scratch"],
                w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"],
                w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"],
                io_3d_buf=msc["io_3d_buf"], lhs_2d_buf=msc["lhs_2d_buf"],
                act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                masked_x_buf=msc["masked_x_buf"], bd_sc_buf=msc["bd_sc_buf"],
                gain_f32_buf=msc["gain_f32_buf"], accum_3d=msc["accum_3d"],
                accum_2d=msc["accum_2d"], fan_3d_buf=msc["fan_3d_buf"],
                rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=msc["rs_pair_recv"],
                rs_chip_send=msc["rs_chip_send"], rs_chip_recv=msc["rs_chip_recv"],
                rs_pair_ssem=msc["rs_pair_ssem"], rs_pair_rsem=msc["rs_pair_rsem"],
                rs_chip_ssem=msc["rs_chip_ssem"], rs_chip_rsem=msc["rs_chip_rsem"],
                rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"],
                rs_recv_sem=msc["rs_recv_sem"], owner_3d=msc["owner_3d"],
                fan_send_sem=msc["fan_send_sem"], fan_recv_sem=msc["fan_recv_sem"],
                fan_s2_send_sem=msc["fan_s2_send_sem"], fan_s2_recv_sem=msc["fan_s2_recv_sem"],
                barrier_sem=None, output_ref=None,
                ep=ws, batch_size=B, scale_block=sb, return_sharded=True,
                ep_axis_name="model", cfg=cfg,
                x_is_3d=False, wait_entry_barrier=False, write_output_ref=False,
                stop_stage="experts", early_exit_fn=_dump_accum,
            )

        return np.asarray(
            pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((B, _H // 128, 128), jnp.float32),
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    in_specs=[v_sp, v_sp, v_sp, h_sp, h_sp, h_sp, h_sp, v_sp],
                    out_specs=h_sp,
                    grid=(1,),
                    scratch_shapes=sc_shapes,
                ),
                interpret=ip,
            )(
                jnp.asarray([0], dtype=jnp.int32),
                x_in, jnp.asarray(logits, jnp.bfloat16), bias_z,
                w1_loc, s1_loc, w2_loc, s2_loc, norm_v,
            )
        )

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        out_ref128 = _run_experts(128, (16, 64, 128), 0)
        out_w133 = _run_experts(64, (16, 64), 128)
    logs = buf.getvalue()
    assert "race" not in logs.lower(), f"race detected:\n{logs}"
    assert np.all(np.isfinite(out_w133)), "NaN/Inf in w133 accum_3d!"
    assert float(np.max(np.abs(out_w133[:70]))) > 0.0, "expected non-trivial expert output!"
    # Positive proof: 100% bit-exact 0-ULP across ALL 70 rows (including remainder rows 64..69)!
    np.testing.assert_array_equal(out_ref128, out_w133, err_msg="bkt_rows FP8 remainder-tile 0-ULP mismatch!")
    # Negative proof: without replica_tile_m=128, remainder rows 64..69 drop to BF16 and diverge!
    out_unpinned = _run_experts(64, (16, 64), 0)
    assert np.array_equal(out_ref128[:64], out_unpinned[:64]), "first 64 rows should still match"
    assert not np.array_equal(out_ref128[64:70], out_unpinned[64:70]), (
        "expected unpinned tile_m=64 remainder rows 64..69 to diverge from FP8 baseline!"
    )
    jax.clear_caches()
    gc.collect()
