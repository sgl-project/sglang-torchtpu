# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts and guard tests for w119 (K=N TP=16 B=256/384/512 & TP=8 B=128 tuning)."""

from __future__ import annotations

import gc
import os
from unittest import mock

import numpy as np


def test_w119_kn_tp8_tp16_contracts_and_guards():
    """Verify w119 config gates on top of w115 without regressing w115 guards."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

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
        "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
        "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
        "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
    }

    def _run_kn(tp: int, B_w: int, pps_s: int, pps_f: int, *, rm_s: str, rm_f: str, lhs_fp8: bool = False):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        K60, e_loc, n_rep, phys = 60, 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128
        ) * 128
        wo_rows = o_in if B_w <= 128 else 8192
        wo_cols = 8192 if B_w <= 128 else 4096
        raw_args = [
            s((K60, 4), jnp.int32), s((B_w // (tp // 2), 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_s,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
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
            jax.jit(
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
        jax.clear_caches()
        gc.collect()
        return seen_pc[0]

    rm8_8k = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm8_lc = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"
    rm16_8k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
    rm16_lc = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,c8192,swanoz,noquest"

    # 1. TP=16 B=384 BF16 32K (pps=68): fp1 + cim0; 16K (pps=34): fp2 + cim1
    kw = _run_kn(16, 384, 68, 68, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=False)
    assert kw["cfg"].fast_plan == 1 and kw["compact_imem"] is False
    kw = _run_kn(16, 384, 34, 34, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=False)
    assert kw["cfg"].fast_plan == 2 and kw["compact_imem"] is True

    # 2. TP=16 B=384 W4A8 32K (pps=68): cim0 + fp2; 128K (pps=262): cim1
    kw = _run_kn(16, 384, 68, 68, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert kw["compact_imem"] is False and kw["cfg"].fast_plan == 2
    kw = _run_kn(16, 384, 262, 262, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert kw["compact_imem"] is False  # is_lc_cim disables compact_imem on TP16 B384 W4A8 LC

    # 3. TP=16 B=512 W4A8 32K (pps=68): fp1 + cim0 + swas3; 16K (pps=34): fp1 + cim1 + swas3
    kw = _run_kn(16, 512, 68, 68, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert kw["cfg"].fast_plan == 1 and kw["compact_imem"] is False and kw["rpa_cfg_swa"].num_slots == 3
    kw = _run_kn(16, 512, 34, 34, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert kw["cfg"].fast_plan == 1 and kw["compact_imem"] is True and kw["rpa_cfg_swa"].num_slots == 3

    # 4. TP=16 B=512 W4A8 128K (pps=262): w133 Pillar 1 upgrades to tm64+(16, 64)+su2+fp1+replica_tile_m=128
    kw = _run_kn(16, 512, 262, 262, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert (
        kw["cfg"].tile_m == 64
        and kw["cfg"].m_buckets == (16, 64)
        and kw["cfg"].replica_tile_m == 128
        and kw["cfg"].strip_unroll_2x is True
        and kw["cfg"].fast_plan == 1
    )

    # 5. TP=16 B=256 W4A8 32K (pps=68): fp1 + cim0
    kw = _run_kn(16, 256, 68, 68, rm_s=rm16_8k, rm_f=rm16_lc, lhs_fp8=True)
    assert kw["cfg"].fast_plan == 1 and kw["compact_imem"] is False

    # 6. TP=8 B=128 W4A8 16K (pps=34): fp2 (excludes 24<pps<60)
    kw = _run_kn(8, 128, 34, 34, rm_s=rm8_8k, rm_f=rm8_lc, lhs_fp8=True)
    assert kw["cfg"].fast_plan == 2
