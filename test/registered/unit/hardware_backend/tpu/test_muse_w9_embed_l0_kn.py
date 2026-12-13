# SPDX-License-Identifier: Apache-2.0
"""Unit tests, race-checked 0-ULP Interpret parity, and TPU7x AOT contracts for Top-20 #15 + #20."""

from __future__ import annotations

import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

import numpy as np


def test_embed_gather_and_skip_post_ff_interpret_race_and_0ulp_parity():
    """Verify detect_races=True uninitialized_memory='nan' 0-ULP parity for #15 (embed_gather & w8 skip_post_ff=True vs embed_l0_rpad)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        moe_to_attn_chip_sharded_bridge_jax,
    )
    from sglang_tpu.muse_megakernel.decode import embed_l0_rpad_kernel as emdl0

    ws = 8
    cpus = jax.devices("cpu")
    assert len(cpus) >= ws, f"Need >= {ws} CPU devices, got {len(cpus)}"
    mesh = Mesh(np.array(cpus[:ws]), ("model",))
    rng = np.random.default_rng(20261215)
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    B, H, post_c, qkv_c, gate_c = 64, 8192, 4096, 1280, 1024

    def _put(arr, dt, ps=P()):
        return jax.device_put(jnp.asarray(arr, dt), NamedSharding(mesh, ps))

    with jax.set_mesh(mesh):
        def _gen_sharded():
            rk = jax.lax.axis_index("model").astype(jnp.int32)
            ks = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(20261215), rk), 4)
            emb = jax.random.normal(ks[0], (16, H), jnp.bfloat16) * jnp.bfloat16(0.2)
            l0wq = jax.random.normal(ks[1], (H, qkv_c), jnp.bfloat16).astype(jnp.float8_e4m3fn)
            l0wg = jax.random.normal(ks[2], (H, gate_c), jnp.bfloat16).astype(jnp.float8_e4m3fn)
            wpo = (jax.random.normal(ks[3], (4096, post_c), jnp.bfloat16) * jnp.bfloat16(0.1)).astype(jnp.float8_e4m3fn)
            return emb, l0wq, l0wg, wpo

        emb_w, l0_wq, l0_wg, wpost0 = jax.jit(
            jax.shard_map(_gen_sharded, mesh=mesh, in_specs=(), out_specs=(P("model"),) * 4, check_vma=False)
        )()

    ids = _put(rng.integers(0, ws * 16, size=(B,), dtype=np.int32), jnp.int32, P())
    l0_ing = _put(rng.uniform(0.5, 1.5, (H,)).astype(np.float32), jnp.float32, P())
    l0_sq = _put(np.full((qkv_c,), 0.02, np.float32), jnp.float32, P())
    l0_sg = _put(np.full((gate_c,), 0.02, np.float32), jnp.float32, P())
    kv_swa0 = _put(rng.normal(0, 0.2, (16, 256, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn, P())
    kvl = _put(np.full((B,), 16, np.int32), jnp.int32, P())
    pgs = _put(np.arange(B * 2, dtype=np.int32) % 12, jnp.int32, P())
    cq = _put(np.arange(B + 1, dtype=np.int32), jnp.int32, P())
    ckv = _put(np.arange(B + 1, dtype=np.int32) * 1024, jnp.int32, P())
    dist = _put(np.array([B, B, B], dtype=np.int32), jnp.int32, P())
    cs = _put(np.ones((B, 2, 128), np.float32), jnp.float32, P())
    rm_str = "tp8,w8,batchfull,g4k,foldcol,batch2,batch4,swanoz,noquest"
    sm_sc = float(64.0 ** -0.5)
    base_env = {
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_KV_PACK_BD4": "0",
        "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "0",
        "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
        "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
    }

    buf = io.StringIO()
    with mock.patch.dict(os.environ, base_env), jax.set_mesh(mesh), redirect_stdout(buf), redirect_stderr(buf):
        st_eg = jax.jit(jax.shard_map(
            lambda ids_i, embw_i: emdl0.embed_gather_chip_sharded_jax(ids_i, embw_i, world_size=ws, embed_eps=1e-5, interpret=ip),
            mesh=mesh, in_specs=(P(), P("model")), out_specs=P("model"), check_vma=False,
        ))(ids, emb_w)
        st_el0, _, kv0_el0 = jax.jit(jax.shard_map(
            lambda ids_i, embw_i, ing_i, wq0, sq0, wg0, sg0, kv0_r, kvl_i, pgs_v, cq_v, ckv_v, dt_v, cs_v: emdl0.embed_l0_rpad_chip_sharded_jax(
                ids_i, embw_i, ing_i, wq0, sq0, wg0, sg0, kv0_r, kvl_i, pgs_v, cq_v, ckv_v, dt_v,
                cos_sin_step=cs_v, world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=0.1, v_scale=0.1,
                rpa_sm_scale=sm_sc, rpa_sliding_window=2047, rpa_k_scale=0.1, rpa_v_scale=0.1,
                rpa_out_norm_eps=1e-5, rpa_mode_str=rm_str, kv_pack_dense2=True, kv_pack_bd4=False,
                skip_kv_write=True, allow_large_b=False, interpret=ip,
            ),
            mesh=mesh, in_specs=(P(), P("model"), P(), P("model"), P(), P("model")) + (P(),) * 8,
            out_specs=(P("model"), P("model"), P("model")), check_vma=False,
        ))(ids, emb_w, l0_ing, l0_wq, l0_sq, l0_wg, l0_sg, kv_swa0, kvl, pgs, cq, ckv, dist, cs)
        st_w8, _, kv_w8, _ = jax.jit(jax.shard_map(
            lambda st_i, wpo0, ing_i, wq0, sq0, wg0, sg0, cs_v: moe_to_attn_chip_sharded_bridge_jax(
                st_i, jnp.zeros((B // ws, 4096), jnp.bfloat16), wpo0, jnp.ones((post_c,), jnp.float32),
                jnp.ones((H,), jnp.float32), jnp.ones((H,), jnp.float32), jnp.zeros((H,), jnp.float32), ing_i,
                wq0, sq0, wg0, sg0, cs_v, world_size=ws, sharded_moe_in=True, fuse_qkv_epi=True,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=0.1, v_scale=0.1, skip_post_ff=True, interpret=True,
            ),
            mesh=mesh, in_specs=(P("model"), P("model"), P(), P("model"), P(), P("model"), P(), P()),
            out_specs=(P("model"),) * 4, check_vma=False,
        ))(st_eg, wpost0, l0_ing, l0_wq, l0_sq, l0_wg, l0_sg, cs)
        jax.block_until_ready((st_eg, st_el0, kv0_el0, st_w8, kv_w8))

    log_txt = buf.getvalue().lower()
    assert "race detected" not in log_txt and "uninitialized" not in log_txt, log_txt
    for sa, sb, sc in zip(st_eg.addressable_shards, st_el0.addressable_shards, st_w8.addressable_shards):
        xa, xb, xc = np.asarray(sa.data).view(np.uint32), np.asarray(sb.data).view(np.uint32), np.asarray(sc.data).view(np.uint32)
        assert np.all(np.isfinite(np.asarray(sa.data)))
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(xa, xc)
    for sa, sb in zip(kv0_el0.addressable_shards, kv_w8.addressable_shards):
        np.testing.assert_array_equal(np.asarray(sa.data).view(np.uint8), np.asarray(sb.data).view(np.uint8))

    # Verify r_pair > 32 (TP=8 B=256, r_pair=64) embed_gather fast path (1024-col + emb_3d_buf lo_sq) is 0-ULP & race-free
    B2 = 256
    ids2 = _put(rng.integers(0, ws * 16, size=(B2,), dtype=np.int32), jnp.int32, P())
    kvl2 = _put(np.full((B2,), 16, np.int32), jnp.int32, P())
    pgs2 = _put(np.arange(B2 * 2, dtype=np.int32) % 12, jnp.int32, P())
    cq2 = _put(np.arange(B2 + 1, dtype=np.int32), jnp.int32, P())
    ckv2 = _put(np.arange(B2 + 1, dtype=np.int32) * 1024, jnp.int32, P())
    dist2 = _put(np.array([B2, B2, B2], dtype=np.int32), jnp.int32, P())
    cs2 = _put(np.ones((B2, 2, 128), np.float32), jnp.float32, P())
    buf2 = io.StringIO()
    with mock.patch.dict(os.environ, base_env), jax.set_mesh(mesh), redirect_stdout(buf2), redirect_stderr(buf2):
        st_eg2 = jax.jit(jax.shard_map(
            lambda ids_i, embw_i: emdl0.embed_gather_chip_sharded_jax(ids_i, embw_i, world_size=ws, embed_eps=1e-5, interpret=ip),
            mesh=mesh, in_specs=(P(), P("model")), out_specs=P("model"), check_vma=False,
        ))(ids2, emb_w)
        st_el02, _, _ = jax.jit(jax.shard_map(
            lambda ids_i, embw_i, ing_i, wq0, sq0, wg0, sg0, kv0_r, kvl_i, pgs_v, cq_v, ckv_v, dt_v, cs_v: emdl0.embed_l0_rpad_chip_sharded_jax(
                ids_i, embw_i, ing_i, wq0, sq0, wg0, sg0, kv0_r, kvl_i, pgs_v, cq_v, ckv_v, dt_v,
                cos_sin_step=cs_v, world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=0.1, v_scale=0.1,
                rpa_sm_scale=sm_sc, rpa_sliding_window=2047, rpa_k_scale=0.1, rpa_v_scale=0.1,
                rpa_out_norm_eps=1e-5, rpa_mode_str=rm_str, kv_pack_dense2=True, kv_pack_bd4=False,
                skip_kv_write=True, allow_large_b=True, interpret=ip,
            ),
            mesh=mesh, in_specs=(P(), P("model"), P(), P("model"), P(), P("model")) + (P(),) * 8,
            out_specs=(P("model"), P("model"), P("model")), check_vma=False,
        ))(ids2, emb_w, l0_ing, l0_wq, l0_sq, l0_wg, l0_sg, kv_swa0, kvl2, pgs2, cq2, ckv2, dist2, cs2)
        jax.block_until_ready((st_eg2, st_el02))
    log2 = buf2.getvalue().lower()
    assert "race detected" not in log2 and "uninitialized" not in log2, log2
    for sa, sb in zip(st_eg2.addressable_shards, st_el02.addressable_shards):
        assert np.all(np.isfinite(np.asarray(sa.data)))
        np.testing.assert_array_equal(np.asarray(sa.data).view(np.uint32), np.asarray(sb.data).view(np.uint32))
    jax.clear_caches()
    gc.collect()


def test_kn_l0_first_tpu7x_aot_and_guards():
    """Verify TPU7x AOT contracts for K=63 (l0_attn_first=True + final_norm_only_last=True), guards, and +0.0KB k62 invariance."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
        embed_l0_rpad_kernel as emdl0,
    )

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    assert len(tpu8) >= 8, len(tpu8)
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    assert len(tpu16) >= 16, len(tpu16)
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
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

    def _run_kn(tp: int, B_w: int, pps_f: int, *, K_vecs: int = 63, l0_first: bool = True, lhs_fp8: bool = False, compile_aot: bool = True):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        rm = ("tp16," if bd4 else "") + "w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz,noquest"
        e_loc, n_rep, phys = 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        r_pair = B_w // (tp // 2)
        k_moe = (K_vecs - 1) if l0_first else K_vecs
        k_attn = k_moe if l0_first else max(1, K_vecs - 1)
        wo_shape = (k_moe, 8192, 4096) if (B_w >= 256 and r_pair >= 16) else (k_moe, o_in, 8192)
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        raw_args = [
            s((k_attn, 4), jnp.int32), s((r_pair, 8192), jnp.float32),
            *([] if l0_first else [s((B_w, o_in), jnp.bfloat16)]),
            s((B_w,), jnp.int32), s((B_w * pps_f,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((k_moe, 8192, 2048), jnp.float8_e4m3fn),
            s((k_moe, 8192, 256), jnp.bfloat16),
            s((k_moe, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((k_moe, e_loc, 8, 8192), jnp.bfloat16),
            s((k_moe, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((k_moe, e_loc, 8, 4096), jnp.bfloat16),
            s((k_moe, 4096, 4096), jnp.float8_e4m3fn), s((k_attn, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_attn, 8192, gate_c), jnp.float8_e4m3fn),
            s((K_vecs, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((k_moe, 4), jnp.float32),
            s((k_moe, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((k_moe, n_rep, 8, 8192), jnp.bfloat16),
            s((k_moe, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((k_moe, n_rep, 8, 4096), jnp.bfloat16),
            s((k_moe, 4, tp * n_rep), jnp.int32),
        ]
        env_case = {
            **base_env,
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if lhs_fp8 else "0",
            **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if lhs_fp8 else {}),
        }
        seen_pc, seen_names = [], []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
                seen_names.append(pkw.get("name", ""))
            return orig_pc(fn, *pa, **pkw)

        off = 0 if l0_first else 1
        im_kb = 0.0
        with mock.patch.dict(os.environ, env_case), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            lowered = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[1], (None if l0_first else a[2]), a[0], a[2 + off], a[3 + off], a[4 + off],
                        a[5 + off], a[6 + off], a[7 + off], a[8 + off],
                        a[9 + off], a[10 + off], a[11 + off], a[12 + off], a[13 + off], a[14 + off], a[15 + off],
                        a[16 + off], a[17 + off], a[18 + off], a[19 + off], a[20 + off], a[21 + off],
                        cos_sin_step=a[22 + off], free_params_stack=a[23 + off],
                        rep_w1_stack=a[24 + off], rep_s1_stack=a[25 + off], rep_w2_stack=a[26 + off], rep_s2_stack=a[27 + off],
                        replica_meta_stack=a[28 + off], k_summary_full=None,
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                        kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                        replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=(B_w >= 128),
                        final_norm_only_last=True, final_eps=1e-6, final_scale_input=True,
                        l0_attn_first=l0_first,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                )
            ).lower(*sh)
            assert lowered.out_info[0].shape == (B_w, 8192) and lowered.out_info[0].dtype == jnp.bfloat16
            assert lowered.out_info[1].shape == (K_vecs - 1, B_w, 1, 4, 128)
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], seen_names[0], im_kb

    # Guards: k_layers < 3 rejected for l0_attn_first + final_norm_only_last
    raised = False
    try:
        _run_kn(8, 64, 4, K_vecs=2, l0_first=True, compile_aot=False)
    except ValueError:
        raised = True
    assert raised

    # Guard: invalid embed_gather_chip_sharded_jax shapes rejected cleanly
    raised_eg = False
    try:
        emdl0.embed_gather_chip_sharded_jax(s((16,), jnp.int32), s((32, 8192), jnp.bfloat16), world_size=8)
    except ValueError:
        raised_eg = True
    assert raised_eg

    # Real K=63 (62 decoder layers + model.norm) AOT contracts + K=62 backward-compat guard
    for tp_i, B_i, pps_i, fp8_v, l0f, k_v, im_cap, exp_bypass in (
        (8,  64,  64, False, True,  63, 4700.0, False),
        (8,  128, 64, True,  True,  63, 5400.0, False),
        (8,  384, 8,  True,  True,  63, 6650.0, False),
        (16, 64,  64, False, True,  63, 4950.0, False),
        (16, 256, 8,  True,  True,  63, 5800.0, False),
        (16, 256, 64, True,  True,  63, 5300.0, True),
        (16, 384, 8,  True,  True,  63, 6200.0, False),
        (16, 384, 64, True,  True,  63, 5950.0, True),
        (16, 512, 8,  True,  True,  63, 6250.0, False),
        (8,  384, 8,  True,  False, 62, 6650.0, False),
    ):
        kw, nm, im = _run_kn(tp_i, B_i, pps_i, K_vecs=k_v, l0_first=l0f, lhs_fp8=fp8_v, compile_aot=True)
        assert kw["l0_attn_first"] is l0f and kw["final_norm_only_last"] is True
        assert kw["l0_bypass_swa_gears"] is exp_bypass, (tp_i, B_i, pps_i, kw.get("l0_bypass_swa_gears"))
        assert ("_l0_" in nm) == l0f, (l0f, nm)
        assert im <= im_cap, (tp_i, B_i, l0f, im, im_cap)

    # embed_gather AOT contract
    with jax.set_mesh(mesh8):
        eg_low = jax.jit(
            jax.shard_map(
                lambda ids_i, ew_i: emdl0.embed_gather_chip_sharded_jax(ids_i, ew_i, world_size=8, embed_eps=1e-5),
                mesh=mesh8, in_specs=(P(), P("model", None)), out_specs=P("model"), check_vma=False,
            )
        ).lower(
            s((384,), jnp.int32, sharding=NamedSharding(mesh8, P())),
            s((131072, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P("model", None))),
        )
        assert eg_low.out_info.shape == (8 * 96, 8192)
        eg_comp = eg_low.compile()
        assert eg_comp.memory_analysis().generated_code_size_in_bytes > 0
        del eg_comp

    # Regression check: attn_to_moe_chip_sharded_bridge_jax lowers cleanly without unbound globals
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        attn_to_moe_chip_sharded_bridge_jax,
    )

    with jax.set_mesh(mesh8):
        b1_low = jax.jit(
            jax.shard_map(
                lambda sc, g, wo, ws_v, pa, pb, pg, wp, wps, wr, peg: attn_to_moe_chip_sharded_bridge_jax(
                    sc, g, wo, ws_v, pa, pb, pg, wp, wps, wr, peg, world_size=8,
                ),
                mesh=mesh8, in_specs=(P(),) * 11, out_specs=(P(), P(), P()), check_vma=False,
            )
        ).lower(
            s((16, 8192), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((64, 1024), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
            s((1024, 8192), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P())),
            s((8192,), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((8192,), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((8192,), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((8192,), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((8192, 2048), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P())),
            s((2048,), jnp.float32, sharding=NamedSharding(mesh8, P())),
            s((8192, 256), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
            s((4096,), jnp.float32, sharding=NamedSharding(mesh8, P())),
        )
        assert b1_low.out_info[0].shape == (16, 8192)


def test_ops_muse_spark_l0_first_wiring_and_20():
    """Verify b1_moe_ops (#15 _l0 op & <=37 args), muse_spark (#15 wiring + #20 HOST_MAT buffers), and #20 ForwardBatch alias."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. #20 ForwardBatch.set_local_num_token_non_padded zero-op rank_offset == 0 alias vs non-zero offset
    empty = torch.empty(0, dtype=torch.int32)
    with get_parallel().override(attn_dp_enabled=False, attn_tp_size=8, attn_tp_rank=0):
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE, batch_size=64, input_ids=empty,
            req_pool_indices=empty, seq_lens=empty, out_cache_loc=empty, seq_lens_sum=0,
        )
        fb.global_num_tokens_cpu = [64]
        g_t = torch.tensor(64, dtype=torch.int32)
        fb.global_num_token_non_padded = g_t
        fb.global_num_token_non_padded_cpu = 64
        fb.set_local_num_token_non_padded(sharded=False)
        assert fb.num_token_non_padded is g_t
    with get_parallel().override(attn_dp_enabled=False, attn_tp_size=4, attn_tp_rank=1):
        fb_tp = ForwardBatch(
            forward_mode=ForwardMode.DECODE, batch_size=64, input_ids=empty,
            req_pool_indices=empty, seq_lens=empty, out_cache_loc=empty, seq_lens_sum=0,
        )
        fb_tp.global_num_tokens_cpu = [64]
        fb_tp.global_num_token_non_padded = torch.tensor(20, dtype=torch.int32)
        fb_tp.global_num_token_non_padded_cpu = 20
        fb_tp.set_local_num_token_non_padded(sharded=True)
        assert fb_tp.num_token_non_padded is not fb_tp.global_num_token_non_padded
        assert int(fb_tp.num_token_non_padded.item()) == 4

    # 2. b1_moe_ops: get_embed_gather_chip_sharded_op, _l0 schema omits gated_attn & <=37 args even w/ lmh, prewarm include_l0_first_kn
    exported: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._EMBED_GATHER_CHIP_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._EMBED_L0_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda nm, ws, tn, ss, n_out, fn: exported.append((nm, ws, tn, len(tn) + len(ss), n_out)) or (nm, n_out),
        ),
    ):
        eg_op = b1_moe_ops.get_embed_gather_chip_sharded_op(8)
        assert eg_op[0] == "sglang_tpu_pallas::muse_w132_embed_gather_tp8" and eg_op[1] == 1
        op_l0 = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            rpa_mode_str_swa="w8",
            kv_pack_dense2=True,
            final_norm_only_last=True,
            final_eps=1e-6,
            final_scale_input=True,
            lm_head_argmax_cfg=(16384, 131072, 131072, 131072, 1.0, 1024, True),
            l0_attn_first=True,
        )
        assert "gated_attn" not in exported[-1][2] and exported[-1][3] <= 37
        assert "_l0_" in exported[-1][0] and exported[-1][4] == 3

        exported.clear()
        b1_moe_ops._EMBED_GATHER_CHIP_OPS.clear()
        sc = b1_moe_ops._K2_DEFAULT_SCALARS
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            8,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            include_l0_first_kn=True,
            step_c_configs=[(True, True, "w8", False, False)],
            step_c_kn_configs=[("w8", "w8", True, False, 2048, False, True, False, True, sc, True, 1e-6, True)],
        )
        kn_names = [e[0] for e in exported if "muse_w75_kn_rpad" in e[0]]
        assert len(kn_names) == 2 and any("_l0_" in n for n in kn_names) and any("_l0_" not in n for n in kn_names)
        assert any("sglang_tpu_pallas::muse_w132_embed_gather_tp8" == e[0] for e in exported)

    # 3. muse_spark: _prepare_decode_collective_bridges arms l0_attn_first=True when embed_tokens.weight present,
    #    keeps L0 wqkv/wgate buffers intact, and populates non-persistent _w76_kn_* HOST_MAT buffers.
    H_m, o_in_m, pre_m, post_m, qkv_m = 8192, 1024, 2048, 4096, 1280

    def _mk_lyr(lid: int, tp_v: int = 8):
        o_in_l, qkv_l = 8192 // tp_v, (640 if tp_v == 16 else 1280)
        lyr = object.__new__(MuseSparkDecoderLayer)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj)
        o_proj.__dict__.update(
            tp_size=tp_v, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False
        )
        sa = SimpleNamespace(
            o_proj=o_proj, rotary_emb=None, decode_attn_gate_fuse=True, decode_qkv_epilogue=True,
            norm_eps=1e-5, query_scale=1.0, q_size=1024, kv_size=128,
            prepare_w7_o_proj_fp8=lambda **_k: True, prepare_w7_qkv_gate_fp8=lambda **_k: True,
            attn=SimpleNamespace(
                layer_id=lid, sliding_window_size=(None if lid % 4 == 3 else 2047),
                scaling=0.125, k_scale_float=1.0, v_scale_float=1.0,
            ),
            _buffers={
                "_o_proj_w8k": torch.full((o_in_l, H_m), lid + 1, dtype=torch.int8),
                "_w7_wqkv_w8k": torch.full((H_m, qkv_l), lid + 2, dtype=torch.int8),
                "_w7_sqkv": torch.full((qkv_l,), 0.02, dtype=torch.float32),
                "_w7_wgate_w8k": torch.full((H_m, o_in_l), lid + 3, dtype=torch.int8),
                "_w7_sgate": torch.full((o_in_l,), 0.02, dtype=torch.float32),
            },
        )
        sa._o_proj_w8k = sa._buffers["_o_proj_w8k"]
        sa._o_proj_scale = torch.full((H_m,), 0.02, dtype=torch.float32)
        mlp = SimpleNamespace(
            experts=SimpleNamespace(), prepare_w7_moe_bridges=lambda **_k: True, router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            _fused_decode_mode="sparse", _fused_decode_op="mock", _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _fused_decode_batches=(64,), _fused_decode_num_replicas=0, _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles", _fused_decode_block=512,
            _free_params_for_batch=lambda _b: torch.ones((4,), dtype=torch.float32),
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32), _norm_2d=lambda: torch.ones((1, 4096), dtype=torch.float32),
            fuses_pre_gather=lambda _b, decode=False: False, fuses_post_gather=lambda _b, decode=False: False,
            _buffers={
                "_w8_wpre_pair_w8k": torch.zeros((H_m, pre_m), dtype=torch.int8),
                "_w8_spre_pair": torch.full((pre_m,), 0.02, dtype=torch.float32),
                "_w7_wrouter_km": torch.zeros((H_m, 256), dtype=torch.bfloat16),
                "_w7_wpost_w8k": torch.zeros((4096, post_m), dtype=torch.int8),
                "_w9_wpost_pair_w8k": torch.zeros((4096, post_m), dtype=torch.int8),
                "_w9_spost_pair": torch.full((post_m,), 0.02, dtype=torch.float32),
                "_decode_fp4_w1": torch.zeros((2, 16, 16), dtype=torch.int8),
                "_decode_fp4_s1": torch.zeros((2, 2, 16), dtype=torch.bfloat16),
                "_decode_fp4_w2": torch.zeros((2, 16, 16), dtype=torch.int8),
                "_decode_fp4_s2": torch.zeros((2, 2, 16), dtype=torch.bfloat16),
                "_fused_decode_free_params_b64": torch.ones((4,), dtype=torch.float32),
            },
        )
        lyr._decode_col_bridges = 3
        lyr._w9_b1_moe_b2_superkernel = True
        lyr._w8_bridge_qkv_epi = True
        lyr._parameters, lyr._buffers, lyr._non_persistent_buffers_set = {}, {}, set()
        lyr._modules = {
            "self_attn": sa, "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32)),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32)),
        }
        lyr._can_run_b1_moe_superkernel = lambda *_a, **_k: True
        return lyr

    m = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m.layers = [_mk_lyr(i) for i in range(8)]
    m.start_layer, m.end_layer = 0, 8
    m.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
    m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m._capture_slots_by_layer = {}
    m.embed_tokens = SimpleNamespace(weight=torch.zeros((32, H_m), dtype=torch.bfloat16), shard_indices=None)
    m.prefill_kernels = None
    gen = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen)
    gen.model = m
    gen.config = SimpleNamespace(hidden_size=H_m, rms_norm_eps=1e-5)
    gen.pp_group = m.pp_group

    seen_pw: dict = {}
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_KN": "1",
                "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp8,w8,shared64",
            },
            clear=False,
        ),
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=8),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=8, tp_rank=0, attn_dp_size=1)),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
        mock.patch.object(b1_moe_ops, "prewarm_b1_moe_superkernel_ops", side_effect=lambda *_a, **kw: seen_pw.update(kw)),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", return_value=None),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", return_value=None),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value="tp8,w8,shared64"),
        mock.patch("sglang_tpu.models.muse_spark._quest_step_c_top_k", return_value=0),
    ):
        gen._prepare_decode_collective_bridges(3)

    st = m._w75_step_c_kn_state
    assert st["l0_attn_first"] is True and st["final_norm_only_last"] is True
    assert st["w_qkv_stack"].shape[0] == 8 and st["w_gate_stack"].shape[0] == 8
    assert st["layer_meta_i32"].shape == (8, 4) and st["vecs_stack"].shape[0] == 9
    # Keep L0 weights intact for small-batch fallback while clearing layers >= 1
    assert isinstance(m.layers[0].self_attn._buffers["_w7_wqkv_w8k"], torch.Tensor)
    assert isinstance(m.layers[0].self_attn._buffers["_w7_wgate_w8k"], torch.Tensor)
    assert m.layers[1].self_attn._buffers["_w7_wqkv_w8k"] is None
    # Unified KV config sums to 8 (6 SWA + 2 Full) with n_ext=0 (+ n_ext=1 fallback)
    assert (6, 2, 0) in seen_pw["step_c_unified_configs"]
    assert seen_pw["include_l0_first_kn"] is True
    # #20 HOST_MAT buffers registered as non-persistent
    assert "_w76_kn_vecs_stack" in m._non_persistent_buffers_set
    assert "_w76_kn_layer_meta_i32" in m._non_persistent_buffers_set
    assert "_w76_kn_fp_stack_b64" in m._non_persistent_buffers_set

    # Positive TP=16 check: warm_tp==16 arms l0_attn_first=True with unified KV & HOST_MAT buffers
    m16 = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m16)
    m16.layers = [_mk_lyr(i, 16) for i in range(8)]
    m16.start_layer, m16.end_layer = 0, 8
    m16.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
    m16.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m16._capture_slots_by_layer = {}
    m16.embed_tokens = SimpleNamespace(weight=torch.zeros((32, H_m), dtype=torch.bfloat16), shard_indices=None)
    m16.prefill_kernels = None
    gen16 = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen16)
    gen16.model = m16
    gen16.config = gen.config
    gen16.pp_group = m16.pp_group
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": "1",
                "SGLANG_TPU_MUSE_DECODE_STEP_C_KN": "1",
                "SGLANG_TPU_MUSE_DECODE_FUSE_L61": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp16,w8,shared64",
            },
            clear=False,
        ),
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=16),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=16, tp_rank=0, attn_dp_size=1)),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
        mock.patch.object(b1_moe_ops, "prewarm_b1_moe_superkernel_ops"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", return_value=None),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", return_value=None),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value="tp16,w8,shared64"),
        mock.patch("sglang_tpu.models.muse_spark._quest_step_c_top_k", return_value=0),
    ):
        gen16._prepare_decode_collective_bridges(3)
    st16 = m16._w75_step_c_kn_state
    assert st16 is not None and st16["l0_attn_first"] is True and st16["final_norm_only_last"] is True
    assert st16["w_qkv_stack"].shape[0] == 8 and st16["w_gate_stack"].shape[0] == 8
    assert st16["layer_meta_i32"].shape == (8, 4) and st16["vecs_stack"].shape[0] == 9
    assert isinstance(m16.layers[0].self_attn._buffers["_w7_wqkv_w8k"], torch.Tensor)
    assert m16.layers[1].self_attn._buffers["_w7_wqkv_w8k"] is None


if __name__ == "__main__":
    test_ops_muse_spark_l0_first_wiring_and_20()
    test_embed_gather_and_skip_post_ff_interpret_race_and_0ulp_parity()
    test_kn_l0_first_tpu7x_aot_and_guards()
    print("ALL_W9_EMBED_L0_KN_PASS")
