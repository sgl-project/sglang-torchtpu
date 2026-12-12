# SPDX-License-Identifier: Apache-2.0
"""Unit tests + TPU7x K=62 AOT contracts for w130 (kn_k62_fnorm: fuse k2 + final_norm into kn)."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
from unittest import mock

import numpy as np


def test_w130_kn_fnorm_ops_and_muse_spark_wiring():
    """Verify b1_moe_ops (n_outputs=2, _fn tag, prewarm 10/13-tuple) and muse_spark (L61 vecs, K=N fnorm, uni_cfgs n_ext=1, forward final_hidden, fallback)."""
    import torch
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. b1_moe_ops: final_norm_only_last exports 2 outputs with _fn tag & distinct cache key,
    #    while default final_norm_only_last=False exports 3 outputs without _fn tag.
    exported: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda nm, ws, tn, ss, n_out, fn: exported.append((nm, ws, n_out)) or (nm, n_out),
        ),
    ):
        op_std = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(8, rpa_mode_str_swa="w8", kv_pack_dense2=True)
        op_fn = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            rpa_mode_str_swa="w8",
            kv_pack_dense2=True,
            final_norm_only_last=True,
            final_eps=1e-6,
            final_scale_input=True,
        )
        assert op_std != op_fn
        assert exported[0][2] == 3 and "_fn_" not in exported[0][0]
        assert exported[1][2] == 2 and "_fn_" in exported[1][0]

        # Prewarm supports BOTH legacy 10-tuple and new 13-tuple step_c_kn_configs.
        sc = b1_moe_ops._K2_DEFAULT_SCALARS
        exported.clear()
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            16,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            step_c_kn_configs=[
                ("tp16,w8", "tp16,w8", True, False, 2048, False, False, True, True, sc),
                ("tp16,w8", "tp16,w8", True, False, 2048, False, False, True, True, sc, True, 1e-6, True),
            ],
        )
        kn_exp = [e for e in exported if "muse_w75_kn_rpad" in e[0]]
        assert len(kn_exp) == 2, kn_exp
        assert kn_exp[0][2] == 3 and "_fn_" not in kn_exp[0][0]
        assert kn_exp[1][2] == 2 and "_fn_" in kn_exp[1][0]

    # 2. muse_spark: _prepare_decode_collective_bridges with STEP_C_KN=1 & K2=0 builds L61 vecs,
    #    arms K=8 fnorm with w_qkv/w_gate/layer_meta length 7, and prewarms unified KV with n_ext=1 (NO L61 double count!).
    H_m, o_in_m, pre_m, post_m, qkv_m = 8192, 1024, 2048, 4096, 1280

    def _mk_lyr(lid: int):
        lyr = object.__new__(MuseSparkDecoderLayer)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj)
        o_proj.__dict__.update(
            tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False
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
                "_o_proj_w8k": torch.full((o_in_m, H_m), lid + 1, dtype=torch.int8),
                "_w7_wqkv_w8k": torch.full((H_m, qkv_m), lid + 2, dtype=torch.int8),
                "_w7_sqkv": torch.full((qkv_m,), 0.02, dtype=torch.float32),
                "_w7_wgate_w8k": torch.full((H_m, o_in_m), lid + 3, dtype=torch.int8),
                "_w7_sgate": torch.full((o_in_m,), 0.02, dtype=torch.float32),
            },
        )
        sa._o_proj_w8k = sa._buffers["_o_proj_w8k"]
        sa._o_proj_scale = torch.full((H_m,), 0.02, dtype=torch.float32)
        mlp = SimpleNamespace(
            experts=SimpleNamespace(), prepare_w7_moe_bridges=lambda **_k: True, router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            _fused_decode_mode="sparse", _fused_decode_op="mock", _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _fused_decode_batches=(64,), _fused_decode_num_replicas=0, _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles", _fused_decode_block=512, _free_params_for_batch=lambda _b: None,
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
    m.embed_tokens = SimpleNamespace(weight=None, shard_indices=None)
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

    assert m._w75_step_c_kn_ready is True
    st = m._w75_step_c_kn_state
    assert st["k_layers"] == 8 and st["final_norm_only_last"] is True
    assert st["final_eps"] == 1e-6 and st["final_scale_input"] is True
    assert st["w_qkv_stack"].shape[0] == 7 and st["w_gate_stack"].shape[0] == 7
    assert st["layer_meta_i32"].shape == (7, 4) and st["vecs_stack"].shape[0] == 8
    assert "_w9_step_c_vecs_f32_chip" in m.layers[7]._buffers
    # step_c_unified_configs MUST sum to 8 (6 SWA + 2 Full) with n_ext=1 (NOT 9 / n_ext=2!)
    assert seen_pw.get("step_c_unified_configs") == ((6, 2, 1),), seen_pw.get("step_c_unified_configs")
    assert all(len(r) == 13 and r[10] is True and r[11] == 1e-6 and r[12] is True for r in seen_pw["step_c_kn_configs"])


def test_w130_kn_fnorm_k62_tpu7x_aot_and_guards():
    """Verify w130 K=62 final_norm_only_last=True TPU7x AOT (<4096KB IMEM targets, real K-1 w_qkv/w_gate/lm, TP16 1K cim=1, k_layers<2 guard)."""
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
        "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
        "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
        "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
        "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
        "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
    }

    def _run_kn_fn(tp: int, B_w: int, pps_f: int, *, K_tot: int = 62, lhs_fp8: bool = False, compile_aot: bool = True):
        bd4 = tp == 16
        mesh = mesh16 if bd4 else mesh8
        rm = ("tp16," if bd4 else "") + "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        e_loc, n_rep, phys = 256 // tp, 4, (128 if bd4 else 256)
        o_in, qkv_c, gate_c = 8192 // tp, (640 if bd4 else 1280), 8192 // tp
        r_pair = B_w // (tp // 2)
        wo_shape = (K_tot, 8192, 4096) if (B_w >= 256 and r_pair >= 16) else (K_tot, o_in, 8192)
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        k_m1 = max(1, K_tot - 1)
        raw_args = [
            s((k_m1, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((B_w, o_in), jnp.bfloat16),
            s((B_w,), jnp.int32), s((B_w * pps_f,), jnp.int32), s((B_w * pps_f,), jnp.int32),
            s((B_w + 1,), jnp.int32), s((B_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((K_tot, 8192, 2048), jnp.float8_e4m3fn),
            s((K_tot, 8192, 256), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 8192), jnp.bfloat16),
            s((K_tot, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, e_loc, 8, 4096), jnp.bfloat16),
            s((K_tot, 4096, 4096), jnp.float8_e4m3fn), s((k_m1, 8192, qkv_c), jnp.float8_e4m3fn),
            s((k_m1, 8192, gate_c), jnp.float8_e4m3fn),
            s((K_tot, 2, v_cols), jnp.float32), s((46, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((16, 580, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B_w, 2, 128), jnp.float32), s((K_tot, 4), jnp.float32),
            s((K_tot, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 8192), jnp.bfloat16),
            s((K_tot, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K_tot, n_rep, 8, 4096), jnp.bfloat16),
            s((K_tot, 4, tp * n_rep), jnp.int32),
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
        seen_names = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "rpa_cfg_swa" in fn.keywords:
                seen_pc.append(dict(fn.keywords))
                seen_names.append(pkw.get("name", ""))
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
                        replica_meta_stack=a[29], k_summary_full=None,
                        world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                        rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                        kv_pack_dense2=(not bd4), kv_pack_bd4=bd4,
                        replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=(B_w >= 128),
                        final_norm_only_last=True, final_eps=1e-6, final_scale_input=True,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
                )
            ).lower(*sh)
            assert lowered.out_info[0].shape == (B_w, 8192) and lowered.out_info[0].dtype == jnp.bfloat16
            assert lowered.out_info[1].shape == (k_m1, B_w, 1, 4, 128)
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], seen_names[0], im_kb

    # Guard: k_layers < 2 rejected cleanly
    raised = False
    try:
        _run_kn_fn(8, 64, 4, K_tot=1, compile_aot=False)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for final_norm_only_last with k_layers=1"

    # Real K=62 AOT contracts (2-scope & 3-scope, TP=8 & TP=16, including TP=16 B=512 1K cim=True!)
    for tp_i, B_i, pps_i, fp8_v, want_cim, im_cap in (
        (8,  32,  8,  False, False, 3900.0),
        (8,  64,  18, False, False, 4050.0),
        (8,  128, 18, True,  False, 4096.0),
        (8,  256, 18, True,  True,  4250.0),
        (8,  384, 18, True,  True,  4250.0),
        (8,  512, 4,  True,  False, 4200.0),
        (16, 64,  18, False, False, 4250.0),
        (16, 256, 18, True,  False, 4150.0),
        (16, 384, 18, True,  True,  4150.0),
        (16, 512, 4,  True,  True,  4400.0),
    ):
        kw, nm, im = _run_kn_fn(tp_i, B_i, pps_i, K_tot=62, lhs_fp8=fp8_v, compile_aot=True)
        assert kw["final_norm_only_last"] is True and kw["final_eps"] == 1e-6 and kw["final_scale_input"] is True
        assert "_fn_" in nm, nm
        assert kw["compact_imem"] is want_cim, (tp_i, B_i, pps_i, kw["compact_imem"])
        assert im <= im_cap, (tp_i, B_i, pps_i, im, im_cap)


def test_w130_kn_fnorm_interpret_race_and_0ulp_parity():
    """Verify race-checked NaN Interpret 0-ULP parity of compact_imem=True _ag_chip_sharded_half_col_xor1 + kn_fnorm lowering shapes."""
    import io
    from contextlib import redirect_stderr, redirect_stdout

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels.decode_collective_bridges_w8 import (
        _ag_chip_sharded_half_col_xor1,
    )

    ws, H = 8, 8192
    cpus = jax.devices("cpu")
    assert len(cpus) >= ws, f"Need >= {ws} CPU devices, got {len(cpus)}"
    mesh_cpu = Mesh(np.array(cpus[:ws]), ("model",))
    rng = np.random.default_rng(130062)
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    # Verify compact_imem=True vs compact_imem=False on _ag_chip_sharded_half_col_xor1 across r_pair in (8, 16, 32)
    # (exact epilogue path added to kn 2-scope & 3-scope final_norm_only_last=True): 0 races & strict 0-ULP!
    with mesh_cpu:
        ranks = jnp.arange(ws, dtype=jnp.int32)
        for r_pair in (8, 16, 32):
            rows = (ws // 2) * r_pair
            x_pair = jnp.asarray(rng.normal(0, 0.5, (ws * r_pair, H)).astype(np.float32), jnp.bfloat16)

            def _run_ag(use_cim: bool):
                def _local(rk_arr, xp):
                    me = rk_arr[0]
                    def _k(rk_r, pair_r, out_r, *sc):
                        m = rk_r[0]
                        if r_pair == 8:
                            ag3d, s_ici, r_ici, s_d2d, r_d2d = sc
                            _ag_chip_sharded_half_col_xor1(
                                pair_r, out_r, s_ici, r_ici, s_d2d, r_d2d,
                                me=m, world_size=ws, ag_3d_buf=ag3d,
                                r_pair_in=r_pair, copy_local_from_pair=True, compact_imem=use_cim,
                            )
                        else:
                            s_ici, r_ici, s_d2d, r_d2d = sc
                            _ag_chip_sharded_half_col_xor1(
                                pair_r, out_r, s_ici, r_ici, s_d2d, r_d2d,
                                me=m, world_size=ws, ag_3d_buf=None,
                                r_pair_in=r_pair, copy_local_from_pair=True, compact_imem=use_cim,
                            )
                    sc_shapes = (
                        (
                            pltpu.VMEM((ws // 2, 8, H // 2), jnp.bfloat16),
                            pltpu.SemaphoreType.DMA((5,)),
                            pltpu.SemaphoreType.DMA((5,)),
                            pltpu.SemaphoreType.DMA((1,)),
                            pltpu.SemaphoreType.DMA((1,)),
                        )
                        if r_pair == 8
                        else (
                            pltpu.SemaphoreType.DMA((5,)),
                            pltpu.SemaphoreType.DMA((5,)),
                            pltpu.SemaphoreType.DMA((1,)),
                            pltpu.SemaphoreType.DMA((1,)),
                        )
                    )
                    return pl.pallas_call(
                        _k,
                        out_shape=jax.ShapeDtypeStruct((rows, H), jnp.bfloat16),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=1,
                            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            grid=(1,),
                            scratch_shapes=sc_shapes,
                        ),
                        interpret=ip,
                    )(rk_arr, xp)
                return jax.shard_map(
                    _local, mesh=mesh_cpu, in_specs=(P("model"), P("model", None)), out_specs=P(), check_vma=False
                )(ranks, x_pair)

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                ref_o = _run_ag(False)
                new_o = _run_ag(True)
            assert "race" not in buf.getvalue().lower(), buf.getvalue()
            assert np.all(np.isfinite(np.asarray(new_o, dtype=np.float32)))
            np.testing.assert_array_equal(
                np.asarray(ref_o).view(np.uint16), np.asarray(new_o).view(np.uint16)
            )
    jax.clear_caches()
    gc.collect()
