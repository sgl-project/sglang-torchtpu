# SPDX-License-Identifier: Apache-2.0
"""Wave-9 AH-1 (`SGLANG_TPU_MUSE_DECODE_B512`) gating and TP=16 B=512 TPU7x AOT tests."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest


def test_ah1_decode_b512_env_gating_and_tp8_guards():
    """Verify SGLANG_TPU_MUSE_DECODE_B512 is default-OFF and strictly scoped to TP=16."""
    import jax
    import jax.numpy as jnp
    import torch

    from sglang_tpu import distributed_topk_pallas as dtp
    from sglang_tpu.decode_qkv_epilogue_tpu import (
        _effective_decode_qkv_max_tokens,
        can_use_muse_decode_qkv_epilogue,
    )
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import decode_collective_bridges_w8 as bw8
    from sglang_tpu.models.muse_spark import (
        _can_use_bridge_qkv_epi,
        _chip_sharded_decode_batches,
        _decode_bridge_max_tokens,
        _decode_max_tokens,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_op as fdo
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mk

    assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_B512.get()) is False
    assert _decode_max_tokens() == 256
    assert 512 not in fdo.supported_fuse_all_batches(16)
    assert 512 not in fdo.supported_fuse_all_batches(8)
    assert _chip_sharded_decode_batches(16, allow_b384=True, allow_b512=False) == (64, 128, 256, 384)
    assert _chip_sharded_decode_batches(
        16, allow_b384=True, allow_b512=False, superkernel=False, include_tp16_b128=True
    ) == (128, 256, 384)
    assert _chip_sharded_decode_batches(
        8, allow_b384=True, allow_b512=True, has_small_tp8_b32=True, superkernel=True
    ) == (32, 64, 128, 256, 384)

    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False))
    be_ok = SimpleNamespace(can_forward_decode_prepared=lambda _a, _fb: True)
    attn_tp16 = SimpleNamespace(q_size=512, kv_size=64, decode_qkv_epilogue=True, rotary_emb=None, attn=object())
    attn_tp8 = SimpleNamespace(q_size=1024, kv_size=128, decode_qkv_epilogue=True, rotary_emb=None, attn=object())

    with (
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_B512": "1", "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1"}),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=be_ok),
    ):
        assert _decode_max_tokens() == 512
        assert _decode_bridge_max_tokens() == 512
        assert _effective_decode_qkv_max_tokens() == 512
        assert 512 in fdo.supported_fuse_all_batches(16)
        assert 512 not in fdo.supported_fuse_all_batches(8)
        assert _chip_sharded_decode_batches(16, allow_b384=True, allow_b512=True) == (64, 128, 256, 384, 512)
        assert _can_use_bridge_qkv_epi(512, attn_tp16, None, fb) is True
        assert _can_use_bridge_qkv_epi(512, attn_tp8, None, fb) is False
        assert can_use_muse_decode_qkv_epilogue(
            torch.empty((512, 640), dtype=torch.bfloat16), None, attn_tp16, fb
        ) is True
        assert can_use_muse_decode_qkv_epilogue(
            torch.empty((512, 1280), dtype=torch.bfloat16), None, attn_tp8, fb
        ) is False

        with mock.patch.object(dtp, "_lm_head_supports_b512", return_value=True):
            assert dtp._max_fused_decode_rows(16) == 512
            assert dtp._max_fused_decode_rows(8) == 256
            assert dtp._lm_head_pad_bucket(400, 512) == 512
        with mock.patch.object(dtp, "_lm_head_supports_b512", return_value=False):
            assert dtp._max_fused_decode_rows(16) == 256
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_B384": "1"}),
            mock.patch.object(dtp, "_lm_head_supports_b512", return_value=True),
        ):
            assert dtp._max_fused_decode_rows(8) == 384

    # Native 2D FP8 L1+L2 plan at r_pair=64 (B=512 TP=16) and KV writer BD4-vs-D2 bounds.
    l1_s, l2_s, l2_i32 = mk._resolve_decode_fp8_bridge_plan(
        use_3scope=True,
        has_rpad=True,
        use_3d_x=True,
        r_pair=64,
        hidden=8192,
        final_norm_only=False,
        lhs_fp8_direct_gather=True,
    )
    assert l1_s == 0.0625 and l2_s == 0.03125 and l2_i32 is False
    assert mk._packed_kv_write_fallback_eligible(
        512, 512, (1, 4, 128), jnp.float8_e4m3fn, kv_pack_dense2=False, kv_pack_bd4=True
    ) is False
    assert mk._packed_kv_write_fallback_eligible(
        512, 512, (1, 4, 128), jnp.float8_e4m3fn, kv_pack_dense2=True, kv_pack_bd4=False
    ) is True

    # Safety guards: replicated L0 fallback (68.03M OOM) & TP=8 tok_sharded stay capped <= 384.
    with pytest.raises(ValueError, match="decode_vocab_embed_norm"):
        bw8.decode_vocab_embed_norm_jax(
            jax.ShapeDtypeStruct((512,), jnp.int32),
            jax.ShapeDtypeStruct((16384, 8192), jnp.bfloat16),
            world_size=16,
        )
    with pytest.raises(ValueError, match="decode_vocab_embed_tok_sharded"):
        bw8.decode_vocab_embed_tok_sharded_jax(
            jax.ShapeDtypeStruct((512,), jnp.int32),
            jax.ShapeDtypeStruct((16384, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            world_size=8,
        )


def test_ah1_tp16_b512_decode_pipeline_tpu7x_aot():
    """TPU7x (tpu7x:2x2x2) AOT compile across L0, K=60, K=2 fnorm, and Step-C KV write at B=512."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as bw8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mk,
        b1_moe_b2_kn_kernel as mkkn,
        embed_l0_rpad_kernel as l0k,
    )

    devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(devs, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct

    def _compile(fn, args, donate=()):
        def _w(*xs):
            res = fn(*xs)
            return res if isinstance(res, tuple) else (res,)

        tr = jax.jit(
            jax.shard_map(_w, mesh=mesh, in_specs=(P(),) * len(args), out_specs=P(), check_vma=False),
            donate_argnums=donate,
        ).trace(*args)
        comp = tr.lower(lowering_platforms=("tpu",)).compile()
        assert comp.memory_analysis().generated_code_size_in_bytes > 0
        return comp.memory_analysis()

    tp, B, r_pair, e_loc, o_in, qkv_c, gate_c, pps, n_rep, phys = 16, 512, 64, 16, 512, 640, 512, 32, 4, 128
    v_cols = (
        (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
        // 128
    ) * 128
    rm = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    n_pg = min(B * pps + 4, 4096)

    # 1. L0 fused & L0 chip-sharded fallback.
    l0_args = (
        s((B,), jnp.int32), s((16384, 8192), jnp.bfloat16), s((8192,), jnp.float32),
        s((8192, qkv_c), jnp.float8_e4m3fn), s((1, qkv_c), jnp.float32),
        s((8192, gate_c), jnp.float8_e4m3fn), s((1, gate_c), jnp.float32),
        s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B,), jnp.int32), s((B * pps,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
        s((B, 2, 128), jnp.float32),
    )
    _compile(
        lambda *a: l0k.embed_l0_rpad_chip_sharded_jax(
            *a[:13], cos_sin_step=a[13], world_size=tp, rpa_mode_str=rm, kv_pack_bd4=True, skip_kv_write=True, allow_large_b=True
        )[:2],
        l0_args,
    )
    _compile(
        lambda *a: bw8.decode_vocab_embed_chip_sharded_jax(a[0], a[1], a[2], world_size=tp),
        (s((B,), jnp.int32), s((16384, 8192), jnp.bfloat16), s((8192,), jnp.float32)),
    )

    # 2. K=60 (BD4, pps=32, lhs=1 statx & lhs=0 compact_imem) + guard outer_b2_nobar=False.
    K, k_swa, k_ful = 60, 45, 15
    args_kn = (
        s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
        s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
        s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
        s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
        s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
        s((K, 2, v_cols), jnp.float32), s((k_swa, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn), s((k_ful, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
        s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
        s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
        s((K, n_rep, 4), jnp.int32),
    )
    orig_pc = pl.pallas_call
    seen_kn = []

    def _spy_pc(*pa, **pkw):
        if pa and hasattr(pa[0], "keywords") and "outer_b2_nobar" in pa[0].keywords:
            kw = pa[0].keywords
            seen_kn.append((
                bool(kw.get("outer_b2_nobar")),
                bool(kw.get("compact_imem")),
                bool(kw.get("alias_b3_s1_in_w1")),
                bool(kw.get("pg_ful_in_hbm")),
            ))
        return orig_pc(*pa, **pkw)

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_KV_PACK_BD4": "1",
        "SGLANG_TPU_KV_PACK_DENSE2": "0",
    }
    for lhs, exp_ci in (("1", False), ("0", True)):
        seen_kn.clear()
        with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": lhs}), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc):
            comp_kn = _compile(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm, rpa_mode_str_ful=rm, kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                args_kn,
            )
        im_kb = comp_kn.generated_code_size_in_bytes / 1024.0
        assert seen_kn == [(False, exp_ci, True, True)], f"lhs={lhs}: {seen_kn}"
        if lhs == "0":
            assert im_kb < 4700.0, f"B=512 pps=32 expected no SMEM spill (<4700 KB IMEM), got {im_kb:.1f} KB"

    # 3. K=2 trailing L60+L61 (final_norm_only_b=True) + Step-C multi KV write.
    wo_sh = (8192, 4096)
    args_k2 = (
        s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
        s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
        s(wo_sh, jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
        s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
        s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
        s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
        s((v_cols,), jnp.float32), s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s(wo_sh, jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
        s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
        s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
        s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
        s((v_cols,), jnp.float32), s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B, 2, 128), jnp.float32), s((B * pps,), jnp.int32), s((3,), jnp.int32),
        s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
        s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
        s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
        s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
        s((4,), jnp.float32), s((4,), jnp.float32),
    )
    with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1"}):
        _compile(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                free_params_a=a[47], free_params_b=a[48],
                world_size=tp, has_rope_a=True, has_rope_b=False, final_norm_only_b=True,
                rpa_mode_str_a=rm, rpa_mode_str_b=rm, kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
            )[:2],
            args_k2,
        )

    args_kv = (
        s((K, B, 1, 4, 128), jnp.float8_e4m3fn),
        s((n_pg, k_swa, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B,), jnp.int32), s((B * pps,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
        s((K,), jnp.int32),
    )
    _compile(
        lambda *a: mk.write_decode_kv_multi_layer_jax(
            a[0], a[1], a[2], a[3], a[4], a[5], a[6],
            layer_ids=a[7], kv_pack_dense2=False, kv_pack_bd4=True,
        ),
        args_kv,
        donate=(1,),
    )


def test_ah1_k2_allow_large_b_and_tp8_b384():
    """Verify #15617/#15618: K=2 allow_large_b op plumbing and TP=8 B=384 use_tp2_wo."""
    import os
    from types import SimpleNamespace
    from unittest import mock

    import torch
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    op_names = []
    with mock.patch.object(
        b1_moe_ops, "_export_superkernel_op", side_effect=lambda name, *_a, **_kw: op_names.append(name) or (lambda *x: x)
    ):
        b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS.clear()
        op_sb = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(8, kv_pack_dense2=True, allow_large_b=False)
        op_lb = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(8, kv_pack_dense2=True, allow_large_b=True)
        op_nn = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(8, kv_pack_dense2=True)
        assert op_sb is not op_lb and op_sb is not op_nn and op_lb is not op_nn
        assert any("_sb" in n for n in op_names) and any("_lb" in n for n in op_names)

    # Verify MuseSparkTextModel._maybe_forward_step_c_k2 passes allow_large_b=True and selects _w9_wo_tp2_w8k at TP=8 B=384.
    seen_rpa_lb, seen_op_kw, seen_wo = [], [], []
    m = object.__new__(ms_mod.MuseSparkTextModel)
    m.norm = SimpleNamespace(eps=1e-5, scale_input=False)
    m.start_layer, m.end_layer = 0, 2
    m.pp_group = SimpleNamespace(is_last_rank=True)
    m._capture_slots_by_layer = set()
    m.__dict__["_w20_step_c_k2_chip_ready"] = True

    def _mk_sa(lid):
        return SimpleNamespace(
            o_proj=SimpleNamespace(tp_size=8),
            _w9_wo_tp2_w8k=torch.ones((1, 2), dtype=torch.int8),
            _o_proj_w8k=torch.zeros((1, 2), dtype=torch.int8),
            _w7_wqkv_w8k=torch.zeros((8192, 1280), dtype=torch.int8),
            _w7_wgate_w8k=torch.zeros((8192, 1024), dtype=torch.int8),
            rotary_emb=None,
            decode_attn_gate_fuse=True,
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=None, k_scale_float=1.0, v_scale_float=1.0),
        )

    def _mk_lyr(lid):
        lyr = object.__new__(ms_mod.MuseSparkDecoderLayer)
        lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
        lyr.__dict__["_w8_bridge_qkv_epi"] = True
        lyr._buffers = {"_w9_step_c_vecs_f32_chip": torch.zeros((2, 128))}
        lyr.input_layernorm = SimpleNamespace(eps=1e-5, scale_input=False)
        lyr.self_attn = _mk_sa(lid)
        lyr._can_run_b1_moe_superkernel = lambda *_a, **_kw: True
        lyr.mlp = SimpleNamespace(
            _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _w7_wrouter_km=torch.zeros((8192, 256), dtype=torch.bfloat16),
            _w8_wpre_pair_w8k=torch.zeros((8192, 4096), dtype=torch.int8),
            _w9_wpost_pair_w8k=torch.zeros((4096, 4096), dtype=torch.int8),
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
            _free_params_for_batch=lambda _b: None,
            experts=SimpleNamespace(
                w13_weight=torch.zeros((16, 1, 1), dtype=torch.uint8),
                w13_weight_scale=torch.zeros((16, 1, 1), dtype=torch.bfloat16),
                w2_weight=torch.zeros((16, 1, 1), dtype=torch.uint8),
                w2_weight_scale=torch.zeros((16, 1, 1), dtype=torch.bfloat16),
            ),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_block=512,
        )
        lyr._resolve_step_c_rpa_context = lambda *_a, **kw: (
            seen_rpa_lb.append(kw.get("allow_large_b"))
            or {
                "dense2": True, "bd4": False, "kv_layer_idx": None, "sw": None,
                "rpa_mode_str": "w8,batchfull", "page_indices": "PG", "distribution": "D",
                "kv_lens": "KVL", "cu_q_lens": "CQ", "cu_kv_lens": "CKV", "kv_cache": "KVC",
            }
        )
        return lyr

    m.layers = [_mk_lyr(0), _mk_lyr(1)]
    m._step_c_k2_scalar_cfg = lambda *_a, **_kw: tuple(0.0 for _ in range(16))

    def _fake_k2_op(_tp, **kw):
        seen_op_kw.append(kw.get("allow_large_b"))
        def _call(*args):
            seen_wo.append((int(args[8].sum().item()), int(args[21].sum().item())))
            return ("FINAL_H", "KV_A")
        return _call

    with (
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_B384": "1"}),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=True),
        mock.patch.object(ms_mod, "has_kn_weight", side_effect=lambda o, k: hasattr(o, k)),
        mock.patch.object(ms_mod, "resolve_kn_weight", side_effect=lambda o, k: getattr(o, k)),
        mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=_fake_k2_op),
    ):
        res = m._maybe_forward_step_c_k2(
            layer_idx=0, stream=torch.zeros((96, 8192)), carried_gated=torch.zeros((384, 1024)),
            forward_batch=SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True)),
            cos_sin_step=None, n_tok=384, replicated=False, pending_step_c_kv_writes=[],
        )
    assert res == ("FINAL_H", None)
    assert seen_rpa_lb == [True]
    assert seen_op_kw == [True]
    assert seen_wo == [(2, 2)]


def test_ah1_b512_non_chip_and_extend_guards_below_384():
    """Verify #15733 P0/P1 guards: no >384 fallback into <=384-capped bridges/AR/embed kernels."""
    import os
    from types import SimpleNamespace
    from unittest import mock

    import pytest
    import torch
    from sglang_tpu.kernels import decode_collective_bridges as b7_mod
    from sglang_tpu.kernels import decode_collective_bridges_w8 as bw8_mod
    from sglang_tpu.models import muse_spark as ms_mod

    env_b512 = {
        "SGLANG_TPU_MUSE_DECODE_B384": "1",
        "SGLANG_TPU_MUSE_DECODE_B512": "1",
        "SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS": "0",
    }

    with mock.patch.dict(os.environ, env_b512):
        # 1. MuseSparkAttention.forward: EXTEND 512 (weight.shape[0]==0) & DECODE 512 (use_l0_qkv_epi=False) skip get_fp8_dual_qkv_gate_op.
        attn = object.__new__(ms_mod.MuseSparkAttention)
        torch.nn.Module.__init__(attn)
        attn.q_size, attn.kv_size, attn.head_dim, attn.norm_eps, attn.query_scale = 256, 128, 128, 1e-5, 1.0
        attn.decode_qkv_epilogue = False
        attn.rotary_emb = None
        attn.__dict__["_w8_bridge_qkv_epi"] = False
        attn.qkv_proj = SimpleNamespace(weight=torch.empty((0, 0), dtype=torch.bfloat16))
        attn.attn = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("HIT_MATMUL_FALLBACK"))
        attn._buffers = {
            "_w7_wqkv_w8k": torch.zeros((64, 512), dtype=torch.bfloat16),
            "_w7_wgate_w8k": torch.zeros((64, 256), dtype=torch.bfloat16),
            "_w7_sqkv": torch.ones((512,), dtype=torch.float32),
            "_w7_sgate": torch.ones((256,), dtype=torch.float32),
        }
        with (
            mock.patch.object(ms_mod, "resolve_kn_weight", side_effect=lambda o, k: o._buffers[k]),
            mock.patch.object(b7_mod, "get_fp8_dual_qkv_gate_op", side_effect=AssertionError("SHOULD_NOT_CALL_DUAL_QKV_GATE")),
        ):
            for mode in (ms_mod.ForwardMode.EXTEND, ms_mod.ForwardMode.DECODE):
                fb = SimpleNamespace(forward_mode=mode)
                with pytest.raises(RuntimeError, match="HIT_MATMUL_FALLBACK"):
                    attn.forward(
                        torch.zeros((512,), dtype=torch.int32),
                        torch.zeros((512, 64), dtype=torch.bfloat16),
                        fb,
                    )

        # 2. _active_fused_o_proj_ar_mode & _active_w7_bridges cap non-chip/TP=8 >384 cleanly.
        lyr = object.__new__(ms_mod.MuseSparkDecoderLayer)
        o_proj_tp8 = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj_tp8)
        o_proj_tp8.__dict__.update(
            tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False, output_size=8192
        )
        lyr.__dict__["_decode_fused_o_proj_ar"] = 2
        lyr.__dict__["_decode_col_bridges"] = 5
        lyr.self_attn = SimpleNamespace(o_proj=o_proj_tp8)
        lyr.mlp = SimpleNamespace(tp_size=8, _buffers={"_w7_wpre_w8k": torch.empty(0), "_w7_wpost_w8k": torch.empty(0)})
        fb_dec = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE)
        assert lyr._active_fused_o_proj_ar_mode(512, fb_dec) == 0
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "8"}):
            assert lyr._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=None, next_layer_attn=None, sharded_stream=True) == (0, 0)
        o_proj_tp16 = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj_tp16)
        o_proj_tp16.__dict__.update(
            tp_size=16, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False, output_size=8192
        )
        lyr.self_attn.o_proj = o_proj_tp16
        lyr.mlp.tp_size = 16
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "16"}):
            assert lyr._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=None, next_layer_attn=None, sharded_stream=False) == (0, 0)

        # 3. MuseSparkTextModel.forward: can_pallas_embed=True & n_tok_in in (400, 512) without chip_sharded_relay skips decode_vocab_embed_norm.
        tm = object.__new__(ms_mod.MuseSparkTextModel)
        tm.prefill_kernels = None
        tm.layers_to_capture = []
        tm._capture_slots_by_layer = set()
        tm.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        tm.start_layer, tm.end_layer = 0, 2
        tm.layers = [SimpleNamespace(self_attn=SimpleNamespace(decode_qkv_epilogue=False, rotary_emb=None))]
        tm.rotary_emb = None
        tm.config = SimpleNamespace(rms_norm_eps=1e-5)
        tm.__dict__["_decode_col_bridges"] = 0
        tm.__dict__["_w8_pallas_embed_tp"] = 16
        tm.__dict__["_w8_pallas_embed_enabled"] = True
        tm.embed_tokens = lambda _ids: (_ for _ in ()).throw(RuntimeError("HIT_EMBED_TOKENS"))
        with mock.patch.object(bw8_mod, "get_decode_vocab_embed_norm_op", side_effect=AssertionError("SHOULD_NOT_CALL_NORM_OP")):
            for n_tok in (400, 512):
                with pytest.raises(RuntimeError, match="HIT_EMBED_TOKENS"):
                    tm.forward(torch.zeros((n_tok,), dtype=torch.int32), torch.zeros((n_tok,), dtype=torch.int32), fb_dec)
