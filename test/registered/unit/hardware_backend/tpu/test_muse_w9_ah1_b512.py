# SPDX-License-Identifier: Apache-2.0
"""Wave-9 AH-1 / AN-3 (`SGLANG_TPU_MUSE_DECODE_B512`) gating and TP=8 / TP=16 B=512 TPU7x AOT tests."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest


def test_ah1_decode_b512_env_gating_and_tp8_guards():
    """Verify SGLANG_TPU_MUSE_DECODE_B512 is default-OFF and unlocks TP in (8, 16) superkernels."""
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
        8, allow_b384=True, allow_b512=False, has_small_tp8_b32=True, superkernel=True
    ) == (32, 64, 128, 256, 384)
    assert _chip_sharded_decode_batches(
        8, allow_b384=True, allow_b512=True, has_small_tp8_b32=True, superkernel=True
    ) == (32, 64, 128, 256, 384, 512)
    assert _chip_sharded_decode_batches(
        8, allow_b384=True, allow_b512=True, has_small_tp8_b32=False, superkernel=True
    ) == (64, 128, 256, 384, 512)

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
        assert 512 in fdo.supported_fuse_all_batches(8)
        assert _chip_sharded_decode_batches(16, allow_b384=True, allow_b512=True) == (64, 128, 256, 384, 512)
        assert _can_use_bridge_qkv_epi(512, attn_tp16, None, fb) is True
        assert _can_use_bridge_qkv_epi(512, attn_tp8, None, fb) is True
        assert can_use_muse_decode_qkv_epilogue(
            torch.empty((512, 640), dtype=torch.bfloat16), None, attn_tp16, fb
        ) is True
        assert can_use_muse_decode_qkv_epilogue(
            torch.empty((512, 1280), dtype=torch.bfloat16), None, attn_tp8, fb
        ) is True

        with mock.patch.object(dtp, "_lm_head_supports_b512", return_value=True):
            assert dtp._max_fused_decode_rows(16) == 512
            assert dtp._max_fused_decode_rows(8) == 512
            assert dtp._lm_head_pad_bucket(400, 512) == 512
        with mock.patch.object(dtp, "_lm_head_supports_b512", return_value=False):
            assert dtp._max_fused_decode_rows(16) == 256
            assert dtp._max_fused_decode_rows(8) == 256
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_B512": "0", "SGLANG_TPU_MUSE_DECODE_B384": "1"}),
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
    ) is False

    # Safety guards: replicated L0 fallback (68.03M OOM) & unsupported tok_sharded shapes raise ValueError;
    # bridges-w73 unlocked world_size=8 rows=512 on decode_vocab_embed_tok_sharded_jax.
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
            world_size=16,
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

    # 2. K=60 (BD4, pps=32, lhs=1 statx & lhs=0 compact_imem) + AI-6 outer_b2_nobar=True.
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
        assert seen_kn == [(True, exp_ci, True, True)], f"lhs={lhs}: {seen_kn}"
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
            assert lyr._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=None, next_layer_attn=None, sharded_stream=False) == (0, 0)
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


def test_an3_tp8_b512_dispatch_and_tpu7x_aot():
    """Verify AN-3 TP=8 B=512 dispatch (L0, K=N, K=2 fnorm, MoE guard, LM head) + tpu7x:2x2x1 AOT."""
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import fp8_lm_head_fused as lmf
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
        b1_moe_ops,
        embed_l0_rpad_kernel as l0k,
    )

    fb_dec = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False))

    # 1. MuseSparkTextModel._maybe_forward_embed_l0_rpad / _maybe_forward_step_c_kn / _maybe_forward_step_c_k2 at TP=8 B=512.
    def _mk_sa(lid):
        w_qkv = torch.zeros((8192, 1280), dtype=torch.int8)
        w_gate = torch.zeros((8192, 1024), dtype=torch.int8)
        s_qkv = torch.ones((1280,), dtype=torch.float32)
        s_gate = torch.ones((1024,), dtype=torch.float32)
        return SimpleNamespace(
            o_proj=SimpleNamespace(tp_size=8),
            _w9_wo_tp2_w8k=torch.ones((1, 2), dtype=torch.int8),
            _o_proj_w8k=torch.zeros((1, 2), dtype=torch.int8),
            _w7_wqkv_w8k=w_qkv,
            _w7_wgate_w8k=w_gate,
            _w7_sqkv=s_qkv,
            _w7_sgate=s_gate,
            _buffers={"_w7_wqkv_w8k": w_qkv, "_w7_wgate_w8k": w_gate, "_w7_sqkv": s_qkv, "_w7_sgate": s_gate},
            rotary_emb=None,
            decode_attn_gate_fuse=True,
            decode_qkv_epilogue=True,
            norm_eps=1e-5,
            query_scale=1.0,
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=None, scaling=1.0, k_scale_float=1.0, v_scale_float=1.0),
        )

    def _mk_lyr(lid):
        lyr = object.__new__(ms_mod.MuseSparkDecoderLayer)
        lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
        lyr.__dict__["_w8_bridge_qkv_epi"] = True
        lyr._buffers = {"_w9_step_c_vecs_f32_chip": torch.zeros((2, 128))}
        lyr.input_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32))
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
                w13_weight=torch.zeros((32, 1, 1), dtype=torch.uint8),
                w13_weight_scale=torch.zeros((32, 1, 1), dtype=torch.bfloat16),
                w2_weight=torch.zeros((32, 1, 1), dtype=torch.uint8),
                w2_weight_scale=torch.zeros((32, 1, 1), dtype=torch.bfloat16),
            ),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_block=512,
        )
        lyr._resolve_step_c_rpa_context = lambda *_a, **_kw: {
            "dense2": True, "bd4": False, "kv_layer_idx": None, "sw": None,
            "rpa_mode_str": "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4", "page_indices": "PG", "distribution": torch.zeros((3,), dtype=torch.int32),
            "kv_lens": "KVL", "cu_q_lens": "CQ", "cu_kv_lens": "CKV", "kv_cache": "KVC",
        }
        return lyr

    m = object.__new__(ms_mod.MuseSparkTextModel)
    m.norm = SimpleNamespace(eps=1e-5, scale_input=False)
    m.start_layer, m.end_layer = 0, 2
    m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    m._capture_slots_by_layer = set()
    m.__dict__["_w18_fuse_l0_rpad_ready"] = True
    m.__dict__["_w20_step_c_k2_chip_ready"] = True
    m.config = SimpleNamespace(rms_norm_eps=1e-5)
    m.embed_tokens = SimpleNamespace(weight=torch.zeros((32, 8192), dtype=torch.bfloat16))
    m.layers = [_mk_lyr(0), _mk_lyr(1)]
    m._step_c_k2_scalar_cfg = lambda *_a, **_kw: tuple(0.0 for _ in range(16))

    seen_l0, seen_k2, seen_kn = [], [], []

    def _fake_l0_op(tp_arg, **kw):
        seen_l0.append((tp_arg, kw.get("kv_pack_dense2"), kw.get("kv_pack_bd4")))
        return lambda *_a: ("S0", "G0", "KV0")

    def _fake_k2_op(tp_arg, **kw):
        seen_k2.append((tp_arg, kw.get("allow_large_b"), kw.get("final_norm_only_b")))
        def _call(*args):
            seen_k2.append(("wo_sum", int(args[8].sum().item()), int(args[21].sum().item())))
            return ("FINAL_H", "KV_A")
        return _call

    def _fake_kn_op(tp_arg, **kw):
        seen_kn.append((tp_arg, kw.get("allow_large_b")))
        def _call(*args):
            seen_kn.append(("wo_stack_sum", int(args[11].sum().item())))
            return ("SN", "GN", "KVN")
        return _call

    m.__dict__["_w75_step_c_kn_ready"] = True
    m.__dict__["_w75_step_c_kn_state"] = {
        "tp": 8,
        "start_layer": 0,
        "k_layers": 1,
        "rank": torch.zeros((1,), dtype=torch.int32),
        "layer_meta_i32": torch.zeros((1, 4), dtype=torch.int32),
        "expected_meta_rows": ((1, 1, 1, 0),),
        "wo_stack": torch.zeros((1, 1, 2), dtype=torch.int8),
        "wo_tp2_stack": torch.ones((1, 1, 2), dtype=torch.int8),
        "w_pre_stack": torch.zeros((1, 1, 1)),
        "w_rtr_stack": torch.zeros((1, 1, 1)),
        "w1_stack": torch.zeros((1, 1, 1)),
        "s1_stack": torch.zeros((1, 1, 1)),
        "w2_stack": torch.zeros((1, 1, 1)),
        "s2_stack": torch.zeros((1, 1, 1)),
        "w_post_stack": torch.zeros((1, 1, 1)),
        "w_qkv_stack": torch.zeros((1, 1, 1)),
        "w_gate_stack": torch.zeros((1, 1, 1)),
        "vecs_stack": torch.zeros((1, 2, 128)),
        "rep_tail": (),
        "spec_slot_stack": None,
        "fp_stacks_by_b": None,
        "bf16_router": True,
        "num_replicas": 0,
        "has_spec_slot": False,
        "replica_cost_mode": "tiles",
        "has_free_params": False,
        "has_rope_any": False,
        "swa_has_rope": False,
        "ful_has_rope": False,
        "sw_swa": None,
        "rm_swa": "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
        "rm_ful_opts": ("tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",),
        "scalar_cfg": tuple(0.0 for _ in range(16)),
        "k_scale": 1.0,
        "v_scale": 1.0,
    }

    fake_be = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(kv_layer_bundle=torch.zeros((1, 1)), start_layer=0),
        forward_metadata=SimpleNamespace(decode_query_size=1, cu_q_lens="CQ", cu_kv_lens="CKV", distribution=torch.zeros((3,))),
        _decode_prepared_gated_op=object(),
        _kv_pack_dense2=True,
        _kv_pack_bd4=False,
        can_forward_decode_prepared=lambda *_a: True,
        _kv_lens=lambda _fb: torch.zeros((512,), dtype=torch.int32),
        _layer_page_indices=lambda *_a, **_kw: torch.zeros((512 * 8,), dtype=torch.int32),
        _layer_distribution=lambda **_kw: torch.zeros((3,), dtype=torch.int32),
    )

    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_B512": "1",
                "SGLANG_TPU_MUSE_DECODE_B384": "1",
                "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
            },
        ),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L0, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=True),
        mock.patch.object(ms_mod, "has_kn_weight", side_effect=lambda o, k: hasattr(o, k)),
        mock.patch.object(ms_mod, "resolve_kn_weight", side_effect=lambda o, k: getattr(o, k)),
        mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_be),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._fused_kv_operands",
            return_value=(torch.zeros((4, 256, 1, 4, 128), dtype=torch.float8_e4m3fn), None),
        ),
        mock.patch("sglang_tpu.kv_pool.TpuLayerMajorMHATokenToKVPool", type(fake_be.token_to_kv_pool)),
        mock.patch.object(b1_moe_ops, "get_embed_l0_rpad_chip_sharded_op", side_effect=_fake_l0_op),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=_fake_k2_op),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_kn_chip_sharded_op", side_effect=_fake_kn_op),
    ):
        assert m._maybe_forward_embed_l0_rpad(
            input_ids=torch.zeros((512,), dtype=torch.int32),
            positions=torch.zeros((512,), dtype=torch.int32),
            forward_batch=fb_dec, cos_sin_step=None, n_tok=512, tp=8, replicated=False, pending_step_c_kv_writes=[],
        ) == ("S0", "G0")
        assert m._maybe_forward_step_c_k2(
            layer_idx=0, stream=torch.zeros((128, 8192)), carried_gated=torch.zeros((512, 1024)),
            forward_batch=fb_dec, cos_sin_step=None, n_tok=512, replicated=False, pending_step_c_kv_writes=[],
        ) == ("FINAL_H", None)
        assert m._maybe_forward_step_c_kn(
            layer_idx=0, stream=torch.zeros((128, 8192)), carried_gated=torch.zeros((512, 1024)),
            forward_batch=fb_dec, cos_sin_step=None, n_tok=512, pending_step_c_kv_writes=[],
        ) == ("SN", "GN", 1)

    assert seen_l0 == [(8, True, False)]
    assert seen_k2 == [(8, True, True), ("wo_sum", 2, 2)]
    assert seen_kn == [(8, True), ("wo_stack_sum", 2)]

    # 1b. Non-Step-C _try_b1_moe_superkernel must refuse TP=8 B=512 (AN-3 falls back cleanly).
    with mock.patch.object(m.layers[0], "_can_run_b1_moe_superkernel", return_value=True):
        assert (
            m.layers[0]._try_b1_moe_superkernel(
                positions=torch.zeros((512,), dtype=torch.int32),
                stream=torch.zeros((64, 8192)),
                attn_input=None,
                forward_batch=fb_dec,
                n_tok=512,
                tp=8,
                b2_kind=3,
                is_dec_step=True,
                pa_alpha_arg=torch.zeros((1,)),
                pa_beta_arg=torch.zeros((1,)),
                pre_ff_gain=torch.zeros((1,)),
                pre_exp_gain=torch.zeros((1,)),
                cos_sin_step=None,
                cs_kw={},
                precomputed_qkv_gate=None,
                precomputed_prepared_qkvg=None,
                precomputed_gated=None,
                next_input_layernorm=None,
                next_layer_attn=None,
                final_layernorm=None,
            )
            is None
        )

    # 2. MuseSparkMoE.forward non-superkernel fallback at TP=8 B=512 avoids fused_decode_sparse ValueError.
    moe = object.__new__(ms_mod.MuseSparkMoE)
    torch.nn.Module.__init__(moe)
    moe.__dict__.update(
        tp_size=8, moe_tp_size=1, oneshot_gather=False, _manual_post_gather=False, _decode_fused_router=False,
        _fused_decode_mode="sparse", _fused_decode_batches=(32, 64, 128, 256, 384, 512),
        _fused_decode_sharded_op=object(), _fused_decode_op=lambda *_a: (_ for _ in ()).throw(AssertionError("NO_STANDALONE_512")),
        _eplb_num_replicas=0, _decode_allow_prefill_eplb=False, router_multiplier=1.0,
    )
    assert moe.can_return_sharded_moe_out(512, decode=True) is False
    moe.gate = lambda x: (torch.zeros((x.shape[0], 4)), None)
    moe.pre_expert_proj = lambda x: (x, None)
    moe.pre_expert_proj.weight = torch.empty((1, 1))
    moe.pre_expert_norm = lambda x: x
    moe._route_scaled_logits = lambda _lg, **_kw: SimpleNamespace(topk_weights=torch.ones((512, 1)), topk_ids=torch.zeros((512, 1), dtype=torch.int32))
    moe.experts = type("_Ex", (), {"handles_moe_reduction": True, "__call__": staticmethod(lambda _x, _tk: torch.zeros((512, 8192)))})()
    moe.post_expert_proj = lambda x: (x, None)
    moe.post_expert_proj.weight = torch.empty((1, 1))
    moe._combine_slots = lambda x, _w: x
    out_moe = moe.forward(torch.zeros((512, 8192), dtype=torch.bfloat16), torch.zeros((512, 8192), dtype=torch.float32), decode=True)
    assert out_moe.shape == (512, 8192)

    # 2b. MuseSparkDecoderLayer.forward(chip_sharded_stream=True) at TP=8 B=512 falls back cleanly through chip-sharded bridges.
    from sglang_tpu.kernels import decode_collective_bridges_w8 as bw8_mod

    o_proj_tp8 = object.__new__(ms_mod.RowParallelLinear)
    torch.nn.Module.__init__(o_proj_tp8)
    o_proj_tp8.__dict__.update(
        tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False, output_size=8192
    )
    lyr_fb = object.__new__(ms_mod.MuseSparkDecoderLayer)
    torch.nn.Module.__init__(lyr_fb)
    lyr_fb.__dict__.update(_decode_col_bridges=3, _w9_b1_moe_b2_superkernel=True, _w8_bridge_qkv_epi=False)
    lyr_fb.self_attn = type("_SA", (SimpleNamespace,), {"__call__": lambda _s, *_a, **_kw: "GATED_OUT"})(
        o_proj=o_proj_tp8,
        _o_proj_w8k=torch.zeros((1, 2), dtype=torch.int8),
        _o_proj_scale=torch.ones((1,), dtype=torch.float32),
        _buffers={"_o_proj_w8k": torch.zeros((1, 2), dtype=torch.int8)},
    )
    seen_fb = []
    def _fb_mlp(_hidden, _router, **kw):
        seen_fb.append(("mlp", kw.get("return_sharded_moe_out"), kw.get("precomputed_moe_inputs")))
        return torch.zeros((512, 4096), dtype=torch.bfloat16)

    lyr_fb.mlp = type("_MLP", (SimpleNamespace,), {"__call__": staticmethod(_fb_mlp)})(
        tp_size=8,
        _buffers={
            "_w7_wpre_w8k": torch.empty(0),
            "_w7_wpost_w8k": torch.empty(0),
            "_w7_spost": torch.ones((4096,), dtype=torch.float32),
            "_w8_wpre_pair_w8k": torch.zeros((8192, 4096), dtype=torch.int8),
            "_w8_spre_pair": torch.ones((4096,), dtype=torch.float32),
            "_w9_wpost_pair_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
            "_w9_spost_pair": torch.ones((4096,), dtype=torch.float32),
        },
        _w7_wrouter_km=torch.zeros((8192, 256), dtype=torch.bfloat16),
        _w8_wpre_pair_w8k=torch.zeros((8192, 4096), dtype=torch.int8),
        _w9_wpost_pair_w8k=torch.zeros((4096, 4096), dtype=torch.int8),
        router_multiplier=1.0,
        fuses_pre_gather=lambda *_a, **_kw: False,
        fuses_post_gather=lambda *_a, **_kw: False,
        can_return_sharded_moe_out=lambda n_tok, **_kw: False,
        pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
    )
    lyr_fb.post_attention_layernorm = SimpleNamespace(eps=1e-5)
    lyr_fb.post_attention_residual_gate = SimpleNamespace(alpha=torch.ones((1,)), beta=torch.ones((1,)))
    lyr_fb.pre_feedforward_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    lyr_fb.post_feedforward_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    lyr_fb.post_feedforward_residual_gate = SimpleNamespace(alpha=torch.ones((1,)), beta=torch.ones((1,)))
    next_ln_fb = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    next_attn_fb = _mk_sa(1)

    with (
        mock.patch.dict(os.environ, {"WORLD_SIZE": "8", "SGLANG_TPU_MUSE_DECODE_B512": "1", "SGLANG_TPU_MUSE_DECODE_B384": "1", "SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS": "0"}),
        mock.patch.object(ms_mod, "has_kn_weight", side_effect=lambda o, k: hasattr(o, k)),
        mock.patch.object(ms_mod, "resolve_kn_weight", side_effect=lambda o, k: getattr(o, k)),
        mock.patch.object(lyr_fb, "_can_run_b1_moe_superkernel", return_value=True),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_chip_sharded_op", side_effect=AssertionError("NO_SUPERKERNEL_AT_TP8_B512")),
        mock.patch.object(bw8_mod, "get_attn_to_moe_chip_sharded_bridge_op", side_effect=lambda tp_a, **_kw: (seen_fb.append(("b1", tp_a)) or (lambda *_args: ("SH1", "LG", "EX")))),
        mock.patch.object(bw8_mod, "get_moe_to_attn_chip_sharded_bridge_op", side_effect=lambda tp_a, **kw: (seen_fb.append(("b2", tp_a, kw.get("sharded_moe_in"), kw.get("fuse_qkv_epi"))) or (lambda *_args: ("SH2", "QKV", "G")))),
    ):
        assert lyr_fb._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=None, next_layer_attn=None, sharded_stream=True) == (2, 1)
        assert lyr_fb._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=next_ln_fb, next_layer_attn=next_attn_fb, sharded_stream=True) == (2, 3)
        assert lyr_fb._active_w7_bridges(512, fb_dec, is_dec_step=True, next_input_layernorm=next_ln_fb, next_layer_attn=next_attn_fb, sharded_stream=False) == (0, 0)
        assert lyr_fb.forward(
            torch.zeros((512,), dtype=torch.int32),
            torch.zeros((128, 8192)),
            fb_dec,
            precomputed_attn_input=torch.zeros((512, 8192)),
            next_input_layernorm=next_ln_fb,
            next_layer_attn=next_attn_fb,
            chip_sharded_stream=True,
        ) == ("SH2", "QKV", "G")
    assert seen_fb == [("b1", 8), ("mlp", False, ("LG", "EX")), ("b2", 8, False, False)]

    # 3. TPU7x (tpu7x:2x2x1) AOT compile across TP=8 B=512 L0, K=N, K=2 fnorm, and FP8 LM head.
    devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _compile8(fn, args):
        tr = jax.jit(
            jax.shard_map(
                lambda *xs: fn(*xs) if isinstance(fn(*xs), tuple) else (fn(*xs),),
                mesh=mesh8, in_specs=(P(),) * len(args), out_specs=P(), check_vma=False,
            )
        ).trace(*args)
        comp = tr.lower(lowering_platforms=("tpu",)).compile()
        assert comp.memory_analysis().generated_code_size_in_bytes > 0
        return comp.memory_analysis()

    tp, B, r_pair, e_loc, o_in, qkv_c, gate_c, pps, n_rep, phys = 8, 512, 128, 32, 1024, 1280, 1024, 32, 8, 256
    v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=4096, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
    rm8 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    n_pg = min(B * pps + 4, 4096)

    _compile8(
        lambda *a: l0k.embed_l0_rpad_chip_sharded_jax(
            *a[:13], cos_sin_step=a[13], world_size=tp, rpa_mode_str=rm8, kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True, allow_large_b=True
        )[:2],
        (
            s((B,), jnp.int32), s((16384, 8192), jnp.bfloat16), s((8192,), jnp.float32),
            s((8192, qkv_c), jnp.float8_e4m3fn), s((1, qkv_c), jnp.float32),
            s((8192, gate_c), jnp.float8_e4m3fn), s((1, gate_c), jnp.float32),
            s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            s((B, 2, 128), jnp.float32),
        ),
    )

    env8 = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_KV_PACK_BD4": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
    }
    K, k_swa, k_ful = 60, 45, 15
    with mock.patch.dict(os.environ, env8):
        _compile8(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], world_size=tp, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm8, rpa_mode_str_ful=rm8, kv_pack_dense2=True, kv_pack_bd4=False, allow_large_b=True,
            )[:2],
            (
                s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
                s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
                s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
                s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
                s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
                s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
                s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
                s((K, 2, v_cols), jnp.float32), s((k_swa, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn), s((k_ful, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
                s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
                s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
                s((K, n_rep, 4), jnp.int32),
            ),
        )
        _compile8(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                free_params_a=a[47], free_params_b=a[48], world_size=tp,
                has_rope_a=True, has_rope_b=False, rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm8, rpa_mode_str_b=rm8, kv_pack_dense2=True, kv_pack_bd4=False,
                allow_large_b=True, final_norm_only_b=True,
            )[:2],
            (
                s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
                s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
                s((8192, 4096), jnp.float8_e4m3fn), s((8192, 4096), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
                s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
                s((v_cols,), jnp.float32), s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((8192, 4096), jnp.float8_e4m3fn), s((8192, 4096), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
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
            ),
        )
    _compile8(
        lambda x, w, sc, t, rs: lmf.fp8_lm_head_gumbel_max_jax(
            x, w, sc, t, rs, world_size=tp, local_width=16384, org_vocab_size=131072, global_vocab_size=131072, org_vocab_padded_count=131072
        ),
        (s((B, 8192), jnp.bfloat16), s((8192, 16384), jnp.float8_e4m3fn), s((16384,), jnp.float32), s((B, 1), jnp.float32), s((1, 128), jnp.float32)),
    )
