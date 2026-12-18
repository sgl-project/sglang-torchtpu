# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, routing guards, and Interpret 0-ULP parity for Wave-153."""

from __future__ import annotations

import gc
import os
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w153_env(tp: int, *, lhs_fp8: bool = True) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = (
        "tiles" if tp == 16 else "weighted"
    )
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
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE", None)
    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS", None)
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


def test_w153_lmh_routing():
    """Verify w153 _select_kn_fused_lm_head_tn routing & _resolve_step_c_kn_plan w/ fused_lm_head_ctx."""
    from types import SimpleNamespace
    from unittest import mock
    import torch
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import MuseSparkTextModel, _select_kn_fused_lm_head_tn

    for pps_v in (0, 1, 4, 5):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_v, is_shared_ful=False) is None
    for pps_v in (6, 8):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_v, is_shared_ful=False) == 1024
    for pps_v in (9, 10, 12, 16, 24, 32, 128):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_v, is_shared_ful=False) == 512

    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=544, is_shared_ful=True, sh_grp_ful=32) == 512
    for sg in (64, 128, 256):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=544, is_shared_ful=True, sh_grp_ful=sg) == 1024

    # Verify _resolve_step_c_kn_plan across non-shared B=32/64/128 and shared B=32/64 w/ fused_lm_head_ctx
    t_zero = torch.zeros((4,), dtype=torch.float32)
    kv_pool = object.__new__(TpuLayerMajorMHATokenToKVPool)
    kv_pool.start_layer = 0
    kv_pool.layer_num = 1
    kv_pool.num_blocks = 1
    kv_pool.kv_layer_flat = None
    kv_pool.kv_layer_bundle = t_zero
    swa_pool = object.__new__(SWAKVPool)
    swa_pool.swa_kv_pool = kv_pool
    swa_pool.full_kv_pool = kv_pool
    swa_pool.layers_mapping = {0: (0, True), 1: (0, False)}

    def _mk_attn(lid: int):
        return SimpleNamespace(attn=SimpleNamespace(layer_id=lid), rotary_emb=None, decode_attn_gate_fuse=True)

    for b_tok, pps_f, sh_grp, exp_lmh_tn in (
        (32, 4, 0, 256),
        (32, 16, 0, 1024),
        (64, 2, 0, 1024),
        (64, 4, 0, None),
        (64, 16, 0, None),
        (128, 8, 0, 1024),
        (128, 16, 0, 512),
        (32, 544, 32, 512),
        (64, 544, 32, None),
        (64, 544, 64, 1024),
    ):
        rm_f = f"tp8,d2,shared{sh_grp}" if sh_grp else "tp8,d2"
        dist_f = torch.zeros((3 + (b_tok // sh_grp) if sh_grp else 3,), dtype=torch.int32)
        ctx_swa = dict(
            kv_lens=torch.zeros((b_tok,), dtype=torch.int32),
            page_indices=torch.zeros((b_tok * 4,), dtype=torch.int32),
            cu_q_lens=t_zero.to(torch.int32),
            cu_kv_lens=t_zero.to(torch.int32),
            distribution=torch.zeros((3,), dtype=torch.int32),
            rpa_mode_str="tp8,d2",
            sw=2048,
            dense2=True,
            bd4=False,
        )
        ctx_ful = dict(
            kv_lens=torch.zeros((b_tok,), dtype=torch.int32),
            page_indices=torch.zeros((b_tok * pps_f,), dtype=torch.int32),
            cu_q_lens=t_zero.to(torch.int32),
            cu_kv_lens=t_zero.to(torch.int32),
            distribution=dist_f,
            rpa_mode_str=rm_f,
            sw=None,
            dense2=True,
            bd4=False,
        )
        m = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(m)
        m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
        m._capture_slots_by_layer = {}
        m._w75_step_c_kn_ready = True
        m.layers = [
            SimpleNamespace(
                self_attn=_mk_attn(lid),
                _w8_bridge_qkv_epi=True,
                _resolve_step_c_rpa_context=lambda am, _fb, **_kw: ctx_swa if am.attn.layer_id == 0 else ctx_ful,
                _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
            )
            for lid in (0, 1)
        ]
        m._w75_step_c_kn_state = dict(
            tp=8,
            start_layer=0,
            k_layers=2,
            num_replicas=0,
            l0_attn_first=True,
            final_norm_only_last=True,
            final_eps=1e-5,
            final_scale_input=False,
            has_rope_any=False,
            has_free_params=False,
            wo_stack=t_zero,
            wo_tp2_stack=t_zero,
            expected_meta_rows=((0, 0, 0, 0), (1, 0, 0, 0)),
            rm_swa="tp8,d2",
            rm_ful_opts=(rm_f,),
        )
        fake_backend = SimpleNamespace(token_to_kv_pool=swa_pool)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, capture_hidden_mode=None)
        lmh_ctx = {
            "world_size": 8,
            "local_width": 25256,
            "org_vocab_size": 202048,
            "global_vocab_size": 202048,
            "org_vocab_padded_count": 25256,
            "logit_scale": 0.5,
            "w8k": t_zero,
            "scale": t_zero,
        }
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(ms_mod, "_decode_max_tokens", return_value=512),
            mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
            mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
        ):
            plan = m._resolve_step_c_kn_plan(
                layer_idx=0,
                forward_batch=fb,
                cos_sin_step=None,
                n_tok=b_tok,
                fused_lm_head_ctx=lmh_ctx,
                require_l0_first=True,
            )
        assert plan is not None, (b_tok, pps_f, sh_grp, plan)
        if exp_lmh_tn is None:
            assert plan["lmh_cfg"] is None, (b_tok, pps_f, sh_grp, plan)
        else:
            assert plan["lmh_cfg"] is not None and plan["lmh_cfg"][5] == exp_lmh_tn, (b_tok, pps_f, sh_grp, plan)
    print("W153_LMH_ROUTING_OK")


def test_w153_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, L0 deadlock guard, IMEM caps, and TP=16 isolation."""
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

    def _run_case(
        tp: int,
        b_w: int,
        pps_s: int,
        pps_f: int,
        *,
        lhs_fp8: bool = True,
        sh_grp: int = 0,
        with_lmh: bool = False,
        lmh_tn: int = 1024,
        l0_first: bool = True,
        compile_aot: bool = False,
    ):
        _set_w153_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys = 256 if tp == 8 else 128
        rm_s = "w8,c1024,batchfull,dyn4k" if tp == 8 else ""
        if sh_grp > 0:
            rm_f = f"w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{'shfp8,' if lhs_fp8 else ''}foldcol,batch4,swanoz,noquest"
        else:
            rm_f = rm_s
        r_pair = b_w // (tp // 2)
        wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        vp = 25600 if tp == 8 else 12800
        lw = 25256 if tp == 8 else 12628
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_s,), jnp.int32), s((b_w * pps_f,), jnp.int32),
            s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((4 if sh_grp > 0 else 3,), jnp.int32),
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
            s((hidden, vp), jnp.float8_e4m3fn), s((vp,), jnp.float32),
        ]
        seen, names = [], []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen.append(dict(fn.keywords))
                names.append(pkw.get("name", ""))
            return orig_pc(fn, *pa, **pkw)

        out_sp = (P(), P(), P()) if with_lmh else (P(), P())
        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            lowered = jax.jit(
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
                        lmh_w8k=(a[28] if with_lmh else None),
                        lmh_scale=(a[29] if with_lmh else None),
                        lmh_local_width=lw,
                        lmh_org_vocab_size=202048,
                        lmh_global_vocab_size=202048,
                        lmh_org_vocab_padded_count=lw,
                        lmh_logit_scale=0.5,
                        lmh_tn=lmh_tn,
                        lmh_prefetch=True,
                        lmh_compact_imem=True,
                        l0_attn_first=l0_first,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=out_sp, check_vma=False,
                )
            ).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], names[0], im_kb

    # 1. TP=8 B=256 8K W4A8 L0 deadlock fix compiles cleanly (< 6.8MB IMEM) & BF16 gets (16, 64)
    kw_256_w4, _, im_256_w4 = _run_case(8, 256, 16, 16, lhs_fp8=True, compile_aot=True)
    assert kw_256_w4["cfg"].tile_m == 64 and kw_256_w4["cfg"].m_buckets == (16, 64)
    assert 0.0 < im_256_w4 <= 6800.0, im_256_w4

    kw_256_bf, _, im_256_bf = _run_case(8, 256, 16, 16, lhs_fp8=False, compile_aot=True)
    assert kw_256_bf["cfg"].tile_m == 64 and kw_256_bf["cfg"].m_buckets == (16, 64) and kw_256_bf["cfg"].replica_tile_m == 128
    assert 0.0 < im_256_bf <= 6800.0, im_256_bf

    # 2. TP=8 B=32: tile_m=16 + mb=(16,), fast_plan=1 on 6..32 non-shared, SH64 lmh_tn=1024
    kw_32_16k, _, _ = _run_case(8, 32, 16, 16, lhs_fp8=False, with_lmh=True, lmh_tn=1024)
    assert kw_32_16k["cfg"].tile_m == 16 and kw_32_16k["cfg"].m_buckets == (16,) and kw_32_16k["cfg"].fast_plan == 1
    kw_32_sh32, nm_32_sh32, im_32_sh32 = _run_case(8, 32, 34, 544, lhs_fp8=True, sh_grp=32, with_lmh=True, lmh_tn=512, compile_aot=True)
    assert kw_32_sh32["cfg"].tile_m == 16 and kw_32_sh32["cfg"].m_buckets == (16,) and kw_32_sh32["cfg"].fast_plan == 2
    assert "_fnlmh_" in nm_32_sh32 and 0.0 < im_32_sh32 <= 6500.0, im_32_sh32

    # 3. TP=8 B=64: nc0 on 4K & >=128K + fp1 on >=128K
    kw_64_4k, _, _ = _run_case(8, 64, 8, 8, lhs_fp8=False, with_lmh=True, lmh_tn=1024)
    assert kw_64_4k["cfg"].nc1024_small_m is False and kw_64_4k["cfg"].fast_plan == 2
    kw_64_16k, _, _ = _run_case(8, 64, 32, 32, lhs_fp8=False, with_lmh=True, lmh_tn=1024)
    assert kw_64_16k["cfg"].nc1024_small_m is True and kw_64_16k["cfg"].fast_plan == 2
    kw_64_128k, _, _ = _run_case(8, 64, 256, 256, lhs_fp8=True, with_lmh=True, lmh_tn=1024)
    assert kw_64_128k["cfg"].nc1024_small_m is False and kw_64_128k["cfg"].fast_plan == 1

    # 4. TP=8 B=128: 2s 3K..12K, SH64 W4 (16,64)+fp1, W4 >=20K/SH256 us0, BF >=32K su0
    kw_128_2k, _, _ = _run_case(8, 128, 4, 4, lhs_fp8=True)
    assert kw_128_2k["use_3scope"] is True
    kw_128_4k, _, _ = _run_case(8, 128, 8, 8, lhs_fp8=False, with_lmh=True, lmh_tn=1024)
    assert kw_128_4k["use_3scope"] is False and kw_128_4k["cfg"].unroll_strips is True
    kw_128_sh64, _, im_128_sh64 = _run_case(8, 128, 34, 544, lhs_fp8=True, sh_grp=64, with_lmh=True, lmh_tn=512, compile_aot=True)
    assert kw_128_sh64["cfg"].tile_m == 64 and kw_128_sh64["cfg"].m_buckets == (16, 64) and kw_128_sh64["cfg"].fast_plan == 1
    assert 0.0 < im_128_sh64 <= 7300.0, im_128_sh64
    kw_128_20k_w4, _, _ = _run_case(8, 128, 40, 40, lhs_fp8=True, with_lmh=True, lmh_tn=512)
    assert kw_128_20k_w4["cfg"].unroll_strips is False and kw_128_20k_w4["cfg"].strip_unroll_2x is True
    kw_128_sh128_w4, _, _ = _run_case(8, 128, 34, 544, lhs_fp8=True, sh_grp=128, with_lmh=True, lmh_tn=512)
    assert kw_128_sh128_w4["cfg"].unroll_strips is True
    kw_128_32k_bf, _, _ = _run_case(8, 128, 64, 64, lhs_fp8=False, with_lmh=True, lmh_tn=512)
    assert kw_128_32k_bf["cfg"].strip_unroll_2x is False and kw_128_32k_bf["cfg"].unroll_strips is True

    # 5. TP=8 B=384 <=2K BF16 fp1 & TP=8 B=512 <=4K fp2 (TP=16 guards preserved!)
    kw_384_2k, _, _ = _run_case(8, 384, 4, 4, lhs_fp8=False)
    assert kw_384_2k["cfg"].fast_plan == 1
    kw_512_1k, _, im_512_1k = _run_case(8, 512, 2, 2, lhs_fp8=True, compile_aot=True)
    assert kw_512_1k["cfg"].fast_plan == 2 and 0.0 < im_512_1k <= 8300.0, im_512_1k
    kw_16_384, _, _ = _run_case(16, 384, 4, 4, lhs_fp8=False)
    assert kw_16_384["cfg"].fast_plan == 1
    kw_16_384_mid, _, _ = _run_case(16, 384, 128, 128, lhs_fp8=False)
    assert kw_16_384_mid["cfg"].fast_plan == 2
    kw_16_512, _, _ = _run_case(16, 512, 4, 4, lhs_fp8=True)
    assert kw_16_512["cfg"].fast_plan == 1
    print("W153_AOT_AND_CONTRACTS_OK")


def test_w153_l0_b256_hoist_split_guard_source():
    """Verify hoist_split_b2 is explicitly gated against L0 skip_post_ff + !split_b2_rpad_swa."""
    import inspect
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    src = inspect.getsource(mkkn._kn_chip_sharded_impl)
    assert (
        "hoist_split_b2 = _hoist_b2_raw and ("
        in src
    )
    assert "skip_post_ff and (static_is_full is False) and (not split_b2_rpad_swa)" in src
    print("W153_L0_GUARD_SOURCE_OK")


def test_w153_m_buckets_tile_m_guard_and_b32_skew_interpret_0ulp():
    """Verify max(m_buckets) >= tile_m invariant and race/NaN-free B=32 (16,) w/ r_e=24 > 16."""
    from contextlib import redirect_stderr, redirect_stdout
    import dataclasses
    import io
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        _E_TOTAL,
        _H,
        SparseDecodeConfig,
        build_muse_sparse_scratch_shapes,
        default_sparse_decode_config,
        plan_and_prime_muse_sparse_from_vmem,
        run_muse_sparse_experts_and_rs_from_vmem,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        _unpack_muse_sparse_scratch,
    )

    for b_small in (4, 8):
        cfg_sm = default_sparse_decode_config(b_small, 8, 512)
        assert cfg_sm.tile_m == 16 and cfg_sm.m_buckets == (8,), (b_small, cfg_sm)
        sc_sm = build_muse_sparse_scratch_shapes(
            ep=8, batch_size=b_small, scale_block=512, s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=0, return_sharded=(b_small >= 8), config=cfg_sm, interpret=True,
        )
        assert len(sc_sm) > 0
    for bad_b, bad_tm, bad_bkts in ((32, 32, (16,)), (64, 64, (16, 32)), (256, 128, (16, 64))):
        raised = False
        try:
            build_muse_sparse_scratch_shapes(
                ep=8, batch_size=bad_b, scale_block=512, s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=0, return_sharded=True,
                config=SparseDecodeConfig(tile_m=bad_tm, m_buckets=bad_bkts, loop32_in_tile=False),
                interpret=True,
            )
        except ValueError:
            raised = True
        assert raised, (bad_b, bad_tm, bad_bkts)
    ok_loop = SparseDecodeConfig(tile_m=64, m_buckets=(16, 32), loop32_in_tile=True)
    assert ok_loop.tile_m == 64

    ws, B, sb = 8, 32, 512
    e_loc = _E_TOTAL // ws
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(153032)
    x_in = jnp.asarray(rng.normal(0.0, 0.35, (B, _H)).astype(np.float32), jnp.bfloat16)
    norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.25)
    w1_loc = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, _H // 8, 2 * _H), dtype=np.uint32), dtype=jnp.uint32)
    s1_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16)
    w2_loc = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, _H // 8, _H), dtype=np.uint32), dtype=jnp.uint32)
    s2_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, _H)).astype(np.float32), jnp.bfloat16)

    logits = np.full((B, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(0, 0.02, (B, _E_TOTAL)).astype(np.float32)
    for e_neu in (128, 160, 192, 224, 129, 161, 193):
        logits[:, e_neu] += 14.0
    logits[:24, 0] += 13.0
    logits[24:, 225] += 13.0
    bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

    base_cfg = dataclasses.replace(
        default_sparse_decode_config(B, ws, sb),
        weight_mode="stream3",
        tile_m=32,
        m_buckets=(16, 32),
        fast_plan=2,
        route_fast=True,
        fast_gs=True,
        pair_rs=True,
        bridge_ag=False,
        k256_strip_mode="adaptive",
        k256_dual_mode="dual",
        spec_prime_parts=0,
        spec_skip_replicated=False,
    )

    def _run_b32(tile_m_v: int, m_bkts: tuple[int, ...]) -> np.ndarray:
        cfg = dataclasses.replace(base_cfg, tile_m=tile_m_v, m_buckets=m_bkts)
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
                replica_cost_mode="weighted", cfg=cfg, zero_and_pack=True,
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
        out_ref32 = _run_b32(32, (16, 32))
        out_w153 = _run_b32(16, (16,))
    logs = buf.getvalue()
    assert "race" not in logs.lower(), f"race detected:\n{logs}"
    assert np.all(np.isfinite(out_w153)), "NaN/Inf in B=32 (16,) accum_3d!"
    assert float(np.max(np.abs(out_w153[:24]))) > 0.0
    np.testing.assert_array_equal(out_ref32, out_w153, err_msg="B=32 r_e=24 > 16 tile_m=16 0-ULP mismatch!")
    jax.clear_caches()
    gc.collect()
    print("W153_SKEW_GUARD_INTERPRET_0ULP_OK")


if __name__ == "__main__":
    test_w153_lmh_routing()
    test_w153_l0_b256_hoist_split_guard_source()
    test_w153_kn_contracts_and_aot()
    test_w153_m_buckets_tile_m_guard_and_b32_skew_interpret_0ulp()
    print("ALL_W153_TESTS_PASS")
