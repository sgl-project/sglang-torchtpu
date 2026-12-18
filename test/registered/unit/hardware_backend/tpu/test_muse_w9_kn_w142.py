# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, prewarm/routing checks, and IMEM bounds for Wave-142 (fused lm_head_argmax tn routing)."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w142_env(tp: int, *, lhs_fp8: bool = True) -> None:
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


def test_w142_muse_spark_routing_and_prewarm():
    """Verify w142 _select_kn_fused_lm_head_tn policy and prewarm coverage for tn=512/1024."""
    import torch
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
        _select_kn_fused_lm_head_tn,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # TP=8 B=64 (updated in PR #8): non-shared 0<pps<=2 & shared(sh_grp!=32) -> 1024;
    # non-shared pps>2 & sh_grp==32 -> None
    for pps_1k in (1, 2):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_1k, is_shared_ful=False) == 1024
    for pps_hi in (3, 4, 5, 6, 8, 18, 24, 36, 68, 132, 260, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_hi, is_shared_ful=False) is None
    for pps_sh in (4, 68, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_sh, is_shared_ful=True) == 1024
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_sh, is_shared_ful=True, sh_grp_ful=64) == 1024
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_sh, is_shared_ful=True, sh_grp_ful=32) is None
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=0, is_shared_ful=False) is None

    # TP=8 B=128 (updated in w153): <=5pps non-shared -> None (3-scope), 5<pps<=8 -> 1024, >8pps -> 512, shared -> 1024
    for pps_3s in (0, 1, 4, 5):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_3s, is_shared_ful=False) is None
    for pps_1k in (6, 8):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_1k, is_shared_ful=False) == 1024
    for pps_2s in (9, 18, 24, 25, 68, 132, 260, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_2s, is_shared_ful=False) == 512
    for pps_sh in (4, 68, 544):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_sh, is_shared_ful=True) == 1024

    # TP=16 and B in {256, 384, 512} stay unfused by default
    for b_v in (32, 64, 128, 256, 384, 512):
        for pps_v in (4, 18, 68, 544):
            for sh_v in (False, True):
                assert _select_kn_fused_lm_head_tn(tp=16, n_tok=b_v, pps_ful=pps_v, is_shared_ful=sh_v) is None
                if b_v in (256, 384, 512):
                    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=b_v, pps_ful=pps_v, is_shared_ful=sh_v) is None
    for sg_384 in (0, 32, 64, 128, 256):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=384, pps_ful=544, is_shared_ful=True, sh_grp_ful=sg_384) is None

    # Verify _prewarm_step_c_kn_lm_head_ops exports tn=1024, tn=512, and tn=256 (incl. l0_attn_first & free_params)
    gen = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen)
    m = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m.layers_to_capture = []
    m._w75_step_c_kn_state = {"l0_attn_first": True}
    gen.model = m
    gen.pp_group = SimpleNamespace(is_last_rank=True)
    gen.text_config = SimpleNamespace(hidden_size=8192)
    gen.lm_head = SimpleNamespace(
        bias=None,
        fp8_w8k=torch.zeros((8192, 25600), dtype=torch.int8),
        fp8_scale=torch.ones((25600,), dtype=torch.float32),
    )
    gen.logits_processor = SimpleNamespace(
        logit_scale=0.5, final_logit_softcapping=None, use_attn_tp_group=False
    )
    sc = b1_moe_ops._K2_DEFAULT_SCALARS
    gen.__dict__["_w131_kn_lmh_pw_meta"] = (
        8,
        ((4, True, "weighted", True),),
        True,
        (("w8", "w8", True, False, 2048, False, True, False, True, sc, True, 1e-6, False),),
        0.0,
    )
    fake_shard = SimpleNamespace(
        width=25256, org_vocab_size=202048, global_vocab_size=202048, org_vocab_padded_count=25256
    )
    fake_group = SimpleNamespace(world_size=8, rank_in_group=0)
    seen_cfgs: list[tuple] = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_group=fake_group, attn_tp_group=fake_group)),
        mock.patch("sglang_tpu.sampler.distributed_top_k_candidate_width", return_value=64),
        mock.patch("sglang_tpu.top_k.TpuVocabShard.from_lm_head", return_value=fake_shard),
        mock.patch("sglang_tpu.top_k._group_spans_world", return_value=True),
        mock.patch("sglang_tpu.top_k._is_canonical_pallas_shard", return_value=True),
        mock.patch("sglang_tpu.top_k._pallas_shards_cover_vocab", return_value=True),
        mock.patch.object(
            b1_moe_ops,
            "get_b1_moe_b2_rpad_kn_chip_sharded_op",
            side_effect=lambda *_a, **kw: seen_cfgs.append(
                (kw["lm_head_argmax_cfg"][5], bool(kw["has_free_params"]), bool(kw.get("l0_attn_first", False)))
            ),
        ),
    ):
        gen._prewarm_step_c_kn_lm_head_ops()
    assert {(256, False, False), (256, True, True), (512, False, False), (512, True, True), (1024, False, False), (1024, True, True)}.issubset(set(seen_cfgs)), seen_cfgs
    print("W142_ROUTING_AND_PREWARM_OK")


def test_w142_kn_lmh_k62_tpu7x_aot_contracts():
    """Verify K=62 TPU7x AOT compilation, _fnlmh_ tags, IMEM bounds, and 3-scope negative guards."""
    from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn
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
        sh_grp: int = 0,
        lhs_fp8: bool = True,
        with_lmh: bool = True,
        lmh_tn: int = 1024,
        compile_aot: bool = True,
    ):
        _set_w142_env(tp, lhs_fp8=lhs_fp8)
        mesh = mesh8 if tp == 8 else mesh16
        e_loc = e_tot // tp
        o_in = hidden // tp
        qkv_cols = 1280 if tp == 8 else 640
        gate_cols = 1024 if tp == 8 else 512
        pre_cols = 4096 if tp == 8 else 2048
        phys = 256 if tp == 8 else 128
        pfx = "tp16," if tp == 16 else ""
        rm_s = f"{pfx}w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        if sh_grp > 0:
            rm_f = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,shfp8,foldcol,batch4,swanoz,noquest"
            dist_f_len = 3 + (b_w // sh_grp)
        else:
            rm_f = rm_s
            dist_f_len = 3
        r_pair = b_w // (tp // 2)
        wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols)) + 127) // 128) * 128
        vp = 25600 if tp == 8 else 12800
        lw = 25256 if tp == 8 else 12628
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_s,), jnp.int32), s((b_w * pps_f,), jnp.int32),
            s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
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
            if hasattr(fn, "keywords") and "fuse_lm_head_argmax" in fn.keywords:
                seen.append(dict(fn.keywords))
                names.append(pkw.get("name", ""))
            return orig_pc(fn, *pa, **pkw)

        out_sp = (P(), P(), P()) if with_lmh else (P(), P())
        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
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
                        l0_attn_first=True,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=out_sp, check_vma=False,
                )
            ).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = low.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], names[0], im_kb

    # Newly unlocked w142 2-scope _fnlmh_ K=62 TPU7x AOT contracts
    for tp_i, b_i, ps_i, pf_i, sg_i, fp8_i, exp_tn, cap_kb in (
        (8, 64, 4, 4, 0, True, 1024, 5100.0),
        (8, 64, 68, 68, 0, True, 1024, 5100.0),
        (8, 64, 544, 544, 0, False, 1024, 6100.0),
        (8, 64, 34, 544, 64, True, 1024, 7100.0),
        (8, 128, 68, 68, 0, True, 512, 5700.0),
        (8, 128, 544, 544, 0, False, 512, 5700.0),
        (8, 128, 34, 544, 64, True, 1024, 7300.0),
    ):
        sel_tn = _select_kn_fused_lm_head_tn(
            tp=tp_i, n_tok=b_i, pps_ful=pf_i, is_shared_ful=(sg_i > 0), sh_grp_ful=sg_i
        )
        if tp_i == 8 and b_i == 64 and sg_i == 0 and pf_i > 2:
            assert sel_tn is None
        else:
            assert sel_tn == exp_tn
        kw, nm, im_kb = _run_case(
            tp_i, b_i, ps_i, pf_i, sh_grp=sg_i, lhs_fp8=fp8_i, with_lmh=True, lmh_tn=exp_tn, compile_aot=True
        )
        assert kw["use_3scope"] is False and kw["fuse_lm_head_argmax"] is True
        assert kw["lmh_prefetch"] is True and kw["lmh_tn"] == exp_tn
        assert "_fnlmh_" in nm and "_l0" in nm, nm
        assert 0.0 < im_kb <= cap_kb, (tp_i, b_i, pf_i, sg_i, exp_tn, im_kb, cap_kb)

    # Policy + 3-scope contract (w154): _select_kn_fused_lm_head_tn returns None for TP=8 B=128 <=5pps,
    # while explicit lmh_w8k lowers cleanly via 3-scope _fnlmh_; TP=16 stays unfused
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=4, is_shared_ful=False) is None
    kw_s3, nm_s3, _ = _run_case(8, 128, 4, 4, sh_grp=0, lhs_fp8=True, with_lmh=True, lmh_tn=512, compile_aot=False)
    assert kw_s3["use_3scope"] is True and kw_s3["fuse_lm_head_argmax"] is True and "_fnlmh_" in nm_s3

    assert _select_kn_fused_lm_head_tn(tp=16, n_tok=64, pps_ful=544, is_shared_ful=False) is None
    kw16, nm16, im16 = _run_case(16, 64, 544, 544, sh_grp=0, lhs_fp8=False, with_lmh=False, compile_aot=True)
    assert kw16["fuse_lm_head_argmax"] is False and "_fn_" in nm16 and "_fnlmh_" not in nm16
    assert 0.0 < im16 <= 5200.0, im16
    print("W142_AOT_AND_CONTRACTS_OK")


if __name__ == "__main__":
    test_w142_muse_spark_routing_and_prewarm()
    test_w142_kn_lmh_k62_tpu7x_aot_contracts()
    print("ALL_W142_TESTS_PASS")
