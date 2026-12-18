# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, routing/K=60 trim checks, and Interpret 0-ULP parity for Wave-154."""

from __future__ import annotations

import gc
import inspect
import os
from types import SimpleNamespace
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w154_env(tp: int, *, lhs_fp8: bool = True) -> None:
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


def test_w154_lmh_and_3s_source_routing():
    """Verify w154 _select_kn_fused_lm_head_tn routing (B=384 unfused by default) & serving forward."""
    import torch
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
        LogitsOutputMode,
    )
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
        _FusedGreedyLogits,
        _select_kn_fused_lm_head_tn,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kn_kernel as mkkn

    for pps_v in (0, 2, 4, 5, 6, 8, 16, 32, 64, 128, 256, 512):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=384, pps_ful=pps_v, is_shared_ful=False) is None
    for sg in (0, 32, 64, 128, 256):
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=384, pps_ful=544, is_shared_ful=True, sh_grp_ful=sg) is None
    for pps_v in (6, 16, 512):
        assert _select_kn_fused_lm_head_tn(tp=16, n_tok=384, pps_ful=pps_v, is_shared_ful=False) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=256, pps_ful=pps_v, is_shared_ful=False) is None
        assert _select_kn_fused_lm_head_tn(tp=8, n_tok=512, pps_ful=pps_v, is_shared_ful=False) is None

    src_fn = inspect.getsource(mkkn._kn_chip_sharded_impl)
    assert "_run_b3_scope3_fnorm" in src_fn and "_b3_fn_shapes" in src_fn

    # Verify _resolve_fused_kn_lm_head_ctx(fb_ok, 384) and MuseSparkForConditionalGeneration.forward at B=384
    gen = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen)
    m = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m.layers_to_capture = []
    m._w75_step_c_kn_ready = True
    gen.model = m
    gen._megakernel = None
    gen.capture_aux_hidden_states = False
    gen.pp_group = SimpleNamespace(is_last_rank=True)
    gen.text_config = SimpleNamespace(hidden_size=8192)
    gen.lm_head = SimpleNamespace(
        bias=None,
        fp8_w8k=torch.zeros((8192, 25600), dtype=torch.int8),
        fp8_scale=torch.ones((25600,), dtype=torch.float32),
    )
    gen.logits_processor = SimpleNamespace(
        logit_scale=0.5,
        final_logit_softcapping=None,
        use_attn_tp_group=False,
        compute_input_logprobs=False,
        expected_aux_hidden_states=None,
    )
    fake_shard = SimpleNamespace(
        width=25256,
        org_vocab_size=202048,
        global_vocab_size=202048,
        org_vocab_padded_count=25256,
    )
    fake_group = SimpleNamespace(world_size=8, rank_in_group=0)
    fb_ok = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        logits_output_mode=LogitsOutputMode.DISTRIBUTED_GREEDY,
        draft_extend_select_index=None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        return_logprob=False,
        return_hidden_states=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        mm_input_embeds=None,
    )
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK, "get", return_value=True),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_group=fake_group, attn_tp_group=fake_group)),
        mock.patch("sglang_tpu.sampler.distributed_top_k_candidate_width", return_value=64),
        mock.patch("sglang_tpu.top_k.TpuVocabShard.from_lm_head", return_value=fake_shard),
        mock.patch("sglang_tpu.top_k._group_spans_world", return_value=True),
        mock.patch("sglang_tpu.top_k._is_canonical_pallas_shard", return_value=True),
        mock.patch("sglang_tpu.top_k._pallas_shards_cover_vocab", return_value=True),
        mock.patch("sglang.srt.layers.layernorm_sp.runs_sp", return_value=False),
    ):
        ctx_384 = gen._resolve_fused_kn_lm_head_ctx(fb_ok, 384)
        assert ctx_384 is not None and ctx_384["world_size"] == 8 and ctx_384["logit_scale"] == 0.5
        assert gen._resolve_fused_kn_lm_head_ctx(fb_ok, 256) is None
        seen_ctx = {}
        tv = torch.ones((384, 1), dtype=torch.float32) * 2.5
        ti = torch.arange(384, dtype=torch.int32).reshape(384, 1)

        class _FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers_to_capture = []
                self._w75_step_c_kn_ready = True

            def forward(self, _ids, _pos, _fb, input_embeds=None, pp_proxy_tensors=None, fused_lm_head_ctx=None):
                seen_ctx["ctx"] = fused_lm_head_ctx
                return _FusedGreedyLogits(tv, ti)

        gen.model = _FakeModel()
        out = gen.forward(torch.zeros((384,), dtype=torch.int32), torch.zeros((384,), dtype=torch.int32), fb_ok)
        assert isinstance(out, LogitsProcessorOutput)
        assert seen_ctx["ctx"] is not None
        assert torch.equal(out.next_token_global_top_k_logits, tv)
        assert torch.equal(out.next_token_global_top_k_token_ids, ti.to(torch.int64))
    print("W154_LMH_AND_3S_SOURCE_OK")


def test_w154_kn_contracts_and_aot():
    """Verify w154 TPU7x K=62 AOT contracts across B=384 3-scope lmh, B=256 BF16/W4, & B=64 SH32."""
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
        lmh_tn: int = 512,
        compile_aot: bool = False,
    ):
        _set_w154_env(tp, lhs_fp8=lhs_fp8)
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
            s((hidden, vp), jnp.float8_e4m3fn), s((1, vp), jnp.float32),
        ]
        seen, names = [], []

        def _spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen.append(dict(fn.keywords))
                names.append(str(pkw.get("name", "")))
            return orig_pc(fn, *pa, **pkw)

        out_sp = (P(), P(), P()) if with_lmh else (P(), P())
        with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in raw_args)
            lowered = jax.jit(
                jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        jax.lax.axis_index("model").astype(jnp.int32),
                        a[1], None, a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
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
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], names[0], im_kb

    # 1. TP=8 B=384 3-scope fused FP8 LM head + online argmax (tn=512) across 3K/16K/SH32/SH64
    for pps_i, fp8_v, sg_v, cap in (
        (6, False, 0, 8600.0),
        (32, True, 0, 8000.0),
        (32, False, 0, 8000.0),
        (544, False, 32, 8200.0),
        (544, True, 64, 9400.0),
    ):
        kw, nm, im = _run_case(8, 384, (34 if sg_v else pps_i), pps_i, lhs_fp8=fp8_v, sh_grp=sg_v, with_lmh=True, lmh_tn=512, compile_aot=True)
        assert kw["use_3scope"] is True and kw["fuse_lm_head_argmax"] is True and kw["lmh_tn"] == 512
        assert "_fnlmh_" in nm and 0.0 < im <= cap, (pps_i, sg_v, im)

    # 2. TP=8 B=256 BF16 preserves tile_m=64 + (16, 64) + replica_tile_m=128, with Wave-157 u4g2=True (excl. SH32 VMEM OOM)
    for pps_i, sg_v, exp_u4g2 in ((2, 0, True), (8, 0, True), (32, 0, True), (544, 32, False), (544, 64, True)):
        kw_bf, _, _ = _run_case(8, 256, (34 if sg_v else pps_i), pps_i, lhs_fp8=False, sh_grp=sg_v)
        assert (
            kw_bf["cfg"].unroll_m16_gmm2 is exp_u4g2
            and kw_bf["cfg"].tile_m == 64
            and kw_bf["cfg"].m_buckets == (16, 64)
            and kw_bf["cfg"].replica_tile_m == 128
        ), (pps_i, sg_v, kw_bf["cfg"])

    # 3. TP=8 B=256 W4A8: preserves max(m_buckets) >= tile_m ((16, 64) w/ tile_m=64 when min_m=32)
    for pps_i, sg_v in ((2, 0), (8, 0), (32, 0), (544, 64), (544, 256)):
        kw_w4, _, _ = _run_case(8, 256, (34 if sg_v else pps_i), pps_i, lhs_fp8=True, sh_grp=sg_v)
        assert max(kw_w4["cfg"].m_buckets) >= kw_w4["cfg"].tile_m, kw_w4["cfg"]
        assert kw_w4["cfg"].tile_m == 64 and kw_w4["cfg"].m_buckets == (16, 64), (
            pps_i,
            sg_v,
            kw_w4["cfg"].tile_m,
            kw_w4["cfg"].m_buckets,
        )

    # 4. TP=8 B=64 SH32 BF16 & W4A8: hoist_2s_b2=True
    for fp8_v in (False, True):
        kw_64_sh32, _, _ = _run_case(8, 64, 34, 544, lhs_fp8=fp8_v, sh_grp=32, with_lmh=True, lmh_tn=1024)
        assert kw_64_sh32["hoist_2s_b2"] is True

    # Negative guard: TP=16 B=256 BF16 keeps base buckets
    kw_16_256, _, _ = _run_case(16, 256, 32, 32, lhs_fp8=False)
    assert kw_16_256["cfg"].m_buckets != (16, 32) or kw_16_256["cfg"].tile_m == 64
    print("W154_KN_CONTRACTS_AND_AOT_OK")


def test_w154_k60_boundary_trim_and_forward_materialization():
    """Verify QUANT_BOUNDARY_MOE_FP4=0 boundary guard, K=6/K=8 trim, ordinal seeding, and forward materialization."""
    import torch
    def register_kn_weight(mod, key, val):
        mod.register_buffer(key, val, persistent=False)
    from sglang_tpu.models.muse_spark import (
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
        _FusedGreedyLogits,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse import moe_imbalance_planner as mip

    orig_bprp = mip.build_preloaded_replica_plan
    mip.build_preloaded_replica_plan = lambda *a, **kw: None
    try:
        fp4_dt = getattr(torch, "float4_e2m1fn_x2", torch.uint8)
        H_m, pre_m, post_m, qkv_m, gate_m, e_m = 8192, 2048, 4096, 1280, 1024, 256

        def _mk_lyr(lid: int, *, fp8_boundary: bool = False, fuse_all_fp8: bool = False):
            lyr = torch.nn.Module()
            sa = torch.nn.Module()
            sa.register_buffer("_o_proj_w8k", torch.ones((1024, H_m), dtype=torch.int8), persistent=False)
            sa.register_buffer("_o_proj_scale", torch.full((H_m,), 0.1, dtype=torch.float32), persistent=False)
            register_kn_weight(sa, "_w7_wqkv_w8k", torch.ones((H_m, qkv_m), dtype=torch.int8))
            register_kn_weight(sa, "_w7_wgate_w8k", torch.ones((H_m, gate_m), dtype=torch.int8))
            sa.register_buffer("_w7_sqkv", torch.full((qkv_m,), 0.1, dtype=torch.float32), persistent=False)
            sa.register_buffer("_w7_sgate", torch.full((gate_m,), 0.1, dtype=torch.float32), persistent=False)
            sw_val = 2047 if (lid % 4 != 3) else None
            sa.attn = SimpleNamespace(
                sliding_window_size=sw_val, layer_id=lid, scaling=0.125, k_scale_float=1.0, v_scale_float=1.0
            )
            sa.rotary_emb = object() if (sw_val is not None) else None
            sa.norm_eps, sa.query_scale, sa.decode_attn_gate_fuse = 1e-6, 1.0, True

            ex = torch.nn.Module()
            if fp8_boundary:
                ex.w13_weight = torch.nn.Parameter(torch.zeros((8, 16, 16), dtype=torch.float8_e4m3fn), requires_grad=False)
                ex.w2_weight = torch.nn.Parameter(torch.zeros((8, 16, 16), dtype=torch.float8_e4m3fn), requires_grad=False)
            else:
                w1 = torch.empty((8, 8, 16), dtype=fp4_dt)
                w1.copy_(torch.full((8, 8, 16), lid + 1, dtype=torch.uint8).view(fp4_dt))
                ex.w13_weight = torch.nn.Parameter(w1, requires_grad=False)
                ex.w2_weight = torch.nn.Parameter(torch.empty((8, 8, 8), dtype=fp4_dt), requires_grad=False)
            ex.w13_weight_scale = torch.nn.Parameter(torch.ones((8, 2, 16), dtype=torch.bfloat16), requires_grad=False)
            ex.w2_weight_scale = torch.nn.Parameter(torch.ones((8, 2, 8), dtype=torch.bfloat16), requires_grad=False)

            mlp = torch.nn.Module()
            mlp.experts = ex
            mlp.router = SimpleNamespace(weight=torch.zeros((e_m, H_m), dtype=torch.bfloat16))
            mlp.router_multiplier = 1.0
            mlp.pre_expert_norm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32))
            mlp._fused_decode_rank = torch.zeros((1,), dtype=torch.int32)
            mlp._fused_decode_num_replicas = 0
            mlp._fused_decode_has_spec_slot = False
            mlp._fused_decode_replica_cost_mode = "tiles"
            mlp._free_params_for_batch = lambda _b: None
            mlp._bias_2d = lambda: torch.zeros((1, e_m), dtype=torch.float32)
            mlp._norm_2d = lambda: mlp._buffers["_fused_decode_norm"].unsqueeze(0)
            register_kn_weight(mlp, "_w8_wpre_pair_w8k", torch.ones((H_m, pre_m), dtype=torch.int8))
            mlp.register_buffer("_w8_spre_pair", torch.full((pre_m,), 0.02, dtype=torch.float32), persistent=False)
            register_kn_weight(mlp, "_w7_wrouter_km", torch.ones((H_m, e_m), dtype=torch.bfloat16))
            register_kn_weight(mlp, "_w9_wpost_pair_w8k", torch.ones((4096, post_m), dtype=torch.int8))
            mlp.register_buffer("_w9_spost_pair", torch.full((post_m,), 0.02, dtype=torch.float32), persistent=False)
            if fp8_boundary and fuse_all_fp8:
                mlp._fused_decode_mode = "fp8_sparse"
                mlp.register_buffer("_fused_decode_fp8_s1", torch.ones((8, 16), dtype=torch.float32), persistent=False)
                mlp.register_buffer("_fused_decode_norm", torch.ones((4096,), dtype=torch.float32), persistent=False)
            elif not fp8_boundary:
                mlp._fused_decode_mode = "sparse"
                mlp.register_buffer("_fused_decode_norm", torch.ones((4096,), dtype=torch.float32), persistent=False)

            lyr.self_attn = sa
            lyr.mlp = mlp

            class _FakeNorm:
                eps = 1e-5
                scale_input = False

                def gain(self):
                    return torch.ones((H_m,), dtype=torch.float32)

                def __call__(self, x):
                    return x.to(torch.bfloat16)

            lyr.input_layernorm = _FakeNorm()
            lyr.post_attention_layernorm = SimpleNamespace(eps=1e-8)
            lyr.post_attention_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
            lyr.pre_feedforward_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            lyr.post_feedforward_layernorm = SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            lyr.post_feedforward_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
            return lyr

        from sglang_tpu.envs import envs as tpu_envs

        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool

        for fuse_all in (False, True):
            m = object.__new__(MuseSparkTextModel)
            torch.nn.Module.__init__(m)
            m.layers = torch.nn.ModuleList(
                [_mk_lyr(0, fp8_boundary=True, fuse_all_fp8=fuse_all)]
                + [_mk_lyr(i) for i in range(1, 7)]
                + [_mk_lyr(7, fp8_boundary=True, fuse_all_fp8=fuse_all)]
            )
            m.start_layer, m.end_layer = 0, 8
            m.config = SimpleNamespace(rms_norm_eps=1e-6)
            m.prefill_kernels = None
            m.layers_to_capture = ()
            m._decode_norm_layout = 5
            m._decode_col_bridges = 3
            m._w8_pallas_embed_tp = 0
            m._w8_pallas_embed_enabled = False
            m._w9_chip_sharded_bridges = True
            m._w9_all_layers_chip_sharded_ready = True
            m._w9_chip_sharded_tp = 8
            m._w9_chip_sharded_batches = (32, 64, 128, 256, 384, 512)
            m.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
            m._capture_slots_by_layer = {}
            for i in range(7):
                vc = m._pack_step_c_vecs_f32_torch(
                    m.layers[i], m.layers[i + 1].input_layernorm, m.layers[i + 1].self_attn, replicated=False
                )
                if i == 0 and not fuse_all:
                    assert vc is None
                else:
                    assert vc is not None
                    m.layers[i].register_buffer("_w9_step_c_vecs_f32_chip", vc, persistent=False)
            vc_last = m._pack_step_c_vecs_f32_torch(
                m.layers[7], m.norm, m.layers[7].self_attn, replicated=False
            )
            if not fuse_all:
                assert vc_last is None
            else:
                assert vc_last is not None
                m.layers[7].register_buffer("_w9_step_c_vecs_f32_chip", vc_last, persistent=False)

            gen = object.__new__(MuseSparkForConditionalGeneration)
            torch.nn.Module.__init__(gen)
            gen.model = m
            gen.pp_group = m.pp_group

            with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
                kn_st, _ = gen._prepare_step_c_kn_state(
                    warm_tp=8,
                    rpa_m_raw="tp8,d2",
                    step_c_cfgs=((False, True, "tp8,d2", False, False),),
                    eff_b1_moe_b2_super=True,
                    all_chip_sh_ready=True,
                    fuse_l61_pw=SimpleNamespace(get=lambda: True),
                    quest_pw_ok=False,
                    q_top_k_pw=0,
                )
            assert kn_st is not None, f"fuse_all={fuse_all} disarmed!"
            assert kn_st["start_layer"] == 1 and kn_st["kn_end"] == 7 and kn_st["k_layers"] == 6
            assert kn_st["final_norm_only_last"] is False and kn_st["l0_attn_first"] is False

            # Verify _resolve_step_c_kn_plan matches SWAKVPool ordinal mapping (actual_meta_rows == expected_meta_rows)!
            m._w75_step_c_kn_state = kn_st
            m._w75_step_c_kn_ready = True
            l_map = {}
            sc_i, fc_i = 0, 0
            for lid_i in range(8):
                is_s = lid_i % 4 != 3
                l_map[lid_i] = (sc_i if is_s else fc_i, is_s)
                if is_s:
                    sc_i += 1
                else:
                    fc_i += 1

            swa_sub = object.__new__(TpuLayerMajorMHATokenToKVPool)
            swa_sub.start_layer = 0
            swa_sub.layer_num = 6
            swa_sub.num_blocks = 4
            swa_sub.kv_layer_flat = None
            swa_sub.kv_layer_bundle = torch.zeros((6, 4, 256, 1, 4, 128), dtype=torch.float8_e4m3fn)

            ful_sub = object.__new__(TpuLayerMajorMHATokenToKVPool)
            ful_sub.start_layer = 0
            ful_sub.layer_num = 2
            ful_sub.num_blocks = 4
            ful_sub.kv_layer_flat = None
            ful_sub.kv_layer_bundle = torch.zeros((2, 4, 256, 1, 4, 128), dtype=torch.float8_e4m3fn)

            fake_pool = object.__new__(SWAKVPool)
            fake_pool.layers_mapping = l_map
            fake_pool.swa_kv_pool = swa_sub
            fake_pool.full_kv_pool = ful_sub

            t_i32 = torch.zeros((4,), dtype=torch.int32)
            for lyr_k in m.layers:
                lyr_k._w8_bridge_qkv_epi = True
                lyr_k._can_run_b1_moe_superkernel = lambda *_a, **_kw: True
                lyr_k._resolve_step_c_rpa_context = lambda am, _fb, **_kw: {
                    "sw": am.attn.sliding_window_size,
                    "dense2": True,
                    "bd4": False,
                    "rpa_mode_str": "tp8,d2",
                    "k_summary": None,
                    "kv_lens": t_i32,
                    "page_indices": t_i32,
                    "cu_q_lens": t_i32,
                    "cu_kv_lens": t_i32,
                    "distribution": t_i32,
                }
            fake_backend = SimpleNamespace(token_to_kv_pool=fake_pool)
            fb = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                capture_hidden_mode=None,
                attn_backend=fake_backend,
            )
            with (
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
                mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
                mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
            ):
                plan = m._resolve_step_c_kn_plan(
                    layer_idx=1, forward_batch=fb, cos_sin_step=torch.zeros((1, 2, 128), dtype=torch.float32), n_tok=128
                )
            assert plan is not None, f"expected valid K=6 plan for fuse_all={fuse_all}"
            assert tuple(map(tuple, plan["kn_state"]["expected_meta_rows"])) == tuple(kn_st["expected_meta_rows"])

            # Verify MuseSparkTextModel.forward() materializes carried_gated at layer_idx=1 from L0's 4-tuple (Trap #1)
            seen_kn_calls = []
            m.layers[0].self_attn.decode_qkv_epilogue = True
            m.layers[0].forward = lambda *_a, **_kw: (
                torch.zeros((16, H_m), dtype=torch.float32),
                torch.zeros((16, 1, 1, 128), dtype=torch.bfloat16),
                torch.zeros((16, 1, 1, 128), dtype=torch.float8_e4m3fn),
                torch.zeros((16, H_m), dtype=torch.bfloat16),
            )
            m.layers[1].self_attn.forward = lambda *_a, **fkw: (
                assert_pre := fkw.get("precomputed_prepared_qkvg") is not None and fkw.get("return_gated_attn") is True,
                torch.ones((16, H_m), dtype=torch.bfloat16) if assert_pre else None,
            )[1]
            m.layers[7].forward = lambda _pos, st_in, *_a, **_kw: (st_in + 1.0,)
            m.embed_tokens = lambda _ids: torch.zeros((128, H_m), dtype=torch.bfloat16)
            m.rotary_emb = SimpleNamespace(cos_sin_pairs=torch.zeros((32, 2, 128), dtype=torch.float32))
            m._w8_fuse_final_norm = False
            m._w8_chip_sh_attn_layers = False
            m._maybe_forward_step_c_kn = lambda **mkw: (
                seen_kn_calls.append((mkw["layer_idx"], mkw["carried_gated"]))
                or (_FusedGreedyLogits(torch.zeros((128, 1)), torch.zeros((128, 1), dtype=torch.int32)), None, 6)
            )
            m._maybe_forward_step_c_k2 = lambda **_kw: None
            m._maybe_forward_l61_pruned = lambda *_a, **_kw: None
            fb_fwd = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                capture_hidden_mode=None,
                attn_backend=fake_backend,
            )
            with (
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES, "get", return_value=3),
                mock.patch("sglang_tpu.models.muse_spark.get_decode_rope_step_op", return_value=lambda _p, _c: torch.zeros((128, 2, 128), dtype=torch.float32)),
                mock.patch("sglang_tpu.models.muse_spark.can_use_muse_decode_rope_step", return_value=True),
                mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=SimpleNamespace(tp_rank=0, attn_cp_size=1)),
                mock.patch("sglang_tpu.rank_local.rank_slice", side_effect=lambda x, *a, **kw: x[:16]),
                mock.patch("sglang_tpu.models.muse_spark.resolve_kn_weight", return_value=torch.zeros((1, 1), dtype=torch.int8)),
            ):
                m.layers[1].self_attn._buffers["_o_proj_w8k"] = torch.zeros((1, 1), dtype=torch.int8)
                fwd_out = m.forward(torch.zeros((128,), dtype=torch.int32), torch.zeros((128,), dtype=torch.int32), fb_fwd)
            assert len(seen_kn_calls) == 1 and seen_kn_calls[0][0] == 1 and seen_kn_calls[0][1] is not None
            assert isinstance(fwd_out, _FusedGreedyLogits)
        print("W154_K60_BOUNDARY_TRIM_OK")
    finally:
        mip.build_preloaded_replica_plan = orig_bprp


def test_w154_b384_lmh_epilogue_interpret_0ulp_parity():
    """Verify race-checked NaN Interpret 0-ULP parity for _run_fused_lmh_epilogue at b_pad=384, tn=512."""
    from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import (
        _run_fused_lmh_epilogue,
    )

    ws, H = 8, 256
    local_width = 960
    vp = 1024
    org_v = glob_v = ws * local_width
    org_pad = local_width
    cpus = jax.devices("cpu")
    assert len(cpus) >= ws
    mesh = Mesh(np.array(cpus[:ws]), ("model",))
    rng = np.random.default_rng(154384)
    ip = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    w_full = jnp.asarray((rng.standard_normal((H, ws * vp)) * 0.1).astype(np.float32), jnp.float8_e4m3fn)
    sc_full = jnp.asarray(rng.uniform(0.02, 0.08, size=(1, ws * vp)).astype(np.float32))
    orig_pc = pl.pallas_call

    def _pc_interp(fn, *a, **kw):
        kw = dict(kw)
        cp = kw.get("compiler_params")
        cid = getattr(cp, "collective_id", 0) if cp is not None else 0
        kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
        kw["interpret"] = ip
        return orig_pc(fn, *a, **kw)

    b_pad, tn_v = 384, 512
    x = jnp.asarray((rng.standard_normal((b_pad, H)) * 0.25).astype(np.float32), jnp.bfloat16)
    with jax.set_mesh(mesh), mock.patch.object(pl, "pallas_call", side_effect=_pc_interp):
        ref_v, ref_i = jax.shard_map(
            lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                xr, wr, sr,
                world_size=ws, local_width=local_width,
                org_vocab_size=org_v, global_vocab_size=glob_v,
                org_vocab_padded_count=org_pad, logit_scale=0.5,
                tn=1024, fp8_act=False,
            ),
            mesh=mesh,
            in_specs=(P(), P(None, "model"), P(None, "model")),
            out_specs=(P(), P()),
            check_vma=False,
        )(x, w_full, sc_full)

        eff_tn, bm_mxu, use_vc, v_sh, s_sh = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
            b_pad=b_pad, h=H, vp=vp, world_size=ws, tn=tn_v, include_scale_vmem=True
        )
        pr = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)

        def _kern(xr, wr, sr, ov, oi, *sc):
            w_pf, s_pf, w_sem, s_sem = sc[0], sc[1], sc[2], sc[3]
            lmh_mod.prestart_fp8_lm_head_w_dma(
                wr, w_pf, w_sem, tn=eff_tn, vp=vp,
                scale_hbm_ref=sr, scale_vmem_ref=s_pf, scale_sem=s_sem,
            )
            _run_fused_lmh_epilogue(
                xr, wr, sr, ov, oi,
                world_size=ws, local_width=local_width,
                org_vocab_size=org_v, global_vocab_size=glob_v,
                org_vocab_padded_count=org_pad, logit_scale=0.5,
                tn=eff_tn, bm_mxu=bm_mxu, use_vreg_carry=use_vc,
                vmem_shapes=v_sh, sem_shapes=s_sh,
                prestarted_w_buf=w_pf, prestarted_scale_vmem=s_pf,
                prestarted_w_sem=w_sem, prestarted_scale_sem=s_sem,
                compact_imem=True,
            )

        pv, pi = jax.shard_map(
            lambda xr, wr, sr: pl.pallas_call(
                _kern,
                out_shape=(
                    jax.ShapeDtypeStruct((pr, 128), jnp.float32),
                    jax.ShapeDtypeStruct((pr, 128), jnp.int32),
                ),
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ),
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                ),
                scratch_shapes=(
                    v_sh[0], v_sh[-1], s_sh[0], s_sh[-1],
                ),
                compiler_params=pltpu.CompilerParams(collective_id=0),
                interpret=ip,
            )(xr, wr, sr),
            mesh=mesh,
            in_specs=(P(), P(None, "model"), P(None, "model")),
            out_specs=(P(), P()),
            check_vma=False,
        )(x, w_full, sc_full)
        n_ch = pr // 8
        uv = jnp.concatenate([pv[c * 8, :] for c in range(n_ch)], axis=0)[:b_pad].reshape(b_pad, 1)
        ui = jnp.concatenate([pi[c * 8, :] for c in range(n_ch)], axis=0)[:b_pad].reshape(b_pad, 1)
        jax.block_until_ready((ref_v, ref_i, uv, ui))
        assert np.array_equal(np.asarray(uv).view(np.uint32), np.asarray(ref_v).view(np.uint32))
        assert np.array_equal(np.asarray(ui), np.asarray(ref_i))
    print("W154_B384_LMH_INTERPRET_0ULP_OK")


if __name__ == "__main__":
    test_w154_lmh_and_3s_source_routing()
    test_w154_k60_boundary_trim_and_forward_materialization()
    test_w154_b384_lmh_epilogue_interpret_0ulp_parity()
    test_w154_kn_contracts_and_aot()
    print("ALL_W154_TESTS_PASS")
