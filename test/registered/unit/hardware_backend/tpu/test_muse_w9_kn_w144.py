# SPDX-License-Identifier: Apache-2.0
"""TPU7x AOT contracts, muse_spark routing/plan checks, and IMEM bounds for Wave-144."""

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


def _set_w144_env(tp: int, *, lhs_fp8: bool = True) -> None:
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


def test_w144_b128_shared_lmh_tn_routing_and_plan():
    """Verify w144 _select_kn_fused_lm_head_tn & _resolve_step_c_kn_plan across TP=8 B=128 shared regimes."""
    import torch
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkTextModel,
        _select_kn_fused_lm_head_tn,
    )

    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=544, is_shared_ful=True) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=544, is_shared_ful=True, hoist_2s_en=False) == 1024
    assert _select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=544, is_shared_ful=True, hoist_2s_en=True) == 512

    m = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m)
    m._capture_slots_by_layer = {}
    m.pp_group = SimpleNamespace(world_size=1)
    rm_s = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"

    class _FakePool(TpuLayerMajorMHATokenToKVPool):
        def __init__(self):
            self.layer_num = 1
            self.num_blocks = 8
            self.start_layer = 0
            self.kv_layer_flat = torch.zeros((8, 256, 1, 4, 128), dtype=torch.int8)

    fake_pool = _FakePool()
    fake_backend = SimpleNamespace(token_to_kv_pool=fake_pool)
    fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, capture_hidden_mode=CaptureHiddenMode.NULL)
    lmh_ctx = {
        "world_size": 8,
        "local_width": 25256,
        "org_vocab_size": 202048,
        "global_vocab_size": 202048,
        "org_vocab_padded_count": 25256,
        "logit_scale": 0.5,
        "w8k": torch.zeros((8192, 25600), dtype=torch.int8),
        "scale": torch.ones((25600,), dtype=torch.float32),
    }

    class _FakeLayer:
        def __init__(self, lid: int, is_swa: bool):
            self._w8_bridge_qkv_epi = True
            self.self_attn = SimpleNamespace(
                decode_attn_gate_fuse=True,
                rotary_emb=(object() if is_swa else None),
                attn=SimpleNamespace(layer_id=lid),
            )

        def _can_run_b1_moe_superkernel(self, *_a, **_k) -> bool:
            return True

        def _resolve_step_c_rpa_context(self, attn_mod, *_a, **_k):
            is_swa = attn_mod.attn.layer_id != 2
            return m._test_swa_ctx if is_swa else m._test_ful_ctx

    m.layers = [_FakeLayer(i, i != 2) for i in range(4)]
    m._w75_step_c_kn_ready = True

    cases = [
        # (sh_grp, shfp8, lhs_fp8, expected_tn)
        (64, True, True, 512),
        (64, True, False, 512),
        (64, False, True, 512),
        (128, True, True, 512),
        (64, False, False, 1024),
        (128, True, False, 1024),
    ]
    for sh_grp, shfp8, fp8, exp_tn in cases:
        _set_w144_env(8, lhs_fp8=fp8)
        dt = "shfp8," if shfp8 else ""
        rm_f = f"w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{dt}foldcol,batch4,swanoz,noquest"
        kv_lens_t = torch.zeros((128,), dtype=torch.int32)
        cu_q_t = torch.zeros((129,), dtype=torch.int32)
        cu_kv_t = torch.zeros((129,), dtype=torch.int32)
        m._test_swa_ctx = {
            "sw": 2047,
            "dense2": True,
            "bd4": False,
            "rpa_mode_str": rm_s,
            "page_indices": torch.zeros((128 * 34,), dtype=torch.int32),
            "kv_lens": kv_lens_t,
            "cu_q_lens": cu_q_t,
            "cu_kv_lens": cu_kv_t,
            "distribution": torch.zeros((3,), dtype=torch.int32),
        }
        m._test_ful_ctx = {
            "sw": None,
            "dense2": True,
            "bd4": False,
            "rpa_mode_str": rm_f,
            "page_indices": torch.zeros((128 * 544,), dtype=torch.int32),
            "kv_lens": kv_lens_t,
            "cu_q_lens": cu_q_t,
            "cu_kv_lens": cu_kv_t,
            "distribution": torch.zeros((3 + (128 // sh_grp),), dtype=torch.int32),
        }
        m._w75_step_c_kn_state = {
            "tp": 8,
            "num_replicas": 0,
            "start_layer": 0,
            "k_layers": 4,
            "has_rope_any": True,
            "l0_attn_first": True,
            "final_norm_only_last": True,
            "has_free_params": False,
            "expected_meta_rows": ((0, 0, 0, 1), (0, 1, 0, 1), (1, 2, 2, 0), (0, 3, 0, 1)),
            "rm_swa": rm_s,
            "rm_ful_opts": (rm_f,),
            "wo_stack": torch.zeros((4, 1024, 8192), dtype=torch.int8),
            "wo_tp2_stack": None,
            "w1_stack": torch.zeros((4, 32, 4096, 8192), dtype=torch.int8),
            "s1_stack": torch.zeros((4, 32, 8, 8192), dtype=torch.bfloat16),
        }
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch.object(ms_mod, "_decode_max_tokens", return_value=512),
            mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
            mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
        ):
            plan = m._resolve_step_c_kn_plan(
                layer_idx=0,
                forward_batch=fb,
                cos_sin_step=torch.zeros((128, 2, 128), dtype=torch.float32),
                n_tok=128,
                fused_lm_head_ctx=lmh_ctx,
                require_l0_first=True,
            )
            assert plan is not None and plan["lmh_cfg"] is not None
            assert plan["lmh_cfg"][5] == exp_tn, (sh_grp, shfp8, fp8, plan["lmh_cfg"][5], exp_tn)
    print("W144_B128_SHARED_ROUTING_AND_PLAN_OK")


def test_w144_kn_contracts_and_aot():
    """Verify K=62 TPU7x AOT contracts, unroll_m16_gmm2 guards, hoist_2s_b2 tn=512, and IMEM bounds."""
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
        shfp8: bool = True,
        lhs_fp8: bool = True,
        with_lmh: bool = False,
        lmh_tn: int = 512,
        compile_aot: bool = True,
    ):
        _set_w144_env(tp, lhs_fp8=lhs_fp8)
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
            dt = "shfp8," if shfp8 else ""
            rm_f = f"{pfx}w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{dt}foldcol,batch4,swanoz,noquest"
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
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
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

    # Pillar 1: TP=16 B=512 32K BF16 unroll_m16_gmm2=True + 16K False guard (Wave-148 enables 64K/128K ug2=True)
    for ps_i, pf_i, exp_ug2, do_aot, cap_kb in (
        (68, 68, True, True, 7600.0),
        (32, 32, False, False, 0.0),
        (68, 132, True, False, 0.0),
        (68, 260, True, False, 0.0),
    ):
        kw, _, im_kb = _run_case(
            16, 512, ps_i, pf_i, sh_grp=0, lhs_fp8=False, with_lmh=False, compile_aot=do_aot
        )
        assert kw["cfg"].unroll_m16_gmm2 is exp_ug2, (ps_i, pf_i, kw["cfg"].unroll_m16_gmm2)
        if do_aot:
            assert 0.0 < im_kb <= cap_kb, (ps_i, pf_i, im_kb, cap_kb)

    # Pillar 2: TP=8 B=128 shared hoist_2s_b2=True -> lmh_tn=512 vs hoist_2s_b2=False -> lmh_tn=1024
    for sg_i, shfp8_i, fp8_i, exp_h2s, exp_tn, cap_kb in (
        (64, True, True, True, 512, 7200.0),
        (64, True, False, True, 512, 7200.0),
        (64, False, True, True, 512, 7200.0),
        (128, True, True, True, 512, 7200.0),
        (64, False, False, False, 1024, 7400.0),
        (128, True, False, False, 1024, 7600.0),
    ):
        kw, nm, im_kb = _run_case(
            8, 128, 34, 544, sh_grp=sg_i, shfp8=shfp8_i, lhs_fp8=fp8_i,
            with_lmh=True, lmh_tn=exp_tn, compile_aot=True,
        )
        assert kw["use_3scope"] is False and kw["fuse_lm_head_argmax"] is True
        assert kw["hoist_2s_b2"] is exp_h2s and kw["lmh_tn"] == exp_tn
        assert "_fnlmh_" in nm, nm
        assert 0.0 < im_kb <= cap_kb, (sg_i, shfp8_i, fp8_i, im_kb, cap_kb)

    print("W144_AOT_AND_CONTRACTS_OK")


if __name__ == "__main__":
    test_w144_b128_shared_lmh_tn_routing_and_plan()
    test_w144_kn_contracts_and_aot()
    print("ALL_W144_TESTS_PASS")
