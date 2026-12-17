# SPDX-License-Identifier: Apache-2.0
"""Unit tests and TPU7x AOT contracts for Wave-156b (B=384 fused LMH & B=128 SH64 BF16 h2s_512)."""

from __future__ import annotations

import gc
import os
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w156b_env(*, lhs_fp8: bool = False) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "weighted"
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


class TestMuseW9KnW156b(unittest.TestCase):
    """Tests for w156-b: B=384 fused LMH context and B=128 SH64 BF16 h2s_512."""

    def test_resolve_fused_kn_lm_head_ctx_b384_and_b128_sh64_bf16_plan(self):
        import torch
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_batch_info import (
            CaptureHiddenMode,
            ForwardMode,
            LogitsOutputMode,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import (
            MuseSparkForConditionalGeneration,
            MuseSparkTextModel,
        )

        gen = object.__new__(MuseSparkForConditionalGeneration)
        torch.nn.Module.__init__(gen)
        gen.pp_group = SimpleNamespace(is_last_rank=True)
        gen.capture_aux_hidden_states = False
        gen.model = SimpleNamespace(layers_to_capture=[], _w75_step_c_kn_ready=True)
        gen.logits_processor = SimpleNamespace(
            compute_input_logprobs=False, expected_aux_hidden_states=None
        )
        fb_ok = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logits_output_mode=LogitsOutputMode.DISTRIBUTED_GREEDY,
            draft_extend_select_index=None,
            token_indices_to_pool=None,
            multi_item_delimiter_indices=None,
            return_logprob=False,
            return_hidden_states=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        fake_meta = {"world_size": 8}
        with (
            mock.patch("sglang.srt.layers.layernorm_sp.runs_sp", return_value=False),
            mock.patch.object(gen, "_resolve_kn_lm_head_static_meta", return_value=fake_meta),
        ):
            for good_b in (32, 64, 128, 384):
                self.assertEqual(gen._resolve_fused_kn_lm_head_ctx(fb_ok, good_b), fake_meta)
            for bad_b in (1, 16, 256, 512):
                self.assertIsNone(gen._resolve_fused_kn_lm_head_ctx(fb_ok, bad_b))

        # Verify _resolve_step_c_kn_plan wires hoist_2s_kn=True -> lmh_tn=512 on B=128 SH64 BF16,
        # while B=128 SH128 BF16 stays lmh_tn=1024.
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

        for sh_grp, exp_tn in ((64, 512), (128, 1024)):
            rm_f = f"tp8,d2,shared{sh_grp}"
            ctx_swa = dict(
                kv_lens=torch.zeros((128,), dtype=torch.int32),
                page_indices=torch.zeros((128 * 4,), dtype=torch.int32),
                cu_q_lens=t_zero.to(torch.int32),
                cu_kv_lens=t_zero.to(torch.int32),
                distribution=torch.zeros((3,), dtype=torch.int32),
                rpa_mode_str="tp8,d2",
                sw=2048,
                dense2=True,
                bd4=False,
            )
            ctx_ful = dict(
                kv_lens=torch.zeros((128,), dtype=torch.int32),
                page_indices=torch.zeros((128 * 544,), dtype=torch.int32),
                cu_q_lens=t_zero.to(torch.int32),
                cu_kv_lens=t_zero.to(torch.int32),
                distribution=torch.zeros((3 + (128 // sh_grp),), dtype=torch.int32),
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
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_id=lid), rotary_emb=None, decode_attn_gate_fuse=True),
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
            fake_backend = SimpleNamespace(token_to_kv_pool=swa_pool)
            with (
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8, "get", return_value=False),
                mock.patch.object(ms_mod, "_decode_max_tokens", return_value=512),
                mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
                mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
            ):
                plan = m._resolve_step_c_kn_plan(
                    layer_idx=0,
                    forward_batch=SimpleNamespace(forward_mode=ForwardMode.DECODE, capture_hidden_mode=None),
                    cos_sin_step=None,
                    n_tok=128,
                    fused_lm_head_ctx=lmh_ctx,
                    require_l0_first=True,
                )
            self.assertIsNotNone(plan)
            self.assertIsNotNone(plan["lmh_cfg"])
            self.assertEqual(plan["lmh_cfg"][5], exp_tn)

    def test_b128_sh64_bf16_h2s512_aot_contract(self):
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(
            np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        s = jax.ShapeDtypeStruct
        orig_pc = pl.pallas_call
        k_vecs, k_moe, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = 63, 62, 256, 4096, 4096, 8192, 512, 4, 8192
        b_w, pps_s, pps_f = 128, 34, 544
        r_pair = b_w // 4
        vcols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(
            pre_cols=4096, post_cols=h_dim, qkv_cols=1280, gate_cols=1024)) + 127) // 128) * 128
        vp, lw = 25600, 25256
        raw_args = [
            s((k_moe, 4), jnp.int32), s((r_pair, hidden), jnp.float32),
            s((b_w,), jnp.int32), s((b_w * pps_s,), jnp.int32), s((b_w * pps_f,), jnp.int32),
            s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((4,), jnp.int32),
            s((k_moe, 1024, hidden), jnp.float8_e4m3fn), s((k_moe, hidden, 4096), jnp.float8_e4m3fn),
            s((k_moe, hidden, e_tot), jnp.bfloat16),
            s((k_moe, e_tot // 8, h_dim, n1_dim), jnp.float4_e2m1fn), s((k_moe, e_tot // 8, h_dim // sb, n1_dim), jnp.bfloat16),
            s((k_moe, e_tot // 8, i_dim, h_dim), jnp.float4_e2m1fn), s((k_moe, e_tot // 8, i_dim // sb, h_dim), jnp.bfloat16),
            s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
            s((k_moe, hidden, 1280), jnp.float8_e4m3fn), s((k_moe, hidden, 1024), jnp.float8_e4m3fn),
            s((k_vecs, 2, vcols), jnp.float32),
            s((16, 76, 256, 1, 4, 128), jnp.float8_e4m3fn), s((46, 560, 256, 1, 4, 128), jnp.float8_e4m3fn),
            s((b_w, 2, 128), jnp.float32),
            s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn), s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
            s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn), s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
            s((k_moe, 4, 8 * n_rep), jnp.int32),
            s((hidden, vp), jnp.float8_e4m3fn), s((1, vp), jnp.float32),
        ]

        for sh_grp, lmh_tn, exp_h2s, do_aot in ((64, 512, True, True), (128, 1024, False, False)):
            _set_w156b_env(lhs_fp8=False)
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

            with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh8):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in raw_args)
                lowered = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1], None, a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                            a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21],
                            cos_sin_step=a[22], rep_w1_stack=a[23], rep_s1_stack=a[24],
                            rep_w2_stack=a[25], rep_s2_stack=a[26], replica_meta_stack=a[27],
                            world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047,
                            rpa_mode_str_swa="w8,c1024,batchfull,dyn4k",
                            rpa_mode_str_ful=f"w8,c4096,shared{sh_grp},q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest",
                            kv_pack_dense2=True, kv_pack_bd4=False, replica_cost_mode="weighted",
                            ep_axis_name="model", allow_large_b=True,
                            final_norm_only_last=True, final_eps=1e-6, final_scale_input=True,
                            lmh_w8k=a[28], lmh_scale=a[29],
                            lmh_local_width=lw, lmh_org_vocab_size=202048,
                            lmh_global_vocab_size=202048, lmh_org_vocab_padded_count=lw,
                            lmh_logit_scale=0.5, lmh_tn=lmh_tn, lmh_prefetch=True,
                            lmh_compact_imem=True, l0_attn_first=True,
                        ),
                        mesh=mesh8, in_specs=(P(),) * len(raw_args), out_specs=(P(), P(), P()), check_vma=False,
                    )
                ).lower(*sh)
                if do_aot:
                    comp = lowered.compile()
                    im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                    del comp
                    self.assertGreater(im_kb, 0.0)
                    self.assertLessEqual(im_kb, 7500.0)
            self.assertEqual(seen[0]["hoist_2s_b2"], exp_h2s)
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
