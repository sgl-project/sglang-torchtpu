# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-159:
- TP=8 B=384 4K non-shared outer_b2_nobar=True (BF16 & W4A8; excl. 16K/SH64/SH128)
- TP=8 B=64 SH64 BF16 hoist_2s_en=True
- TP=8 B=128 SH128 BF16 hoist_2s_en=True + lmh_tn=512
"""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import gc
import io
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w159_env(*, lhs_fp8: bool = False) -> None:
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


class TestMuseW9KnW159(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-159."""

    def test_ast_compile_and_zero_bare_env_in_w159_files(self):
        repo = Path(__file__).resolve().parents[5]
        for rel in (
            "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py",
            "sglang_tpu/models/muse_spark.py",
        ):
            src = (repo / rel).read_text()
            tree = ast.parse(src, filename=rel)
            compile(tree, rel, "exec")
            if rel.endswith("b1_moe_b2_kn_kernel.py"):
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "os"
                        and node.attr in ("environ", "getenv")
                    ):
                        self.fail(f"Bare os.{node.attr} in {rel}")

    def test_resolve_step_c_kn_plan_b128_sh128_bf16_h2s512(self):
        import torch
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import MuseSparkTextModel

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

        for sh_grp, exp_tn in ((64, 512), (128, 512)):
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
                    self_attn=SimpleNamespace(
                        attn=SimpleNamespace(layer_id=lid), rotary_emb=None, decode_attn_gate_fuse=True
                    ),
                    _w8_bridge_qkv_epi=True,
                    _resolve_step_c_rpa_context=lambda am, _fb, **_kw: ctx_swa if am.attn.layer_id == 0 else ctx_ful,
                    _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
                )
                for lid in (0, 1)
            ]
            m._w75_step_c_kn_state = dict(
                tp=8, start_layer=0, k_layers=2, num_replicas=0, l0_attn_first=True,
                final_norm_only_last=True, final_eps=1e-5, final_scale_input=False,
                has_rope_any=False, has_free_params=False, wo_stack=t_zero, wo_tp2_stack=t_zero,
                expected_meta_rows=((0, 0, 0, 0), (1, 0, 0, 0)), rm_swa="tp8,d2", rm_ful_opts=(rm_f,),
            )
            lmh_ctx = {
                "world_size": 8, "local_width": 25256, "org_vocab_size": 202048,
                "global_vocab_size": 202048, "org_vocab_padded_count": 25256,
                "logit_scale": 0.5, "w8k": t_zero, "scale": t_zero,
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
                    cos_sin_step=None, n_tok=128, fused_lm_head_ctx=lmh_ctx, require_l0_first=True,
                )
            self.assertIsNotNone(plan)
            self.assertIsNotNone(plan["lmh_cfg"])
            self.assertEqual(plan["lmh_cfg"][5], exp_tn)

    def test_w159_kn_contracts_and_tpu7x_aot(self):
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
        k_vecs, k_moe, e_tot, h_dim, i_dim, n1_dim, sb, n_rep, hidden = (
            63, 62, 256, 4096, 4096, 8192, 512, 4, 8192
        )

        def _run_case(
            tp: int,
            b_w: int,
            pps_s: int,
            pps_f: int,
            *,
            lhs_fp8: bool = False,
            sh_grp: int = 0,
            shfp8: bool = False,
            with_lmh: bool = False,
            lmh_tn: int = 1024,
            compile_aot: bool = False,
        ):
            _set_w159_env(lhs_fp8=lhs_fp8)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            phys = 256 if tp == 8 else 128
            rm_s = "w8,c1024,batchfull,dyn4k" if tp == 8 else ""
            if sh_grp > 0:
                sh_tok = "shfp8," if shfp8 else ""
                rm_f = (
                    f"{'w8,c4096,' if tp == 8 else ''}shared{sh_grp},"
                    f"q256,pbf16,batchfull,{sh_tok}foldcol,batch4,swanoz,noquest"
                )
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
                s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32),
                s((4 if sh_grp > 0 else 3,), jnp.int32),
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
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                    seen.append(dict(fn.keywords))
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
                            lmh_local_width=lw, lmh_org_vocab_size=202048,
                            lmh_global_vocab_size=202048, lmh_org_vocab_padded_count=lw,
                            lmh_logit_scale=0.5, lmh_tn=lmh_tn, lmh_prefetch=True,
                            lmh_compact_imem=True, l0_attn_first=True,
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
            return seen[0], im_kb

        # 1. TP=8 B=384 4K non-shared outer_b2_nobar=True (BF16 & W4A8; excl. 16K/SH64/SH128/B=512)
        for pps_i, sg_v, fp8_v, exp_ob2, do_aot, cap_kb in (
            (2, 0, False, True, False, 0.0),
            (8, 0, False, True, True, 9200.0),
            (8, 0, True, True, True, 9200.0),
            (32, 0, False, False, False, 0.0),
            (544, 64, False, False, False, 0.0),
            (544, 128, False, False, False, 0.0),
        ):
            kw, im_kb = _run_case(
                8, 384, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, compile_aot=do_aot,
            )
            self.assertIs(kw["outer_b2_nobar"], exp_ob2, (pps_i, sg_v, fp8_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))
        kw_512, _ = _run_case(8, 512, 8, 8, lhs_fp8=False)
        self.assertFalse(kw_512["outer_b2_nobar"])

        # 2. TP=8 B=64 SH64 BF16 & B=128 SH128 BF16 hoist_2s_en=True + K=62 AOT
        for b_w, sg_v, lmh_tn, cap_kb in (
            (64, 64, 1024, 7800.0),
            (128, 128, 512, 7500.0),
        ):
            kw, im_kb = _run_case(
                8, b_w, 34, 544, lhs_fp8=False, sh_grp=sg_v, shfp8=False,
                with_lmh=True, lmh_tn=lmh_tn, compile_aot=True,
            )
            self.assertTrue(kw["hoist_2s_b2"], (b_w, sg_v))
            self.assertEqual(kw["lmh_tn"], lmh_tn)
            self.assertTrue(0.0 < im_kb <= cap_kb, (b_w, sg_v, im_kb))

        # Guards: TP=8 B=256 SH64, TP=8 B=128 SH32, and TP=16 B=256 SH64 keep hoist_2s_b2=False
        for tp_g, b_g, sg_g in ((8, 256, 64), (8, 128, 32), (16, 256, 64)):
            kw_g, _ = _run_case(tp_g, b_g, 34, 544, lhs_fp8=False, sh_grp=sg_g, shfp8=False)
            self.assertFalse(kw_g["hoist_2s_b2"], (tp_g, b_g, sg_g))

    def test_w159_rpad_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity on D2 4K non-shared & SH64/SH128 BF16 paths."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod

        rng = np.random.default_rng(1592026)
        ip_eager = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        for b_p, pps_p, sh_grp, rm in (
            (64, 8, 0, "w8,c1024,batchfull,dyn4k"),
            (64, 36, 64, "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"),
            (128, 36, 128, "w8,c4096,shared128,q256,pbf16,batchfull,foldcol,batch4,swanoz,noquest"),
        ):
            phys, n_qh, gate_c = 256, 8, 1024
            sh_pg = 28 if sh_grp > 0 else 0
            pool_p = b_p * pps_p + 16
            if sh_grp > 0:
                pg_mat = np.zeros((b_p, pps_p), dtype=np.int32)
                sh_ids = np.arange(sh_pg, dtype=np.int32)
                for i in range(b_p):
                    pg_mat[i, :sh_pg] = sh_ids
                    pg_mat[i, sh_pg:] = sh_pg + i * (pps_p - sh_pg) + np.arange(pps_p - sh_pg, dtype=np.int32)
                kvl_np = rng.integers(sh_pg * 512 + 1, pps_p * 512 - 16, size=(b_p,), dtype=np.int32)
                dt = jnp.asarray([b_p, b_p, b_p] + [sh_pg] * (b_p // sh_grp), jnp.int32)
                sh_pages_arg = jnp.asarray(np.full((b_p // sh_grp,), sh_pg, dtype=np.int32))
            else:
                pg_mat = rng.permutation(pool_p)[: b_p * pps_p].astype(np.int32).reshape(b_p, pps_p)
                kvl_np = rng.integers(512, pps_p * 512 - 16, size=(b_p,), dtype=np.int32)
                dt = jnp.asarray([b_p, b_p, b_p], jnp.int32)
                sh_pages_arg = None
            kvc = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(pool_p, phys, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            q = jnp.asarray(rng.standard_normal((1, b_p, n_qh, 2, 128)) * 0.1, jnp.bfloat16)
            km = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(b_p, 1, 4, 128), dtype=np.uint8)),
                jnp.float8_e4m3fn,
            )
            gt = jnp.asarray(rng.standard_normal((b_p, gate_c)) * 0.1, jnp.bfloat16)
            cq = jnp.arange(b_p + 1, dtype=np.int32)
            ckv = jnp.arange(b_p + 1, dtype=np.int32) * (pps_p * 512)

            def _invoke():
                return rpa_mod.run_decode_fast_rpa(
                    q, km, None, kvc, jnp.asarray(kvl_np), jnp.asarray(pg_mat.reshape(-1)), cq, ckv, dt,
                    sm_scale=64.0 ** -0.5, sliding_window=None, k_scale=1.0, v_scale=1.0,
                    mode_str=rm, decode_query_size=1, fused_out_pack=2,
                    prepared_inputs=True, gate=gt, out_norm_eps=1e-5,
                    kv_pack_dense2=True, kv_pack_bd4=False,
                    shared_pages=sh_pages_arg, interpret=ip_eager,
                )

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                o0, k0 = _invoke()
                o1, k1 = _invoke()
            logs = buf.getvalue()
            self.assertNotIn("race", logs.lower(), logs)
            o0_np = np.asarray(o0)
            self.assertTrue(np.all(np.isfinite(o0_np.astype(np.float32))))
            np.testing.assert_array_equal(o0_np.view(np.uint16), np.asarray(o1).view(np.uint16))
            np.testing.assert_array_equal(np.asarray(k0).view(np.uint8), np.asarray(k1).view(np.uint8))
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
