# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-170:
- TP=16 B=128 SH32 W4A8 nc1024_small_m=False (-271.8/-343.2us 19/19, -608.0KB IMEM, 0-ULP; excl. SH32 BF16, SH64/128, 32K/64K)
- TP=16 B=64 10K..12K BF16 (20 <= pps <= 24) nc1024_small_m=False (-35..-94us, -96.5KB IMEM, 0-ULP; excl. <=8K/16K/>=24K/W4A8/SH*)
- TP=8 B=64 8K BF16 (16 <= pps <= 20) nc1024_small_m=False (-12.7..-44.2us, -82.5KB IMEM, 0-ULP; excl. <=4K/16K/W4A8/SH*)
- TP=8 B=128 16K W4A8 (pps <= 32) fast_plan=1 (-38.1..-45.8us 3/3 waves, -83.5KB IMEM, 0-ULP; preserves pps=34 guards)
- TP=8 B=256 16K W4A8 (28 <= pps <= 36) b2_compact_imem=False (-65.4..-67.7us, 0-ULP; excl. 8K/>=32K/BF16/SH*)
- TP=8 B=128 2K (3 <= pps <= 5) _select_kn_fused_lm_head_tn=1024 (-64.7..-108.9us, -370KB IMEM, 0-ULP; 1K stays None)
"""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import dataclasses
import gc
import io
import os
from pathlib import Path
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w170_env(tp: int, *, lhs_fp8: bool = False, min_batch: int = 128) -> None:
    os.environ["SGLANG_TPU_KV_PACK_HEADS"] = "0"
    os.environ["SGLANG_TPU_KV_PACK_DENSE2"] = "1" if tp == 8 else "0"
    os.environ["SGLANG_TPU_KV_PACK_BD4"] = "0" if tp == 8 else "1"
    os.environ["SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK"] = "512"
    os.environ["SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES"] = "1"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_SLOTS"] = "4"
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE"] = "tiles" if tp == 16 else "weighted"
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH"] = str(min_batch)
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


class TestMuseW9KnW170(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-170."""

    def test_ast_compile_and_zero_bare_env_in_w170_files(self):
        repo = Path(__file__).resolve().parents[5]
        for rel in (
            "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py",
            "sglang_tpu/models/muse_spark.py",
        ):
            src = (repo / rel).read_text()
            tree = ast.parse(src, filename=rel)
            compile(tree, rel, "exec")
            nodes = [tree]
            if rel.endswith("muse_spark.py"):
                nodes = [
                    n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "_select_kn_fused_lm_head_tn"
                ]
                self.assertEqual(len(nodes), 1)
            for root_node in nodes:
                for node in ast.walk(root_node):
                    if (
                        isinstance(node, ast.Attribute)
                        and isinstance(node.value, ast.Name)
                        and node.value.id == "os"
                        and node.attr in ("environ", "getenv")
                    ):
                        self.fail(f"Bare os.{node.attr} in {rel}")

    def test_w170_kn_contracts_and_tpu7x_aot(self):
        from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn
        from sglang_tpu.muse_megakernel.decode import (
            b1_moe_b2_k2_kernel as mkk2,
            b1_moe_b2_kn_kernel as mkkn,
        )

        # 0. TP=8 B=128 2K (3 <= pps <= 5) -> 1024; 1K (pps <= 2) -> None; TP=16 -> None
        for pps_v, exp_tn in ((1, None), (2, None), (3, 1024), (4, 1024), (5, 1024), (8, 1024), (9, 512)):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=128, pps_ful=pps_v, is_shared_ful=False), exp_tn)
            self.assertIsNone(_select_kn_fused_lm_head_tn(tp=16, n_tok=128, pps_ful=pps_v, is_shared_ful=False))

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
            min_batch: int = 128,
            sh_grp: int = 0,
            shfp8: bool = False,
            fnol: bool = True,
            with_lmh: bool = False,
            lmh_tn: int = 1024,
            compile_aot: bool = False,
        ):
            _set_w170_env(tp, lhs_fp8=lhs_fp8, min_batch=min_batch)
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
                s((3 + (b_w // sh_grp) if sh_grp > 0 else 3,), jnp.int32),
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

            out_sp = (P(), P(), P()) if (with_lmh or (not fnol)) else (P(), P())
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
                            final_norm_only_last=fnol, final_eps=1e-6, final_scale_input=True,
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

        # 1. TP=16 B=128 SH32 W4A8 nc1024_small_m=False + guards (SH64/128/32K/4K stay True) + K=62 AOT
        for pps_i, fp8_v, sg_v, exp_nc, do_aot, cap_kb in (
            (544, True, 32, False, True, 6500.0),
            (544, True, 64, True, False, 0.0),
            (544, True, 128, True, False, 0.0),
            (64, True, 0, True, False, 0.0),
            (8, True, 0, True, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                16, 128, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=False, compile_aot=do_aot,
            )
            self.assertIs(kw["cfg"].nc1024_small_m, exp_nc, (pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, sg_v, im_kb))

        # 2. TP=16 B=64 10K..12K BF16 & TP=8 B=64 8K BF16 nc1024_small_m=False + guards + K=62 AOT
        for tp_v, pps_i, fp8_v, sg_v, exp_nc, do_aot, cap_kb in (
            (16, 20, False, 0, False, False, 0.0),
            (16, 24, False, 0, False, True, 5800.0),
            (16, 16, False, 0, True, False, 0.0),
            (16, 32, False, 0, True, False, 0.0),
            (16, 24, True, 0, True, False, 0.0),
            (16, 544, False, 32, True, False, 0.0),
            (8, 16, False, 0, False, True, 6000.0),
            (8, 4, False, 0, True, False, 0.0),
            (8, 32, False, 0, True, False, 0.0),
            (8, 16, True, 0, True, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                tp_v, 64, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, min_batch=(64 if fp8_v else 128), sh_grp=sg_v, shfp8=False, compile_aot=do_aot,
            )
            self.assertIs(kw["cfg"].nc1024_small_m, exp_nc, (tp_v, pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (tp_v, pps_i, im_kb))

        # 3. TP=8 B=128 16K W4A8 (pps<=32) fast_plan=1 + pps=34/40 guards + 2K fused LMH K=62 AOT
        for pps_i, fp8_v, with_lmh, exp_fp, do_aot, cap_kb in (
            (32, True, False, 1, True, 6500.0),
            (34, True, False, 2, False, 0.0),
            (40, True, False, 2, False, 0.0),
            (4, False, True, 1, True, 6200.0),
        ):
            kw, nm, im_kb = _run_case(
                8, 128, pps_i, pps_i,
                lhs_fp8=fp8_v, with_lmh=with_lmh, lmh_tn=1024, compile_aot=do_aot,
            )
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, (pps_i, fp8_v))
            if with_lmh:
                self.assertIn("_fnlmh_", nm)
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))

        # 4. TP=8 B=256 16K W4A8 b2_compact_imem=False + guards + K=62 AOT
        for pps_i, fp8_v, sg_v, exp_b2c, do_aot, cap_kb in (
            (32, True, 0, False, True, 7000.0),
            (16, True, 0, True, False, 0.0),
            (64, True, 0, True, False, 0.0),
            (32, False, 0, True, False, 0.0),
            (544, True, 64, True, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                8, 256, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=False, compile_aot=do_aot,
            )
            self.assertIs(kw["b2_compact_imem"], exp_b2c, (pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))

    def test_w170_nc0_fp1_b2_nocim_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity for nc1024_small_m=False, fast_plan=1, and b2_compact_imem=False."""
        from sglang_tpu.kernels import decode_collective_bridges_w8 as w8
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
            _E_TOTAL,
            _H,
            build_muse_sparse_scratch_shapes,
            default_sparse_decode_config,
            plan_and_prime_muse_sparse_from_vmem,
            run_muse_sparse_experts_and_rs_from_vmem,
        )
        from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(1702026)

        # 1. TP=16 B=64 BF16 nc0 vs nc1 & TP=8 B=128 W4A8 fast_plan=1 vs 2 NaN/race Interpret 0-ULP parity
        for ws, b_w, lhs_fp8, cfg_patch_a, cfg_patch_b in (
            (16, 64, False, {"nc1024_small_m": True}, {"nc1024_small_m": False}),
            (8, 128, True, {"fast_plan": 2}, {"fast_plan": 1}),
        ):
            sb = 512
            e_loc = _E_TOTAL // ws
            x_in = jnp.asarray(rng.normal(0.0, 0.3, (b_w, _H)).astype(np.float32), jnp.bfloat16)
            norm_v = jnp.ones((1, _H), dtype=jnp.bfloat16) * jnp.bfloat16(0.25)
            w1_loc = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, _H // 8, 2 * _H), dtype=np.uint32), jnp.uint32)
            s1_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, 2 * _H)).astype(np.float32), jnp.bfloat16)
            w2_loc = jnp.asarray(rng.integers(0, 1 << 32, size=(e_loc, _H // 8, _H), dtype=np.uint32), jnp.uint32)
            s2_loc = jnp.asarray(rng.uniform(0.02, 0.08, (e_loc, _H // sb, _H)).astype(np.float32), jnp.bfloat16)
            logits = np.full((b_w, _E_TOTAL), -8.0, dtype=np.float32) + rng.normal(0, 0.02, (b_w, _E_TOTAL)).astype(np.float32)
            for e_neu in (16, 32, 48, 64, 80, 96, 112):
                logits[:, e_neu] += 14.0
            logits[:20, 0] += 13.0
            logits[20:, 113] += 13.0
            bias_z = jnp.zeros((1, _E_TOTAL), dtype=jnp.float32)

            _set_w170_env(ws, lhs_fp8=lhs_fp8, min_batch=128)
            base_cfg = dataclasses.replace(
                default_sparse_decode_config(b_w, ws, sb),
                weight_mode="stream3",
                tile_m=(32 if b_w == 64 else 64),
                m_buckets=((16, 32) if b_w == 64 else (16, 64)),
                lhs_fp8=lhs_fp8,
                route_fast=True,
                fast_gs=True,
                pair_rs=True,
                bridge_ag=(ws == 16),
                spec_prime_parts=0,
                spec_skip_replicated=False,
            )

            def _run_cfg(patch_kw: dict) -> np.ndarray:
                cfg = dataclasses.replace(base_cfg, **patch_kw)
                sc_shapes = list(
                    build_muse_sparse_scratch_shapes(
                        ep=ws, batch_size=b_w, scale_block=sb, s1_dtype=s1_loc.dtype, s2_dtype=s2_loc.dtype,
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
                        ep=ws, batch_size=b_w, scale_block=sb, num_replicas=0,
                        replica_cost_mode=("tiles" if ws == 16 else "weighted"), cfg=cfg, zero_and_pack=True,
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
                        ep=ws, batch_size=b_w, scale_block=sb, return_sharded=True,
                        ep_axis_name="model", cfg=cfg,
                        x_is_3d=False, wait_entry_barrier=False, write_output_ref=False,
                        stop_stage="experts", early_exit_fn=_dump_accum,
                    )

                return np.asarray(
                    pl.pallas_call(
                        _kern,
                        out_shape=jax.ShapeDtypeStruct((b_w, _H // 128, 128), jnp.float32),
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
                ref_cfg = _run_cfg(cfg_patch_a)
                got_cfg = _run_cfg(cfg_patch_b)
            self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
            self.assertTrue(np.all(np.isfinite(got_cfg)))
            self.assertGreater(float(np.max(np.abs(got_cfg[:20]))), 0.0)
            np.testing.assert_array_equal(got_cfg.view(np.uint32), ref_cfg.view(np.uint32))

        # 2. TP=8 B=256 _run_chip_b2_vmem_core compact_imem=False vs True NaN/race Interpret 0-ULP parity
        tp_b2, bw_b2 = 8, 256
        cpus = jax.devices("cpu")
        self.assertGreaterEqual(len(cpus), tp_b2)
        mesh_b2 = Mesh(np.array(cpus[:tp_b2]), ("model",))
        r_pair = bw_b2 // (tp_b2 // 2)
        rows_per_rank = bw_b2 // tp_b2
        hidden, half = 8192, 4096
        qkv_cols, gate_cols = 1280, 1024

        def _put(arr, dt, pspec):
            return jax.device_put(jnp.asarray(arr, dt), NamedSharding(mesh_b2, pspec))

        moe_sh = _put(rng.normal(0, 0.05, (tp_b2, rows_per_rank, half)).astype(np.float32), jnp.bfloat16, P("model"))
        stream_all = _put(rng.normal(0, 0.05, (tp_b2, r_pair, hidden)).astype(np.float32), jnp.float32, P("model"))
        w_post = _put(rng.normal(0, 0.05, (tp_b2, half, half)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        w_qkv = _put(rng.normal(0, 0.05, (tp_b2, hidden, qkv_cols)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        w_gate = _put(rng.normal(0, 0.05, (tp_b2, hidden, gate_cols)).astype(np.float32), jnp.float8_e4m3fn, P("model"))
        v_h = _put(np.ones((1, hidden), np.float32), jnp.float32, P())
        v_h2 = _put(np.ones((1, half), np.float32), jnp.float32, P())
        v_qkv = _put(np.full((1, qkv_cols), 0.02, np.float32), jnp.float32, P())
        v_gate = _put(np.full((1, gate_cols), 0.02, np.float32), jnp.float32, P())

        def _run_b2(*, compact_imem: bool):
            n_ch = tp_b2 // 2

            def _k_wrap(
                ms_ref, s_in_ref, wp_hbm, wq_hbm, wg_hbm, vh_r, vh2_r, vq_r, vgt_r,
                out_s_ref, out_q_ref, out_g_ref,
                wp_buf, wq_buf, wg_buf, s_buf, ffn_bf, next_in_vmem, qkv_dst, gate_dst,
                mate_tok, moe_full, d_post, my_p, rec_p, d_cols,
                sem_wp, sem_wq, sem_wg, sem_si, sem_so, c1a_s, c1a_r, ts2_s, ts2_r,
                td2_s, td2_r, p_s, p_r, e_s, e_r, l_s, l_r, id2_s, id2_r,
            ):
                me_rk = jax.lax.axis_index("model").astype(jnp.int32)
                w8._signal_barrier(me_rk, tp_b2)
                w8._wait_barrier(tp_b2)
                pltpu.sync_copy(s_in_ref, s_buf)
                w8._run_chip_b2_vmem_core(
                    s_in_ref, ms_ref, wp_hbm, vh2_r,
                    vh_r, vh_r, vh_r, vh_r,
                    wq_hbm, vq_r, wg_hbm, vgt_r,
                    None, out_s_ref, out_q_ref, out_g_ref, None,
                    wp_buf, wq_buf, wg_buf, s_buf, ffn_bf, next_in_vmem,
                    qkv_dst, mate_tok, moe_full, d_post, my_p, rec_p, ffn_bf, d_cols, None,
                    sem_wp, sem_wq, sem_wg, sem_si, sem_so,
                    c1a_s, c1a_r, ts2_s, ts2_r, td2_s, td2_r, p_s, p_r, e_s, e_r, l_s, l_r, id2_s, id2_r,
                    world_size=tp_b2, sharded_moe_in=True,
                    post_ff_eps=1e-5, post_ff_scale_input=False,
                    next_in_eps=1e-5, next_in_scale_input=False,
                    fuse_qkv_epi=False, qkv_norm_eps=1e-5, query_scale=1.0,
                    k_scale=0.1, v_scale=0.1, has_rope=False, interpret_mode=True,
                    skip_barrier_signal=True, skip_barrier_wait=True,
                    skip_stream_load=True, skip_stream_store=True,
                    next_in_fp8_act_scale=0.5,
                    compact_imem=compact_imem,
                    qkv_gate_compact_imem=None,
                )
                pltpu.sync_copy(s_buf, out_s_ref)
                w8._signal_barrier(me_rk, tp_b2)
                w8._wait_barrier(tp_b2)

            sc_w = (
                pltpu.VMEM((half, half), jnp.float8_e4m3fn),
                pltpu.VMEM((hidden, qkv_cols), jnp.float8_e4m3fn),
                pltpu.VMEM((hidden, gate_cols), jnp.float8_e4m3fn),
                pltpu.VMEM((r_pair, hidden), jnp.float32),
                pltpu.VMEM((r_pair, hidden), jnp.bfloat16),
                pltpu.VMEM((bw_b2, hidden // 512, 128), jnp.int32),
                pltpu.VMEM((bw_b2, qkv_cols), jnp.bfloat16),
                pltpu.VMEM((bw_b2, gate_cols), jnp.bfloat16),
                pltpu.VMEM((rows_per_rank, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((8, 128), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((r_pair, half), jnp.bfloat16),
                pltpu.VMEM((8, 128), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((max(1, n_ch - 1),)),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((1,)),
            )
            with jax.set_mesh(mesh_b2):
                fn = jax.jit(
                    jax.shard_map(
                        lambda ms, sa, wp, wq, wg, vh, vh2, vq, vgt: pl.pallas_call(
                            _k_wrap,
                            out_shape=(
                                jax.ShapeDtypeStruct((r_pair, hidden), jnp.float32),
                                jax.ShapeDtypeStruct((bw_b2, qkv_cols), jnp.bfloat16),
                                jax.ShapeDtypeStruct((bw_b2, gate_cols), jnp.bfloat16),
                            ),
                            grid_spec=pltpu.PrefetchScalarGridSpec(
                                num_scalar_prefetch=0,
                                in_specs=[
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                ],
                                out_specs=(
                                    pl.BlockSpec(memory_space=pltpu.HBM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                    pl.BlockSpec(memory_space=pltpu.VMEM),
                                ),
                                grid=(1,),
                                scratch_shapes=sc_w,
                            ),
                            compiler_params=pltpu.CompilerParams(collective_id=(2 if compact_imem else 3)),
                            interpret=ip,
                        )(ms[0], sa[0], wp[0], wq[0], wg[0], vh, vh2, vq, vgt),
                        mesh=mesh_b2,
                        in_specs=(P("model"), P("model"), P("model"), P("model"), P("model"), P(), P(), P(), P()),
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )
                )
                return fn(moe_sh, stream_all, w_post, w_qkv, w_gate, v_h, v_h2, v_qkv, v_gate)

        buf2 = io.StringIO()
        with redirect_stdout(buf2), redirect_stderr(buf2):
            ref_b2 = _run_b2(compact_imem=True)
            jax.tree.map(lambda x: x.block_until_ready(), ref_b2)
            got_b2 = _run_b2(compact_imem=False)
            jax.tree.map(lambda x: x.block_until_ready(), got_b2)
        self.assertNotIn("race", buf2.getvalue().lower(), buf2.getvalue())
        for idx, (ra, na) in enumerate(zip(ref_b2, got_b2)):
            rn, nn = np.asarray(ra), np.asarray(na)
            self.assertTrue(np.all(np.isfinite(nn.astype(np.float32))), idx)
            if nn.dtype == jnp.bfloat16:
                np.testing.assert_array_equal(rn.view(np.uint16), nn.view(np.uint16), err_msg=f"out[{idx}]")
            else:
                np.testing.assert_array_equal(rn, nn, err_msg=f"out[{idx}]")

        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
