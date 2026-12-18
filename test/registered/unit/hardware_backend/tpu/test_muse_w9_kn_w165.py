# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-165:
- TP=8 B=64 SH32 (W4A8 & BF16, pbf16 & shfp8, with & without fused LMH) force_3scope=True (-123..-225us, 0-ULP)
"""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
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


def _set_w165_env(tp: int, *, lhs_fp8: bool = False) -> None:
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


class TestMuseW9KnW165(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-165."""

    def test_ast_compile_and_zero_bare_env_in_w165_files(self):
        repo = Path(__file__).resolve().parents[5]
        rel = "sglang_tpu/muse_megakernel/decode/b1_moe_b2_kn_kernel.py"
        src = (repo / rel).read_text()
        tree = ast.parse(src, filename=rel)
        compile(tree, rel, "exec")
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in ("environ", "getenv")
            ):
                self.fail(f"Bare os.{node.attr} in {rel}")

    def test_w165_kn_contracts_and_tpu7x_aot(self):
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
            l0_attn_first: bool = True,
            kv_pack_dense2: bool | None = None,
            kv_pack_bd4: bool | None = None,
            compile_aot: bool = False,
        ):
            _set_w165_env(tp, lhs_fp8=lhs_fp8)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            d2_flag = (tp == 8) if kv_pack_dense2 is None else kv_pack_dense2
            bd4_flag = (tp == 16) if kv_pack_bd4 is None else kv_pack_bd4
            phys = 128 if bd4_flag else (256 if d2_flag else 512)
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
                s((b_w, o_in), jnp.bfloat16),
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
                            a[1], (None if l0_attn_first else a[30]),
                            a[0], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                            a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20], a[21],
                            cos_sin_step=a[22], rep_w1_stack=a[23], rep_s1_stack=a[24],
                            rep_w2_stack=a[25], rep_s2_stack=a[26], replica_meta_stack=a[27],
                            world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                            kv_pack_dense2=d2_flag, kv_pack_bd4=bd4_flag,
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
                            l0_attn_first=l0_attn_first,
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

        # 1. TP=8 B=64 SH32 -> force_3scope=True (W4A8 & BF16, pbf16 & shfp8, with & without fused LMH) + AOT
        for fp8_v, shfp8_v, with_lmh, l0_af, do_aot, cap_kb in (
            (False, False, False, True, True, 7500.0),
            (False, False, True, True, True, 7500.0),
            (False, True, True, True, True, 7500.0),
            (True, True, False, True, True, 7500.0),
            (True, True, True, True, True, 7500.0),
            (False, False, False, False, False, 0.0),
        ):
            kw, nm, im_kb = _run_case(
                8, 64, 34, 544, lhs_fp8=fp8_v, sh_grp=32, shfp8=shfp8_v,
                with_lmh=with_lmh, lmh_tn=1024, l0_attn_first=l0_af, compile_aot=do_aot,
            )
            self.assertIs(kw["use_3scope"], True, (fp8_v, shfp8_v, with_lmh, l0_af))
            self.assertIs(kw["hoist_2s_b2"], False)
            if shfp8_v:
                self.assertEqual(kw["cfg"].tile_m, 16)
                self.assertEqual(kw["cfg"].m_buckets, (16,))
            if with_lmh:
                self.assertIn("_fnlmh_", nm)
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (fp8_v, shfp8_v, with_lmh, im_kb))

        # 2. Negative guards: SH64/SH128, non-shared, non-D2, and TP=16 B=64 SH32 stay use_3scope=False
        for tp_i, pps_i, sg_v, fp8_v, shfp8_v, d2_v, bd4_v in (
            (8, 544, 64, False, False, True, False),
            (8, 544, 64, True, True, True, False),
            (8, 544, 128, False, False, True, False),
            (8, 2, 0, False, False, True, False),
            (8, 8, 0, True, False, True, False),
            (8, 32, 0, False, False, True, False),
            (8, 544, 32, False, False, False, False),
            (16, 544, 32, False, False, False, True),
            (16, 544, 32, True, True, False, True),
        ):
            kw, _, _ = _run_case(
                tp_i, 64, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=shfp8_v,
                kv_pack_dense2=d2_v, kv_pack_bd4=bd4_v, compile_aot=False,
            )
            self.assertIs(kw["use_3scope"], False, (tp_i, pps_i, sg_v, fp8_v, d2_v, bd4_v))

    def test_w165_tp8_b64_sh32_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity on TP=8 B=64 (r_pair=16) B1 split & SH32 RPAd."""
        from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
        from sglang_tpu.kernels import decode_collective_bridges_w8 as w8

        ip_eager = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(1652026)

        # 1. TP=8 B=64 (r_pair=16, use_xy=True) chip-sharded B1 core race/NaN Interpret parity
        tp, rows, r_pair, h_itp, h_pre_itp = 8, 64, 16, 2048, 1024
        half, q_cols, pre_cols, o_in, n_exp = h_itp // 2, h_itp // 4, h_pre_itp // 2, h_itp // tp, 256
        two_pair = 2 * r_pair
        cpus = jax.devices("cpu")
        self.assertGreaterEqual(len(cpus), tp)
        mesh = Mesh(np.array(cpus[:tp]), ("model",))

        st_sh = jnp.asarray((rng.standard_normal((tp * r_pair, h_itp)) * 0.3).astype(np.float32), jnp.float32)
        gat_j = jnp.asarray((rng.standard_normal((rows, o_in)) * 0.25).astype(np.float32), jnp.bfloat16)
        wo_j = jnp.asarray((rng.standard_normal((h_itp, h_itp)) * 0.03).astype(np.float32), jnp.float8_e4m3fn)
        wpre_j = jnp.asarray((rng.standard_normal((h_itp, h_pre_itp)) * 0.03).astype(np.float32), jnp.float8_e4m3fn)
        wrtr_j = jnp.asarray((rng.standard_normal((h_itp, n_exp)) * 0.02).astype(np.float32), jnp.bfloat16)
        vec1 = jnp.ones((1, h_itp), jnp.float32) * 1.05
        vec_pre = jnp.ones((1, h_pre_itp), jnp.float32) * 1.05
        sc_wo = jnp.ones((1, h_itp), jnp.float32) * 0.02
        sc_pre = jnp.ones((1, pre_cols), jnp.float32) * 0.02

        def _run_b1(single_ni_s1: bool):
            vmem, sem = pltpu.VMEM, pltpu.SemaphoreType.DMA
            sems_shapes = (
                [sem((2,))]
                + [sem((1,))] * 6
                + [sem((3,)), sem((3,)), sem((2,)), sem((2,))]
                + [sem((1,))] * 6
                + [sem((5,)), sem((5,)), sem((1,)), sem((1,)), sem((3,)), sem((3,))]
            )
            base_sc = [
                vmem((h_itp, pre_cols), jnp.float8_e4m3fn),
                vmem((h_itp, n_exp), jnp.bfloat16),
                vmem((r_pair, h_itp), jnp.float32),
                *(
                    [vmem((rows, h_itp), jnp.bfloat16)]
                    if single_ni_s1
                    else [vmem((rows, half), jnp.bfloat16), vmem((rows, half), jnp.bfloat16)]
                ),
                vmem((rows, half), jnp.bfloat16),
                vmem((two_pair, q_cols), jnp.bfloat16),
                vmem((two_pair, q_cols), jnp.bfloat16),
                vmem((r_pair, q_cols), jnp.bfloat16),
                vmem((r_pair, q_cols), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, half), jnp.bfloat16),
                vmem((r_pair, 128), jnp.float32),
                vmem((r_pair, h_itp), jnp.bfloat16),
                vmem((8, 128), jnp.float32),
                vmem((r_pair, pre_cols), jnp.bfloat16),
                vmem((r_pair, 128), jnp.float32),
                vmem((r_pair, 128), jnp.float32),
                vmem((8, 128), jnp.bfloat16),
                vmem((2, o_in, half), jnp.float8_e4m3fn),
                *sems_shapes,
            ]

            def _kern(st_r, gat_r, wo_r, wp_r, wr_r, sc_wo_r, vec1_r, sc_pre_r, vec_pre_r, out_rtr, out_exp, *sc):
                it_s = iter(sc)
                w_pre_b, w_rtr_b, s_b = next(it_s), next(it_s), next(it_s)
                if single_ni_s1:
                    ni_s1 = next(it_s)
                    send_h = ni_s1.at[:, pl.ds(0, half)]
                    own_h = ni_s1.at[:, pl.ds(half, half)]
                else:
                    own_h, send_h = next(it_s), next(it_s)
                mate_r = next(it_s)
                rs1_a, rs1_b, rs2_a, rs2_b = next(it_s), next(it_s), next(it_s), next(it_s)
                my_p, rec_p, sq_pa, ffnp, rtrp = next(it_s), next(it_s), next(it_s), next(it_s), next(it_s)
                pre_my, pre_m, sq_pre, exp3, wo_b = next(it_s), next(it_s), next(it_s), next(it_s), next(it_s)
                sm = [next(it_s) for _ in range(23)]
                me_i = jax.lax.axis_index("model").astype(jnp.int32)
                side_i = me_i & jnp.int32(1)
                wp_h_sl = wp_r.at[:, pl.ds(pl.multiple_of(side_i * pre_cols, 128), pre_cols)]
                w8._run_chip_b1_vmem_core(
                    st_r, gat_r, wo_r, sc_wo_r, vec1_r, vec1_r, vec1_r,
                    wp_h_sl, sc_pre_r, wr_r, vec_pre_r, st_r, out_rtr, out_exp,
                    wo_b, w_pre_b, w_rtr_b, s_b, send_h, mate_r, own_h,
                    rs1_a, rs1_b, rs2_a, rs2_b, my_p, rec_p, sq_pa, ffnp, rtrp,
                    pre_my, pre_m, sq_pre, exp3,
                    *sm,
                    world_size=tp, pa_eps=1e-5, pre_ff_eps=1e-5, pre_ff_scale_input=True,
                    router_multiplier=1.0, pre_exp_eps=1e-5, pre_exp_scale_input=True,
                    early_router_and_log_ag=True, parallel_rs=True,
                    skip_stream_store=True, interpret_mode=True,
                )

            b_sp = pl.BlockSpec(memory_space=pltpu.HBM)
            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf), jax.set_mesh(mesh):
                res = jax.shard_map(
                    lambda st_v, g_v, wo_v, wp_v, wr_v, scw_v, v1_v, scp_v, vp_v: pl.pallas_call(
                        _kern,
                        out_shape=(
                            jax.ShapeDtypeStruct((rows, n_exp), jnp.float32),
                            jax.ShapeDtypeStruct((rows, h_pre_itp), jnp.bfloat16),
                        ),
                        grid_spec=pltpu.PrefetchScalarGridSpec(
                            num_scalar_prefetch=0,
                            in_specs=(b_sp, v_sp, b_sp, b_sp, b_sp, v_sp, v_sp, v_sp, v_sp),
                            out_specs=(v_sp, v_sp),
                            scratch_shapes=tuple(base_sc),
                        ),
                        compiler_params=pltpu.CompilerParams(collective_id=0),
                        interpret=ip_eager,
                    )(st_v, g_v, wo_v, wp_v, wr_v, scw_v, v1_v, scp_v, vp_v),
                    mesh=mesh,
                    in_specs=(P("model", None), P(), P("model", None), P(), P(), P(), P(), P(), P()),
                    out_specs=(P(), P()),
                    check_vma=False,
                )(st_sh, gat_j, wo_j, wpre_j, wrtr_j, sc_wo, vec1, sc_pre, vec_pre)
            self.assertNotIn("RACE DETECTED", buf.getvalue(), buf.getvalue())
            return res

        r_single = _run_b1(True)
        r_split = _run_b1(False)
        self.assertTrue(np.all(np.isfinite(np.asarray(r_single[0], np.float32))))
        self.assertTrue(np.all(np.isfinite(np.asarray(r_single[1], np.float32))))
        np.testing.assert_array_equal(
            np.asarray(r_single[0], np.float32).view(np.uint32),
            np.asarray(r_split[0], np.float32).view(np.uint32),
        )
        np.testing.assert_array_equal(
            np.asarray(r_single[1]).view(np.uint16),
            np.asarray(r_split[1]).view(np.uint16),
        )

        # 2. TP=8 D2 B=64 SH32 (pbf16 & shfp8) RPAd race/NaN Interpret parity
        for sh_tok in ("", "shfp8,"):
            rm = f"w8,c4096,shared32,q256,pbf16,batchfull,{sh_tok}foldcol,batch4,swanoz,noquest"
            b_p, pps_p, phys, n_qh, gate_c, sh_pg = 64, 36, 256, 8, 1024, 28
            pool_p = b_p * pps_p + 16
            pg_mat = np.zeros((b_p, pps_p), dtype=np.int32)
            sh_ids = np.arange(sh_pg, dtype=np.int32)
            for i in range(b_p):
                grp = i // 32
                pg_mat[i, :sh_pg] = sh_ids + grp * 2
                pg_mat[i, sh_pg:] = sh_pg * 2 + i * (pps_p - sh_pg) + np.arange(pps_p - sh_pg, dtype=np.int32)
            kvl_np = rng.integers(sh_pg * 512 + 1, pps_p * 512 - 16, size=(b_p,), dtype=np.int32)
            dt = jnp.asarray([b_p, b_p, b_p, sh_pg, sh_pg], jnp.int32)
            sh_pages_arg = jnp.asarray([sh_pg, sh_pg], dtype=np.int32)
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

            buf_r = io.StringIO()
            with redirect_stdout(buf_r), redirect_stderr(buf_r):
                o0, k0 = _invoke()
                o1, k1 = _invoke()
            self.assertNotIn("race", buf_r.getvalue().lower(), buf_r.getvalue())
            o0_np = np.asarray(o0)
            self.assertTrue(np.all(np.isfinite(o0_np.astype(np.float32))))
            np.testing.assert_array_equal(o0_np.view(np.uint16), np.asarray(o1).view(np.uint16))
            np.testing.assert_array_equal(np.asarray(k0).view(np.uint8), np.asarray(k1).view(np.uint8))

        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
