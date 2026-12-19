# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-168:
- TP=16 B=64 BF16 non-shared 8K..10K & 16K fast_plan=1 (-141.7/-168.9/-67.6us, -177KB IMEM, 0-ULP; excl. <=6K, 12K, >=20K, SH*, W4A8)
- TP=8 B=64 SH32 shfp8 (lhs_fp8=False) fast_plan=1 (-98.7us, -84.5KB IMEM, 0-ULP; excl. pbf16, lhs_fp8=True & SH64)
- TP=8 B=384 non-shared 16K..24K (32 <= pps < 60, W4A8 + BF16) b2_compact_imem=False (-52.6..-135.7us, 0-ULP; excl. 8K, >=32K, SH*)
- TP=16 B=384 BF16 final_norm_only_last 32K..48K & SH128 pbf16 b2_compact_imem=False (-71..-118.5us, 0-ULP; excl. 256K & SH32)
- TP=16 B=384 W4A8 final_norm_only_last 16K b2_compact_imem=False (-51.8..-92.3us, 0-ULP; excl. >=32K & SH*)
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


def _set_w168_env(tp: int, *, lhs_fp8: bool = False, min_batch: int = 128) -> None:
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


class TestMuseW9KnW168(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-168."""

    def test_ast_compile_and_zero_bare_env_in_w168_files(self):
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

    def test_w168_kn_contracts_and_tpu7x_aot(self):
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
            min_batch: int = 128,
            sh_grp: int = 0,
            shfp8: bool = False,
            with_lmh: bool = False,
            lmh_tn: int = 512,
            compile_aot: bool = False,
        ):
            _set_w168_env(tp, lhs_fp8=lhs_fp8, min_batch=min_batch)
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

        # 1. TP=16 B=64 BF16 8K..10K & 16K fast_plan=1 + TP=8 B=64 SH32 shfp8 fast_plan=1 + negative guards
        for tp_v, pps_i, fp8_v, min_b, sg_v, shfp8_v, exp_fp, do_aot, cap_kb in (
            (16, 16, False, 128, 0, False, 1, True, 5800.0),
            (16, 20, False, 128, 0, False, 1, False, 0.0),
            (16, 32, False, 128, 0, False, 1, True, 5800.0),
            (16, 12, False, 128, 0, False, 2, False, 0.0),
            (16, 24, False, 128, 0, False, 2, False, 0.0),
            (16, 40, False, 128, 0, False, 2, False, 0.0),
            (16, 544, False, 128, 32, False, 2, False, 0.0),
            (16, 16, True, 64, 0, False, 2, False, 0.0),
            (8, 544, False, 128, 32, True, 1, True, 6000.0),
            (8, 544, True, 128, 32, True, 1, False, 0.0),
            (8, 544, True, 64, 32, True, 2, False, 0.0),
            (8, 544, False, 128, 32, False, 2, False, 0.0),
            (8, 544, True, 128, 64, True, 2, False, 0.0),
            (8, 16, True, 64, 0, False, 2, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                tp_v, 64, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, min_batch=min_b, sh_grp=sg_v, shfp8=shfp8_v, compile_aot=do_aot,
            )
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, (tp_v, pps_i, fp8_v, min_b, sg_v, shfp8_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (tp_v, pps_i, fp8_v, im_kb))

        # 2. TP=8 B=384 16K..24K b2cim0 + TP=16 B=384 BF16 32K..48K/SH128 b2cim0 + TP=16 B=384 W4A8 16K b2cim0
        for tp_v, pps_i, fp8_v, sg_v, exp_b2c, do_aot, cap_kb in (
            (8, 32, True, 0, False, True, 9000.0),
            (8, 48, False, 0, False, True, 9000.0),
            (8, 16, True, 0, True, False, 0.0),
            (8, 64, True, 0, True, False, 0.0),
            (8, 64, False, 0, True, False, 0.0),
            (8, 544, False, 32, True, False, 0.0),
            (8, 544, True, 64, True, False, 0.0),
            (16, 64, False, 0, False, True, 8500.0),
            (16, 96, False, 0, False, False, 0.0),
            (16, 544, False, 128, False, True, 8500.0),
            (16, 512, False, 0, True, False, 0.0),
            (16, 544, False, 32, True, False, 0.0),
            (16, 32, True, 0, False, True, 8500.0),
            (16, 24, True, 0, True, False, 0.0),
            (16, 64, True, 0, True, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                tp_v, 384, (34 if sg_v else min(pps_i, 34)), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=False, compile_aot=do_aot,
            )
            self.assertIs(kw["b2_compact_imem"], exp_b2c, (tp_v, pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (tp_v, pps_i, fp8_v, sg_v, im_kb))

    def test_w168_fast_plan_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity for fast_plan=1 vs fast_plan=2 at B=64."""
        from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
            _E_TOTAL,
            _H,
            build_muse_sparse_scratch_shapes,
            default_sparse_decode_config,
            plan_and_prime_muse_sparse_from_vmem,
            run_muse_sparse_experts_and_rs_from_vmem,
        )
        from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import _unpack_muse_sparse_scratch

        ws, b_w, sb = 16, 64, 512
        e_loc = _E_TOTAL // ws
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(1682026)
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

        _set_w168_env(ws, lhs_fp8=False)
        base_cfg = dataclasses.replace(
            default_sparse_decode_config(b_w, ws, sb),
            weight_mode="stream3",
            tile_m=32,
            m_buckets=(16, 32),
            lhs_fp8=False,
            route_fast=True,
            fast_gs=True,
            pair_rs=True,
            bridge_ag=True,
            spec_prime_parts=0,
            spec_skip_replicated=False,
        )

        def _run_fp(fp_val: int) -> np.ndarray:
            cfg = dataclasses.replace(base_cfg, fast_plan=fp_val)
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
                    replica_cost_mode="tiles", cfg=cfg, zero_and_pack=True,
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
            ref = _run_fp(2)
            got = _run_fp(1)
        self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertGreater(float(np.max(np.abs(got[:20]))), 0.0)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
