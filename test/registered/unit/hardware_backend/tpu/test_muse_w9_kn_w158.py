# SPDX-License-Identifier: Apache-2.0
"""Unit tests and TPU7x AOT contracts for Wave-158:
- TP=8 B=256 SH128/SH256 BF16 fast_plan=1 (excl. SH32 VMEM OOM & SH64)
- TP=8 B=64 SH32 shfp8 tile_m=16 + m_buckets=(16,)
"""

from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import unittest
from unittest import mock

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _set_w158_env(*, lhs_fp8: bool = False) -> None:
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


class TestMuseW9KnW158(unittest.TestCase):
    """Tests and TPU7x AOT contracts for Wave-158."""

    def test_ast_compile_and_zero_bare_env_in_w158_file(self):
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

    def test_w158_kn_contracts_and_tpu7x_aot(self):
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
            _set_w158_env(lhs_fp8=lhs_fp8)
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
                rm_f = f"w8,c4096,shared{sh_grp},q256,pbf16,batchfull,{sh_tok}foldcol,batch4,swanoz,noquest"
            else:
                rm_f = rm_s
            r_pair = b_w // (tp // 2)
            wo_sh = (k_moe, hidden, h_dim) if (b_w >= 256 and r_pair >= 16) else (k_moe, o_in, hidden)
            vcols = (
                (
                    sum(
                        w
                        for _, _, w in mkk2.step_c_vecs_f32_layout(
                            pre_cols=pre_cols, post_cols=h_dim, qkv_cols=qkv_cols, gate_cols=gate_cols
                        )
                    )
                    + 127
                )
                // 128
            ) * 128
            vp = 25600 if tp == 8 else 12800
            lw = 25256 if tp == 8 else 12628
            raw_args = [
                s((k_moe, 4), jnp.int32),
                s((r_pair, hidden), jnp.float32),
                s((b_w,), jnp.int32),
                s((b_w * pps_s,), jnp.int32),
                s((b_w * pps_f,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((b_w + 1,), jnp.int32),
                s((3,), jnp.int32),
                s((4 if sh_grp > 0 else 3,), jnp.int32),
                s(wo_sh, jnp.float8_e4m3fn),
                s((k_moe, hidden, pre_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, e_tot), jnp.bfloat16),
                s((k_moe, e_loc, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, e_loc, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, e_loc, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, h_dim, h_dim), jnp.float8_e4m3fn),
                s((k_moe, hidden, qkv_cols), jnp.float8_e4m3fn),
                s((k_moe, hidden, gate_cols), jnp.float8_e4m3fn),
                s((k_vecs, 2, vcols), jnp.float32),
                s((16, 76, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((46, 560, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32),
                s((k_moe, n_rep, h_dim, n1_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, h_dim // sb, n1_dim), jnp.bfloat16),
                s((k_moe, n_rep, i_dim, h_dim), jnp.float4_e2m1fn),
                s((k_moe, n_rep, i_dim // sb, h_dim), jnp.bfloat16),
                s((k_moe, 4, tp * n_rep), jnp.int32),
                s((hidden, vp), jnp.float8_e4m3fn),
                s((1, vp), jnp.float32),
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
                        mesh=mesh,
                        in_specs=(P(),) * len(raw_args),
                        out_specs=out_sp,
                        check_vma=False,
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

        # 1. TP=8 B=256 SH128/SH256 BF16 fast_plan=1 (excl. SH32 OOM & SH64) + TPU7x AOT
        for sg_v, fp8_v, shfp8_v, exp_fp, do_aot, cap_kb in (
            (32, False, False, 2, False, 0.0),
            (64, False, False, 2, False, 0.0),
            (128, False, False, 1, True, 8500.0),
            (256, False, False, 1, True, 8500.0),
            (128, True, True, 1, False, 0.0),
        ):
            kw, im_kb = _run_case(
                8, 256, 34, 544, lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=shfp8_v, compile_aot=do_aot
            )
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, (sg_v, fp8_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (sg_v, fp8_v, im_kb))

        # 2. TP=8 B=64 SH32 shfp8 tile_m=16, m_buckets=(16,) (excl. non-shfp8 & SH64) + TPU7x AOT
        for sg_v, shfp8_v, exp_tm, exp_mb, do_aot, cap_kb in (
            (32, True, 16, (16,), True, 7500.0),
            (32, False, 32, (16, 32), False, 0.0),
            (64, True, 32, (16, 32), False, 0.0),
        ):
            kw, im_kb = _run_case(
                8, 64, 34, 544, lhs_fp8=False, sh_grp=sg_v, shfp8=shfp8_v, with_lmh=True, lmh_tn=1024, compile_aot=do_aot
            )
            self.assertEqual(kw["cfg"].tile_m, exp_tm, (sg_v, shfp8_v))
            self.assertEqual(kw["cfg"].m_buckets, exp_mb, (sg_v, shfp8_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (sg_v, shfp8_v, im_kb))

        # Negative guard: TP=16 B=64 SH32 shfp8 preserves base tile_m
        kw_tp16, _ = _run_case(16, 64, 34, 544, lhs_fp8=False, sh_grp=32, shfp8=True)
        self.assertNotEqual(kw_tp16["cfg"].tile_m, 16)


if __name__ == "__main__":
    unittest.main()
