# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-166:
- TP=8 B=128 W4A8 13K..16K (24 < pps <= 32) force_3scope=True (-92.5..-163.4us, -376KB IMEM @ 13K..15K, 0-ULP; excl. 18K & BF16)
- TP=16 B=256 SH32 BF16 fast_plan=1 (-412.1us, -1.30%, -188.5KB IMEM, 0-ULP; excl. SH64)
- TP=16 B=64 8K BF16 unroll_m16_gmm2=True via is_small_m16_unroll (+0.0KB IMEM, 0-ULP; disabling u4g2_0 regresses +399.1us)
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


def _set_w166_env(tp: int, *, lhs_fp8: bool = False, min_batch: int = 128) -> None:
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


class TestMuseW9KnW166(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-166."""

    def test_ast_compile_and_zero_bare_env_in_w166_files(self):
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

    def test_w166_kn_contracts_and_tpu7x_aot(self):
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
            lmh_tn: int = 1024,
            compile_aot: bool = False,
        ):
            _set_w166_env(tp, lhs_fp8=lhs_fp8, min_batch=min_batch)
            mesh = mesh8 if tp == 8 else mesh16
            e_loc = e_tot // tp
            o_in = hidden // tp
            qkv_cols = 1280 if tp == 8 else 640
            gate_cols = 1024 if tp == 8 else 512
            pre_cols = 4096 if tp == 8 else 2048
            d2_flag = tp == 8
            bd4_flag = tp == 16
            phys = 128 if bd4_flag else 256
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

        # 1. TP=8 B=128 W4A8 13K..16K (24 < pps <= 32) force_3scope=True + negative guards + K=62 AOT
        for pps_i, fp8_v, sg_v, exp_3s, do_aot, cap_kb in (
            (26, True, 0, True, False, 0.0),
            (28, True, 0, True, True, 6500.0),
            (30, True, 0, True, False, 0.0),
            (32, True, 0, True, True, 6500.0),
            (28, False, 0, False, False, 0.0),
            (32, False, 0, False, False, 0.0),
            (36, True, 0, False, False, 0.0),
            (544, True, 64, False, False, 0.0),
        ):
            kw, nm, im_kb = _run_case(
                8, 128, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=bool(sg_v and fp8_v),
                with_lmh=True, lmh_tn=512, compile_aot=do_aot,
            )
            self.assertIs(kw["use_3scope"], exp_3s, (pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertIn("_fnlmh_", nm)
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))

        # 2. TP=16 B=256 SH32 BF16 fast_plan=1 (excl. SH64) + K=62 AOT
        for sg_v, exp_fp, do_aot, cap_kb in (
            (32, 1, True, 8500.0),
            (64, 2, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                16, 256, 34, 544, lhs_fp8=False, sh_grp=sg_v, shfp8=False, compile_aot=do_aot
            )
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, sg_v)
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (sg_v, im_kb))

        # 3. TP=16 B=64 8K BF16 keeps unroll_m16_gmm2=True via is_small_m16_unroll + K=62 AOT
        for pps_i, fp8_v, min_b, sg_v, do_aot, cap_kb in (
            (16, False, 128, 0, True, 6500.0),
            (16, True, 128, 0, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                16, 64, pps_i, pps_i,
                lhs_fp8=fp8_v, min_batch=min_b, sh_grp=sg_v, shfp8=False, compile_aot=do_aot,
            )
            self.assertIs(kw["cfg"].unroll_m16_gmm2, True, (pps_i, fp8_v, min_b, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, im_kb))

    def test_w166_u4g2_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity for unrolled vs looped m=16 BF16 GMM2 strips."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

        ip_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(1662026)
        k_dim, nc_u, strip_w, sb = 4096, 2048, 512, 512
        x_bf = jnp.asarray(rng.normal(0.0, 0.3, size=(16, k_dim)).astype(np.float32), jnp.bfloat16)
        w_u = jnp.asarray(rng.integers(0, 0x33333333, size=(k_dim // 8, nc_u), dtype=np.uint32), jnp.uint32)
        s_u = jnp.asarray(rng.uniform(0.01, 0.08, size=(k_dim // sb, nc_u)), jnp.bfloat16)

        def _run_m16_bf(unroll_strips: bool):
            def _kern(x_r, w_r, s_r, out_r):
                n_st = nc_u // strip_w

                def _strip(s_idx, acc):
                    c0 = pl.multiple_of(s_idx * strip_w, 128)
                    y = fds_mod._fp4_gmm_chunked(
                        x_r, w_r, s_r, 16, k_dim, c0, strip_w, True, sb,
                        hoist_scales=True, nc_split512=True, k512_chain=True, x_is_fp8=False,
                    )
                    out_r[pl.ds(0, 16), pl.ds(c0, strip_w)] = y
                    return acc + jnp.float32(0.0)

                if unroll_strips:
                    for si in range(n_st):
                        _strip(jnp.int32(si), jnp.float32(0.0))
                else:
                    jax.lax.fori_loop(0, n_st, _strip, jnp.float32(0.0))

            v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                arr = pl.pallas_call(
                    _kern,
                    out_shape=jax.ShapeDtypeStruct((16, nc_u), jnp.float32),
                    in_specs=(v_sp, v_sp, v_sp),
                    out_specs=v_sp,
                    interpret=ip_wait,
                )(x_bf, w_u, s_u)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            return np.asarray(arr, np.float32)

        ref = _run_m16_bf(False)
        got = _run_m16_bf(True)
        self.assertTrue(np.all(np.isfinite(got)))
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
