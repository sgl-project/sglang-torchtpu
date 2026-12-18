# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-160:
- TP=8 B=256 4K non-shared BF16 fast_plan=1 (excl. 2K/3K/5K/8K/16K & 4K W4A8)
- TP=16 B=256 SH128 BF16 fast_plan=1 (excl. SH64)
- TP=16 B=128 BF16 SH64/SH128 unroll_strips=False (excl. SH32) & W4A8 SH32/SH64 unroll_strips=True
- TP=16 B=256/384/512 unroll_strips=True on silicon-proven shapes with K=62 AOT IMEM checks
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


def _set_w160_env(tp: int, *, lhs_fp8: bool = False, tile_m128: bool = True) -> None:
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
    os.environ["SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128"] = "1" if tile_m128 else "0"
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


class TestMuseW9KnW160(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-160."""

    def test_ast_compile_and_zero_bare_env_in_w160_files(self):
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

    def test_w160_kn_contracts_and_tpu7x_aot(self):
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
            tile_m128: bool = True,
            sh_grp: int = 0,
            shfp8: bool = False,
            compile_aot: bool = False,
        ):
            _set_w160_env(tp, lhs_fp8=lhs_fp8, tile_m128=tile_m128)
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
            ]
            seen = []

            def _spy(fn, *pa, **pkw):
                if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                    seen.append(dict(fn.keywords))
                return orig_pc(fn, *pa, **pkw)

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
                            l0_attn_first=True,
                        ),
                        mesh=mesh, in_specs=(P(),) * len(raw_args), out_specs=(P(), P()), check_vma=False,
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

        # 1. TP=8 B=256 4K BF16 fast_plan=1 (excl. 2K/3K/5K/8K/16K; W4A8 keeps w133 fp=1 when TM128=1, fp=2 when TM128=0) + K=62 AOT
        for pps_i, fp8_v, exp_fp, do_aot, cap_kb in (
            (8, False, 1, True, 7500.0),
            (4, False, 2, False, 0.0),
            (6, False, 2, False, 0.0),
            (10, False, 2, False, 0.0),
            (16, False, 2, False, 0.0),
            (32, False, 2, False, 0.0),
            (8, True, 1, False, 0.0),
        ):
            kw, im_kb = _run_case(8, 256, pps_i, pps_i, lhs_fp8=fp8_v, compile_aot=do_aot)
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, (pps_i, fp8_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, im_kb))
        # Verify w160 use_fp1 W4A8 exclusion independently of w133 TILE_M128=1 override
        kw_tm0, _ = _run_case(8, 256, 8, 8, lhs_fp8=True, tile_m128=False, compile_aot=False)
        self.assertEqual(kw_tm0["cfg"].fast_plan, 2)

        # 2. TP=16 B=256 SH128 BF16 fast_plan=1 (excl. SH64) + K=62 AOT
        for sg_v, exp_fp, do_aot, cap_kb in (
            (128, 1, True, 8500.0),
            (64, 2, False, 0.0),
        ):
            kw, im_kb = _run_case(16, 256, 34, 544, lhs_fp8=False, sh_grp=sg_v, compile_aot=do_aot)
            self.assertEqual(kw["cfg"].fast_plan, exp_fp, sg_v)
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (sg_v, im_kb))

        # 3. TP=16 unroll_strips contracts & K=62 AOT IMEM checks across B=128/256/384/512
        cases = (
            # B=128 BF16 SH64/SH128 -> False; SH32 -> True
            (16, 128, 34, 544, False, 64, False, False, True, 6500.0),
            (16, 128, 34, 544, False, 128, False, False, True, 6500.0),
            (16, 128, 34, 544, False, 32, False, True, False, 0.0),
            # B=128 W4A8 SH32/SH64 -> True; 4K/16K/SH128 -> False
            (16, 128, 34, 544, True, 32, True, True, True, 7800.0),
            (16, 128, 34, 544, True, 64, True, True, True, 7800.0),
            (16, 128, 8, 8, True, 0, False, False, False, 0.0),
            (16, 128, 34, 544, True, 128, True, False, False, 0.0),
            # B=256 us1 on <=2K, >=64K, SH64/SH128, SH32 W4A8; False on 4K/16K/SH32 BF16
            (16, 256, 2, 2, True, 0, False, True, True, 7500.0),
            (16, 256, 4, 4, False, 0, False, True, False, 0.0),
            (16, 256, 8, 8, False, 0, False, False, False, 0.0),
            (16, 256, 32, 32, True, 0, False, False, False, 0.0),
            (16, 256, 128, 128, False, 0, False, True, False, 0.0),
            (16, 256, 34, 544, True, 32, True, True, False, 0.0),
            (16, 256, 34, 544, False, 32, False, False, False, 0.0),
            (16, 256, 34, 544, True, 64, True, True, True, 8500.0),
            (16, 256, 34, 544, False, 128, False, True, False, 0.0),
            # B=384 us1 on 1K W4A8, 4K, >=16K, SH64/SH128, SH32 W4A8; False on 1K BF16, 8K, SH32 BF16
            (16, 384, 2, 2, True, 0, False, True, True, 7800.0),
            (16, 384, 2, 2, False, 0, False, False, False, 0.0),
            (16, 384, 8, 8, False, 0, False, True, False, 0.0),
            (16, 384, 16, 16, True, 0, False, False, False, 0.0),
            (16, 384, 32, 32, False, 0, False, True, False, 0.0),
            (16, 384, 34, 544, True, 32, True, True, False, 0.0),
            (16, 384, 34, 544, False, 32, False, False, False, 0.0),
            (16, 384, 34, 544, True, 64, True, True, True, 9200.0),
            (16, 384, 34, 544, False, 128, False, True, False, 0.0),
            # B=512 us1 on 4K, 16K..24K BF16 (w163), & SH64 W4A8
            (16, 512, 8, 8, True, 0, False, True, True, 9200.0),
            (16, 512, 8, 8, False, 0, False, True, False, 0.0),
            (16, 512, 32, 32, False, 0, False, True, False, 0.0),
            (16, 512, 34, 544, True, 64, True, True, True, 9500.0),
            # TP=8 negative guards preserved
            (8, 256, 32, 32, True, 0, False, False, False, 0.0),
            (8, 384, 2, 2, True, 0, False, False, False, 0.0),
            (8, 128, 34, 544, False, 64, False, True, False, 0.0),
        )
        for tp_v, b_v, ps_v, pf_v, fp8_v, sg_v, shfp8_v, exp_us, do_aot, cap_kb in cases:
            kw, im_kb = _run_case(
                tp_v, b_v, ps_v, pf_v,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=shfp8_v, compile_aot=do_aot,
            )
            self.assertIs(
                kw["cfg"].unroll_strips, exp_us,
                (tp_v, b_v, pf_v, fp8_v, sg_v, kw["cfg"].unroll_strips),
            )
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (tp_v, b_v, pf_v, fp8_v, sg_v, im_kb))

    def test_w160_us1_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity for unroll_strips=True vs False across m_rows & W4A8/BF16."""
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod

        ip_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(1602026)
        k_dim, nc, sb = 4096, 2048, 512
        for m_rows, x_is_fp8 in ((16, False), (64, True), (64, False)):
            x_np = rng.normal(0.0, 0.3, size=(m_rows, k_dim)).astype(np.float32)
            x_arr = (
                jnp.asarray(np.clip(x_np * 4.0, -448.0, 448.0), jnp.float8_e4m3fn)
                if x_is_fp8
                else jnp.asarray(x_np, jnp.bfloat16)
            )
            w_u32 = rng.integers(0, 0x33333333, size=(k_dim // 8, nc), dtype=np.uint32)
            s_np = rng.uniform(0.01, 0.08, size=(k_dim // sb, nc)).astype(np.float32)

            def _run_gmm(unroll_strips: bool):
                def _kern(x_r, w_r, s_r, out_r):
                    n_st = nc // 1024

                    def _strip(s_idx, acc):
                        c0 = pl.multiple_of(s_idx * 1024, 128)
                        y = fds_mod._fp4_gmm_chunked(
                            x_r, w_r, s_r, m_rows, k_dim, c0, 1024, True, sb,
                            hoist_scales=True, init_acc=None, nc_split512=True,
                            k512_chain=True, x_is_fp8=x_is_fp8,
                        )
                        out_r[pl.ds(0, m_rows), pl.ds(c0, 1024)] = y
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
                        out_shape=jax.ShapeDtypeStruct((m_rows, nc), jnp.float32),
                        in_specs=(v_sp, v_sp, v_sp),
                        out_specs=v_sp,
                        interpret=ip_wait,
                    )(
                        x_arr,
                        jnp.asarray(w_u32, jnp.uint32),
                        jnp.asarray(s_np, jnp.bfloat16),
                    )
                self.assertNotIn("RACE DETECTED", buf.getvalue())
                return np.asarray(arr, np.float32)

            ref = _run_gmm(False)
            got = _run_gmm(True)
            self.assertTrue(np.all(np.isfinite(got)))
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
