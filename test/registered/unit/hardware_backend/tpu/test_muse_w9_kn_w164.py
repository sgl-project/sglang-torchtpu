# SPDX-License-Identifier: Apache-2.0
"""Unit tests, NaN-race Interpret parity, and TPU7x K=62 AOT contracts for Wave-164:
- TP=8 B=128 non-shared 6K..12K (8 < pps <= 24, W4A8 & BF16) force_3scope=True (-92..-182us, -361..-369KB IMEM, 0-ULP)
- TP=16 B=256 non-shared 6K..48K (10 <= pps < 100, W4A8 & BF16) unified unroll_m16_gmm1=True (-82..-195us, 0-ULP)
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


def _set_w164_env(tp: int, *, lhs_fp8: bool = False) -> None:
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


class TestMuseW9KnW164(unittest.TestCase):
    """Tests, Interpret parity, and TPU7x AOT contracts for Wave-164."""

    def test_ast_compile_and_zero_bare_env_in_w164_files(self):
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

    def test_w164_kn_contracts_and_tpu7x_aot(self):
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
            lmh_tn: int = 512,
            compile_aot: bool = False,
        ):
            _set_w164_env(tp, lhs_fp8=lhs_fp8)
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

        # 1. TP=8 B=128 non-shared 6K..12K (8 < pps <= 24) force_3scope=True + fused lmh_tn=512 + guards + K=62 AOT
        for pps_i, fp8_v, sg_v, exp_3s, do_aot, cap_kb in (
            (12, False, 0, True, True, 5800.0),
            (16, False, 0, True, True, 5800.0),
            (16, True, 0, True, True, 5900.0),
            (20, False, 0, True, False, 0.0),
            (24, True, 0, True, True, 5900.0),
            (4, True, 0, True, False, 0.0),
            (8, False, 0, False, False, 0.0),
            (8, True, 0, False, False, 0.0),
            (32, False, 0, False, False, 0.0),
            (32, True, 0, False, False, 0.0),
            (48, True, 0, False, False, 0.0),
            (544, False, 32, False, False, 0.0),
            (544, True, 64, False, False, 0.0),
        ):
            kw, nm, im_kb = _run_case(
                8, 128, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=bool(sg_v and fp8_v),
                with_lmh=True, lmh_tn=512, compile_aot=do_aot,
            )
            self.assertIs(kw["use_3scope"], exp_3s, (pps_i, fp8_v, sg_v))
            self.assertIs(kw["fuse_lm_head_argmax"], True)
            self.assertIn("_fnlmh_", nm)
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))

        # 2. TP=16 B=256 non-shared 6K..48K (10 <= pps < 100) unified unroll_m16_gmm1=True + guards + K=62 AOT
        for pps_i, fp8_v, sg_v, exp_u1, do_aot, cap_kb in (
            (12, False, 0, True, True, 7500.0),
            (80, False, 0, True, True, 7500.0),
            (96, False, 0, True, True, 7500.0),
            (96, True, 0, True, True, 7500.0),
            (8, False, 0, False, False, 0.0),
            (8, True, 0, False, False, 0.0),
            (104, False, 0, False, False, 0.0),
            (128, True, 0, False, False, 0.0),
            (544, False, 32, False, False, 0.0),
            (544, True, 64, False, False, 0.0),
        ):
            kw, _, im_kb = _run_case(
                16, 256, (34 if sg_v else pps_i), pps_i,
                lhs_fp8=fp8_v, sh_grp=sg_v, shfp8=bool(sg_v and fp8_v),
                with_lmh=False, compile_aot=do_aot,
            )
            self.assertIs(kw["cfg"].unroll_m16_gmm1, exp_u1, (pps_i, fp8_v, sg_v))
            if do_aot:
                self.assertTrue(0.0 < im_kb <= cap_kb, (pps_i, fp8_v, im_kb))

    def test_w164_3scope_fnlmh_and_m16_interpret_race_and_0ulp(self):
        """Verify race-checked NaN Interpret 0-ULP parity for fused LMH (B=128 tn=512) & m=16 strips."""
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
        from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds_mod
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import (
            _run_fused_lmh_epilogue,
        )

        ws, H, local_width, vp, b_pad, tn_v = 8, 512, 960, 1024, 128, 512
        org_v = ws * local_width
        cpus = jax.devices("cpu")
        self.assertGreaterEqual(len(cpus), ws)
        mesh = Mesh(np.array(cpus[:ws]), ("model",))
        rng = np.random.default_rng(1642026)
        ip_eager = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )

        w_full = jnp.asarray((rng.standard_normal((H, ws * vp)) * 0.1).astype(np.float32), jnp.float8_e4m3fn)
        sc_full = jnp.asarray(rng.uniform(0.02, 0.08, size=(1, ws * vp)).astype(np.float32))
        x = jnp.asarray((rng.standard_normal((b_pad, H)) * 0.25).astype(np.float32), jnp.bfloat16)
        orig_pc = pl.pallas_call

        def _pc_interp(fn, *a, **kw):
            kw = dict(kw)
            cp = kw.get("compiler_params")
            cid = getattr(cp, "collective_id", 0) if cp is not None else 0
            kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
            kw["interpret"] = ip_eager
            return orig_pc(fn, *a, **kw)

        with mesh:
            with mock.patch.object(pl, "pallas_call", side_effect=_pc_interp):
                ref_v, ref_i = jax.shard_map(
                    lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                        xr, wr, sr,
                        world_size=ws, local_width=local_width, org_vocab_size=org_v,
                        global_vocab_size=org_v, org_vocab_padded_count=local_width,
                        logit_scale=0.5, tn=1024, fp8_act=False,
                    ),
                    mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )(x, w_full, sc_full)
            eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
                b_pad=b_pad, h=H, vp=vp, world_size=ws, tn=tn_v, include_scale_vmem=True
            )
            pack_rows = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)
            v_shapes_t, s_shapes_t = tuple(v_shapes), tuple(s_shapes)

            def _run_epi(xr, wr, sr):
                def _kern(x_r, w_hbm, sc_hbm, ov_ref, oi_ref):
                    def _outer(w_b, sc_v, w_s, sc_s):
                        lmh_mod.prestart_fp8_lm_head_w_dma(
                            w_hbm, w_b, w_s, tn=eff_tn, vp=vp,
                            scale_hbm_ref=sc_hbm, scale_vmem_ref=sc_v, scale_sem=sc_s,
                        )
                        _run_fused_lmh_epilogue(
                            x_r, w_hbm, sc_hbm, ov_ref, oi_ref,
                            world_size=ws, local_width=local_width, org_vocab_size=org_v,
                            global_vocab_size=org_v, org_vocab_padded_count=local_width,
                            logit_scale=0.5, tn=eff_tn, bm_mxu=bm_mxu, use_vreg_carry=use_vreg,
                            vmem_shapes=v_shapes_t, sem_shapes=s_shapes_t,
                            prestarted_w_buf=w_b, prestarted_scale_vmem=sc_v,
                            prestarted_w_sem=w_s, prestarted_scale_sem=sc_s, compact_imem=True,
                        )

                    pl.run_scoped(_outer, v_shapes_t[0], v_shapes_t[-1], s_shapes_t[0], s_shapes_t[-1])

                pv, pi = pl.pallas_call(
                    _kern,
                    out_shape=(
                        jax.ShapeDtypeStruct((pack_rows, 128), jnp.float32),
                        jax.ShapeDtypeStruct((pack_rows, 128), jnp.int32),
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
                    compiler_params=pltpu.CompilerParams(collective_id=0),
                    interpret=ip_eager,
                )(xr, wr, sr)
                return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)

            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(buf):
                got_v, got_i = jax.shard_map(
                    _run_epi, mesh=mesh, in_specs=(P(), P(None, "model"), P(None, "model")),
                    out_specs=(P(), P()), check_vma=False,
                )(x, w_full, sc_full)
            self.assertNotIn("RACE DETECTED", buf.getvalue())
            np.testing.assert_array_equal(np.asarray(got_v).view(np.uint32), np.asarray(ref_v).view(np.uint32))
            np.testing.assert_array_equal(np.asarray(got_i), np.asarray(ref_i))

        # 2. BF16 & FP8 unrolled m=16 GMM strip 0-ULP parity
        k_dim, nc_u, strip_w, sb = 4096, 2048, 512, 512
        ip_wait = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        x_np = rng.normal(0.0, 0.3, size=(16, k_dim)).astype(np.float32)
        w_u = jnp.asarray(rng.integers(0, 0x33333333, size=(k_dim // 8, nc_u), dtype=np.uint32), jnp.uint32)
        s_u = jnp.asarray(rng.uniform(0.01, 0.08, size=(k_dim // sb, nc_u)), jnp.bfloat16)

        x_fp8_np = np.zeros((32, k_dim), dtype=np.float32)
        x_fp8_np[:16] = x_np
        for x_is_fp8, x_in in (
            (False, jnp.asarray(x_np, jnp.bfloat16)),
            (True, jnp.asarray(np.clip(x_fp8_np * 4.0, -448.0, 448.0), jnp.float8_e4m3fn)),
        ):
            def _run_m16(unroll_strips: bool, _xf8=x_is_fp8, _xi=x_in):
                def _kern(x_r, w_r, s_r, out_r):
                    n_st = nc_u // strip_w

                    def _strip(s_idx, acc):
                        c0 = pl.multiple_of(s_idx * strip_w, 128)
                        y = fds_mod._fp4_gmm_chunked(
                            x_r, w_r, s_r, 16, k_dim, c0, strip_w, True, sb,
                            hoist_scales=True, nc_split512=True, k512_chain=True, x_is_fp8=_xf8,
                        )
                        out_r[pl.ds(0, 16), pl.ds(c0, strip_w)] = y
                        return acc + jnp.float32(0.0)

                    if unroll_strips:
                        for si in range(n_st):
                            _strip(jnp.int32(si), jnp.float32(0.0))
                    else:
                        jax.lax.fori_loop(0, n_st, _strip, jnp.float32(0.0))

                v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
                buf_m = io.StringIO()
                with redirect_stdout(buf_m), redirect_stderr(buf_m):
                    arr = pl.pallas_call(
                        _kern,
                        out_shape=jax.ShapeDtypeStruct((16, nc_u), jnp.float32),
                        in_specs=(v_sp, v_sp, v_sp),
                        out_specs=v_sp,
                        interpret=ip_wait,
                    )(_xi, w_u, s_u)
                self.assertNotIn("RACE DETECTED", buf_m.getvalue())
                return np.asarray(arr, np.float32)

            ref_m = _run_m16(False)
            got_m = _run_m16(True)
            self.assertTrue(np.all(np.isfinite(got_m)))
            np.testing.assert_array_equal(got_m.view(np.uint32), ref_m.view(np.uint32))
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    unittest.main()
