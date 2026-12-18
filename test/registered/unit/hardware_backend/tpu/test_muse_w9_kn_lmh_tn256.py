# SPDX-License-Identifier: Apache-2.0
"""Unit, race-checked CPU Interpret 0-ULP, and TPU7x K=62 AOT zero-spill tests for PR #3.

Covers:
  1. Default-ON ``SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK=1`` (with ``LM_HEAD_FP8_ACT=0``).
  2. ``_select_kn_fused_lm_head_tn=256`` for TP=8 ``B=32`` non-shared ``0 < pps_ful <= 5`` (``B=64`` uses ``1024``).
  3. Race-checked NaN CPU Interpret strict 0-ULP bit-exact parity for ``tn=256`` at ``B=32/64``.
  4. TPU7x K=62 AOT compilation with ``0`` spills (``temp_size_in_bytes == 0``) for ``tn=256``.
"""

from __future__ import annotations

import ast
import gc
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


class TestMuseW9KnLmhTn256(unittest.TestCase):
    def test_defaults_routing_and_zero_bare_environ(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models import muse_spark as ms_mod
        from sglang_tpu.models.muse_spark import _select_kn_fused_lm_head_tn
        from sglang_tpu.muse_megakernel.decode import b1_moe_ops

        self.assertTrue(tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK.default)
        self.assertFalse(tpu_envs.SGLANG_TPU_MUSE_LM_HEAD_FP8_ACT.default)

        # B=32 non-shared pps<=5 -> 256; B=32 5<pps<=8 or >=20K or shared -> 512; B=32 8<pps<=32 -> 1024;
        # B=64 non-shared 0<pps<=2 or shared(sh_grp!=32) -> 1024; B=64 non-shared pps>2 or sh_grp==32 -> None
        for pps_v in (1, 2):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False), 256)
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_v, is_shared_ful=False), 1024)
        for pps_v in (4, 5):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False), 256)
            self.assertIsNone(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_v, is_shared_ful=False))
        for pps_v in (6, 8, 36, 544):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False), 512)
            self.assertIsNone(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_v, is_shared_ful=False))
        for pps_v in (9, 16, 32):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=False), 1024)
        for pps_v in (4, 68, 544):
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=32, pps_ful=pps_v, is_shared_ful=True), 512)
            self.assertEqual(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_v, is_shared_ful=True), 1024)
            self.assertIsNone(_select_kn_fused_lm_head_tn(tp=8, n_tok=64, pps_ful=pps_v, is_shared_ful=True, sh_grp_ful=32))

        # b1_moe_ops accepts 256 and keeps 128 rejected
        lmh_256 = (25256, 202048, 202048, 25256, 0.5, 256, True)
        with (
            mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
            mock.patch.object(
                b1_moe_ops,
                "_export_superkernel_op",
                side_effect=lambda nm, ws, tn, ss, n_out, fn: (nm, n_out),
            ),
        ):
            op = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                8,
                final_norm_only_last=True,
                lm_head_argmax_cfg=lmh_256,
            )
            self.assertIn("_fnlmh_", op[0])
            with self.assertRaises(ValueError):
                b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
                    8,
                    final_norm_only_last=True,
                    lm_head_argmax_cfg=(25256, 202048, 202048, 25256, 0.5, 128, True),
                )

        # Zero bare os.environ / os.getenv in _select_kn_fused_lm_head_tn
        repo_root = Path(ms_mod.__file__).resolve().parents[2]
        tree_ms = ast.parse((repo_root / "sglang_tpu/models/muse_spark.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree_ms):
            if isinstance(node, ast.FunctionDef) and node.name == "_select_kn_fused_lm_head_tn":
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Attribute)
                        and isinstance(sub.value, ast.Name)
                        and sub.value.id == "os"
                        and sub.attr in ("environ", "getenv")
                    ):
                        self.fail(f"Found bare os.{sub.attr} in {node.name}")

    def test_tn256_interpret_race_and_0ulp_parity(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
        from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kn_kernel import (
            _run_fused_lmh_epilogue,
        )

        ws, h_dim = 8, 512
        local_width = 960
        vp = 1024
        org_v = ws * local_width
        cpus = jax.devices("cpu")
        self.assertGreaterEqual(len(cpus), ws)
        mesh = Mesh(np.array(cpus[:ws]), ("model",))
        rng = np.random.default_rng(256019)
        ip = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        w_full = jnp.asarray((rng.standard_normal((h_dim, ws * vp)) * 0.1).astype(np.float32), jnp.float8_e4m3fn)
        sc_full = jnp.asarray(rng.uniform(0.02, 0.08, size=(1, ws * vp)).astype(np.float32))
        orig_pc = pl.pallas_call

        def _pc_interp(fn, *a, **kw):
            kw = dict(kw)
            cp = kw.get("compiler_params")
            cid = getattr(cp, "collective_id", 0) if cp is not None else 0
            kw["compiler_params"] = pltpu.CompilerParams(collective_id=(0 if cid is None else cid))
            kw["interpret"] = ip
            return orig_pc(fn, *a, **kw)

        with mesh:
            for b_pad in (32, 64):
                x = jnp.asarray((rng.standard_normal((b_pad, h_dim)) * 0.25).astype(np.float32), jnp.bfloat16)
                with mock.patch.object(pl, "pallas_call", side_effect=_pc_interp):
                    ref_v, ref_i = jax.shard_map(
                        lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                            xr, wr, sr,
                            world_size=ws,
                            local_width=local_width,
                            org_vocab_size=org_v,
                            global_vocab_size=org_v,
                            org_vocab_padded_count=local_width,
                            logit_scale=0.5,
                            tn=1024,
                            fp8_act=False,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )(x, w_full, sc_full)

                    got_am_v, got_am_i = jax.shard_map(
                        lambda xr, wr, sr: lmh_mod.fp8_lm_head_argmax_jax(
                            xr, wr, sr,
                            world_size=ws,
                            local_width=local_width,
                            org_vocab_size=org_v,
                            global_vocab_size=org_v,
                            org_vocab_padded_count=local_width,
                            logit_scale=0.5,
                            tn=256,
                            fp8_act=False,
                        ),
                        mesh=mesh,
                        in_specs=(P(), P(None, "model"), P(None, "model")),
                        out_specs=(P(), P()),
                        check_vma=False,
                    )(x, w_full, sc_full)

                np.testing.assert_array_equal(
                    np.asarray(ref_v, dtype=np.float32).view(np.uint32),
                    np.asarray(got_am_v, dtype=np.float32).view(np.uint32),
                )
                np.testing.assert_array_equal(
                    np.asarray(ref_i, dtype=np.int32),
                    np.asarray(got_am_i, dtype=np.int32),
                )

                eff_tn, bm_mxu, use_vreg, v_shapes, s_shapes = lmh_mod.fp8_lm_head_argmax_scratch_shapes(
                    b_pad=b_pad, h=h_dim, vp=vp, world_size=ws, tn=256, include_scale_vmem=True
                )
                self.assertEqual(eff_tn, 256)
                pack_rows = lmh_mod.fp8_lm_head_argmax_pack_rows(b_pad)
                v_shapes_t = tuple(v_shapes)
                s_shapes_t = tuple(s_shapes)

                for prefetch in (False, True):
                    def _run_epi(xr, wr, sr, *, _pf=prefetch):
                        def _kern(x_ref, w_hbm, sc_hbm, ov_ref, oi_ref):
                            if _pf:
                                def _outer(w_b, sc_v, w_s, sc_s):
                                    lmh_mod.prestart_fp8_lm_head_w_dma(
                                        w_hbm, w_b, w_s,
                                        tn=eff_tn, vp=vp,
                                        scale_hbm_ref=sc_hbm, scale_vmem_ref=sc_v, scale_sem=sc_s,
                                    )
                                    _run_fused_lmh_epilogue(
                                        x_ref, w_hbm, sc_hbm, ov_ref, oi_ref,
                                        world_size=ws,
                                        local_width=local_width,
                                        org_vocab_size=org_v,
                                        global_vocab_size=org_v,
                                        org_vocab_padded_count=local_width,
                                        logit_scale=0.5,
                                        tn=eff_tn,
                                        bm_mxu=bm_mxu,
                                        use_vreg_carry=use_vreg,
                                        vmem_shapes=v_shapes_t,
                                        sem_shapes=s_shapes_t,
                                        prestarted_w_buf=w_b,
                                        prestarted_scale_vmem=sc_v,
                                        prestarted_w_sem=w_s,
                                        prestarted_scale_sem=sc_s,
                                        compact_imem=True,
                                    )

                                pl.run_scoped(_outer, v_shapes_t[0], v_shapes_t[-1], s_shapes_t[0], s_shapes_t[-1])
                            else:
                                _run_fused_lmh_epilogue(
                                    x_ref, w_hbm, sc_hbm, ov_ref, oi_ref,
                                    world_size=ws,
                                    local_width=local_width,
                                    org_vocab_size=org_v,
                                    global_vocab_size=org_v,
                                    org_vocab_padded_count=local_width,
                                    logit_scale=0.5,
                                    tn=eff_tn,
                                    bm_mxu=bm_mxu,
                                    use_vreg_carry=use_vreg,
                                    vmem_shapes=v_shapes_t,
                                    sem_shapes=s_shapes_t,
                                    compact_imem=True,
                                )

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
                            compiler_params=pltpu.CompilerParams(collective_id=1),
                            interpret=ip,
                        )(xr, wr, sr)
                        return pv[0, :b_pad].reshape(b_pad, 1), pi[0, :b_pad].reshape(b_pad, 1)

                    buf = io.StringIO()
                    with redirect_stdout(buf), redirect_stderr(buf):
                        got_v, got_i = jax.shard_map(
                            _run_epi,
                            mesh=mesh,
                            in_specs=(P(), P(None, "model"), P(None, "model")),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )(x, w_full, sc_full)
                    self.assertNotIn("race", buf.getvalue().lower(), buf.getvalue())
                    self.assertTrue(np.all(np.isfinite(np.asarray(got_v, dtype=np.float32))))
                    np.testing.assert_array_equal(
                        np.asarray(ref_v, dtype=np.float32).view(np.uint32),
                        np.asarray(got_v, dtype=np.float32).view(np.uint32),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(ref_i, dtype=np.int32),
                        np.asarray(got_i, dtype=np.int32),
                    )
        jax.clear_caches()
        gc.collect()

    def test_tn256_k62_tpu7x_aot_zero_spills(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from sglang_tpu.kernels import fp8_lm_head_fused as lmh_mod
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
        for b_w in (32, 64):
            with jax.set_mesh(mesh8):
                sh_am = (
                    s((b_w, 8192), jnp.bfloat16, sharding=NamedSharding(mesh8, P())),
                    s((8192, 25600), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P())),
                    s((1, 25600), jnp.float32, sharding=NamedSharding(mesh8, P())),
                )
                comp_am = jax.jit(
                    jax.shard_map(
                        lambda x, w, sc: lmh_mod.fp8_lm_head_argmax_jax(
                            x, w, sc, world_size=8, local_width=25256, org_vocab_size=202048,
                            global_vocab_size=202048, org_vocab_padded_count=25256,
                            logit_scale=0.5, tn=256, fp8_act=False,
                        ),
                        mesh=mesh8, in_specs=(P(), P(), P()), out_specs=(P(), P()), check_vma=False,
                    )
                ).lower(*sh_am).compile()
                ma_am = comp_am.memory_analysis()
                self.assertEqual(int(getattr(ma_am, "temp_size_in_bytes", -1)), 0)
                self.assertLessEqual(float(ma_am.generated_code_size_in_bytes) / 1024.0, 500.0)
                del comp_am
        env_case = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
            "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "1",
            "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
            "SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES": "3",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
            "SGLANG_TPU_MUSE_DECODE_FREE_SCALE_MODE": "b64_all",
            "SGLANG_TPU_RPA_V3_DECODE_ADAPTIVE": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_V2": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FAST_W8": "1",
            "SGLANG_TPU_RPA_V3_DECODE_FUSED_OUT": "1",
            "SGLANG_TPU_RPA_V3_DECODE_SW_WINDOW_ALIGNED": "1",
            "SGLANG_TPU_RPA_V3_DECODE_ZERO_KV_TAIL": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_REPLICA_COST_MODE": "tiles",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        }
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=1280, gate_cols=1024)) + 127)
            // 128
        ) * 128
        rm = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4,swanoz,noquest"
        for b_w in (32, 64):
            r_pair = b_w // 4
            raw_args = [
                s((61, 4), jnp.int32), s((r_pair, 8192), jnp.float32), s((b_w, 1024), jnp.bfloat16),
                s((b_w,), jnp.int32), s((b_w * 4,), jnp.int32), s((b_w * 4,), jnp.int32),
                s((b_w + 1,), jnp.int32), s((b_w + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
                s((62, 1024, 8192), jnp.float8_e4m3fn), s((62, 8192, 2048), jnp.float8_e4m3fn),
                s((62, 8192, 256), jnp.bfloat16),
                s((62, 32, 4096, 8192), jnp.float4_e2m1fn), s((62, 32, 8, 8192), jnp.bfloat16),
                s((62, 32, 4096, 4096), jnp.float4_e2m1fn), s((62, 32, 8, 4096), jnp.bfloat16),
                s((62, 4096, 4096), jnp.float8_e4m3fn), s((61, 8192, 1280), jnp.float8_e4m3fn),
                s((61, 8192, 1024), jnp.float8_e4m3fn),
                s((62, 2, v_cols), jnp.float32), s((46, 580, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((16, 580, 256, 1, 4, 128), jnp.float8_e4m3fn),
                s((b_w, 2, 128), jnp.float32), s((62, 4), jnp.float32),
                s((62, 4, 4096, 8192), jnp.float4_e2m1fn), s((62, 4, 8, 8192), jnp.bfloat16),
                s((62, 4, 4096, 4096), jnp.float4_e2m1fn), s((62, 4, 8, 4096), jnp.bfloat16),
                s((62, 4, 32), jnp.int32),
                s((8192, 25600), jnp.float8_e4m3fn), s((25600,), jnp.float32),
            ]
            with mock.patch.dict(os.environ, env_case), jax.set_mesh(mesh8):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in raw_args)
                comp = jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            jax.lax.axis_index("model").astype(jnp.int32),
                            a[1], a[2], a[0], a[3], a[4], a[5], a[6], a[7], a[8], a[9],
                            a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19],
                            a[20], a[21], a[22],
                            cos_sin_step=a[23], free_params_stack=a[24],
                            rep_w1_stack=a[25], rep_s1_stack=a[26], rep_w2_stack=a[27], rep_s2_stack=a[28],
                            replica_meta_stack=a[29], k_summary_full=None,
                            world_size=8, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                            rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                            kv_pack_dense2=True, kv_pack_bd4=False,
                            replica_cost_mode="tiles", ep_axis_name="model", allow_large_b=False,
                            final_norm_only_last=True, final_eps=1e-5, final_scale_input=False,
                            lmh_w8k=a[30], lmh_scale=a[31],
                            lmh_local_width=25256,
                            lmh_org_vocab_size=202048,
                            lmh_global_vocab_size=202048,
                            lmh_org_vocab_padded_count=25256,
                            lmh_logit_scale=0.5,
                            lmh_tn=256,
                            lmh_prefetch=True,
                            lmh_compact_imem=True,
                        ),
                        mesh=mesh8, in_specs=(P(),) * len(raw_args), out_specs=(P(), P(), P()), check_vma=False,
                    )
                ).lower(*sh).compile()
                ma = comp.memory_analysis()
                im_kb = float(ma.generated_code_size_in_bytes) / 1024.0
                self.assertGreater(im_kb, 0.0)
                self.assertLessEqual(im_kb, 3750.0, f"B={b_w} tn=256 IMEM={im_kb:.1f}KB > 3750KB")
                del comp
        jax.clear_caches()
        gc.collect()

    def test_precompile_kernels_after_loading_without_lm_head_attr(self) -> None:
        from types import SimpleNamespace
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models import muse_spark as ms_mod

        for with_stub_head in (False, True):
            model = object.__new__(ms_mod.MuseSparkForConditionalGeneration)
            model._megakernel_enabled = False
            model.model = SimpleNamespace(
                start_layer=0,
                end_layer=0,
                embed_tokens=SimpleNamespace(weight=None),
                prefill_kernels=None,
            )
            if with_stub_head:
                model.lm_head = SimpleNamespace()
            with (
                mock.patch.object(
                    ms_mod,
                    "get_disagg",
                    return_value=SimpleNamespace(disaggregation_mode="null"),
                ),
                tpu_envs.SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK.override(True),
                tpu_envs.SGLANG_TPU_MUSE_FP8_LM_HEAD.override(False),
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.override(False),
                tpu_envs.SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES.override(False),
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.override(False),
                tpu_envs.SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES.override(0),
            ):
                ms_mod.MuseSparkForConditionalGeneration.precompile_kernels_after_loading(
                    model
                )


if __name__ == "__main__":
    unittest.main()
