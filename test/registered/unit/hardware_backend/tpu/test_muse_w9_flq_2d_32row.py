# SPDX-License-Identifier: Apache-2.0
"""Unit tests for default exact-LHS FP4 32-row zero-spill LHS quant (FLQ=6)."""

from __future__ import annotations

import ast
import builtins as _builtins
import gc
import os
import pathlib
import symtable
import unittest
from unittest.mock import patch

import jax
import jax.experimental.pallas as pl
import jax.experimental.pallas.tpu as pltpu
import jax.numpy as jnp
from jax.experimental import topologies
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


def _base_exact_env() -> dict[str, str]:
    return {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_KV_PACK_HEADS": "0",
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_KV_PACK_BD4": "0",
        "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v10_sp",
        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "0",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,4096,2,2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "5",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
    }


class TestMuseW9Flq2d32Row(unittest.TestCase):
    def test_ast_compile_symtable_and_scoping_guards(self) -> None:
        from sglang_tpu.envs import envs
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
            resolve_flq_exact_fp4_mode,
        )

        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins)) | {"__class__"}
        checked_rels = (
            "sglang_tpu/envs.py",
            "sglang_tpu/moe/pallas/fused_rs_muse/prefill_gmm_opts.py",
            "sglang_tpu/moe/pallas/fused_rs_muse/gmm_v2_gather_scatter.py",
            "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_flq_2d_32row.py",
        )
        for rel in checked_rels:
            src = (repo / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            compile(tree, rel, "exec")
            top = symtable.symtable(src, rel, "exec")
            mod_syms = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_namespace() or s.is_local()
            } | {
                "__file__",
                "__name__",
                "__package__",
                "__doc__",
                "__spec__",
                "__loader__",
                "__cached__",
            }

            def _walk(tbl: symtable.SymbolTable) -> None:
                for sym in tbl.get_symbols():
                    if (
                        sym.is_global()
                        and not sym.is_assigned()
                        and not sym.is_imported()
                        and sym.get_name() not in mod_syms
                        and sym.get_name() not in builtins_set
                    ):
                        self.fail(
                            f"Unbound global in {rel}::{tbl.get_name()}: {sym.get_name()}"
                        )
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)

            if rel.startswith("sglang_tpu/") and rel != "sglang_tpu/envs.py":
                for node in ast.walk(tree):
                    if (
                        isinstance(node, ast.Attribute)
                        and node.attr == "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4"
                    ):
                        found_accessor = any(
                            isinstance(call, ast.Call)
                            and isinstance(call.func, ast.Attribute)
                            and call.func.attr in ("get", "is_set")
                            and call.func.value is node
                            for call in ast.walk(tree)
                        )
                        self.assertTrue(
                            found_accessor,
                            f"{rel}:{node.lineno} accesses GMM_FLQ_EXACT_FP4 without .get()/.is_set()",
                        )

        with patch.dict(os.environ, _base_exact_env(), clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4", None)
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW", None)
            self.assertFalse(envs.SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4.is_set())
            self.assertEqual(envs.SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4.get(), 0)
            self.assertEqual(envs.SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW.get(), 0)

            base_kw = dict(
                tile_k=4096,
                lhs_quant_dtype=jnp.float8_e4m3fn,
                lhs_quant_block_size=4096,
                rhs_quant_dtype=jnp.float4_e2m1fn,
                rhs_quant_block_size=512,
                rhs_has_scale=True,
                has_prequant_rhs=False,
                static_fp8_lhs=False,
                has_fp4_lhs=False,
                fp8_direct_write=False,
                fp4_acc_mode=3,
                fast_lhs_quant=1,
                scoped_w4a8_mode=0,
                eo_fp8_mode=0,
                use_dedicated_w2_fp8_cache=False,
                k256_tiles=False,
            )
            for sz_m in (8192, 16384, 32768):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=sz_m, **base_kw), (6, False)
                )
            for sz_m in (65536, 131072, 262144):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=sz_m, **base_kw), (13, False)
                )
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(
                        size_m=sz_m, can_fuse_g2_amax=False, **base_kw
                    ),
                    (6, False),
                )

            neg_cases = (
                {"size_m": 4096},
                {"k256_tiles": True},
                {"fp4_acc_mode": 0},
                {"fp4_acc_mode": 1},
                {"fast_lhs_quant": 0},
                {"scoped_w4a8_mode": 8},
                {"eo_fp8_mode": 1},
                {"use_dedicated_w2_fp8_cache": True},
                {"static_fp8_lhs": True},
                {"has_prequant_rhs": True},
                {"has_fp4_lhs": True},
                {"fp8_direct_write": True},
                {"rhs_quant_dtype": jnp.float8_e4m3fn},
                {"rhs_has_scale": False},
                {"lhs_quant_dtype": None},
                {"lhs_quant_block_size": 2048},
            )
            for ov in neg_cases:
                kw = {"size_m": 65536, **base_kw, **ov}
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(**kw), (0, False), f"Failed neg {ov}"
                )

            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw), (0, False)
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw), (0, True)
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "6"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw), (6, False)
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "9"}, clear=False
            ):
                with self.assertRaises(ValueError):
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw)

    def test_interpret_0ulp_parity_quantize_2d_and_inner_kernel(self) -> None:
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
            Dimensions,
            GmmConfigs,
            InputConfigs,
            MetadataRef,
            TileSizes,
            WeightsRef,
            inner_kernel,
        )
        from sglang_tpu.moe.pallas.fused_rs_muse.prefill_gmm_opts import (
            quantize_2d_lhs_32row_fp8,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20261219)

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            # 1. Direct eager race-checked 0-ULP parity of quantize_2d_lhs_32row_fp8 vs legacy 2D path.
            for tm, tk in ((128, 4096), (256, 4096), (256, 2048)):
                x_np = rng.normal(0.0, 2.5, (tm, tk)).astype(np.float32)
                x_np[0, :] = 0.0
                x_np[31, :16] = 64.0
                x_bf16 = jnp.asarray(x_np, jnp.bfloat16)

                def _run_2d(use_32row: bool) -> tuple[np.ndarray, np.ndarray]:
                    def _k2d(x_ref, fp8_out_ref, sc_out_ref):
                        if use_32row:
                            quantize_2d_lhs_32row_fp8(
                                x_ref,
                                fp8_out_ref,
                                sc_out_ref,
                                tile_m=tm,
                                tile_k=tk,
                                scale_b_id=0,
                                k_step=1024,
                            )
                        else:
                            lmax = None
                            for k0 in range(0, tk, 256):
                                b2 = x_ref[:, k0 : k0 + 256].astype(jnp.bfloat16)
                                m128 = jnp.maximum(jnp.abs(b2[:, :128]), jnp.abs(b2[:, 128:]))
                                lmax = m128 if lmax is None else jnp.maximum(lmax, m128)
                            amax = jnp.max(lmax, axis=1, keepdims=True).astype(jnp.float32)
                            inv = jnp.where(
                                amax == 0.0,
                                jnp.zeros_like(amax),
                                jnp.float32(448.0) / jnp.maximum(amax, jnp.float32(1e-30)),
                            ).astype(jnp.bfloat16)
                            sc = jnp.where(
                                amax == 0.0,
                                jnp.zeros_like(amax),
                                amax * jnp.float32(1.0 / 448.0),
                            )
                            sc_out_ref[0, :, :] = jnp.broadcast_to(sc, (tm, 128))
                            for k0 in range(0, tk, 256):
                                b2 = x_ref[:, k0 : k0 + 256].astype(jnp.bfloat16)
                                fp8_out_ref[:, k0 : k0 + 256] = (b2 * inv).astype(
                                    jnp.float8_e4m3fn
                                )

                    fp8_arr, sc_arr = pl.pallas_call(
                        _k2d,
                        out_shape=(
                            jax.ShapeDtypeStruct((tm, tk), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((1, tm, 128), jnp.float32),
                        ),
                        in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)],
                        out_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                        ],
                        interpret=interp,
                    )(x_bf16)
                    return np.asarray(fp8_arr.astype(jnp.float32)), np.asarray(sc_arr)

                f_new, s_new = _run_2d(True)
                f_ref, s_ref = _run_2d(False)
                self.assertTrue(np.isfinite(f_new).all())
                np.testing.assert_array_equal(f_new, f_ref)
                np.testing.assert_array_equal(s_new, s_ref)

            # 2. Full inner_kernel GMM1 (3D) + GMM2 (2D) eager race-checked 0-ULP parity.
            tn = 512

            def _run_ik(
                x_np: np.ndarray,
                w_u32: jax.Array,
                s_bf16: jax.Array,
                gs: jax.Array,
                size_m: int,
                tm: int,
                tk: int,
                fuse_act: str | None,
                skip_row_mask: bool,
                valid_rows: int,
                flq_ex_ov: str | None,
                flq_rmw_ov: str | None = None,
            ) -> np.ndarray:
                out_n = tn // 2 if fuse_act == "silu" else tn
                cfgs = GmmConfigs(
                    dims=Dimensions(
                        size_m=size_m,
                        size_k=tk,
                        size_n=tn,
                        size_group=1,
                        size_lhs_group=1,
                        size_lhs_sublane=8,
                    ),
                    tiles=TileSizes(tile_m=tm, tile_k=tk, tile_n=tn),
                    lhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float8_e4m3fn.dtype,
                        quant_block_size=tk,
                        dtype=jnp.bfloat16,
                    ),
                    rhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float4_e2m1fn.dtype,
                        quant_block_size=512,
                        dtype=jnp.float4_e2m1fn,
                        has_bias=False,
                        has_scale=True,
                        packing=8,
                        num_quant_blocks=tk // 512,
                    ),
                    out_dtype=jnp.bfloat16,
                    acc_dtype=jnp.float32,
                    zero_init=False,
                    fuse_act=fuse_act,
                )
                use_3d = fuse_act == "silu"
                x_arr = (
                    jnp.asarray(x_np.reshape(tm, tk // 128, 128), jnp.bfloat16)
                    if use_3d
                    else jnp.asarray(x_np, jnp.bfloat16)
                )

                def _ker(x_r, w_r, s_r, gs_r, out_r, p1_r, sc_r, acc_r, mg_r, mo_r):
                    mg_r[0] = jnp.int32(0)
                    mo_r[0] = jnp.int32(0)
                    mo_r[1] = jnp.int32(valid_rows)
                    meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                    inner_kernel(
                        None,
                        WeightsRef(weight=w_r, scale=s_r, bias=None),
                        out_r,
                        p1_r,
                        acc_r,
                        meta,
                        cfgs=cfgs,
                        gs_gate_ref=gs_r,
                        gs_up_ref=gs_r if fuse_act == "silu" else None,
                        scatter_mode=True,
                        _k_id=0,
                        _num_k=1,
                        _gm_id=0,
                        _n_id=0,
                        _num_n=1,
                        prequant_lhs_fp8_ref=p1_r,
                        prequant_lhs_scale_ref=sc_r,
                        skip_row_mask=skip_row_mask,
                        lhs_3d_vmem_ref=x_r if use_3d else None,
                        lhs_2d_vmem_ref=None if use_3d else x_r,
                        vectorized_dequant=True,
                    )

                env_m = {**_base_exact_env(), "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1"}
                if flq_ex_ov is not None:
                    env_m["SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4"] = flq_ex_ov
                if flq_rmw_ov is not None:
                    env_m["SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW"] = flq_rmw_ov
                with patch.dict(os.environ, env_m, clear=False):
                    if flq_ex_ov is None:
                        os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4", None)
                    if flq_rmw_ov is None:
                        os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW", None)
                    jax.clear_caches()
                    return np.asarray(
                        pl.pallas_call(
                            _ker,
                            out_shape=jax.ShapeDtypeStruct((tm, out_n), jnp.bfloat16),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                            ],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=[
                                pltpu.VMEM((tm, tk), jnp.float8_e4m3fn),
                                pltpu.VMEM((2, tm, 128), jnp.float32),
                                pltpu.VMEM((tm, tn), jnp.float32),
                                pltpu.SMEM((1,), jnp.int32),
                                pltpu.SMEM((2,), jnp.int32),
                            ],
                            interpret=interp,
                        )(x_arr, w_u32, s_bf16, gs).astype(jnp.float32)
                    )

            for size_m, tm, tk, fuse_act, skip_mask, valid_rows in (
                (32768, 128, 4096, "silu", True, 128),
                (32768, 128, 2048, None, False, 97),
                (65536, 256, 4096, "silu", False, 211),
                (65536, 256, 4096, None, True, 256),
            ):
                w_u32 = jnp.asarray(
                    rng.integers(0, 2**31 - 1, size=(tk // 8, tn), dtype=np.uint32)
                )
                s_bf16 = jnp.asarray(
                    np.exp(rng.normal(-2.2, 0.2, size=(tk // 512, tn))).astype(np.float32),
                    jnp.bfloat16,
                )
                gs = jnp.full((1,), 0.125, dtype=jnp.float32)
                x_np = rng.normal(0.0, 0.5, (tm, tk)).astype(np.float32)
                out_on = _run_ik(
                    x_np, w_u32, s_bf16, gs, size_m, tm, tk, fuse_act, skip_mask, valid_rows, None
                )
                out_off = _run_ik(
                    x_np, w_u32, s_bf16, gs, size_m, tm, tk, fuse_act, skip_mask, valid_rows, "0"
                )
                self.assertTrue(np.isfinite(out_on[:valid_rows]).all())
                if not skip_mask:
                    self.assertTrue(np.all(out_on[valid_rows:] == 0.0))
                np.testing.assert_array_equal(out_on[:valid_rows], out_off[:valid_rows])

    def test_tpu7x_aot_default_on_killswitch_and_isolation(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x1"
                )
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")

            ep, e_loc, hid, inter = 8, 32, 8192, 4096
            in_sp = (
                P("model", None),
                P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )

            def _compile(t_loc: int, env_ov: dict[str, str]) -> tuple[str, int, int]:
                e_tot_val = ep * e_loc
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_t = NamedSharding(mesh, P("model", None))
                t_tot = ep * t_loc
                p_specs = [
                    sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                    sd((t_tot, hid), jnp.float32, sharding=sh_t),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                    sd((hid, e_tot_val), jnp.float32, sharding=sh_r),
                    sd((e_tot_val,), jnp.float32, sharding=sh_r),
                    sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((inter,), jnp.float32, sharding=sh_r),
                    sd((inter,), jnp.bfloat16, sharding=sh_r),
                    sd((e_tot_val, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot_val, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot_val, 8, inter * 2), jnp.bfloat16, sharding=sh_m),
                    sd((e_tot_val, 8, inter), jnp.bfloat16, sharding=sh_m),
                    sd((inter,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                ]
                jax.clear_caches()
                cleared = (
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU",
                    "SGLANG_TPU_MUSE_KERNEL_SCOPED_EXACT_FP4",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8",
                )
                with patch.dict(os.environ, env_ov, clear=False):
                    for ck in cleared:
                        if ck not in env_ov:
                            os.environ.pop(ck, None)
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                    *a,
                                    mesh=mesh,
                                    router_mode="bf16_hilo",
                                    b2_layout="nstream",
                                    b2_two_half=True,
                                    b2_deq0_first=True,
                                    b2_deq0_new_buffer=True,
                                    hoist_routing=True,
                                    d_layout="4slab",
                                    d_tok_tile=64,
                                    d_fp8_unpool=True,
                                    next_in_gather_static_fp8=True,
                                    causal_chunk_stream=True,
                                    stream_bf16=False,
                                    in_shard_map=True,
                                ),
                                mesh=mesh,
                                in_specs=in_sp,
                                out_specs=(P("model", None),) * 4,
                                check_vma=False,
                            )
                        )
                        .lower(*p_specs)
                        .compile()
                    )
                    hlo = comp.as_text()
                    ma = comp.memory_analysis()
                    imem = int(getattr(ma, "generated_code_size_in_bytes", -1))
                    temp = int(getattr(ma, "temp_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    self.assertGreater(temp, 0)
                    del comp
                    gc.collect()
                    return hlo, imem, temp

            from sglang_tpu.envs import envs as _t_envs

            _se_default_on = (
                getattr(_t_envs, "SGLANG_TPU_MUSE_KERNEL_SCOPED_EXACT_FP4", None)
                is not None
            )
            base_env = _base_exact_env()
            for t_loc in (512, 1024, 2048):
                hlo_on, imem_on, temp_on = _compile(t_loc, base_env)
                hlo_off, imem_off, temp_off = _compile(
                    t_loc,
                    {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"},
                )
                exp_tag = "-flqr13" if (_se_default_on and t_loc >= 1024) else "-flqr6"
                self.assertIn(exp_tag, hlo_on, f"Expected {exp_tag} at t_loc={t_loc}")
                self.assertIn("-flqr0", hlo_off, f"Expected -flqr0 at t_loc={t_loc}")
                self.assertNotIn("-flqr6", hlo_off, f"Unexpected -flqr6 at t_loc={t_loc}")
                self.assertNotIn("-flqr13", hlo_off, f"Unexpected -flqr13 at t_loc={t_loc}")
                self.assertLessEqual(temp_on, temp_off)
                self.assertLess(imem_on, 30_000_000)

            # Explicit GMM_FLQ_ZERO_RMW=3 yields cleanly without -flqr6 tag.
            hlo_flq3, _, _ = _compile(
                1024, {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3"}
            )
            self.assertNotIn("-flqr", hlo_flq3)

            # Static-FP8-LHS isolation: untouched, +0 B IMEM/temp.
            slh_env = {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}
            hlo_slh, imem_slh, temp_slh = _compile(1024, slh_env)
            hlo_slh_off, imem_slh_off, temp_slh_off = _compile(
                1024,
                {**slh_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"},
            )
            self.assertNotIn("-flqr", hlo_slh)
            self.assertNotIn("-flqr", hlo_slh_off)
            self.assertEqual(imem_slh, imem_slh_off)
            self.assertEqual(temp_slh, temp_slh_off)

            # Default runtime (FLQ=0, FP4_LHS_QBS=0, FP4_ACC_MODE=0): untouched, +0 B IMEM/temp.
            def_rt = {"SGLANG_TPU_MUSE_KERNEL_ENABLED": "1"}
            hlo_def, imem_def, temp_def = _compile(1024, def_rt)
            hlo_def_off, imem_def_off, temp_def_off = _compile(
                1024,
                {**def_rt, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"},
            )
            self.assertNotIn("-flqr", hlo_def)
            self.assertNotIn("-flqr", hlo_def_off)
            self.assertEqual(imem_def, imem_def_off)
            self.assertEqual(temp_def, temp_def_off)


if __name__ == "__main__":
    unittest.main()
