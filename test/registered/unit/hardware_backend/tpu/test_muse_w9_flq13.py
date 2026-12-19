# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-a1 tests for FLQ=13 fused GMM1 amax + 1-pass 32-row GMM2 quant."""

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
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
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


class TestMuseW9Flq13(unittest.TestCase):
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
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_flq13.py",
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

            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "13"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=32768, **base_kw), (13, False)
                )
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(
                        size_m=65536, can_fuse_g2_amax=False, **base_kw
                    ),
                    (6, False),
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "6"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw), (6, False)
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"}, clear=False
            ):
                self.assertEqual(
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw), (0, True)
                )
            with patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "9"}, clear=False
            ):
                with self.assertRaises(ValueError):
                    resolve_flq_exact_fp4_mode(size_m=65536, **base_kw)

    def test_interpret_0ulp_chained_gmm1_gmm2_amax_fusion(self) -> None:
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_v2_gather_scatter import (
            Dimensions,
            GmmConfigs,
            InputConfigs,
            MetadataRef,
            TileSizes,
            WeightsRef,
            inner_kernel,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager",
            detect_races=True,
            uninitialized_memory="nan",
        )
        rng = np.random.default_rng(20261248)
        tm, k1, n1, n2 = 256, 4096, 4096, 512
        tn1 = 2048  # 2 N-tiles (n_id=0, n_id=1) -> tests merge_prev=True in _flush_g2_amax_m128
        k2 = n1 // 2  # 2048

        with (
            patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            w1_u32 = jnp.asarray(
                rng.integers(0, 2**31 - 1, size=(2, k1 // 8, tn1), dtype=np.uint32)
            )
            w1s = jnp.asarray(
                np.exp(rng.normal(-2.2, 0.2, size=(2, k1 // 512, tn1))).astype(np.float32),
                jnp.bfloat16,
            )
            w2_u32 = jnp.asarray(
                rng.integers(0, 2**31 - 1, size=(k2 // 8, n2), dtype=np.uint32)
            )
            w2s = jnp.asarray(
                np.exp(rng.normal(-2.2, 0.2, size=(k2 // 512, n2))).astype(np.float32),
                jnp.bfloat16,
            )
            gs = jnp.full((1,), 0.125, dtype=jnp.float32)
            x_np = rng.normal(0.0, 0.4, (tm, k1)).astype(np.float32)
            x_np[0, :] = 0.0
            x_3d = jnp.asarray(x_np.reshape(tm, k1 // 128, 128), jnp.bfloat16)

            def _run_chain(flq_ex_ov: str | None) -> np.ndarray:
                cfgs1 = GmmConfigs(
                    dims=Dimensions(
                        size_m=65536,
                        size_k=k1,
                        size_n=n1,
                        size_group=1,
                        size_lhs_group=1,
                        size_lhs_sublane=8,
                    ),
                    tiles=TileSizes(tile_m=tm, tile_k=k1, tile_n=tn1),
                    lhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float8_e4m3fn.dtype,
                        quant_block_size=k1,
                        dtype=jnp.bfloat16,
                    ),
                    rhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float4_e2m1fn.dtype,
                        quant_block_size=512,
                        dtype=jnp.float4_e2m1fn,
                        has_bias=False,
                        has_scale=True,
                        packing=8,
                        num_quant_blocks=k1 // 512,
                    ),
                    out_dtype=jnp.bfloat16,
                    acc_dtype=jnp.float32,
                    zero_init=False,
                    fuse_act="silu",
                )
                cfgs2 = GmmConfigs(
                    dims=Dimensions(
                        size_m=65536,
                        size_k=k2,
                        size_n=n2,
                        size_group=1,
                        size_lhs_group=1,
                        size_lhs_sublane=8,
                    ),
                    tiles=TileSizes(tile_m=tm, tile_k=k2, tile_n=n2),
                    lhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float8_e4m3fn.dtype,
                        quant_block_size=k2,
                        dtype=jnp.bfloat16,
                    ),
                    rhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float4_e2m1fn.dtype,
                        quant_block_size=512,
                        dtype=jnp.float4_e2m1fn,
                        has_bias=False,
                        has_scale=True,
                        packing=8,
                        num_quant_blocks=k2 // 512,
                    ),
                    out_dtype=jnp.bfloat16,
                    acc_dtype=jnp.float32,
                    zero_init=False,
                    fuse_act=None,
                )

                def _ker(
                    x_r, w1_r, s1_r, w2_r, s2_r, gs_r,
                    out_r, g1_r, p1_r, sc_r, acc1_r, acc2_r, mg_r, mo_r,
                ):
                    mg_r[0] = jnp.int32(0)
                    mo_r[0] = jnp.int32(0)
                    mo_r[1] = jnp.int32(tm)
                    meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                    for nid in range(2):
                        inner_kernel(
                            None,
                            WeightsRef(
                                weight=w1_r.at[nid], scale=s1_r.at[nid], bias=None
                            ),
                            g1_r.at[:, pl.ds(nid * (tn1 // 2), tn1 // 2)],
                            p1_r,
                            acc1_r,
                            meta,
                            cfgs=cfgs1,
                            gs_gate_ref=gs_r,
                            gs_up_ref=gs_r,
                            scatter_mode=True,
                            _k_id=0,
                            _num_k=1,
                            _gm_id=0,
                            _n_id=nid,
                            _num_n=2,
                            fused_g2_amax_slot=1,
                            prequant_lhs_fp8_ref=p1_r.at[:, pl.ds(0, k1)],
                            prequant_lhs_scale_ref=sc_r,
                            skip_row_mask=True,
                            lhs_3d_vmem_ref=x_r,
                            vectorized_dequant=True,
                        )
                    inner_kernel(
                        None,
                        WeightsRef(weight=w2_r, scale=s2_r, bias=None),
                        out_r,
                        p1_r,
                        acc2_r,
                        meta,
                        cfgs=cfgs2,
                        gs_gate_ref=gs_r,
                        scatter_mode=True,
                        _k_id=0,
                        _num_k=1,
                        _gm_id=0,
                        _n_id=0,
                        _num_n=1,
                        fused_g2_amax_slot=1,
                        prequant_lhs_fp8_ref=p1_r.at[:, pl.ds(0, k2)],
                        prequant_lhs_scale_ref=sc_r,
                        skip_row_mask=True,
                        lhs_2d_vmem_ref=g1_r,
                        vectorized_dequant=True,
                    )

                env_m = _base_exact_env()
                if flq_ex_ov is not None:
                    env_m["SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4"] = flq_ex_ov
                with patch.dict(os.environ, env_m, clear=False):
                    if flq_ex_ov is None:
                        os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4", None)
                    os.environ.pop("SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW", None)
                    jax.clear_caches()
                    return np.asarray(
                        pl.pallas_call(
                            _ker,
                            out_shape=jax.ShapeDtypeStruct((tm, n2), jnp.bfloat16),
                            in_specs=[
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.VMEM),
                                pl.BlockSpec(memory_space=pltpu.SMEM),
                            ],
                            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                            scratch_shapes=[
                                pltpu.VMEM((tm, k2), jnp.bfloat16),
                                pltpu.VMEM((tm, k1), jnp.float8_e4m3fn),
                                pltpu.VMEM((2, tm, 128), jnp.float32),
                                pltpu.VMEM((tm, tn1), jnp.float32),
                                pltpu.VMEM((tm, n2), jnp.float32),
                                pltpu.SMEM((1,), jnp.int32),
                                pltpu.SMEM((2,), jnp.int32),
                            ],
                            interpret=interp,
                        )(x_3d, w1_u32, w1s, w2_u32, w2s, gs).astype(jnp.float32)
                    )

            out_13 = _run_chain(None)
            out_6 = _run_chain("6")
            out_0 = _run_chain("0")
            self.assertTrue(np.isfinite(out_13).all())
            np.testing.assert_array_equal(out_13, out_6)
            np.testing.assert_array_equal(out_13, out_0)

    def test_tpu7x_aot_flq13_scoping_and_isolation(self) -> None:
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
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh = Mesh(np.array(topo.devices).reshape(8), ("model",))
            ep, hid, e_loc, inter = 8, 8192, 32, 4096
            e_tot = ep * e_loc
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            sh_t = NamedSharding(mesh, P("model", None))
            in_sp = (
                P("model", None), P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )

            def _compile(t_loc: int, env_ov: dict[str, str]) -> tuple[str, int, int]:
                t_tot = ep * t_loc
                p_specs = [
                    sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                    sd((t_tot, hid), jnp.float32, sharding=sh_t),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.float32, sharding=sh_r),
                    sd((hid,), jnp.bfloat16, sharding=sh_r),
                    sd((hid, e_tot), jnp.float32, sharding=sh_r),
                    sd((e_tot,), jnp.float32, sharding=sh_r),
                    sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((inter,), jnp.float32, sharding=sh_r),
                    sd((inter,), jnp.bfloat16, sharding=sh_r),
                    sd((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((e_tot, 8, inter * 2), jnp.bfloat16, sharding=sh_m),
                    sd((e_tot, 8, inter), jnp.bfloat16, sharding=sh_m),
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
                    "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8",
                    "SGLANG_TPU_MUSE_KERNEL_SCOPED_EXACT_FP4",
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

            base_env = _base_exact_env()
            # t_loc=512 (M=32768 < 65536): keeps -flqr6.
            hlo_512, _, _ = _compile(512, base_env)
            self.assertIn("-flqr6", hlo_512)
            self.assertNotIn("-flqr13", hlo_512)

            # t_loc=1024, 2048 (M>=65536) with DIRECT_SILU=1: auto-enables -flqr13.
            for t_loc in (1024, 2048):
                hlo_13, imem_13, temp_13 = _compile(t_loc, base_env)
                hlo_6, _, _ = _compile(
                    t_loc, {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "6"}
                )
                hlo_0, _, temp_0 = _compile(
                    t_loc, {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"}
                )
                self.assertIn("-flqr13", hlo_13, f"Expected -flqr13 at t_loc={t_loc}")
                self.assertIn("-flqr6", hlo_6, f"Expected -flqr6 at t_loc={t_loc}")
                self.assertIn("-flqr0", hlo_0, f"Expected -flqr0 at t_loc={t_loc}")
                self.assertLessEqual(temp_13, temp_0)
                self.assertLess(imem_13, 30_000_000)

            # DIRECT_SILU=0 without SE_FP4 stays safely at -flqr6 (even at t_loc=1024).
            hlo_no_ds, _, _ = _compile(
                1024,
                {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "0",
                    "SGLANG_TPU_MUSE_KERNEL_SCOPED_EXACT_FP4": "0",
                },
            )
            self.assertIn("-flqr6", hlo_no_ds)
            self.assertNotIn("-flqr13", hlo_no_ds)

            # When SE_FP4=5 is present (w82 #316+), DIRECT_SILU=0 still enables -flqr13.
            from sglang_tpu.envs import envs as _t_envs

            if getattr(_t_envs, "SGLANG_TPU_MUSE_KERNEL_SCOPED_EXACT_FP4", None) is not None:
                hlo_se5_no_ds, _, _ = _compile(
                    1024,
                    {**base_env, "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "0"},
                )
                self.assertIn("-flqr13", hlo_se5_no_ds)

            # Static-FP8-LHS & default runtime isolation: +0 B IMEM and +0 B temp.
            slh_env = {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0"}
            hlo_slh, imem_slh, temp_slh = _compile(1024, slh_env)
            hlo_slh_off, imem_slh_off, temp_slh_off = _compile(
                1024, {**slh_env, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"}
            )
            self.assertNotIn("-flqr", hlo_slh)
            self.assertNotIn("-flqr", hlo_slh_off)
            self.assertEqual(imem_slh, imem_slh_off)
            self.assertEqual(temp_slh, temp_slh_off)

            def_rt = {"SGLANG_TPU_MUSE_KERNEL_ENABLED": "1"}
            hlo_def, imem_def, temp_def = _compile(1024, def_rt)
            hlo_def_off, imem_def_off, temp_def_off = _compile(
                1024, {**def_rt, "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_EXACT_FP4": "0"}
            )
            self.assertNotIn("-flqr", hlo_def)
            self.assertNotIn("-flqr", hlo_def_off)
            self.assertEqual(imem_def, imem_def_off)
            self.assertEqual(temp_def, temp_def_off)


if __name__ == "__main__":
    unittest.main()
