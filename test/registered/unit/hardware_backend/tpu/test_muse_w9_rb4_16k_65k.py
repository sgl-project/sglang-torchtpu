# SPDX-License-Identifier: Apache-2.0
"""Unit tests for scoped PREFILL_ROW_BUCKETS=4 on 16K..65K exact-LHS FP4 prefill."""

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


def _put(a: np.ndarray, dt: jnp.dtype, mesh: Mesh, ps: P = P()) -> jax.Array:
    return jax.make_array_from_callback(
        a.shape, NamedSharding(mesh, ps), lambda idx: jnp.asarray(a[idx], dt)
    )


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
        "SGLANG_TPU_MUSE_KERNEL_GMM_EXPERT_OUTER_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_K256_PREFILL_TILES": "0",
    }


class TestMuseW9Rb4_16k65k(unittest.TestCase):
    def test_ast_compile_recursive_symtable_and_scoping_guards(self) -> None:
        from sglang_tpu.envs import envs
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
            _resolve_prefill_row_buckets_mode,
        )

        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins)) | {"__class__"}
        for rel in (
            "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
            "sglang_tpu/muse_prefill_kernels/integration.py",
            "sglang_tpu/envs.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_prefill_gmm_opt.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w7_prefill_moe.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_rb4_16k_65k.py",
        ):
            src = (repo / rel).read_text(encoding="utf-8")
            ast.parse(src)
            compile(src, rel, "exec")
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

        base_kw = dict(
            block_scatter=True,
            k256_tiles=False,
            lhs_quant_dtype=jnp.float8_e4m3fn,
            rhs_quant_dtype=jnp.float4_e2m1fn,
            rhs_quant_block_size=512,
            static_fp8_lhs=False,
            static_fp8_rs_scale=0.0,
            has_fp4_lhs=False,
            fp8_direct_write=False,
            out_dtype=jnp.bfloat16,
            gmm1_out_dtype=jnp.bfloat16,
            act_fn="silu",
            has_bias=False,
        )

        with patch.dict(os.environ, _base_exact_env(), clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS", None)
            self.assertEqual(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.get(), 0)
            for sz_m, tm in ((16384, 128), (32768, 128), (32768, 256), (65536, 256)):
                self.assertEqual(
                    _resolve_prefill_row_buckets_mode(size_m=sz_m, tile_m=tm, **base_kw),
                    4,
                )
            for sz_m, tm in ((4096, 32), (8192, 64), (131072, 256), (262144, 256)):
                self.assertEqual(
                    _resolve_prefill_row_buckets_mode(size_m=sz_m, tile_m=tm, **base_kw),
                    0,
                )
            # Negative guards: static FP8 LHS / RS / k256 / W4A16 / non-silu / bias stay 0.
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(
                    size_m=32768, tile_m=256, **{**base_kw, "static_fp8_lhs": True}
                ),
                0,
            )
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(
                    size_m=32768, tile_m=256, **{**base_kw, "static_fp8_rs_scale": 4.0}
                ),
                0,
            )
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(
                    size_m=32768, tile_m=256, **{**base_kw, "k256_tiles": True}
                ),
                0,
            )
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(
                    size_m=32768, tile_m=256, **{**base_kw, "lhs_quant_dtype": None}
                ),
                0,
            )
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(
                    size_m=32768, tile_m=256, **{**base_kw, "has_bias": True}
                ),
                0,
            )

        with patch.dict(
            os.environ,
            {**_base_exact_env(), "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"},
        ):
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(size_m=16384, tile_m=128, **base_kw),
                0,
            )
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(size_m=65536, tile_m=256, **base_kw),
                0,
            )

        with patch.dict(
            os.environ,
            {**_base_exact_env(), "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "2"},
        ):
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(size_m=131072, tile_m=128, **base_kw),
                2,
            )

        # Default-runtime isolation: FLQ=0 or FP4_LHS_QBS<4096 must NOT auto-enable rb4.
        for bad_ov in (
            {"SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "0"},
            {"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0"},
            {"SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "512"},
            {
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "0",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0",
            },
        ):
            with patch.dict(os.environ, {**_base_exact_env(), **bad_ov}, clear=False):
                os.environ.pop("SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS", None)
                for sz_m, tm in ((16384, 128), (32768, 256), (65536, 256)):
                    self.assertEqual(
                        _resolve_prefill_row_buckets_mode(size_m=sz_m, tile_m=tm, **base_kw),
                        0,
                        f"Expected 0 for {bad_ov} at M={sz_m}, tm={tm}",
                    )

        # Explicit PREFILL_ROW_BUCKETS override still applies even when FLQ=0 / FP4_LHS_QBS=0.
        with patch.dict(
            os.environ,
            {
                **_base_exact_env(),
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "0",
                "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            },
            clear=False,
        ):
            self.assertEqual(
                _resolve_prefill_row_buckets_mode(size_m=32768, tile_m=256, **base_kw),
                4,
            )

        # integration.py must distinguish unset PREFILL_ROW_BUCKETS vs explicit "0" ("_rb0")
        # at both custom-op registration sites.
        integ_src = (repo / "sglang_tpu/muse_prefill_kernels/integration.py").read_text(
            encoding="utf-8"
        )
        self.assertEqual(integ_src.count('"_rb0"'), 2)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS", None)
            self.assertFalse(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.is_set())
            self.assertEqual(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.get(), 0)
        with patch.dict(
            os.environ, {"SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"}, clear=False
        ):
            self.assertTrue(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.is_set())
            self.assertEqual(envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS.get(), 0)

    def test_tpu7x_aot_rb4_16k_to_65k_and_negative_128k(self) -> None:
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
            e_tot = ep * e_loc
            sh_r, sh_m, sh_t = (
                NamedSharding(mesh, P()),
                NamedSharding(mesh, P("model")),
                NamedSharding(mesh, P("model", None)),
            )
            in_sp = (
                P("model", None),
                P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )

            def _compile_hlo(
                t_loc: int,
                env_ov: dict[str, str],
                *,
                ep_val: int = ep,
                mesh_obj: Mesh = mesh,
            ) -> tuple[str, int]:
                e_tot_val = ep_val * e_loc
                sh_r_l, sh_m_l, sh_t_l = (
                    NamedSharding(mesh_obj, P()),
                    NamedSharding(mesh_obj, P("model")),
                    NamedSharding(mesh_obj, P("model", None)),
                )
                t_tot = ep_val * t_loc
                p_specs = [
                    sd((t_tot, hid), jnp.bfloat16, sharding=sh_t_l),
                    sd((t_tot, hid), jnp.float32, sharding=sh_t_l),
                    sd((hid,), jnp.float32, sharding=sh_r_l),
                    sd((hid,), jnp.float32, sharding=sh_r_l),
                    sd((hid,), jnp.bfloat16, sharding=sh_r_l),
                    sd((hid, e_tot_val), jnp.float32, sharding=sh_r_l),
                    sd((e_tot_val,), jnp.float32, sharding=sh_r_l),
                    sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r_l),
                    sd((inter,), jnp.float32, sharding=sh_r_l),
                    sd((inter,), jnp.bfloat16, sharding=sh_r_l),
                    sd((e_tot_val, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m_l),
                    sd((e_tot_val, inter, inter), jnp.float4_e2m1fn, sharding=sh_m_l),
                    sd((e_tot_val, 8, inter * 2), jnp.bfloat16, sharding=sh_m_l),
                    sd((e_tot_val, 8, inter), jnp.bfloat16, sharding=sh_m_l),
                    sd((inter,), jnp.bfloat16, sharding=sh_r_l),
                    sd((ep_val,), jnp.int32, sharding=sh_m_l),
                    sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r_l),
                    sd((hid,), jnp.float32, sharding=sh_r_l),
                    sd((hid,), jnp.bfloat16, sharding=sh_r_l),
                    sd((hid,), jnp.float32, sharding=sh_r_l),
                    sd((hid,), jnp.float32, sharding=sh_r_l),
                    sd((hid,), jnp.bfloat16, sharding=sh_r_l),
                ]
                jax.clear_caches()
                cleared_keys = (
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT",
                    "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS",
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES",
                )
                with patch.dict(os.environ, env_ov, clear=False):
                    for ck in cleared_keys:
                        if ck not in env_ov:
                            os.environ.pop(ck, None)
                    comp = (
                        jax.jit(
                            jax.shard_map(
                                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                    *a,
                                    mesh=mesh_obj,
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
                                mesh=mesh_obj,
                                in_specs=in_sp,
                                out_specs=(P("model", None),) * 4,
                                check_vma=False,
                            )
                        )
                        .lower(*p_specs)
                        .compile()
                    )
                    hlo = comp.as_text()
                    imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    del comp
                    gc.collect()
                    return hlo, imem

            base_env = _base_exact_env()
            for t_loc in (256, 512, 1024):
                hlo, _ = _compile_hlo(t_loc, base_env)
                self.assertIn("-rb4", hlo, f"Expected -rb4 at t_loc={t_loc}")

            hlo_128k, _ = _compile_hlo(2048, base_env)
            self.assertNotIn("-rb4", hlo_128k)
            self.assertNotIn("-rb", hlo_128k)

            hlo_off, _ = _compile_hlo(
                256, {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"}
            )
            self.assertNotIn("-rb", hlo_off)

            # Default-runtime isolation (FLQ=0 / FP4_LHS_QBS=0 / PREFILL_GMM_TILES unset):
            # must stay no-rb with +0 B IMEM impact across 16K..65K.
            def_rt = {"SGLANG_TPU_MUSE_KERNEL_ENABLED": "1"}
            for t_loc in (256, 512, 1024):
                hlo_def, imem_def = _compile_hlo(t_loc, def_rt)
                hlo_def_off, imem_def_off = _compile_hlo(
                    t_loc, {**def_rt, "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"}
                )
                self.assertNotIn("-rb", hlo_def)
                self.assertNotIn("-rb", hlo_def_off)
                self.assertEqual(imem_def, imem_def_off)

            # EP=16 (tpu7x=2x2x2) AOT verification at t_loc=128 (size_m=16384):
            if len(devs) >= 16:
                try:
                    topo16 = topologies.get_topology_desc(
                        platform="tpu", topology_name="tpu7x=2x2x2"
                    )
                    mesh16 = Mesh(np.array(topo16.devices), ("model",))
                except Exception as exc:
                    self.skipTest(f"tpu7x=2x2x2 topology unavailable: {exc}")
                hlo16_on, _ = _compile_hlo(128, base_env, ep_val=16, mesh_obj=mesh16)
                self.assertIn("-rb4", hlo16_on)
                hlo16_off, _ = _compile_hlo(
                    128,
                    {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"},
                    ep_val=16,
                    mesh_obj=mesh16,
                )
                self.assertNotIn("-rb", hlo16_off)
                hlo16_def, imem16_def = _compile_hlo(128, def_rt, ep_val=16, mesh_obj=mesh16)
                hlo16_def_off, imem16_def_off = _compile_hlo(
                    128,
                    {**def_rt, "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "0"},
                    ep_val=16,
                    mesh_obj=mesh16,
                )
                self.assertNotIn("-rb", hlo16_def)
                self.assertNotIn("-rb", hlo16_def_off)
                self.assertEqual(imem16_def, imem16_def_off)

    def test_interpret_0ulp_parity_rb4_buckets(self) -> None:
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
        k_dim, n_half, tn = 4096, 256, 512
        rng = np.random.default_rng(20261219)
        w1_u32 = jnp.asarray(
            rng.integers(0, 2**31 - 1, size=(k_dim // 8, tn), dtype=np.uint32)
        )
        s1_bf16 = jnp.asarray(
            np.exp(rng.normal(-2.2, 0.2, size=(k_dim // 512, tn))).astype(np.float32),
            jnp.bfloat16,
        )
        gs = jnp.full((1,), 0.125, dtype=jnp.float32)

        env = {
            **_base_exact_env(),
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        }
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            patch.dict(os.environ, env),
            jax.default_device(devs[0]),
        ):
            def _run(
                x_3d: jax.Array, size_m: int, max_tm: int, bkt_tm: int, valid_rows: int
            ) -> np.ndarray:
                cfgs = GmmConfigs(
                    dims=Dimensions(
                        size_m=size_m,
                        size_k=k_dim,
                        size_n=tn,
                        size_group=1,
                        size_lhs_group=1,
                        size_lhs_sublane=8,
                    ),
                    tiles=TileSizes(tile_m=bkt_tm, tile_k=k_dim, tile_n=tn),
                    lhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float8_e4m3fn.dtype,
                        quant_block_size=k_dim,
                        dtype=jnp.bfloat16,
                    ),
                    rhs_cfgs=InputConfigs(
                        quant_dtype=jnp.float4_e2m1fn.dtype,
                        quant_block_size=512,
                        dtype=jnp.float4_e2m1fn,
                        has_bias=False,
                        has_scale=True,
                        packing=8,
                        num_quant_blocks=k_dim // 512,
                    ),
                    out_dtype=jnp.bfloat16,
                    acc_dtype=jnp.float32,
                    zero_init=False,
                    fuse_act="silu",
                )

                def _ker(x_r, w_r, s_r, gs_r, out_r, p1_r, sc_r, acc_r, mg_r, mo_r):
                    mg_r[0] = jnp.int32(0)
                    mo_r[0] = jnp.int32(0)
                    mo_r[1] = jnp.int32(valid_rows)
                    meta = MetadataRef(gm_id_to_group_id=mg_r, gm_id_to_m_offset=mo_r)
                    inner_kernel(
                        None,
                        WeightsRef(weight=w_r, scale=s_r, bias=None),
                        out_r.at[pl.ds(0, bkt_tm), :],
                        p1_r,
                        acc_r,
                        meta,
                        cfgs=cfgs,
                        gs_gate_ref=gs_r,
                        gs_up_ref=gs_r,
                        scatter_mode=True,
                        _k_id=0,
                        _num_k=1,
                        _gm_id=0,
                        _n_id=0,
                        _num_n=1,
                        prequant_lhs_fp8_ref=p1_r,
                        prequant_lhs_scale_ref=sc_r,
                        skip_row_mask=True,
                        lhs_3d_vmem_ref=x_r.at[pl.ds(0, bkt_tm), :, :],
                        vectorized_dequant=True,
                    )

                jax.clear_caches()
                out = np.asarray(
                    pl.pallas_call(
                        _ker,
                        out_shape=jax.ShapeDtypeStruct((max_tm, n_half), jnp.bfloat16),
                        in_specs=[
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.VMEM),
                            pl.BlockSpec(memory_space=pltpu.SMEM),
                        ],
                        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                        scratch_shapes=[
                            pltpu.VMEM((bkt_tm, k_dim), jnp.float8_e4m3fn),
                            pltpu.VMEM((2, bkt_tm, 128), jnp.float32),
                            pltpu.VMEM((bkt_tm, tn), jnp.float32),
                            pltpu.SMEM((1,), jnp.int32),
                            pltpu.SMEM((2,), jnp.int32),
                        ],
                        interpret=interp,
                    )(x_3d, w1_u32, s1_bf16, gs).astype(jnp.float32)
                )
                return out[:valid_rows]

            for size_m, max_tm, bkt_tm, valid_rows in (
                (16384, 128, 64, 53),
                (16384, 128, 80, 71),
                (32768, 128, 32, 25),
                (32768, 128, 64, 49),
                (65536, 256, 128, 97),
            ):
                x_np = rng.normal(0, 0.5, (max_tm, k_dim // 128, 128)).astype(np.float32)
                x_3d = _put(x_np, jnp.bfloat16, Mesh(np.array(devs[:1]), ("model",)))
                out_bkt = _run(x_3d, size_m, max_tm, bkt_tm, valid_rows)
                out_full = _run(x_3d, size_m, max_tm, max_tm, valid_rows)
                self.assertTrue(np.isfinite(out_bkt).all())
                np.testing.assert_array_equal(out_bkt, out_full)


if __name__ == "__main__":
    unittest.main()
