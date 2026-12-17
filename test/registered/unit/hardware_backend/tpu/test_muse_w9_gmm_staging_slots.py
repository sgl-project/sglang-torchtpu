# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS (0-ULP)."""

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


def _base_prefill_env() -> dict[str, str]:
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
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "4",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,4096,2,2",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "4",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "1",
    }


class TestMuseW9GmmStagingSlots(unittest.TestCase):
    def test_tpu7x_aot_stg6(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        self.assertEqual(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS.get(), 0)
        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct

        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")

            ep, e_loc, t_loc, hid, inter = 8, 32, 3072, 8192, 4096
            e_tot, t_tot = ep * e_loc, ep * t_loc
            sh_r, sh_m, sh_t = (
                NamedSharding(mesh, P()),
                NamedSharding(mesh, P("model")),
                NamedSharding(mesh, P("model", None)),
            )
            p_specs = [
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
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
            in_sp = (
                P("model", None), P("model", None),
                P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"),
                P(), P("model"), P(), P(), P(), P(), P(), P(),
            )
            jax.clear_caches()
            env_m = {**_base_prefill_env(), "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "6"}
            with patch.dict(os.environ, env_m):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                                *a,
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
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
                                stream_bf16=True,
                                in_shard_map=True,
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                            check_vma=False,
                        )
                    )
                    .lower(*p_specs)
                    .compile()
                    .as_text()
                )
            self.assertIn("-stg6", hlo)
            del hlo
            gc.collect()

    def test_stg_vmem_safe_predicate_default_and_guard(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")
            ep, e_loc, t_loc, hid, inter = 8, 32, 3072, 8192, 4096
            e_tot, t_tot = ep * e_loc, ep * t_loc
            sh_r, sh_m, sh_t = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
            p_specs = [
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t), sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid, e_tot), jnp.float32, sharding=sh_r), sd((e_tot,), jnp.float32, sharding=sh_r),
                sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r), sd((inter,), jnp.float32, sharding=sh_r), sd((inter,), jnp.bfloat16, sharding=sh_r),
                sd((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m), sd((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_tot, 8, inter * 2), jnp.bfloat16, sharding=sh_m), sd((e_tot, 8, inter), jnp.bfloat16, sharding=sh_m),
                sd((inter,), jnp.bfloat16, sharding=sh_r), sd((ep,), jnp.int32, sharding=sh_m),
                sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
            ]
            in_sp = (
                P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"), P(), P("model"), P(), P(), P(), P(), P(), P(),
            )
            jax.clear_caches()
            with patch.dict(os.environ, {**_base_prefill_env(), "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0"}):
                hlo_auto = (
                    jax.jit(jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a, mesh=mesh, router_mode="bf16_hilo_pre", b2_layout="nstream",
                            b2_two_half=True, b2_deq0_first=True, b2_deq0_new_buffer=True,
                            hoist_routing=True, d_layout="4slab", d_tok_tile=64, d_fp8_unpool=True,
                            next_in_gather_static_fp8=True, causal_chunk_stream=True, stream_bf16=True, in_shard_map=True,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P("model", None),) * 4, check_vma=False,
                    )).lower(*p_specs).compile().as_text()
                )
            self.assertIn("-stg8", hlo_auto)
            del hlo_auto
            gc.collect()

            jax.clear_caches()
            with patch.dict(
                os.environ,
                {
                    **_base_prefill_env(),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
                },
            ):
                hlo_guard = (
                    jax.jit(jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a, mesh=mesh, router_mode="bf16_hilo_pre", b2_layout="nstream",
                            b2_two_half=True, b2_deq0_first=True, b2_deq0_new_buffer=True,
                            hoist_routing=True, d_layout="4slab", d_tok_tile=64, d_fp8_unpool=True,
                            next_in_gather_static_fp8=True, causal_chunk_stream=True, stream_bf16=True, in_shard_map=True,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P("model", None),) * 4, check_vma=False,
                    )).lower(*p_specs).compile().as_text()
                )
            self.assertNotIn("-stg8", hlo_guard)
            self.assertNotIn("-stg6", hlo_guard)
            del hlo_guard
            gc.collect()

    def test_stg8_vmem_safe_guards_and_symtable(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins))
        for rel in (
            "sglang_tpu/moe/pallas/fused_rs_muse/gmm_fused_rs_nodedup.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_gmm_staging_slots.py",
        ):
            src = (repo / rel).read_text(encoding="utf-8")
            ast.parse(src)
            compile(src, rel, "exec")
            top = symtable.symtable(src, rel, "exec")
            mod_syms = {
                s.get_name()
                for s in top.get_symbols()
                if s.is_assigned() or s.is_imported() or s.is_global()
            } | {"__file__", "__name__", "__package__", "__doc__", "__spec__", "__loader__", "__cached__"}

            def _walk(tbl: symtable.SymbolTable) -> None:
                for sym in tbl.get_symbols():
                    if (
                        sym.is_global()
                        and not sym.is_assigned()
                        and not sym.is_imported()
                        and sym.get_name() not in mod_syms
                        and sym.get_name() not in builtins_set
                    ):
                        self.fail(f"Unbound global in {rel}::{tbl.get_name()}: {sym.get_name()}")
                for ch in tbl.get_children():
                    _walk(ch)

            _walk(top)

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")
            ep, e_loc, t_loc, hid, inter = 8, 32, 384, 8192, 4096
            e_tot, t_tot = ep * e_loc, ep * t_loc
            sh_r, sh_m, sh_t = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
            p_specs = [
                sd((t_tot, hid), jnp.bfloat16, sharding=sh_t), sd((t_tot, hid), jnp.bfloat16, sharding=sh_t),
                sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid, e_tot), jnp.float32, sharding=sh_r), sd((e_tot,), jnp.float32, sharding=sh_r),
                sd((hid, inter), jnp.float8_e4m3fn, sharding=sh_r), sd((inter,), jnp.float32, sharding=sh_r), sd((inter,), jnp.bfloat16, sharding=sh_r),
                sd((e_tot, inter, inter * 2), jnp.float4_e2m1fn, sharding=sh_m), sd((e_tot, inter, inter), jnp.float4_e2m1fn, sharding=sh_m),
                sd((e_tot, 8, inter * 2), jnp.bfloat16, sharding=sh_m), sd((e_tot, 8, inter), jnp.bfloat16, sharding=sh_m),
                sd((inter,), jnp.bfloat16, sharding=sh_r), sd((ep,), jnp.int32, sharding=sh_m),
                sd((inter, hid), jnp.float8_e4m3fn, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
                sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.float32, sharding=sh_r), sd((hid,), jnp.bfloat16, sharding=sh_r),
            ]
            in_sp = (
                P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P(),
                P("model"), P("model"), P("model"), P("model"), P(), P("model"), P(), P(), P(), P(), P(), P(),
            )
            jax.clear_caches()
            with patch.dict(
                os.environ,
                {
                    **_base_prefill_env(),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,2048,4096,4096,2,3",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
                },
            ):
                hlo_w2c = (
                    jax.jit(jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a, mesh=mesh, router_mode="bf16_hilo_pre", b2_layout="nstream",
                            b2_two_half=True, b2_deq0_first=True, b2_deq0_new_buffer=True,
                            hoist_routing=True, d_layout="4slab", d_tok_tile=64, d_fp8_unpool=True,
                            next_in_gather_static_fp8=True, causal_chunk_stream=True, stream_bf16=True, in_shard_map=True,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P("model", None),) * 4, check_vma=False,
                    )).lower(*p_specs).compile().as_text()
                )
            self.assertIn("-stg6", hlo_w2c)
            self.assertNotIn("-stg8", hlo_w2c)
            del hlo_w2c
            gc.collect()

            jax.clear_caches()
            with patch.dict(
                os.environ,
                {
                    **_base_prefill_env(),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "1",
                    "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
                },
            ):
                hlo_cm = (
                    jax.jit(jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a, mesh=mesh, router_mode="bf16_hilo_pre", b2_layout="nstream",
                            b2_two_half=True, b2_deq0_first=True, b2_deq0_new_buffer=True,
                            hoist_routing=True, d_layout="4slab", d_tok_tile=64, d_fp8_unpool=True,
                            next_in_gather_static_fp8=True, causal_chunk_stream=True, stream_bf16=True, in_shard_map=True,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P("model", None),) * 4, check_vma=False,
                    )).lower(*p_specs).compile().as_text()
                )
            self.assertNotIn("-stg8", hlo_cm)
            self.assertNotIn("-stg6", hlo_cm)
            del hlo_cm
            gc.collect()

    def test_tpu7x_aot_fp8_kblock2_falls_back_to_stg6(self) -> None:
        from sglang_tpu.moe.pallas.fused_rs_muse.gmm_fused_rs_nodedup import (
            fused_rs_smem_rows,
            gmm_v2_fused_rs,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        sd = jax.ShapeDtypeStruct
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            try:
                topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
                mesh = Mesh(np.array(topo.devices), ("model",))
            except Exception as exc:
                self.skipTest(f"tpu7x=2x2x1 topology unavailable: {exc}")
            ep, e_loc, m_tok, hid, inter = 8, 32, 16_384, 4096, 4096
            e_tot = ep * e_loc
            num_tok = m_tok // ep
            smem_rows = fused_rs_smem_rows(m_tok, ep, False)
            n_sl = e_loc + (smem_rows + 255) // 256
            sh_r = NamedSharding(mesh, P())
            sh_m = NamedSharding(mesh, P("model"))
            g_specs = [
                sd((num_tok, hid // 128, 128), jnp.bfloat16, sharding=sh_r),
                sd((e_tot, hid, inter * 2), jnp.float8_e4m3fn, sharding=sh_m),
                sd((e_tot, 2, inter * 2), jnp.bfloat16, sharding=sh_m),
                sd((e_tot, inter, hid), jnp.float8_e4m3fn, sharding=sh_m),
                sd((e_tot, 2, hid), jnp.bfloat16, sharding=sh_m),
                sd((e_tot,), jnp.int32, sharding=sh_r),
                sd((m_tok,), jnp.int32, sharding=sh_r),
                sd((4 + 2 * n_sl,), jnp.int32, sharding=sh_r),
                sd((ep,), jnp.int32, sharding=sh_m),
                sd((1,), jnp.int32, sharding=sh_r),
                sd((hid,), jnp.bfloat16, sharding=sh_r),
            ]
            in_sp = (
                P(),
                P("model"),
                P("model"),
                P("model"),
                P("model"),
                P(),
                P(),
                P(),
                P("model"),
                P(),
                P(),
            )
            base_fp8_env = {
                "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_STAGING_SLOTS": "0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_FP8_GMM_TILES": "",
                "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "4",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "0.0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "0.0",
                "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STREAM_BF16": "0",
            }
            real_pc = pl.pallas_call
            for qbs in ("0", "-1"):
                with self.subTest(fp8_lhs_qbs=qbs):
                    jax.clear_caches()
                    seen_stg_slots: list[int] = []

                    def _spy_stg(*args, **kwargs):
                        gs_sp = kwargs.get("grid_spec")
                        ss = getattr(gs_sp, "scratch_shapes", None) or kwargs.get("scratch_shapes")
                        if ss is not None and len(ss) > 6 and hasattr(ss[6], "shape"):
                            seen_stg_slots.append(int(ss[6].shape[0]))
                        return real_pc(*args, **kwargs)

                    with (
                        patch.dict(
                            os.environ,
                            {**base_fp8_env, "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": qbs},
                        ),
                        patch.object(pl, "pallas_call", _spy_stg),
                    ):
                        hlo = (
                            jax.jit(
                                jax.shard_map(
                                    lambda h, w1, w1s, w2, w2s, gs_v, li, g_st, go, mn, pnw_v: (
                                        gmm_v2_fused_rs(
                                            h,
                                            w1,
                                            w2,
                                            gs_v,
                                            li,
                                            li,
                                            w1_scale=w1s,
                                            w2_scale=w2s,
                                            act_fn="silu",
                                            group_offset=go,
                                            group_start=g_st,
                                            output_size=num_tok,
                                            topk_indices=jnp.zeros((1,), jnp.int32),
                                            ep_size=ep,
                                            ep_axis_name="model",
                                            max_num_gm=mn[0],
                                            caller_tile_m=None,
                                            top_k=8,
                                            post_expert_norm_weight=pnw_v,
                                            block_scatter=True,
                                        )
                                    ),
                                    mesh=mesh,
                                    in_specs=in_sp,
                                    out_specs=P("model", None, None),
                                    check_vma=False,
                                )
                            )
                            .lower(*g_specs)
                            .compile()
                            .as_text()
                        )
                    self.assertEqual(seen_stg_slots, [6])
                    self.assertIn("-stg6", hlo)
                    self.assertNotIn("-stg8", hlo)
                    del hlo
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
