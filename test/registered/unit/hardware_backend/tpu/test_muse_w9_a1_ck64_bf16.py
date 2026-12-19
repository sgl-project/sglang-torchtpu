# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-a1 tests for A1 TP=8 bf16 Q ck64 direct scheduling (c_k=320/448/576/960)."""

from __future__ import annotations

import ast
import builtins as _builtins
import gc
import pathlib
import symtable
import unittest
from unittest import mock

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
import numpy as np


class TestMuseW9A1Ck64Bf16(unittest.TestCase):
    def test_ast_and_symtable_hygiene(self) -> None:
        repo = pathlib.Path(__file__).resolve().parents[5]
        builtins_set = set(dir(_builtins))
        for rel in (
            "sglang_tpu/muse_prefill_kernels/attn_kernels/kernel_a1.py",
            "test/registered/unit/hardware_backend/tpu/test_muse_w9_a1_ck64_bf16.py",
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

    def test_a1_ck64_bf16_tpu7x_aot_and_tp16_isolation(self) -> None:
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        k_dim, h_q, h_kv = 8192, 16, 2
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64

        expected_tp8 = (
            (320, "pallas_a1_ulysses_qkvg_async_a2a_c320_q1024_kv256_tb320_ns8_snq512_sng512_co_gco_wg1_wq1"),
            (448, "pallas_a1_ulysses_qkvg_async_a2a_c448_q1024_kv256_tb448_ns8_snq512_sng512_co_gco_wg1_wq1"),
            (576, "pallas_a1_ulysses_qkvg_async_a2a_c576_q1024_kv256_tb576_ns4_snq512_sng512_co_gco_wg1_wq1"),
            (960, "pallas_a1_ulysses_qkvg_async_a2a_c960_q1024_kv256_tb960_ns4_snq512_sng512_co_gco_wg1_wq1"),
        )
        try:
            with (
                mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
            ):
                for c_k, exp_name in expected_tp8:
                    with self.subTest(tp=8, c_k=c_k):
                        def _fn(x, wq, wqs, wg, wgs, cs, sn):
                            q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                                h_q_local=h_q,
                                h_kv_local=h_kv,
                                q_out_dtype=jnp.bfloat16,
                                has_rope=True,
                                tp_axis="model",
                            )
                            return q3[None], kv3[None], g[None]

                        low = jax.jit(
                            jax.shard_map(
                                _fn,
                                mesh=mesh8,
                                in_specs=(P("model"),) * 7,
                                out_specs=(P("model"),) * 3,
                                check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, c_k, k_dim), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((8, 8, k_dim, q_size + kv_cols), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((8, 8, 1, q_size + kv_cols), jnp.float32),
                            jax.ShapeDtypeStruct((8, k_dim, 8 * q_size), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((8, 1, 8 * q_size), jnp.float32),
                            jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                            jax.ShapeDtypeStruct((8, c_k, 128), jnp.float32),
                        ).lower(lowering_platforms=("tpu",))
                        hlo_txt = low.as_text("stablehlo")
                        self.assertIn(exp_name, hlo_txt)
                        imem = int(
                            getattr(
                                low.compile().memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        self.assertGreater(imem, 0)
                        del low
                        jax.clear_caches()
                        gc.collect()

                # TP=16 bf16 Q isolation: c_k=320 must remain padded (tb320 must not fire).
                devs = jax.devices("cpu")
                if len(devs) >= 16:
                    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
                    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
                    h_q16, h_kv16 = 8, 1
                    q_sz16, kv_c16 = h_q16 * 64, 2 * h_kv16 * 64

                    def _fn16(x, wq, wqs, wg, wgs, cs, sn):
                        q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0], wq[0], wqs[0], wg[0], wgs[0], cs[0], sn[0],
                            h_q_local=h_q16,
                            h_kv_local=h_kv16,
                            q_out_dtype=jnp.bfloat16,
                            has_rope=True,
                            tp_axis="model",
                        )
                        return q3[None], kv3[None], g[None]

                    hlo16 = (
                        jax.jit(
                            jax.shard_map(
                                _fn16,
                                mesh=mesh16,
                                in_specs=(P("model"),) * 7,
                                out_specs=(P("model"),) * 3,
                                check_vma=False,
                            )
                        )
                        .trace(
                            jax.ShapeDtypeStruct((16, 320, k_dim), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((16, 16, k_dim, q_sz16 + kv_c16), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((16, 16, 1, q_sz16 + kv_c16), jnp.float32),
                            jax.ShapeDtypeStruct((16, k_dim, 16 * q_sz16), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((16, 1, 16 * q_sz16), jnp.float32),
                            jax.ShapeDtypeStruct((16, 320, 128), jnp.float32),
                            jax.ShapeDtypeStruct((16, 320, 128), jnp.float32),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .as_text("stablehlo")
                    )
                    self.assertNotIn("_tb320_", hlo16)
                    self.assertIn("_c384_", hlo16)
        finally:
            jax.clear_caches()
            gc.collect()

    def test_a1_ck64_bf16_interpret_0ulp_parity(self) -> None:
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh8 = Mesh(np.array(devs[:8]), ("model",))
        real_pc = pl.pallas_call

        def _eager_interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager",
                detect_races=True,
                uninitialized_memory="nan",
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261250)
        k_dim, h_q, h_kv = 128, 16, 2
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64

        try:
            with (
                mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                tpu_info_for_cpu_export(),
                mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                mock.patch.object(pl, "pallas_call", _eager_interp),
                jax.default_device(devs[0]),
            ):
                for c_k in (320, 448, 576, 960):
                    with self.subTest(c_k=c_k):
                        x_i = jnp.asarray(rng.normal(0, 0.25, (8, c_k, k_dim)), jnp.float8_e4m3fn)
                        wq_i = jnp.asarray(rng.normal(0, 0.05, (8, 8, k_dim, q_size + kv_cols)), jnp.float8_e4m3fn)
                        wqs_i = jnp.full((8, 8, 1, q_size + kv_cols), 0.02, jnp.float32)
                        wg_i = jnp.asarray(rng.normal(0, 0.05, (8, k_dim, 8 * q_size)), jnp.float8_e4m3fn)
                        wgs_i = jnp.full((8, 1, 8 * q_size), 0.02, jnp.float32)
                        co_i = jnp.asarray(np.cos(rng.uniform(-1, 1, (8, c_k, 128))), jnp.float32)
                        si_i = jnp.asarray(np.sin(rng.uniform(-1, 1, (8, c_k, 128))), jnp.float32)

                        def _cmp8(x, wq, wqs, wg, wgs, co, si):
                            q_r, kv_r = kernel_a1.pallas_a1_ulysses_qkv_local(
                                x[0], wq[0], wqs[0], co[0], si[0],
                                h_q_local=h_q, h_kv_local=h_kv,
                            )
                            q_r = lax.all_to_all(q_r, "model", 0, 0, tiled=True)
                            kv_r = lax.all_to_all(kv_r, "model", 0, 0, tiled=True)
                            g_r = kernel_a1.pallas_ulysses_local_gate(x[0], wg[0], wgs[0])
                            q_f, kv_f, g_f = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                                x[0], wq[0], wqs[0], wg[0], wgs[0], co[0], si[0],
                                h_q_local=h_q, h_kv_local=h_kv,
                                q_out_dtype=jnp.bfloat16,
                                has_rope=True,
                                tp_axis="model",
                            )
                            return q_r[None], q_f[None], kv_r[None], kv_f[None], g_r[None], g_f[None]

                        qr, qf, kvr, kvf, gr, gf = jax.block_until_ready(
                            jax.shard_map(
                                _cmp8,
                                mesh=mesh8,
                                in_specs=(P("model"),) * 7,
                                out_specs=(P("model"),) * 6,
                                check_vma=False,
                            )(x_i, wq_i, wqs_i, wg_i, wgs_i, co_i, si_i)
                        )
                        for label, r_a, f_a in (("q", qr, qf), ("kv", kvr, kvf), ("g", gr, gf)):
                            self.assertFalse(bool(np.any(np.isnan(np.asarray(f_a)))), f"c_k={c_k} {label} NaN")
                            neq = int(
                                np.count_nonzero(
                                    np.asarray(r_a).view(np.uint16) != np.asarray(f_a).view(np.uint16)
                                )
                            )
                            self.assertEqual(neq, 0, f"c_k={c_k} {label} neq={neq}")
                        del qr, qf, kvr, kvf, gr, gf
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
