# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for A1 bf16 Q TP=8 c_k=256/384/768/1280/1536/2560/6144 scheduling."""

from __future__ import annotations

import gc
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


class TestMuseW9A1Bf16qExt(unittest.TestCase):
    def test_a1_bf16q_ext_tpu7x_aot_and_imem(self) -> None:
        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
        k_dim, h_q, h_kv = 8192, 16, 2
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64

        expected = (
            (256, "pallas_a1_ulysses_qkvg_async_a2a_c256_q1024_kv256_tb256_ns16_snq512_sng512_co_gco_wg1_wq1"),
            (384, "pallas_a1_ulysses_qkvg_async_a2a_c384_q1024_kv256_tb384_ns8_snq512_sng512_wg1_wq1"),
            (768, "pallas_a1_ulysses_qkvg_async_a2a_c768_q1024_kv256_tb384_ns8_snq512_sng512_wg1_wq1"),
            (1280, "pallas_a1_ulysses_qkvg_async_a2a_c1280_q1024_kv256_tb640_ns8_snq512_sng512_wg1_wq1"),
            (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q1024_kv256_tb384_ns12_snq512_sng512_wg1_wq1"),
            (2560, "pallas_a1_ulysses_qkvg_async_a2a_c2560_q1024_kv256_tb512_ns8_snq512_sng512_co_gco_wg1_wq1"),
            (6144, "pallas_a1_ulysses_qkvg_async_a2a_c6144_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1_wq1"),
            # Negative isolation guard: c_k=512 remains untouched.
            (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb256_ns16"),
        )
        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for c_k, exp_name in expected:
                    with self.subTest(c_k=c_k):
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
                        self.assertIn(exp_name, low.as_text("stablehlo"))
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
        finally:
            jax.clear_caches()
            gc.collect()

    def test_a1_bf16q_ext_interpret_0ulp_parity(self) -> None:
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

        rng = np.random.default_rng(20261218)
        k_dim, h_q, h_kv = 128, 16, 2
        q_size, kv_cols = h_q * 64, 2 * h_kv * 64

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                mock.patch.object(pl, "pallas_call", _eager_interp),
                jax.default_device(devs[0]),
            ):
                for c_k in (256, 384, 768, 1280, 1536, 2560, 6144):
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
