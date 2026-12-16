"""Unit tests for w48 pallas_ulysses_wo_local <=3072 single-part and 2-part padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9A3WolocW48(unittest.TestCase):
    """TPU7x AOT contracts, guards, and race-detected CPU Interpret 0-ULP tests for w48."""

    def test_w48_woloc_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
        ):
            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh8 = NamedSharding(mesh8, P())

            for t_tot, n_dim, exp_tag in (
                (288, 8192, "pallas_ulysses_wo_p512_k8192_bn1024"),
                (352, 4096, "pallas_ulysses_wo_p512_k8192_bn1024"),
                (448, 8192, "pallas_ulysses_wo_p512_k8192_bn1024"),
                (544, 8192, "pallas_ulysses_wo_p768_k8192_bn1024"),
                (704, 4096, "pallas_ulysses_wo_p768_k8192_bn1024"),
                (992, 8192, "pallas_ulysses_wo_p1024_k8192_bn1024"),
                (1088, 8192, "pallas_ulysses_wo_p1152_k8192_bn1024"),
                (1344, 8192, "pallas_ulysses_wo_p1408_k8192_bn1024"),
                (1408, 8192, "pallas_ulysses_wo_p1408_k8192_bn1024"),
                (1504, 8192, "pallas_ulysses_wo_p1536_k8192_bn1024"),
                (1632, 8192, "pallas_ulysses_wo_p1664_k8192_bn1024"),
                (2176, 8192, "pallas_ulysses_wo_p2176_k8192_bn1024"),
                (256, 8192, "pallas_ulysses_wo_p256_k8192_bn1024"),
            ):
                with self.subTest(w48_1p=(t_tot, n_dim)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q, w, ws: kernel_a3.pallas_ulysses_wo_local(q, w, ws)[None],
                            mesh=mesh8, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((t_tot, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8192, n_dim), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, n_dim), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for c0, c1, exp_tag in (
                (352, 352, "pallas_ulysses_wo_p512_512_k8192_bn1024"),
                (736, 736, "pallas_ulysses_wo_p768_768_k8192_bn1024"),
                (992, 992, "pallas_ulysses_wo_p1024_1024_k8192_bn1024"),
                (2240, 512, "pallas_ulysses_wo_p2240_512_k8192_bn1024"),
                (2496, 512, "pallas_ulysses_wo_p2560_512_k8192_bn1024"),
            ):
                with self.subTest(w48_2p=(c0, c1)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q0, q1, w, ws: kernel_a3.pallas_ulysses_wo_local((q0, q1), w, ws)[None],
                            mesh=mesh8, in_specs=(P(),) * 4, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c0, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((c1, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w48_woloc_race_detect_interpret_0ulp(self):
        import jax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 1)
        mesh1 = Mesh(np.array(devs[:1]), ("model",))
        sh1 = NamedSharding(mesh1, P())
        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20267505)
        try:
            pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})
            k_dim, n_dim = 128, 256
            wo = jax.device_put(jnp.asarray((rng.standard_normal((k_dim, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1)
            wos = jax.device_put(jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05, sh1)

            for t_tot in (288, 544, 1632):
                with self.subTest(w48_1p_interp=t_tot):
                    q = jax.device_put(jnp.asarray((rng.standard_normal((t_tot, k_dim)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1)
                    out_p = jax.shard_map(
                        lambda qi, wi, wsi: kernel_a3.pallas_ulysses_wo_local(qi, wi, wsi, bn=128)[None],
                        mesh=mesh1, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                    )(q, wo, wos)
                    out_r = jax.shard_map(
                        lambda qi, wi, wsi: kernel_a3.pallas_ulysses_wo_local(qi, wi, wsi, bm=32, bn=128)[None],
                        mesh=mesh1, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                    )(q, wo, wos)
                    self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_r.view(jnp.uint16))), 0)

            for c0, c1 in ((352, 352), (544, 544)):
                with self.subTest(w48_2p_interp=(c0, c1)):
                    q0 = jax.device_put(jnp.asarray((rng.standard_normal((c0, k_dim)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1)
                    q1 = jax.device_put(jnp.asarray((rng.standard_normal((c1, k_dim)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh1)
                    out_p = jax.shard_map(
                        lambda a, b, wi, wsi: kernel_a3.pallas_ulysses_wo_local((a, b), wi, wsi, bn=128)[None],
                        mesh=mesh1, in_specs=(P(),) * 4, out_specs=P(), check_vma=False,
                    )(q0, q1, wo, wos)
                    out_r = jax.shard_map(
                        lambda a, b, wi, wsi: kernel_a3.pallas_ulysses_wo_local((a, b), wi, wsi, bm=32, bn=128)[None],
                        mesh=mesh1, in_specs=(P(),) * 4, out_specs=P(), check_vma=False,
                    )(q0, q1, wo, wos)
                    self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_r.view(jnp.uint16))), 0)
        finally:
            pl.pallas_call = orig_pc


if __name__ == "__main__":
    unittest.main()
