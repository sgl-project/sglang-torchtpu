"""Unit tests for w56 pallas_ulysses_wo_local (<288) 1-part and 2-part padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9WoLocalW56(unittest.TestCase):
    """TPU7x AOT contracts, guards, and race-detected CPU Interpret 0-ULP tests for w56."""

    def test_w56_wo_local_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            pallas_ulysses_wo_local,
        )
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

            for ts, tp_exp in ((64, 64), (96, 128), (160, 256), (192, 192), (224, 256)):
                with self.subTest(w56_1p=(ts, tp_exp)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q, w, ws: pallas_ulysses_wo_local(q, w, ws),
                            mesh=mesh8,
                            in_specs=(P(),) * 3,
                            out_specs=P(),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((ts, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(f"pallas_ulysses_wo_p{tp_exp}_k8192_bn1024", hlo)
                    if tp_exp == ts:
                        self.assertNotIn("stablehlo.pad", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

            for c0, c1, p0, p1 in (
                (256, 64, 256, 64),
                (256, 96, 256, 128),
                (256, 160, 256, 256),
                (256, 192, 256, 192),
                (256, 224, 256, 256),
                (160, 288, 256, 512),
                (512, 160, 512, 256),
            ):
                with self.subTest(w56_2p=(c0, c1, p0, p1)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda a, b, w, ws: pallas_ulysses_wo_local((a, b), w, ws),
                            mesh=mesh8,
                            in_specs=(P(),) * 4,
                            out_specs=P(),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((c0, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((c1, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(f"pallas_ulysses_wo_p{p0}_{p1}_k8192_bn1024", hlo)
                    if (p0, p1) == (c0, c1):
                        self.assertNotIn("stablehlo.pad", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w56_wo_local_race_detect_interpret_0ulp(self):
        import jax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            STATIC_A3_ACT_SCALE,
            pallas_ulysses_wo_local,
        )

        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20268305)
        k_dim, n_dim = 256, 256
        w_fp8 = jnp.asarray((rng.standard_normal((k_dim, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
        ws = jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05

        with mock.patch.object(
            pl,
            "pallas_call",
            lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race}),
        ):
            for parts_spec in ((160,), (256, 160), (224, 96)):
                with self.subTest(w56_woloc_interp=parts_spec):
                    parts = [
                        jnp.asarray((rng.standard_normal((c, k_dim)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn)
                        for c in parts_spec
                    ]
                    inp = parts[0] if len(parts) == 1 else tuple(parts)
                    out_p = jax.jit(lambda q, w, s: pallas_ulysses_wo_local(q, w, s))(inp, w_fp8, ws)
                    q_cat = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
                    out_ref = (
                        jnp.dot(q_cat, w_fp8, preferred_element_type=jnp.float32)
                        * (ws * jnp.float32(STATIC_A3_ACT_SCALE))
                    ).astype(jnp.bfloat16)
                    self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_ref.view(jnp.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
