"""Unit tests for w55 pallas_ulysses_gate_fuse_wo ceil128 padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9GateFuseWoW55(unittest.TestCase):
    """TPU7x AOT contracts, guards, and race-detected CPU Interpret 0-ULP tests for w55."""

    def test_w55_gate_fuse_wo_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            pallas_ulysses_gate_fuse_wo,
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

            topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
            mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
            sh16 = NamedSharding(mesh16, P())

            cases = (
                (64, 64),
                (96, 128),
                (160, 256),
                (192, 192),
                (224, 256),
                (288, 384),
                (352, 384),
                (384, 384),
                (448, 512),
                (544, 640),
                (608, 640),
                (640, 640),
                (704, 768),
                (832, 896),
                (896, 896),
                (960, 1024),
            )
            for tp_deg, mesh, sh in ((8, mesh8, sh8), (16, mesh16, sh16)):
                q_local = 8192 // tp_deg
                for ck, cpad in cases:
                    with self.subTest(w55_gfwo=(tp_deg, ck, cpad)):
                        low = jax.jit(
                            jax.shard_map(
                                lambda a, g, w, ws: pallas_ulysses_gate_fuse_wo(a, g, w, ws),
                                mesh=mesh,
                                in_specs=(P(),) * 4,
                                out_specs=P(),
                                check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((tp_deg, ck, q_local), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((ck, 8192), jnp.bfloat16, sharding=sh),
                            jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh),
                        ).lower(lowering_platforms=("tpu",))
                        hlo = low.as_text("stablehlo")
                        self.assertIn(f"pallas_ulysses_gate_wo_c{cpad}_q{q_local}_bn1024", hlo)
                        if cpad == ck:
                            self.assertNotIn("stablehlo.pad", hlo)
                        self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w55_gate_fuse_wo_race_detect_interpret_0ulp(self):
        import jax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            STATIC_A3_ACT_SCALE,
            pallas_ulysses_gate_fuse_wo,
        )

        orig_pc = pl.pallas_call
        interp_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20268205)
        tp_deg, q_local, n_dim = 8, 128, 256
        k_dim = tp_deg * q_local
        w_fp8 = jnp.asarray((rng.standard_normal((k_dim, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn)
        ws = jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05

        with mock.patch.object(
            pl,
            "pallas_call",
            lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race}),
        ):
            for ck, cpad in ((160, 256), (288, 384)):
                with self.subTest(w55_gfwo_interp=ck):
                    attn = jnp.asarray((rng.standard_normal((tp_deg, ck, q_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn)
                    gate = jnp.asarray((rng.standard_normal((ck, k_dim)) * 0.4).astype(np.float32), dtype=jnp.bfloat16)
                    out_p = jax.jit(
                        lambda a, g, w, s: pallas_ulysses_gate_fuse_wo(a, g, w, s, bn=128)
                    )(attn, gate, w_fp8, ws)
                    attn_pad = jnp.pad(attn, ((0, 0), (0, cpad - ck), (0, 0)))
                    gate_pad = jnp.pad(gate, ((0, cpad - ck), (0, 0)))
                    out_unpadded = jax.jit(
                        lambda a, g, w, s: pallas_ulysses_gate_fuse_wo(a, g, w, s, bn=128)
                    )(attn_pad, gate_pad, w_fp8, ws)[:ck]
                    self.assertEqual(
                        int(jnp.sum(out_p.view(jnp.uint16) != out_unpadded.view(jnp.uint16))), 0
                    )

                    g_sig = jax.nn.sigmoid(gate.astype(jnp.float32)).astype(jnp.bfloat16)
                    q_blocks = [
                        jnp.clip(
                            (g_sig[:, h * q_local : (h + 1) * q_local] * attn[h].astype(jnp.bfloat16)).astype(jnp.float32),
                            -448.0,
                            448.0,
                        ).astype(jnp.float8_e4m3fn)
                        for h in range(tp_deg)
                    ]
                    q_cat = jnp.concatenate(q_blocks, axis=1)
                    out_ref = (
                        jnp.dot(q_cat, w_fp8, preferred_element_type=jnp.float32)
                        * (ws * jnp.float32(STATIC_A3_ACT_SCALE))
                    ).astype(jnp.bfloat16)
                    max_abs = float(jnp.max(jnp.abs(out_p.astype(jnp.float32) - out_ref.astype(jnp.float32))))
                    self.assertLessEqual(max_abs, 1e-3)


if __name__ == "__main__":
    unittest.main()
