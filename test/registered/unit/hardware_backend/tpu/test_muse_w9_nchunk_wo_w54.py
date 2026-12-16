"""Unit tests for w54 pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8 padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9NchunkWoW54(unittest.TestCase):
    """TPU7x AOT contracts, guards, and CPU Interpret 0-ULP collective tests for w54."""

    def test_w54_nchunk_wo_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8,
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

            cases8 = (
                (256, 64, 256, 64, False),
                (256, 128, 256, 256, True),
                (512, 256, 512, 256, False),
                (512, 384, 512, 512, True),
                (1024, 256, 1024, 512, True),
                (1024, 512, 1024, 512, False),
                (1024, 768, 1024, 1024, True),
                (2048, 896, 2048, 1024, True),
                (2048, 1280, 2048, 2048, True),
            )
            cases16 = (
                (512, 256, 512, 512, True),
                (1024, 512, 1024, 512, False),
                (2048, 896, 2048, 1024, True),
            )
            for tp_deg, mesh, sh, cases in (
                (8, mesh8, sh8, cases8),
                (16, mesh16, sh16, cases16),
            ):
                k_local = 8192 // tp_deg
                for c0, c1, e0, e1, expect_pad in cases:
                    with self.subTest(w54_nc=(tp_deg, c0, c1, expect_pad)):
                        low = jax.jit(
                            jax.shard_map(
                                lambda q0, q1, w, ws: pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8(
                                    (q0, q1), w, ws, tp_axis="model"
                                ),
                                mesh=mesh,
                                in_specs=(P(),) * 4,
                                out_specs=P(),
                                check_vma=False,
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((tp_deg, c0, k_local), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((tp_deg, c1, k_local), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((tp_deg, k_local, 8192), jnp.float8_e4m3fn, sharding=sh),
                            jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh),
                        ).lower(lowering_platforms=("tpu",))
                        hlo = low.as_text("stablehlo")
                        self.assertIn(f"pallas_a3_wo_2chunk_c{e0}_{e1}_", hlo)
                        if not expect_pad:
                            self.assertNotIn("stablehlo.pad", hlo)
                        self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w54_nchunk_wo_interpret_0ulp(self):
        from contextlib import ExitStack
        import jax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh8 = Mesh(np.array(devs[:8]), ("model",))
        sh8 = NamedSharding(mesh8, P())
        orig_pc = pl.pallas_call
        orig_marc = pltpu.make_async_remote_copy
        orig_sig = pl.semaphore_signal
        orig_wait = pl.semaphore_wait
        dummy_bar = object()
        rng = np.random.default_rng(20268105)
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(pl, "pallas_call", lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True})))
            stack.enter_context(
                mock.patch.object(
                    pltpu,
                    "make_async_remote_copy",
                    lambda *a, **kw: orig_marc(
                        *a,
                        **{
                            **kw,
                            "device_id": (
                                next(iter(kw["device_id"].values()))
                                if isinstance(kw.get("device_id"), dict) and len(kw["device_id"]) == 1
                                else kw.get("device_id")
                            ),
                        },
                    ),
                )
            )
            stack.enter_context(mock.patch.object(pltpu, "get_barrier_semaphore", lambda *a, **kw: dummy_bar))
            stack.enter_context(mock.patch.object(pl, "semaphore_signal", lambda s, *a, **kw: None if s is dummy_bar else orig_sig(s, *a, **kw)))
            stack.enter_context(mock.patch.object(pl, "semaphore_wait", lambda s, *a, **kw: None if s is dummy_bar else orig_wait(s, *a, **kw)))

            tp_deg, k_local, n_dim = 8, 128, 1024
            w_xor = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, k_local, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
            ws = jax.device_put(jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05, sh8)

            c0, c1 = 256, 128
            p0 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, c0, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
            p1 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, c1, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
            out_p = jax.jit(
                jax.shard_map(
                    lambda q0, q1, w, s: kernel_a3.pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8(
                        (q0[0], q1[0]), w, s, tp_axis="model", stage_sends_mode=0
                    ),
                    mesh=mesh8,
                    in_specs=(
                        P("model", None, None, None),
                        P("model", None, None, None),
                        P(),
                        P(),
                    ),
                    out_specs=P("model", None),
                    check_vma=False,
                )
            )(p0, p1, w_xor, ws)
            q_cat = jnp.concatenate([p0, p1], axis=2)
            chunks = []
            for r in range(tp_deg):
                acc = jnp.dot(q_cat[r, r], w_xor[0], preferred_element_type=jnp.float32)
                for d in range(1, tp_deg):
                    acc = acc + jnp.dot(q_cat[r ^ d, r], w_xor[d], preferred_element_type=jnp.float32)
                chunks.append((acc * (ws * jnp.float32(kernel_a3.STATIC_A3_ACT_SCALE))).astype(jnp.bfloat16))
            out_ref = jnp.concatenate(chunks, axis=0)
            self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_ref.view(jnp.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
