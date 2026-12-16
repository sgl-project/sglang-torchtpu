"""Unit tests for w52 pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8 >2048 ring2 padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9A3Zc9WoW52(unittest.TestCase):
    """TPU7x AOT contracts, guards, and CPU Interpret 0-ULP tests for w52."""

    def test_w52_zc9_wo_hi_aot_and_guards(self):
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

            for t_sh, nth, tmh, exp_tag in (
                (2304, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (2432, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (2560, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (2688, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (2816, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (2944, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (3072, 3, 1024, "pallas_a3_wo_v16_opt_bn2048_r2"),
                (3200, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3328, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3456, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3584, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3712, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3840, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (3968, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
                (4096, 4, 1024, "pallas_a3_wo_v16_opt_bn1024_r2"),
            ):
                with self.subTest(w52_zc9_hi=(t_sh, nth, tmh)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q, w, ws: kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                                q, w, ws, tp_axis="model", opt_wo=True
                            ),
                            mesh=mesh8, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, t_sh, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1024, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(exp_tag, hlo)
                    self.assertIn(f"tensor<8x{nth}x{tmh}x1024xf8E4M3FN>", hlo)
                    if nth * tmh == t_sh:
                        self.assertNotIn("stablehlo.pad", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w52_zc9_wo_hi_interpret_0ulp(self):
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
        rng = np.random.default_rng(20267905)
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

            def _ref_v16(q4_in, w_in, s_in):
                chunks = []
                for r in range(tp_deg):
                    acc = jnp.dot(q4_in[r, r], w_in[0], preferred_element_type=jnp.float32)
                    for d in range(1, tp_deg):
                        acc = acc + jnp.dot(q4_in[r ^ d, r], w_in[d], preferred_element_type=jnp.float32)
                    chunks.append((acc * (s_in * jnp.float32(kernel_a3.STATIC_A3_ACT_SCALE))).astype(jnp.bfloat16))
                return jnp.concatenate(chunks, axis=0)

            for t_sh in (2304,):
                with self.subTest(w52_zc9_interp=t_sh):
                    q4 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, t_sh, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
                    out_p = jax.jit(
                        jax.shard_map(
                            lambda q, w, s: kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                                q[0], w, s, tp_axis="model", opt_wo=True, stage_sends_mode=0
                            ),
                            mesh=mesh8,
                            in_specs=(P("model", None, None, None), P(), P()),
                            out_specs=P("model", None),
                            check_vma=False,
                        )
                    )(q4, w_xor, ws)
                    out_ref = _ref_v16(q4, w_xor, ws)
                    self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_ref.view(jnp.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
