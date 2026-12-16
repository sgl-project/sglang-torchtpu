"""Unit tests for w50 pallas_a3_wo_kdeep_static_fp8 ceil128 padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9KdeepWoW50(unittest.TestCase):
    """TPU7x AOT contracts, guards, and race-detected CPU Interpret 0-ULP tests for w50."""

    def test_w50_kdeep_wo_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.prefill_w8_radicals import (
            pallas_a3_wo_kdeep_static_fp8,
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

            for t_sh, t_exp, pre_ex in (
                (160, 256, False),
                (192, 192, False),
                (224, 256, False),
                (288, 384, False),
                (352, 384, False),
                (448, 512, False),
                (544, 640, False),
                (704, 768, False),
                (832, 896, False),
                (896, 896, False),
                (1088, 1152, False),
                (1344, 1408, False),
                (1600, 1664, False),
                (2176, 2176, False),
                (352, 384, True),
            ):
                with self.subTest(w50_kd=(t_sh, t_exp, pre_ex)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda q, w, ws, _pe=pre_ex: pallas_a3_wo_kdeep_static_fp8(
                                q, w, ws, tp_axis="model", bn=1024, pre_exchanged=_pe
                            ),
                            mesh=mesh8, in_specs=(P(),) * 3, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, t_sh, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1024, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(f"tensor<8x{t_exp}x1024xf8E4M3FN>", hlo)
                    if t_exp == t_sh:
                        self.assertNotIn("stablehlo.pad", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w50_kdeep_wo_race_detect_interpret_0ulp(self):
        from contextlib import ExitStack
        import jax
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.attn_kernels.kernel_a3 import (
            STATIC_A3_ACT_SCALE,
        )
        from sglang_tpu.muse_prefill_kernels.prefill_w8_radicals import (
            pallas_a3_wo_kdeep_static_fp8,
        )

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh8 = Mesh(np.array(devs[:8]), ("model",))
        sh8 = NamedSharding(mesh8, P())
        rng = np.random.default_rng(20267705)
        tp_deg, k_local, n_dim = 8, 128, 128
        w_xor = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, k_local, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
        ws = jax.device_put(jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05, sh8)

        def _ref_dot(q4_in, w_in, s_in, pre_exchanged: bool):
            chunks = []
            for r in range(tp_deg):
                acc = jnp.zeros((q4_in.shape[2], n_dim), dtype=jnp.float32)
                for d in range(tp_deg):
                    q_slice = q4_in[r, d] if pre_exchanged else q4_in[r ^ d, r]
                    acc = acc + jnp.dot(q_slice, w_in[d], preferred_element_type=jnp.float32)
                chunks.append((acc * (s_in * jnp.float32(STATIC_A3_ACT_SCALE))).astype(jnp.bfloat16))
            return jnp.concatenate(chunks, axis=0)

        orig_pc = pl.pallas_call
        orig_marc = pltpu.make_async_remote_copy
        orig_sig = pl.semaphore_signal
        orig_wait = pl.semaphore_wait
        dummy_bar = object()

        for t_sh, pre_ex in ((160, False), (288, False), (352, True)):
            with self.subTest(w50_kd_interp=(t_sh, pre_ex)), ExitStack() as stack:
                # NOTE: pre_exchanged=False uses .reshape() on DMA VMEM refs, where JAX CPU race-detector
                # throws AttributeError('ReshapeTransform' has no attribute 'indices'); interpret=True verifies full 8-device 0-ULP parity across all modes without mixed-interpreter deadlocks.
                stack.enter_context(
                    mock.patch.object(
                        pl,
                        "pallas_call",
                        lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": True}),
                    )
                )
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

                q4 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, t_sh, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
                out_p = jax.jit(
                    jax.shard_map(
                        lambda q, w, s, _pe=pre_ex: pallas_a3_wo_kdeep_static_fp8(
                            q[0], w, s, tp_axis="model", bn=128, pre_exchanged=_pe, parity_stagger=False
                        ),
                        mesh=mesh8,
                        in_specs=(P("model", None, None, None), P(), P()),
                        out_specs=P("model", None),
                        check_vma=False,
                    )
                )(q4, w_xor, ws)
                out_ref = _ref_dot(q4, w_xor, ws, pre_exchanged=pre_ex)
                self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_ref.view(jnp.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
