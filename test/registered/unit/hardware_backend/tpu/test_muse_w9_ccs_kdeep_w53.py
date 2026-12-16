"""Unit tests for w53 pallas_a3_wo_kdeep_ccs_last_a2a ceil128 padding + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9CcsKdeepW53(unittest.TestCase):
    """TPU7x AOT contracts, guards, and CPU Interpret 0-ULP tests for w53."""

    def test_w53_ccs_kdeep_aot_and_guards(self):
        import jax
        from jax.experimental import topologies
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        import numpy as np

        from sglang_tpu.muse_prefill_kernels.prefill_w8_radicals import (
            pallas_a3_wo_kdeep_ccs_last_a2a,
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

            for p_r, l_r, exp_tag in (
                (352, 512, "pallas_a3_wo_kdeep_ccs_p384_l512_bn1024"),
                (544, 512, "pallas_a3_wo_kdeep_ccs_p640_l512_bn1024"),
                (608, 512, "pallas_a3_wo_kdeep_ccs_p640_l512_bn1024"),
                (704, 512, "pallas_a3_wo_kdeep_ccs_p704_l512_bn1024"),
                (832, 512, "pallas_a3_wo_kdeep_ccs_p896_l512_bn1024"),
                (896, 512, "pallas_a3_wo_kdeep_ccs_p896_l512_bn1024"),
                (1088, 512, "pallas_a3_wo_kdeep_ccs_p1152_l512_bn1024"),
                (1024, 160, "pallas_a3_wo_kdeep_ccs_p1024_l256_bn1024"),
                (1024, 192, "pallas_a3_wo_kdeep_ccs_p1024_l192_bn1024"),
                (1024, 224, "pallas_a3_wo_kdeep_ccs_p1024_l256_bn1024"),
                (1024, 320, "pallas_a3_wo_kdeep_ccs_p1024_l320_bn1024"),
                (1024, 448, "pallas_a3_wo_kdeep_ccs_p1024_l448_bn1024"),
                (1024, 544, "pallas_a3_wo_kdeep_ccs_p1024_l640_bn1024"),
                (1024, 832, "pallas_a3_wo_kdeep_ccs_p1024_l896_bn1024"),
                (1024, 896, "pallas_a3_wo_kdeep_ccs_p1024_l896_bn1024"),
                (1280, 768, "pallas_a3_wo_kdeep_ccs_p1280_l768_bn1024"),
                (1600, 352, "pallas_a3_wo_kdeep_ccs_p1664_l384_bn1024"),
            ):
                with self.subTest(w53_ccs=(p_r, l_r)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda qp, ql, w, ws: pallas_a3_wo_kdeep_ccs_last_a2a(
                                qp, ql, w, ws, tp_axis="model", bn=1024
                            ),
                            mesh=mesh8, in_specs=(P(),) * 4, out_specs=P(), check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, p_r, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, l_r, 1024), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((8, 1024, 8192), jnp.float8_e4m3fn, sharding=sh8),
                        jax.ShapeDtypeStruct((1, 8192), jnp.float32, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    self.assertIn(exp_tag, low.as_text("stablehlo"))
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w53_ccs_kdeep_interpret_0ulp(self):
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
            pallas_a3_wo_kdeep_ccs_last_a2a,
        )

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh8 = Mesh(np.array(devs[:8]), ("model",))
        sh8 = NamedSharding(mesh8, P())
        orig_pc = pl.pallas_call
        orig_marc = pltpu.make_async_remote_copy
        orig_sig = pl.semaphore_signal
        orig_wait = pl.semaphore_wait
        dummy_bar = object()
        rng = np.random.default_rng(20268005)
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

            tp_deg, k_local, n_dim = 8, 128, 128
            w_xor = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, k_local, n_dim)) * 0.08).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
            ws = jax.device_put(jnp.ones((1, n_dim), dtype=jnp.float32) * 0.05, sh8)

            for p_r, l_r in ((352, 224),):
                with self.subTest(w53_ccs_interp=(p_r, l_r)):
                    qp4 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, p_r, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
                    ql4 = jax.device_put(jnp.asarray((rng.standard_normal((tp_deg, tp_deg, l_r, k_local)) * 0.4).astype(np.float32), dtype=jnp.float8_e4m3fn), sh8)
                    out_p = jax.jit(
                        jax.shard_map(
                            lambda a, b, w, s: pallas_a3_wo_kdeep_ccs_last_a2a(
                                a[0], b[0], w, s, tp_axis="model", bn=128, parity_stagger=False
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
                    )(qp4, ql4, w_xor, ws)
                    chunks = []
                    for r in range(tp_deg):
                        acc_p = jnp.dot(qp4[r, 0], w_xor[0], preferred_element_type=jnp.float32)
                        acc_l = jnp.dot(ql4[r, r], w_xor[0], preferred_element_type=jnp.float32)
                        for d in range(1, tp_deg):
                            acc_p = acc_p + jnp.dot(qp4[r, d], w_xor[d], preferred_element_type=jnp.float32)
                            acc_l = acc_l + jnp.dot(ql4[r ^ d, r], w_xor[d], preferred_element_type=jnp.float32)
                        ref_p = (acc_p * (ws * jnp.float32(STATIC_A3_ACT_SCALE))).astype(jnp.bfloat16)
                        ref_l = (acc_l * (ws * jnp.float32(STATIC_A3_ACT_SCALE))).astype(jnp.bfloat16)
                        chunks.append(jnp.concatenate([ref_p, ref_l], axis=0))
                    out_ref = jnp.concatenate(chunks, axis=0)
                    self.assertEqual(int(jnp.sum(out_p.view(jnp.uint16) != out_ref.view(jnp.uint16))), 0)


if __name__ == "__main__":
    unittest.main()
