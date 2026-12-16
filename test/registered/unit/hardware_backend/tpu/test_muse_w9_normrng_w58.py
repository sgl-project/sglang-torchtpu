"""Unit tests for w58 pallas_ulysses_norm_fp8_range row_start>0 slice alignment + guards (0-ULP)."""
from __future__ import annotations

import unittest
from unittest import mock


class TestMuseW9NormRngW58(unittest.TestCase):
    """TPU7x AOT contracts, guards, and race-detected CPU Interpret 0-ULP tests for w58."""

    def test_w58_norm_range_aot_and_guards(self):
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

            for c_k, r_start, rc, exp_tag, expect_pad in (
                (1024, 128, 768, "pallas_ulysses_norm_fp8_range_tp8_r768_tm256", False),
                (1536, 128, 1024, "pallas_ulysses_norm_fp8_range_tp8_r1024_tm1024", False),
                (1536, 384, 1024, "pallas_ulysses_norm_fp8_range_tp8_r1024_tm1024", False),
                (1536, 128, 1280, "pallas_ulysses_norm_fp8_range_tp8_r1280_tm256", False),
                (1792, 128, 1536, "pallas_ulysses_norm_fp8_range_tp8_r1536_tm512", False),
                (2048, 128, 1792, "pallas_ulysses_norm_fp8_range_tp8_r1792_tm256", False),
                (2304, 128, 2048, "pallas_ulysses_norm_fp8_range_tp8_r2048_tm2048", False),
                (2560, 1280, 1280, "pallas_ulysses_norm_fp8_range_tp8_r1280_tm256", False),
                (1536, 256, 1280, "pallas_ulysses_norm_fp8_range_tp8_r1280_tm256", False),
            ):
                with self.subTest(w58_nr=(c_k, r_start, rc)):
                    low = jax.jit(
                        jax.shard_map(
                            lambda x, _rs=r_start, _rc=rc: kernel_a3.pallas_ulysses_norm_fp8_range(x, _rs, _rc),
                            mesh=mesh8,
                            in_specs=(P(),),
                            out_specs=P(),
                            check_vma=False,
                        )
                    ).trace(
                        jax.ShapeDtypeStruct((8, c_k, 1024), jnp.bfloat16, sharding=sh8),
                    ).lower(lowering_platforms=("tpu",))
                    hlo = low.as_text("stablehlo")
                    self.assertIn(exp_tag, hlo)
                    if not expect_pad:
                        self.assertNotIn("stablehlo.pad", hlo)
                    self.assertGreater(low.compile().memory_analysis().generated_code_size_in_bytes, 0)

    def test_w58_norm_range_race_detect_interpret_0ulp(self):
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
        rng = np.random.default_rng(20267608)
        try:
            pl.pallas_call = lambda *a, **kw: orig_pc(*a, **{**kw, "interpret": interp_race})

            for rs, rc, qf8 in ((128, 768, True), (128, 1024, True), (384, 1280, False)):
                with self.subTest(w58_nr_interp=(rs, rc, qf8)):
                    r3 = jax.device_put(
                        jnp.asarray((rng.standard_normal((2, rs + rc + 64, 128)) * 0.4).astype(np.float32), dtype=jnp.bfloat16),
                        sh1,
                    )
                    out_p = jax.shard_map(
                        lambda x, _rs=rs, _rc=rc, _q=qf8: kernel_a3.pallas_ulysses_norm_fp8_range(x, _rs, _rc, quantize_fp8=_q),
                        mesh=mesh1, in_specs=(P(),), out_specs=P(), check_vma=False,
                    )(r3)
                    out_r = jax.shard_map(
                        lambda x, _rs=rs, _rc=rc, _q=qf8: kernel_a3.pallas_ulysses_norm_fp8_range(x, _rs, _rc, quantize_fp8=_q, tm=32),
                        mesh=mesh1, in_specs=(P(),), out_specs=P(), check_vma=False,
                    )(r3)
                    view_dt = jnp.uint8 if qf8 else jnp.uint16
                    self.assertEqual(int(jnp.sum(out_p.view(view_dt) != out_r.view(view_dt))), 0)
        finally:
            pl.pallas_call = orig_pc


if __name__ == "__main__":
    unittest.main()
