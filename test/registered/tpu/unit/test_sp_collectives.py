"""Sequence-parallel ring collectives (sglang_tpu/kernels/sp_collectives.py) vs
XLA on one host's TensorCores.

The ring all-gather must equal XLA's bit for bit (pure data movement, rows land
at their owner's block); the reduce-scatter and the fused projections must stay
within bf16 rounding of the f32 sum, with the f32 wire tighter than XLA's bf16
reduce-scatter; shapes the ring tiling does not cover must fall back to XLA.
"""

from sglang.test.ci.ci_register import register_tpu_ci

# Prefill sequence-parallel kernels, not yet on a serving path; a four-chip test
# holds the whole host: nightly, outside the stage-a budget.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=4,
    labels=["singlehost", "infra", "collectives"],
)

import functools
import unittest

from sglang.test.test_utils import CustomTestCase

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    _DEVICES = [d for d in jax.devices() if d.platform == "tpu"]
except Exception:  # pragma: no cover - non-TPU host
    _DEVICES = []


@unittest.skipUnless(len(_DEVICES) == 8, "requires one tpu7x host (8 TensorCores)")
class TestSpCollectives(CustomTestCase):
    def setUp(self):
        from jax.sharding import Mesh

        from sglang_tpu.kernels import sp_collectives as spc

        self.spc = spc
        self.n = len(_DEVICES)
        self.mesh = Mesh(np.array(_DEVICES), ("model",))
        self.tables = spc.ring_tables(_DEVICES)
        self.common = dict(tables=self.tables, families=self.tables.shape[0], n=self.n)
        self.rng = np.random.default_rng(0)

    def _run(self, fn, *args, in_specs, out_spec):
        from jax.sharding import NamedSharding

        placed = [jax.device_put(a, NamedSharding(self.mesh, s)) for a, s in zip(args, in_specs)]
        f = jax.jit(jax.shard_map(fn, mesh=self.mesh, in_specs=in_specs, out_specs=out_spec, check_vma=False))
        return np.asarray(f(*placed), np.float32)

    def _bf16(self, *shape, scale=1.0):
        return jnp.asarray(self.rng.standard_normal(shape) * scale, jnp.bfloat16)

    def test_all_gather_is_exact(self):
        from jax.sharding import PartitionSpec as P

        # 512 rows per rank: two ring tiles; 128 rows per rank: one 128-row tile.
        for rows in (512, 128):
            with self.subTest(rows=rows):
                x = self._bf16(self.n * rows, 1024)
                ring = functools.partial(self.spc.all_gather_rows_local, **self.common)
                xla = lambda a: jax.lax.all_gather(a, "model", axis=0, tiled=True)
                got = self._run(ring, x, in_specs=(P("model"),), out_spec=P())
                ref = self._run(xla, x, in_specs=(P("model"),), out_spec=P())
                np.testing.assert_array_equal(got, ref)

    def test_reduce_scatter_within_rounding(self):
        from jax.sharding import PartitionSpec as P

        x = self._bf16(self.n * self.n * 256, 1024)
        exact = lambda a: jax.lax.psum_scatter(a.astype(jnp.float32), "model", scatter_dimension=0, tiled=True)
        xla = lambda a: jax.lax.psum_scatter(a, "model", scatter_dimension=0, tiled=True)
        ref = self._run(exact, x, in_specs=(P("model"),), out_spec=P("model"))
        scale = np.max(np.abs(ref))
        xla_err = np.max(np.abs(self._run(xla, x, in_specs=(P("model"),), out_spec=P("model")) - ref)) / scale
        for wire, bound in (("float32", 0.6 * xla_err), ("bfloat16", 2.0 * xla_err)):
            with self.subTest(wire=wire):
                ring = functools.partial(self.spc.reduce_scatter_rows_local, wire_dtype=wire, **self.common)
                got = self._run(ring, x, in_specs=(P("model"),), out_spec=P("model"))
                self.assertLessEqual(np.max(np.abs(got - ref)) / scale, bound)

    def test_project_reduce_scatter_within_rounding(self):
        from jax.sharding import PartitionSpec as P

        k, h = 384, 1024
        x = self._bf16(self.n * self.n * 256, k)
        w = self._bf16(self.n * k, h, scale=1.0 / np.sqrt(k * self.n))
        exact = lambda a, b: jax.lax.psum_scatter(
            jnp.dot(a, b, preferred_element_type=jnp.float32), "model", scatter_dimension=0, tiled=True
        )
        ref = self._run(exact, x, w, in_specs=(P("model"), P("model")), out_spec=P("model"))
        fused = functools.partial(self.spc.project_reduce_scatter_local, **self.common)
        got = self._run(fused, x, w, in_specs=(P("model"), P("model")), out_spec=P("model"))
        self.assertLessEqual(np.max(np.abs(got - ref)) / np.max(np.abs(ref)), 0.01)

    def test_gather_project_matches_xla(self):
        from jax.sharding import PartitionSpec as P

        h, nn = 1024, 512
        x = self._bf16(self.n * 256, h)
        w = self._bf16(h, self.n * nn, scale=1.0 / np.sqrt(h))
        xla = lambda a, b: jnp.dot(
            jax.lax.all_gather(a, "model", axis=0, tiled=True), b, preferred_element_type=jnp.float32
        ).astype(a.dtype)
        fused = functools.partial(self.spc.gather_project_local, **self.common)
        specs = (P("model"), P(None, "model"))
        got = self._run(fused, x, w, in_specs=specs, out_spec=P(None, "model"))
        ref = self._run(xla, x, w, in_specs=specs, out_spec=P(None, "model"))
        self.assertLessEqual(np.max(np.abs(got - ref)) / np.max(np.abs(ref)), 0.01)

    def test_untiled_rows_fall_back_to_xla(self):
        from jax.sharding import PartitionSpec as P

        # 32 rows per rank: no 64-row ring tile, so XLA's all-gather.
        x = self._bf16(self.n * 32, 1024)
        ring = functools.partial(self.spc.all_gather_rows_local, **self.common)
        got = self._run(ring, x, in_specs=(P("model"),), out_spec=P())
        np.testing.assert_array_equal(got, np.asarray(x, np.float32))

    def test_topology_tables_match_live_devices(self):
        # Synthetic host-major topology tables must match live TPU device coords
        # on 2x2x1 (8 cores) and produce valid 3-family tables on 2x2x4 (32 cores).
        got_8 = self.spc.ring_tables_for_topology(8, topology=(2, 2, 1), chips_per_host=(2, 2, 1))
        np.testing.assert_array_equal(got_8, self.tables)
        got_32 = self.spc.ring_tables_for_topology(32, topology=(2, 2, 4), chips_per_host=(2, 2, 1))
        self.assertEqual(got_32.shape, (3, 3, 32))
        for f in range(3):
            self.assertEqual(sorted(got_32[f, 0].tolist()), list(range(32)))
            self.assertEqual(sorted(got_32[f, 1].tolist()), list(range(32)))
            self.assertEqual(got_32[f, 2].tolist(), list(range(32)))

    def test_all_reduce_within_rounding(self):
        from jax.sharding import PartitionSpec as P

        x = self._bf16(self.n * self.n * 128, 1024)
        exact = lambda a: jax.lax.psum(a.astype(jnp.float32), "model").astype(a.dtype)
        ref = self._run(exact, x, in_specs=(P("model"),), out_spec=P())
        scale = np.max(np.abs(ref))
        for wire, tol in (("float32", 0.01), ("bfloat16", 0.02)):
            with self.subTest(wire=wire):
                ring = functools.partial(self.spc.all_reduce_rows_local, wire_dtype=wire, **self.common)
                got = self._run(ring, x, in_specs=(P("model"),), out_spec=P())
                self.assertLessEqual(np.max(np.abs(got - ref)) / scale, tol)


if __name__ == "__main__":
    unittest.main()
