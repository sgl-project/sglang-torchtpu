"""One-shot Pallas slot gather vs NumPy on one host's TensorCores.

Each device's slot range of its input must land in the same slots of every
device's output, for the pooled DSA indexer's context split candidates (verify
rows of GLM-5.3-Flash at TP8: 4 or 7 rows x 2 x 512 int32 per slot), including
ranks that hold no slot, one rank that holds most of them, and two gathers in
one program.
"""

from sglang.test.ci.ci_register import register_tpu_ci

# A four-chip test holds the whole host: nightly, outside the stage-a budget.
register_tpu_ci(
    est_time=60,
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


@unittest.skipUnless(len(_DEVICES) >= 2, "requires >= 2 TPU devices")
class TestOneshotSlotGather(CustomTestCase):
    def setUp(self):
        from jax.sharding import Mesh

        self.world = len(_DEVICES)
        self.mesh = Mesh(np.array(_DEVICES), ("model",))

    def _sharded(self, fn):
        from jax.sharding import PartitionSpec as P

        return jax.jit(
            jax.shard_map(
                fn,
                mesh=self.mesh,
                in_specs=(P("model"), P(), P("model")),
                out_specs=P("model"),
                check_vma=False,
            )
        )

    def _case(self, counts, slot_shape, seed):
        """Inputs where rank r holds ``counts[r]`` slots after the previous
        ranks' (with one free slot between ranks), garbage elsewhere."""
        rng = np.random.default_rng(seed)
        starts, slot = [], 0
        for count in counts:
            starts.append(slot if count else 0)
            slot += count + 1
        num_slots = slot
        x = rng.integers(
            -(2**31), 2**31 - 1, (self.world, num_slots, *slot_shape), dtype=np.int64
        ).astype(np.int32)
        expected = np.zeros((num_slots, *slot_shape), np.int32)
        held = np.zeros(num_slots, bool)
        for rank, (start, count) in enumerate(zip(starts, counts)):
            expected[start : start + count] = x[rank, start : start + count]
            held[start : start + count] = True
        ranges = np.asarray([starts, counts], np.int32)
        return x.reshape(-1, *slot_shape), ranges, expected, held

    def _check(self, out, expected, held):
        out = np.asarray(out).reshape(self.world, *expected.shape)
        for device in range(self.world):
            np.testing.assert_array_equal(out[device][held], expected[held])

    def test_gather(self):
        from sglang_tpu.kernels.oneshot_slot_gather import oneshot_slot_gather

        fn = self._sharded(
            functools.partial(oneshot_slot_gather, world_size=self.world)
        )
        rank_input = jnp.arange(self.world, dtype=jnp.int32)
        w = self.world
        # Slots as the context split packs them: [rows per request, 2, 512].
        for name, counts, slot_shape in (
            ("one slot each", [1] * w, (7, 2, 512)),
            ("uneven", [(3 * r + 1) % 5 for r in range(w)], (4, 2, 512)),
            ("idle ranks", [2] + [0] * (w - 2) + [1], (4, 2, 512)),
            ("one rank holds most", [21] + [1] * (w - 1), (4, 2, 512)),
            ("tile rows", [(r + 1) % 3 for r in range(w)], (32, 128)),
        ):
            with self.subTest(name):
                x, ranges, expected, held = self._case(counts, slot_shape, len(name))
                out = fn(jnp.asarray(x), jnp.asarray(ranges), rank_input)
                self._check(jax.block_until_ready(out), expected, held)

    def test_two_gathers_in_one_program(self):
        from sglang_tpu.kernels.oneshot_slot_gather import oneshot_slot_gather

        gather = functools.partial(oneshot_slot_gather, world_size=self.world)

        def twice(x, ranges, rank):
            # As in two DSA layers: the second gathers the first's output, whose
            # held slots are already every rank's.
            return gather(gather(x, ranges, rank) + 0, ranges, rank)

        counts = [2, 1, 3] + [1] * (self.world - 3)
        x, ranges, expected, held = self._case(counts, (4, 2, 512), 7)
        out = self._sharded(twice)(
            jnp.asarray(x), jnp.asarray(ranges), jnp.arange(self.world, dtype=jnp.int32)
        )
        self._check(jax.block_until_ready(out), expected, held)


if __name__ == "__main__":
    unittest.main()
