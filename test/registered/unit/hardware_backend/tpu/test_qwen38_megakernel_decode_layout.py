"""Host-only checks of the Qwen3.8 decode-step layouts and step guards (CPU jax, 8 host devices)."""

import os
import sys
import unittest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.qwen38_megakernel import ops
from sglang_tpu.qwen38_megakernel.common import config as C
from sglang_tpu.qwen38_megakernel.decode.spep import layout as D

_MAX_LEN = 16384


def _divides(s: jax.ShapeDtypeStruct) -> bool:
    shard = s.sharding.shard_shape(s.shape)
    return all(n % m == 0 for n, m in zip(s.shape, shard))


class TestQwen38MegakernelDecodeLayout(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = ops.dcp_mesh(jax.devices())

    def test_decode_specs_shard_evenly(self):
        for batch in (8, 64, 128):
            for tree in (
                ops.decode_state_specs(self.mesh, batch, _MAX_LEN),
                ops.tail_state_specs(self.mesh, batch, _MAX_LEN),
                ops.decode_input_specs(self.mesh, batch),
                ops.tail_input_specs(self.mesh, batch),
                ops.tail_weight_specs(self.mesh),
            ):
                for s in jax.tree.leaves(tree):
                    self.assertIsInstance(s, jax.ShapeDtypeStruct)
                    self.assertTrue(_divides(s), (batch, s))

    def test_slots_split_cache_rows_per_device(self):
        st = ops.decode_state_specs(self.mesh, 64, _MAX_LEN)
        local = st["kv"].sharding.shard_shape(st["kv"].shape)
        self.assertEqual(local[1], 1)
        self.assertEqual(local[2] * D.SP_PAGE, D.slots_of(64) * _MAX_LEN)
        with self.assertRaises(ValueError):
            D.slots_of(C.NDEV + 4)
        with self.assertRaises(ValueError):
            D.check_max_len(_MAX_LEN + 64)

    def test_committed_rows_follow_accepted_count(self):
        keep = 3
        hist = jnp.arange(2 * (keep + D.VERIFY), dtype=jnp.int32).reshape(2, -1)
        for n in range(D.VERIFY + 1):
            out = D.committed(hist, jnp.array([n, 0], jnp.int32), keep)
            np.testing.assert_array_equal(out[0], hist[0, n : n + keep])
            np.testing.assert_array_equal(out[1], hist[1, :keep])

    def test_check_step_flags_bad_steps(self):
        ctx = jnp.array([0, 128], jnp.int32)
        n_acc = jnp.array([0, D.VERIFY], jnp.int32)
        ids = jnp.zeros((2, D.VERIFY), jnp.int32)
        self.assertFalse(bool(D.check_step(ctx, n_acc, ids, _MAX_LEN)))
        for bad in (
            (ctx.at[0].set(-1), n_acc, ids),
            (ctx.at[1].set(_MAX_LEN - D.VERIFY + 1), n_acc, ids),
            (ctx, n_acc.at[0].set(D.VERIFY + 1), ids),
            (ctx, n_acc, ids.at[0, 0].set(C.VOCAB)),
        ):
            self.assertTrue(bool(D.check_step(*bad, _MAX_LEN)))

    def test_device_ids_are_sharded_arange(self):
        dev = ops.device_ids(self.mesh)
        np.testing.assert_array_equal(np.asarray(dev), np.arange(C.NDEV))
        self.assertEqual(dev.sharding.shard_shape(dev.shape), (1,))


if __name__ == "__main__":
    unittest.main()
