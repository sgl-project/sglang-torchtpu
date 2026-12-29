"""Host-only checks of the Qwen3.8 megakernel layouts and input guards (CPU jax, 8 host devices)."""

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
from jax.sharding import PartitionSpec as P

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.qwen38_megakernel import ops
from sglang_tpu.qwen38_megakernel.common import config as C
from sglang_tpu.qwen38_megakernel.common import layout
from sglang_tpu.qwen38_megakernel.prefill.spep import program

_MAX_LEN = 16384
_TOKENS = 8192


def _divides(s: jax.ShapeDtypeStruct) -> bool:
    shard = s.sharding.shard_shape(s.shape)
    return all(n % m == 0 for n, m in zip(s.shape, shard))


class TestQwen38MegakernelLayout(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = ops.dcp_mesh(jax.devices())

    def test_qsa_every_fourth_layer(self):
        self.assertEqual(C.QSA_LAYERS, tuple(range(3, C.LAYERS, 4)))
        self.assertEqual(layout.n_types(C.LAYERS), (12, 36))
        self.assertEqual(layout.n_types(4), (1, 3))

    def test_prefill_specs_shard_evenly(self):
        for tree in (
            ops.weight_specs(self.mesh, C.LAYERS),
            ops.state_specs(self.mesh, _MAX_LEN, C.LAYERS),
        ):
            leaves = jax.tree.leaves(tree)
            self.assertTrue(leaves)
            for s in leaves:
                self.assertIsInstance(s, jax.ShapeDtypeStruct)
                self.assertTrue(_divides(s), s)
        specs = ops.weight_specs(None, C.LAYERS)
        self.assertTrue(
            all(
                isinstance(s, P)
                for s in jax.tree.leaves(specs, is_leaf=lambda x: isinstance(x, P))
            )
        )

    def test_state_specs_size_caches_by_max_len(self):
        st = ops.state_specs(self.mesh, _MAX_LEN, C.LAYERS)
        self.assertEqual(st["kv"].shape[2] * layout.SP_PAGE, _MAX_LEN)
        self.assertEqual(st["kv"].shape[0], C.N_QSA)
        self.assertEqual(st["gdn_ssm"].shape[0], C.N_GDN)
        with self.assertRaises(ValueError):
            ops.state_specs(self.mesh, _MAX_LEN + 4, C.LAYERS)

    def test_check_chunk_static(self):
        align = ops.token_align()
        self.assertIsNone(layout.check_chunk(0, _TOKENS, _MAX_LEN))
        self.assertIsNone(layout.check_chunk(_MAX_LEN - _TOKENS, _TOKENS, _MAX_LEN))
        for c0, tokens in (
            (0, _TOKENS + align // 2),
            (layout.CHUNK_ALIGN // 2, _TOKENS),
            (-layout.CHUNK_ALIGN, _TOKENS),
            (_MAX_LEN - _TOKENS + layout.CHUNK_ALIGN, _TOKENS),
        ):
            with self.assertRaises(ValueError, msg=(c0, tokens)):
                layout.check_chunk(c0, tokens, _MAX_LEN)

    def test_check_chunk_traced_flags_bad_starts(self):
        flag = jax.jit(lambda c0: layout.check_chunk(c0, _TOKENS, _MAX_LEN))
        self.assertFalse(bool(flag(jnp.int32(0))))
        self.assertTrue(bool(flag(jnp.int32(layout.CHUNK_ALIGN // 2))))
        self.assertTrue(bool(flag(jnp.int32(_MAX_LEN))))

    def test_bad_flag_poisons_output(self):
        x = jnp.ones((2, 3), C.BF16)
        self.assertIsNone(layout.any_bad(None, None))
        self.assertTrue(bool(jnp.all(layout.poison(x, None) == x)))
        bad = layout.any_bad(None, jnp.bool_(False), jnp.bool_(True))
        self.assertTrue(bool(jnp.all(jnp.isnan(layout.poison(x, bad)))))
        with self.assertRaises(ValueError):
            layout.check_ids(jnp.array([0, C.VOCAB], jnp.int32))

    def test_geometry_guard(self):
        program._check_geometry(C.LAYERS, C.E, _TOKENS)
        with self.assertRaises(ValueError):
            program._check_geometry(C.QSA_EVERY - 1, C.E, _TOKENS)
        with self.assertRaises(ValueError):
            program._check_geometry(C.LAYERS, C.E + 4, _TOKENS)


if __name__ == "__main__":
    unittest.main()
