# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 prefill program on one tpu7x 2x2x1 host (8 TensorCores): one 8k chunk through one layer
period (3 GDN + 1 QSA) on N(0, 0.02) weights and random caches. The output is finite, bitwise
repeatable (the MoE and GDN kernels push rows between devices), and a misaligned traced chunk
start poisons it. Numerics against the plain-JAX reference are checked by the anvil recipes.
"""

import os
import sys
import unittest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=300, suite="nightly-tpu-4-v7", nightly=True, chips=4)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.qwen38_megakernel import ops
from sglang_tpu.qwen38_megakernel.common import config as C
from sglang_tpu.qwen38_megakernel.common import layout

_LAYERS = C.QSA_EVERY
_TOKENS = 8192
_MAX_LEN = 4 * _TOKENS
_MOE_SCALES = ("w13_s", "w2_s")  # fp8 per-channel scales
_PREFILL = jax.jit(ops.prefill)


def _normal(specs, key, scale):
    leaves, tree = jax.tree.flatten(specs)

    def make(key):
        keys = jax.random.split(key, len(leaves))
        return [
            (jax.random.normal(k, s.shape, jnp.float32) * scale).astype(s.dtype)
            for k, s in zip(keys, leaves)
        ]

    out = jax.jit(make, out_shardings=[s.format for s in leaves])(key)
    return jax.tree.unflatten(tree, out)


def _weights(mesh):
    w = _normal(
        layout.weight_specs(mesh, _LAYERS, canonical=True), jax.random.key(0), 0.02
    )
    for k in _MOE_SCALES:
        s = w["moe"][k]
        w["moe"][k] = jax.jit(
            lambda: jnp.full(s.shape, 0.02 / 16, s.dtype), out_shardings=s.sharding
        )()
    w["moe"] = layout.place_moe(w["moe"], layout.weight_specs(mesh, _LAYERS)["moe"])
    return w


@unittest.skipUnless(
    len(jax.devices()) == C.NDEV, f"needs one tpu7x 2x2x1 host ({C.NDEV} cores)"
)
class TestQwen38MegakernelPrefill(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.mesh = ops.dcp_mesh(jax.devices())
        rep = NamedSharding(cls.mesh, P())
        cls.weights = _weights(cls.mesh)
        cls.state = _normal(
            ops.state_specs(cls.mesh, _MAX_LEN, _LAYERS), jax.random.key(1), 0.05
        )
        cls.ids = jax.device_put(
            (np.arange(_TOKENS, dtype=np.int32) * 7919) % C.VOCAB, rep
        )
        cls.ple_e = jax.device_put(
            (np.random.default_rng(2).standard_normal((_TOKENS, C.H)) * 0.02).astype(
                jnp.bfloat16
            ),
            rep,
        )

    def _run(self, c0):
        with jax.set_mesh(self.mesh):
            h, st = _PREFILL(
                self.weights, self.state, self.ids, self.ple_e, jnp.int32(c0)
            )
        return np.asarray(h.astype(jnp.float32)), st

    def test_chunk_is_finite_and_repeatable(self):
        c0 = _TOKENS
        h1, st1 = self._run(c0)
        h2, st2 = self._run(c0)
        self.assertEqual(h1.shape[0], _TOKENS)
        self.assertTrue(np.isfinite(h1).all())
        self.assertGreater(float(np.abs(h1).max()), 0.0)
        np.testing.assert_array_equal(h1, h2)
        for a, b in zip(jax.tree.leaves(st1), jax.tree.leaves(st2)):
            np.testing.assert_array_equal(
                np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
            )

    def test_misaligned_start_poisons_output(self):
        h, _ = self._run(layout.CHUNK_ALIGN // 2)
        self.assertTrue(np.isnan(h).all())


if __name__ == "__main__":
    unittest.main()
