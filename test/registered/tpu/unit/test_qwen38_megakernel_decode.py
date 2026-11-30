# SPDX-License-Identifier: Apache-2.0
"""Qwen3.8 MTP (k = 3) decode step on one tpu7x 2x2x1 host (8 TensorCores): B = 8 sequences
through one layer period (3 GDN + 1 QSA) plus the drafter, on N(0, 0.02) weights and random
caches and states, greedy acceptance. Outputs are finite and in range, bitwise repeatable, and a
step past the slot poisons them. Numerics against the plain-JAX reference are checked by the
anvil recipes.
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
from sglang_tpu.qwen38_megakernel.decode.spep import layout as D
from sglang_tpu.qwen38_megakernel.decode.spep import program as T

_LAYERS = C.QSA_EVERY
_BATCH = 8
_MAX_LEN = 16384
_CTX = 4096
_MOE_SCALES = ("w13_s", "w2_s")  # fp8 per-channel scales
_FULL_STEP = jax.jit(ops.full_step, static_argnums=9)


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
    tail = _normal(ops.tail_weight_specs(mesh, canonical=True), jax.random.key(1), 0.02)
    for moe in (w["moe"], tail["mtp"]["moe"]):
        for k in _MOE_SCALES:
            s = moe[k]
            moe[k] = jax.jit(
                lambda: jnp.full(s.shape, 0.02 / 16, s.dtype), out_shardings=s.sharding
            )()
    w["moe"] = layout.place_moe(w["moe"], layout.weight_specs(mesh, _LAYERS)["moe"])
    tail["mtp"]["moe"] = layout.place_moe(
        tail["mtp"]["moe"], ops.tail_weight_specs(mesh)["mtp"]["moe"]
    )
    return w, tail


@unittest.skipUnless(
    len(jax.devices()) == C.NDEV, f"needs one tpu7x 2x2x1 host ({C.NDEV} cores)"
)
class TestQwen38MegakernelDecode(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        mesh = cls.mesh = ops.dcp_mesh(jax.devices())
        rep, own = NamedSharding(mesh, P()), NamedSharding(mesh, P(layout.AX))
        cls.weights, cls.tail = _weights(mesh)
        specs = {
            **ops.decode_state_specs(mesh, _BATCH, _MAX_LEN, _LAYERS),
            **ops.tail_state_specs(mesh, _BATCH, _MAX_LEN),
        }
        cls.state = _normal(specs, jax.random.key(2), 0.05)
        rng = np.random.default_rng(3)
        row = np.arange(_BATCH, dtype=np.int32)
        cls.ids = jax.device_put(
            rng.integers(0, C.VOCAB, (_BATCH, D.VERIFY), dtype=np.int32), rep
        )
        cls.ple_e = jax.device_put(
            (rng.standard_normal((_BATCH * D.VERIFY, C.H)) * 0.02).astype(jnp.bfloat16),
            own,
        )
        cls.ctx = _CTX + row % C.COMPRESS
        cls.n_acc = jax.device_put(1 + (3 * row) % D.VERIFY, own)
        cls.accept_u = jax.device_put(rng.random((_BATCH, T.K), dtype=np.float32), rep)
        cls.dev = ops.device_ids(mesh)
        cls.live = jax.device_put(np.ones(_BATCH, bool), own)

    def _run(self, ctx):
        with jax.set_mesh(self.mesh):
            out, st = _FULL_STEP(
                self.weights,
                self.tail,
                self.state,
                self.ids,
                self.ple_e,
                jax.device_put(ctx, NamedSharding(self.mesh, P(layout.AX))),
                self.n_acc,
                self.accept_u,
                None,
                True,
                dev=self.dev,
                live=self.live,
            )
        return [np.asarray(a.astype(jnp.float32)) for a in out], st

    def test_step_is_in_range_and_repeatable(self):
        out1, st1 = self._run(self.ctx)
        out2, st2 = self._run(self.ctx)
        h, top, tokens, n_acc, draft_top = out1
        self.assertEqual(h.shape[0], _BATCH * D.VERIFY)
        for a in (h, top, draft_top):
            self.assertTrue(np.isfinite(a).all())
        self.assertTrue(((tokens >= 0) & (tokens < C.VOCAB)).all())
        self.assertTrue(((n_acc >= 1) & (n_acc <= D.VERIFY)).all())
        for a, b in zip(out1, out2):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(jax.tree.leaves(st1), jax.tree.leaves(st2)):
            np.testing.assert_array_equal(
                np.asarray(a.astype(jnp.float32)), np.asarray(b.astype(jnp.float32))
            )

    def test_step_past_the_slot_poisons_outputs(self):
        out, _ = self._run(self.ctx + _MAX_LEN)
        h, _, tokens, n_acc, _ = out
        self.assertTrue(np.isnan(h).all())
        self.assertTrue((tokens == -1).all())
        self.assertTrue((n_acc == -1).all())


if __name__ == "__main__":
    unittest.main()
