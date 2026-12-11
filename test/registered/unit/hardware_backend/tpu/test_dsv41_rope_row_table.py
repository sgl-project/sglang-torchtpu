"""Over a lane-packed table the dsv4 rope kernels copy the batch's pre-gathered
cos/sin rows as one block per tile, with no positions operand. On CPU, in TPU
interpret mode: rope (forward and inverse), qnorm_rope and rope_quant give the
bits of the plain-table path (per-token row copies by position) for 1-tile and
multi-tile batches; only the plain table's kernel call reads positions."""

import os
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

ROTARY_DIM, HEAD_DIM, MAX_POS = 64, 512, 4096


def _cos_sin_cache(max_position, rotary_dim):
    import numpy as np

    inv_freq = 1.0 / (10000 ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    freqs = np.outer(np.arange(max_position), inv_freq)
    return np.concatenate([np.cos(freqs), np.sin(freqs)], axis=-1).astype(np.float32)


def _pallas_calls(jaxpr):
    """pallas_call equations, searching nested jaxprs but not kernel bodies."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pallas_call":
            found.append(eqn)
            continue
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else (value,):
                inner = getattr(sub, "jaxpr", None)
                if inner is not None:
                    found += _pallas_calls(getattr(inner, "jaxpr", inner))
    return found


class RopeRowTableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    def _interpret(self):
        import contextlib

        import jax
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        cpu = jax.devices("cpu")[0]
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        stack = contextlib.ExitStack()
        stack.enter_context(jax.default_device(cpu))
        stack.enter_context(use_abstract_mesh(mesh))
        stack.enter_context(pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()))
        return stack

    def _calls(self, num_tokens, table):
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.dsv4.rope import qnorm_rope, rope, rope_quant

        rng = np.random.default_rng(num_tokens)
        positions = rng.integers(0, MAX_POS, size=(num_tokens,))
        positions[: min(4, num_tokens)] = (0, 1, MAX_POS - 2, MAX_POS - 1)[
            : min(4, num_tokens)
        ]
        positions = jnp.asarray(positions.astype(np.int32))
        x3 = rng.normal(size=(num_tokens, 8, HEAD_DIM)).astype(jnp.bfloat16)
        x2 = rng.normal(size=(num_tokens, HEAD_DIM)).astype(jnp.bfloat16)
        xq = rng.normal(size=(num_tokens, 8, 128)).astype(jnp.bfloat16)
        return {
            "rope3": lambda: rope(jnp.asarray(x3), positions, table),
            "rope2": lambda: rope(jnp.asarray(x2), positions, table),
            "rope_inv": lambda: rope(jnp.asarray(x3), positions, table, inverse=True),
            "qnorm": lambda: qnorm_rope(jnp.asarray(x3), positions, table),
            "quant": lambda: rope_quant(jnp.asarray(xq), positions, table),
        }

    def _run(self, num_tokens, table):
        import jax
        import numpy as np

        with self._interpret():
            out = {}
            for name, call in self._calls(num_tokens, table).items():
                out[name] = [np.asarray(a) for a in jax.tree.leaves(call())]
        return out

    def test_bitwise_equal_to_the_plain_table(self):
        import jax.numpy as jnp
        import numpy as np

        plain = _cos_sin_cache(MAX_POS, ROTARY_DIM)
        lanes = jnp.asarray(plain.reshape(-1, 2 * ROTARY_DIM))
        plain = jnp.asarray(plain)
        for num_tokens in (6, 8, 48, 384):
            with self.subTest(tokens=num_tokens):
                off = self._run(num_tokens, plain)
                on = self._run(num_tokens, lanes)
                for name in off:
                    for a, b in zip(off[name], on[name], strict=True):
                        self.assertEqual(a.dtype, b.dtype, name)
                        np.testing.assert_array_equal(
                            a.view(np.uint8), b.view(np.uint8), err_msg=name
                        )

    def test_program_drops_positions_only_for_a_lane_table(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.dsv4.rope import rope

        plain = _cos_sin_cache(MAX_POS, ROTARY_DIM)
        lanes = jnp.asarray(plain.reshape(-1, 2 * ROTARY_DIM))
        plain = jnp.asarray(plain)
        x = jnp.zeros((6, 8, HEAD_DIM), jnp.bfloat16)
        positions = jnp.arange(6, dtype=jnp.int32)
        for table, lane in ((lanes, True), (plain, False)):
            with self.subTest(lane=lane), self._interpret():
                closed = jax.make_jaxpr(rope)(x, positions, table)
                calls = _pallas_calls(closed.jaxpr)
                self.assertEqual(len(calls), 1)
                # positions (scalar prefetch), x, table -- or x, table only.
                self.assertEqual(len(calls[0].invars), 2 if lane else 3, lane)


if __name__ == "__main__":
    unittest.main()
