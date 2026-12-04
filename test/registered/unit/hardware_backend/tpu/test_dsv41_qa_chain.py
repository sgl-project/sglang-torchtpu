"""The DSV4.1 qa_chain kernel (interpret mode) matches the XLA chain it replaces."""

import contextlib
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.dsv4.rope import cos_sin_rows
from sglang_tpu.models.deepseek_v41.kernels.qa_chain import (
    qa_chain,
    qa_chain_reference,
    supports,
)

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

K, Q_RANK, KV_DIM, ROPE = 5120, 1280, 512, 64
EPS = 1e-20


def _inputs(tokens, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 6)
    x = (jax.random.normal(keys[0], (tokens, K)) * 2).astype(jnp.bfloat16)
    # Clipped to the FP8 E4M3 range: an out-of-range cast is NaN (no inf), and
    # one NaN weight makes every output NaN, which equal-NaN comparisons pass.
    w = jnp.clip(
        jax.random.normal(keys[1], (K, Q_RANK + KV_DIM)) * 100, -448, 448
    ).astype(jnp.float8_e4m3fn)
    ws = jax.random.uniform(keys[2], (Q_RANK + KV_DIM,), minval=1e-4, maxval=1e-3)
    qn = (1 + 0.1 * jax.random.normal(keys[3], (Q_RANK,))).astype(jnp.bfloat16)
    kvn = (1 + 0.1 * jax.random.normal(keys[4], (KV_DIM,))).astype(jnp.bfloat16)
    max_pos = 4097
    freqs = jax.random.uniform(keys[5], (max_pos, ROPE), minval=-1, maxval=1)
    positions = jnp.asarray(
        np.random.RandomState(seed).randint(0, max_pos, tokens), jnp.int32
    )
    cs = cos_sin_rows(freqs, positions)
    return x, w, ws, qn, kvn, cs


@contextlib.contextmanager
def _tpu7x_interpret():
    """A TPU7x Pallas kernel interpreted on the CPU, on either JAX: newer JAX
    targets the chip through an AbstractMesh (the device kind is otherwise
    "cpu" and rejected), older JAX through a patched get_tpu_info."""
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
    except ImportError:
        AbstractDevice = None
    with contextlib.ExitStack() as stack:
        if AbstractDevice is not None:
            mesh = AbstractMesh(
                (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
            )
            stack.enter_context(jax.default_device(jax.devices("cpu")[0]))
            stack.enter_context(use_abstract_mesh(mesh))
            stack.enter_context(pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()))
        else:
            from jax._src.pallas.mosaic import tpu_info

            info = tpu_info.get_tpu_info_for_chip(
                tpu_info.chip_version_from_device_kind("TPU7x"), 1
            )
            saved = pltpu.get_tpu_info, tpu_info.get_tpu_info
            pltpu.get_tpu_info = tpu_info.get_tpu_info = lambda: info
            stack.callback(
                lambda: (
                    setattr(pltpu, "get_tpu_info", saved[0])
                    or setattr(tpu_info, "get_tpu_info", saved[1])
                )
            )
            stack.enter_context(pltpu.force_tpu_interpret_mode())
        yield


class QaChainTest(unittest.TestCase):
    def test_supports_dsv41_shapes(self):
        for tokens in (6, 16, 48, 80, 128):
            self.assertTrue(supports(tokens, K, Q_RANK + KV_DIM, Q_RANK, ROPE))
        self.assertFalse(supports(129, K, Q_RANK + KV_DIM, Q_RANK, ROPE))

    def test_matches_xla_chain(self):
        for tokens in (6, 16, 48):
            with self.subTest(tokens=tokens):
                args = _inputs(tokens, seed=tokens)
                q, kv = qa_chain(*args, q_rank=Q_RANK, eps=EPS, interpret=True)
                q_ref, kv_ref = qa_chain_reference(*args, q_rank=Q_RANK, eps=EPS)
                self.assertEqual(q.shape, (tokens, Q_RANK))
                self.assertEqual(kv.shape, (tokens, KV_DIM))
                self.assertTrue(np.isfinite(np.asarray(q, np.float32)).all())
                self.assertTrue(np.isfinite(np.asarray(kv, np.float32)).all())
                np.testing.assert_array_equal(
                    np.asarray(q, np.float32), np.asarray(q_ref, np.float32)
                )
                np.testing.assert_array_equal(
                    np.asarray(kv, np.float32), np.asarray(kv_ref, np.float32)
                )

    def test_epilogue_rope_matches_the_rope_kernel(self):
        """SGLANG_TPU_DSV41_QA_KV_ROPE: kv RoPE'd in the chain equals the chain's
        unroped kv through the standalone RoPE kernel (the call it replaces), on a
        lane-packed table, bitwise."""
        from sglang_tpu.dsv4.rope import rope

        for tokens in (6, 16):
            with self.subTest(tokens=tokens):
                x, w, ws, qn, kvn, _ = _inputs(tokens, seed=100 + tokens)
                lane = jax.random.uniform(
                    jax.random.PRNGKey(tokens), (2049, 128), minval=-1, maxval=1
                )
                positions = jnp.asarray(
                    np.random.RandomState(tokens).randint(0, 4098, tokens), jnp.int32
                )
                rows = cos_sin_rows(lane, positions)
                _, kv_roped = qa_chain(
                    x, w, ws, qn, kvn, rows, q_rank=Q_RANK, eps=EPS, interpret=True
                )
                # The identity rotation (cos 1, sin 0) leaves the bf16 normed kv as is.
                identity = jnp.concatenate(
                    (jnp.ones((tokens, ROPE // 2)), jnp.zeros((tokens, ROPE // 2))), 1
                ).astype(rows.dtype)
                _, kv = qa_chain(
                    x, w, ws, qn, kvn, identity, q_rank=Q_RANK, eps=EPS, interpret=True
                )
                kv_np = np.asarray(kv)  # rope() donates its input
                self.assertTrue(np.isfinite(np.asarray(kv_roped, np.float32)).all())
                with _tpu7x_interpret():
                    want = rope(kv, positions, lane)
                np.testing.assert_array_equal(
                    np.asarray(kv_roped, np.float32), np.asarray(want, np.float32)
                )
                # Control: the RoPE changes kv (the comparison is not vacuous).
                self.assertFalse(np.array_equal(kv_np, np.asarray(want)))


if __name__ == "__main__":
    unittest.main()
