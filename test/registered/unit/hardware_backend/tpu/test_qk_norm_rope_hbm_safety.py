# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for HBM operand placement and interpret-mode parity in qk_norm_rope."""

import contextlib
import importlib.machinery
import importlib.util
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import pallas_export

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)


def _import_qk_norm_rope_jax():
    if importlib.util.find_spec("torch_tpu") is not None:
        from sglang_tpu.qk_norm_rope import _qk_norm_rope_jax

        return _qk_norm_rope_jax

    tt = types.ModuleType("torch_tpu")
    tt.__spec__ = importlib.machinery.ModuleSpec("torch_tpu", None)
    tt_internal = types.ModuleType("torch_tpu._internal")
    tt_pallas = types.ModuleType("torch_tpu._internal.pallas")
    tt_pallas.pallas = SimpleNamespace(jax_op=lambda *a, **kw: None, JaxCallable=object)
    tt._internal = tt_internal
    tt_internal.pallas = tt_pallas
    with mock.patch.dict(
        sys.modules,
        {
            "torch_tpu": tt,
            "torch_tpu._internal": tt_internal,
            "torch_tpu._internal.pallas": tt_pallas,
        },
    ):
        from sglang_tpu.qk_norm_rope import _qk_norm_rope_jax

        return _qk_norm_rope_jax


@contextlib.contextmanager
def _tpu7x_cpu_context():
    import jax

    with (
        mock.patch.object(jax, "default_backend", return_value="tpu"),
        mock.patch.object(
            pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        yield


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestQKNormRopeHbmSafety(CustomTestCase):
    # 300 tokens leave a 44-row tail. With 30 Q and 2 K heads the fetched
    # block is exactly 4096 columns wide, but the QKV row is wider.
    TAIL_CASES = ((300, 16, 2), (300, 12, 1), (300, 30, 2), (300, 12, 2))

    def test_hbm_memory_space_constraint_and_export(self):
        import jax
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        _qk_norm_rope_jax = _import_qk_norm_rope_jax()

        hd = 128
        for tokens, num_q, num_kv in self.TAIL_CASES:
            with self.subTest(tokens=tokens, num_q=num_q, num_kv=num_kv):
                qkv = jax.ShapeDtypeStruct(
                    (tokens, (num_q + 2 * num_kv) * hd), jnp.bfloat16
                )
                cs = jax.ShapeDtypeStruct((tokens, hd), jnp.bfloat16)
                qw = jax.ShapeDtypeStruct((hd,), jnp.bfloat16)
                kw = jax.ShapeDtypeStruct((hd,), jnp.bfloat16)
                jaxpr = jax.make_jaxpr(
                    lambda q_i, c_i, qw_i, kw_i: _qk_norm_rope_jax(
                        q_i, c_i, qw_i, kw_i, 1e-6, num_q, num_kv, hd
                    )
                )(qkv, cs, qw, kw)
                constraint_eqns = [
                    eqn
                    for eqn in jaxpr.jaxpr.eqns
                    if eqn.primitive.name == "with_memory_space_constraint"
                ]
                self.assertEqual(len(constraint_eqns), 2)
                for eqn in constraint_eqns:
                    self.assertEqual(eqn.params.get("memory_space"), pltpu.HBM)

                with (
                    _tpu7x_cpu_context(),
                    jax._src.config.export_ignore_forward_compatibility(True),
                ):
                    exported = jax.export.export(
                        jax.jit(
                            lambda q_i, c_i, qw_i, kw_i: _qk_norm_rope_jax(
                                q_i, c_i, qw_i, kw_i, 1e-6, num_q, num_kv, hd
                            )
                        ),
                        platforms=("tpu",),
                    )(qkv, cs, qw, kw)
                self.assertEqual(exported.out_avals[0].shape, (tokens, num_q * hd))
                self.assertEqual(exported.out_avals[1].shape, (tokens, num_kv * hd))

    def test_interpret_reference_parity(self):
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental import pallas as pl

        _qk_norm_rope_jax = _import_qk_norm_rope_jax()

        orig_pallas_call = pl.pallas_call

        def interpret_pallas_call(*args, **kwargs):
            kwargs["interpret"] = True
            return orig_pallas_call(*args, **kwargs)

        eps = 1e-6
        hd = 128
        half = hd // 2
        for tokens, num_q, num_kv in (*self.TAIL_CASES, (64, 8, 1)):
            with self.subTest(tokens=tokens, num_q=num_q, num_kv=num_kv):
                qkv = jax.random.normal(
                    jax.random.PRNGKey(tokens + num_q),
                    (tokens, (num_q + 2 * num_kv) * hd),
                    dtype=jnp.bfloat16,
                )
                cs = jax.random.normal(
                    jax.random.PRNGKey(tokens + num_q + 1),
                    (tokens, hd),
                    dtype=jnp.bfloat16,
                )
                qw = 1.0 + 0.1 * jax.random.normal(
                    jax.random.PRNGKey(num_q + 2), (hd,), dtype=jnp.bfloat16
                )
                kw = 1.0 + 0.1 * jax.random.normal(
                    jax.random.PRNGKey(num_q + 3), (hd,), dtype=jnp.bfloat16
                )
                with mock.patch(
                    "jax.experimental.pallas.pallas_call",
                    side_effect=interpret_pallas_call,
                ):
                    got_q, got_k = _qk_norm_rope_jax(
                        qkv, cs, qw, kw, eps, num_q, num_kv, hd
                    )
                raw = np.asarray(qkv, dtype=np.float32)
                cs_f = np.asarray(cs, dtype=np.float32)
                cos, sin = cs_f[:, None, :half], cs_f[:, None, half:]
                q_f = raw[:, : num_q * hd].reshape(tokens, num_q, hd)
                k_f = raw[:, num_q * hd : (num_q + num_kv) * hd].reshape(
                    tokens, num_kv, hd
                )
                q_norm = (
                    q_f
                    / np.sqrt((q_f * q_f).mean(-1, keepdims=True) + eps)
                    * np.asarray(qw, dtype=np.float32)
                )
                k_norm = (
                    k_f
                    / np.sqrt((k_f * k_f).mean(-1, keepdims=True) + eps)
                    * np.asarray(kw, dtype=np.float32)
                )
                ref_q = np.concatenate(
                    [
                        q_norm[..., :half] * cos - q_norm[..., half:] * sin,
                        q_norm[..., half:] * cos + q_norm[..., :half] * sin,
                    ],
                    axis=-1,
                ).reshape(tokens, num_q * hd)
                ref_k = np.concatenate(
                    [
                        k_norm[..., :half] * cos - k_norm[..., half:] * sin,
                        k_norm[..., half:] * cos + k_norm[..., :half] * sin,
                    ],
                    axis=-1,
                ).reshape(tokens, num_kv * hd)
                np.testing.assert_allclose(
                    np.asarray(got_q, dtype=np.float32), ref_q, rtol=0.03, atol=0.02
                )
                np.testing.assert_allclose(
                    np.asarray(got_k, dtype=np.float32), ref_k, rtol=0.03, atol=0.02
                )


if __name__ == "__main__":
    unittest.main()
