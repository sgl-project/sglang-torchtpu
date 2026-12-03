"""SGLANG_TPU_DSV41_MHC_SIX_ROWS: which seams run unpadded, and that the traced
shifted mHC boundary and G-B-lite boundary drop every XLA pad while keeping the
logical output shapes (device bitwise checks are TPU tests)."""

import importlib.util
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

_HAS_JAX = importlib.util.find_spec("jax") is not None


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class SixRowsModeTest(CustomTestCase):
    def test_predicate(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

        with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(False):
            self.assertFalse(k.six_rows_mode(6))
        with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True):
            self.assertEqual(k.SIX_ROWS_VALIDATED, frozenset({6, 12, 18, 24}))
            for rows in (6, 12, 18, 24):
                self.assertTrue(k.six_rows_mode(rows), rows)
            # Only the device-validated counts run unpadded; the rest (other
            # eligible-looking evens included) keep the padded path.
            for rows in (0, 2, 5, 8, 14, 16, 30, 32, 40, 48, 96, 126, 128, 130):
                self.assertFalse(k.six_rows_mode(rows), rows)

    def test_engagement_logged_once_per_path_and_rows(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

        k._SIX_ROWS_LOGGED.clear()
        with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True):
            with self.assertLogs(k.__name__, level="INFO") as logs:
                k.six_rows_mode(6, "boundary_qa_rope")
                k.six_rows_mode(6, "boundary_qa_rope")
                k.six_rows_mode(8, "shifted")
        self.assertEqual(
            logs.output,
            [
                f"INFO:{k.__name__}:[dsv41][mhc_six_rows] path=boundary_qa_rope rows=6 used=True",
                f"INFO:{k.__name__}:[dsv41][mhc_six_rows] path=shifted rows=8 used=False",
            ],
        )


def _traced(fn, args, six):
    import jax

    from sglang_tpu import pallas_export as pe

    with (
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(six),
        pe.tpu_info_for_cpu_export(),
    ):
        jaxpr = jax.make_jaxpr(fn)(*args)
    return jaxpr


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class SixRowsTraceTest(CustomTestCase):
    def setUp(self):
        try:
            from jax._src import tpu_info  # noqa: F401  (JAX >= 0.11)
        except ImportError:
            self.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")
        from unittest import mock

        from sglang_tpu import pallas_export as pe

        patcher = mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _args(self, t, qa=False):
        import jax
        import jax.numpy as jnp

        s = jax.ShapeDtypeStruct
        base = (
            s((t, 5120), jnp.bfloat16),
            s((t, 20480), jnp.bfloat16),
            s((t, 4), jnp.float32),
            s((t, 4, 4), jnp.float32),
            s((20480, 128), jnp.bfloat16),
            s((3,), jnp.float32),
            s((24,), jnp.float32),
            s((t, 4), jnp.float32),
            s((5120,), jnp.bfloat16),
        )
        if not qa:
            return base
        return base + (
            s((5120, 1792), jnp.float8_e4m3fn),
            s((1792,), jnp.float32),
            s((1280,), jnp.float32),
            s((512,), jnp.float32),
        )

    def _check(self, make_fn, qa):
        # A fresh callable per trace: JAX caches traces by function identity,
        # and the env flag is read at trace time.
        for t in (6, 12, 18, 24):
            padded = -(-t // 16) * 16
            off = str(_traced(make_fn(), self._args(t, qa), False))
            on = str(_traced(make_fn(), self._args(t, qa), True))
            # Off: the kernel reads 16-padded activations; on: the unpadded rows.
            self.assertIn(f"Ref<hbm>{{bf16[{padded},5120]}}", off, t)
            self.assertNotIn(f"Ref<hbm>{{bf16[{t},5120]}}", off, t)
            self.assertIn(f"Ref<hbm>{{bf16[{t},5120]}}", on, t)
            self.assertLess(on.count("pad["), off.count("pad["), t)

    def test_shifted_boundary(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

        self._check(
            lambda: lambda *a: k._shifted_jax(*a, 1e-20, 1e-6, 20, 1e-6), qa=False
        )

    def test_boundary_qa(self):
        from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa

        self._check(
            lambda: lambda *a: qa._boundary_qa(*a, 1e-20, 1e-6, 20, 1e-6, 1280, 1e-20),
            qa=True,
        )


if __name__ == "__main__":
    unittest.main()
