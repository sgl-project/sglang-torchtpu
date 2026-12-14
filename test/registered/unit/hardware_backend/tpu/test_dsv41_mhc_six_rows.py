"""SGLANG_TPU_DSV41_MHC_SIX_ROWS: which seams run unpadded, and that the traced
shifted mHC boundary and G-B-lite boundary drop every XLA pad while keeping the
logical output shapes (device bitwise checks are TPU tests)."""

import importlib.util
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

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
            # 40 rows only with its own switch.
            with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_40.override(False):
                self.assertFalse(k.six_rows_mode(40))
            with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_40.override(True):
                self.assertTrue(k.six_rows_mode(40))
            # Only the device-validated counts run unpadded; the rest (other
            # eligible-looking evens included) keep the padded path.
            for rows in (0, 2, 5, 8, 14, 16, 30, 32, 38, 42, 48, 80, 96, 126, 128, 130):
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
        for t in (6, 12, 18, 24, 40):
            padded = -(-t // 16) * 16
            with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_40.override(True):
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


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class DecodeVmemSeamModeTest(CustomTestCase):
    def test_predicate_caps_at_64_rows(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

        with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(False):
            self.assertFalse(k.vmem_seam_mode(6))
        with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(True):
            for rows in (6, 12, 16, 24, 48, 64):
                self.assertTrue(k.vmem_seam_mode(rows), rows)
            # 65..128 unpinned without the o-proj headroom was a measured loss.
            for rows in (65, 80, 96, 128, 192):
                self.assertFalse(k.vmem_seam_mode(rows), rows)

    def test_engagement_logged_once_per_path_and_rows(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

        k._VMEM_SEAM_LOGGED.clear()
        with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(True):
            with self.assertLogs(k.__name__, level="INFO") as logs:
                k.vmem_seam_mode(16, "boundary_qa")
                k.vmem_seam_mode(16, "boundary_qa")
                k.vmem_seam_mode(96, "shifted")
        self.assertEqual(
            logs.output,
            [
                f"INFO:{k.__name__}:decode_vmem_seam used=True rows=16 path=boundary_qa",
                f"INFO:{k.__name__}:decode_vmem_seam used=False rows=96 path=shifted",
            ],
        )


def _traced_seam(fn, args, *, six, seam):
    with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(seam):
        return str(_traced(fn, args, six))


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class DecodeVmemSeamTraceTest(SixRowsTraceTest):
    """SGLANG_TPU_DSV41_DECODE_VMEM_SEAM: the seam's x operand is memory space
    ANY with no HBM constraint up to 64 rows; off, and above 64 rows, the traced
    program is the pinned one."""

    def _check(self, make_fn, qa):
        engaged = [(t, six) for t in (6, 12, 24) for six in (False, True)]
        engaged += [(t, False) for t in (16, 48) + (() if qa else (64,))]
        for t, six in engaged:
            rows = t if six else -(-t // 16) * 16
            args = self._args(t, qa)
            off = _traced_seam(make_fn(), args, six=six, seam=False)
            on = _traced_seam(make_fn(), args, six=six, seam=True)
            x_any = f"Ref<any>{{bf16[{rows},5120]}}"
            x_pin = "with_memory_space_constraint[memory_space=hbm] "
            self.assertNotIn(x_any, off, (t, six))
            self.assertIn(x_any, on, (t, six))
            self.assertEqual(on.count(x_pin), off.count(x_pin) - 1, (t, six))
            self.assertNotIn(f"bf16<hbm>[{rows},5120] = with_memory_space", on)
            self.assertIn(f"bf16<hbm>[{rows},5120] = with_memory_space", off)
        # Above the cap (and the qa chain's single-tile 96) nothing changes.
        for t in (65, 96) if not qa else (96,):
            args = self._args(t, qa)
            off = _traced_seam(make_fn(), args, six=False, seam=False)
            on = _traced_seam(make_fn(), args, six=False, seam=True)
            self.assertEqual(on, off, t)
            self.assertNotIn("Ref<any>", on, t)


if __name__ == "__main__":
    unittest.main()
