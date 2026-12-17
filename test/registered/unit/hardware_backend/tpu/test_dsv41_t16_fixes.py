"""CPU tests for SGLANG_TPU_DSV41_MHC_SIX_ROWS_10 (shifted_post_pre_rms.py):
admit 10-row DSpark bs=2 seams under SGLANG_TPU_DSV41_MHC_SIX_ROWS.
"""

import importlib.util
import os
import subprocess
import sys
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_HAS_JAX = importlib.util.find_spec("jax") is not None


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class TestMhcSixRows10(CustomTestCase):
    def test_default_off_and_predicate(self):
        from sglang_tpu.models.deepseek_v41.kernels.mhc import (
            shifted_post_pre_rms as k,
        )

        saved = os.environ.pop("SGLANG_TPU_DSV41_MHC_SIX_ROWS_10", None)
        saved_bundle = os.environ.pop("SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE", None)
        try:
            self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.get())
        finally:
            if saved is not None:
                os.environ["SGLANG_TPU_DSV41_MHC_SIX_ROWS_10"] = saved
            if saved_bundle is not None:
                os.environ["SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE"] = saved_bundle
        self.assertEqual(k.SIX_ROWS_VALIDATED, frozenset({6, 12, 18, 24}))
        with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True):
            with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(False):
                self.assertFalse(k.six_rows_mode(10))
            with tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(True):
                self.assertTrue(k.six_rows_mode(10))
        with (
            tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(False),
            tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(True),
        ):
            self.assertFalse(k.six_rows_mode(10))

    def test_trace_drops_pad_and_flag_off_invariant(self):
        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")
        import jax
        import jax.numpy as jnp

        from sglang_tpu import pallas_export as pe
        from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa
        from sglang_tpu.models.deepseek_v41.kernels.mhc import (
            shifted_post_pre_rms as k,
        )

        s = jax.ShapeDtypeStruct
        t = 10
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
        qa_args = base + (
            s((5120, 1792), jnp.float8_e4m3fn),
            s((1792,), jnp.float32),
            s((1280,), jnp.float32),
            s((512,), jnp.float32),
        )
        with (
            mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x"),
            pe.tpu_info_for_cpu_export(),
        ):
            for name, fn_factory, args in (
                (
                    "shifted",
                    lambda: lambda *a: k._shifted_jax(*a, 1e-20, 1e-6, 20, 1e-6),
                    base,
                ),
                (
                    "boundary_qa",
                    lambda: lambda *a: qa._boundary_qa(
                        *a, 1e-20, 1e-6, 20, 1e-6, 1280, 1e-20
                    ),
                    qa_args,
                ),
            ):
                with (
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(False),
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(False),
                ):
                    base_off = str(jax.make_jaxpr(fn_factory())(*args))
                with (
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(False),
                ):
                    six_only = str(jax.make_jaxpr(fn_factory())(*args))
                with (
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(True),
                ):
                    on = str(jax.make_jaxpr(fn_factory())(*args))
                self.assertEqual(six_only, base_off, f"{name}: flag-off invariance")
                self.assertIn("Ref<hbm>{bf16[16,5120]}", base_off, name)
                self.assertIn("Ref<hbm>{bf16[10,5120]}", on, name)
                self.assertLess(on.count("pad["), base_off.count("pad["), name)

    def test_cpu_interpret_bitwise_and_tpu_export_at_10_rows(self):
        """Pallas CPU interpret check + TPU Mosaic export check at rows=10:
        unpadded 10-row seam is bitwise equal to padding 10 rows to 16 and
        slicing back, and exports cleanly to TPU Mosaic."""
        script = """
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_allow_excess_precision=false"
from unittest import mock
import jax
import jax.numpy as jnp
import numpy as np
from jax._src import config as jax_config
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from sglang_tpu import pallas_export as pe
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

rng = np.random.default_rng(42)
t, m, h = 10, 4, 5120
y = jnp.asarray(rng.standard_normal((t, h)) * 0.2, jnp.bfloat16)
res = jnp.asarray(rng.standard_normal((t, m * h)) * 0.2, jnp.bfloat16)
post = jnp.asarray(rng.uniform(0.1, 1.5, (t, m)), jnp.float32)
comb = jnp.asarray(rng.uniform(0.05, 0.5, (t, m, m)), jnp.float32)
packed = jnp.asarray(rng.standard_normal((m * h, 128)) * 0.05, jnp.bfloat16)
scale = jnp.asarray([0.1, 0.2, 0.3], jnp.float32)
base = jnp.asarray(rng.standard_normal((24,)) * 0.1, jnp.float32)
pre = jnp.asarray(rng.uniform(0.1, 1.0, (t, m)), jnp.float32)
norm_w = jnp.asarray(rng.uniform(0.5, 1.5, (h,)), jnp.bfloat16)

orig_dot = jnp.dot
def _cpu_dot(a, b, *, precision=None, preferred_element_type=None, **kw):
    # XLA CPU Eigen DotThunk lacks native BF16 x BF16 -> F32; widening BF16 to
    # F32 is exact (every BF16 value is representable in F32 with zero rounding).
    if preferred_element_type == jnp.float32 and a.dtype == jnp.bfloat16 and b.dtype == jnp.bfloat16:
        a, b = a.astype(jnp.float32), b.astype(jnp.float32)
    return orig_dot(a, b, precision=precision, preferred_element_type=preferred_element_type, **kw)

def run(six_10: bool):
    pltpu.reset_tpu_interpret_mode_state()
    with (
        mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x"),
        pe.tpu_info_for_cpu_export(),
        pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()),
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True),
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(six_10),
        mock.patch.object(jnp, "dot", _cpu_dot),
        mock.patch.object(pltpu, "with_memory_space_constraint", lambda x, *a, **kw: x),
    ):
        return k._shifted_jax(y, res, post, comb, packed, scale, base, pre, norm_w, 1e-20, 1e-6, 20, 1e-6)

outs_pad = run(False)
outs_10 = run(True)
for idx, (a, b) in enumerate(zip(outs_10, outs_pad, strict=True)):
    a_np, b_np = np.asarray(a), np.asarray(b)
    assert a_np.shape == b_np.shape and a_np.dtype == b_np.dtype, idx
    np.testing.assert_array_equal(a_np.view(np.uint8), b_np.view(np.uint8), err_msg=f"out {idx}")

abstract = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (y, res, post, comb, packed, scale, base, pre, norm_w))
with (
    mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x"),
    pe.tpu_info_for_cpu_export(),
    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(True),
    tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10.override(True),
    jax_config.export_ignore_forward_compatibility(True),
):
    exported = jax.export.export(
        jax.jit(lambda *a: k._shifted_jax(*a, 1e-20, 1e-6, 20, 1e-6)),
        platforms=["tpu"],
    )(*abstract)
    assert "tpu_custom_call" in exported.mlir_module()
print("MHC_SIX_ROWS_10_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-4000:])
        self.assertIn("MHC_SIX_ROWS_10_OK", proc.stdout, proc.stderr[-4000:])


if __name__ == "__main__":
    unittest.main()
