"""SGLANG_TPU_PALLAS_FORI_NO_REMAINDER (env_override.apply_pallas_fori_no_remainder).

The patch re-builds JAX's Pallas ``_lower_jaxpr_to_for_loop`` so a dynamic-bound
``fori_loop`` with ``unroll=1`` no longer emits its zero-trip remainder loop.
Checked through the public entry: off leaves JAX untouched; on shrinks the
exported Mosaic body of a dynamic-bound loop (CPU export for TPU7x); a changed
JAX source is logged and left alone; on a TPU the results are bit-identical.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

import contextlib
import functools
import os
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.pallas.mosaic import lowering
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang.test.test_utils import CustomTestCase
from sglang_tpu import env_override
from sglang_tpu.env_override import (
    apply_pallas_fori_no_remainder,
    apply_tpu_env_overrides,
)
from sglang_tpu.envs import envs as tpu_envs


def _dynamic_loop_kernel(n_ref, x_ref, o_ref, *, unroll=1, static_trips=None):
    def body(i, acc):
        return acc + x_ref[...] * i.astype(jnp.float32)

    upper = static_trips if static_trips is not None else n_ref[0]
    o_ref[...] = jax.lax.fori_loop(
        0, upper, body, jnp.zeros_like(x_ref[...]), unroll=unroll
    )


def _call(n, x, unroll=1, static_trips=None):
    return pl.pallas_call(
        functools.partial(
            _dynamic_loop_kernel, unroll=unroll, static_trips=static_trips
        ),
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.SMEM),
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
    )(n, x)


@contextlib.contextmanager
def _tpu7x_info():
    """TPU7x Pallas metadata for exporting on a host without a TPU (as
    pallas_export.tpu_info_for_cpu_export does from the attached device)."""
    from jax._src import tpu_info as core_tpu_info
    from jax._src.pallas.mosaic import tpu_info

    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    patched = {
        "get_tpu_info": lambda: info,
        "get_device_kind": lambda: "TPU7x",
        "is_tpu_device": lambda: True,
    }
    modules = (tpu_info, core_tpu_info)
    saved = [{name: getattr(m, name) for name in patched} for m in modules]
    public = pltpu.get_tpu_info
    pltpu.get_tpu_info = patched["get_tpu_info"]
    for m in modules:
        for name, value in patched.items():
            setattr(m, name, value)
    try:
        yield
    finally:
        pltpu.get_tpu_info = public
        for m, old in zip(modules, saved):
            for name, value in old.items():
                setattr(m, name, value)


def _exported_mosaic_bytes() -> int:
    """Size of the TPU7x module exported on this host (no device needed)."""
    jax.clear_caches()
    with _tpu7x_info():
        exported = jax.export.export(
            jax.jit(lambda n, x: _call(n, x)), platforms=["tpu"]
        )(
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((8, 128), jnp.float32),
        )
    return len(exported.mlir_module_serialized)


def _has_core_tpu_info() -> bool:
    """JAX >= 0.11 has jax._src.tpu_info (the TPU7x metadata the export patches)."""
    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        return False
    return True


def _on_tpu() -> bool:
    try:
        return jax.devices()[0].platform == "tpu"
    except RuntimeError:
        return False


def _test_only_decorator(fn):
    return fn


@_test_only_decorator
def _decorated_stand_in(unroll, has_dynamic_remainder):
    """Has the needle, but its decorator exists only in this module: re-building
    it inside JAX's lowering namespace raises NameError."""
    if unroll > 1:
        return 0
    elif has_dynamic_remainder:
        return 1
    return 2


class PallasForiNoRemainderTest(CustomTestCase):
    def setUp(self):
        if getattr(lowering, "_sglang_tpu_fori_no_remainder", False):
            self.skipTest("lowering already patched in this process")
        self._original = lowering._lower_jaxpr_to_for_loop
        self._flag = getattr(lowering, "_sglang_tpu_fori_no_remainder", None)
        lowering.__dict__.pop("_sglang_tpu_fori_no_remainder", None)

    def tearDown(self):
        lowering._lower_jaxpr_to_for_loop = self._original
        lowering.__dict__.pop("_sglang_tpu_fori_no_remainder", None)
        lowering.__dict__.pop("_sglang_tpu_fori_failed", None)
        if self._flag is not None:
            lowering._sglang_tpu_fori_no_remainder = self._flag
        jax.clear_caches()

    def test_off_leaves_jax_untouched(self):
        with tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.override(False):
            with mock.patch.dict(os.environ):  # the entry also appends LIBTPU flags
                apply_tpu_env_overrides()
        self.assertIs(lowering._lower_jaxpr_to_for_loop, self._original)
        self.assertFalse(getattr(lowering, "_sglang_tpu_fori_no_remainder", False))

    @unittest.skipUnless(_has_core_tpu_info(), "needs jax._src.tpu_info (JAX >= 0.11)")
    def test_on_drops_the_remainder_loop(self):
        before = _exported_mosaic_bytes()
        with tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.override(True):
            with mock.patch.dict(os.environ):
                apply_tpu_env_overrides()  # the serving entry engages it
            # Checked before any direct call, which would install it itself.
            self.assertIsNot(lowering._lower_jaxpr_to_for_loop, self._original)
            self.assertTrue(lowering._sglang_tpu_fori_no_remainder)
            patched = lowering._lower_jaxpr_to_for_loop
            self.assertTrue(apply_pallas_fori_no_remainder())  # idempotent
            self.assertIs(lowering._lower_jaxpr_to_for_loop, patched)
        after = _exported_mosaic_bytes()
        # One copy of the loop body fewer: the module must shrink.
        self.assertLess(after, before)

    def test_changed_jax_source_is_left_alone(self):
        def _lower_jaxpr_to_for_loop(*args, **kwargs):  # no needle in this source
            return self._original(*args, **kwargs)

        lowering._lower_jaxpr_to_for_loop = _lower_jaxpr_to_for_loop
        with tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.override(True):
            with self.assertLogs(env_override.logger, level="INFO") as logs:
                self.assertFalse(apply_pallas_fori_no_remainder())
            # Decided once: a repeat call returns the same answer without logging.
            with self.assertNoLogs(env_override.logger, level="INFO"):
                self.assertFalse(apply_pallas_fori_no_remainder())
        self.assertIs(lowering._lower_jaxpr_to_for_loop, _lower_jaxpr_to_for_loop)
        self.assertTrue(any("used=False" in line for line in logs.output))

    def test_rebuild_failure_is_logged_not_raised(self):
        lowering._lower_jaxpr_to_for_loop = _decorated_stand_in
        with tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.override(True):
            with self.assertLogs(env_override.logger, level="INFO") as logs:
                self.assertFalse(apply_pallas_fori_no_remainder())
        self.assertIs(lowering._lower_jaxpr_to_for_loop, _decorated_stand_in)
        self.assertFalse(getattr(lowering, "_sglang_tpu_fori_no_remainder", False))
        self.assertTrue(
            any("used=False" in line and "NameError" in line for line in logs.output)
        )

    @unittest.skipUnless(_on_tpu(), "needs a TPU device")
    def test_results_bit_identical_on_tpu(self):
        x = jnp.asarray(np.random.default_rng(0).normal(size=(8, 128)), jnp.float32)
        # Dynamic bounds allow unroll=1/None; unroll=2 requires static bounds
        # in JAX >= 0.11 and still exercises the unroll > 1 lowering branch.
        cases = (
            (37, 1, None),
            (0, 1, None),
            (37, None, None),
            (37, 2, 37),
        )
        call = jax.jit(_call, static_argnums=(2, 3))

        def run():
            jax.clear_caches()
            return [
                np.asarray(call(jnp.array([n], jnp.int32), x, u, s))
                for n, u, s in cases
            ]

        off = run()
        with tpu_envs.SGLANG_TPU_PALLAS_FORI_NO_REMAINDER.override(True):
            self.assertTrue(apply_pallas_fori_no_remainder())
            on = run()
        for (n, u, s), a, b in zip(cases, off, on):
            with self.subTest(trips=n, unroll=u, static_trips=s):
                np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
                np.testing.assert_allclose(
                    b, np.asarray(x) * (n * (n - 1) / 2), rtol=1e-5
                )


if __name__ == "__main__":
    unittest.main()
