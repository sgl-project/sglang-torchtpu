"""The mHC boundary's qa overlap schedule (qa weight issued after the input
copies, qa epilogue before the gate projection): both qa boundary paths trace
and lower at every decode bucket, and only the boundary kernel's schedule moves
against the plain schedule. Device bitwise checks live in
test/registered/tpu/unit/test_dsv41_shifted_mhc.py.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import base64
import importlib.util
import json
import os
import re
import sys
import types
import unittest

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_HAS_JAX = importlib.util.find_spec("jax") is not None
ROWS = (6, 12, 24, 48, 96)
# (SIX_ROWS, DECODE_VMEM_SEAM) settings each bucket is lowered under.
SEAM_MODES = ((False, False), (True, True))
EPS = (1e-20, 1e-6, 20, 1e-6)


def _stub_torch_tpu():
    """Stand-in torch_tpu modules for the CPU export when the package is absent;
    returns the names it added."""
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return []
    except ImportError:
        pass
    added = []
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            added.append(name)
    sys.modules["torch_tpu._internal.pallas"].jax_op = None
    return added


def _use_torch_tpu_stub(test):
    """The stub for one test only: a later module's find_spec("torch_tpu") must
    not see it."""
    for name in _stub_torch_tpu():
        test.addCleanup(sys.modules.pop, name, None)


def _args(t, path):
    import jax
    import jax.numpy as jnp

    s = jax.ShapeDtypeStruct
    args = (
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
    if path == "shifted":
        return args
    args += (
        s((5120, 1792), jnp.float8_e4m3fn),
        s((1792,), jnp.float32),
        s((1280,), jnp.float32),
        s((512,), jnp.float32),
    )
    if path == "qa_rope":
        args += (s((t,), jnp.int32), s((4096, 64), jnp.float32))
    return args


def _fn(path):
    """A fresh callable per trace: JAX caches traces by function identity, and
    the flags are read at trace time."""
    from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa
    from sglang_tpu.models.deepseek_v41.kernels.mhc import shifted_post_pre_rms as k

    if path == "shifted":
        return lambda *a: k._shifted_jax(*a, *EPS)
    if path == "qa":
        return lambda *a: qa._boundary_qa(*a, *EPS, 1280, 1e-6)
    return lambda *a: qa._boundary_qa_rope(*a, *EPS, 1280, 1e-6)


def _lowered(path, t, *, six, seam, overlap=True):
    """(jaxpr, Mosaic kernel bodies with the tree root path normalized)."""
    from unittest import mock

    import jax

    import sglang_tpu
    from sglang_tpu import pallas_export as pe
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa

    root = os.path.dirname(os.path.dirname(os.path.abspath(sglang_tpu.__file__)))
    mode = qa._qa_overlap_mode if overlap else (lambda chunks: False)
    with (
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(six),
        tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(seam),
        mock.patch.object(qa, "_qa_overlap_mode", mode),
        pe.tpu_info_for_cpu_export(),
    ):
        args = _args(t, path)
        jaxpr = jax.make_jaxpr(_fn(path))(*args)
        text = (
            jax.jit(_fn(path))
            .trace(*args)
            .lower(lowering_platforms=("tpu",))
            .as_text(debug_info=True)
        )
    bodies = []
    for config in re.findall(
        r'backend_config = "(\{\\22custom_call_config[^"]*)"', text
    ):
        config = re.sub(
            r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), config
        )
        body = base64.b64decode(json.loads(config)["custom_call_config"]["body"])
        bodies.append(body.replace(root.encode(), b"<tree>"))
    return jaxpr, bodies


def _patched_device_kind():
    from unittest import mock

    from sglang_tpu import pallas_export as pe

    return mock.patch.object(pe, "get_pallas_tpu_device_kind", lambda: "TPU7x")


def _needs_jax_011(test):
    try:
        from jax._src import tpu_info  # noqa: F401  (JAX >= 0.11)
    except ImportError:
        test.skipTest("tpu_info_for_cpu_export needs JAX >= 0.11")


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class QaOverlapLoweringTest(unittest.TestCase):
    def setUp(self):
        _needs_jax_011(self)
        _use_torch_tpu_stub(self)
        patcher = _patched_device_kind()
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lowers_every_bucket(self):
        for six, seam in SEAM_MODES:
            for path in ("qa", "qa_rope"):
                for t in ROWS:
                    label = (path, t, six, seam)
                    on = _lowered(path, t, six=six, seam=seam, overlap=True)
                    off = _lowered(path, t, six=six, seam=seam, overlap=False)
                    # Same outputs; only the boundary kernel's schedule moves.
                    self.assertEqual(len(on[1]), len(off[1]), label)
                    self.assertNotEqual(on[1][0], off[1][0], label)
                    self.assertEqual(on[1][1:], off[1][1:], label)
                    self.assertEqual(on[0].out_avals, off[0].out_avals, label)


if __name__ == "__main__":
    unittest.main()
