"""SGLANG_TPU_DSV41_MHC_QA_OVERLAP: off, the mHC boundaries lower to the base
tree's programs (jaxpr and Mosaic bodies, source locations included); on, both
G-B-lite paths trace and lower at every decode bucket and log their engagement.
Device bitwise checks live in test/registered/tpu/unit/test_dsv41_shifted_mhc.py.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import base64
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=300, suite="stage-a-test-tpu-unit", chips=1)

_HAS_JAX = importlib.util.find_spec("jax") is not None
# The commit this flag was added on; the inertness test skips without it.
BASE = "c45c3e542f"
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


def _lowered(path, t, *, six, seam, overlap=None):
    """(jaxpr, Mosaic kernel bodies with the tree root path normalized)."""
    import jax

    import sglang_tpu
    from sglang_tpu import pallas_export as pe
    from sglang_tpu.envs import envs as tpu_envs

    root = os.path.dirname(os.path.dirname(os.path.abspath(sglang_tpu.__file__)))
    with (
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS.override(six),
        tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(seam),
        # None leaves the flag to its default (the base tree has no flag).
        contextlib.nullcontext()
        if overlap is None
        else tpu_envs.SGLANG_TPU_DSV41_MHC_QA_OVERLAP.override(overlap),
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


def _digest(path, t, *, six, seam):
    jaxpr, bodies = _lowered(path, t, six=six, seam=seam)
    return [
        hashlib.sha256(str(jaxpr).encode()).hexdigest(),
        [hashlib.sha256(b).hexdigest() for b in bodies],
    ]


def _dump_off():
    """{bucket: digest} of every boundary path with the flag off (its default)."""
    out = {}
    for six, seam in SEAM_MODES:
        for path in ("shifted", "qa", "qa_rope"):
            for t in ROWS:
                key = f"{path} t={t} six={six} seam={seam}"
                out[key] = _digest(path, t, six=six, seam=seam)
    return out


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
class QaOverlapModeTest(unittest.TestCase):
    def setUp(self):
        _use_torch_tpu_stub(self)

    def test_off_by_default_and_silent(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa

        qa._OVERLAP_LOGGED.clear()
        with tpu_envs.SGLANG_TPU_DSV41_MHC_QA_OVERLAP.override(False):
            with self.assertNoLogs(qa.__name__, level="INFO"):
                self.assertFalse(qa._qa_overlap_mode(6, "boundary_qa", 7))

    def test_logged_once_per_rows_and_path(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa

        qa._OVERLAP_LOGGED.clear()
        with tpu_envs.SGLANG_TPU_DSV41_MHC_QA_OVERLAP.override(True):
            with self.assertLogs(qa.__name__, level="INFO") as logs:
                self.assertTrue(qa._qa_overlap_mode(6, "boundary_qa_rope", 7))
                self.assertTrue(qa._qa_overlap_mode(6, "boundary_qa_rope", 7))
                self.assertTrue(qa._qa_overlap_mode(6, "boundary_qa", 7))
                # More weight chunks than the entry issues: keep today's epilogue.
                self.assertFalse(qa._qa_overlap_mode(96, "boundary_qa", 9))
        name = qa.__name__
        self.assertEqual(
            logs.output,
            [
                f"INFO:{name}:[dsv41] site=mhc_qa_overlap used=True rows=6 path=boundary_qa_rope",
                f"INFO:{name}:[dsv41] site=mhc_qa_overlap used=True rows=6 path=boundary_qa",
                f"INFO:{name}:[dsv41] site=mhc_qa_overlap used=False rows=96 path=boundary_qa why=chunks=9",
            ],
        )


@unittest.skipUnless(_HAS_JAX, "requires JAX")
class QaOverlapLoweringTest(unittest.TestCase):
    def setUp(self):
        _needs_jax_011(self)
        _use_torch_tpu_stub(self)
        patcher = _patched_device_kind()
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_on_lowers_every_bucket_and_logs(self):
        from sglang_tpu.models.deepseek_v41 import qa_chain_op as qa

        for six, seam in SEAM_MODES:
            for path in ("qa", "qa_rope"):
                for t in ROWS:
                    label = (path, t, six, seam)
                    qa._OVERLAP_LOGGED.clear()
                    with self.assertLogs(qa.__name__, level="INFO") as logs:
                        on = _lowered(path, t, six=six, seam=seam, overlap=True)
                    off = _lowered(path, t, six=six, seam=seam, overlap=False)
                    site = "boundary_qa_rope" if path == "qa_rope" else "boundary_qa"
                    site += "/six_rows" * (six and t in (6, 12, 24))
                    site += "/vmem_seam" * (seam and t <= 64)
                    self.assertIn(
                        f"[dsv41] site=mhc_qa_overlap used=True rows={t} path={site}",
                        "\n".join(logs.output),
                        label,
                    )
                    # Same outputs; only the boundary kernel's schedule moves.
                    self.assertEqual(len(on[1]), len(off[1]), label)
                    self.assertNotEqual(on[1][0], off[1][0], label)
                    self.assertEqual(on[1][1:], off[1][1:], label)
                    self.assertEqual(on[0].out_avals, off[0].out_avals, label)

    def test_off_matches_the_base_tree(self):
        """Flag off, every boundary path lowers byte for byte as on BASE, so the
        line-number-carrying kernel sources did not shift."""
        import sglang_tpu

        here = os.path.dirname(os.path.dirname(sglang_tpu.__file__))
        # Both trees at same-length paths: the kernel bodies carry them.
        with tempfile.TemporaryDirectory() as scratch:
            base_tree, head_tree = (os.path.join(scratch, n) for n in ("base", "head"))
            shutil.copytree(
                os.path.join(here, "sglang_tpu"),
                os.path.join(head_tree, "sglang_tpu"),
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            os.makedirs(base_tree)
            try:
                archive = subprocess.run(
                    ["git", "-C", here, "archive", BASE, "sglang_tpu"],
                    capture_output=True,
                    check=True,
                    stdin=subprocess.DEVNULL,
                    timeout=120,
                ).stdout
                subprocess.run(
                    ["tar", "-x", "-C", base_tree],
                    input=archive,
                    check=True,
                    timeout=120,
                )
            except (OSError, subprocess.SubprocessError):
                self.skipTest(f"base tree {BASE} not available")
            digests = [self._dump_in(tree) for tree in (base_tree, head_tree)]
        self.assertEqual(len(digests[0]), 3 * len(ROWS) * len(SEAM_MODES))
        for key, want in digests[0].items():
            self.assertEqual(digests[1][key], want, key)

    def _dump_in(self, tree):
        """_dump_off in a fresh interpreter importing sglang_tpu from ``tree``."""
        import sglang

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [tree, os.path.dirname(os.path.dirname(sglang.__file__))]
            + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
        )
        env.pop("SGLANG_TPU_DSV41_MHC_QA_OVERLAP", None)
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--dump-off"],
            capture_output=True,
            text=True,
            env=env,
            cwd=tempfile.gettempdir(),
            stdin=subprocess.DEVNULL,
            timeout=1200,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-4000:])
        return json.loads(result.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    if sys.argv[1:] == ["--dump-off"]:
        import logging

        logging.disable(logging.CRITICAL)
        _stub_torch_tpu()
        with _patched_device_kind():
            print(json.dumps(_dump_off()))
    else:
        unittest.main()
