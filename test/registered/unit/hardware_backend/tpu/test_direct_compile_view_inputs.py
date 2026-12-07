# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DIRECT_COMPILE_LOG_VIEW_INPUTS: the once-per-executable census of
bound inputs that are views, non-contiguous or offset (each can cost an eager
as_strided before the launch). Log only; nothing is logged without the flag.
Runs in a child interpreter that stubs torch_tpu, as test_direct_compile_kv_swap."""

import json
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

_CHILD = textwrap.dedent(
    r"""
    import importlib.abc, importlib.machinery, json, sys
    from types import SimpleNamespace
    from unittest import mock

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None
        def create_module(self, spec):
            module = mock.MagicMock(name=spec.name)
            module.__path__ = []
            module.__spec__ = spec
            return module
        def exec_module(self, module):
            pass

    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.envs import envs as tpu_envs

    base = torch.zeros(4, 8)
    inputs = [base, base[1:], base.t(), torch.zeros(3)[:2], torch.ones(2)]
    names = ["model:w", "model:slice", "kv[0]", "leaf:[0]", "leaf:[1]"]
    call = SimpleNamespace(launch_label="verify", _input_names=lambda i, k: names)
    lines = []
    with mock.patch.object(dc.logger, "info", lambda *a: lines.append(list(a[1:]))):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_LOG_VIEW_INPUTS.override(False):
            dc._CompiledArtifact._log_view_inputs(call, inputs, [])
        off = len(lines)
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_LOG_VIEW_INPUTS.override(True):
            dc._CompiledArtifact._log_view_inputs(call, inputs, [])
    print(json.dumps({"off": off, "lines": lines}))
    """
)


class TestViewInputs(CustomTestCase):
    def test_names_views_offsets_and_transposes(self):
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=300
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(result["off"], 0)
        ((label, count, total, views),) = result["lines"]
        self.assertEqual((label, count, total), ("verify", 3, 5))
        self.assertEqual([v[0] for v in views], ["model:slice", "kv[0]", "leaf:[0]"])
        # base[1:]: offset 8, a view; base.t(): non-contiguous strides.
        self.assertEqual(views[0][1:], [[3, 8], [8, 1], 8, True])
        self.assertEqual(views[1][2], [1, 8])


if __name__ == "__main__":
    unittest.main()
