# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/plugin/check_torchtpu_internal_apis.py."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

REPO_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    )
)
SCRIPT_PATH = os.path.join(
    REPO_ROOT, "tools", "plugin", "check_torchtpu_internal_apis.py"
)


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_torchtpu_internal_apis", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _write(root: str, rel: str, content: str) -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return path


def _run_main(*args: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = checker.main(list(args))
    return rc, stdout.getvalue(), stderr.getvalue()


class TestCheckTorchTpuInternalApis(CustomTestCase):
    def test_detects_internal_private_deprecated_and_env_usages(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write(
                tmp,
                "sglang_tpu/sample.py",
                "\n".join(
                    [
                        '"""Docstring mentioning torch.tpu.set_device and TORCH_TPU_INTERNAL_DOC."""',
                        "import torch",
                        "import torch as t",
                        "import torch.tpu as tt",
                        "from torch import tpu as tp",
                        "import torch_tpu",
                        "import torch_tpu as tt_pkg",
                        "import torch_tpu._internal.sync",
                        "from torch_tpu import _internal",
                        "from torch_tpu._internal.pallas import jax_op, get_pallas_mesh",
                        "from torch.tpu import _from_priv, set_device, __version__",
                        "from torch.tpu import pallas as tp_pallas",
                        "from torch.tpu._priv_mod import helper",
                        "from torch.tpu.pallas import _private_helper, public_helper",
                        "torch.tpu._clear_cache()",
                        "t.tpu._get_cache_misses()",
                        "tt._via_import_alias()",
                        "tp._via_from_alias()",
                        "tpu_ref = torch.tpu",
                        "tpu_ref.empty_cache()",
                        "tt_pkg._internal.via_pkg_alias()",
                        "tp_pallas._via_sub_import()",
                        "torch.tpu.memory._snapshot()",
                        "tt.pallas._sub_priv()",
                        'tpu_mod = getattr(torch, "tpu", None)',
                        "tpu_mod.device_count()",
                        'getattr(getattr(torch, "tpu", None), "_via_getattr", None)',
                        "torch.tpu.current_device()",
                        "tp.synchronize()",
                        'patch("torch_tpu._internal.mocked.sub")',
                        'patch("torch_tpu._internal.mocked")',
                        'val = "TORCH_TPU_INTERNAL_FOO"',
                        "# Comments mentioning torch.tpu.is_available and TORCH_TPU_INTERNAL_COMMENT must be ignored.",
                        "# Pattern placeholders (torch.tpu._*), dunders, and public APIs must not be flagged:",
                        "torch.tpu.__name__",
                        "torch.tpu.is_initialized()",
                    ]
                ),
            )
            _write(
                tmp,
                "benchmark/tpu/run.sh",
                "export TORCH_TPU_INTERNAL_BAR=1\nexport TORCH_TPU_PUBLIC=1\n",
            )
            _write(tmp, "docker/Dockerfile", "ENV TORCH_TPU_INTERNAL_DOCKER=1\n")
            with open(os.path.join(tmp, "blob.bin"), "wb") as handle:
                handle.write(b"\x00torch_tpu._internal.ignored")

            got = checker.collect(tmp)
            self.assertEqual(
                got,
                {
                    "TORCH_TPU_INTERNAL_BAR": ["benchmark/tpu/run.sh"],
                    "TORCH_TPU_INTERNAL_DOCKER": ["docker/Dockerfile"],
                    "TORCH_TPU_INTERNAL_FOO": ["sglang_tpu/sample.py"],
                    "torch.tpu._clear_cache": ["sglang_tpu/sample.py"],
                    "torch.tpu._from_priv": ["sglang_tpu/sample.py"],
                    "torch.tpu._get_cache_misses": ["sglang_tpu/sample.py"],
                    "torch.tpu._priv_mod.helper": ["sglang_tpu/sample.py"],
                    "torch.tpu._via_from_alias": ["sglang_tpu/sample.py"],
                    "torch.tpu._via_getattr": ["sglang_tpu/sample.py"],
                    "torch.tpu._via_import_alias": ["sglang_tpu/sample.py"],
                    "torch.tpu.current_device": ["sglang_tpu/sample.py"],
                    "torch.tpu.device_count": ["sglang_tpu/sample.py"],
                    "torch.tpu.empty_cache": ["sglang_tpu/sample.py"],
                    "torch.tpu.memory._snapshot": ["sglang_tpu/sample.py"],
                    "torch.tpu.pallas._private_helper": ["sglang_tpu/sample.py"],
                    "torch.tpu.pallas._sub_priv": ["sglang_tpu/sample.py"],
                    "torch.tpu.pallas._via_sub_import": ["sglang_tpu/sample.py"],
                    "torch.tpu.set_device": ["sglang_tpu/sample.py"],
                    "torch.tpu.synchronize": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal.mocked": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal.mocked.sub": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal.pallas.get_pallas_mesh": [
                        "sglang_tpu/sample.py"
                    ],
                    "torch_tpu._internal.pallas.jax_op": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal.sync": ["sglang_tpu/sample.py"],
                    "torch_tpu._internal.via_pkg_alias": ["sglang_tpu/sample.py"],
                },
            )

    def test_ratchet_workflow_full_and_partial_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            py_a = _write(
                tmp,
                "sglang_tpu/mod_a.py",
                "from torch_tpu._internal.pallas import jax_op\n",
            )
            sh_b = _write(
                tmp, "benchmark/tpu/run.sh", "export TORCH_TPU_INTERNAL_FOO=1\n"
            )

            rc, _, err = _run_main("--repo-root", tmp, "--write-baseline")
            self.assertEqual(rc, 0, err)
            self.assertEqual(
                checker.load_baseline(tmp),
                {
                    "TORCH_TPU_INTERNAL_FOO": ["benchmark/tpu/run.sh"],
                    "torch_tpu._internal.pallas.jax_op": ["sglang_tpu/mod_a.py"],
                },
            )

            # Matching tree passes.
            self.assertEqual(_run_main("--repo-root", tmp)[0], 0)

            # New internal reference fails in both full and --files mode.
            _write(
                tmp,
                "sglang_tpu/mod_a.py",
                "from torch_tpu._internal.pallas import jax_op, pallas\n",
            )
            rc, _, err = _run_main("--repo-root", tmp)
            self.assertEqual(rc, 1)
            self.assertIn("torch_tpu._internal.pallas.pallas", err)

            rc, _, err = _run_main("--repo-root", tmp, "--files", py_a)
            self.assertEqual(rc, 1)
            self.assertIn("torch_tpu._internal.pallas.pallas", err)

            # Relative --files paths resolve against --repo-root, not cwd.
            rc, _, err = _run_main("--repo-root", tmp, "--files", "sglang_tpu/mod_a.py")
            self.assertEqual(rc, 1)
            self.assertIn("torch_tpu._internal.pallas.pallas", err)

            # Paths outside --repo-root and combining --write-baseline with --files are rejected.
            with self.assertRaises(SystemExit) as cm:
                _run_main("--repo-root", tmp, "--files", "../outside.py")
            self.assertEqual(cm.exception.code, 2)

            with self.assertRaises(SystemExit) as cm:
                _run_main(
                    "--repo-root",
                    tmp,
                    "--write-baseline",
                    "--files",
                    "sglang_tpu/mod_a.py",
                )
            self.assertEqual(cm.exception.code, 2)

            # Unrelated clean file passes in --files mode with no false improvements.
            rc, out, err = _run_main("--repo-root", tmp, "--files", sh_b)
            self.assertEqual(rc, 0, err)
            self.assertNotIn("improved:", out)

            # Removing a reference passes (exit 0) and reports improvement.
            _write(tmp, "sglang_tpu/mod_a.py", "import torch\n")
            rc, out, err = _run_main("--repo-root", tmp, "--files", py_a)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "improved: sglang_tpu/mod_a.py: removed torch_tpu._internal.pallas.jax_op",
                out,
            )
            self.assertNotIn("benchmark/tpu/run.sh", out)

    def test_repo_baseline_is_up_to_date(self):
        rc, out, err = _run_main("--repo-root", REPO_ROOT)
        self.assertEqual(rc, 0, f"stdout={out}\nstderr={err}")


if __name__ == "__main__":
    unittest.main()
