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
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        rc = checker.main(list(args))
    return rc, stdout.getvalue(), stderr.getvalue()


class TestCheckTorchTpuInternalApis(CustomTestCase):
    def test_scan_torch_tpu_internal_imports(self):
        src = "\n".join(
            [
                "import torch_tpu",
                "import torch_tpu._internal",
                "import torch_tpu._internal.compile as c",
                "from torch_tpu import _internal",
                "from torch_tpu._internal.pallas import jax_op, get_pallas_mesh",
                "from torch_tpu._internal.sync import *",
            ]
        )
        found = checker.scan_python_source(src)
        self.assertEqual(
            found,
            {
                "torch_tpu._internal",
                "torch_tpu._internal.compile",
                "torch_tpu._internal.pallas.jax_op",
                "torch_tpu._internal.pallas.get_pallas_mesh",
                "torch_tpu._internal.sync.*",
            },
        )

    def test_scan_torch_tpu_private_attrs_and_aliases(self):
        src = "\n".join(
            [
                "import torch",
                "import torch as t",
                "import torch.tpu as tt",
                "from torch import tpu as tp",
                "from torch.tpu import _from_import, public_fn, __version__",
                "from torch.tpu._priv_mod import helper",
                "import torch.tpu._priv_sub",
                "torch.tpu._clear_cache()",
                "t.tpu._get_cache_misses()",
                "tt._via_tpu_alias()",
                "tp._via_from_alias()",
                "torch.tpu.public_api()",
                "torch.tpu.__name__",
            ]
        )
        found = checker.scan_python_source(src)
        self.assertEqual(
            found,
            {
                "torch.tpu._from_import",
                "torch.tpu._priv_mod.helper",
                "torch.tpu._priv_sub",
                "torch.tpu._clear_cache",
                "torch.tpu._get_cache_misses",
                "torch.tpu._via_tpu_alias",
                "torch.tpu._via_from_alias",
            },
        )

    def test_scan_string_references_ignores_comments_docstrings_and_dunders(self):
        src = "\n".join(
            [
                '"""Docstring mentioning torch_tpu._internal.doc and torch.tpu._doc."""',
                "import importlib",
                "from unittest.mock import patch",
                "# Comment mentioning torch_tpu._internal.comment and torch.tpu._comment",
                'mod = importlib.import_module("torch_tpu._internal.compile._backend")',
                'p1 = patch("torch_tpu._internal.pallas.jax_op")',
                'p2 = patch("torch.tpu._clear_cache")',
                'dunder = "torch.tpu.__name__"',
                'pub = "torch.tpu.pallas.jax_op"',
            ]
        )
        found = checker.scan_python_source(src)
        self.assertEqual(
            found,
            {
                "torch_tpu._internal.compile._backend",
                "torch_tpu._internal.pallas.jax_op",
                "torch.tpu._clear_cache",
            },
        )

    def test_scan_internal_env_vars_python_ignores_comments_and_docstrings(self):
        src = "\n".join(
            [
                '"""Docstring mentioning TORCH_TPU_INTERNAL_DOC_ONLY."""',
                "import os",
                "# Comment mentioning TORCH_TPU_INTERNAL_COMMENT_ONLY",
                'val = os.environ.get("TORCH_TPU_INTERNAL_REAL_VAR")  # TORCH_TPU_INTERNAL_INLINE',
                'cmd = f"TORCH_TPU_INTERNAL_FSTRING_VAR={val}"',
                'pub = os.environ.get("TORCH_TPU_PUBLIC_VAR")',
                "def fn():",
                '    """Function docstring TORCH_TPU_INTERNAL_FN_DOC."""',
                "    return pub",
            ]
        )
        found = checker.scan_python_source(src)
        self.assertEqual(
            found,
            {
                "TORCH_TPU_INTERNAL_REAL_VAR",
                "TORCH_TPU_INTERNAL_FSTRING_VAR",
            },
        )

    def test_scan_internal_env_vars_shell_and_yaml_ignores_comments(self):
        src = "\n".join(
            [
                "# TORCH_TPU_INTERNAL_FULL_LINE_COMMENT=1",
                'export TORCH_TPU_INTERNAL_ACTIVE="true" # TORCH_TPU_INTERNAL_INLINE_COMMENT',
                'export MSG="keep # TORCH_TPU_INTERNAL_IN_QUOTES"',
                "export TORCH_TPU_PUBLIC_FLAG=1",
            ]
        )
        found = checker.scan_text_env_source(src)
        self.assertEqual(
            found,
            {
                "TORCH_TPU_INTERNAL_ACTIVE",
                "TORCH_TPU_INTERNAL_IN_QUOTES",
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
                tmp,
                "benchmark/tpu/run.sh",
                "export TORCH_TPU_INTERNAL_FOO=1\n",
            )

            # 1. Write baseline and confirm full-repo check passes.
            rc, out, err = _run_main("--repo-root", tmp, "--write-baseline")
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "2 reference(s) across 2 internal TorchTPU symbol(s) in 2 file(s)",
                out,
            )
            loaded = checker.load_baseline(tmp)
            self.assertEqual(
                loaded,
                {
                    "TORCH_TPU_INTERNAL_FOO": ["benchmark/tpu/run.sh"],
                    "torch_tpu._internal.pallas.jax_op": ["sglang_tpu/mod_a.py"],
                },
            )

            rc, out, err = _run_main("--repo-root", tmp)
            self.assertEqual(rc, 0, err)
            self.assertIn("passed (repo)", out)

            # 2. Adding a new internal reference fails in both full and --files mode.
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

            # Unrelated clean file passes in --files mode.
            rc, out, err = _run_main("--repo-root", tmp, "--files", sh_b)
            self.assertEqual(rc, 0, err)
            self.assertNotIn("improved:", out)

            # 3. Removing an internal reference passes (exit 0) and reports improvement.
            _write(tmp, "sglang_tpu/mod_a.py", "import torch\n")
            rc, out, err = _run_main("--repo-root", tmp, "--files", py_a)
            self.assertEqual(rc, 0, err)
            self.assertIn(
                "improved: sglang_tpu/mod_a.py: removed torch_tpu._internal.pallas.jax_op",
                out,
            )
            self.assertNotIn("benchmark/tpu/run.sh", out)

            rc, out, err = _run_main("--repo-root", tmp)
            self.assertEqual(rc, 0, err)
            self.assertIn("improved: sglang_tpu/mod_a.py: removed", out)
            self.assertIn("--write-baseline", out)

    def test_repo_baseline_is_up_to_date(self):
        rc, out, err = _run_main("--repo-root", REPO_ROOT)
        self.assertEqual(rc, 0, f"stdout={out}\nstderr={err}")


if __name__ == "__main__":
    unittest.main()
