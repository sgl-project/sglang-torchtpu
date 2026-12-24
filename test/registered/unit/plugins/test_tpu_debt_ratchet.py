# SPDX-License-Identifier: Apache-2.0
"""Tests for core's TPU debt ratchet and import contract.

``tools/plugin/check_tpu_branches.py`` counts, from source, core's explicit
dependencies on TPU code and holds the import contract. A counter the parser
silently misses lets debt grow unchecked, so these tests pin the parsing down
on small synthetic trees.

Runs on CPU; needs no TPU hardware.
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)


def _load_tool(filename: str, name: str):
    """Import a tools/plugin/ script without putting tools/ on sys.path."""
    path = os.path.join(_REPO_ROOT, "tools", "plugin", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tpu_debt = _load_tool("check_tpu_branches.py", "_tpu_debt_under_test")


def _write(root: str, files: dict[str, str]) -> None:
    for relpath, text in files.items():
        path = os.path.join(root, relpath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(textwrap.dedent(text).lstrip("\n"))


def _scan(source: str):
    return tpu_debt.scan_source(textwrap.dedent(source).lstrip("\n"))


class TestTpuDebtExplicitDependencies(CustomTestCase):
    """Core's dependencies on TPU code that import statements and is_tpu do not show."""

    def test_plugin_modules_named_in_strings_are_imports(self):
        found = _scan(
            """
            \"\"\"sglang_tpu.docstring_is_not_an_import\"\"\"
            import importlib
            from unittest.mock import patch
            from sglang.srt.utils import LazyImport

            queue = LazyImport("sglang_tpu.compilation.warmup_queue")
            mod = importlib.import_module("sglang_tpu.kv_pool")
            cls = importlib.import_module(f"sglang_tpu.models.{name}")
            entry = "sglang_tpu.tpu_platform:TpuSRTPlatform"
            plugin = importlib.import_module("sglang_tpu")

            @patch("sglang_tpu.patches._prepare_tpu_env")
            def test(_): ...

            other = importlib.import_module("sglang_tpuish.x")
            message = "sglang_tpu.kv_pool failed to load"
            """
        )
        self.assertEqual(found.string_imports, 6)
        self.assertEqual(found.plugin_imports, 0)
        self.assertEqual(
            found.edges,
            (
                "sglang_tpu",
                "sglang_tpu.compilation.warmup_queue",
                "sglang_tpu.kv_pool",
                "sglang_tpu.models",
                "sglang_tpu.patches._prepare_tpu_env",
                "sglang_tpu.tpu_platform",
            ),
        )

    def test_torch_tpu_imports_are_counted_as_statements_and_strings(self):
        found = _scan(
            """
            import importlib.util
            import torch_tpu
            import torch_tpu_extras
            from torch_tpu.runtime import pallas

            def probe():
                import torch_tpu.distributed as dist
                return importlib.util.find_spec("torch_tpu")

            uses_tpu_io = io_backend == "torch_tpu"
            """
        )
        self.assertEqual(found.torch_tpu_imports, 4)
        self.assertEqual(found.string_branches, 1, "a backend name, not an import")
        self.assertEqual(
            found.edges, ("torch_tpu", "torch_tpu.distributed", "torch_tpu.runtime")
        )

    def test_comparisons_against_tpu_strings_are_branches(self):
        found = _scan(
            """
            a = device == "tpu"
            b = str(device).startswith("tpu")
            c = backend in ("mooncake", "tpu_dist")
            d = tensor.device.type != "TPU"
            e = "TPU" in activities
            match device:
                case "tpu":
                    pass
            not_tpu = name == "output"
            message = error == "a long message that happens to mention tpu once"
            suffix = path.endswith("tpu")
            """
        )
        self.assertEqual(found.string_branches, 6)
        self.assertEqual(found.is_tpu, 0)

    def test_is_tpu_outside_srt_has_its_own_counter(self):
        with tempfile.TemporaryDirectory() as root:
            _write(
                root,
                {
                    "python/sglang/srt/a.py": "x = is_tpu()\n",
                    "python/sglang/kernels/op.py": "x = is_tpu() or _is_tpu\n",
                    "python/sglang/kernels/compare.py": 'x = device == "tpu"\n',
                    # The platform packages define is_tpu, and shims re-export the plugin.
                    "python/sglang/multimodal_gen/runtime/platforms/interface.py": (
                        "def f(self):\n    return self.is_tpu()\n"
                    ),
                    "python/sglang/srt/hardware_backend/tpu/shim.py": (
                        "import importlib\n"
                        'm = importlib.import_module("sglang_tpu.shim")\n'
                        "x = is_tpu()\n"
                    ),
                },
            )
            with patch.object(
                tpu_debt,
                "SHIM_PATHS",
                ("python/sglang/srt/hardware_backend/tpu/",),
            ):
                debt = tpu_debt.collect(root)
        self.assertEqual(debt.branches, {"python/sglang/srt/a.py": 1})
        self.assertEqual(debt.branches_outside_srt, {"python/sglang/kernels/op.py": 2})
        self.assertEqual(debt.string_branches, {"python/sglang/kernels/compare.py": 1})
        self.assertEqual(debt.string_imports, {})
        self.assertEqual(debt.import_edges, {})

    def test_each_new_counter_ratchets_per_file(self):
        rel = "python/sglang/srt/a.py"
        for field in (
            "branches_outside_srt",
            "string_branches",
            "string_imports",
            "torch_tpu_imports",
        ):
            baseline = tpu_debt.Debt(**{field: {rel: 1}})
            violations, _ = tpu_debt.compare(
                tpu_debt.Debt(**{field: {rel: 2}}), baseline, partial=True
            )
            self.assertEqual(len(violations), 1, field)
            self.assertIn("baseline 1", violations[0])
            violations, improvements = tpu_debt.compare(
                tpu_debt.Debt(), baseline, partial=False
            )
            self.assertEqual((violations, len(improvements)), ([], 1), field)

    def test_the_import_contract_rejects_a_new_import_at_the_same_count(self):
        """Swapping one plugin import for another keeps every count; the contract
        still fails, because only the imports that predate it are allowed."""
        rel = "python/sglang/srt/a.py"
        baseline = tpu_debt.Debt(
            imports={rel: 1}, import_edges={rel: ["sglang_tpu.kv_pool"]}
        )
        current = tpu_debt.Debt(
            imports={rel: 1}, import_edges={rel: ["sglang_tpu.sampler"]}
        )
        for partial in (False, True):
            violations, improvements = tpu_debt.compare(current, baseline, partial)
            self.assertEqual(len(violations), 1, f"partial={partial}")
            self.assertIn("imports sglang_tpu.sampler. Import contract", violations[0])
            self.assertEqual(
                improvements, [f"{rel}: no longer imports sglang_tpu.kv_pool"]
            )

    def test_a_new_dependency_fails_until_the_baseline_is_rewritten(self):
        with tempfile.TemporaryDirectory() as root:
            core = os.path.join(root, "python/sglang/srt/compilation/compiled_op.py")
            _write(root, {"python/sglang/srt/compilation/compiled_op.py": "x = 1\n"})
            argv = ["--repo-root", root]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tpu_debt.main([*argv, "--write-baseline"]), 0)
                self.assertEqual(tpu_debt.main(argv), 0)
                with open(core, "a", encoding="utf-8") as handle:
                    handle.write(
                        'q = LazyImport("sglang_tpu.compilation.warmup_queue")\n'
                    )
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(tpu_debt.main([*argv, "--files", core]), 1)
                self.assertIn("1 sglang_tpu module(s) named in strings", err.getvalue())
                self.assertIn("Import contract", err.getvalue())
                self.assertEqual(tpu_debt.main([*argv, "--write-baseline"]), 0)
                self.assertEqual(tpu_debt.main(argv), 0)
            with open(os.path.join(root, tpu_debt.BASELINE_PATH)) as handle:
                self.assertEqual(
                    json.load(handle)["import_edges"],
                    {
                        "python/sglang/srt/compilation/compiled_op.py": [
                            "sglang_tpu.compilation.warmup_queue"
                        ]
                    },
                )


if __name__ == "__main__":
    unittest.main()
