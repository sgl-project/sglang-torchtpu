# SPDX-License-Identifier: Apache-2.0
"""Ratchet on TPU debt in SGLang's shared core tree, and its import contract.

Per-file counters that may only go down, each outside the platform packages,
the re-export shims and TPU-named paths unless noted:

- branches: is_tpu / _is_tpu references in python/sglang/srt;
- branches_outside_srt: the same in the rest of python/sglang (kernels/,
  multimodal_gen/, ...);
- string_branches: comparisons against a TPU device or backend string
  (``device == "tpu"``, ``io_backend == "torch_tpu"``, ``startswith("tpu")``,
  ``backend == "tpu_dist"``) in python/sglang; an is_tpu branch rewritten as one
  is still a branch;
- imports: import statements naming sglang_tpu under python/sglang (TPU-named
  paths included, as for the two below);
- string_imports: sglang_tpu modules named in strings under python/sglang, such
  as ``LazyImport("sglang_tpu.x")``, ``import_module("sglang_tpu.x")`` or a
  ``patch("sglang_tpu.x.f")`` target;
- torch_tpu_imports: torch_tpu imports under python/sglang, statements and
  strings alike;
- modules: TPU-named modules under python/sglang that are not shims.

The import contract: python/sglang does not import sglang_tpu or torch_tpu.
The imports that exist today are listed per file under ``import_edges`` in the
baseline (import-linter's ``ignore_imports``, in effect); any other one fails,
even where the file's count stays the same.

New TPU code belongs in sglang_tpu/ and reaches core through a platform method
or a registration.

Usage:
    python tools/plugin/check_tpu_branches.py                  # check against baseline
    python tools/plugin/check_tpu_branches.py --write-baseline # record the current counts
    python tools/plugin/check_tpu_branches.py --files a.py     # pre-commit
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import warnings
from typing import Iterator, NamedTuple, Optional

# Core files are parsed, not imported; their SyntaxWarnings are not this tool's output.
warnings.simplefilter("ignore", SyntaxWarning)

#: Paths are relative to the repo root throughout, with forward slashes.
BASELINE_PATH = os.path.join("tools", "plugin", "tpu_debt_baseline.json")

#: Where the ``branches`` counter looks; the rest of MODULE_SCAN_ROOT is
#: ``branches_outside_srt``.
BRANCH_SCAN_ROOT = "python/sglang/srt"

#: Where TPU-named modules, imports and the other counters are looked for.
MODULE_SCAN_ROOT = "python/sglang"

#: Re-export shims at the vacated paths; they import the plugin by design.
SHIM_PATHS = (
    "python/sglang/srt/hardware_backend/tpu/",
    "python/sglang/srt/layers/attention/pallas/",
    "python/sglang/srt/layers/moe/pallas/",
    "python/sglang/srt/disaggregation/raiden/",
    "python/sglang/srt/model_executor/tpu_graph_runner.py",
)

#: The plugin package, as an import root.
PLUGIN_PACKAGE = "sglang_tpu"

#: The TPU device runtime, as an import root.
TORCH_TPU_PACKAGE = "torch_tpu"

#: Where is_tpu is defined; not debt.
PLATFORM_PACKAGE = "python/sglang/srt/platforms/"
PLATFORM_PACKAGES = (
    PLATFORM_PACKAGE,
    "python/sglang/multimodal_gen/runtime/platforms/",
)

#: Names whose appearance in shared core is the debt being tracked.
_TPU_NAMES = frozenset({"is_tpu", "_is_tpu"})

#: "tpu" as a path component or a snake_case word, not the "tpu" inside "output".
_TPU_IN_PATH = re.compile(r"(?:^|[/_.-])tpu(?:[/_.-]|$)", re.IGNORECASE)

#: A device or backend name with "tpu" as a word: "tpu", "TPU", "torch_tpu", "tpu_dist".
_TPU_WORD = re.compile(
    r"(?:^|[^a-z0-9])tpu(?:[^a-z0-9]|$)", re.IGNORECASE | re.MULTILINE
)

#: Longer strings are messages, not device or backend names.
_MAX_NAME_LENGTH = 40

#: A module path, optionally with ":attribute", rooted at a TPU package.
_TPU_MODULE_PATH = re.compile(
    rf"^(?:{PLUGIN_PACKAGE}|{TORCH_TPU_PACKAGE})(?:\.\w+)*(?::[\w.]+)?$"
)

#: Calls whose first argument names a module to import, probe or patch; a bare
#: package name ("torch_tpu") only counts as an import there.
_IMPORT_CALLS = frozenset(
    {"LazyImport", "import_module", "__import__", "find_spec", "patch", "resolve_name"}
)


class Debt(NamedTuple):
    """The tracked counts, keyed by file. NamedTuple, not msgspec.Struct: the
    pre-commit hook runs on the bare interpreter (standard library only)."""

    #: path -> count of is_tpu / _is_tpu references in python/sglang/srt
    branches: dict[str, int] = {}
    #: path -> count of import statements naming the plugin package
    imports: dict[str, int] = {}
    #: paths of TPU-named modules that are not re-export shims
    modules: list[str] = []
    #: path -> count of is_tpu / _is_tpu references in the rest of python/sglang
    branches_outside_srt: dict[str, int] = {}
    #: path -> count of comparisons against a TPU device or backend string
    string_branches: dict[str, int] = {}
    #: path -> count of plugin modules named in strings
    string_imports: dict[str, int] = {}
    #: path -> count of torch_tpu imports, statements and strings
    torch_tpu_imports: dict[str, int] = {}
    #: path -> the sglang_tpu / torch_tpu modules it imports (the contract's allowlist)
    import_edges: dict[str, list[str]] = {}


class FileDebt(NamedTuple):
    """What one file contributes; every counter from a single parse."""

    is_tpu: int = 0
    plugin_imports: int = 0
    string_imports: int = 0
    torch_tpu_imports: int = 0
    string_branches: int = 0
    #: sglang_tpu / torch_tpu modules the file imports, sorted
    edges: tuple[str, ...] = ()


def _rel(path: str, repo_root: str) -> str:
    return os.path.relpath(path, repo_root).replace(os.sep, "/")


def names_tpu(rel_path: str) -> bool:
    """True when the path itself declares the file to be TPU code."""
    return bool(_TPU_IN_PATH.search(rel_path))


def _is_shim(rel_path: str) -> bool:
    return rel_path.startswith(SHIM_PATHS)


def _is_tpu_owned(rel_path: str) -> bool:
    return (
        _is_shim(rel_path)
        or rel_path.startswith(PLATFORM_PACKAGES)
        or names_tpu(rel_path)
    )


def _iter_python_files(root: str) -> Iterator[str]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for name in sorted(filenames):
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def _tpu_package(module: str) -> Optional[str]:
    root = module.split(".", 1)[0]
    return root if root in (PLUGIN_PACKAGE, TORCH_TPU_PACKAGE) else None


def _is_tpu_name(node: ast.AST) -> bool:
    """A short string constant with "tpu" as a word, or a tuple/list/set holding one."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_is_tpu_name(element) for element in node.elts)
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and len(node.value) < _MAX_NAME_LENGTH
        and bool(_TPU_WORD.search(node.value))
    )


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


class _Scan:
    """Accumulates one file's counts while ``scan_source`` walks its tree."""

    def __init__(self) -> None:
        self.is_tpu = self.plugin = self.strings = self.torch = self.compares = 0
        self.edges: set[str] = set()

    def statement(self, module: str) -> None:
        package = _tpu_package(module)
        if package == PLUGIN_PACKAGE:
            self.plugin += 1
        elif package == TORCH_TPU_PACKAGE:
            self.torch += 1
        if package:
            self.edges.add(module)

    def string(self, value: str) -> None:
        module = value.split(":", 1)[0].rstrip(".")
        if _tpu_package(module) == PLUGIN_PACKAGE:
            self.strings += 1
        else:
            self.torch += 1
        self.edges.add(module)


def scan_source(source: str, filename: str = "<unknown>") -> FileDebt:
    # Every counter needs "tpu" as a word somewhere in the text; most of core has none.
    if not _TPU_WORD.search(source):
        return FileDebt()
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:  # pragma: no cover - CI lints syntax separately
        return FileDebt()

    scan = _Scan()
    # Docstrings, and the parts of an f-string already counted as a whole.
    skipped: set[int] = set()
    # ast.walk yields a parent before its children, so a skip is recorded in time.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                scan.statement(alias.name)
        elif isinstance(node, ast.ImportFrom):
            scan.statement(node.module or "")
        elif isinstance(node, ast.Name):
            scan.is_tpu += node.id in _TPU_NAMES
        elif isinstance(node, ast.Attribute):
            scan.is_tpu += node.attr in _TPU_NAMES
        elif isinstance(node, ast.Compare):
            scan.compares += any(
                _is_tpu_name(side) for side in (node.left, *node.comparators)
            )
        elif isinstance(node, ast.MatchValue):
            scan.compares += _is_tpu_name(node.value)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            skipped.add(id(node.value))
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            first = node.args[0] if node.args else None
            if name == "startswith" and first is not None:
                scan.compares += _is_tpu_name(first)
            elif (
                name in _IMPORT_CALLS
                and isinstance(first, ast.Constant)
                and first.value in (PLUGIN_PACKAGE, TORCH_TPU_PACKAGE)
            ):
                scan.string(first.value)
        elif isinstance(node, ast.JoinedStr) and node.values:
            # f"sglang_tpu.{name}": the literal prefix names the package.
            head = node.values[0]
            if (
                isinstance(head, ast.Constant)
                and isinstance(head.value, str)
                and _TPU_MODULE_PATH.match(head.value.rstrip("."))
                and "." in head.value
            ):
                scan.string(head.value)
                skipped.update(id(value) for value in node.values)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in skipped
            and ("." in node.value or ":" in node.value)
            and _TPU_MODULE_PATH.match(node.value)
        ):
            scan.string(node.value)

    return FileDebt(
        is_tpu=scan.is_tpu,
        plugin_imports=scan.plugin,
        string_imports=scan.strings,
        torch_tpu_imports=scan.torch,
        string_branches=scan.compares,
        edges=tuple(sorted(scan.edges)),
    )


def scan_file(path: str) -> FileDebt:
    with open(path, "r", encoding="utf-8") as handle:
        return scan_source(handle.read(), filename=path)


def count_tpu_branches(path: str) -> int:
    """References to ``is_tpu`` / ``_is_tpu``, ignoring imports and definitions."""
    return scan_file(path).is_tpu


def count_plugin_imports(path: str) -> int:
    """Import statements that name the plugin package, at any scope."""
    return scan_file(path).plugin_imports


def collect(repo_root: str, only: Optional[list[str]] = None) -> Debt:
    """Measure every counter. ``only`` restricts the scan to those files."""
    restrict = set(only) if only else None
    counters: dict[str, dict[str, int]] = {
        field: {} for field in Debt._fields if field not in ("modules", "import_edges")
    }
    modules: list[str] = []
    import_edges: dict[str, list[str]] = {}

    module_root = os.path.join(repo_root, MODULE_SCAN_ROOT)
    if not os.path.isdir(module_root):
        return Debt()
    for path in _iter_python_files(module_root):
        rel = _rel(path, repo_root)
        if _is_shim(rel) or (restrict is not None and rel not in restrict):
            continue
        if names_tpu(rel):
            modules.append(rel)
        found = scan_file(path)
        per_file = {
            "imports": found.plugin_imports,
            "string_imports": found.string_imports,
            "torch_tpu_imports": found.torch_tpu_imports,
        }
        if not _is_tpu_owned(rel):
            in_srt = rel.startswith(BRANCH_SCAN_ROOT + "/")
            per_file["branches" if in_srt else "branches_outside_srt"] = found.is_tpu
            per_file["string_branches"] = found.string_branches
        for field, count in per_file.items():
            if count:
                counters[field][rel] = count
        if found.edges:
            import_edges[rel] = list(found.edges)

    return Debt(modules=sorted(modules), import_edges=import_edges, **counters)


def load_baseline(repo_root: str) -> Debt:
    path = os.path.join(repo_root, BASELINE_PATH)
    if not os.path.exists(path):
        return Debt()
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return Debt(
        **{
            field: type(default)(payload.get(field, default))
            for field, default in Debt._field_defaults.items()
        }
    )


def write_baseline(repo_root: str, debt: Debt) -> str:
    path = os.path.join(repo_root, BASELINE_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        field: sorted(value) if isinstance(value, list) else dict(sorted(value.items()))
        for field, value in debt._asdict().items()
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path


_BRANCH_ADVICE = (
    "New TPU branches belong behind a platform method or a registration in sglang_tpu/."
)
_IMPORT_ADVICE = (
    "Core hands classes to the plugin through platform factories and registries; "
    "it does not import it."
)

#: Per-file counters: (Debt field, what one unit is, what to do instead).
_COUNTERS = (
    ("branches", "is_tpu reference(s)", _BRANCH_ADVICE),
    ("branches_outside_srt", "is_tpu reference(s)", _BRANCH_ADVICE),
    (
        "string_branches",
        "comparison(s) against a TPU device or backend string",
        "A string check is an is_tpu branch by another name; ask the platform.",
    ),
    ("imports", f"import(s) of {PLUGIN_PACKAGE}", _IMPORT_ADVICE),
    ("string_imports", f"{PLUGIN_PACKAGE} module(s) named in strings", _IMPORT_ADVICE),
    (
        "torch_tpu_imports",
        f"import(s) of {TORCH_TPU_PACKAGE}",
        "Core reaches the device runtime through the platform.",
    ),
)


def compare(
    current: Debt, baseline: Debt, partial: bool
) -> tuple[list[str], list[str]]:
    """Return ``(violations, improvements)`` as human-readable lines."""
    violations: list[str] = []
    improvements: list[str] = []

    for field, unit, advice in _COUNTERS:
        now, before = getattr(current, field), getattr(baseline, field)
        for rel, count in sorted(now.items()):
            allowed = before.get(rel, 0)
            if count > allowed:
                violations.append(
                    f"{rel}: {count} {unit}, baseline {allowed}. {advice}"
                )
            elif count < allowed:
                improvements.append(f"{rel}: {allowed} -> {count} {unit}")
        # Absence is only evidence of progress on a full scan; under --files, a
        # path missing from `current` is one that was not staged, not one that
        # went away.
        if not partial:
            for rel, allowed in sorted(before.items()):
                if rel not in now and allowed:
                    improvements.append(f"{rel}: {allowed} -> 0 {unit}")

    for rel, edges in sorted(current.import_edges.items()):
        allowed_edges = set(baseline.import_edges.get(rel, ()))
        for edge in edges:
            if edge not in allowed_edges:
                violations.append(
                    f"{rel}: imports {edge}. Import contract: python/sglang does "
                    f"not import {PLUGIN_PACKAGE} or {TORCH_TPU_PACKAGE}; the "
                    f"imports that predate it are listed under import_edges."
                )
    for rel, edges in sorted(baseline.import_edges.items()):
        if partial and rel not in current.import_edges:
            continue
        for edge in sorted(set(edges) - set(current.import_edges.get(rel, ()))):
            improvements.append(f"{rel}: no longer imports {edge}")

    added = set(current.modules) - set(baseline.modules)
    for rel in sorted(added):
        violations.append(
            f"{rel}: new TPU module under python/sglang. "
            f"New TPU code goes in sglang_tpu/."
        )
    if not partial:
        removed = set(baseline.modules) - set(current.modules)
        for rel in sorted(removed):
            improvements.append(f"{rel}: relocated or removed")

    return violations, improvements


def summary(debt: Debt) -> str:
    def total(field: str) -> str:
        counts = getattr(debt, field)
        return f"{sum(counts.values())} in {len(counts)} file(s)"

    return (
        f"is_tpu references {total('branches')} under srt and "
        f"{total('branches_outside_srt')} elsewhere; TPU string compares "
        f"{total('string_branches')}; {PLUGIN_PACKAGE} imports {total('imports')} "
        f"plus {total('string_imports')} in strings; {TORCH_TPU_PACKAGE} imports "
        f"{total('torch_tpu_imports')}; {len(debt.modules)} TPU module(s) under "
        f"python/sglang"
    )


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=_repo_root())
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="record the current numbers as the new ceiling",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="only check these files (pre-commit passes the staged set)",
    )
    args = parser.parse_args(argv)

    repo_root = os.path.abspath(args.repo_root)

    if args.write_baseline:
        debt = collect(repo_root)
        path = write_baseline(repo_root, debt)
        print(f"wrote {_rel(path, repo_root)}: {summary(debt)}")
        return 0

    # Pre-commit hands absolute or repo-relative paths; normalise, and ignore
    # anything outside the scanned root so the hook can be registered broadly.
    only = None
    if args.files is not None:
        only = []
        for raw in args.files:
            rel = _rel(os.path.abspath(raw), repo_root)
            if rel.startswith(MODULE_SCAN_ROOT) and rel.endswith(".py"):
                only.append(rel)
        if not only:
            return 0

    current = collect(repo_root, only=only)
    baseline = load_baseline(repo_root)
    violations, improvements = compare(current, baseline, partial=only is not None)

    for line in improvements:
        print(f"improved: {line}")
    if improvements:
        print(
            "\nTPU debt went down. Run "
            "`python tools/plugin/check_tpu_branches.py --write-baseline` "
            "to lock the gain in.\n"
        )

    if violations:
        print("TPU debt increased:\n", file=sys.stderr)
        for line in violations:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nIf the addition is genuinely unavoidable, rerun with "
            "--write-baseline and justify it in the PR description.",
            file=sys.stderr,
        )
        return 1

    scope = f"{len(only)} file(s)" if only else "shared core"
    print(f"TPU debt check passed ({scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
