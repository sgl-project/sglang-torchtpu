# SPDX-License-Identifier: Apache-2.0
"""Ratchet on internal TorchTPU APIs and env vars in sglang-torchtpu.

Prevents new references to private TorchTPU interfaces from being introduced
while existing ones are migrated to public ``torch.tpu`` / ``TORCH_TPU_*``
equivalents:

1. ``torch_tpu._internal`` imports and string references such as ``patch(...)``,
   ``sys.modules[...]``, or ``importlib.import_module(...)`` (AST on ``.py``,
   excluding comments and docstrings).
2. Private ``torch.tpu._*`` attribute accesses, imports, and string references
   (AST on ``.py``; dunder names such as ``__name__`` are ignored).
3. ``TORCH_TPU_INTERNAL_*`` environment variable names (AST string literals on
   ``.py`` excluding docstrings; comment-stripped lines on ``.sh`` / ``.yaml``
   / ``.yml``).

Usage:
    python3 tools/plugin/check_torchtpu_internal_apis.py                  # full-repo check
    python3 tools/plugin/check_torchtpu_internal_apis.py --write-baseline # update baseline
    python3 tools/plugin/check_torchtpu_internal_apis.py --files a.py     # pre-commit
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import warnings
from typing import Iterator, Optional

# Files are parsed, not imported; their SyntaxWarnings are not this tool's output.
warnings.simplefilter("ignore", SyntaxWarning)

#: Paths are relative to the repo root throughout, with forward slashes.
BASELINE_PATH = os.path.join("tools", "plugin", "torchtpu_internal_api_baseline.json")

#: Directories scanned by default.
SCAN_ROOTS = (
    "sglang_tpu",
    "python/sglang",
    "benchmark/tpu",
    "scripts/ci/tpu",
    "test",
    ".github/workflows",
)

#: File extensions scanned for internal TorchTPU references.
PY_EXT = ".py"
TEXT_ENV_EXTS = (".sh", ".yaml", ".yml")
SCANNED_EXTS = (PY_EXT, *TEXT_ENV_EXTS)

#: Self-referential files (this script, its baseline, and its unit tests).
EXCLUDED_PATHS = frozenset(
    {
        "tools/plugin/check_torchtpu_internal_apis.py",
        "tools/plugin/torchtpu_internal_api_baseline.json",
        "test/registered/unit/plugins/test_check_torchtpu_internal_apis.py",
    }
)

_INTERNAL_ENV_RE = re.compile(r"\bTORCH_TPU_INTERNAL_[A-Z0-9_]+\b")
_INTERNAL_MOD_STR_RE = re.compile(r"\btorch_tpu\._internal(?:\.[A-Za-z0-9_]+)*\b")
_TORCH_TPU_PRIV_STR_RE = re.compile(r"\btorch\.tpu\.(_[A-Za-z0-9_]+)\b")
_TPU_WORD_RE = re.compile(r"\btpu\b")


def _rel(path: str, repo_root: str) -> str:
    return os.path.relpath(path, repo_root).replace(os.sep, "/")


def _is_private_attr(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def _is_in_scan_scope(rel_path: str) -> bool:
    if rel_path in EXCLUDED_PATHS:
        return False
    if not rel_path.endswith(SCANNED_EXTS):
        return False
    return any(
        rel_path == root or rel_path.startswith(root + "/") for root in SCAN_ROOTS
    )


def _iter_scanned_files(repo_root: str) -> Iterator[str]:
    for root_rel in SCAN_ROOTS:
        root_abs = os.path.join(repo_root, root_rel)
        if not os.path.isdir(root_abs):
            continue
        for dirpath, dirnames, filenames in os.walk(root_abs):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for name in sorted(filenames):
                if not name.endswith(SCANNED_EXTS):
                    continue
                full = os.path.join(dirpath, name)
                rel = _rel(full, repo_root)
                if rel not in EXCLUDED_PATHS:
                    yield full


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Return ids of ``ast.Constant`` nodes that are module/class/function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _may_contain_torchtpu_internal(source: str) -> bool:
    """Fast C-level substring pre-filter (100% lossless) before ``ast.parse``."""
    return (
        "torch_tpu" in source
        or ".tpu" in source
        or "TORCH_TPU_INTERNAL_" in source
        or ("from torch import" in source and _TPU_WORD_RE.search(source) is not None)
    )


def scan_python_source(source: str, filename: str = "<string>") -> set[str]:
    """Extract internal TorchTPU symbols referenced in a Python source string."""
    if not _may_contain_torchtpu_internal(source):
        return set()

    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:  # pragma: no cover - CI lints syntax separately
        return set()

    found: set[str] = set()
    torch_aliases: set[str] = set()
    tpu_aliases: set[str] = set()

    # Pass 1: imports + alias collection.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or name.split(".")[0]
                if name == "torch_tpu._internal" or name.startswith(
                    "torch_tpu._internal."
                ):
                    found.add(name)
                elif name == "torch":
                    torch_aliases.add(asname)
                elif name == "torch.tpu":
                    if alias.asname:
                        tpu_aliases.add(alias.asname)
                    else:
                        torch_aliases.add("torch")
                elif name.startswith("torch.tpu."):
                    sub = name[len("torch.tpu.") :].split(".")[0]
                    if _is_private_attr(sub):
                        found.add(name)
                    if not alias.asname:
                        torch_aliases.add("torch")

        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "torch_tpu._internal" or module.startswith(
                "torch_tpu._internal."
            ):
                for alias in node.names:
                    found.add(f"{module}.{alias.name}")
            elif module == "torch_tpu":
                for alias in node.names:
                    if alias.name == "_internal":
                        found.add("torch_tpu._internal")
            elif module == "torch":
                for alias in node.names:
                    if alias.name == "tpu":
                        tpu_aliases.add(alias.asname or "tpu")
            elif module == "torch.tpu":
                for alias in node.names:
                    if _is_private_attr(alias.name):
                        found.add(f"torch.tpu.{alias.name}")
            elif module.startswith("torch.tpu."):
                sub = module[len("torch.tpu.") :].split(".")[0]
                if _is_private_attr(sub):
                    for alias in node.names:
                        found.add(f"{module}.{alias.name}")

    # Pass 2: private torch.tpu._* attribute accesses & TORCH_TPU_INTERNAL_* string literals.
    docstrings = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _is_private_attr(node.attr):
            val = node.value
            # <tpu_alias>._private
            if isinstance(val, ast.Name) and val.id in tpu_aliases:
                found.add(f"torch.tpu.{node.attr}")
            # <torch_alias>.tpu._private
            elif (
                isinstance(val, ast.Attribute)
                and val.attr == "tpu"
                and isinstance(val.value, ast.Name)
                and val.value.id in torch_aliases
            ):
                found.add(f"torch.tpu.{node.attr}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            for match in _INTERNAL_ENV_RE.findall(node.value):
                found.add(match)
            for match in _INTERNAL_MOD_STR_RE.findall(node.value):
                found.add(match)
            for m in _TORCH_TPU_PRIV_STR_RE.finditer(node.value):
                if _is_private_attr(m.group(1)):
                    found.add(m.group(0))

    return found


def _strip_shell_comment(line: str) -> str:
    """Strip an unquoted ``# ...`` comment from a shell or YAML line."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and not in_single:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def scan_text_env_source(source: str) -> set[str]:
    """Extract ``TORCH_TPU_INTERNAL_*`` names outside comments in shell/YAML files."""
    if "TORCH_TPU_INTERNAL_" not in source:
        return set()
    found: set[str] = set()
    for line in source.splitlines():
        code = _strip_shell_comment(line)
        for match in _INTERNAL_ENV_RE.findall(code):
            found.add(match)
    return found


def scan_file(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        source = handle.read()
    if path.endswith(PY_EXT):
        found = scan_python_source(source, filename=path)
    elif path.endswith(TEXT_ENV_EXTS):
        found = scan_text_env_source(source)
    else:
        found = set()
    return sorted(found)


def collect(repo_root: str, only: Optional[list[str]] = None) -> dict[str, list[str]]:
    """Collect ``symbol -> sorted relpaths`` across the repo or ``only`` files."""
    by_symbol: dict[str, set[str]] = {}
    if only is not None:
        paths = [
            os.path.join(repo_root, rel)
            for rel in sorted(set(only))
            if _is_in_scan_scope(rel) and os.path.isfile(os.path.join(repo_root, rel))
        ]
    else:
        paths = list(_iter_scanned_files(repo_root))

    for path in paths:
        rel = _rel(path, repo_root)
        for sym in scan_file(path):
            by_symbol.setdefault(sym, set()).add(rel)
    return {sym: sorted(files) for sym, files in sorted(by_symbol.items())}


def load_baseline(
    repo_root: str, baseline_path: Optional[str] = None
) -> dict[str, list[str]]:
    path = baseline_path or os.path.join(repo_root, BASELINE_PATH)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {sym: sorted(set(files)) for sym, files in payload.items()}


def write_baseline(
    repo_root: str,
    entries: dict[str, list[str]],
    baseline_path: Optional[str] = None,
) -> str:
    path = baseline_path or os.path.join(repo_root, BASELINE_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        sym: sorted(set(files)) for sym, files in sorted(entries.items()) if files
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return path


def compare(
    current: dict[str, list[str]],
    baseline: dict[str, list[str]],
    checked_files: Optional[set[str]] = None,
) -> tuple[list[str], list[str]]:
    """Return ``(violations, improvements)`` as human-readable lines.

    Both ``current`` and ``baseline`` map ``symbol -> sorted list of relpaths``.
    When ``checked_files`` is ``None``, a full-repo scan was performed and
    files absent from ``current`` are reported as improvements. When
    ``checked_files`` is provided (``--files`` mode), only those files are
    evaluated so unstaged files are never reported as removed.
    """
    violations: list[str] = []
    improvements: list[str] = []

    for sym in sorted(set(current) | set(baseline)):
        cur_files = set(current.get(sym, ()))
        base_files = set(baseline.get(sym, ()))
        if checked_files is not None:
            cur_files &= checked_files
            base_files &= checked_files
        for rel in sorted(cur_files - base_files):
            violations.append(
                f"{rel}: {sym} (not in baseline; use public torch.tpu / TORCH_TPU_* API)"
            )
        for rel in sorted(base_files - cur_files):
            improvements.append(f"{rel}: removed {sym}")

    return violations, improvements


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=_repo_root())
    parser.add_argument(
        "--baseline",
        default=None,
        help="override path to the baseline JSON file",
    )
    parser.add_argument(
        "--write-baseline",
        action="store_true",
        help="record the current internal TorchTPU API usages as the new baseline",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        help="only check these files (pre-commit passes the staged set)",
    )
    args = parser.parse_args(argv)

    repo_root = os.path.abspath(args.repo_root)

    if args.write_baseline:
        entries = collect(repo_root)
        path = write_baseline(repo_root, entries, baseline_path=args.baseline)
        total = sum(len(v) for v in entries.values())
        n_files = len({f for files in entries.values() for f in files})
        print(
            f"wrote {_rel(path, repo_root)}: {total} reference(s) across "
            f"{len(entries)} internal TorchTPU symbol(s) in {n_files} file(s)"
        )
        return 0

    only: Optional[list[str]] = None
    checked_files: Optional[set[str]] = None
    if args.files is not None:
        only = []
        for raw in args.files:
            rel = _rel(os.path.abspath(raw), repo_root)
            if _is_in_scan_scope(rel):
                only.append(rel)
        if not only:
            return 0
        checked_files = set(only)

    current = collect(repo_root, only=only)
    baseline = load_baseline(repo_root, baseline_path=args.baseline)
    violations, improvements = compare(current, baseline, checked_files=checked_files)

    for line in improvements:
        print(f"improved: {line}")
    if improvements:
        print(
            "\nInternal TorchTPU API usage went down. Run "
            "`python3 tools/plugin/check_torchtpu_internal_apis.py --write-baseline` "
            "to lock the gain in.\n"
        )

    if violations:
        print("New internal TorchTPU API usage detected:\n", file=sys.stderr)
        for line in violations:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nUse public torch.tpu / TORCH_TPU_* APIs instead. If an internal "
            "API is genuinely unavoidable, rerun with --write-baseline and "
            "justify it in the PR description.",
            file=sys.stderr,
        )
        return 1

    scope = f"{len(checked_files)} file(s)" if checked_files is not None else "repo"
    print(f"Internal TorchTPU API check passed ({scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
