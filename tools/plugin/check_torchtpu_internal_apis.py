# SPDX-License-Identifier: Apache-2.0
"""Ratchet on internal/deprecated TorchTPU APIs and env vars in sglang-torchtpu.

Prevents new references to private or deprecated TorchTPU interfaces from being
introduced while ongoing migrations shrink the baseline:

1. ``torch_tpu._internal`` imports and text references.
2. Private ``torch.tpu._*`` / ``torch.tpu.<sub>._*`` accesses and imports
   (dunder names such as ``__name__`` are ignored).
3. Deprecated ``torch.tpu.*`` aliases superseded by ``torch.accelerator.*``.
4. ``TORCH_TPU_INTERNAL_*`` environment variable references.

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
import subprocess
import sys
import warnings
from typing import Callable, Iterator, Optional

# Files are parsed, not imported; their SyntaxWarnings are not this tool's output.
warnings.simplefilter("ignore", SyntaxWarning)

BASELINE_PATH = os.path.join("tools", "plugin", "torchtpu_internal_api_baseline.json")

EXCLUDED_PATHS = frozenset(
    {
        ".pre-commit-config.yaml",
        "tools/plugin/check_torchtpu_internal_apis.py",
        "tools/plugin/torchtpu_internal_api_baseline.json",
        "test/registered/unit/plugins/test_check_torchtpu_internal_apis.py",
    }
)
_SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv"})

# Deprecated torch.tpu.* aliases superseded by torch.accelerator.* on torch>=2.11.
DEPRECATED_TORCH_TPU_ATTRS = frozenset(
    {
        "current_device",
        "current_stream",
        "device",
        "device_count",
        "empty_cache",
        "is_available",
        "set_device",
        "set_stream",
        "synchronize",
    }
)

_INTERNAL_PREFIX = "torch_tpu._internal"
_INTERNAL_ENV_RE = re.compile(r"\bTORCH_TPU_INTERNAL_[A-Z0-9_]+\b")
_INTERNAL_MOD_RE = re.compile(r"\btorch_tpu\._internal(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_TORCH_TPU_CHAIN_RE = re.compile(
    r"\btorch\.tpu\.([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)
_TPU_WORD_RE = re.compile(r"\btpu\b")


def _rel(path: str, repo_root: str) -> str:
    return os.path.relpath(path, repo_root).replace(os.sep, "/")


def _is_private_attr(name: str) -> bool:
    return (
        len(name) > 1
        and name.startswith("_")
        and not (name.startswith("__") and name.endswith("__"))
    )


def _is_disallowed_torch_tpu_attr(name: str) -> bool:
    return _is_private_attr(name) or name in DEPRECATED_TORCH_TPU_ATTRS


def _is_in_scan_scope(rel_path: str) -> bool:
    return rel_path not in EXCLUDED_PATHS


def _iter_scanned_files(repo_root: str) -> Iterator[str]:
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_root, "ls-files", "-z"],
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                if os.path.isfile(full) and _is_in_scan_scope(_rel(full, repo_root)):
                    yield full
        return

    for raw in sorted(out.decode("utf-8", errors="surrogateescape").split("\0")):
        if raw and _is_in_scan_scope(raw):
            full = os.path.join(repo_root, raw)
            if os.path.isfile(full):
                yield full


def _may_contain_torchtpu_ref(source: str) -> bool:
    return (
        "torch_tpu" in source
        or ".tpu" in source
        or "TORCH_TPU_INTERNAL_" in source
        or '"tpu"' in source
        or "'tpu'" in source
        or ("from torch import" in source and _TPU_WORD_RE.search(source) is not None)
    )


def _attr_path(node: ast.AST) -> tuple[str, ...]:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return ()
    parts.append(node.id)
    return tuple(reversed(parts))


def _disallowed_tpu_symbol(parts: tuple[str, ...]) -> Optional[str]:
    if not parts:
        return None
    if _is_disallowed_torch_tpu_attr(parts[0]):
        return f"torch.tpu.{parts[0]}"
    for idx in range(1, len(parts)):
        if _is_private_attr(parts[idx]):
            return "torch.tpu." + ".".join(parts[: idx + 1])
    return None


def _is_getattr_of(
    node: ast.AST, attr_name: str, obj_check: Callable[[ast.AST], bool]
) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
        and len(node.args) >= 2
        and obj_check(node.args[0])
        and isinstance(node.args[1], ast.Constant)
        and node.args[1].value == attr_name
    )


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(
                node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            ids.add(id(node.body[0].value))
    return ids


def _scan_python_ast(source: str, filename: str = "<string>") -> set[str]:
    tree = ast.parse(source, filename=filename)
    found: set[str] = set()
    torch_aliases: set[str] = set()
    tpu_aliases: set[str] = set()
    torch_tpu_aliases: set[str] = set()
    tpu_sub_aliases: dict[str, tuple[str, ...]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "torch":
                    torch_aliases.add(alias.asname or "torch")
                elif name == "torch_tpu":
                    torch_tpu_aliases.add(alias.asname or "torch_tpu")
                elif name == "torch.tpu":
                    (tpu_aliases if alias.asname else torch_aliases).add(
                        alias.asname or "torch"
                    )
                elif name.startswith("torch.tpu."):
                    sub_parts = tuple(name[len("torch.tpu.") :].split("."))
                    if any(_is_private_attr(p) for p in sub_parts):
                        found.add(name)
                    if alias.asname:
                        tpu_sub_aliases[alias.asname] = sub_parts
                    else:
                        torch_aliases.add("torch")
                elif name == _INTERNAL_PREFIX or name.startswith(
                    f"{_INTERNAL_PREFIX}."
                ):
                    found.add(name)

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch":
                for alias in node.names:
                    if alias.name == "tpu":
                        tpu_aliases.add(alias.asname or "tpu")
            elif mod == "torch_tpu":
                for alias in node.names:
                    if alias.name == "_internal":
                        found.add(_INTERNAL_PREFIX)
            elif mod == _INTERNAL_PREFIX or mod.startswith(f"{_INTERNAL_PREFIX}."):
                for alias in node.names:
                    found.add(f"{mod}.{alias.name}")
            elif mod == "torch.tpu":
                for alias in node.names:
                    if _is_disallowed_torch_tpu_attr(alias.name):
                        found.add(f"torch.tpu.{alias.name}")
                    elif alias.name != "*":
                        tpu_sub_aliases[alias.asname or alias.name] = (alias.name,)
            elif mod.startswith("torch.tpu."):
                sub = mod[len("torch.tpu.") :].split(".", 1)[0]
                for alias in node.names:
                    if _is_private_attr(sub) or _is_private_attr(alias.name):
                        found.add(f"{mod}.{alias.name}")

    def _is_torch_expr(n: ast.AST) -> bool:
        return isinstance(n, ast.Name) and n.id in torch_aliases

    def _is_tpu_expr(n: ast.AST) -> bool:
        if isinstance(n, ast.Name) and n.id in tpu_aliases:
            return True
        if isinstance(n, ast.Attribute) and n.attr == "tpu" and _is_torch_expr(n.value):
            return True
        return _is_getattr_of(n, "tpu", _is_torch_expr)

    # Track `tpu = torch.tpu` and `tpu = getattr(torch, "tpu", None)` aliases.
    if torch_aliases or tpu_aliases:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_tpu_expr(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        tpu_aliases.add(target.id)

    parent_attr_values = {
        id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)
    }

    if torch_aliases or tpu_aliases or torch_tpu_aliases or tpu_sub_aliases:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                path = _attr_path(node)
                if (
                    len(path) >= 2
                    and path[0] in torch_tpu_aliases
                    and path[1] == "_internal"
                    and id(node) not in parent_attr_values
                ):
                    found.add("torch_tpu." + ".".join(path[1:]))
                    continue
                parts: tuple[str, ...] = ()
                if len(path) >= 3 and path[0] in torch_aliases and path[1] == "tpu":
                    parts = path[2:]
                elif len(path) >= 2 and path[0] in tpu_aliases:
                    parts = path[1:]
                elif len(path) >= 2 and path[0] in tpu_sub_aliases:
                    parts = (*tpu_sub_aliases[path[0]], *path[1:])
                sym = _disallowed_tpu_symbol(parts)
                if sym is not None:
                    found.add(sym)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "getattr"
                and len(node.args) >= 2
                and _is_tpu_expr(node.args[0])
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and _is_disallowed_torch_tpu_attr(node.args[1].value)
            ):
                found.add(f"torch.tpu.{node.args[1].value}")

    # Scan non-docstring string literals against a fixed snapshot of the AST
    # symbols so sibling string literals with nested prefixes do not suppress
    # each other depending on AST walk order.
    ast_symbols = set(found)
    docstrings = _docstring_node_ids(tree)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            found.update(_scan_text(node.value, ast_symbols))

    return found


def _scan_text(source: str, existing: set[str]) -> set[str]:
    found: set[str] = set(_INTERNAL_ENV_RE.findall(source))
    for chain in _TORCH_TPU_CHAIN_RE.findall(source):
        sym = _disallowed_tpu_symbol(tuple(chain.split(".")))
        if sym is not None and not any(
            s == sym or s.startswith(f"{sym}.") for s in existing
        ):
            found.add(sym)
    for mod in _INTERNAL_MOD_RE.findall(source):
        # Avoid duplicating a prefix already captured more specifically by AST
        # (e.g. `from torch_tpu._internal.pallas import jax_op`).
        prefix = f"{mod}."
        if not any(s == mod or s.startswith(prefix) for s in existing):
            found.add(mod)
    return found


def scan_file(path: str) -> list[str]:
    with open(path, "rb") as handle:
        raw = handle.read()
    if b"\x00" in raw:
        return []
    source = raw.decode("utf-8", errors="replace")
    if not _may_contain_torchtpu_ref(source):
        return []
    if path.endswith(".py"):
        return sorted(_scan_python_ast(source, filename=path))
    return sorted(_scan_text(source, set()))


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


def load_baseline(repo_root: str) -> dict[str, list[str]]:
    path = os.path.join(repo_root, BASELINE_PATH)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {sym: sorted(set(files)) for sym, files in payload.items()}


def write_baseline(repo_root: str, entries: dict[str, list[str]]) -> str:
    path = os.path.join(repo_root, BASELINE_PATH)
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
    """Return ``(violations, improvements)`` as human-readable lines."""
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
                f"{rel}: {sym} (not in baseline; use public torch.tpu / "
                "torch.accelerator / TORCH_TPU_* API)"
            )
        for rel in sorted(base_files - cur_files):
            improvements.append(f"{rel}: removed {sym}")

    return violations, improvements


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", default=_repo_root())
    parser.add_argument("--write-baseline", action="store_true")
    parser.add_argument("--files", nargs="*")
    args = parser.parse_args(argv)

    if args.write_baseline and args.files is not None:
        parser.error("--write-baseline cannot be combined with --files")

    repo_root = os.path.abspath(args.repo_root)

    if args.write_baseline:
        entries = collect(repo_root)
        path = write_baseline(repo_root, entries)
        total = sum(len(v) for v in entries.values())
        n_files = len({f for files in entries.values() for f in files})
        print(
            f"wrote {_rel(path, repo_root)}: {total} reference(s) across "
            f"{len(entries)} internal/deprecated TorchTPU symbol(s) in {n_files} file(s)"
        )
        return 0

    only: Optional[list[str]] = None
    checked_files: Optional[set[str]] = None
    if args.files is not None:
        only = []
        for raw in args.files:
            full = (
                os.path.abspath(raw)
                if os.path.isabs(raw)
                else os.path.normpath(os.path.join(repo_root, raw))
            )
            if os.path.commonpath([repo_root, full]) != repo_root:
                parser.error(f"--files path is outside --repo-root: {raw}")
            rel = _rel(full, repo_root)
            if _is_in_scan_scope(rel):
                only.append(rel)
        if not only:
            return 0
        checked_files = set(only)

    current = collect(repo_root, only=only)
    baseline = load_baseline(repo_root)
    violations, improvements = compare(current, baseline, checked_files=checked_files)

    for line in improvements:
        print(f"improved: {line}")
    if improvements:
        print(
            "\nInternal/deprecated TorchTPU API usage went down. Run "
            "`python3 tools/plugin/check_torchtpu_internal_apis.py --write-baseline` "
            "to lock the gain in.\n"
        )

    if violations:
        print("New internal/deprecated TorchTPU API usage detected:\n", file=sys.stderr)
        for line in violations:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nUse public torch.tpu / torch.accelerator / TORCH_TPU_* APIs instead. "
            "If genuinely unavoidable, rerun with --write-baseline and justify in the PR.",
            file=sys.stderr,
        )
        return 1

    scope = f"{len(checked_files)} file(s)" if checked_files is not None else "repo"
    print(f"Internal TorchTPU API check passed ({scope}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
