# SPDX-License-Identifier: Apache-2.0
"""Tests for the plugin debt ratchet: hooks, runtime patches, fork-only core API.

``tools/plugin/check_plugin_ratchets.py`` counts, from source, what sglang_tpu
needs from core, and ``fork_only_api.py`` finds the core API it uses that the
pinned upstream commit lacks. A counter the parser silently misses lets debt
grow unchecked, so these tests pin the parsing down on small synthetic trees.

Runs on CPU; needs no TPU hardware.
"""

import ast
import collections
import contextlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)

# The CPU gate installs python/ only; an installed sglang_tpu still wins.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)


def _load_tool(filename: str, name: str):
    """Import a tools/plugin/ script without putting tools/ on sys.path."""
    path = os.path.join(_REPO_ROOT, "tools", "plugin", filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ratchets = _load_tool("check_plugin_ratchets.py", "_plugin_ratchets_under_test")
inventory = ratchets.inventory
fork_only_api = ratchets.fork_only_api


# An upstream tree, the fork's changes on top of it, and a plugin that reaches
# into both. Fork-only: module forkmod, symbols a:fork_only_fn and
# pkg:fork_star (through a star import), methods SRTPlatform.fork_method and
# DeviceMixin.dm_fork. SRTPlatform.fork_unused is fork-only but only an
# unrelated plugin class defines it.
_UPSTREAM = {
    "python/sglang/__init__.py": "",
    "python/sglang/srt/__init__.py": "",
    "python/sglang/srt/a.py": "x = 1\n",
    "python/sglang/srt/pkg/__init__.py": "from .impl import *\n",
    "python/sglang/srt/pkg/impl.py": "def starred(): ...\n",
    "python/sglang/srt/lazy.py": "def __getattr__(name): ...\n",
    "python/sglang/srt/platforms/__init__.py": "",
    "python/sglang/srt/platforms/device_mixin.py": """
        class DeviceMixin:
            def dm_shared(self): ...
        """,
    "python/sglang/srt/platforms/interface.py": """
        from sglang.srt.platforms.device_mixin import DeviceMixin

        class SRTPlatform(DeviceMixin):
            def shared(self): ...
        """,
}
_FORK = {
    "python/sglang/srt/a.py": "x = 1\ndef fork_only_fn(): ...\n",
    "python/sglang/srt/forkmod.py": "",
    "python/sglang/srt/pkg/impl.py": "def starred(): ...\ndef fork_star(): ...\n",
    "python/sglang/srt/platforms/device_mixin.py": """
        class DeviceMixin:
            def dm_shared(self): ...
            def dm_fork(self): ...
        """,
    "python/sglang/srt/platforms/interface.py": """
        from sglang.srt.platforms.device_mixin import DeviceMixin

        class SRTPlatform(DeviceMixin):
            def shared(self): ...
            def fork_method(self): ...
            def fork_unused(self): ...
        """,
}
_PLUGIN = {
    "sglang_tpu/__init__.py": "",
    "sglang_tpu/platform.py": """
        from sglang.srt.platforms.interface import SRTPlatform
        from sglang.srt.a import x, fork_only_fn
        from sglang.srt import forkmod
        from sglang.srt.pkg import starred, fork_star
        from sglang.srt.lazy import served_by_getattr
        from sglang.srt.missing import optional_dependency

        class Base(SRTPlatform):
            def shared(self): ...
            def fork_method(self): ...

        class Leaf(Base):
            def dm_fork(self): ...

        class Unrelated:
            def fork_unused(self): ...
        """,
    "sglang_tpu/hooks/__init__.py": """
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks.extra import hook_specs as extra_hooks

        def _wrap(*args): ...

        HOOKS: list[tuple] = [
            ("sglang.srt.a.x", _wrap, HookType.AROUND),
        ]
        HOOKS.extend(extra_hooks())

        if envs.SGLANG_TPU_ENABLE_GATED.get():
            from sglang_tpu.hooks.gated import hook_specs as gated_hooks

            HOOKS.extend(gated_hooks())
        """,
    "sglang_tpu/hooks/gated.py": """
        def hook_specs():
            from sglang.srt.plugins.hook_registry import HookType

            return [("sglang.srt.a.fork_only_fn", print, HookType.AROUND)]
        """,
    "sglang_tpu/multimodal_gen/hooks.py": """
        from sglang.multimodal_gen.runtime.platforms.plugins import HookType

        _DIT = "sglang.multimodal_gen.dit.Model"
        MEGAKERNEL_HOOKS = [
            (f"{_DIT}.forward", "run_forward", HookType.AROUND),
            ("sglang.multimodal_gen.stage.Stage.run", "refuse", HookType.BEFORE),
        ]
        """,
    "sglang_tpu/hooks/extra.py": """
        def hook_specs():
            from sglang.srt.plugins.hook_registry import HookType

            pkg = "sglang.srt.pkg"
            return [
                (f"{pkg}.starred", print, HookType.AFTER),
                (pkg + ".impl.starred", print, HookType.BEFORE),
            ]
        """,
    "sglang_tpu/patches.py": """
        import sglang.srt.a as a_module

        def apply_tpu_patches():
            _patch_a()

        def _patch_a():
            a_module.x = 2
        """,
}

_FORK_ONLY = fork_only_api.ForkOnlyApi(
    modules=["sglang.srt.forkmod"],
    symbols=["sglang.srt.a:fork_only_fn", "sglang.srt.pkg:fork_star"],
    platform_methods=["DeviceMixin.dm_fork", "SRTPlatform.fork_method"],
)


def _write(root: str, files: dict[str, str]) -> None:
    for relpath, text in files.items():
        path = os.path.join(root, relpath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(textwrap.dedent(text).lstrip("\n"))


def _git(root: str, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _fork_repo(root: str) -> str:
    """A git repo whose first commit is "upstream"; returns that commit."""
    _git(root, "init", "-q")
    _write(root, _UPSTREAM)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-gpg-sign", "-m", "upstream")
    upstream = _git(root, "rev-parse", "HEAD")
    _write(
        root,
        {**_FORK, **_PLUGIN, fork_only_api.UPSTREAM_PIN_PATH: f"# pin\n{upstream}\n"},
    )
    return upstream


def _run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = ratchets.main(list(argv))
    return code, out.getvalue()


class TestHookInventory(CustomTestCase):
    def test_static_hooks_cover_the_runtime_registry(self):
        """Hooks a provider adds through ``HOOKS.extend(provider())`` were invisible
        to the source count (68 counted, 156 registered), so they escaped the ratchet."""
        import sglang_tpu.hooks

        static = collections.Counter(
            h.target for h in inventory.collect_hooks(_REPO_ROOT)
        )
        runtime = collections.Counter(target for target, _, _ in sglang_tpu.hooks.HOOKS)
        self.assertEqual(runtime - static, collections.Counter())

    def test_provider_targets_resolve_through_local_strings(self):
        with tempfile.TemporaryDirectory() as root:
            _write(root, _PLUGIN)
            targets = [
                h.target
                for h in inventory.collect_hooks(root)
                if h.source != inventory.DIFFUSION_HOOKS_SOURCE
            ]
        self.assertEqual(
            targets,
            [
                "sglang.srt.a.x",
                "sglang.srt.pkg.starred",
                "sglang.srt.pkg.impl.starred",
                "sglang.srt.a.fork_only_fn",
            ],
        )

    def test_provider_targets_expand_string_sequence_comprehensions(self):
        files = {
            "sglang_tpu/hooks/__init__.py": """
                from sglang_tpu.hooks.comp import hook_specs as comp_specs
                HOOKS = []
                HOOKS.extend(comp_specs())
            """,
            "sglang_tpu/hooks/comp.py": """
                _TARGETS = ("sglang.srt.a.first", "sglang.srt.b.second")
                def hook_specs():
                    return [(t, h, HookType.AFTER) for t in _TARGETS]
            """,
        }
        with tempfile.TemporaryDirectory() as root:
            _write(root, files)
            targets = [h.target for h in inventory.collect_hooks(root)]
        self.assertEqual(targets, ["sglang.srt.a.first", "sglang.srt.b.second"])

    def test_hooks_behind_an_env_flag_and_diffusion_hooks_are_counted(self):
        """The true-on-policy block and the diffusion hook lists (30 hooks) were
        invisible to the count, so they could grow unchecked."""
        with tempfile.TemporaryDirectory() as root:
            _write(root, _PLUGIN)
            hooks = inventory.collect_hooks(root)
        self.assertIn(
            ("sglang.srt.a.fork_only_fn", "sglang_tpu/hooks/gated.py"),
            [(h.target, h.source) for h in hooks],
        )
        self.assertEqual(
            [h.target for h in hooks if h.source == inventory.DIFFUSION_HOOKS_SOURCE],
            [
                "sglang.multimodal_gen.dit.Model.forward",
                "sglang.multimodal_gen.stage.Stage.run",
            ],
        )

    def test_every_hook_registration_site_is_counted(self):
        """A new ``HookRegistry.register`` caller, or a ``HOOKS.extend`` nested where
        the parser does not look, would register hooks the ratchet never sees."""
        sources = {h.source for h in inventory.collect_hooks(_REPO_ROOT)}
        registering = set()
        for dirpath, _, filenames in os.walk(os.path.join(_REPO_ROOT, "sglang_tpu")):
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as handle:
                    if "HookRegistry.register(" in handle.read():
                        registering.add(os.path.relpath(path, _REPO_ROOT))
        self.assertEqual(
            registering, {inventory.HOOKS_SOURCE, inventory.DIFFUSION_HOOKS_SOURCE}
        )

        with open(os.path.join(_REPO_ROOT, inventory.HOOKS_SOURCE)) as handle:
            module = ast.parse(handle.read())
        imported = {
            alias.asname or alias.name: node.module
            for node in ast.walk(module)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        for node in ast.walk(module):
            added = inventory._hooks_addition(ast.Expr(node))
            if isinstance(added, ast.Call) and isinstance(added.func, ast.Name):
                provider = imported[added.func.id].replace(".", "/") + ".py"
                self.assertIn(provider, sources, f"line {node.lineno}")

    def test_hook_module_is_the_longest_prefix_with_a_source_file(self):
        with tempfile.TemporaryDirectory() as root:
            _write(root, {**_UPSTREAM, **_PLUGIN})
            cases = {
                "sglang.srt.pkg.impl.starred": "sglang.srt.pkg.impl",
                "sglang.srt.pkg.starred": "sglang.srt.pkg",
                "sglang.srt.platforms.interface.SRTPlatform.shared": (
                    "sglang.srt.platforms.interface"
                ),
                "sglang_tpu.hooks.extra.hook_specs": "sglang_tpu.hooks.extra",
                # A deleted module: the closest package that remains.
                "sglang.srt.gone.Thing.method": "sglang.srt",
            }
            for target, module in cases.items():
                self.assertEqual(ratchets.hook_module(target, root), module, target)


class TestForkOnlyApi(CustomTestCase):
    def test_finds_fork_only_modules_symbols_and_platform_methods(self):
        """Star imports and ``__getattr__`` count as definitions; an import that fails
        in the fork too, and a method on a non-platform class, do not count."""
        with (
            tempfile.TemporaryDirectory() as upstream,
            tempfile.TemporaryDirectory() as fork,
        ):
            _write(upstream, _UPSTREAM)
            _write(fork, {**_UPSTREAM, **_FORK, **_PLUGIN})
            api = fork_only_api.collect(fork, fork_only_api.disk_tree(upstream))
        self.assertEqual(api, _FORK_ONLY)

    def test_reads_the_pinned_commit_from_git_objects(self):
        with tempfile.TemporaryDirectory() as root:
            upstream = _fork_repo(root)
            api = fork_only_api.collect(root, fork_only_api.git_tree(root, upstream))
            self.assertEqual(api, _FORK_ONLY)
            with self.assertRaises(fork_only_api.UpstreamUnavailable):
                fork_only_api.git_tree(root, "0" * 40)


class TestUpstreamPin(CustomTestCase):
    def test_set_pin_resolves_the_revision_and_keeps_the_comments(self):
        with tempfile.TemporaryDirectory() as root:
            upstream = _fork_repo(root)
            _git(root, "tag", "synced")
            _write(root, {fork_only_api.UPSTREAM_PIN_PATH: "# pin\n" + "0" * 40 + "\n"})
            self.assertEqual(fork_only_api.set_pin(root, "synced"), upstream)
            self.assertEqual(fork_only_api.read_pin(root), upstream)
            with open(os.path.join(root, fork_only_api.UPSTREAM_PIN_PATH)) as handle:
                self.assertTrue(handle.read().startswith("# pin\n"))
            with self.assertRaises(fork_only_api.UpstreamUnavailable):
                fork_only_api.set_pin(root, "no-such-rev")

    def test_a_hand_made_sync_that_leaves_the_pin_behind_is_reported(self):
        """Both syncs since the pin was added were merged by hand, not by the bot
        that bumps it."""
        with tempfile.TemporaryDirectory() as root:
            pinned = _fork_repo(root)
            _git(root, "add", "-A")
            _git(root, "commit", "-q", "--no-gpg-sign", "-m", "fork")
            self.assertIsNone(fork_only_api.merged_upstream(root))

            _git(root, "checkout", "-q", "-b", "up", pinned)
            _write(root, {"python/sglang/srt/new_upstream.py": ""})
            _git(root, "add", "-A")
            _git(root, "commit", "-q", "--no-gpg-sign", "-m", "upstream 2")
            newer = _git(root, "rev-parse", "HEAD")
            _git(root, "checkout", "-q", "-")
            _git(root, "merge", "-q", "--no-edit", "--no-gpg-sign", "up")
            _git(
                root,
                "remote",
                "add",
                "upstream",
                "https://github.com/sgl-project/sglang.git",
            )
            _git(root, "update-ref", "refs/remotes/upstream/main", newer)
            self.assertEqual(fork_only_api.merged_upstream(root), newer)

            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 0)
            code, out = _run("--repo-root", root)
            self.assertEqual(code, 0)
            self.assertIn(f"--set-pin {newer[:10]}", out)

            fork_only_api.set_pin(root, newer)
            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 0)
            self.assertNotIn("--set-pin", _run("--repo-root", root)[1])


class TestCompare(CustomTestCase):
    BASELINE = ratchets.PluginDebt(
        hooks={"sglang.srt.a": 2, "sglang.srt.b": 1},
        patches={"_patch_a": ["sglang.srt.a.f", "sglang.srt.a.g"]},
        fork_only=fork_only_api.ForkOnlyApi(modules=["m"], symbols=["s:x"]),
    )

    def test_growth_is_a_violation(self):
        current = self.BASELINE._replace(
            hooks={"sglang.srt.a": 3, "sglang.srt.b": 1, "sglang.srt.c": 1},
            patches={
                "_patch_a": ["sglang.srt.a.f", "sglang.srt.a.g", "sglang.srt.a.h"],
                "_patch_new": [],
            },
            fork_only=fork_only_api.ForkOnlyApi(
                modules=["m"],
                symbols=["s:x", "s:y"],
                platform_methods=["SRTPlatform.p"],
            ),
        )
        violations, improvements = ratchets.compare(current, self.BASELINE)
        self.assertEqual(improvements, [])
        for expected in (
            "sglang.srt.a: 3 hook(s), baseline 2",
            "sglang.srt.c: 1 hook(s), baseline 0",
            "_patch_a() now also assigns sglang.srt.a.h",
            "new runtime patch _patch_new()",
            "s:y: new fork-only core symbol",
            "SRTPlatform.p: new fork-only platform method",
        ):
            self.assertTrue(any(expected in v for v in violations), expected)
        self.assertEqual(len(violations), 6)

    def test_shrinking_is_an_improvement_not_a_violation(self):
        current = self.BASELINE._replace(
            hooks={"sglang.srt.a": 1},
            patches={"_patch_a": ["sglang.srt.a.f"]},
            fork_only=fork_only_api.ForkOnlyApi(symbols=["s:x"]),
        )
        violations, improvements = ratchets.compare(current, self.BASELINE)
        self.assertEqual(violations, [])
        self.assertEqual(len(improvements), 4)

    def test_unreadable_upstream_skips_only_the_fork_only_counters(self):
        current = self.BASELINE._replace(hooks={"sglang.srt.a": 3}, fork_only=None)
        violations, _ = ratchets.compare(current, self.BASELINE)
        self.assertEqual(len(violations), 1)
        self.assertIn("sglang.srt.a: 3 hook(s)", violations[0])


class TestCommandLine(CustomTestCase):
    def test_a_new_hook_warns_and_write_baseline_locks_it_in(self):
        with tempfile.TemporaryDirectory() as root:
            _fork_repo(root)
            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 0)
            self.assertEqual(_run("--repo-root", root)[0], 0)

            hooks = os.path.join(root, "sglang_tpu/hooks/__init__.py")
            with open(hooks, "a", encoding="utf-8") as handle:
                handle.write(
                    'HOOKS.append(("sglang.srt.a.fork_only_fn", _wrap, HookType.AROUND))\n'
                )
            code, out = _run("--repo-root", root)
            self.assertEqual(code, 1)
            self.assertIn("sglang.srt.a: 3 hook(s), baseline 2", out)
            code, out = _run("--repo-root", root, "--warn-only")
            self.assertEqual(code, 0)
            self.assertIn("sglang.srt.a: 3 hook(s), baseline 2", out)

            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 0)
            self.assertEqual(_run("--repo-root", root)[0], 0)

    def test_a_missing_pinned_commit_skips_fork_only_counters_without_failing(self):
        """A shallow clone lacks the pinned commit; pre-commit must still pass."""
        with tempfile.TemporaryDirectory() as root:
            _fork_repo(root)
            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 0)
            _write(root, {fork_only_api.UPSTREAM_PIN_PATH: "0" * 40 + "\n"})
            code, out = _run("--repo-root", root)
            self.assertEqual(code, 0)
            self.assertIn("fork-only counters skipped", out)
            self.assertEqual(_run("--repo-root", root, "--write-baseline")[0], 2)


if __name__ == "__main__":
    unittest.main()
