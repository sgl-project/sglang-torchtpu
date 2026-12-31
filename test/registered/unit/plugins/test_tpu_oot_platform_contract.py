# SPDX-License-Identifier: Apache-2.0
"""Contract test for the out-of-tree TPU platform (wave 0 of the plugin migration).

``sglang_tpu.platform.TpuOOTPlatform`` declares ``PlatformEnum.OOT``, which turns
on every ``is_out_of_tree()`` gate in ``python/sglang/srt``. Those gates call
platform methods the in-tree TPU platform never had to answer, and the base
``SRTPlatform`` / ``DeviceMixin`` implementations of several are bare
``raise NotImplementedError``. The contract: for every platform method reachable
from an OOT gate, the TPU side of the class hierarchy has an opinion. "Not
supported on TPU" is an opinion; inheriting the base stub means nobody looked.

The gate inventory is recomputed from source on every run by
``tools/plugin/gate_audit.py``, so an upstream sync that adds a gate calling a
new platform method fails here. That alarm is the point of the file.

Runs on CPU; needs no TPU hardware and does not import ``torch_tpu``.
"""

import ast
import importlib.util
import os
import sys
import unittest
from typing import Optional
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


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


gate_audit = _load_tool("gate_audit.py", "_tpu_gate_audit")
tpu_debt = _load_tool("check_tpu_branches.py", "_tpu_debt_ratchet")
inventory = _load_tool("inventory.py", "_tpu_inventory")


# Gate-reachable methods the TPU platform does not answer; the list only shrinks.
KNOWN_UNANSWERED = {
    "get_device_core_count": (
        "Defined on no platform class; its callers (triton, wave, batch-invariant "
        "ops) are unreachable from TPU. Belongs upstream."
    ),
}


def _defining_class(cls: type, name: str) -> Optional[type]:
    for klass in cls.__mro__:
        if name in klass.__dict__:
            return klass
    return None


class TestTpuOOTPlatformContract(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.platforms.device_mixin import PlatformEnum
        from sglang.srt.platforms.interface import SRTPlatform
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        cls.PlatformEnum = PlatformEnum
        cls.SRTPlatform = SRTPlatform
        cls.TpuSRTPlatform = TpuSRTPlatform
        cls.TpuOOTPlatform = TpuOOTPlatform
        cls.platform = TpuOOTPlatform()
        # Anything resolved above these in the MRO is an unconsidered default.
        cls.tpu_owned = (TpuOOTPlatform, TpuSRTPlatform)

        cls.gates = gate_audit.audit_tree(_REPO_ROOT)
        cls.required = gate_audit.required_platform_methods(cls.gates)

    # -- identity ----------------------------------------------------------

    def test_declares_out_of_tree(self):
        self.assertEqual(self.TpuOOTPlatform._enum, self.PlatformEnum.OOT)
        self.assertTrue(self.platform.is_out_of_tree())

    def test_still_reports_as_tpu(self):
        """The core tree's is_tpu() sites must keep seeing True."""
        self.assertTrue(self.platform.is_tpu())

    def test_post_load_prepares_then_binds_kimi_k3_only(self):
        import torch

        from sglang.srt.models.kimi_k3 import KimiK3LinearForCausalLM

        calls = MagicMock()
        with (
            patch("sglang_tpu.kimi_k3.kda_weights.bind_packed_kda_weights", calls.pack),
            patch(
                "sglang_tpu.hooks.attn_residual.prepare_attn_residual_kernel",
                calls.prepare,
            ),
            patch("sglang_tpu.kimi_k3.static_fp8.bind_static_fp8", calls.bind),
            patch(
                "sglang_tpu.kimi_k3.logits_gather.bind_logits_allreduce_gather",
                calls.logits,
            ),
            patch("sglang_tpu.kimi_k3.param_layout.store_decode_params", calls.store),
        ):
            self.platform.process_model_after_loading(torch.nn.Linear(1, 1))
            self.assertEqual(calls.mock_calls, [])
            model = KimiK3LinearForCausalLM.__new__(KimiK3LinearForCausalLM)
            self.platform.process_model_after_loading(model)
        # The KDA operand is packed from the weights post_load_weights bound;
        # the fp8 binder releases weights, so it runs after the attn-res prep;
        # store_decode_params only touches the KDA o_norm weights it keeps; the
        # logits gather binder only wraps the logits processor.
        self.assertEqual(
            [c[0] for c in calls.mock_calls],
            ["pack", "prepare", "bind", "logits", "store"],
        )
        self.assertTrue(all(c.args == (model,) for c in calls.mock_calls))
        self.assertFalse(self.platform.is_cuda())
        self.assertFalse(self.platform.is_cpu())

    def test_subclasses_the_in_tree_platform(self):
        """Every factory is inherited, not copied."""
        self.assertTrue(issubclass(self.TpuOOTPlatform, self.TpuSRTPlatform))

    # -- the gate contract -------------------------------------------------

    def test_gate_audit_finds_the_core_gates(self):
        self.assertGreater(len(self.gates), 0, "gate audit found nothing")
        self.assertGreater(len(self.required), 0, "no platform methods reached")

    def test_every_gate_reachable_method_has_a_tpu_opinion(self):
        unanswered = {}
        for method, sites in self.required.items():
            if method in KNOWN_UNANSWERED:
                continue
            owner = _defining_class(self.TpuOOTPlatform, method)
            if owner is None:
                unanswered[method] = ("not defined on any class in the MRO", sites)
            elif owner not in self.tpu_owned:
                unanswered[method] = (
                    f"resolves to {owner.__name__}, not the TPU platform",
                    sites,
                )

        if unanswered:
            lines = [
                "Platform methods reached from an is_out_of_tree() gate that the "
                "TPU platform does not answer:"
            ]
            for method, (why, sites) in sorted(unanswered.items()):
                lines.append(f"  {method}: {why}")
                for site in sites:
                    lines.append(f"      gate at {site}")
            lines.append(
                "Implement each on sglang_tpu.platform.TpuOOTPlatform, or add it "
                "to KNOWN_UNANSWERED in this file with the reason it cannot be."
            )
            self.fail("\n".join(lines))

    def test_known_unanswered_list_is_not_stale(self):
        now_answered = [
            method
            for method in KNOWN_UNANSWERED
            if _defining_class(self.TpuOOTPlatform, method) in self.tpu_owned
        ]
        self.assertEqual(
            now_answered,
            [],
            "these are implemented now; delete them from KNOWN_UNANSWERED",
        )

    def test_known_unanswered_entries_are_still_reachable(self):
        unreachable = [m for m in KNOWN_UNANSWERED if m not in self.required]
        self.assertEqual(
            unreachable,
            [],
            "no is_out_of_tree() gate reaches these; drop them from KNOWN_UNANSWERED",
        )

    # -- backend initialisation -------------------------------------------

    def test_init_backend_defers_outside_the_worker_bootstrap(self):
        """The import-time call from model_runner.py must not initialize the backend."""
        from sglang_tpu.platform import _WORKER_BOOTSTRAP_MARKER

        with patch.dict(os.environ, {"WORLD_SIZE": "1"}, clear=False):
            os.environ.pop(_WORKER_BOOTSTRAP_MARKER, None)
            with patch.object(self.TpuSRTPlatform, "init_backend") as in_tree_init:
                self.platform.init_backend()
            in_tree_init.assert_not_called()

    def test_init_backend_runs_inside_the_worker_bootstrap(self):
        """The worker bootstrap's call must do the real work."""
        from sglang_tpu.platform import _WORKER_BOOTSTRAP_MARKER

        with patch.dict(os.environ, {_WORKER_BOOTSTRAP_MARKER: "dp1_dprank0_tp1"}):
            with patch.object(self.TpuSRTPlatform, "init_backend") as in_tree_init:
                self.platform.init_backend()
            in_tree_init.assert_called_once()

    def test_worker_bootstrap_marker_is_set_by_the_worker_env(self):
        """The marker is only meaningful while the worker bootstrap sets it."""
        import inspect

        from sglang_tpu import worker_env
        from sglang_tpu.platform import _WORKER_BOOTSTRAP_MARKER

        source = inspect.getsource(worker_env.monkey_patch_torch_tpu_env)
        self.assertIn(f'os.environ["{_WORKER_BOOTSTRAP_MARKER}"] = ', source)

    # -- DSA / sparse attention -------------------------------------------

    def test_dsa_kv_pool_cls_matches_in_tree_platform(self):
        """Mode B inherits the TPU DSA KV pool selection for both non-DCP and DCP."""
        from types import SimpleNamespace

        from sglang_tpu.kv_pool import (
            TpuDcpSplitMLATokenToKVPool,
            TpuSplitMLATokenToKVPool,
        )

        owner = _defining_class(self.TpuOOTPlatform, "get_dsa_kv_pool_cls")
        self.assertIn(owner, self.tpu_owned)

        in_tree = self.TpuSRTPlatform()
        for attn_dcp_size, expected in (
            (1, TpuSplitMLATokenToKVPool),
            (2, TpuDcpSplitMLATokenToKVPool),
        ):
            with (
                self.subTest(attn_dcp_size=attn_dcp_size),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(attn_dcp_size=attn_dcp_size),
                ),
            ):
                oot_cls = self.platform.get_dsa_kv_pool_cls()
                self.assertIs(oot_cls, expected)
                self.assertIs(oot_cls, in_tree.get_dsa_kv_pool_cls())

    # -- speculative decoding ---------------------------------------------

    def test_supported_speculative_algorithms_are_real_algorithms(self):
        """Catches an upstream rename of a SpeculativeAlgorithm member."""
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.platform import _SUPPORTED_SPEC_ALGORITHMS

        known = {member.name for member in SpeculativeAlgorithm}
        self.assertTrue(
            _SUPPORTED_SPEC_ALGORITHMS <= known,
            f"unknown algorithms claimed: {sorted(_SUPPORTED_SPEC_ALGORITHMS - known)}",
        )

    def test_dspark_is_supported_unconditionally(self):
        """DSPARK is unconditionally served by TpuBlockSpecWorker on TPU."""
        self.assertTrue(self.platform.supports_speculative_algorithm("DSPARK"))

    def test_claimed_draft_backends_are_registered(self):
        from sglang_tpu.platform import _SUPPORTED_DRAFT_ATTENTION_BACKENDS

        registered = self._registered_draft_backends()
        missing = _SUPPORTED_DRAFT_ATTENTION_BACKENDS - (
            self._draft_backend_keys() | registered
        )
        self.assertEqual(
            missing,
            set(),
            "claimed draft backends neither draft_utils nor the plugin's draft "
            f"registry provides: {sorted(missing)}",
        )
        for backend in (
            "pallas_tpu_rpa_v3",
            "pallas_tpu_rpa_batched",
            "pallas_tpu_mla",
        ):
            with self.subTest(backend=backend):
                self.assertTrue(
                    self.platform.supports_speculative_draft_attention_backend(
                        "DFLASH", backend
                    )
                )

    def test_default_draft_backend_matches_between_mode_a_and_mode_b(self):
        """Both Mode A (TpuSRTPlatform) and Mode B (TpuOOTPlatform) supply the
        same DFLASH draft backend allowlist and default via platform hooks."""
        from sglang.srt.arg_groups import speculative_hook
        from sglang.srt.arg_groups.overrides import resolution_result
        from sglang.srt.server_args import ServerArgs
        from sglang_tpu.platform import (
            _DEFAULT_DRAFT_ATTENTION_BACKEND,
            _SUPPORTED_DRAFT_ATTENTION_BACKENDS,
        )

        self.assertIn(
            _DEFAULT_DRAFT_ATTENTION_BACKEND, _SUPPORTED_DRAFT_ATTENTION_BACKENDS
        )
        for platform_cls in (self.TpuSRTPlatform, self.TpuOOTPlatform):
            with self.subTest(platform=platform_cls.__name__):
                platform = platform_cls()
                self.assertEqual(
                    platform.get_default_speculative_draft_attention_backend("DFLASH"),
                    _DEFAULT_DRAFT_ATTENTION_BACKEND,
                )
                args = ServerArgs(
                    model_path="dummy",
                    device="tpu",
                    speculative_algorithm="DFLASH",
                    speculative_draft_model_path="draft",
                    speculative_num_draft_tokens=4,
                    speculative_draft_attention_backend=None,
                )
                with (
                    patch.object(speculative_hook, "current_platform", platform),
                    patch.object(
                        speculative_hook,
                        "attention_backends_of",
                        return_value=(None, None),
                    ),
                ):
                    speculative_hook._resolve_dflash_draft_attention_backend(args)
                self.assertEqual(
                    resolution_result(args, "speculative_draft_attention_backend"),
                    _DEFAULT_DRAFT_ATTENTION_BACKEND,
                )

    def test_speculative_queries_reject_unsupported_inputs(self):
        self.assertFalse(self.platform.supports_speculative_algorithm("NGRAM"))
        self.assertTrue(self.platform.supports_speculative_algorithm("eagle3"))
        self.assertFalse(
            self.platform.supports_speculative_draft_attention_backend(
                "DFLASH", "flashinfer"
            )
        )
        self.assertFalse(
            self.platform.supports_speculative_draft_attention_backend(
                "NGRAM", "pallas_tpu_rpa_v3"
            )
        )
        with self.assertRaises(ValueError):
            self.platform.get_default_speculative_draft_attention_backend("NGRAM")

    def test_speculative_cache_locs_fn_is_not_overridden(self):
        """Core still branches on _is_tpu for this; one implementation only."""
        self.assertIsNone(self.platform.get_speculative_cache_locs_fn())

    # -- memory ------------------------------------------------------------

    def test_device_memory_capacity_matches_mode_a(self):
        """Mode B reported HBM here; above 60 GiB that floors the mamba/GDN
        pre-capture activation reserve at 10 GiB, shrinking the KV pool."""
        from sglang.srt.utils import device

        for platform in (self.TpuSRTPlatform(), self.platform):
            with (
                self.subTest(platform=type(platform).__name__),
                patch.object(device, "current_platform", platform),
                patch.object(
                    type(platform), "get_device_total_memory", return_value=96 << 30
                ),
            ):
                self.assertIsNone(device.get_device_memory_capacity("tpu"))

    # -- profiler ----------------------------------------------------------

    def test_profiler_activity_str_and_activity(self):
        """Activity name is "TPU" and maps to PrivateUse1 (aliased as TPU by torch_tpu)."""
        import torch

        name = self.platform.get_torch_profiler_activity_str()
        activity = self.platform.get_torch_profiler_activity()
        self.assertEqual(name, "TPU")
        self.assertIs(activity, torch.profiler.ProfilerActivity.PrivateUse1)
        if hasattr(torch.profiler.ProfilerActivity, name):
            self.assertIs(getattr(torch.profiler.ProfilerActivity, name), activity)

    # -- activation and packaging -----------------------------------------

    def test_activate_answers_auto_discovery_and_tpu_oot(self):
        import logging

        from sglang_tpu import PLATFORM_CLASS_PATH, activate

        for selected in (None, "", "tpu_oot"):
            with (
                self.subTest(platform=selected, installed=True),
                _platform_env(selected),
                _torch_tpu_installed(True),
            ):
                self.assertEqual(activate(), PLATFORM_CLASS_PATH)

        with _platform_env("tpu"), _torch_tpu_installed(True):
            self.assertIsNone(activate())

        # Unset or empty SGLANG_PLATFORM on a non-TPU host must stay silent;
        # explicit SGLANG_PLATFORM=tpu_oot warns when torch_tpu is absent.
        for selected in (None, ""):
            with (
                self.subTest(platform=selected, installed=False),
                _platform_env(selected),
                _torch_tpu_installed(False),
                self.assertNoLogs("sglang_tpu", level=logging.WARNING),
            ):
                self.assertIsNone(activate())

        with (
            _platform_env("tpu_oot"),
            _torch_tpu_installed(False),
            self.assertLogs("sglang_tpu", level=logging.WARNING) as logs,
        ):
            self.assertIsNone(activate())
        self.assertTrue(any("tpu_oot" in msg for msg in logs.output))

    def test_advertised_class_path_resolves_to_this_class(self):
        import pkgutil

        from sglang_tpu import PLATFORM_CLASS_PATH

        self.assertIs(pkgutil.resolve_name(PLATFORM_CLASS_PATH), self.TpuOOTPlatform)

    def test_entry_point_names_match_the_packaging_metadata(self):
        from sglang_tpu import ENTRY_POINT_NAME, INTREE_ENTRY_POINT_NAME

        declared = {
            (ep.group, ep.name): ep.value
            for ep in _declared_entry_points("pyproject.toml", "sglang-tpu")
        }
        self.assertEqual(
            declared.get((PLATFORM_GROUP, ENTRY_POINT_NAME)), "sglang_tpu:activate"
        )
        self.assertEqual(
            declared.get((PLATFORM_GROUP, INTREE_ENTRY_POINT_NAME)),
            "sglang_tpu:activate_intree",
        )

    def test_in_tree_entry_point_serves_mode_a_only_when_selected(self):
        """Mode A answers only an explicit SGLANG_PLATFORM=tpu; mode B owns auto-discovery."""
        import pkgutil

        from sglang_tpu import INTREE_PLATFORM_CLASS_PATH, activate_intree

        cls = pkgutil.resolve_name(INTREE_PLATFORM_CLASS_PATH)
        self.assertIs(cls, self.TpuSRTPlatform)
        self.assertEqual(cls._enum, self.PlatformEnum.TPU)
        with _platform_env("tpu"):
            with _torch_tpu_installed(True):
                self.assertEqual(activate_intree(), INTREE_PLATFORM_CLASS_PATH)
            with _torch_tpu_installed(False):
                self.assertIsNone(activate_intree())
        for selected in (None, "", "tpu_oot"):
            with self.subTest(platform=selected), _platform_env(selected):
                with _torch_tpu_installed(True):
                    self.assertIsNone(activate_intree())

    def test_core_metadata_names_no_tpu_entry_point(self):
        """The fork's sglang dist leaves both TPU identities to sglang-tpu."""
        for core in ("python/pyproject.toml", "python/pyproject_tpu.toml"):
            groups = {ep.group for ep in _declared_entry_points(core, "sglang")}
            self.assertEqual(groups & {PLATFORM_GROUP, PLUGINS_GROUP}, set(), core)
        with open(os.path.join(_REPO_ROOT, "python", "BUILD.bazel")) as f:
            core_bazel = f.read()
        self.assertNotIn(PLATFORM_GROUP, core_bazel)
        self.assertNotIn(PLUGINS_GROUP, core_bazel)

    def test_bazel_dist_info_matches_the_packaging_metadata(self):
        """Bazel's sglang-tpu dist-info matches pyproject.toml's entry points."""
        declared: dict[str, set[str]] = {}
        for ep in _declared_entry_points("pyproject.toml", "sglang-tpu"):
            declared.setdefault(ep.group, set()).add(f"{ep.name} = {ep.value}")

        with open(os.path.join(_REPO_ROOT, "BUILD.bazel"), encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename="BUILD.bazel")

        bazel_eps = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kw = {k.arg: k.value for k in node.keywords}
            if (
                "name" in kw
                and isinstance(kw["name"], ast.Constant)
                and kw["name"].value == "tpu_dist_info"
            ):
                bazel_eps = {
                    group: set(entries)
                    for group, entries in ast.literal_eval(kw["entry_points"]).items()
                }
                break

        self.assertIsNotNone(bazel_eps, "//:tpu_dist_info is gone")
        self.assertEqual(bazel_eps, declared)
        self.assertIn("tpu = sglang_tpu:activate_intree", bazel_eps[PLATFORM_GROUP])
        self.assertIn("tpu_oot = sglang_tpu:activate", bazel_eps[PLATFORM_GROUP])
        self.assertIn(
            "tpu_oot_hooks = sglang_tpu.hooks:register", bazel_eps[PLUGINS_GROUP]
        )

    def test_worker_hooks_are_declared(self):
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.hooks import HOOKS
        from sglang_tpu.hooks.attn_residual import register_attn_residual_ops
        from sglang_tpu.hooks.attn_tp import device_supports_input_scattered
        from sglang_tpu.hooks.moe_topk import (
            biased_grouped_topk,
            biased_topk,
            register_router_topk,
        )
        from sglang_tpu.hooks.pipeline_parallel import check_pipeline_parallel_compat
        from sglang_tpu.hooks.twolevel_allreduce import (
            all_reduce as twolevel_all_reduce,
        )
        from sglang_tpu.hooks.twolevel_allreduce import (
            merged_moe_all_reduce as twolevel_merged_moe_all_reduce,
        )

        self.assertIn(
            (
                "sglang.srt.layers.layer_boundary.adapters.attention."
                "_device_supports_input_scattered",
                device_supports_input_scattered,
                HookType.AROUND,
            ),
            HOOKS,
        )

        self.assertIn(
            (
                "sglang.srt.arg_groups.validation_hook.check_pipeline_parallel_compat",
                check_pipeline_parallel_compat,
                HookType.AROUND,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.distributed.parallel_state.GroupCoordinator.all_reduce",
                twolevel_all_reduce,
                HookType.AROUND,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.models.kimi_k3.merged_moe_all_reduce",
                twolevel_merged_moe_all_reduce,
                HookType.AROUND,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.layers.moe.topk.TopK.__init__",
                register_router_topk,
                HookType.AFTER,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.layers.moe.topk.biased_topk_impl",
                biased_topk,
                HookType.AROUND,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.layers.moe.topk.biased_grouped_topk_impl",
                biased_grouped_topk,
                HookType.AROUND,
            ),
            HOOKS,
        )
        self.assertIn(
            (
                "sglang.srt.models.kimi_k3.KimiK3LinearModel.__init__",
                register_attn_residual_ops,
                HookType.AFTER,
            ),
            HOOKS,
        )

    # -- helpers -----------------------------------------------------------

    def _read_core(self, relpath: str) -> str:
        path = os.path.join(_REPO_ROOT, "python", "sglang", "srt", relpath)
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()

    def _registered_draft_backends(self) -> set:
        """Names sglang_tpu registers with register_draft_attention_backend."""
        path = os.path.join(_REPO_ROOT, "sglang_tpu", "tpu_platform.py")
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        names = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "register_draft_attention_backend"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                names.add(node.args[0].value)
        return names

    def _draft_backend_keys(self) -> set:
        """Dispatch-dict keys in speculative/draft_utils.py, parsed not imported."""
        tree = ast.parse(self._read_core("speculative/draft_utils.py"))
        keys = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key in node.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        keys.add(key.value)
        return keys


PLATFORM_GROUP = "sglang.srt.platforms"
PLUGINS_GROUP = "sglang.srt.plugins"


def _platform_env(selected: Optional[str], allowed_plugins: Optional[str] = None):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("SGLANG_PLATFORM", "SGLANG_PLUGINS")
    }
    if selected is not None:
        env["SGLANG_PLATFORM"] = selected
    if allowed_plugins is not None:
        env["SGLANG_PLUGINS"] = allowed_plugins
    return patch.dict(os.environ, env, clear=True)


def _torch_tpu_installed(installed: bool):
    """find_spec("torch_tpu") as on a TPU host (or not); the CPU env has no torch_tpu."""
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name == "torch_tpu":
            return object() if installed else None
        return real_find_spec(name, *args, **kwargs)

    return patch("importlib.util.find_spec", side_effect=find_spec)


def _declared_entry_points(pyproject_relpath: str, dist_name: str) -> list:
    """Entry points a pyproject declares, as installed-metadata lookalikes."""
    import pkgutil
    import re
    from types import SimpleNamespace

    section = re.compile(r'^\[project\.entry-points\."([^"]+)"\]$')
    dist = SimpleNamespace(name=dist_name)
    eps, group = [], None
    with open(os.path.join(_REPO_ROOT, pyproject_relpath), encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("["):
                match = section.match(line)
                group = match.group(1) if match else None
            elif group and "=" in line and not line.startswith("#"):
                name, value = (part.strip().strip('"') for part in line.split("=", 1))
                eps.append(
                    SimpleNamespace(
                        name=name,
                        value=value,
                        group=group,
                        dist=dist,
                        load=lambda value=value: pkgutil.resolve_name(value),
                    )
                )
    return eps


class TestTpuPluginHooksLoad(CustomTestCase):
    """Platform and hooks under every way of selecting TPU, with both dists installed."""

    @staticmethod
    def _installed(core_pyproject: str):
        installed = _declared_entry_points(
            core_pyproject, "sglang"
        ) + _declared_entry_points("pyproject.toml", "sglang-tpu")

        def entry_points(group):
            return [ep for ep in installed if ep.group == group]

        return entry_points

    def _loaded_general_plugins(
        self,
        core_pyproject: str,
        selected: Optional[str],
        allowed_plugins: Optional[str] = None,
    ):
        from sglang.srt import plugins

        with (
            _platform_env(selected, allowed_plugins),
            patch.object(plugins, "entry_points", self._installed(core_pyproject)),
        ):
            loaded = plugins.load_plugins_by_group(
                plugins.GENERAL_PLUGINS_GROUP,
                excluded_dists=plugins._get_excluded_dists(),
            )
        return [func for func, _dist in loaded.values()]

    def _resolved_platform(self, core_pyproject: str, selected: Optional[str]):
        from sglang.srt import platforms, plugins

        entry_points = self._installed(core_pyproject)
        with (
            _platform_env(selected),
            _torch_tpu_installed(True),
            patch.object(plugins, "entry_points", entry_points),
            patch.object(platforms, "entry_points", entry_points),
        ):
            return type(platforms._resolve_platform())

    def test_hooks_load_once_in_both_modes_and_with_the_platform_unset(self):
        """One dist provides tpu and tpu_oot, so neither selection excludes its hooks."""
        from sglang_tpu.hooks import register

        for core_pyproject in ("python/pyproject.toml", "python/pyproject_tpu.toml"):
            for selected in ("tpu", "tpu_oot", None):
                with self.subTest(pyproject=core_pyproject, platform=selected):
                    self.assertEqual(
                        self._loaded_general_plugins(core_pyproject, selected),
                        [register],
                    )

    def test_sglang_plugins_allowlist_selects_tpu_oot_hooks_in_mode_a(self):
        """Mode-A allowlists must name tpu_oot_hooks; the retired tpu_hooks loads nothing."""
        from sglang_tpu.hooks import register

        for core_pyproject in ("python/pyproject.toml", "python/pyproject_tpu.toml"):
            with self.subTest(pyproject=core_pyproject, plugins="tpu_oot_hooks"):
                self.assertEqual(
                    self._loaded_general_plugins(
                        core_pyproject, "tpu", allowed_plugins="tpu_oot_hooks"
                    ),
                    [register],
                )
            with self.subTest(pyproject=core_pyproject, plugins="tpu_hooks"):
                self.assertEqual(
                    self._loaded_general_plugins(
                        core_pyproject, "tpu", allowed_plugins="tpu_hooks"
                    ),
                    [],
                )

    def test_platform_resolves_to_the_mode_of_the_selection(self):
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        expected = {
            None: TpuOOTPlatform,
            "tpu": TpuSRTPlatform,
            "tpu_oot": TpuOOTPlatform,
        }
        for core_pyproject in ("python/pyproject.toml", "python/pyproject_tpu.toml"):
            for selected, cls in expected.items():
                with self.subTest(pyproject=core_pyproject, platform=selected):
                    self.assertIs(
                        self._resolved_platform(core_pyproject, selected), cls
                    )

    def test_register_is_idempotent_and_tpu_only(self):
        """Both entry points run when the platform is unset; non-TPU hosts load them too."""
        from types import SimpleNamespace

        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        from sglang_tpu import hooks

        target = "sglang.srt.utils.device.get_device_name"
        fake_hook = (target, lambda result, *a, **k: result, HookType.AFTER)
        for is_tpu, expected in ((True, 1), (False, 0)):
            with self.subTest(is_tpu=is_tpu):
                HookRegistry.reset()
                self.addCleanup(HookRegistry.reset)
                platform = SimpleNamespace(is_tpu=lambda is_tpu=is_tpu: is_tpu)
                with (
                    patch.object(hooks, "HOOKS", [fake_hook]),
                    patch.object(hooks, "_registered", False),
                    patch("sglang.srt.platforms.current_platform", platform),
                ):
                    hooks.register()
                    hooks.register()
                self.assertEqual(len(HookRegistry._hooks.get(target, [])), expected)


class TestTpuDebtRatchet(CustomTestCase):
    """The ratchet must catch an increase; its failure mode is a silent pass."""

    def test_tpu_is_recognised_only_as_a_whole_path_word(self):
        self.assertTrue(
            tpu_debt.names_tpu("python/sglang/srt/layers/moe/tpu_moe_utils.py")
        )
        self.assertTrue(
            tpu_debt.names_tpu("python/sglang/multimodal_gen/runtime/platforms/tpu.py")
        )
        self.assertFalse(
            tpu_debt.names_tpu("python/sglang/srt/managers/auxiliary_output.py")
        )

    def test_shims_are_not_debt(self):
        """All vacated shims are retired; _is_shim still honours SHIM_PATHS."""
        self.assertEqual(tpu_debt.SHIM_PATHS, ())
        self.assertFalse(
            tpu_debt._is_shim("python/sglang/srt/layers/attention/pallas/__init__.py")
        )
        with patch.object(
            tpu_debt,
            "SHIM_PATHS",
            ("python/sglang/srt/example_shim/",),
        ):
            self.assertTrue(tpu_debt._is_shim("python/sglang/srt/example_shim/x.py"))
            self.assertFalse(tpu_debt._is_shim("python/sglang/srt/speculative/x.py"))

    def test_imports_are_not_counted_as_branches(self):
        source = "from sglang.srt.utils import is_tpu\nimport sglang.srt.utils as u\n"
        self.assertEqual(self._count(tpu_debt.count_tpu_branches, source), 0)

    def test_calls_and_attribute_reads_are_counted(self):
        source = (
            "from sglang.srt.utils import is_tpu\n"
            "def f(p):\n"
            "    if is_tpu():\n"
            "        return p.is_tpu()\n"
            "    return _is_tpu\n"
        )
        self.assertEqual(self._count(tpu_debt.count_tpu_branches, source), 3)

    def test_plugin_imports_are_counted_at_any_scope(self):
        source = (
            "import sglang_tpu\n"
            "from sglang_tpu.kv_pool import X\n"
            "from sglang_tpuish import Y\n"
            "def f():\n"
            "    from sglang_tpu import patches\n"
        )
        self.assertEqual(self._count(tpu_debt.count_plugin_imports, source), 3)

    def test_an_added_branch_is_a_violation(self):
        baseline = tpu_debt.Debt(branches={"python/sglang/srt/a.py": 2})
        current = tpu_debt.Debt(branches={"python/sglang/srt/a.py": 3})
        violations, _ = tpu_debt.compare(current, baseline, partial=False)
        self.assertEqual(len(violations), 1)
        self.assertIn("baseline 2", violations[0])

    def test_an_added_plugin_import_is_a_violation(self):
        baseline = tpu_debt.Debt(imports={"python/sglang/srt/a.py": 1})
        current = tpu_debt.Debt(imports={"python/sglang/srt/a.py": 2})
        violations, _ = tpu_debt.compare(current, baseline, partial=False)
        self.assertEqual(len(violations), 1)
        self.assertIn("sglang_tpu", violations[0])

    def test_a_removed_branch_is_an_improvement_not_a_violation(self):
        baseline = tpu_debt.Debt(branches={"python/sglang/srt/a.py": 2})
        current = tpu_debt.Debt(branches={"python/sglang/srt/a.py": 1})
        violations, improvements = tpu_debt.compare(current, baseline, partial=False)
        self.assertEqual(violations, [])
        self.assertEqual(len(improvements), 1)

    def test_a_new_tpu_module_is_a_violation_even_under_files_mode(self):
        current = tpu_debt.Debt(modules=["python/sglang/srt/layers/tpu_thing.py"])
        for partial in (False, True):
            violations, _ = tpu_debt.compare(current, tpu_debt.Debt(), partial=partial)
            self.assertEqual(len(violations), 1, f"partial={partial}")

    def test_a_missing_file_is_not_read_as_progress_under_files_mode(self):
        baseline = tpu_debt.Debt(
            branches={"python/sglang/srt/a.py": 2},
            imports={"python/sglang/srt/a.py": 1},
            modules=["python/sglang/srt/b/tpu.py"],
        )
        _, improvements = tpu_debt.compare(tpu_debt.Debt(), baseline, partial=True)
        self.assertEqual(improvements, [])

    def test_committed_baseline_matches_the_tree(self):
        """Catches a hand-edited or stale baseline."""
        current = tpu_debt.collect(_REPO_ROOT)
        baseline = tpu_debt.load_baseline(_REPO_ROOT)
        violations, _ = tpu_debt.compare(current, baseline, partial=False)
        self.assertEqual(
            violations,
            [],
            "run `python tools/plugin/check_tpu_branches.py --write-baseline`",
        )

    def _count(self, counter, source: str) -> int:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
            handle.write(source)
            path = handle.name
        try:
            return counter(path)
        finally:
            os.unlink(path)


# Attributes a patch creates on a core class rather than replaces.
ADDED_BY_PATCHES = {
    "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache._write_back_copy_ahead",
}


class TestTpuPatchInventory(CustomTestCase):
    def test_every_patched_core_attribute_exists(self):
        """After an upstream rename, a setattr patch adds a dead attribute and the
        renamed code runs unpatched, silently."""
        import pkgutil

        targets = [
            (patch.name, target)
            for patch in inventory.collect_patches(_REPO_ROOT)
            for target in patch.targets
            if target.startswith("sglang.")
        ]
        self.assertGreater(len(targets), 0)
        missing = []
        for name, target in targets:
            try:
                pkgutil.resolve_name(target)
                exists = True
            except (ImportError, AttributeError):
                exists = False
            if exists == (target in ADDED_BY_PATCHES):
                missing.append(f"{name}: {target}")
        self.assertEqual(
            missing,
            [],
            "Retarget a patch whose core attribute is gone; list one the patch adds "
            "on purpose in ADDED_BY_PATCHES, and drop it once core defines it.",
        )


if __name__ == "__main__":
    unittest.main()
