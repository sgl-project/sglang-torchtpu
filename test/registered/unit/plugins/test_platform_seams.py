# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the wave-1 platform seams: PlatformCapabilities, OotReplaceable
(directly and through a HookRegistry class REPLACE),
maybe_compile with PlatformCapabilities.eager_helpers. Runs without TPU hardware."""

import ast
import copy
import importlib
import os
import pickle
import re
import sys
import tempfile
import textwrap
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import msgspec
import torch

import sglang.srt.platforms as platforms_module
from sglang.srt.compilation import helper_compile
from sglang.srt.compilation.helper_compile import maybe_compile
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.plugins import hook_registry, oot_classes
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.plugins.oot_classes import (
    OotReplaceable,
    clear_oot_replacements,
    oot_base_class,
    register_oot_replacement,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)

# The CPU gate installs python/ only; an installed sglang_tpu still wins.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)


# Module level so pickle can find them by qualified name.
class _Base(OotReplaceable):
    def __init__(self, value, *, tag="base"):
        self.value = value
        self.tag = tag


class _Oot(_Base):
    def __init__(self, value, *, tag="base"):
        super().__init__(value, tag=tag)
        self.oot_init_ran = True


class _SubOfBase(_Base):
    pass


class _TpuLikeFp8LinearMethod(Fp8LinearMethod):
    pass


def _isolate_oot_registry(test):
    """Run ``test`` on an empty registry and put back what was registered before."""
    saved = dict(oot_classes._OOT_REPLACEMENTS)

    def restore():
        clear_oot_replacements()
        for base, replacement in saved.items():
            register_oot_replacement(base, replacement)

    clear_oot_replacements()
    test.addCleanup(restore)


def _subclasses_bypassing_replacements(package):
    """Classes in ``package`` that subclass a replaced base but not its replacement.

    Lookup is by exact type, so such a class never gets the replacement's
    behaviour; it must derive from the replacement instead.
    """
    found = []
    for base, replacement in oot_classes._OOT_REPLACEMENTS.items():
        pending, seen = list(base.__subclasses__()), set()
        while pending:
            cls = pending.pop()
            if cls in seen:
                continue
            seen.add(cls)
            pending.extend(cls.__subclasses__())
            in_package = cls.__module__ == package or cls.__module__.startswith(
                package + "."
            )
            if in_package and not issubclass(cls, replacement):
                found.append(f"{cls.__module__}.{cls.__qualname__}")
    return found


def _classes_deriving_from(names, root, package):
    """``{module.Class: module}`` for classes in ``package`` under ``root`` whose bases
    name one of ``names``, directly or through another such class (static, no imports).

    A base imported under another name (``import ... as Alias``) counts as the
    imported name.
    """
    sources = {}
    for path in Path(root, *package.split(".")).rglob("*.py"):
        parts = path.relative_to(root).with_suffix("").parts
        module = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        sources[module] = path.read_text(encoding="utf-8")
    names, found = set(names), {}
    grew = True
    while grew:
        grew = False
        for module, text in sources.items():
            if not any(name in text for name in names):
                continue
            tree = ast.parse(text)
            aliases = {
                alias.asname: alias.name.rpartition(".")[2]
                for node in ast.walk(tree)
                if isinstance(node, (ast.Import, ast.ImportFrom))
                for alias in node.names
                if alias.asname
            }
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                bases = set()
                for base in node.bases:
                    name = base.id if isinstance(base, ast.Name) else None
                    name = getattr(base, "attr", name)
                    bases.add(aliases.get(name, name))
                qualname = f"{module}.{node.name}"
                if bases & names and qualname not in found:
                    found[qualname] = module
                    grew |= node.name not in names
                    names.add(node.name)
    return found


# The registrations TpuSRTPlatform.init_backend() runs.
_TPU_REPLACEMENT_REGISTRATIONS = (
    "sglang_tpu.quantization.dense_fp8:register_dense_fp8_methods",
    "sglang_tpu.quantization.moe:register_moe_quantization_methods",
    "sglang_tpu.quantization.quark_mxfp4:register_quark_mxfp4_methods",
)

# Core classes the scan finds that need no replacement of their own: TPU never
# builds them, no TPU branch of the base applied to them, or their base only
# shares a replaced base's name (the scan matches names).
_CORE_SUBCLASSES_NOT_BUILT_ON_TPU = {
    "sglang.multimodal_gen.runtime.layers.quantization.flux3_prims_ts.Flux3Fp8LinearMethod": (
        "derives from the diffusion runtime's own Fp8LinearMethod, not the replaced one"
    ),
    "sglang.multimodal_gen.runtime.layers.quantization.fp8.BlockActivationFp8LinearMethod": (
        "derives from the diffusion runtime's own Fp8LinearMethod, not the replaced one"
    ),
    "sglang.multimodal_gen.runtime.layers.quantization.mxfp8.ComfyMXFP8LinearMethod": (
        "MXFP8 only; every TPU branch Fp8LinearMethod had skipped MXFP8"
    ),
    "sglang.multimodal_gen.runtime.layers.quantization.mxfp8_online.MXFP8OnlineLinearMethod": (
        "derives from the diffusion runtime's own Fp8LinearMethod, not the replaced one"
    ),
    "sglang.srt.hardware_backend.npu.quantization.block_fp8_moe.NPUBlockFp8MoEMethod": (
        "built only by the NPU quantization configs"
    ),
    "sglang.srt.hardware_backend.npu.quantization.online_moe_methods.NPUMXFP8OnlineMoEMethod": (
        "built only by the NPU quantization configs"
    ),
    "sglang.srt.hardware_backend.npu.quantization.online_moe_methods.NPUW4A8MXFP4OnlineMoEMethod": (
        "built only by the NPU quantization configs"
    ),
    "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe.CompressedTensorsWNA16TritonMoE": (
        "TpuCompressedTensorsConfig selects only the Pallas W4A16 scheme"
    ),
    "sglang.srt.models.inkling_common.dense_mlp._InklingUnquantizedFusedMoEMethod": (
        "Inkling's shared-expert MLP runs only Triton kernels"
    ),
}


def _fp8_block_config():
    return Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])


_CORE_SRT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(platforms_module.__file__))
)
_CLASS_DEF_RE = re.compile(r"^[ \t]*class[ \t]+(\w+)[ \t]*\(([^)]*)\)[ \t]*:", re.M)
# Prefilter only; the AST pass decides. Parsing all of core takes tens of seconds.
_EXACT_TYPE_NEAR_COMPARE_RE = re.compile(
    r"(?:type\([^()\n]*\)|__class__)(?:\.__(?:qual)?name__)?\s*"
    r"(?:\bis\b|==|!=|\bin\b)"
    r"|(?:\bis\b|==|!=|\bin\b)\s*type\("
    r"|=\s*(?:type\([^()\n]*\)|[\w.]+\.__class__)(?:\.__(?:qual)?name__)?\s*$",
    re.M,
)
_EQUALITY_OPS = (ast.Is, ast.IsNot, ast.Eq, ast.NotEq, ast.In, ast.NotIn)

# Exact checks core makes on purpose, keyed by path under sglang/srt: the
# replaceable classes each file may compare by exact type or name.
_EXACT_CLASS_CHECK_ALLOWLIST = {
    # GPU-only kernel paths; a platform substitute must not take them.
    "layers/quantization/fp8_activation.py": {"Fp8LinearMethod"},
    "layers/moe/flashinfer_megamoe.py": {"ModelOptNvFp4FusedMoEMethod"},
    "layers/moe/paged_experts/formats.py": {
        "CompressedTensorsW4A16Nvfp4MoE",
        "CompressedTensorsW8A8Fp8MoE",
        "CompressedTensorsWNA16MoE",
        "ModelOptNvFp4FusedMoEMethod",
    },
    # Classes no platform substitutes.
    "layers/logits_processor.py": {
        "ModelOptFp4LinearMethod",
        "ModelOptFp8LinearMethod",
        "ModelOptNvFp4A16LinearMethod",
        "UnquantizedEmbeddingMethod",
        "UnquantizedLinearMethod",
    },
    "models/inkling_common/attn.py": {"UnquantizedLinearMethod"},
    "models/qwen3_5.py": {"QuarkW8A8Fp8"},
    # KTEPWrapperMethod is never substituted; the WNA16 name lists include TPU's
    # in-tree class until the plugin substitutes it.
    "layers/moe/fused_moe_triton/layer.py": {
        "CompressedTensorsWNA16MoE",
        "CompressedTensorsWNA16TritonMoE",
        "KTEPWrapperMethod",
        "TpuCompressedTensorsWNA16MoE",
    },
}


def _replaceable_class_names(sources):
    """Core classes deriving from OotReplaceable, matched by base-class name."""
    bases = {}
    for source in sources:
        for match in _CLASS_DEF_RE.finditer(source):
            names = {
                b.split("[")[0].split(".")[-1].strip() for b in match[2].split(",")
            }
            bases.setdefault(match[1], set()).update(
                n for n in names if n and "=" not in n
            )
    found = {"OotReplaceable"}
    while grown := {c for c, b in bases.items() if c not in found and b & found}:
        found |= grown
    return found - {"OotReplaceable"}


def _is_exact_type_expr(node, type_vars):
    """``type(x)``, ``x.__class__``, either one's ``__name__``, or a name bound to one."""
    if isinstance(node, ast.Attribute) and node.attr in ("__name__", "__qualname__"):
        node = node.value
    if isinstance(node, ast.Call):
        return isinstance(node.func, ast.Name) and node.func.id == "type"
    if isinstance(node, ast.Attribute):
        return node.attr == "__class__"
    return isinstance(node, ast.Name) and node.id in type_vars


def _named_classes(node, *, replaceable, name_sets):
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set().union(
            *(
                _named_classes(e, replaceable=replaceable, name_sets=name_sets)
                for e in node.elts
            )
        )
    if isinstance(node, ast.Constant):
        return {node.value} & replaceable if isinstance(node.value, str) else set()
    if isinstance(node, ast.Name) and node.id in name_sets:
        return name_sets[node.id]
    if isinstance(node, ast.Name):
        return {node.id} & replaceable
    if isinstance(node, ast.Attribute):
        return {node.attr} & replaceable
    return set()


def _exact_class_checks(tree, replaceable):
    """(line, names) for each exact type or name comparison against ``replaceable``."""
    name_sets = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            strings = {
                n.value
                for n in ast.walk(node.value)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            }
            if isinstance(node.targets[0], ast.Name) and strings & replaceable:
                name_sets[node.targets[0].id] = strings & replaceable
    type_vars = {
        n.targets[0].id
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and len(n.targets) == 1
        and isinstance(n.targets[0], ast.Name)
        and _is_exact_type_expr(n.value, set())
    }
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left, *node.comparators]
        for left, op, right in zip(operands, node.ops, operands[1:]):
            if not isinstance(op, _EQUALITY_OPS):
                continue
            for typ, other in ((left, right), (right, left)):
                if _is_exact_type_expr(typ, type_vars):
                    names = _named_classes(
                        other, replaceable=replaceable, name_sets=name_sets
                    )
                    if names:
                        found.add((node.lineno, frozenset(names)))
    return found


def _core_exact_class_checks():
    sources = {}
    for dirpath, _, filenames in os.walk(_CORE_SRT_DIR):
        for filename in filenames:
            if filename.endswith(".py"):
                path = os.path.join(dirpath, filename)
                with open(path, encoding="utf-8") as f:
                    sources[os.path.relpath(path, _CORE_SRT_DIR)] = f.read()
    replaceable = _replaceable_class_names(sources.values())
    return sorted(
        (path, line, names)
        for path, source in sources.items()
        if _EXACT_TYPE_NEAR_COMPARE_RE.search(source)
        for line, names in _exact_class_checks(ast.parse(source), replaceable)
    )


class TestPlatformCapabilities(CustomTestCase):
    def test_upstream_fields_come_first_in_upstream_order(self):
        """Upstream's fields (sgl-project/sglang#35594, #45897) lead; a reorder breaks the sync merge."""
        self.assertEqual(
            PlatformCapabilities.__struct_fields__[:5],
            (
                "supports_triton",
                "graph_capture",
                "piecewise_graph",
                "hicache_device_kernels",
                "supports_pynccl",
            ),
        )

    def test_fork_fields_default_to_non_tpu_behaviour(self):
        """An adopting PR swaps `_is_tpu` for the field; a wrong default changes CUDA."""
        caps = SRTPlatform.capabilities
        self.assertFalse(caps.uniform_dp_padding)
        self.assertFalse(caps.rank_uniform_graphs)
        self.assertTrue(caps.device_p2p)
        self.assertFalse(caps.all_reduce_via_registered_op)
        self.assertFalse(caps.eager_helpers)

    def test_record_is_frozen_and_keyword_only(self):
        caps = PlatformCapabilities()
        with self.assertRaises(AttributeError):
            caps.uniform_dp_padding = True
        with self.assertRaises(TypeError):
            PlatformCapabilities(True)
        with self.assertRaises(TypeError):
            PlatformCapabilities(no_such_field=True)


class TestTpuCapabilities(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        cls.TpuSRTPlatform = TpuSRTPlatform
        cls.TpuOOTPlatform = TpuOOTPlatform

    def test_modes_a_and_b_share_one_record(self):
        self.assertIs(
            self.TpuOOTPlatform.capabilities, self.TpuSRTPlatform.capabilities
        )

    def test_tpu_record_differs_from_default_exactly_here(self):
        """Snapshot: a flag flipped here flips every adopted core site on TPU."""
        tpu = msgspec.structs.asdict(self.TpuSRTPlatform.capabilities)
        default = msgspec.structs.asdict(PlatformCapabilities())
        changed = {name: tpu[name] for name in tpu if tpu[name] != default[name]}
        self.assertEqual(
            changed,
            {
                "uniform_dp_padding": True,
                "rank_uniform_graphs": True,
                "device_p2p": False,
                "all_reduce_via_registered_op": True,
                "eager_helpers": True,
            },
        )


class TestOotReplaceable(CustomTestCase):
    def setUp(self):
        _isolate_oot_registry(self)

    def test_construction_without_registration_is_unchanged(self):
        obj = _Base(1, tag="x")
        self.assertIs(type(obj), _Base)
        self.assertEqual((obj.value, obj.tag), (1, "x"))

    def test_registered_base_builds_the_replacement_with_its_init(self):
        register_oot_replacement(_Base, _Oot)
        obj = _Base(7, tag="t")
        self.assertIs(type(obj), _Oot)
        self.assertEqual((obj.value, obj.tag, obj.oot_init_ran), (7, "t", True))

    def test_lookup_is_exact_type(self):
        """Subclasses of the base and the replacement itself construct unchanged."""
        register_oot_replacement(_Base, _Oot)
        self.assertIs(type(_SubOfBase(1)), _SubOfBase)
        self.assertIs(type(_Oot(1)), _Oot)

    def test_deepcopy_and_pickle_keep_the_concrete_class(self):
        register_oot_replacement(_Base, _Oot)
        obj = _Base(3, tag="p")
        for clone in (copy.deepcopy(obj), pickle.loads(pickle.dumps(obj))):
            self.assertIs(type(clone), _Oot)
            self.assertEqual((clone.value, clone.tag), (3, "p"))

    def test_registration_rejects_invalid_pairs(self):
        with self.assertRaises(TypeError):
            register_oot_replacement(_Base, object)
        with self.assertRaises(TypeError):
            register_oot_replacement(_Base, _Base)
        with self.assertRaises(TypeError):
            register_oot_replacement(dict, type("D", (dict,), {}))

    def test_double_registration_is_refused(self):
        register_oot_replacement(_Base, _Oot)
        with self.assertRaises(ValueError):
            register_oot_replacement(_Base, type("Other", (_Base,), {}))

    def test_registering_the_same_pair_again_is_a_no_op(self):
        register_oot_replacement(_Base, _Oot)
        register_oot_replacement(_Base, _Oot)
        self.assertIs(type(_Base(1)), _Oot)
        self.assertIs(oot_base_class(_Oot), _Base)

    def test_one_class_cannot_replace_two_bases(self):
        both = type("Both", (_SubOfBase,), {})
        register_oot_replacement(_Base, both)
        with self.assertRaises(ValueError):
            register_oot_replacement(_SubOfBase, both)

    def test_replacement_class_maps_back_to_its_base(self):
        register_oot_replacement(_Base, _Oot)
        self.assertIs(oot_base_class(_Oot), _Base)
        self.assertIs(oot_base_class(_SubOfBase), _SubOfBase)

    def test_quant_and_scheme_bases_are_replaceable(self):
        from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
        from sglang.srt.layers.quantization.base_scheme import (
            BaseLinearScheme,
            BaseMoEScheme,
        )

        for base in (QuantizeMethodBase, BaseLinearScheme, BaseMoEScheme):
            self.assertTrue(issubclass(base, OotReplaceable), base.__name__)

    def test_substituted_fp8_linear_method_survives_deepcopy_and_pickle(self):
        register_oot_replacement(Fp8LinearMethod, _TpuLikeFp8LinearMethod)
        method = Fp8LinearMethod(_fp8_block_config())
        self.assertIs(type(method), _TpuLikeFp8LinearMethod)
        for clone in (copy.deepcopy(method), pickle.loads(pickle.dumps(method))):
            self.assertIs(type(clone), _TpuLikeFp8LinearMethod)
            self.assertTrue(clone.block_quant)

    def test_substitute_keeps_its_base_weight_loader(self):
        """A substituted Fp8LinearMethod must still get weight_loader_v2."""
        from sglang.srt.layers.linear import _uses_weight_loader_v2

        register_oot_replacement(Fp8LinearMethod, _TpuLikeFp8LinearMethod)
        method = Fp8LinearMethod(_fp8_block_config())
        self.assertTrue(_uses_weight_loader_v2(quant_method=method, scheme=None))

    def test_substitute_still_accepts_the_fused_fp8_tuple(self):
        """qwen3_5 / qwen3_next route the pre-quantized AR tuple to a substituted fp8 linear."""
        from sglang.srt.models import qwen3_5, qwen3_next

        register_oot_replacement(Fp8LinearMethod, _TpuLikeFp8LinearMethod)
        linear = types.SimpleNamespace(
            quant_method=Fp8LinearMethod(_fp8_block_config())
        )
        for model in (qwen3_5, qwen3_next):
            self.assertTrue(model._linear_accepts_fp8_tuple(linear), model.__name__)

    def test_weight_loader_v2_also_follows_the_scheme_and_stays_off_otherwise(self):
        from sglang.srt.layers.linear import _uses_weight_loader_v2
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        method = UnquantizedLinearMethod()
        scheme = types.SimpleNamespace(requires_weight_loader_v2=True)
        self.assertFalse(_uses_weight_loader_v2(quant_method=method, scheme=None))
        self.assertTrue(_uses_weight_loader_v2(quant_method=method, scheme=scheme))

    def test_module_base_builds_the_replacement(self):
        """A base that is also an nn.Module (BaseFusedOp) substitutes the same way."""
        import torch

        from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

        class _Moe(UnquantizedFusedMoEMethod):
            pass

        register_oot_replacement(UnquantizedFusedMoEMethod, _Moe)
        method = UnquantizedFusedMoEMethod()
        self.assertIs(type(method), _Moe)
        self.assertIsInstance(method, torch.nn.Module)
        self.assertIs(oot_base_class(type(method)), UnquantizedFusedMoEMethod)

    def test_replacements_do_not_chain(self):
        chained = type("Chained", (_Oot,), {})
        register_oot_replacement(_Base, _Oot)
        with self.assertRaisesRegex(ValueError, "do not chain"):
            register_oot_replacement(_Oot, chained)
        clear_oot_replacements()
        register_oot_replacement(_Oot, chained)
        with self.assertRaisesRegex(ValueError, "do not chain"):
            register_oot_replacement(_Base, _Oot)

    def test_copies_of_an_instance_built_before_registration_become_the_replacement(
        self,
    ):
        """As documented: register before the base is first built."""
        obj = _Base(5, tag="early")
        register_oot_replacement(_Base, _Oot)
        for clone in (
            copy.copy(obj),
            copy.deepcopy(obj),
            pickle.loads(pickle.dumps(obj)),
        ):
            self.assertIs(type(clone), _Oot)
            self.assertEqual((clone.value, clone.tag), (5, "early"))
            self.assertFalse(hasattr(clone, "oot_init_ran"))


def _isolate_hook_registry(test):
    """Run ``test`` on an empty HookRegistry and put back what was there before."""
    saved = (
        {target: list(hooks) for target, hooks in HookRegistry._hooks.items()},
        set(HookRegistry._patched),
        set(HookRegistry._substituted),
    )

    def restore():
        HookRegistry.reset()
        HookRegistry._hooks.update(saved[0])
        HookRegistry._patched.update(saved[1])
        HookRegistry._substituted.update(saved[2])

    HookRegistry.reset()
    test.addCleanup(restore)


class TestHookRegistryReplaceOnOotReplaceable(CustomTestCase):
    """A class REPLACE on an OotReplaceable class replaces construction only."""

    def setUp(self):
        _isolate_oot_registry(self)
        _isolate_hook_registry(self)
        # A throwaway module, so a wrong rebind cannot leak into other tests.
        self.mod = types.ModuleType("_seam_hook_targets")
        exec(
            textwrap.dedent(
                """
                from sglang.srt.plugins.oot_classes import OotReplaceable

                class Base(OotReplaceable):
                    pass

                class CoreSub(Base):
                    pass

                class Plain:
                    pass

                def build():
                    return Base()

                def is_base(obj):
                    return isinstance(obj, Base)
                """
            ),
            self.mod.__dict__,
        )
        # Not patch.dict(sys.modules): its cleanup also drops every module the
        # test imported (jax, via Fp8LinearMethod), and re-importing jaxlib aborts.
        sys.modules[self.mod.__name__] = self.mod
        self.addCleanup(sys.modules.pop, self.mod.__name__, None)
        self.base = self.mod.Base
        self.target = f"{self.mod.__name__}.Base"

    def test_replace_builds_the_replacement_and_keeps_the_name(self):
        class Replacement(self.base):
            pass

        HookRegistry.register(self.target, Replacement, HookType.REPLACE)
        HookRegistry.apply_hooks()

        self.assertIs(type(self.mod.build()), Replacement)
        self.assertIs(self.mod.Base, self.base)
        self.assertIs(oot_base_class(Replacement), self.base)
        core_sub = self.mod.CoreSub()
        self.assertIs(type(core_sub), self.mod.CoreSub)
        self.assertTrue(self.mod.is_base(core_sub))

    def test_registering_the_same_replace_again_is_a_no_op(self):
        class Replacement(self.base):
            pass

        with self.assertNoLogs(hook_registry.logger, level="WARNING"):
            HookRegistry.register(self.target, Replacement, HookType.REPLACE)
            HookRegistry.register(self.target, Replacement, HookType.REPLACE)
        HookRegistry.apply_hooks()
        HookRegistry.apply_hooks()
        self.assertIs(type(self.mod.build()), Replacement)

    def test_two_replacements_for_one_class_raise(self):
        class First(self.base):
            pass

        class Second(self.base):
            pass

        HookRegistry.register(self.target, First, HookType.REPLACE)
        HookRegistry.register(self.target, Second, HookType.REPLACE)
        with self.assertRaises(ValueError):
            HookRegistry.apply_hooks()

    def test_another_hook_on_the_same_class_raises(self):
        class Replacement(self.base):
            pass

        HookRegistry.register(self.target, Replacement, HookType.REPLACE)
        HookRegistry.register(
            self.target, lambda orig, *a, **k: orig(*a, **k), HookType.AROUND
        )
        with self.assertRaises(TypeError):
            HookRegistry.apply_hooks()

    def test_a_failed_substitution_raises_instead_of_logging(self):
        class Replacement(self.base):
            pass

        # Replacement does not derive from CoreSub, so it cannot stand in for it.
        HookRegistry.register(
            f"{self.mod.__name__}.CoreSub", Replacement, HookType.REPLACE
        )
        with self.assertRaises(TypeError):
            HookRegistry.apply_hooks()

    def test_replace_on_a_plain_class_still_rebinds_the_name(self):
        class PlainReplacement(self.mod.Plain):
            pass

        HookRegistry.register(
            f"{self.mod.__name__}.Plain", PlainReplacement, HookType.REPLACE
        )
        HookRegistry.apply_hooks()
        self.assertIs(self.mod.Plain, PlainReplacement)

    def test_replace_on_a_core_quant_method_keeps_the_core_name(self):
        from sglang.srt.layers.quantization import fp8 as fp8_module

        HookRegistry.register(
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod",
            _TpuLikeFp8LinearMethod,
            HookType.REPLACE,
        )
        HookRegistry.apply_hooks()
        self.assertIs(fp8_module.Fp8LinearMethod, Fp8LinearMethod)
        method = Fp8LinearMethod(_fp8_block_config())
        self.assertIs(type(method), _TpuLikeFp8LinearMethod)


class TestExactClassChecks(CustomTestCase):
    def test_scanner_flags_exact_checks_and_spares_routed_ones(self):
        tree = ast.parse(
            textwrap.dedent(
                """
                _NAMES = {"Fp8LinearMethod"}
                def f(m):
                    a = type(m) is Fp8LinearMethod
                    b = m.__class__.__name__ == "Fp8LinearMethod"
                    name = type(m).__name__
                    c = name in _NAMES
                    d = type(m) in (UnquantizedLinearMethod, fp8.Fp8LinearMethod)
                    e = oot_base_class(type(m)) is Fp8LinearMethod
                    g = isinstance(m, Fp8LinearMethod)
                    h = type(m) is OtherMethod
                """
            )
        )
        found = _exact_class_checks(tree, {"Fp8LinearMethod"})
        self.assertEqual(sorted(line for line, _ in found), [4, 5, 7, 8])

    def test_core_compares_replaceable_classes_through_oot_base_class(self):
        """A substitute is a subclass, so an exact class or name check misses it.

        Compare oot_base_class(type(x)) or use isinstance. A deliberate exact
        check goes in _EXACT_CLASS_CHECK_ALLOWLIST with the classes it names.
        """
        unexpected = [
            f"{path}:{line} {sorted(names)}"
            for path, line, names in _core_exact_class_checks()
            if not names <= _EXACT_CLASS_CHECK_ALLOWLIST.get(path, set())
        ]
        self.assertEqual(unexpected, [])


class TestFp8BlockScaleShapeHook(CustomTestCase):
    def test_a_subclass_sets_the_block_scale_shape(self):
        class _FixedScaleShape(Fp8LinearMethod):
            @staticmethod
            def _block_scale_shape(layer, **shape):
                return (5, 3)

        def scale_shape(method_cls):
            layer = torch.nn.Module()
            layer.tp_group = None
            method_cls(_fp8_block_config()).create_weights(
                layer, 256, [256], 256, 256, torch.bfloat16, weight_loader=None
            )
            return tuple(layer.weight_scale_inv.shape)

        # The default keeps the ceil-division geometry: one scale per 128x128 block.
        self.assertEqual(scale_shape(Fp8LinearMethod), (2, 2))
        self.assertEqual(scale_shape(_FixedScaleShape), (5, 3))


class TestPluginSubclassesFollowReplacements(CustomTestCase):
    """A plugin subclass of a replaced base must derive from the replacement.

    A layer that registers replacements adds its registration to
    ``_TPU_REPLACEMENT_REGISTRATIONS``; the live case below then covers it.
    """

    def setUp(self):
        _isolate_oot_registry(self)

    def test_flags_a_plugin_subclass_that_bypasses_the_replacement(self):
        register_oot_replacement(_Base, _Oot)
        stray = type("Stray", (_Base,), {"__module__": "fake_plugin.models"})
        followed = type("Followed", (_Oot,), {"__module__": "fake_plugin.models"})
        self.assertEqual(
            _subclasses_bypassing_replacements("fake_plugin"),
            ["fake_plugin.models.Stray"],
        )
        self.assertTrue(issubclass(followed, _Oot) and not issubclass(stray, _Oot))

    def test_scan_follows_aliases_and_derived_classes(self):
        """The static scan finds a subclass declared through an import alias."""
        with tempfile.TemporaryDirectory() as root:
            package = Path(root, "fakecore", "models")
            package.mkdir(parents=True)
            (package / "aliased.py").write_text(
                "import sglang.srt.layers.quantization.fp8 as fp8_mod\n"
                "from sglang.srt.layers.quantization.unquant import (\n"
                "    UnquantizedFusedMoEMethod as _Base,\n"
                ")\n\n\n"
                "class Hidden(_Base):\n    pass\n\n\n"
                "class Derived(Hidden):\n    pass\n\n\n"
                "class ViaModule(fp8_mod.Fp8MoEMethod):\n    pass\n"
            )
            found = _classes_deriving_from(
                {"UnquantizedFusedMoEMethod", "Fp8MoEMethod"}, root, "fakecore"
            )
        self.assertEqual(
            sorted(found),
            [
                "fakecore.models.aliased.Derived",
                "fakecore.models.aliased.Hidden",
                "fakecore.models.aliased.ViaModule",
            ],
        )

    def test_tpu_registrations_reach_every_subclass_of_a_replaced_base(self):
        for registration in _TPU_REPLACEMENT_REGISTRATIONS:
            module, name = registration.split(":")
            getattr(importlib.import_module(module), name)()
        replaced = oot_classes._OOT_REPLACEMENTS
        names = {base.__name__ for base in replaced}

        # Import every plugin module that subclasses a replaced base, so the
        # runtime walk sees it, then require each to derive from the replacement.
        plugin = _classes_deriving_from(names, _REPO_ROOT, "sglang_tpu")
        for module in sorted(set(plugin.values())):
            importlib.import_module(module)
        self.assertEqual(_subclasses_bypassing_replacements("sglang_tpu"), [])

        # A core subclass cannot derive from a plugin class: it needs a
        # replacement of its own, which must extend its base's replacement.
        core = _classes_deriving_from(
            names, os.path.join(_REPO_ROOT, "python"), "sglang"
        )
        registered = {f"{base.__module__}.{base.__qualname__}" for base in replaced}
        self.assertEqual(
            sorted(set(core) - registered - set(_CORE_SUBCLASSES_NOT_BUILT_ON_TPU)),
            [],
        )
        self.assertEqual(sorted(set(_CORE_SUBCLASSES_NOT_BUILT_ON_TPU) - set(core)), [])
        for base, replacement in replaced.items():
            for parent in base.__mro__[1:]:
                if parent in replaced:
                    self.assertTrue(
                        issubclass(replacement, replaced[parent]),
                        f"{replacement.__name__} must extend {replaced[parent].__name__}",
                    )


class _EagerHelperPlatform(SRTPlatform):
    capabilities = PlatformCapabilities(eager_helpers=True)


def _helper(x):
    return x


class TestMaybeCompile(CustomTestCase):
    def _with_platform(self, platform):
        patcher = patch.object(platforms_module, "_current_platform", platform)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_is_torch_compile_as_written(self):
        self._with_platform(SRTPlatform())
        with patch.object(helper_compile.torch, "compile", return_value="c") as tc:
            self.assertEqual(maybe_compile(_helper), "c")
            tc.assert_called_once_with(_helper, dynamic=None)
            tc.reset_mock()
            self.assertEqual(maybe_compile(_helper, dynamic=True), "c")
            tc.assert_called_once_with(_helper, dynamic=True)
            tc.reset_mock()
            self.assertEqual(
                maybe_compile(dynamic=False, backend="eager", fullgraph=True)(_helper),
                "c",
            )
            tc.assert_called_once_with(
                _helper, dynamic=False, backend="eager", fullgraph=True
            )

    def test_disable_returns_fn(self):
        self._with_platform(SRTPlatform())
        with patch.object(helper_compile.torch, "compile") as tc:
            self.assertIs(maybe_compile(_helper, disable=True), _helper)
            tc.assert_not_called()

    def test_eager_helpers_returns_fn_whatever_the_arguments(self):
        self._with_platform(_EagerHelperPlatform())
        with patch.object(helper_compile.torch, "compile") as tc:
            for dynamic in (True, False, None):
                self.assertIs(
                    maybe_compile(dynamic=dynamic, backend="b", mode="m")(_helper),
                    _helper,
                )
            tc.assert_not_called()

    def test_tpu_leaves_every_helper_eager(self):
        """Same as today's @torch.compile(disable=_is_tpu): the function itself."""
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        for platform in (TpuSRTPlatform(), TpuOOTPlatform()):
            self._with_platform(platform)
            for dynamic in (True, False, None):
                self.assertIs(maybe_compile(_helper, dynamic=dynamic), _helper)


if __name__ == "__main__":
    unittest.main()
