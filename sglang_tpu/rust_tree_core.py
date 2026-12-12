# SPDX-License-Identifier: Apache-2.0
"""The upstream Rust radix TreeCore on TPU (default off).

Why: on DSV4.1 c256 the extend-boundary SPF match, the held-match revalidation
     and the lock walks of the Python TreeCore are most of the pre-extend device
     gap. The in-tree Rust TreeCore (rust/sglang-radix-tree) does the same walks
     natively, but the registry falls back to Python on TPU: its adapter builds
     the native core on the allocator's device ("tpu"), and the binding accepts
     only CPU or CUDA.
How: tree values never live on the TPU. They are slices of the host
     req_to_token table, which is why the Python TreeCore already keeps its
     placeholders on that table's device (`_placeholder_device`). `RustTpuTreeCore`
     builds the native core on that same host device and converts index tensors
     to host int64 where they enter the core. The backend registers as
     ``rust_tpu`` (`register_rust_tpu_tree_cores`, at plugin registration), and
     an AROUND hook on `tree_core_registry.resolve_tree_core_backend` maps the
     default ``rust`` selection to it under SGLANG_TPU_DSV41_RUST_TREE_CORE=1,
     after the registry's own compatibility checks pass for the host device.
     Selecting ``rust_tpu`` by SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND also works.
     The release TPU image builds the extension at image build time
     (scripts/tpu/build_rust_tree_core.py) and carries no Rust toolchain;
     SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION optionally names another prebuilt
     extension file to import instead.
Upstream PR or issue: none.
Remove when: the Rust adapter takes its core device from the req_to_token table,
     as the Python TreeCore does.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams

logger = logging.getLogger(__name__)

RUST_TPU_BACKEND = "rust_tpu"
_HOST = torch.device("cpu")


def host_int64(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """``tensor`` as host int64, the only index tensors the native core keeps;
    the tensor itself when it already is one."""
    if tensor is None or (tensor.device == _HOST and tensor.dtype == torch.int64):
        return tensor
    return tensor.to(device=_HOST, dtype=torch.int64)


def tree_value_device(params: CacheInitParams) -> torch.device:
    """Where the tree's index tensors live: the req_to_token table's device,
    the same rule as the Python TreeCore's placeholders."""
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
        _placeholder_device,
    )

    return torch.device(_placeholder_device(params))


def _on_device(allocator, device: torch.device):
    """The allocator as the Rust adapter's constructor sees it: a shallow copy
    (same class, so type-based checks such as the joint-LRU one agree) that
    reports the device the native core is built on."""
    shimmed = copy.copy(allocator)
    shimmed.device = device
    return shimmed


def _with_core_device(params: CacheInitParams, device: torch.device):
    if params.token_to_kv_pool_allocator is None:
        return params
    shimmed = copy.copy(params)
    shimmed.token_to_kv_pool_allocator = _on_device(
        params.token_to_kv_pool_allocator, device
    )
    return shimmed


def load_prebuilt_extension() -> Optional[str]:
    """Import the extension file SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION
    names as the TreeCore's module, over the one the image built; an error
    message when it cannot, None when loaded or unset."""
    path = tpu_envs.SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION.get()
    if not path:
        return None
    import importlib.machinery
    import importlib.util
    import sys

    from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
        _RUST_TREE_CORE_MODULE,
    )

    expected = tpu_envs.SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256.get()
    if not expected:
        return (
            f"the Rust TreeCore extension {path} has no "
            "SGLANG_TPU_DSV41_RUST_TREE_CORE_EXTENSION_SHA256 pin"
        )
    # Verify the pinned file even when the module is already imported, and reuse
    # an imported module only if it was loaded from that same file.
    try:
        import hashlib

        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
    except OSError as exc:
        return f"cannot read the Rust TreeCore extension {path}: {exc!r}"
    if digest != expected.lower():
        return f"the Rust TreeCore extension {path} has sha256 {digest}, not {expected}"
    loaded = sys.modules.get(_RUST_TREE_CORE_MODULE)
    if loaded is not None:
        import os

        loaded_file = getattr(loaded, "__file__", None)
        try:
            same = loaded_file is not None and os.path.samefile(loaded_file, path)
        except OSError:
            same = False
        if not same:
            return (
                f"the Rust TreeCore module is already imported from {loaded_file},"
                f" not from the pinned extension {path}"
            )
        return None
    try:
        loader = importlib.machinery.ExtensionFileLoader(_RUST_TREE_CORE_MODULE, path)
        spec = importlib.util.spec_from_file_location(
            _RUST_TREE_CORE_MODULE, path, loader=loader
        )
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - reported as a fallback reason
        return f"cannot load the Rust TreeCore extension {path}: {exc!r}"
    sys.modules[_RUST_TREE_CORE_MODULE] = module
    logger.info(
        "Loaded the prebuilt Rust TreeCore extension %s (sha256 %s)", path, digest
    )
    return None


def rust_tpu_fallback_reason(params: CacheInitParams) -> Optional[str]:
    """Why the Rust TreeCore cannot serve this TPU cache, or None: the
    registry's checks with the core on the tree's value device."""
    from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
        _rust_fallback_reason,
    )

    device = tree_value_device(params)
    if device.type != "cpu":
        return f"the tree's index tensors live on {device}, not on the host"
    reason = load_prebuilt_extension()
    if reason is not None:
        return reason
    return _rust_fallback_reason(_with_core_device(params, device))


class HostCoreMixin:
    """Over a Rust TreeCore adapter class: the native core on the host, where
    the tree's index tensors live on TPU, and index tensors converted to host
    int64 where they enter it."""

    def __init__(self, params: CacheInitParams):
        device = tree_value_device(params)
        assert device.type == "cpu", device
        super().__init__(_with_core_device(params, device))
        # Keep the real allocator for SWA backup address resolution.
        self._allocator = params.token_to_kv_pool_allocator
        assert self.device == _HOST, self.device

    def begin_insert(self, params):
        value = host_int64(params.value)
        if value is not params.value:
            params = copy.copy(params)
            params.value = value
        return super().begin_insert(params)

    def set_component_device_value(self, node_id, component_type, value):
        super().set_component_device_value(node_id, component_type, host_int64(value))

    def attach_swa_window(
        self, key, window_start, window_end, swa_values, component_type
    ):
        return super().attach_swa_window(
            key, window_start, window_end, host_int64(swa_values), component_type
        )

    def commit_load_back(self, node_id, device_indices, kv_xfer, comp_xfers):
        return super().commit_load_back(
            node_id, host_int64(device_indices), kv_xfer, comp_xfers
        )


_core_class = None
_held_core_class = None


def rust_tpu_core_class():
    """`RustTpuTreeCore`; the adapter imports the extension, which loads or
    builds it, so only once selected. With SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1,
    the subclass that holds calc_priority matches
    (sglang_tpu/calc_priority_held_match.py)."""
    global _core_class, _held_core_class
    if _core_class is None:
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        _core_class = type("RustTpuTreeCore", (HostCoreMixin, RustUnifiedTreeCore), {})
    if not tpu_envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.get():
        return _core_class
    if _held_core_class is None:
        from sglang_tpu.calc_priority_held_match import HeldMatchMixin

        _held_core_class = type("RustTpuTreeCore", (HeldMatchMixin, _core_class), {})
    return _held_core_class


def _engagement_line(core, params: CacheInitParams, backend: str) -> None:
    from sglang.srt.mem_cache.rust_tree_core.extension import bindings

    logger.info(
        "DSV4.1 Rust TreeCore engaged: backend=%s core=%s device=%s "
        "components=%s page_size=%d is_eagle=%s extension=%s",
        backend,
        type(core).__name__,
        core.device,
        [str(c) for c in (params.tree_components or ())],
        params.page_size,
        core.is_eagle,
        getattr(bindings, "__file__", "?"),
    )


def _rust_tpu_factory(params: CacheInitParams, components):
    core = rust_tpu_core_class()(params)
    _engagement_line(core, params, RUST_TPU_BACKEND)
    return core


def register_rust_tpu_tree_cores() -> None:
    """Register ``rust_tpu``; idempotent."""
    from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
        get_tree_core_factory,
        register_tree_core_backend,
    )

    if get_tree_core_factory(RUST_TPU_BACKEND) is None:
        register_tree_core_backend(RUST_TPU_BACKEND, _rust_tpu_factory)


def resolve_rust_tpu_backend(original, name: str, params: CacheInitParams) -> str:
    """AROUND tree_core_registry.resolve_tree_core_backend: under the gate, the
    default Rust selection resolves to the TPU backend where it can serve."""
    required = tpu_envs.SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED.get()
    # Selected by name (rust_tpu): the same compatibility checks as the gate.
    if name != RUST_TPU_BACKEND:
        if name != "rust" or not (
            tpu_envs.SGLANG_TPU_DSV41_RUST_TREE_CORE.get() or required
        ):
            if required:
                raise RuntimeError(
                    "SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED=1, but the tree core "
                    f"backend selection is {name!r}, not rust"
                )
            return original(name, params)
    reason = rust_tpu_fallback_reason(params)
    if reason is not None and required:
        raise RuntimeError(
            f"Rust TreeCore required (SGLANG_TPU_DSV41_RUST_TREE_CORE_REQUIRED=1) "
            f"but it cannot serve: {reason}"
        )
    if reason is not None:
        logger.warning(
            "Rust TreeCore (%s) requested, using the Python TreeCore: %s",
            RUST_TPU_BACKEND,
            reason,
        )
        return "python"
    return RUST_TPU_BACKEND


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.calc_priority_held_match import hook_specs as held_match_hook_specs

    return [
        (
            "sglang.srt.mem_cache.unified_cache.tree_core_registry."
            "resolve_tree_core_backend",
            resolve_rust_tpu_backend,
            HookType.AROUND,
        ),
    ] + held_match_hook_specs()
