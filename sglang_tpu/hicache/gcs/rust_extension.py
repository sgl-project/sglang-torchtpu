# SPDX-License-Identifier: Apache-2.0
"""Load, cache and validate the GCS Rust extension."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import sys
import threading
from typing import Any, Optional

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

# Reject incompatible wheels and local builds before creating a client.
_REQUIRED_CLIENT_METHODS = (
    "put_bytes",
    "get_bytes",
    "batch_exists",
    "batch_read_into_ptrs",
    "batch_read_into_pages",
    "batch_read_into_page_groups",
    "batch_write_from_ptrs",
    "batch_delete",
    "list_objects",
    "create_if_absent",
    "stats",
)

_EXTENSION_LOCK = threading.Lock()
_EXT_MODULE: Optional[Any] = None


def load_gcs_client_extension() -> Any:
    """Load and validate the Rust client once per process."""
    global _EXT_MODULE
    with _EXTENSION_LOCK:
        if _EXT_MODULE is None:
            module = _load_extension()
            _validate_extension(module)
            _EXT_MODULE = module
        return _EXT_MODULE


def _load_extension() -> Any:
    """Use the pinned library when configured, otherwise import the installed wheel."""
    env_so = (envs.SGLANG_TPU_HICACHE_GCS_LIB_PATH.get() or "").strip()
    if not env_so:
        try:
            return importlib.import_module("sglang_gcs_client")
        except ImportError as exc:
            raise RuntimeError(
                "sglang_gcs_client Rust extension is not available. "
                "Set SGLANG_TPU_HICACHE_GCS_LIB_PATH or place sglang_gcs_client.so on PYTHONPATH."
            ) from exc

    spec = importlib.util.spec_from_file_location("sglang_gcs_client", env_so)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load SGLANG_TPU_HICACHE_GCS_LIB_PATH={env_so}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["sglang_gcs_client"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules["sglang_gcs_client"]
        raise
    logger.info("Loaded sglang_gcs_client from %s", env_so)
    return module


def _validate_extension(ext: Any) -> None:
    """Reject incompatible builds before constructing a client."""
    if not hasattr(ext, "GcsClient"):
        raise RuntimeError(
            "sglang_gcs_client lacks GcsClient; rebuild the Rust extension"
        )
    missing = [m for m in _REQUIRED_CLIENT_METHODS if not hasattr(ext.GcsClient, m)]
    try:
        params = inspect.signature(ext.GcsClient).parameters
    except (TypeError, ValueError):
        params = {}
    if "appendable" not in params:
        missing.append("appendable")
    if getattr(ext.GcsClient, "LIST_ENTRY_FIELDS", None) != (
        "name",
        "size",
        "create_time_us",
    ):
        missing.append("three-field object listings")
    if missing:
        raise RuntimeError(
            f"sglang_gcs_client lacks {', '.join(missing)}; rebuild the Rust extension"
        )
