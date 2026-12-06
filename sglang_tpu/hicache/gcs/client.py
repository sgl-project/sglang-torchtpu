# SPDX-License-Identifier: Apache-2.0
"""Load the native GCS wheel and resolve its cache location."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

# gRPC channels per client; 32 is the measured value.
_CHANNELS = 32
# Guards the client cache and the one-time extension load below.
_CLIENT_LOCK = threading.Lock()
# One native client per key, shared by every backend instance in the process.
_CLIENTS: Dict[tuple, Any] = {}
# The loaded extension module, or the load error to re-raise on later calls.
_EXT_MODULE: Optional[Any] = None
# True after the first load try, so a missing extension is probed only once.
_EXT_LOAD_ATTEMPTED = False


def load_gcs_client_extension() -> Optional[Any]:
    """Select the native artifact once at startup; restart to change a selection.

    Explicit pins fail closed, even if another extension is already importable.
    Missing optional extensions are probed only once.
    """
    global _EXT_MODULE, _EXT_LOAD_ATTEMPTED
    with _CLIENT_LOCK:
        if _EXT_LOAD_ATTEMPTED:
            if isinstance(_EXT_MODULE, Exception):
                raise RuntimeError(str(_EXT_MODULE)) from _EXT_MODULE
            return _EXT_MODULE
        _EXT_LOAD_ATTEMPTED = True
        env_so = (envs.SGLANG_TPU_HICACHE_GCS_LIB_PATH.get() or "").strip()
        if not env_so:
            try:
                _EXT_MODULE = importlib.import_module("sglang_gcs_client")
                return _EXT_MODULE
            except ImportError:
                pass

        if not env_so:
            return None
        so_path = Path(env_so)
        previous = sys.modules.get("sglang_gcs_client")
        try:
            if not so_path.is_file():
                raise FileNotFoundError(so_path)
            spec = importlib.util.spec_from_file_location(
                "sglang_gcs_client", str(so_path)
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"No extension loader for {so_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules["sglang_gcs_client"] = module
            spec.loader.exec_module(module)
        except Exception as exc:
            if previous is None:
                sys.modules.pop("sglang_gcs_client", None)
            else:
                sys.modules["sglang_gcs_client"] = previous
            _EXT_MODULE = RuntimeError(
                f"Cannot load SGLANG_TPU_HICACHE_GCS_LIB_PATH={env_so}: {exc}"
            )
            raise _EXT_MODULE from exc
        _EXT_MODULE = module
        logger.info("Loaded sglang_gcs_client from %s", so_path)
        return module


# The methods this plugin calls; the extension and the plugin ship together, so a missing
# one means a stale SGLANG_TPU_HICACHE_GCS_LIB_PATH build.
_REQUIRED_CLIENT_METHODS = (
    "batch_exists",
    "batch_read_into_ptrs",
    "batch_read_into_pages",
    "batch_write_from_ptrs",
    "batch_delete",
    "list_objects",
    "list_object_sizes",
    "list_dirs",
    "create_if_absent",
    "stats",
)


def get_gcs_client(bucket: str) -> Any:
    """Return the shared `sglang_gcs_client.GcsClient` for `bucket`."""
    ext = load_gcs_client_extension()
    if ext is None:
        raise RuntimeError(
            "sglang_gcs_client Rust extension is not available. "
            "Set SGLANG_TPU_HICACHE_GCS_LIB_PATH or place sglang_gcs_client.so on PYTHONPATH."
        )
    missing = [m for m in _REQUIRED_CLIENT_METHODS if not hasattr(ext.GcsClient, m)]
    if missing:
        raise RuntimeError(
            f"sglang_gcs_client lacks {', '.join(missing)}; rebuild the Rust extension"
        )
    bucket = bucket.strip().removeprefix("gs://").strip("/")
    with _CLIENT_LOCK:
        client = _CLIENTS.get(bucket)
        if client is None:
            client = ext.GcsClient(bucket, _CHANNELS)
            _CLIENTS[bucket] = client
            stats = client.stats()
            logger.info(
                "Initialized sglang_gcs_client client for gs://%s "
                "(directpath=%s, dp_channels=%s, control_channels=%s)",
                bucket,
                stats.get("using_directpath", 0),
                stats.get("directpath_channels", 0),
                stats.get("control_channels", 0),
            )
        return client


def parse_gcs_uri(path: str) -> Optional[Tuple[str, str]]:
    """Resolve a `gs://bucket/prefix` URI to `(bucket, prefix)`; None for anything else."""
    raw = (path or "").strip()
    if not raw.startswith("gs://"):
        return None
    bucket, _, prefix = raw[5:].strip("/").partition("/")
    return bucket, prefix.strip("/")
