# SPDX-License-Identifier: Apache-2.0
"""Register the `gcs` HiCache storage backend and guard its use.

Why: the `gcs` L3 backend lives in this plugin; core only lists the name in
     `--hicache-storage-backend` and builds the class registered here.
How: `register_gcs_hicache` registers the class with the storage backend factory and adds
     a RESOLUTION hook on `handle_hicache` that rejects a decode server and defaults the
     SWA tail-only backup on; `hook_specs` lists the AROUND hooks: one on
     `Scheduler.attach_hicache_storage_wrapped` applies the same checks to a runtime
     attach, one on `SWAComponent.build_hicache_transfers` trims the SWA backup (see
     `register()` in `sglang_tpu/hooks/__init__.py`).
Upstream PR or issue: none.
Remove when: the backend moves into core or a core plugin registry registers it.
"""

import os

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang.srt.environ import envs as envs_shared
from sglang_tpu.hicache.gcs import BACKEND_CLASS_NAME, BACKEND_MODULE_PATH


def trim_swa_backup(original, component, node, phase, **kwargs):
    """Stores one SWA window per node: a restore ending at the node end reads no more.

    Upstream writes the SWA pages of every page; this keeps the last window's pages.
    """
    from dataclasses import replace

    from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase

    transfers = original(component, node, phase, **kwargs)
    if (
        not transfers
        or phase != CacheTransferPhase.BACKUP_STORAGE
        or not envs_shared.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP.get()
        or component.cache.buffer_pipeline is not None
    ):
        return transfers
    window = component.full_window_pages
    trimmed = []
    for x in transfers:
        if len(x.keys) > window:
            page = len(x.host_indices) // len(x.keys)
            x = replace(
                x, keys=x.keys[-window:], host_indices=x.host_indices[-window * page :]
            )
        trimmed.append(x)
    return trimmed


def attach_gcs_hicache(original, scheduler, request):
    if request.hicache_storage_backend != "gcs":
        return original(scheduler, request)

    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.managers.io_struct import AttachHiCacheStorageReqOutput
    from sglang.srt.runtime_context import get_memory
    from sglang_tpu.hicache.gcs.storage_backend import HiCacheGCS

    if scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        return AttachHiCacheStorageReqOutput(
            success=False, message="GCS L3 is not supported on a decode server."
        )
    if not scheduler.enable_hierarchical_cache:
        return original(scheduler, request)
    active = scheduler.tree_cache.cache_controller.storage_backend
    if active is not None and not (
        isinstance(active, HiCacheGCS)
        and get_memory().hicache_storage_backend_extra_config
        == request.hicache_storage_backend_extra_config_json
    ):
        return AttachHiCacheStorageReqOutput(
            success=False,
            message="Detach the active HiCache backend before changing its GCS configuration.",
        )
    os.environ.setdefault("SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP", "1")
    return original(scheduler, request)


def resolve_gcs_hicache(server_args, previous):
    cfg = resolving_view(server_args)
    if cfg.hicache_storage_backend == "gcs":
        if cfg.disaggregation_mode == "decode":
            # Prefill always sends the full KV to decode, so decode never reads L3.
            raise ValueError(
                "--hicache-storage-backend gcs is not supported on a decode server."
            )
        # One SWA window per node by default; an explicit =0 keeps every page.
        os.environ.setdefault("SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP", "1")
    previous(server_args)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.attach_hicache_storage_wrapped",
            attach_gcs_hicache,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_cache.components.swa.SWAComponent.build_hicache_transfers",
            trim_swa_backup,
            HookType.AROUND,
        ),
    ]


def register_gcs_hicache() -> None:
    from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

    StorageBackendFactory.register_backend(
        "gcs", BACKEND_MODULE_PATH, BACKEND_CLASS_NAME
    )
    register_resolution_hook("handle_hicache")(resolve_gcs_hicache)
