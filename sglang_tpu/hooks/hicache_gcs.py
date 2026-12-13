# SPDX-License-Identifier: Apache-2.0
"""Register the `gcs` HiCache backend and apply its storage policies.

Why: Core accepts `gcs` for `--hicache-storage-backend` and instantiates
     the backend class that this TPU plugin registers.
How: The RESOLUTION hook on handle_hicache validates startup settings.
     An AROUND hook checks Scheduler.attach_hicache_storage_wrapped at runtime.
     Two more AROUND hooks apply the same SWA backup policy to
     SWAComponent.build_hicache_transfers and BufferModePipeline._swa_tail_pages.
     AFTER hooks on UnifiedRadixCache.match_prefix and _execute_kv_backup
     record memory hits and skipped backups, respectively.
Upstream PR or issue: none.
Remove when: Core provides the backend or registers it through a plugin registry.
"""

import logging

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang_tpu.hicache.gcs import BACKEND_CLASS_NAME, BACKEND_MODULE_PATH
from sglang_tpu.hicache.gcs.config import GcsConfig
from sglang_tpu.hicache.gcs.swa import SWABackupPolicy

logger = logging.getLogger(__name__)


def register_gcs_hicache() -> None:
    from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

    StorageBackendFactory.register_backend(
        "gcs", BACKEND_MODULE_PATH, BACKEND_CLASS_NAME
    )
    register_resolution_hook("handle_hicache")(_resolve_server_args)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.attach_hicache_storage_wrapped",
            _attach_storage,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.buffer_mode.pipeline.BufferModePipeline._swa_tail_pages",
            _buffer_swa_tail_pages,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_cache.components.swa.SWAComponent.build_hicache_transfers",
            _trim_swa_backup,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.match_prefix",
            _record_prefix_hit,
            HookType.AFTER,
        ),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache._execute_kv_backup",
            _record_skipped_backup,
            HookType.AFTER,
        ),
    ]


def _resolve_server_args(server_args, previous):
    cfg = resolving_view(server_args)
    if cfg.hicache_storage_backend == "gcs":
        GcsConfig.validate_server_mode(cfg.disaggregation_mode)
        GcsConfig.validate_startup(cfg.hicache_storage_backend_extra_config)
    previous(server_args)


def _attach_storage(original, scheduler, request):
    """Runtime attach hook: refuses `gcs` on a decode server or over a different active config."""
    if request.hicache_storage_backend != "gcs":
        return original(scheduler, request)

    from sglang.srt.managers.io_struct import AttachHiCacheStorageReqOutput
    from sglang.srt.runtime_context import get_memory
    from sglang_tpu.hicache.gcs.backend import HiCacheGCS

    try:
        GcsConfig.validate_server_mode(scheduler.disaggregation_mode.value)
    except ValueError as exc:
        return AttachHiCacheStorageReqOutput(success=False, message=str(exc))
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
    return original(scheduler, request)


def _storage_backend(cache):
    return getattr(getattr(cache, "cache_controller", None), "storage_backend", None)


def _buffer_swa_tail_pages(original, pipeline, pool):
    """Use the active GCS default at both buffer admission and write staging."""
    backend = _storage_backend(pipeline._cache)
    if not SWABackupPolicy.is_tail_only(backend):
        return original(pipeline, pool)
    for component in pipeline._swa_components():
        if component.pool_name == pool:
            return component.full_window_pages
    return 0


def _trim_swa_backup(original, component, node, phase, **kwargs):
    from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase

    transfers = original(component, node, phase, **kwargs)
    if not transfers or phase != CacheTransferPhase.BACKUP_STORAGE:
        return transfers
    # The buffer pipeline trims its own transfers using the active backend.
    if component.cache.buffer_pipeline is not None:
        return transfers
    if not SWABackupPolicy.is_tail_only(_storage_backend(component.cache)):
        return transfers
    return SWABackupPolicy.trim_transfers(transfers, component.full_window_pages)


def _record_prefix_hit(result, cache, *args, **kwargs):
    """Memory hits bypass GCS reads, so report the matched prefix to GC."""
    record = getattr(_storage_backend(cache), "record_prefix_hit", None)
    if record is not None:
        try:
            record(cache, result.last_host_node)
        except Exception:  # Recording must never fail a request.
            logger.debug("GCS prefix recording failed", exc_info=True)


def _record_skipped_backup(result, cache, node_id, device_value, *args, **kwargs):
    """A backup skipped for lack of host space never reaches the backend."""
    if result is not None:
        return
    from sglang_tpu.hicache.gcs.backend import HiCacheGCS

    backend = _storage_backend(cache)
    if isinstance(backend, HiCacheGCS):
        backend.stats_increment_skipped_backup(len(device_value))
