# SPDX-License-Identifier: Apache-2.0
"""Connect HiCache to the native GCS client."""

import logging
import os
import signal
import threading
import uuid
from concurrent.futures import Future
from typing import Callable, List, Optional

from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

from .client import get_gcs_client
from .config import GcsConfig
from .existence import PageExistenceChecker, PageExistenceResult
from .gc import GcsGCWorker
from .layout import GcsStorageLayout, require_storage_format
from .metrics import GcsMetrics
from .page_access import PageAccessLog
from .page_io import PageIO
from .stats import GcsStats

logger = logging.getLogger(__name__)

# Maximum concurrent KV cache restores per controller.
_RESTORE_WORKERS = 4


class HiCacheGCS(HiCacheStorage):
    """Store one object per page, pool and distinct rank suffix.

    All ranks use the same deployment prefix and shard mapping. TP rank zero
    also records page accesses and participates in garbage collection.
    """

    swa_tail_only_by_default = True

    def __init__(self, storage_config: HiCacheStorageConfig):
        config = GcsConfig.from_extra_config(storage_config.extra_config or {})
        if storage_config.pp_size > 1:
            # Each stage names its pages with its own layer range, so one stage's GC cannot
            # rebuild another stage's object names.
            raise ValueError(
                "GCS HiCache does not support pipeline parallelism (pp_size > 1)."
            )
        if storage_config.unified_suffixes is not None:
            raise ValueError(
                "GCS HiCache does not support the unified storage key scheme"
            )
        self._is_mla = storage_config.is_mla_model
        self.registered_pools: dict = {}
        self._layout = GcsStorageLayout(
            root=config.prefix,
            num_shards=config.num_shards,
            storage_config=storage_config,
            pools=self.registered_pools,
        )

        self.config_suffix = self._layout.config_suffix
        self.tp_config_suffix = self._layout.tp_config_suffix
        self._client = get_gcs_client(config.bucket, probe_prefix=config.prefix)
        self.restore_workers = _RESTORE_WORKERS
        logger.info(
            "HiCache GCS transport: gs://%s/%s",
            config.bucket,
            config.prefix,
        )
        self._sigterm_handler = None
        self._gc_worker = None
        self._access_log = None
        self.metrics = (
            GcsMetrics(storage_config, self._client)
            if storage_config.enable_storage_metrics
            else None
        )
        self._stats = GcsStats(self.metrics)
        self._existence_checker = PageExistenceChecker(
            client=self._client,
            layout=self._layout,
            stats=self._stats,
        )
        self._io = PageIO(
            client=self._client,
            layout=self._layout,
            pools=self.registered_pools,
            stats=self._stats,
            record_access=self._record_access,
            metrics=self.metrics,
        )
        if storage_config.tp_rank == 0:
            self._access_log = PageAccessLog(
                self._client,
                self._layout,
                interval=config.gc_interval_sec,
                writer_id=uuid.uuid4().hex,
                stats=self._stats,
            )
            self._gc_worker = GcsGCWorker(
                client=self._client,
                layout=self._layout,
                access_log=self._access_log,
                interval=config.gc_interval_sec,
                max_bytes=config.max_bytes,
                stats=self._stats,
            )
            self._start_workers()

    @override
    def register_mem_pool_host(self, mem_pool_host):
        self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)
        super().register_mem_pool_host(mem_pool_host)

    @override
    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        if self._is_mla and host_pool_name != PoolName.KV:
            raise ValueError("GCS HiCache does not yet support MLA sidecar pools")
        require_storage_format(host_pool)
        return super().register_mem_host_pool_v2(host_pool, host_pool_name)

    @override
    def clear(self) -> None:
        raise NotImplementedError(
            "GCS HiCache does not support manual purge. "
            "Use a new deployment namespace for an empty cache."
        )

    def close(self):
        self._existence_checker.shutdown()
        self._stop_workers()
        if self.metrics is not None:
            self.metrics.update_transport(closing=True)

    def batch_exists_async(
        self,
        hash_keys: Callable[[], List[str]],
        pool_transfers: Optional[List[PoolTransfer]],
    ) -> Optional[Future[PageExistenceResult]]:
        """Return raw page existence results asynchronously, before prefix matching."""
        return self._existence_checker.batch_exists_async(hash_keys, pool_transfers)

    @override
    def exists(self, key: str) -> bool:
        return self.batch_exists([key]) == 1

    @override
    def batch_exists(
        self, keys: List[str], extra_info: Optional[HiCacheStorageExtraInfo] = None
    ) -> int:
        return self._existence_checker.batch_exists(keys)

    @override
    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        extra_info: Optional[HiCacheStorageExtraInfo] = None,
        *,
        exists_future: Optional[Future[PageExistenceResult]] = None,
    ) -> PoolTransferResult:
        return self._existence_checker.batch_exists_v2(
            keys, pool_transfers, exists_future
        )

    @override
    def get(self, key, target_location, target_sizes=None):
        return self.batch_get([key], [target_location], target_sizes)[0]

    @override
    def batch_get(self, keys, target_locations, target_sizes=None):
        return self._io.read([(k, PoolName.KV) for k in keys], target_locations)

    @override
    def batch_get_v2(self, transfers, extra_info=None):
        return self._io.restore(transfers)

    def batch_get_direct(self, pool, keys, host_indices):
        """Return per-page read success, or None if direct reads are unsupported."""
        return self._io.read_direct(pool, keys, host_indices)

    def batch_read_full_and_swa(self, pool, hashes, indices, swa):
        """Read FULL and SWA pages into host RAM in one batch.

        Return two lists of per-page read success, FULL first and SWA second.
        Return None if either pool cannot be read directly.
        """
        return self._io.batch_read_full_and_swa(pool, hashes, indices, swa)

    @override
    def set(self, key, value=None, target_location=None, target_sizes=None):
        return self.batch_set([key], [value])

    @override
    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        return all(self._io.write([(k, PoolName.KV) for k in keys], values))

    @override
    def batch_set_v2(self, transfers, extra_info=None):
        """Back up requested pages from host RAM to GCS."""
        return self._io.backup(transfers)

    def record_prefix_hit(self, cache, node_id) -> None:
        """Record FULL page hits served from memory once per prefix per window."""
        if self._access_log is None:
            return
        last = cache.get_last_hash_value(node_id)
        if last and self._access_log.mark_prefix_seen(last):
            hashes = cache.get_prefix_hash_values(
                node_id
            ) + cache.tree_core.get_hash_values(node_id)
            self._record_access((h, PoolName.KV) for h in hashes)

    def stats_increment_skipped_backup(self, tokens: int) -> None:
        """Count a skipped host backup and the tokens it would have copied."""
        self._stats.record_skipped_backup(tokens)

    @override
    def get_stats(self):
        """Refresh native metrics during the upstream HiCache metrics poll."""
        if self.metrics is not None:
            self.metrics.update_transport()
        return super().get_stats()

    def stats(self) -> dict:
        """Return page counters, derived totals and recent GC durations."""
        return self._stats.snapshot()

    def _record_access(self, pages) -> None:
        """Record memory hits, restores and backup attempts on TP rank zero."""
        if self._access_log is not None:
            self._access_log.record(pages)

    def _start_workers(self) -> None:
        self._access_log.start()
        try:
            self._gc_worker.start()
        except Exception:
            self._access_log.stop()
            raise
        self._register_sigterm_handler()

    def _stop_workers(self) -> None:
        if (
            self._sigterm_handler is not None
            and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGTERM) is self._sigterm_handler
        ):
            signal.signal(signal.SIGTERM, self._previous_sigterm)
            self._sigterm_handler = None
        if self._gc_worker is not None:
            self._gc_worker.stop()
            self._access_log.stop()

    def _register_sigterm_handler(self) -> None:
        """Flush pending accesses before handing SIGTERM back to the server."""
        if threading.current_thread() is not threading.main_thread():
            return
        previous = signal.getsignal(signal.SIGTERM)
        if previous == signal.SIG_IGN:
            return

        def handler(signum, frame):
            try:
                self._stop_workers()
            finally:
                if callable(previous):
                    previous(signum, frame)
                elif previous == signal.SIG_DFL:
                    os.kill(os.getpid(), signum)

        self._previous_sigterm = previous
        self._sigterm_handler = handler
        signal.signal(signal.SIGTERM, handler)
