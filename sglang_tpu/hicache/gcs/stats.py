# SPDX-License-Identifier: Apache-2.0
"""Page statistics and recent GC durations for one GCS HiCache backend."""

import logging
import threading
from collections import deque
from dataclasses import dataclass

from sglang.srt.mem_cache.hicache_storage import PoolName

from .metrics import GcsMetrics

logger = logging.getLogger(__name__)


@dataclass
class PoolStats:
    exists_hits: int = 0
    exists_misses: int = 0
    exists_failures: int = 0
    read_hits: int = 0
    read_misses: int = 0
    read_failures: int = 0
    write_successes: int = 0
    write_failures: int = 0


class GcsStats:
    """Track physical page operations and GC timing for one backend."""

    def __init__(self, metrics: GcsMetrics | None = None):
        self._metrics = metrics
        self._lock = threading.Lock()
        self.full = PoolStats()
        self.swa = PoolStats()
        self.skipped_backup_failures = 0
        self.access_log_dropped = 0
        self._gc_run_durations_sec = deque(maxlen=16)

    def snapshot(self) -> dict:
        """Copy both pools together and derive the existing top-level totals."""
        with self._lock:
            full = vars(self.full).copy()
            swa = vars(self.swa).copy()
            return {
                "full": full,
                "swa": swa,
                **{key: full[key] + swa[key] for key in full},
                "skipped_backup_failures": self.skipped_backup_failures,
                "access_log_dropped": self.access_log_dropped,
                "gc_run_durations_sec": list(self._gc_run_durations_sec),
            }

    def record_gc_run(self, duration_sec: float) -> None:
        with self._lock:
            self._gc_run_durations_sec.append(duration_sec)
        if self._metrics is not None:
            self._metrics.duration.observe(duration_sec)

    def record_exists(self, pages, results) -> None:
        """True means present, False means absent and None means a probe error."""
        groups = self._split_by_pool(pages, results)
        with self._lock:
            for pool, values in groups:
                self._increment(pool, "exists_hits", values.count(True))
                self._increment(pool, "exists_misses", values.count(False))
                self._increment(pool, "exists_failures", values.count(None))
        failures = results.count(None)
        if failures:
            logger.warning("GCS existence check failed for %d pages", failures)

    def record_read(self, pages, success_mask) -> None:
        """A false result includes both missing objects and unsuccessful native reads."""
        groups = self._split_by_pool(pages, success_mask)
        with self._lock:
            for pool, values in groups:
                hits = sum(values)
                self._increment(pool, "read_hits", hits)
                self._increment(pool, "read_misses", len(values) - hits)

    def record_write(self, pages, success_mask) -> None:
        groups = self._split_by_pool(pages, success_mask)
        failures = 0
        with self._lock:
            for pool, values in groups:
                written = sum(values)
                self._increment(pool, "write_successes", written)
                self._increment(pool, "write_failures", len(values) - written)
                failures += len(values) - written
        if failures:
            logger.warning("GCS write failed for %d pages", failures)

    def record_failure(self, operation: str, exc: Exception, pages) -> None:
        """An exception invalidates the whole batch, including both pools."""
        swa = sum(name == PoolName.SWA for _, name in pages)
        field = f"{operation}_failures"
        with self._lock:
            for pool, count in ((self.full, len(pages) - swa), (self.swa, swa)):
                self._increment(pool, field, count)
        logger.warning("GCS %s failed for %d pages: %s", operation, len(pages), exc)

    def record_skipped_backup(self, tokens: int) -> None:
        with self._lock:
            self.skipped_backup_failures += 1
        if self._metrics is not None:
            self._metrics.skipped.inc()
        logger.warning("GCS backup skipped, no host room for a %d-token node", tokens)

    def record_dropped_hashes(self, count: int) -> None:
        with self._lock:
            self.access_log_dropped += count
        if self._metrics is not None:
            self._metrics.dropped.inc(count)
        logger.warning("GCS access log dropped %d hashes after upload retries", count)

    def _increment(self, pool: PoolStats, field: str, count: int) -> None:
        """Update one batch outcome while the caller holds the stats lock."""
        if not count:
            return
        setattr(pool, field, getattr(pool, field) + count)
        if self._metrics is not None:
            name = "full" if pool is self.full else "swa"
            self._metrics.pages[name, field].inc(count)

    def _split_by_pool(self, pages, results):
        full, swa = [], []
        for (_, name), result in zip(pages, results):
            (swa if name == PoolName.SWA else full).append(result)
        return (self.full, full), (self.swa, swa)
