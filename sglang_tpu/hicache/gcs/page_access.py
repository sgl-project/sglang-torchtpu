# SPDX-License-Identifier: Apache-2.0
"""Track page use and manage immutable access logs for each shard.

Each upload covers one writer, shard and window. Retries reuse the same
UUID and bytes. A V2 entry pairs a 64-byte hex page hash with a 32-bit
pool mask. Readers also accept V1 logs, which contain only hashes.
"""

import logging
import random
import struct
import threading
import time
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

from sglang.srt.mem_cache.hicache_storage import PoolName

from .layout import (
    ALL_POOLS,
    FULL_MASK,
    SWA_MASK,
    GcsStorageLayout,
    page_hash_of,
    parse_window,
    window_start,
)
from .stats import GcsStats

logger = logging.getLogger(__name__)

# Internal constants
# Bound the retry queue during outages by dropping the oldest logs first.
_MAX_UNSENT_LOGS = 256
# Maximum concurrent uploads per flush or downloads per shard read.
_ACCESS_LOG_IO_WORKERS = 2


class AccessLogFormat:
    """Sorted page hashes and little-endian uint32 pool masks."""

    MAGIC = b"GCS_ACCESS_LOG_V2"
    _V1_MAGIC = b"GCS_ACCESS_LOG_V1"
    # Format identifier, entry count and CRC32 of the complete body.
    HEADER = struct.Struct(f"<{len(MAGIC)}sII")
    _ENTRY = struct.Struct("<64sI")
    _V1_ENTRY = struct.Struct("<64s")

    @classmethod
    def encode(cls, masks: dict[str, int]) -> bytes:
        body = bytearray(len(masks) * cls._ENTRY.size)
        for i, h in enumerate(sorted(masks)):
            if len(h) != 64:
                raise ValueError("Expected a 64-character page hash")
            cls._ENTRY.pack_into(body, i * cls._ENTRY.size, h.encode("ascii"), masks[h])
        return cls.HEADER.pack(cls.MAGIC, len(masks), zlib.crc32(body)) + body

    @classmethod
    def decode(cls, raw: bytes) -> dict[str, int] | None:
        """Charge legacy hash-only entries for both pools. Reject corrupt logs."""
        if len(raw) < cls.HEADER.size:
            return None
        magic, count, crc = cls.HEADER.unpack_from(raw)
        if magic not in (cls.MAGIC, cls._V1_MAGIC):
            return None
        legacy = magic == cls._V1_MAGIC
        entry = cls._V1_ENTRY if legacy else cls._ENTRY
        body = memoryview(raw)[cls.HEADER.size :]
        if len(body) != count * entry.size or zlib.crc32(body) != crc:
            return None
        masks = {}
        for fields in entry.iter_unpack(body):
            h = fields[0]
            mask = ALL_POOLS if legacy else fields[1]
            # GC uses hashes to reconstruct deletion paths. Unknown bits require
            # a newer reader that knows how to account for the additional pools.
            if h.translate(None, b"0123456789abcdef") or not mask or mask & ~ALL_POOLS:
                return None
            key = h.decode("ascii")
            masks[key] = masks.get(key, 0) | mask
        return masks

    @classmethod
    def hash_count(cls, size: int, *, legacy_possible: bool = False) -> int:
        """Count V2 entries, or use the smaller V1 size for an upper bound on listings."""
        entry = cls._V1_ENTRY if legacy_possible else cls._ENTRY
        return max(size - cls.HEADER.size, 0) // entry.size


class _PendingUpload(NamedTuple):
    window: int
    name: str
    data: bytes


class ListedLog(NamedTuple):
    name: str
    size: int
    created_us: int
    window: int

    @property
    def hash_bound(self) -> int:
        return AccessLogFormat.hash_count(self.size, legacy_possible=True)


class Log(NamedTuple):
    name: str
    created: float  # object creation time, epoch s
    window: int  # window start, epoch s
    masks: dict[str, int]


class PageAccessLog:
    """Buffer local accesses and provide per-shard log operations for GC."""

    def __init__(
        self,
        client,
        layout: GcsStorageLayout,
        interval: int,
        writer_id: str,
        now=time.time,
        *,
        stats=None,
    ):
        self._client = client
        self._layout = layout
        self._interval = interval
        self._writer_id = writer_id
        self._now = now
        self._pending: dict[tuple[int, str], dict[str, int]] = {}
        # Retries keep the original object name and encoded bytes.
        self._failed: list[_PendingUpload] = []
        self._leaves: set[str] = set()
        self._leaf_window = 0
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._stats = stats if stats is not None else GcsStats()

    @property
    def dropped(self) -> int:
        return self._stats.snapshot()["access_log_dropped"]

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._upload_loop, name="gcs-access-log", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Wake the uploader and wait up to ten seconds for its final flush."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def record(self, pages) -> None:
        """Merge (page hash, pool name) pairs into one entry per window."""
        masks = {}
        for key, pool in pages:
            h = page_hash_of(key)
            if h:
                bit = SWA_MASK if pool == PoolName.SWA else FULL_MASK
                masks[h] = masks.get(h, 0) | bit
        with self._lock:
            start = window_start(self._now(), self._interval)
            for h, mask in masks.items():
                shard = self._layout.shard_name(h)
                pending = self._pending.setdefault((start, shard), {})
                pending[h] = pending.get(h, 0) | mask

    def mark_prefix_seen(self, prefix_hash: str) -> bool:
        """Mark the prefix as seen and return True only on its first hit this window."""
        with self._lock:
            start = window_start(self._now(), self._interval)
            if start != self._leaf_window:
                self._leaves, self._leaf_window = set(), start
            if prefix_hash in self._leaves:
                return False
            self._leaves.add(prefix_hash)
            return True

    # ---- sweep side: list, read, retire ----

    def list_logs(self, shard) -> list[ListedLog]:
        """List log metadata without downloading the entries."""
        prefix = self._layout.access_dir(shard)
        listed = []
        for name, size, created_us in self._client.list_objects(prefix):
            parts = name[len(prefix) :].split("/")
            window = parse_window(parts[0]) if len(parts) == 2 else None
            if window is not None:  # anything else is not ours: never read or deleted
                listed.append(ListedLog(name, size, created_us, window))
        return listed

    def read_logs(self, listed) -> list[Log]:
        """Read logs concurrently and reject the entire set if any log is damaged."""

        def read_one(entry):
            name, size, created_us, window = entry
            raw = self._client.get_bytes(name, size)
            masks = AccessLogFormat.decode(raw) if raw is not None else None
            if masks is None:
                raise RuntimeError(f"GCS gc cannot read access log {name}")
            return Log(name, created_us / 1e6, window, masks)

        with ThreadPoolExecutor(_ACCESS_LOG_IO_WORKERS) as pool:
            return list(pool.map(read_one, listed))

    def delete_logs(self, logs) -> None:
        """Retire immutable upload names. A retry can only recreate identical bytes."""
        if not logs:
            return
        count, error = self._client.batch_delete([log.name for log in logs])
        if count != len(logs):
            logger.warning("GCS gc retired %d of %d logs: %s", count, len(logs), error)

    def _flush(self, before: float) -> bool:
        """Upload windows starting before the cutoff and retry failed uploads unchanged.

        Pass infinity at shutdown to include the open window. Return True when
        no uploads remain to retry.
        """
        with self._flush_lock:
            with self._lock:
                closed = {
                    k: self._pending.pop(k)
                    for k in list(self._pending)
                    if k[0] < before
                }
            # Encode outside the recording lock. Only flushers touch the retry queue.
            for (window, shard), masks in closed.items():
                log_id = f"{self._writer_id}-{uuid.uuid4().hex}"
                name = self._layout.access_path(shard, window, log_id)
                self._failed.append(
                    _PendingUpload(window, name, AccessLogFormat.encode(masks))
                )
            self._trim()
            with ThreadPoolExecutor(_ACCESS_LOG_IO_WORKERS) as pool:
                results = pool.map(self._upload, self._failed)
                self._failed = [log for log, ok in zip(self._failed, results) if not ok]
            return not self._failed

    def _upload_loop(self) -> None:
        boundary = window_start(self._now(), self._interval) + self._interval
        while not self._stop.is_set():
            # Each writer independently picks a time in the next window.
            upload_at = boundary + random.random() * self._interval
            if self._stop.wait(max(0, upload_at - self._now())):
                break
            start = window_start(self._now(), self._interval)
            try:
                if not self._flush(before=start):
                    # Allow one retry in the remaining grace period.
                    retry_at = (upload_at + start + self._interval) / 2
                    if self._stop.wait(max(0, retry_at - self._now())):
                        break
                    self._flush(before=start)
            except Exception:
                logger.exception("GCS access log flush failed")
            boundary = start + self._interval
        if not self._flush(before=float("inf")):
            logger.warning("GCS access logs remain unsent at shutdown")

    def _upload(self, log: _PendingUpload) -> bool:
        try:
            return self._client.put_bytes(log.name, log.data)
        except Exception as exc:
            logger.warning("GCS access log upload failed: %s", exc)
            return False

    def _trim(self) -> None:
        """Drop the oldest windows first, preserving upload order within a window."""
        excess = len(self._failed) - _MAX_UNSENT_LOGS
        if excess <= 0:
            return
        self._failed.sort(key=lambda log: log.window)
        lost = sum(
            AccessLogFormat.hash_count(len(log.data)) for log in self._failed[:excess]
        )
        del self._failed[:excess]
        self._stats.record_dropped_hashes(lost)
