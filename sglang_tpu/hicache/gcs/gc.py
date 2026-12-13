# SPDX-License-Identifier: Apache-2.0
"""Evict KV pages using access logs without listing the KV objects in GCS.

TP rank 0 workers compete to sweep each shard once per window. The worker
that claims a shard keeps the newest whole windows that fit its budget.
It counts each hash at its most recent use and includes every recorded
pool and distinct rank suffix in the size estimate.

Logs from the current and previous windows can protect pages while servers
finish uploading. GC protects late uploads for one interval after GCS
creates the log object.
"""

import logging
import random
import threading
import time
from typing import Callable, NamedTuple

from .client import delete_abandoned_probes
from .layout import (
    ALL_POOLS,
    GcsStorageLayout,
    PoolBytes,
    parse_window,
    window_name,
    window_start,
)
from .stats import GcsStats

logger = logging.getLogger(__name__)

# Retain sweep claims and active markers for the previous three windows.
_CLAIM_RETENTION_WINDOWS = 3
# Target object count per deletion round. Keep each page hash together.
_DELETE_BATCH_SIZE = 4000


class Plan(NamedTuple):
    victims: list  # page hashes to delete, oldest window first
    retained: dict[str, int]  # bits preserved by kept or protected logs
    masks: dict[str, int]  # all pools observed across settled windows
    kept_bytes: int
    retire_now: list  # logs covered by newer retained logs
    pending: list  # older logs awaiting deletion or coverage by retained logs
    evict_before: int | None  # exclusive end of the newest window over budget


def _merge_masks(dest, logs):
    for log in logs:
        for h, mask in log.masks.items():
            dest[h] = dest.get(h, 0) | mask


def _covered(log, retained, deleted=()):
    """Retire only when every pool bit survives elsewhere or the entire hash is gone."""
    return all(
        h in deleted or not (mask & ~retained.get(h, 0))
        for h, mask in log.masks.items()
    )


def _plan_sweep(logs, *, now, interval, target_bytes, pool_bytes: PoolBytes) -> Plan:
    """Charge each hash at its most recent use, including pools seen only in older logs."""

    def protected(log):
        upload_deadline = log.window + 2 * interval
        return log.created >= upload_deadline and now - log.created < interval

    masks = {}
    _merge_masks(masks, logs)
    retained = {}
    _merge_masks(retained, (log for log in logs if protected(log)))
    total = sum(pool_bytes.for_mask(masks[h]) for h in retained)
    by_window: dict[int, list] = {}
    for log in logs:
        by_window.setdefault(log.window, []).append(log)

    evict_before = None
    retire_now, pending, victim_windows = [], [], []
    # Only strictly newer kept logs can make a kept log redundant.
    newer = {}
    for window in sorted(by_window, reverse=True):
        window_logs = by_window[window]
        hashes = set().union(*(log.masks for log in window_logs))
        if evict_before is None:
            added_bytes = sum(
                pool_bytes.for_mask(masks[h]) for h in hashes if h not in retained
            )
            if total + added_bytes > target_bytes:
                evict_before = window + interval
        if evict_before is not None:
            victim_windows.append(hashes)
            pending += [log for log in window_logs if not protected(log)]
            continue
        retire_now += [
            log for log in window_logs if not protected(log) and _covered(log, newer)
        ]
        total += added_bytes
        _merge_masks(retained, window_logs)
        _merge_masks(newer, window_logs)
    victims, queued = [], set()
    for hashes in reversed(victim_windows):
        for h in sorted(hashes - retained.keys() - queued):
            victims.append(h)
            queued.add(h)
    return Plan(victims, retained, masks, total, retire_now, pending, evict_before)


def _retirable(pending, retained, deleted) -> list:
    return [log for log in pending if _covered(log, retained, deleted)]


def _sweep_shard(
    client,
    access_log,
    shard,
    *,
    page_names: Callable[[str], tuple[list, list]],
    now: Callable[[], float],
    interval: int,
    target_bytes: float,
    pool_bytes: PoolBytes,
    deadline: float,
    window: int | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> tuple[int, int]:
    """Return the completed deletion count and estimated bytes.

    A failed listing or unreadable log aborts the sweep before deletion.
    Protection and the deadline can leave a shard above its target.
    """
    # The last closed window is still uploading. Its visible hashes can prevent
    # eviction, but incomplete windows do not set the capacity cutoff.
    if window is None:
        window = window_start(now(), interval)
    cutoff = window - interval
    listed = [entry for entry in access_log.list_logs(shard) if entry.window < cutoff]
    # Skip the download if even the upper bound fits the shard budget.
    if (
        sum(entry.hash_bound for entry in listed) * pool_bytes.for_mask(ALL_POOLS)
        <= target_bytes
    ):
        return 0, 0
    logs = access_log.read_logs(listed)
    plan = _plan_sweep(
        logs,
        now=now(),
        interval=interval,
        target_bytes=target_bytes,
        pool_bytes=pool_bytes,
    )
    if plan.kept_bytes > target_bytes:
        logger.warning(
            "GCS shard %s keeps about %d bytes, above its %d byte target: protected late "
            "uploads alone exceed it; raise gcs_max_gb",
            shard,
            plan.kept_bytes,
            target_bytes,
        )
    # Re-list to include both windows in progress and late uploads.
    late = []
    if plan.victims:
        known = {entry.name for entry in listed}
        late = access_log.read_logs(
            [e for e in access_log.list_logs(shard) if e.name not in known]
        )
    retained = plan.retained
    _merge_masks(retained, late)
    victims = [h for h in plan.victims if h not in retained]
    if victims and not retained:
        logger.warning(
            "GCS shard %s deletes every page: its newest unprotected window alone exceeds "
            "the %d byte target; raise gcs_max_gb or lower "
            "gcs_gc_interval_sec",
            shard,
            target_bytes,
        )
    deleted = _delete_pages(
        client, victims, page_names, now, deadline, stopped, window // interval
    )
    # Retired even after a deadline stop, so the next sweep resumes where this one ended.
    doomed = plan.retire_now + _retirable(plan.pending, retained, deleted)
    access_log.delete_logs(doomed)
    deleted_bytes = sum(pool_bytes.for_mask(plan.masks[h]) for h in deleted)
    if plan.evict_before is not None:
        logger.info(
            "GCS GC eviction window=%s shard=%s evict_before_utc=%s "
            "candidate_hashes=%d deleted_hashes=%d estimated_deleted_gb=%.3f",
            window_name(window),
            shard,
            window_name(plan.evict_before),
            len(victims),
            len(deleted),
            deleted_bytes / 1_000_000_000,
        )
    return len(deleted), deleted_bytes


def _delete_pages(client, victims, page_names, now, deadline, stopped, window=0) -> set:
    """Delete SWA before FULL in each batch and count only completed batches.

    Return the hashes whose objects were deleted or already absent on all ranks.
    A failed batch stops further page deletions for this sweep.
    """
    deleted: set = set()
    if not victims:
        return deleted
    per_hash = sum(len(names) for names in page_names(victims[0]))
    step = max(1, _DELETE_BATCH_SIZE // max(1, per_hash))
    # A fixed order restarts at the same names every window, so a log bigger than one
    # window's budget never finishes; a window-seeded order makes progress.
    random.Random(window).shuffle(victims)
    for start in range(0, len(victims), step):
        if now() >= deadline or stopped():
            break
        chunk = victims[start : start + step]
        swa, full = [], []
        for h in chunk:
            s, f = page_names(h)
            swa += s
            full += f
        for names in (swa, full):
            if now() >= deadline or stopped():
                return deleted  # this chunk is not counted: its FULL pages may remain
            count, error = client.batch_delete(names) if names else (0, None)
            if count != len(names):
                logger.warning(
                    "GCS gc deleted %d of %d objects, first error: %s; retrying next window",
                    count,
                    len(names),
                    error,
                )
                return deleted
        deleted.update(chunk)
    return deleted


def _other_sweep_active(client, prefix, start, interval) -> bool:
    """Reap expired claims and check for a previous owner's outstanding RPCs."""
    oldest = start - _CLAIM_RETENTION_WINDOWS * interval
    expired = []
    busy = False
    for name, *_ in client.list_objects(prefix):
        suffix = name[len(prefix) :]
        window = parse_window(suffix.removesuffix(".active"))
        if window is None or window_name(window) != suffix.removesuffix(".active"):
            continue
        if window < oldest:
            expired.append(name)
        elif suffix.endswith(".active") and window != start:
            busy = True
    if expired:
        client.batch_delete(expired)
    return busy


class _ShardResult(NamedTuple):
    claimed: bool
    deleted_hashes: int = 0
    estimated_deleted_bytes: int = 0
    error: bool = False


class GcsGCWorker:
    """Claim shards in staggered slots and sweep settled access windows."""

    def __init__(
        self,
        *,
        client,
        layout: GcsStorageLayout,
        access_log,
        interval: int,
        max_bytes: int,
        stats: GcsStats,
        now=time.time,
    ):
        self._stats = stats
        self._layout = layout
        self._client = client
        self._access_log = access_log
        self._interval = interval
        # Each shard gets an equal share of the capacity.
        self._target = max_bytes / len(layout.shard_names)
        self._now = now
        self._stop = threading.Event()
        self._thread = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="gcs-gc", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def _wait_until(self, when: float) -> bool:
        return self._stop.wait(max(0, when - self._now()))

    def _sweep_window(self, now: float) -> None:
        """Spread claim attempts over fixed shard slots with independent jitter."""
        start = window_start(now, self._interval)
        window = window_name(start)
        shards = self._layout.shard_names
        slot = self._interval / len(shards)
        duration = 0.0
        claimed = deleted = estimated_deleted_bytes = errors = 0
        aborted = True
        logger.info("GCS GC started window=%s shards=%d", window, len(shards))
        try:
            for index, shard in enumerate(shards):
                opening = start + index * slot
                if self._wait_until(opening + random.random() * slot):
                    break
                # Every server uses the same deadline, even for the last shard.
                deadline = opening + self._interval
                if self._now() >= deadline:
                    break
                started = time.monotonic()
                result = self._claim_and_sweep(shard, start, deadline)
                duration += time.monotonic() - started
                claimed += result.claimed
                deleted += result.deleted_hashes
                estimated_deleted_bytes += result.estimated_deleted_bytes
                errors += result.error
            else:
                aborted = False
        finally:
            self._stats.record_gc_run(duration)
            logger.info(
                "GCS GC finished window=%s duration_sec=%.3f claimed_shards=%d "
                "deleted_hashes=%d estimated_deleted_gb=%.3f shard_exceptions=%d aborted=%s",
                window,
                duration,
                claimed,
                deleted,
                estimated_deleted_bytes / 1_000_000_000,
                errors,
                aborted,
            )

    def _loop(self) -> None:
        boundary = window_start(self._now(), self._interval) + self._interval
        while not self._wait_until(boundary):
            start = window_start(self._now(), self._interval)
            try:
                self._sweep_window(start)
            except Exception:
                logger.exception("GCS gc failed")
            # A late shard may finish after the next window has already opened.
            boundary = start + self._interval

    def _claim_and_sweep(self, shard: str, start: int, deadline: float) -> _ShardResult:
        claimed = False
        deleted = estimated_deleted_bytes = 0
        try:
            claim = self._layout.claim_path(shard, start)
            if not self._client.create_if_absent(claim):
                return _ShardResult(claimed=False)
            claimed = True
            # Claims persist for deduplication. The temporary marker also covers
            # requests still in flight when the next shard slot opens.
            active = self._layout.claim_path(shard, start, active=True)
            if not self._client.create_if_absent(active):
                return _ShardResult(claimed=True)
            try:
                busy = _other_sweep_active(
                    self._client, self._layout.claim_dir(shard), start, self._interval
                )
                if busy or self._stop.is_set() or self._now() >= deadline:
                    return _ShardResult(claimed=True)
                deleted, estimated_deleted_bytes = _sweep_shard(
                    self._client,
                    self._access_log,
                    shard,
                    page_names=self._layout.page_names,
                    now=self._now,
                    interval=self._interval,
                    target_bytes=self._target,
                    pool_bytes=self._layout.pool_bytes(),
                    window=start,
                    deadline=deadline,
                    stopped=self._stop.is_set,
                )
                if shard == self._layout.shard_names[0] and not self._stop.is_set():
                    delete_abandoned_probes(self._client, self._layout, self._now())
            finally:
                count, error = self._client.batch_delete([active])
                if count != 1:
                    logger.warning("GCS GC could not remove %s: %s", active, error)
        except Exception as exc:
            logger.warning("GCS gc of shard %s failed: %s", shard, exc)
            return _ShardResult(claimed, deleted, estimated_deleted_bytes, error=True)
        return _ShardResult(claimed, deleted, estimated_deleted_bytes)
