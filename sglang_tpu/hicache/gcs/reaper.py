# SPDX-License-Identifier: Apache-2.0
"""Sharded, time-bucketed GCS KV layout and the reaper that reclaims whole buckets."""

import calendar
import logging
import math
import random
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

# Objects live at `<root>/<shard>/<bucket>/<key>.bin`. The shard spreads writes over
# several key ranges; the bucket name sorts in time order.
SHARDS = 10
SHARD_NAMES = tuple(f"{i:02d}" for i in range(SHARDS))
_BUCKET_NAME = re.compile(r"\d{6}")
RESERVED_DIR = "_reaper"
BUCKET_SECS = 3600
RECENT_HOURS = 3
LOOKBACK_HOURS = 48
LOW_WATER_FRACTION = 0.8
_SWEEP_SECS = 300
_SLOT_KEEP_SECS = 86400


def shard_name(key: str) -> str:
    return SHARD_NAMES[zlib.crc32(key.encode()) % SHARDS]


def time_bucket_name(ts: float, bucket_secs: int = BUCKET_SECS) -> str:
    """Start of the bucket holding `ts` (UTC, whole hours), as mmddhh."""
    return time.strftime("%m%d%H", time.gmtime(int(ts) // bucket_secs * bucket_secs))


def bucket_start(name: str, now: float) -> int:
    """Epoch seconds of a bucket name, which has no year: the latest such hour not after `now`
    (a day of clock skew is allowed)."""
    year = time.gmtime(now).tm_year
    for y in range(year, year - 5, -1):
        try:
            ts = calendar.timegm(time.strptime(f"{y}{name}", "%Y%m%d%H"))
        except ValueError:  # Feb 29 in a non-leap year
            continue
        if ts <= now + 86400:
            return ts
    raise ValueError(f"invalid time bucket name {name!r}")


def is_time_bucket_name(name: str) -> bool:
    return _BUCKET_NAME.fullmatch(name) is not None


def retention_buckets(lookback_secs: int, bucket_secs: int, recent: int) -> int:
    return max(recent, math.ceil(lookback_secs / bucket_secs))


class GcsReaper:
    """Deletes whole old time buckets under `root` while usage is above 80% of `max_bytes`."""

    def __init__(
        self,
        *,
        client,
        root: str,
        max_bytes: int,
        bucket_secs: int = BUCKET_SECS,
        now=time.time,
    ):
        self._client = client
        self._root = root.strip("/")
        self._max_bytes = max_bytes
        self._time_bucket_secs = bucket_secs
        self._now = now
        # Sizes of buckets that no longer grow, so a sweep lists only the newest two.
        self._closed_sizes: dict[str, int] = {}
        self._warned = False
        self._stop = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._loop, name="gcs-reaper", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(_SWEEP_SECS * random.uniform(0.5, 1.5)):
            try:
                self.sweep_once()
            except Exception:
                logger.exception("GCS reaper sweep failed")

    def _path(self, *parts: str) -> str:
        return "/".join(p for p in (self._root, *parts) if p)

    def _dir(self, *parts: str) -> str:
        return self._path(*parts) + "/"

    def _claim_slot(self, now: float) -> bool:
        slot = int(now) // _SWEEP_SECS
        try:
            return self._client.create_if_absent(
                self._path(RESERVED_DIR, f"{slot:012d}")
            )
        except Exception as exc:
            logger.warning("GCS reaper slot claim failed, skipping this cycle: %s", exc)
            return False

    def _per_shard(self, fn):
        with ThreadPoolExecutor(SHARDS) as pool:
            return list(pool.map(fn, SHARD_NAMES))

    def _bucket_sizes(self, current: str, previous: str) -> dict[str, int]:
        """Bytes per bucket name, summed over all shards."""
        shard_dirs = self._per_shard(lambda s: self._client.list_dirs(self._dir(s)))
        names = sorted(
            {
                d.rstrip("/").rsplit("/", 1)[-1]
                for dirs in shard_dirs
                for d in dirs
                if is_time_bucket_name(d.rstrip("/").rsplit("/", 1)[-1])
            }
        )
        self._closed_sizes = {n: s for n, s in self._closed_sizes.items() if n in names}
        sizes = {}
        for name in names:
            if name in self._closed_sizes:
                sizes[name] = self._closed_sizes[name]
                continue
            sizes[name] = sum(
                self._per_shard(
                    lambda s: sum(
                        size
                        for _, size in self._client.list_object_sizes(
                            self._dir(s, name)
                        )
                    )
                )
            )
            if name not in (current, previous):
                self._closed_sizes[name] = sizes[name]
        return sizes

    def sweep_once(self) -> list[str]:
        """Returns the deleted bucket names."""
        now = self._now()
        if not self._claim_slot(now):
            return []
        current = time_bucket_name(now, self._time_bucket_secs)
        previous = time_bucket_name(
            now - self._time_bucket_secs, self._time_bucket_secs
        )
        limit = self._max_bytes * LOW_WATER_FRACTION
        sizes = self._bucket_sizes(current, previous)
        if sum(sizes.values()) > limit:
            # Cached sizes can be stale-high (a clear shrinks a closed bucket): list afresh
            # before deleting anything.
            self._closed_sizes.clear()
            sizes = self._bucket_sizes(current, previous)
        total = sum(sizes.values())
        deleted = []
        for name in sorted(sizes, key=lambda n: bucket_start(n, now)):
            if total <= limit or name == current:
                break
            doomed = []
            for shard in SHARD_NAMES:
                prefix = self._dir(shard, name)
                doomed += [
                    n
                    for n, _ in self._client.list_object_sizes(prefix)
                    if n.startswith(prefix)
                ]
            if self._client.batch_delete(doomed) != len(doomed):
                logger.warning(
                    "GCS reaper deleted fewer objects than listed in bucket %s; retrying next sweep",
                    name,
                )
                break
            total -= sizes.pop(name)
            self._closed_sizes.pop(name, None)
            deleted.append(name)
        if deleted:
            logger.info(
                "GCS reaper deleted %d buckets (%s..%s), %d bytes remain under %s",
                len(deleted),
                deleted[0],
                deleted[-1],
                total,
                self._root,
            )
        self._delete_old_slots(now)
        over = total > limit
        if over and not self._warned:
            logger.warning(
                "GCS usage %d bytes under %s is still above 80%% of max_bytes=%d after the "
                "sweep",
                total,
                self._root,
                self._max_bytes,
            )
        self._warned = over
        return deleted

    def _delete_old_slots(self, now: float) -> None:
        prefix = self._dir(RESERVED_DIR)
        oldest = int(now - _SLOT_KEEP_SECS) // _SWEEP_SECS
        old = []
        for name, _ in self._client.list_object_sizes(prefix):
            tail = name[len(prefix) :]
            if name.startswith(prefix) and tail.isdigit() and int(tail) < oldest:
                old.append(name)
        if old:
            self._client.batch_delete(old)
