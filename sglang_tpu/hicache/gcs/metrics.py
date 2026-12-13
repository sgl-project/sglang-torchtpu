# SPDX-License-Identifier: Apache-2.0
"""Prometheus metrics for physical GCS page operations and cache maintenance."""

import threading
import time

from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
from sglang.srt.observability.utils import exponential_buckets

# HiCache can poll once per scheduler step. Bound native snapshot overhead.
_TRANSPORT_POLL_SEC = 1
_TRANSPORT_COUNTERS = {
    "directpath_dials_failed": "Failed DirectPath connection attempts.",
    "directpath_discovery_errors": "Failed DirectPath discovery rounds.",
    "directpath_tls_fallback_picks": "DirectPath selections with no ready channel.",
    "quota_retries": "Retries after GCS quota throttling.",
    "token_failures": "Failed credential requests, including timeouts.",
}
_RANK_LABELS = ("tp_rank", "dp_rank", "pp_rank", "attn_cp_rank")
_PAGE_RESULTS = {
    "exists": {"hits": "hit", "misses": "miss", "failures": "failure"},
    "read": {"hits": "hit", "misses": "miss", "failures": "failure"},
    "write": {"successes": "success", "failures": "failure"},
}

# A backend can be detached and reattached in the same scheduler process.
_lock = threading.Lock()
_collectors = None


class _Collectors:
    def __init__(self, registry):
        from prometheus_client import Counter, Gauge, Histogram

        self.directpath_channels = Gauge(
            "sglang:hicache_gcs_directpath_channels",
            "Connected DirectPath channels on the attached GCS client.",
            _RANK_LABELS,
            multiprocess_mode="livesum",
            registry=registry,
        )
        self.transport = {
            name: Counter(
                f"sglang:hicache_gcs_{name}_total",
                description,
                _RANK_LABELS,
                registry=registry,
            )
            for name, description in _TRANSPORT_COUNTERS.items()
        }
        # A native client's cumulative counters survive detach and reattach.
        self.transport_snapshots = {}
        self.pages = {
            operation: Counter(
                f"sglang:hicache_gcs_{operation}_total",
                f"GCS KV page {operation} outcomes across physical objects.",
                (*_RANK_LABELS, "pool", "result"),
                registry=registry,
            )
            for operation in _PAGE_RESULTS
        }
        self.read_bytes = Counter(
            "sglang:hicache_gcs_read_bytes_total",
            "Successful KV page payload bytes read from GCS, before prefix selection.",
            (*_RANK_LABELS, "pool"),
            registry=registry,
        )
        self.read_inflight = Gauge(
            "sglang:hicache_gcs_read_inflight",
            "Concurrent native KV read batches.",
            _RANK_LABELS,
            multiprocess_mode="livesum",
            registry=registry,
        )

        def duration_histogram(name, description):
            return Histogram(
                f"sglang:hicache_gcs_{name}_duration_seconds",
                description,
                _RANK_LABELS,
                buckets=exponential_buckets(start=1, width=2, length=12),
                registry=registry,
            )

        self.read_duration = duration_histogram(
            "read", "Seconds spent in a native KV read batch."
        )
        self.queue_duration = duration_histogram(
            "prefetch_queue",
            "Seconds waiting in the prefetch I/O queue after allocation.",
        )
        self.restore_duration = duration_histogram(
            "restore",
            "Seconds from prefetch creation to the final synchronized host acknowledgement.",
        )
        self.skipped = Counter(
            "sglang:hicache_gcs_skipped_backup_total",
            "Cache nodes skipped for backup because host memory was full.",
            _RANK_LABELS,
            registry=registry,
        )
        self.dropped = Counter(
            "sglang:hicache_gcs_access_log_dropped_total",
            "Page hashes dropped from the access log retry queue.",
            _RANK_LABELS,
            registry=registry,
        )
        self.duration = duration_histogram(
            "gc",
            "Active GC time per window, excluding waits between shard slots.",
        )


class GcsMetrics:
    """Bind rank and outcome labels once when storage metrics are enabled."""

    def __init__(self, config: HiCacheStorageConfig, client):
        # Import only after the server sets PROMETHEUS_MULTIPROC_DIR.
        from prometheus_client import REGISTRY

        global _collectors
        with _lock:
            if _collectors is None:
                _collectors = _Collectors(REGISTRY)
            collectors = _collectors

        ranks = tuple(getattr(config, name) for name in _RANK_LABELS)
        self._client = client
        self._channels = collectors.directpath_channels.labels(*ranks)
        self._transport = {
            name: counter.labels(*ranks)
            for name, counter in collectors.transport.items()
        }
        with _lock:
            self._previous = collectors.transport_snapshots.setdefault(client, {})
        self._next_poll = 0.0
        self.update_transport()
        self.pages = {
            (pool, f"{operation}_{field}"): collectors.pages[operation].labels(
                *ranks, pool, result
            )
            for pool in ("full", "swa")
            for operation, outcomes in _PAGE_RESULTS.items()
            for field, result in outcomes.items()
        }
        self.read_bytes = {
            pool: collectors.read_bytes.labels(*ranks, pool) for pool in ("full", "swa")
        }
        self.read_inflight = collectors.read_inflight.labels(*ranks)
        self.read_duration = collectors.read_duration.labels(*ranks)
        self.queue_duration = collectors.queue_duration.labels(*ranks)
        self.restore_duration = collectors.restore_duration.labels(*ranks)
        self.skipped = collectors.skipped.labels(*ranks)
        # Only TP rank zero records access logs and runs GC.
        if config.tp_rank == 0:
            self.dropped = collectors.dropped.labels(*ranks)
            self.duration = collectors.duration.labels(*ranks)

    def update_transport(self, *, closing: bool = False) -> None:
        """Publish only new events from this process's cached native client."""
        now = time.monotonic()
        if not closing and now < self._next_poll:
            return
        with _lock:
            self._next_poll = now + _TRANSPORT_POLL_SEC
            snapshot = self._client.stats()
            self._channels.set(0 if closing else snapshot.get("directpath_channels", 0))
            for name, counter in self._transport.items():
                value = snapshot.get(name, 0)
                delta = value - self._previous.get(name, 0)
                if delta > 0:
                    counter.inc(delta)
                self._previous[name] = value
