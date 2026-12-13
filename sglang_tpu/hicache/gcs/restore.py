# SPDX-License-Identifier: Apache-2.0
"""Check GCS while requests wait and hold the host layout stable during restore."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial

from typing_extensions import override

from sglang.srt.managers.cache_controller import PrefetchAck
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    count_pool_hits,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import PrefetchOperation
from sglang.srt.mem_cache.utils import get_storage_hash_str

logger = logging.getLogger(__name__)


class GcsPrefetchOperation(PrefetchOperation):
    """Own a queued multi-pool existence check until consumed or cancelled."""

    def start_exists_check(self, backend, page_size: int) -> None:
        self.exists_future = backend.batch_exists_async(
            partial(
                get_storage_hash_str,
                self.token_ids,
                self.last_hash,
                page_size=page_size,
            ),
            self.pool_transfers,
        )

    @override
    def mark_terminate(self):
        super().mark_terminate()
        future = self._take_exists_future()
        if future is not None:
            future.cancel()

    def storage_hit_query(self, backend, page_size: int) -> tuple[list[str], int]:
        keys = get_storage_hash_str(self.token_ids, self.last_hash, page_size=page_size)
        self.all_hash_values = keys
        result = backend.batch_exists_v2(
            keys, self.pool_transfers, exists_future=self._take_exists_future()
        )
        # Preserve both the common prefix and each pool's independent boundary
        # for upstream rank reduction and buffer-mode admission.
        pages = result.kv_hit_pages
        self.pool_storage_result.update_kv_hit_pages(pages)
        self.pool_storage_result.restorable_prefix_pages = (
            result.restorable_prefix_pages
        )
        self.query_pool_hit_pages = dict(result.extra_pool_hit_pages)
        self.query_pool_hit_pages.setdefault(PoolName.KV, pages)
        return keys[:pages], pages * page_size

    def _take_exists_future(self):
        with self._lock:
            future, self.exists_future = self.exists_future, None
            return future


class GcsRestore:
    """Restore one FULL prompt and optional SWA tail under the host layout lease."""

    def __init__(self, controller, operation):
        self._backend = controller.storage_backend
        self._host_pool = controller.storage_host_pool
        self._stop = controller.storage_stop_event
        self._acks = controller.prefetch_sync_queue
        self._page_size = controller.page_size
        self._op = operation

    def try_restore(self) -> bool:
        """Return False for upstream fallback only before publishing any progress."""
        op = self._op
        if not op.hash_value or op.is_terminated() or self._stop.is_set():
            return False

        try:
            swa = None
            if op.pool_transfers:
                swa = _swa_batch_transfer(op, self._backend, self._stop)
                if swa is None:
                    return False
            result = self._read_pages(swa)
        except Exception:
            logger.exception(
                "GCS restore failed for %s, using upstream reads", op.request_id
            )
            return False
        if result is None:
            return False

        full_success, swa_success = result
        completed = self._publish_full_acks(full_success)
        # Upstream expects a sidecar ack even for an empty transfer list.
        if op.pool_transfers is not None:
            hits = {}
            if (
                swa is not None
                and completed == len(op.hash_value)
                and not op.is_terminated()
                and not self._stop.is_set()
            ):
                op.pool_transfers[0].keys = swa.keys
                hits = count_pool_hits({PoolName.SWA: swa_success})
            self._acks.put(PrefetchAck(rid=op.request_id, operation=op, pool_hits=hits))
        return True

    def _read_pages(self, swa: PoolTransfer | None):
        op = self._op
        if swa is not None:
            return self._backend.batch_read_full_and_swa(
                self._host_pool, op.hash_value, op.host_indices, swa
            )
        full = self._backend.batch_get_direct(
            self._host_pool, op.hash_value, op.host_indices
        )
        return None if full is None else (full, [])

    def _publish_full_acks(self, success: list[bool]) -> int:
        """All ranks reduce one cumulative count per window, even after a miss."""
        op = self._op
        completed = 0
        for start in range(0, len(op.hash_value), STORAGE_BATCH_SIZE):
            if completed == start and not self._stop.is_set():
                for ok in success[start : start + STORAGE_BATCH_SIZE]:
                    if not ok or op.is_terminated():
                        break
                    completed += 1
            self._acks.put(
                PrefetchAck(
                    rid=op.request_id,
                    operation=op,
                    completed_tokens=completed * self._page_size,
                )
            )
        return completed


def _swa_batch_transfer(operation, backend, stop_event) -> PoolTransfer | None:
    """Select the SWA tail that can share one native read with FULL.

    Requires one trailing SWA transfer with CPU host indices and a pool
    that supports in-place reads. Prompt length does not limit grouping.
    The returned transfer keeps only the last keys of the prompt.
    """
    transfers = operation.pool_transfers or []
    if (
        operation.is_terminated()
        or stop_event.is_set()
        or getattr(operation, "is_pp_broadcast", False)
        or operation.sidecar_hash_values is not None
        or not operation.hash_value
        or len(transfers) != 1
    ):
        return None
    transfer = transfers[0]
    if (
        transfer.name != PoolName.SWA
        or transfer.indices_from_pool is not None
        or transfer.hit_policy != PoolHitPolicy.TRAILING_PAGES
        or not transfer.keys
    ):
        return None
    keys = operation.hash_value[-len(transfer.keys) :]
    pool = backend.registered_pools.get(PoolName.SWA)
    if pool is None:
        return None
    if (
        not hasattr(pool, "direct_read_target")
        or transfer.host_indices is None
        or transfer.host_indices.device.type != "cpu"
        or transfer.host_indices.numel() != len(keys) * pool.page_size
    ):
        return None
    return replace(transfer, keys=keys)
