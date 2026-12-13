# SPDX-License-Identifier: Apache-2.0
"""Check which pages exist in GCS and find the longest restorable prompt prefix."""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, List, NamedTuple, Optional

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)

from .layout import GcsStorageLayout
from .stats import GcsStats

logger = logging.getLogger(__name__)

# Internal constants
# Overlap page existence checks across queued prefetch operations.
_EXISTS_WORKERS = 4


class PageExistenceResult(NamedTuple):
    keys: List[str]
    signature: tuple
    existing: set


def _transfer_signature(pool_transfers):
    return tuple((t.name, t.hit_policy) for t in pool_transfers or ())


def _match_pages(
    keys: List[str],
    pool_transfers: Optional[List[PoolTransfer]],
    has_component: Callable[[str, str], bool],
) -> PoolTransferResult:
    """The restorable prefix of `keys` from which (page hash, pool name) pairs are stored.

    No I/O: `has_component(page_hash, pool_name)` answers from the existence results.
    """
    # Longest contiguous KV prefix present in storage.
    kv_pages = next(
        (i for i in range(len(keys)) if not has_component(keys[i], PoolName.KV)),
        len(keys),
    )

    hit_count: dict[str, int] = {PoolName.KV: kv_pages} if kv_pages else {}
    # With tail-only SWA backups, page 5 can end a valid prefix even if page 4
    # cannot. The caller intersects all restorable lengths across ranks.
    restorable = list(range(1, kv_pages + 1))
    has_trailing = any(
        t.hit_policy == PoolHitPolicy.TRAILING_PAGES for t in pool_transfers or []
    )

    for transfer in pool_transfers or []:
        if not restorable:
            break
        name = transfer.name
        if transfer.hit_policy == PoolHitPolicy.ALL_PAGES:
            boundary = next(
                (i for i in range(kv_pages) if not has_component(keys[i], name)),
                kv_pages,
            )
            pool_restorable = set(range(1, boundary + 1))
        else:  # trailing_pages
            tail_pages = len(transfer.keys or ()) or 1
            pool_restorable = {
                end
                for end in range(1, kv_pages + 1)
                if all(
                    has_component(keys[i], name)
                    for i in range(max(0, end - tail_pages), end)
                )
            }
            boundary = max(pool_restorable, default=0)
        if boundary:
            hit_count[name] = boundary
        restorable = [p for p in restorable if p in pool_restorable]

    return PoolTransferResult(
        restorable[-1] if restorable else 0,
        hit_count,
        restorable if has_trailing else None,
    )


class PageExistenceChecker:
    """Checks which page objects exist and turns the answer into a restorable prefix."""

    def __init__(
        self,
        *,
        client,
        layout: GcsStorageLayout,
        stats: GcsStats,
    ):
        self._client = client
        self._layout = layout
        self._stats = stats
        # Overlap queued existence checks while the prefetch thread handles earlier requests.
        self._exists_executor = ThreadPoolExecutor(
            _EXISTS_WORKERS, thread_name_prefix="gcs-exists"
        )

    def shutdown(self) -> None:
        self._exists_executor.shutdown(wait=False, cancel_futures=True)

    def batch_exists_async(
        self,
        hash_keys: Callable[[], List[str]],
        pool_transfers: Optional[List[PoolTransfer]],
    ) -> Optional[Future[PageExistenceResult]]:
        """Check page existence before prefix matching. KV-only checks stay inline."""
        if not pool_transfers:
            return None
        signature = _transfer_signature(pool_transfers)

        def _check_exists():
            keys = hash_keys()
            return PageExistenceResult(
                keys, signature, self._get_existing_pages(keys, signature)
            )

        try:
            return self._exists_executor.submit(_check_exists)
        except RuntimeError:  # the backend is closed
            return None

    def batch_exists(self, keys: List[str]) -> int:
        if not keys:
            return 0
        # The scheduler commits to the hit length before reading. Check every
        # KV page inline so a partial backup cannot hide a hole in the prefix.
        existing = self._get_existing_pages(keys)
        return next(
            (i for i, key in enumerate(keys) if (key, PoolName.KV) not in existing),
            len(keys),
        )

    def batch_exists_v2(
        self,
        keys: List[str],
        pool_transfers: Optional[List[PoolTransfer]] = None,
        future: Optional[Future[PageExistenceResult]] = None,
    ) -> PoolTransferResult:
        signature = _transfer_signature(pool_transfers)
        existing = self._resolve_exists(keys, signature, future)
        return _match_pages(
            keys,
            pool_transfers,
            lambda page_hash, name: (page_hash, name) in existing,
        )

    def _resolve_exists(
        self, keys, signature, future: Optional[Future[PageExistenceResult]]
    ) -> set:
        if future is not None:
            try:
                result = future.result()
            except Exception:
                logger.warning(
                    "GCS existence check failed, retrying inline", exc_info=True
                )
            else:
                if result.keys == keys and result.signature == signature:
                    return result.existing
        return self._get_existing_pages(keys, signature)

    def _get_existing_pages(self, keys, signature=()) -> set:
        """Check each requested page using read-only GCS metadata requests."""
        names = {PoolName.KV} | {name for name, _ in signature}
        pages = [(key, name) for name in sorted(names) for key in keys]
        paths = [self._layout.page_path(*page) for page in pages]
        if not paths:
            return set()
        try:
            # Rust limits concurrent GetObject calls and preserves input order.
            exists_results = self._client.batch_exists(paths)
        except Exception as exc:
            self._stats.record_failure("exists", exc, pages)
            return set()
        self._stats.record_exists(pages, exists_results)
        return {page for page, ok in zip(pages, exists_results) if ok}
