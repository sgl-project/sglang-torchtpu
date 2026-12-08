"""What the prefill's spill engine and fill path share."""

from __future__ import annotations

import logging
import time
import weakref
from typing import Any, Dict, List, Optional, Tuple

import msgspec

from sglang_tpu.disaggregation.l2_extension.remote_index import (
    RemoteIndex,
    chain_hashes,
    chain_root,
)

logger = logging.getLogger(__name__)

# Arbitrary: often enough to follow a run, rare enough to stay quiet.
LOG_INTERVAL_S = 30.0


class NodeHashes:
    """Page hashes of radix nodes, memoized per node. A node's pages and end
    never change: a split only moves the node's start, so a memo whose end
    matches still holds, for the node's tail pages."""

    def __init__(self, *, cache: Any, page_size: int) -> None:
        self._cache = cache
        self._page_size = page_size
        # Node -> (its end in path pages, the hashes of its pages).
        self._memo: weakref.WeakKeyDictionary[Any, Tuple[int, List[int]]] = (
            weakref.WeakKeyDictionary()
        )

    def of(self, node: Any) -> Optional[Tuple[int, List[int]]]:
        """(path page index of the node's first page, its page hashes); None
        for a node that does not hold whole pages."""
        root = self._cache.tree_core.root_node
        path = []
        cur = node
        while cur is not root:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        page = self._page_size
        if any(len(n.key.token_ids) % page for n in path):
            return None
        h = chain_root(node.key.extra_key, node.key.cache_salt)
        end = 0
        result = None
        for n in path:
            pages = len(n.key.token_ids) // page
            end += pages
            memo = self._memo.get(n)
            if memo is not None and memo[0] == end and len(memo[1]) >= pages:
                hashes = memo[1][len(memo[1]) - pages :]
            else:
                hashes, _ = chain_hashes(n.key.token_ids, page_size=page, start=h)
                self._memo[n] = (end, hashes)
            if hashes:
                h = hashes[-1]
            result = (end - pages, hashes)
        return result

    def end_hash(self, node: Any) -> Optional[int]:
        """The hash of the node's last page; None as for ``of``."""
        hashes = self.of(node)
        return hashes[1][-1] if hashes is not None and hashes[1] else None

    def clear(self) -> None:
        self._memo.clear()


class AgreedClock:
    """Wall-clock seconds every rank agreed on in the last step that reduced
    them: the only clock replicated decisions may read."""

    def __init__(self) -> None:
        self.now = int(time.time())


class PrefillL2Context(msgspec.Struct, frozen=True):
    """One prefill engine's extension: its tree and host pools, the channel
    and rank agreement, and the replicated state spill and fill share."""

    cache: Any
    host_pool: Any
    page_size: int
    channel: Any
    lockstep: Any
    registry: Any
    index: RemoteIndex
    policy: Any
    hashes: NodeHashes
    clock: AgreedClock
    prefill_epoch: int
    # Hybrid sliding-window models: the host pool of windows and the window in
    # pages, rounded up. None and 0 on other models.
    swa_host_pool: Any = None
    window_pages: int = 0


def log_stats(stats: Dict[str, int], what: str, last: List[float]) -> None:
    now = time.monotonic()
    if now - last[0] < LOG_INTERVAL_S:
        return
    last[0] = now
    logger.info(
        "[l2-ext] %s %s", what, " ".join(f"{k}={v}" for k, v in stats.items() if v)
    )


# Upper bounds of the latency histogram buckets, in ms.
_LATENCY_BOUNDS_MS = (50, 100, 250, 500, 1000, 2500, 5000)
LATENCY_BUCKETS = (*(f"le_{b}ms" for b in _LATENCY_BOUNDS_MS), "le_inf")


def latency_bucket(seconds: float) -> str:
    """The histogram bucket of a latency."""
    ms = seconds * 1e3
    for bound, bucket in zip(_LATENCY_BOUNDS_MS, LATENCY_BUCKETS):
        if ms <= bound:
            return bucket
    return LATENCY_BUCKETS[-1]
