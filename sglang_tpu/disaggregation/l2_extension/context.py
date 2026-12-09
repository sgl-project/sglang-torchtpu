"""What the prefill's spill engine and fill path share."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import msgspec

from sglang_tpu.disaggregation.l2_extension.host_tier import HostNode, HostTier
from sglang_tpu.disaggregation.l2_extension.remote_index import (
    RemoteIndex,
    chain_hashes,
    chain_root,
)

logger = logging.getLogger(__name__)

# Arbitrary: often enough to follow a run, rare enough to stay quiet.
LOG_INTERVAL_S = 30.0
# Arbitrary: about 64 MiB of memoized hashes at 16 pages a node.
_MAX_MEMO_NODES = 1 << 18


class NodeHashes:
    """Page hashes of radix nodes, memoized by node id. A node's pages and end
    never change: a split only moves the node's start, so a memo holds for the
    node's tail pages for as long as the node lives."""

    def __init__(self, *, tier: HostTier, page_size: int) -> None:
        self._tier = tier
        self._page_size = page_size
        # Node id -> (its end in path pages, the hashes of its pages).
        self._memo: Dict[int, Tuple[int, List[int]]] = {}

    def of(self, node: HostNode) -> Optional[Tuple[int, List[int]]]:
        """(path page index of the node's first page, its page hashes); None
        for a node on a path that does not hold whole pages."""
        page = self._page_size
        if node.num_tokens % page:
            return None
        pages = node.num_tokens // page
        memo = self._memo.get(node.node_id)
        if memo is not None and len(memo[1]) >= pages:
            return memo[0] - pages, memo[1][len(memo[1]) - pages :]
        return self._walk(self._tier.path(node.node_id))

    def memo_of(self, node_id: int, num_tokens: int) -> Optional[Tuple[int, List[int]]]:
        """``of`` from the memo alone, for a node that may have left the tree."""
        memo = self._memo.get(node_id)
        pages = num_tokens // self._page_size
        if memo is None or num_tokens % self._page_size or len(memo[1]) < pages:
            return None
        return memo[0] - pages, memo[1][len(memo[1]) - pages :]

    def _walk(self, path: List[HostNode]) -> Optional[Tuple[int, List[int]]]:
        page = self._page_size
        if not path or any(n.num_tokens % page for n in path):
            return None
        h = None
        end = 0
        result = None
        for n in path:
            pages = n.num_tokens // page
            end += pages
            memo = self._memo.get(n.node_id)
            if memo is not None and memo[0] == end and len(memo[1]) >= pages:
                hashes = memo[1][len(memo[1]) - pages :]
            else:
                key = self._tier.key(n.node_id)
                if h is None:
                    h = chain_root(key.extra_key, key.cache_salt)
                hashes, _ = chain_hashes(key.token_ids, page_size=page, start=h)
                self._remember(n.node_id, end, hashes)
            h = hashes[-1]
            result = (end - pages, hashes)
        return result

    def _remember(self, node_id: int, end: int, hashes: List[int]) -> None:
        self._memo[node_id] = (end, hashes)
        # Nodes deleted without a host eviction are never forgotten: drop the
        # oldest memo past the cap.
        if len(self._memo) > _MAX_MEMO_NODES:
            del self._memo[next(iter(self._memo))]

    def forget(self, node_id: int) -> None:
        self._memo.pop(node_id, None)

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
    tier: HostTier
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
