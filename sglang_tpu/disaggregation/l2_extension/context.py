"""What the prefill's spill engine and fill path share."""

from __future__ import annotations

import collections
import contextlib
import logging
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import msgspec

from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep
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

    def __init__(
        self, *, tier: HostTier, page_size: int, times: Optional[CpuTimes] = None
    ) -> None:
        self._tier = tier
        self._page_size = page_size
        self._times = times if times is not None else CpuTimes()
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
        with self._times.measure("hash"):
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


class CpuTimes:
    """Scheduler-thread time the prefill's end of the extension takes, by
    part, logged as ``[l2-ext] cpu``: ``step`` is everything it adds to a
    bootstrap step, ``reduce`` the rank collectives in it (their wait
    included), ``scan`` the search for spill candidates, ``hash`` the page
    hashing in it. Totals are in ms since start; ``step_max_ms`` is the
    slowest step since the previous line."""

    def __init__(self) -> None:
        self._us: collections.Counter = collections.Counter()
        self._calls: collections.Counter = collections.Counter()
        self._step_max_us = 0

    @contextlib.contextmanager
    def measure(self, part: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(part, time.perf_counter() - start)

    def add(self, part: str, seconds: float) -> None:
        us = int(seconds * 1e6)
        self._us[part] += us
        self._calls[part] += 1
        if part == "step":
            self._step_max_us = max(self._step_max_us, us)

    def line(self) -> Dict[str, int]:
        """The log line's fields; restarts the window of ``step_max_ms``."""
        line: Dict[str, int] = {}
        for part, count in (
            ("step", "steps"),
            ("reduce", "reduces"),
            ("scan", "scans"),
            ("hash", "hashes"),
        ):
            line[count] = self._calls[part]
            line[f"{part}_ms"] = self._us[part] // 1000
        line["step_max_ms"] = self._step_max_us // 1000
        self._step_max_us = 0
        return line


class TimedLockstep(RankLockstep):
    """A RankLockstep whose collectives count toward ``CpuTimes`` reduce."""

    def __init__(self, lockstep: RankLockstep, times: CpuTimes) -> None:
        super().__init__(lockstep._group)
        self._times = times

    def reduce(self, rows: List[List[int]], op: Any) -> List[List[int]]:
        with self._times.measure("reduce"):
            return super().reduce(rows, op)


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
    times: CpuTimes
    # Hybrid sliding-window models: the host pool of windows and the window in
    # pages, rounded up. None and 0 on other models.
    swa_host_pool: Any = None
    window_pages: int = 0


def log_stats(
    stats: Dict[str, int], what: str, last: List[float], *, keep_zeros: bool = False
) -> None:
    now = time.monotonic()
    if now - last[0] < LOG_INTERVAL_S:
        return
    last[0] = now
    logger.info(
        "[l2-ext] %s %s",
        what,
        " ".join(f"{k}={v}" for k, v in stats.items() if v or keep_zeros),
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
