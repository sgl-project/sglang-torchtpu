"""Sizing and admission control for raiden's host staging pool.

A raiden engine reserves ``num_slots * max_blocks`` pages of pinned host memory
at startup and seats each in-flight transfer in as many of those pages as the
transfer needs (in a whole slot when fixed slots are configured). Deriving the
slot count from a memory budget keeps a large context length from turning into
a host allocation that fails at startup; admission keeps a consumer from
issuing pulls the pool cannot seat.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


class StagingAdmission:
    """Admission control over raiden's host staging, in pages.

    Raiden seats each in-flight read in host pages of the pool it allocated at
    startup and rejects a read it cannot seat, so a consumer must not issue
    reads that together need more pages than the pool holds. Reads that are
    not admitted stay pending and are retried. A hybrid model's sliding-window
    pages and GDN state rows are seated by their own engines with their own
    pools, so a read that carries them is charged against each of those pools.
    A pool staged one page per slot (a last-page pool) bounds the reads that
    touch it to that many at once, whatever their other pages.
    Keys are whatever identifies one read -- a room, or a room's chunk.

    Reads are admitted in the order they ask: a read that did not fit holds
    the head of the line until it is admitted or forgotten, so a stream of
    smaller reads cannot keep a larger one waiting indefinitely.
    """

    def __init__(
        self,
        capacity: int,
        swa_capacity: Optional[int] = None,
        state_capacity: Optional[int] = None,
        draft_capacity: Optional[int] = None,
        last_page_capacity: Optional[int] = None,
    ):
        self.capacity = max(1, int(capacity))
        self.swa_capacity = None if swa_capacity is None else max(1, int(swa_capacity))
        self.state_capacity = (
            None if state_capacity is None else max(1, int(state_capacity))
        )
        self.draft_capacity = (
            None if draft_capacity is None else max(1, int(draft_capacity))
        )
        self.last_page_capacity = (
            None if last_page_capacity is None else max(1, int(last_page_capacity))
        )
        # pages, swa_pages, state_pages, draft_pages and last_pages per read.
        self._in_flight: Dict[Any, Tuple[int, int, int, int, int]] = {}
        self._waiting: Optional[Any] = None

    def __len__(self) -> int:
        return len(self._in_flight)

    def __contains__(self, key: Any) -> bool:
        return key in self._in_flight

    @property
    def waiting(self) -> Optional[Any]:
        """The read holding the head of the line, if any."""
        return self._waiting

    def _sum(self, index: int) -> int:
        return sum(charge[index] for charge in self._in_flight.values())

    def pages(self) -> int:
        return self._sum(0)

    def swa_pages(self) -> int:
        return self._sum(1)

    def state_pages(self) -> int:
        return self._sum(2)

    def draft_pages(self) -> int:
        return self._sum(3)

    def last_pages(self) -> int:
        return self._sum(4)

    def admit(
        self,
        key: Any,
        pages: int,
        swa_pages: int = 0,
        state_pages: int = 0,
        draft_pages: int = 0,
        last_pages: int = 0,
    ) -> bool:
        """Reserves ``pages`` of the pool (``swa_pages`` of the sliding-window
        pool, ``state_pages`` of the GDN state pool, plus any draft pool, and
        ``last_pages`` of the last-page pools) for ``key``. False means try
        again later."""
        if key in self._in_flight:
            return True
        pages = int(pages)
        swa_pages = int(swa_pages)
        state_pages = int(state_pages)
        draft_pages = int(draft_pages)
        last_pages = int(last_pages)
        if (
            pages > self.capacity
            or _exceeds(swa_pages, self.swa_capacity)
            or _exceeds(state_pages, self.state_capacity)
            or _exceeds(draft_pages, self.draft_capacity)
            or _exceeds(last_pages, self.last_page_capacity)
        ):
            raise ValueError(
                f"read {key!r} needs {pages} pages, {swa_pages} sliding-window "
                f"pages, {state_pages} state rows, {draft_pages} draft pages and "
                f"{last_pages} last pages, more than the pool holds "
                f"({self.capacity}, {self.swa_capacity}, {self.state_capacity}, "
                f"{self.draft_capacity} and {self.last_page_capacity})"
            )
        if self._waiting is not None and self._waiting != key:
            return False
        if (
            self.pages() + pages > self.capacity
            or (swa_pages > 0 and self.swa_pages() + swa_pages > self.swa_capacity)
            or (
                state_pages > 0
                and self.state_pages() + state_pages > self.state_capacity
            )
            or (
                draft_pages > 0
                and self.draft_pages() + draft_pages > self.draft_capacity
            )
            or (
                last_pages > 0
                and self.last_pages() + last_pages > self.last_page_capacity
            )
        ):
            self._waiting = key
            return False
        self._waiting = None
        self._in_flight[key] = (
            pages,
            swa_pages,
            state_pages,
            draft_pages,
            last_pages,
        )
        return True

    def release(self, key: Any) -> None:
        self._in_flight.pop(key, None)

    def forget(self, key: Any) -> None:
        """Gives up ``key``'s place in line: its read will not ask again."""
        if self._waiting == key:
            self._waiting = None

    def rooms(self) -> List[Any]:
        return list(self._in_flight)


def _exceeds(pages: int, capacity: Optional[int]) -> bool:
    return pages > 0 and (capacity is None or pages > capacity)


def slot_host_bytes(
    kv_caches: List[Any], max_blocks: int, layers: Optional[int] = None
) -> int:
    """Host staging bytes one transfer slot reserves.

    Raiden allocates ``max_blocks`` pages of host memory for each of ``layers``
    host buffers, every layer by default, so a slot costs the widest layer's
    page times the buffer count times the per-slot block budget.
    """
    page_bytes = 0
    for buf in kv_caches:
        layer_bytes = buf.element_size()
        for dim in buf.shape[1:]:
            layer_bytes *= int(dim)
        page_bytes = max(page_bytes, layer_bytes)
    return page_bytes * (len(kv_caches) if layers is None else layers) * max_blocks


# SWA and state slots per full-attention slot, for dynamic staging only (fixed
# slots use one). Shorter transfers share full-attention pages, but each fills
# a whole window. Picked by hand, not measured. Ideally about the typical
# prefill length over the sliding window, so SWA slots don't cap concurrent
# transfers.
WINDOW_SLOTS_PER_FULL_SLOT = 8


def split_staging_layers(layers: Sequence[int], total: int) -> List[int]:
    """Host layer buffers per engine, ``total`` split roughly by layer count. 0
    keeps every layer.

    For example, Muse Spark has 16 full-attention and 46 SWA layers, so
    ``split_staging_layers([16, 46], 8)`` returns ``[2, 6]``, and a total of 0
    returns ``[16, 46]``. One buffer runs each layer's copy and send back to
    back, two overlap them.
    """
    if total <= 0:
        return list(layers)
    return [min(n, max(1, round(total * n / sum(layers)))) for n in layers]


def ranks_per_node(
    attn_tp_size: int,
    attn_dp_size: int,
    system_dp_size: int,
    nnodes: int,
    attn_cp_size: int = 1,
    pp_size: int = 1,
) -> int:
    """Attention ranks resident on one host.

    A job's ranks -- every attention-TP rank of every context-parallel,
    attention-DP, and system-DP replica -- are spread evenly over its nodes,
    and each of them reserves its own host staging, so a per-node budget is
    shared by this many.
    """
    total = (
        max(1, attn_tp_size)
        * max(1, attn_dp_size)
        * max(1, system_dp_size)
        * max(1, attn_cp_size)
        * max(1, pp_size)
    )
    return max(1, total // max(1, nnodes))


def node_worker_rank(
    attn_tp_rank: int,
    attn_tp_size: int,
    attn_dp_rank: int,
    attn_dp_size: int,
    system_dp_rank: int,
    attn_cp_rank: int = 0,
    attn_cp_size: int = 1,
    pp_rank: int = 0,
    pp_size: int = 1,
) -> int:
    """Distinct rank of one worker among every worker on its node.

    Counts the attention-TP ranks of every context-parallel, attention-DP,
    and system-DP replica, so no two workers on a host share the ports,
    raiden engine id, or uuid namespace derived from it.
    """
    replica = system_dp_rank * max(1, attn_dp_size) + attn_dp_rank
    replica = replica * max(1, pp_size) + pp_rank
    replica = replica * max(1, attn_cp_size) + attn_cp_rank
    return replica * max(1, attn_tp_size) + attn_tp_rank


def slots_within_budget(budget_bytes: float, slot_bytes: int, ceiling: int) -> int:
    """Slots that fit ``budget_bytes``, at most ``ceiling`` and at least one.

    One slot that does not fit is still allocated, over the budget, so a
    max-length transfer can always run.
    """
    if slot_bytes > budget_bytes:
        logger.warning(
            "raiden host staging: one transfer slot needs %.2f GiB, over this "
            "engine's %.2f GiB share of SGLANG_RAIDEN_HOST_POOL_GB; allocating "
            "one slot anyway",
            slot_bytes / 1024**3,
            budget_bytes / 1024**3,
        )
    return max(1, min(ceiling, int(budget_bytes // max(1, slot_bytes))))
