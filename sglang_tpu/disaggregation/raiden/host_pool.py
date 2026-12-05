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
        quest_capacity: Optional[int] = None,
    ):
        self.capacity = max(1, int(capacity))
        self.swa_capacity = None if swa_capacity is None else max(1, int(swa_capacity))
        self.state_capacity = (
            None if state_capacity is None else max(1, int(state_capacity))
        )
        self.draft_capacity = (
            None if draft_capacity is None else max(1, int(draft_capacity))
        )
        self.quest_capacity = (
            None if quest_capacity is None else max(1, int(quest_capacity))
        )
        self._in_flight: Dict[Any, Tuple[int, int, int, int, int]] = {}
        self._waiting: Optional[Any] = None
        self._total_pages: int = 0
        self._total_swa_pages: int = 0
        self._total_state_pages: int = 0
        self._total_draft_pages: int = 0
        self._total_quest_pages: int = 0

    def __len__(self) -> int:
        return len(self._in_flight)

    def __contains__(self, key: Any) -> bool:
        return key in self._in_flight

    @property
    def waiting(self) -> Optional[Any]:
        """The read holding the head of the line, if any."""
        return self._waiting

    def pages(self) -> int:
        return self._total_pages

    def swa_pages(self) -> int:
        return self._total_swa_pages

    def state_pages(self) -> int:
        return self._total_state_pages

    def draft_pages(self) -> int:
        return self._total_draft_pages

    def quest_pages(self) -> int:
        return self._total_quest_pages

    def admit(
        self,
        key: Any,
        pages: int,
        swa_pages: int = 0,
        state_pages: int = 0,
        draft_pages: int = 0,
        quest_pages: int = 0,
    ) -> bool:
        """Reserves ``pages`` of the pool (``swa_pages`` of the sliding-window
        pool, ``state_pages`` of the GDN state pool, plus any draft/quest pool)
        for ``key``. False means try again later."""
        if key in self._in_flight:
            return True
        pages = int(pages)
        swa_pages = int(swa_pages)
        state_pages = int(state_pages)
        draft_pages = int(draft_pages)
        quest_pages = int(quest_pages)
        if (
            pages > self.capacity
            or _exceeds(swa_pages, self.swa_capacity)
            or _exceeds(state_pages, self.state_capacity)
            or _exceeds(draft_pages, self.draft_capacity)
            or _exceeds(quest_pages, self.quest_capacity)
        ):
            raise ValueError(
                f"read {key!r} needs {pages} pages, {swa_pages} sliding-window "
                f"pages, {state_pages} state rows, {draft_pages} draft pages and "
                f"{quest_pages} quest pages, more than the pool holds "
                f"({self.capacity}, {self.swa_capacity}, {self.state_capacity}, "
                f"{self.draft_capacity} and {self.quest_capacity})"
            )
        if self._waiting is not None and self._waiting != key:
            return False
        if (
            self._total_pages + pages > self.capacity
            or (swa_pages > 0 and self._total_swa_pages + swa_pages > self.swa_capacity)
            or (
                state_pages > 0
                and self._total_state_pages + state_pages > self.state_capacity
            )
            or (
                draft_pages > 0
                and self._total_draft_pages + draft_pages > self.draft_capacity
            )
            or (
                quest_pages > 0
                and self._total_quest_pages + quest_pages > self.quest_capacity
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
            quest_pages,
        )
        self._total_pages += pages
        self._total_swa_pages += swa_pages
        self._total_state_pages += state_pages
        self._total_draft_pages += draft_pages
        self._total_quest_pages += quest_pages
        return True

    def release(self, key: Any) -> None:
        removed = self._in_flight.pop(key, None)
        if removed is not None:
            pages, swa_pages, state_pages, draft_pages, quest_pages = removed
            self._total_pages -= pages
            self._total_swa_pages -= swa_pages
            self._total_state_pages -= state_pages
            self._total_draft_pages -= draft_pages
            self._total_quest_pages -= quest_pages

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


def _host_meminfo_gb() -> tuple[float, float]:
    """Return ``(mem_total_gb, mem_available_gb)`` from ``/proc/meminfo``."""
    try:
        total_kb = 0
        avail_kb = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb and avail_kb:
                    break
        kb_to_gb = 1024.0 / (1024**3)
        return total_kb * kb_to_gb, avail_kb * kb_to_gb
    except OSError:
        return 0.0, 0.0


def auto_rank_budget_bytes(
    *,
    base_budget_bytes: float,
    local_ranks: int,
    full_slot_bytes: int,
    other_slot_bytes_per_group: int,
    other_slots_per_full_slot: int,
    ceiling: int,
    env_is_set: bool,
    meminfo_gb: Optional[tuple[float, float]] = None,
) -> float:
    """Scale per-rank host staging budget upward on large-RAM hosts when unset.

    Keeps ``base_budget_bytes`` exact whenever ``SGLANG_RAIDEN_HOST_POOL_GB`` is
    explicitly configured or when host ``MemAvailable`` is under 256 GiB.
    """
    if env_is_set or full_slot_bytes <= 0:
        return base_budget_bytes
    combined_slot_bytes = (
        full_slot_bytes + other_slots_per_full_slot * other_slot_bytes_per_group
    )
    if combined_slot_bytes <= 0:
        return base_budget_bytes
    if int(base_budget_bytes // max(1, combined_slot_bytes)) >= ceiling:
        return base_budget_bytes

    mem_total_gb, mem_avail_gb = (
        _host_meminfo_gb() if meminfo_gb is None else meminfo_gb
    )
    if mem_avail_gb < 256.0:
        return base_budget_bytes

    gb = float(1024**3)
    reserve_gb = max(160.0, 0.25 * mem_total_gb)
    max_node_gb = min(256.0, max(64.0, (mem_avail_gb - reserve_gb) * 0.65))
    max_rank_bytes = (max_node_gb * gb) / max(1, local_ranks)
    if max_rank_bytes <= base_budget_bytes:
        return base_budget_bytes

    target_full_slots = min(ceiling, 16)
    target_other_slots = min(target_full_slots * other_slots_per_full_slot, ceiling)
    desired_bytes = (
        target_full_slots * full_slot_bytes
        + target_other_slots * other_slot_bytes_per_group
    )
    return max(base_budget_bytes, min(float(desired_bytes), max_rank_bytes))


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
