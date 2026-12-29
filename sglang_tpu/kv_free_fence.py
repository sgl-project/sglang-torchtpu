"""Hold freed KV pages back from DMAs until in-flight forwards finish.

Under overlap scheduling, the scheduler processes result N-1 while forward N
still runs. A request that finished at N-1 is still in forward N's batch, so
its last pages are freed while forward N is still writing them. DMAs such as
HiCache engine H2D loads and KV arriving on a PD decode server are not ordered
against device compute, so a DMA into one of those pages can land before
forward N's write and be overwritten.

``KVFreeFence`` holds every page freed while a queued forward result is
unprocessed, tagged with the latest formed forward, and releases it once that
result is processed. Which pages a forward writes is never modeled: eviction
frees are held too, since a finished request's tree insert can cover the slot
the in-flight forward writes, unless every evicted node was last inserted or
unlocked before the oldest running forward's batch formed. Allocations inside
``forward_write_target()`` may take held pages, because device compute runs in
launch order and the later forward's write lands last. Every other allocation
uses free pages first and, when short, waits for the in-flight forwards before
taking held ones, so a missed scope costs a device sync, not corrupted KV.

DMA reads have the mirror hazard: a device-to-host backup issued while a forward
is in flight can copy a slot that forward has not written yet, such as the last
slot of a request that finished at N-1 and was inserted into the tree.
``after_in_flight`` runs a DMA read once the forwards formed so far are done.

Pipeline parallelism has both hazards without overlap: a stage checkpoints a
request's running chunk into the tree before any result is processed, so the
chunk's backup can read unwritten slots, and the checkpoint frees slots the
chunk still uses (out-of-window SWA, pages deduplicated against the tree). Its
loops retire forwards by polling their launch events (``retire_completed``).
Those frees never reach a pending PD send: a non-last send lists only pages
below ``cache_protected_len``, after the checkpoint, and the SWA it sends is
the final window, above every slot a checkpoint frees.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, Callable, Deque, Iterator, List, Optional, Tuple

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )

logger = logging.getLogger(__name__)

# Arbitrary; one stats line a minute while forwards run.
_STATS_LOG_INTERVAL_S = 60.0
# Default depth (in batches) of the deterministic logical in-flight window used
# to bound potentially held pages across TP and PP ranks without consulting
# local wall-clock ``copy_done.query()`` state: 1 running + 1 formed forward.
_DEFAULT_LOGICAL_FLIGHT_WINDOW = 2


class _AfterInFlight(msgspec.Struct, frozen=True):
    """A callback awaiting every forward formed up to ``seq``."""

    seq: int
    callback: Callable[[], None]


class KVFreeFenceStats(msgspec.Struct):
    """Counts since the last stats line; page counts are summed over page pools.
    Device syncs per non-forward pool allocation rise if eviction frees stop
    skipping the hold."""

    pages_held: int = 0
    pages_freed_idle: int = 0
    pages_freed_past_write_horizon: int = 0
    pages_borrowed: int = 0
    non_forward_allocs: int = 0
    device_syncs: int = 0
    device_sync_s: float = 0.0
    max_device_sync_s: float = 0.0
    event_syncs: int = 0
    event_sync_s: float = 0.0
    max_event_sync_s: float = 0.0
    dma_reads_deferred: int = 0
    dma_reads_immediate: int = 0


class KVFreeFence:
    """Tracks formed, unprocessed forwards for the TPU paged allocators."""

    def __init__(self, synchronize_device: Callable[[], None]) -> None:
        # Imported here: the unified cache components import the SWA allocator,
        # which imports this module on TPU.
        from sglang.srt.mem_cache.unified_cache.components.base import (
            get_and_increase_time_counter,
        )

        self._time_counter = get_and_increase_time_counter
        self._synchronize_device = synchronize_device
        self._formed = 0
        # (seq, formation time on the radix tree's counter, result) of formed
        # forwards whose results are unprocessed; result is None until launch.
        self._in_flight: Deque[Tuple[int, float, object]] = deque()
        # Latest seq a device sync has covered.
        self._device_done = 0
        self._forward_write_target = False
        self._pending_batch_launched = False
        self._free_write_horizon: Optional[float] = None
        self._after: Deque[_AfterInFlight] = deque()
        # When True, callbacks whose in-flight forwards have completed wait in
        # ``_ready_after`` until ``flush_ready_after()`` runs (after H2D loads
        # enter the DMA FIFO so write-through D2H does not head-of-line block
        # latency-critical H2D).
        self._defer_after_callbacks = False
        self._ready_after: Deque[Callable[[], None]] = deque()
        # Under PP, stage 0 completes forward ``s`` ``pp_size - 1`` wave steps
        # before the last stage. Holding stage 0's write-through ``query()``
        # until ``completed_seq >= target_seq + _pp_write_ack_lead`` (while
        # newer forwards are still running) prevents stage 0 from broadcasting
        # write acks before downstream stages have executed forward ``s``.
        self._pp_write_ack_lead = 0
        # Deterministic logical in-flight tracking for pre-eviction sizing:
        # updated strictly on lockstep batch formation, forward completion, and
        # page release — never on wall-clock ``copy_done.query()`` or local
        # ``wait_for_in_flight()`` — so every TP and PP rank computes the exact
        # same bound.
        self._logical_flight_window = _DEFAULT_LOGICAL_FLIGHT_WINDOW
        self._logical_formations: Deque[Tuple[int, float]] = deque()
        self._logical_frees: dict[int, Deque[Tuple[int, int]]] = {}
        self._logical_free_pages: dict[int, int] = {}
        self._allocators: List[TpuPagedTokenToKVPoolAllocator] = []
        self.stats = KVFreeFenceStats()
        # Whether this stats window logged a sync before it started. A scheduler
        # hung in a sync stops printing the stats line, which retire_completed
        # otherwise prints every window.
        self._sync_start_logged = False
        self._stats_since = time.monotonic()

    def attach(self, allocator: TpuPagedTokenToKVPoolAllocator) -> None:
        allocator.kv_free_fence = self
        if allocator not in self._allocators:
            self._allocators.append(allocator)

    @property
    def in_forward_write_target(self) -> bool:
        return self._forward_write_target

    def hold_tag(self, *, num_pages: int) -> Optional[int]:
        """Forward ``num_pages`` pages freed now must wait for, or None to free
        them at once."""
        oldest_running = next(
            (t for seq, t, _ in self._in_flight if seq > self._device_done), None
        )
        if oldest_running is None:
            self.stats.pages_freed_idle += num_pages
            return None
        if (
            self._free_write_horizon is not None
            and self._free_write_horizon < oldest_running
        ):
            self.stats.pages_freed_past_write_horizon += num_pages
            return None
        self.stats.pages_held += num_pages
        return self._formed

    def set_logical_flight_window(self, window: int) -> None:
        """Set the deterministic logical flight window (in batches)."""
        self._logical_flight_window = max(1, int(window))
        self._trim_logical_window()

    def _trim_logical_window(self) -> None:
        while len(self._logical_formations) > self._logical_flight_window:
            self._logical_formations.popleft()
        oldest_seq = (
            self._logical_formations[0][0]
            if self._logical_formations
            else self._formed + 1
        )
        for held_id, entries in self._logical_frees.items():
            dropped = 0
            while entries and entries[0][0] < oldest_seq:
                _, n = entries.popleft()
                dropped += n
            if dropped:
                self._logical_free_pages[held_id] = max(
                    0, self._logical_free_pages.get(held_id, 0) - dropped
                )

    def record_logical_free(
        self, allocator: TpuPagedTokenToKVPoolAllocator, *, num_pages: int
    ) -> None:
        """Record ``num_pages`` physical pages freed while a logical batch is in
        flight, unless their write horizon precedes the logical window."""
        if num_pages <= 0 or not self._logical_formations:
            return
        oldest_logical_formed_at = self._logical_formations[0][1]
        if (
            self._free_write_horizon is not None
            and self._free_write_horizon < oldest_logical_formed_at
        ):
            return
        held_id = id(allocator.held_pages)
        self._logical_frees.setdefault(held_id, deque()).append(
            (self._formed, num_pages)
        )
        self._logical_free_pages[held_id] = (
            self._logical_free_pages.get(held_id, 0) + num_pages
        )

    def clear_logical_frees(self, allocator: TpuPagedTokenToKVPoolAllocator) -> None:
        """Clear logical-free accounting for ``allocator``'s held-page queue."""
        held_id = id(allocator.held_pages)
        self._logical_frees.pop(held_id, None)
        self._logical_free_pages.pop(held_id, None)

    def potential_held_physical_pages(
        self, allocator: TpuPagedTokenToKVPoolAllocator
    ) -> int:
        """Deterministic upper bound on physical pages held by ``allocator``."""
        return self._logical_free_pages.get(id(allocator.held_pages), 0)

    def potential_held_pages(self, allocator: TpuPagedTokenToKVPoolAllocator) -> int:
        """Deterministic upper bound on logical pages held by ``allocator``.

        Depends only on lockstep batch formation/completion and release counts,
        never on local ``copy_done.query()`` or device sync timing.
        """
        phys = self.potential_held_physical_pages(allocator)
        if phys <= 0:
            return 0
        pages_per_id = getattr(allocator, "_pages_per_id", 1)
        logical = (phys + pages_per_id - 1) // pages_per_id
        return min(logical, allocator.available_size() // allocator.page_size)

    def set_pp_write_ack_lead(self, lead: int) -> None:
        """Set wave-step lead (in forwards) before stage 0 reports a deferred
        write-through backup ready while newer forwards remain in flight."""
        self._pp_write_ack_lead = max(0, int(lead))

    @property
    def pp_write_ack_lead(self) -> int:
        return self._pp_write_ack_lead

    @property
    def completed_seq(self) -> int:
        """Highest forward sequence known to have completed on this rank."""
        retired = self._in_flight[0][0] - 1 if self._in_flight else self._formed
        return max(self._device_done, retired)

    def has_running_forwards(self) -> bool:
        """Whether any launched forward is still uncompleted on this rank."""
        return any(
            seq > self._device_done
            and (result is not None or self._pending_batch_launched)
            for seq, _, result in self._in_flight
        )

    def set_defer_after_callbacks(self, defer: bool) -> None:
        """Hold completed ``after_in_flight`` callbacks until flushed."""
        self._defer_after_callbacks = defer
        if not defer:
            self.flush_ready_after()

    def flush_ready_after(self) -> None:
        """Run every ``after_in_flight`` callback whose forwards have completed."""
        while self._ready_after:
            self._ready_after.popleft()()

    def on_batch_formed(self) -> None:
        """Call once the next batch's requests are fixed, before any result is
        processed ahead of its launch: that processing can finish a request
        the batch still writes."""
        assert not self._in_flight or self._in_flight[-1][2] is not None
        self._formed += 1
        formed_at = self._time_counter()
        self._in_flight.append((self._formed, formed_at, None))
        self._logical_formations.append((self._formed, formed_at))
        self._trim_logical_window()

    def on_forward_launched(self, result) -> None:
        """Call when the formed batch's result is queued for deferred
        processing (overlap)."""
        seq, formed_at, pending = self._in_flight.pop()
        assert pending is None
        self._in_flight.append((seq, formed_at, result))

    def on_forward_done(self, result) -> None:
        """Call after ``result`` is processed; its ``copy_done`` must cover every
        KV write of its forward. Results processed without being queued are a
        no-op."""
        if not self._in_flight or self._in_flight[0][2] is not result:
            # Queued results are processed in order; a skipped one would hold
            # its pages forever.
            assert all(queued is not result for _, _, queued in self._in_flight)
            return
        done_seq, _, _ = self._in_flight.popleft()
        while self._logical_formations and self._logical_formations[0][0] <= done_seq:
            self._logical_formations.popleft()
        self._trim_logical_window()
        if result.copy_done is not None:
            result.copy_done.synchronize()
        # Pages tagged with a forward still in flight stay held.
        oldest = self._in_flight[0][0] if self._in_flight else self._formed + 1
        self._release(oldest - 1)
        self._maybe_log_stats()

    def retire_completed(self) -> None:
        """Retire the oldest launched forwards whose ``copy_done`` has
        completed, without blocking. For loops that launch further forwards
        before processing any result."""
        retired = False
        while self._in_flight:
            _, _, result = self._in_flight[0]
            copy_done = None if result is None else getattr(result, "copy_done", None)
            query = None if copy_done is None else getattr(copy_done, "query", None)
            if query is None or not query():
                break
            self._in_flight.popleft()
            retired = True
        if retired:
            oldest = self._in_flight[0][0] if self._in_flight else self._formed + 1
            self._release(oldest - 1)
        self._maybe_log_stats()

    def wait_for_in_flight(self) -> None:
        """Block until every in-flight forward finishes, then release the
        pages freed during them."""
        # A device sync covers every queued KV write, including ones issued
        # after a result's copy_done.
        # Under PP this cannot deadlock only because a stage sends everything
        # iteration k owes the other stages before anything in iteration k+1 that
        # can get here (a load short of free pages, a state-slot load, a blocking
        # wait on a deferred backup): the forwards it waits for then need only
        # launches the later stages make from those messages (the ICI wave's
        # permute #k needs every stage's k-th launch). Keep those sends ahead.
        launched = self._formed
        if (
            self._in_flight
            and self._in_flight[-1][2] is None
            and not self._pending_batch_launched
        ):
            launched -= 1
        if not self._sync_start_logged:
            self._sync_start_logged = True
            logger.info(
                "KV free fence: device sync over %d in-flight forwards",
                sum(
                    1
                    for seq, _, result in self._in_flight
                    if seq > self._device_done
                    and (result is not None or self._pending_batch_launched)
                ),
            )
        start = time.perf_counter()
        self._synchronize_device()
        elapsed = time.perf_counter() - start
        self.stats.device_syncs += 1
        self.stats.device_sync_s += elapsed
        self.stats.max_device_sync_s = max(self.stats.max_device_sync_s, elapsed)
        self._device_done = max(self._device_done, launched)
        self._release(launched)

    def wait_for_seq(self, target_seq: int) -> None:
        """Wait only for launched forwards up to ``target_seq`` instead of
        draining newer forwards queued behind it.

        Args:
            target_seq: Forward sequence number (from ``_formed``) that must
                complete before releasing held pages and ``after_in_flight``
                callbacks tagged ``<= target_seq``.

        Uses per-forward ``copy_done.synchronize()`` whenever every pending
        launched forward ``<= target_seq`` exposes both ``query()`` and
        ``synchronize()`` (e.g. TPU PP launch events). Falls back to
        ``wait_for_in_flight()`` otherwise so non-PP overlap semantics stay
        unchanged.
        """
        self.retire_completed()
        if (
            target_seq <= self._device_done
            or not self._in_flight
            or self._in_flight[0][0] > target_seq
        ):
            self._release(target_seq)
            return

        pending = [
            (seq, result)
            for seq, _, result in self._in_flight
            if self._device_done < seq <= target_seq
        ]
        # When the caller runs right after run_batch() and before
        # on_forward_launched() (deferred decode prealloc), the newest entry in
        # _in_flight is already launched on device but lacks a copy_done handle;
        # fall back to a full device sync so pages tagged for it can release.
        if self._pending_batch_launched and any(res is None for _, res in pending):
            self.wait_for_in_flight()
            return
        launched = [(seq, result) for seq, result in pending if result is not None]
        if not launched:
            return

        def _supports_targeted_event(result) -> bool:
            copy_done = getattr(result, "copy_done", None)
            return (
                copy_done is not None
                and callable(getattr(copy_done, "query", None))
                and callable(getattr(copy_done, "synchronize", None))
            )

        if not all(_supports_targeted_event(res) for _, res in launched):
            self.wait_for_in_flight()
            return

        start = time.perf_counter()
        # Synchronize the newest target event first (on TPU, TpuEvent snapshots
        # all earlier pending futures), then verify any earlier target events.
        launched[-1][1].copy_done.synchronize()
        for _, res in launched[:-1]:
            if not res.copy_done.query():
                res.copy_done.synchronize()
        elapsed = time.perf_counter() - start
        self.stats.event_syncs += 1
        self.stats.event_sync_s += elapsed
        self.stats.max_event_sync_s = max(self.stats.max_event_sync_s, elapsed)
        completed = launched[-1][0]
        self._device_done = max(self._device_done, completed)
        self._release(completed)
        self.retire_completed()

    def after_in_flight(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once every forward formed so far has finished: now
        if none is running (or queued in ``_ready_after`` when deferral is
        active), else when that forward's result is processed or a device sync
        covers it. Callbacks run in registration order."""
        if not self._after and all(
            seq <= self._device_done for seq, _, _ in self._in_flight
        ):
            if self._defer_after_callbacks:
                self._ready_after.append(callback)
            else:
                callback()
            return
        self._after.append(_AfterInFlight(self._formed, callback))

    def _release(self, completed: int) -> None:
        for allocator in self._allocators:
            allocator.release_held_pages(completed)
        while self._after and self._after[0].seq <= completed:
            callback = self._after.popleft().callback
            if self._defer_after_callbacks:
                self._ready_after.append(callback)
            else:
                callback()

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        if now - self._stats_since < _STATS_LOG_INTERVAL_S:
            return
        self._sync_start_logged = False
        stats, self.stats = self.stats, KVFreeFenceStats()
        window_s, self._stats_since = now - self._stats_since, now
        held_queues = {
            id(allocator.held_pages): allocator.held_pages
            for allocator in self._allocators
        }.values()
        logger.info(
            "KV free fence over %.0fs: pages held %d, freed idle %d, freed past "
            "write horizon %d, borrowed %d, held now %d; non-forward pool "
            "allocations %d, device syncs %d (%.3f per allocation, %.1f ms), "
            "longest %.1f ms, event syncs %d (%.1f ms, longest %.1f ms); "
            "%d forwards in flight; DMA reads deferred %d, immediate %d",
            window_s,
            stats.pages_held,
            stats.pages_freed_idle,
            stats.pages_freed_past_write_horizon,
            stats.pages_borrowed,
            sum(held.num_pages for held in held_queues),
            stats.non_forward_allocs,
            stats.device_syncs,
            stats.device_syncs / max(stats.non_forward_allocs, 1),
            stats.device_sync_s * 1e3,
            stats.max_device_sync_s * 1e3,
            stats.event_syncs,
            stats.event_sync_s * 1e3,
            stats.max_event_sync_s * 1e3,
            len(self._in_flight),
            stats.dma_reads_deferred,
            stats.dma_reads_immediate,
        )

    @contextmanager
    def freeing_values_written_before(
        self, write_horizon: Optional[float]
    ) -> Iterator[None]:
        """Frees here are of values no forward formed after ``write_horizon``
        writes; they skip the hold if every running forward formed later."""
        prev, self._free_write_horizon = self._free_write_horizon, write_horizon
        try:
            yield
        finally:
            self._free_write_horizon = prev

    @contextmanager
    def forward_write_target(self) -> Iterator[None]:
        """Allocations here are written only by forwards, which run after the
        in-flight ones, so they may take pages those forwards still write."""
        prev, self._forward_write_target = self._forward_write_target, True
        try:
            yield
        finally:
            self._forward_write_target = prev

    @contextmanager
    def launched_pending_batch(self) -> Iterator[None]:
        """Mark the newest formed ``_in_flight`` entry (``result=None``) as
        already launched on device while work runs between ``run_batch()`` and
        ``on_forward_launched()`` (such as deferred decode preallocation)."""
        prev, self._pending_batch_launched = self._pending_batch_launched, True
        try:
            yield
        finally:
            self._pending_batch_launched = prev


class _DeferredDmaEvent:
    """Completion of a DMA read whose issue waits on ``after_in_flight``.

    ``query`` reports not ready until the DMA is issued and done.
    ``synchronize`` (a blocking caller) waits for the in-flight forwards first.
    """

    _warned = False

    def __init__(
        self,
        fence: KVFreeFence,
        issue: Callable[[], object],
        *,
        target_seq: Optional[int] = None,
    ) -> None:
        self._fence = fence
        self._issue_dma = issue
        self._target_seq = target_seq
        self._event = None
        self.issued = False

    def issue(self) -> None:
        if not self.issued:
            self.issued = True
            self._event = self._issue_dma()

    def query(self) -> bool:
        if self._event is None or not self._event.query():
            return False
        lead = self._fence.pp_write_ack_lead
        if (
            lead > 0
            and self._target_seq is not None
            and self._fence.has_running_forwards()
            and self._fence.completed_seq < self._target_seq + lead
        ):
            return False
        return True

    def synchronize(self) -> None:
        if self._event is None:
            self._fence.retire_completed()
            self._fence.flush_ready_after()
        if self._event is None:
            if self._target_seq is not None:
                self._fence.wait_for_seq(self._target_seq)
            else:
                self._fence.wait_for_in_flight()
            self._fence.flush_ready_after()
        if self._event is None:
            # Registered against a batch formed but not launched, which a
            # device sync cannot cover. Only a blocking write-back eviction
            # reaches this, and it takes the least recently used nodes, not
            # the tail just inserted; issue unfenced rather than stall. The other
            # blocking copy, a host-only state checkpoint, does read that tail,
            # so no loop may insert into the tree between forming and launching.
            if not _DeferredDmaEvent._warned:
                _DeferredDmaEvent._warned = True
                logger.warning(
                    "Blocking on a KV backup before the formed batch launches; "
                    "issuing it unfenced."
                )
            self.issue()
        self._event.synchronize()

    def record(self, *args, **kwargs) -> None:
        return None

    def wait(self, *args, **kwargs) -> None:
        return None


def fence_hicache_backups(controller, fence: KVFreeFence) -> None:
    """Defer the tree's HiCache engine backups behind in-flight forwards. Only
    the tree's controller backs up pages a running forward can still write;
    other controllers (e.g. the decode offload manager's) read finished KV and
    stay unfenced. ``controller`` is None when the tree has no HiCache
    controller (external linker)."""
    from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

    if controller is None:
        return
    assert isinstance(controller, TpuDMAHybridCacheController), type(
        controller
    ).__name__
    controller.kv_free_fence = fence


def deferred_dma_read(fence: Optional[KVFreeFence], issue: Callable[[], object]):
    """Issue a DMA that reads KV pages once no in-flight forward may still write
    them; returns its completion event. Without a fence, issues at once."""
    if fence is None:
        return issue()
    event = _DeferredDmaEvent(fence, issue, target_seq=fence._formed)
    fence.after_in_flight(event.issue)
    if event.issued:
        fence.stats.dma_reads_immediate += 1
    else:
        fence.stats.dma_reads_deferred += 1
    return event


class HeldPages:
    """FIFO of (forward tag, page ids) freed while that forward was in flight."""

    def __init__(self) -> None:
        self._entries: Deque[Tuple[int, torch.Tensor]] = deque()
        self.num_pages = 0

    def push(self, tag: int, page_ids: torch.Tensor) -> None:
        if page_ids.numel() == 0:
            return
        self._entries.append((tag, page_ids))
        self.num_pages += page_ids.numel()

    def pop_released(self, completed: int) -> List[torch.Tensor]:
        """Pages whose forward has completed; tags are non-decreasing."""
        released = []
        while self._entries and self._entries[0][0] <= completed:
            released.append(self._entries.popleft()[1])
        self.num_pages -= sum(ids.numel() for ids in released)
        return released

    def seq_for_pages(self, num_pages: int) -> Optional[int]:
        """Earliest forward tag whose release frees at least ``num_pages``."""
        if num_pages <= 0:
            return None
        accum = 0
        for tag, ids in self._entries:
            accum += ids.numel()
            if accum >= num_pages:
                return tag
        return None

    def borrow(self, num_pages: int) -> torch.Tensor:
        """Take ``num_pages`` held pages for a forward allocation."""
        assert 0 < num_pages <= self.num_pages
        taken = []
        remaining = num_pages
        while remaining > 0:
            tag, ids = self._entries.popleft()
            if ids.numel() > remaining:
                self._entries.appendleft((tag, ids[remaining:]))
                ids = ids[:remaining]
            taken.append(ids)
            remaining -= ids.numel()
        self.num_pages -= num_pages
        return torch.cat(taken)


def get_kv_free_fence(
    allocator: BaseTokenToKVPoolAllocator,
) -> Optional[KVFreeFence]:
    """Return the TPU ``KVFreeFence`` attached to ``allocator``, if any."""
    fence = allocator.kv_free_fence
    if fence is None:
        return None
    if not isinstance(fence, KVFreeFence):
        raise TypeError(
            f"Expected sglang_tpu.kv_free_fence.KVFreeFence, got {type(fence).__name__}"
        )
    return fence


def assert_not_forward_write_target(allocator: BaseTokenToKVPoolAllocator) -> None:
    """A DMA lands whenever it lands, so its target must never be a page an
    in-flight forward may still write: only forward allocations may borrow."""
    fence = get_kv_free_fence(allocator)
    assert fence is None or not fence.in_forward_write_target, (
        "A DMA target was allocated inside forward_write_target()"
    )


def _page_pools(
    allocator: BaseTokenToKVPoolAllocator,
) -> List[BaseTokenToKVPoolAllocator]:
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    if isinstance(allocator, SWATokenToKVPoolAllocator):
        pools = [allocator.full_attn_allocator, allocator.swa_attn_allocator]
        sidecar = getattr(allocator, "draft_swa_sidecar", None)
        if sidecar is not None and getattr(sidecar, "allocator", None) is not None:
            pools.append(sidecar.allocator)
        return pools
    return [allocator]


def kv_free_fence_unsupported_reason(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    spec_algorithm: SpeculativeAlgorithm | CustomSpecAlgo,
    copies_draft_tail: bool,
) -> Optional[str]:
    """Why a fence on ``allocator`` would miss KV writes, or None: it hooks only
    TPU paged pools, and needs every KV write to precede a copied result tensor."""
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )

    if not spec_algorithm.supports_kv_free_fence(copies_draft_tail=copies_draft_tail):
        # copy_done would complete before the KV writes that follow every copy.
        hint = (
            " unless SGLANG_TPU_ASYNC_COPY_WORKER is on"
            if spec_algorithm.supports_kv_free_fence(copies_draft_tail=True)
            else ""
        )
        return (
            f"{spec_algorithm.name} speculative decoding is not supported with "
            f"the KV free fence under overlap scheduling on TPU{hint}."
        )
    pools = _page_pools(allocator)
    if not all(isinstance(pool, TpuPagedTokenToKVPoolAllocator) for pool in pools):
        return (
            "The KV free fence needs TPU paged KV allocators; got "
            f"{[type(pool).__name__ for pool in pools]} under "
            f"{type(allocator).__name__}."
        )
    return None


def install_kv_free_fence(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    synchronize_device: Callable[[], None],
    spec_algorithm: SpeculativeAlgorithm | CustomSpecAlgo,
    copies_draft_tail: bool,
) -> KVFreeFence:
    """Attach a fence to ``allocator`` and its page pools. Raises if
    ``kv_free_fence_unsupported_reason`` gives a reason."""
    reason = kv_free_fence_unsupported_reason(
        allocator,
        spec_algorithm=spec_algorithm,
        copies_draft_tail=copies_draft_tail,
    )
    if reason is not None:
        raise ValueError(reason)
    fence = KVFreeFence(synchronize_device)
    allocator.kv_free_fence = fence
    for pool in _page_pools(allocator):
        fence.attach(pool)
    return fence
