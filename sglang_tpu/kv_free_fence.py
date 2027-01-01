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

Recurrent-state slots are not held: a freed slot goes straight back to its
allocator. Instead the fence stamps each freed slot with the same tag a held
page would get (``attach_state_slots``), and a HiCache load into state slots
waits for the in-flight forwards only when one of its target slots was freed
under a forward that has not finished (``state_slot_load_needs_sync``).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import contextmanager
from typing import (
    TYPE_CHECKING,
    Callable,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Tuple,
)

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


class _AfterInFlight(msgspec.Struct, frozen=True):
    """A callback awaiting every forward formed up to ``seq``."""

    seq: int
    callback: Callable[[], None]


class _PendingWriteBackup:
    """A write-through HiCache backup retired from the tree's ack queue before
    its local D2H DMA finished (e.g., on PP1..PP7 behind PP0).

    Tracks the exact device and host page/slot sets this backup reads/writes so
    any conflicting free/alloc/load/overwrite synchronizes only this backup
    first, while non-conflicting operations never block.
    """

    __slots__ = (
        "event",
        "dev_kv_pages_by_alloc",
        "dev_mamba_slots",
        "host_pages_by_pool",
        "done",
    )

    def __init__(
        self,
        event: object,
        dev_kv_pages_by_alloc: Dict[int, frozenset[int]],
        dev_mamba_slots: frozenset[int],
        host_pages_by_pool: Dict[int, frozenset[int]],
    ) -> None:
        self.event = event
        self.dev_kv_pages_by_alloc = dev_kv_pages_by_alloc
        self.dev_mamba_slots = dev_mamba_slots
        self.host_pages_by_pool = host_pages_by_pool
        self.done = False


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
    dma_reads_deferred: int = 0
    dma_reads_immediate: int = 0
    state_slot_loads_synced: int = 0
    state_slot_loads_unsynced: int = 0
    deferred_write_acks_async: int = 0
    deferred_write_acks_hazard_synced: int = 0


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
        self._free_write_horizon: Optional[float] = None
        self._after: Deque[_AfterInFlight] = deque()
        self._allocators: List[TpuPagedTokenToKVPoolAllocator] = []
        # The state slot allocator whose frees are stamped, and the tag of
        # each slot freed while a forward was running (absent: freed idle or
        # past the write horizon). Without exactly one stamped allocator a
        # state-slot load always waits for the in-flight forwards.
        self._state_slots = None
        self._state_slots_stamped = False
        self._state_slot_free_tags: Dict[int, int] = {}
        # Write-through backups retired from ack_write_queue before their local
        # D2H DMA landed, indexed by the device/host pages/slots they touch.
        self._pending_writes: List[_PendingWriteBackup] = []
        self._dev_kv_read_owners: Dict[int, Dict[int, List[_PendingWriteBackup]]] = {}
        self._dev_mamba_read_owners: Dict[int, List[_PendingWriteBackup]] = {}
        self._host_write_owners: Dict[int, Dict[int, List[_PendingWriteBackup]]] = {}
        self._pruning_deferred_writes = False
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

    def attach_state_slots(self, slots) -> None:
        """Stamp the frees of the state slot allocator ``slots`` so state-slot
        loads wait only when a target slot may still be written. A second,
        different allocator would share the slot-id space, so it turns the
        stamps off and every state-slot load waits again."""
        if self._state_slots is slots:
            return
        slots.kv_free_fence = self
        self._state_slots_stamped = self._state_slots is None
        self._state_slots = slots
        self._state_slot_free_tags.clear()
        logger.info(
            "KV free fence: state slot frees %s; state-slot loads %s",
            "stamped" if self._state_slots_stamped else "unstamped (2 allocators)",
            "sync only on a slot an unfinished forward may write"
            if self._state_slots_stamped
            else "always sync",
        )

    @property
    def in_forward_write_target(self) -> bool:
        return self._forward_write_target

    def _free_tag(self) -> Tuple[Optional[int], str]:
        """Forward a value freed now must wait for (None: none), and why."""
        oldest_running = next(
            (t for seq, t, _ in self._in_flight if seq > self._device_done), None
        )
        if oldest_running is None:
            return None, "idle"
        if (
            self._free_write_horizon is not None
            and self._free_write_horizon < oldest_running
        ):
            return None, "past_write_horizon"
        return self._formed, "held"

    def hold_tag(self, *, num_pages: int) -> Optional[int]:
        """Forward ``num_pages`` pages freed now must wait for, or None to free
        them at once."""
        tag, why = self._free_tag()
        if why == "idle":
            self.stats.pages_freed_idle += num_pages
        elif why == "past_write_horizon":
            self.stats.pages_freed_past_write_horizon += num_pages
        else:
            self.stats.pages_held += num_pages
        return tag

    def on_state_slots_freed(self, slot_ids: torch.Tensor) -> None:
        """Stamp state slots just returned to their allocator with the forward
        that may still write them (``hold_tag`` semantics)."""
        tag, _ = self._free_tag()
        tags = self._state_slot_free_tags
        if tag is None:
            if not tags:
                return
            for slot in slot_ids.reshape(-1).tolist():
                tags.pop(slot, None)
            return
        for slot in slot_ids.reshape(-1).tolist():
            tags[slot] = tag

    def on_state_slots_cleared(self) -> None:
        self._state_slot_free_tags.clear()

    def _completed_through(self) -> int:
        """Latest seq such that every forward formed up to it has finished,
        polled without blocking or retiring anything. A formed batch not yet
        launched, or a result without a pollable ``copy_done``, counts as
        running."""
        for seq, _, result in self._in_flight:
            if seq <= self._device_done:
                continue
            copy_done = None if result is None else result.copy_done
            query = getattr(copy_done, "query", None)
            if query is None or not query():
                return seq - 1
        return self._formed

    def state_slot_load_needs_sync(
        self, slot_ids: Iterable[Optional[torch.Tensor]]
    ) -> bool:
        """Whether a DMA into the state slots ``slot_ids`` must first wait for
        the in-flight forwards: some slot was freed while a forward that has
        not finished was running, so that forward may still write it."""
        needs_sync = self._state_slot_load_needs_sync(slot_ids)
        if needs_sync:
            self.stats.state_slot_loads_synced += 1
        else:
            self.stats.state_slot_loads_unsynced += 1
        return needs_sync

    def _state_slot_load_needs_sync(
        self, slot_ids: Iterable[Optional[torch.Tensor]]
    ) -> bool:
        if not self._state_slots_stamped:
            return True
        tags = self._state_slot_free_tags
        slot_lists = []
        for ids in slot_ids:
            if ids is None:
                return True
            slot_lists.append(ids)
        if not tags:
            return False
        completed = self._completed_through()
        for ids in slot_lists:
            for slot in ids.reshape(-1).tolist():
                tag = tags.get(slot)
                if tag is None:
                    continue
                if tag > completed:
                    return True
                # Completion only advances, so this slot is safe for good.
                del tags[slot]
        return False

    def on_batch_formed(self) -> None:
        """Call once the next batch's requests are fixed, before any result is
        processed ahead of its launch: that processing can finish a request
        the batch still writes."""
        assert not self._in_flight or self._in_flight[-1][2] is not None
        self._formed += 1
        self._in_flight.append((self._formed, self._time_counter(), None))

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
        self._in_flight.popleft()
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
            seq, _, result = self._in_flight[0]
            if seq <= self._device_done:
                self._in_flight.popleft()
                retired = True
                continue
            copy_done = None if result is None else result.copy_done
            query = getattr(copy_done, "query", None)
            if query is None or not query():
                break
            self._in_flight.popleft()
            retired = True
        if retired:
            oldest = self._in_flight[0][0] if self._in_flight else self._formed + 1
            self._device_done = max(self._device_done, oldest - 1)
            self._release(self._device_done)
        if self._pending_writes:
            self.prune_deferred_writes()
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
        if self._in_flight and self._in_flight[-1][2] is None:
            launched -= 1
        if not self._sync_start_logged:
            self._sync_start_logged = True
            logger.info(
                "KV free fence: device sync over %d in-flight forwards",
                sum(
                    1
                    for seq, _, result in self._in_flight
                    if seq > self._device_done and result is not None
                ),
            )
        start = time.perf_counter()
        self._synchronize_device()
        elapsed = time.perf_counter() - start
        self.stats.device_syncs += 1
        self.stats.device_sync_s += elapsed
        self.stats.max_device_sync_s = max(self.stats.max_device_sync_s, elapsed)
        self._device_done = launched
        self._release(launched)

    def wait_until(self, seq: int) -> None:
        """Wait only for the writers preceding a deferred backup.

        A device-wide wait also blocks on newer microbatches. Keep that
        fallback when a target has no recorded completion event.
        """
        self.retire_completed()
        while self._in_flight and self._in_flight[0][0] <= seq:
            current, _, result = self._in_flight[0]
            if current <= self._device_done:
                self._in_flight.popleft()
                continue
            # Overlap allocates copy_done before processing the previous result,
            # but delayed sampling records it only afterward. Waiting on an
            # unrecorded event would release the writer's pages immediately.
            if (
                result is None
                or result.copy_done is None
                or getattr(result, "delay_sample_func", None) is not None
            ):
                self.wait_for_in_flight()
                return
            result.copy_done.synchronize()
            self._in_flight.popleft()
            self._device_done = max(self._device_done, current)
            self._release(self._device_done)

    def after_in_flight(self, callback: Callable[[], None]) -> None:
        """Run ``callback`` once every forward formed so far has finished: now
        if none is running, else when that forward's result is processed or a
        device sync covers it. Callbacks run in registration order."""
        self.retire_completed()
        if not self._after and all(
            seq <= self._device_done for seq, _, _ in self._in_flight
        ):
            callback()
            return
        self._after.append(_AfterInFlight(self._formed, callback))

    # ----- deferred write-through backup hazard tracking ----------------------

    @staticmethod
    def _index_add(
        owners_map: Dict[int, List[_PendingWriteBackup]],
        ids: frozenset[int],
        entry: _PendingWriteBackup,
    ) -> None:
        for idx in ids:
            bucket = owners_map.get(idx)
            if bucket is None:
                owners_map[idx] = [entry]
            else:
                bucket.append(entry)

    @staticmethod
    def _index_remove(
        owners_map: Dict[int, List[_PendingWriteBackup]],
        ids: frozenset[int],
        entry: _PendingWriteBackup,
    ) -> None:
        for idx in ids:
            bucket = owners_map.get(idx)
            if bucket is None:
                continue
            try:
                bucket.remove(entry)
            except ValueError:
                continue
            if not bucket:
                del owners_map[idx]

    def _unlink_deferred_write(self, entry: _PendingWriteBackup) -> None:
        if entry.done:
            return
        entry.done = True
        for alloc_id, page_ids in entry.dev_kv_pages_by_alloc.items():
            owners_map = self._dev_kv_read_owners.get(alloc_id)
            if owners_map is not None:
                self._index_remove(owners_map, page_ids, entry)
                if not owners_map:
                    del self._dev_kv_read_owners[alloc_id]
        if entry.dev_mamba_slots:
            self._index_remove(
                self._dev_mamba_read_owners, entry.dev_mamba_slots, entry
            )
        for pool_id, page_ids in entry.host_pages_by_pool.items():
            owners_map = self._host_write_owners.get(pool_id)
            if owners_map is not None:
                self._index_remove(owners_map, page_ids, entry)
                if not owners_map:
                    del self._host_write_owners[pool_id]

    def _sync_deferred_writes(
        self, entries: Iterable[_PendingWriteBackup], *, count_hazard: bool
    ) -> None:
        to_sync: List[_PendingWriteBackup] = []
        seen: set[int] = set()
        for entry in entries:
            if entry.done or id(entry) in seen:
                continue
            seen.add(id(entry))
            to_sync.append(entry)
        if not to_sync:
            return
        for entry in to_sync:
            self._unlink_deferred_write(entry)
        self._pending_writes = [e for e in self._pending_writes if not e.done]
        for entry in to_sync:
            if count_hazard:
                self.stats.deferred_write_acks_hazard_synced += 1
            entry.event.synchronize()

    def prune_deferred_writes(self) -> None:
        """Non-blockingly reap any retired write-through backups whose DMA has
        landed, surfacing DMA errors promptly."""
        if not self._pending_writes or self._pruning_deferred_writes:
            return
        self._pruning_deferred_writes = True
        try:
            still_pending: List[_PendingWriteBackup] = []
            for entry in self._pending_writes:
                if entry.done:
                    continue
                if entry.event.query():
                    self._unlink_deferred_write(entry)
                else:
                    still_pending.append(entry)
            self._pending_writes = still_pending
        finally:
            self._pruning_deferred_writes = False

    def register_deferred_write(
        self,
        event: object,
        *,
        dev_kv_pages_by_alloc: Dict[int, frozenset[int]],
        dev_mamba_slots: frozenset[int],
        host_pages_by_pool: Dict[int, frozenset[int]],
        max_pending: int = 64,
    ) -> None:
        """Track a write-through backup retired from ``ack_write_queue`` while
        its local D2H DMA is still in flight."""
        self.prune_deferred_writes()
        if event.query():
            return
        if len(self._pending_writes) >= max_pending:
            self._sync_deferred_writes((self._pending_writes[0],), count_hazard=True)
        entry = _PendingWriteBackup(
            event=event,
            dev_kv_pages_by_alloc=dev_kv_pages_by_alloc,
            dev_mamba_slots=dev_mamba_slots,
            host_pages_by_pool=host_pages_by_pool,
        )
        self._pending_writes.append(entry)
        for alloc_id, page_ids in dev_kv_pages_by_alloc.items():
            if not page_ids:
                continue
            owners_map = self._dev_kv_read_owners.setdefault(alloc_id, {})
            self._index_add(owners_map, page_ids, entry)
        if dev_mamba_slots:
            self._index_add(self._dev_mamba_read_owners, dev_mamba_slots, entry)
        for pool_id, page_ids in host_pages_by_pool.items():
            if not page_ids:
                continue
            owners_map = self._host_write_owners.setdefault(pool_id, {})
            self._index_add(owners_map, page_ids, entry)
        self.stats.deferred_write_acks_async += 1

    def on_device_pages_freed(self, allocator, page_ids: torch.Tensor) -> None:
        """Ensure no retired D2H backup still reads ``page_ids`` before they
        return to ``free_pages`` or ``held_pages`` (which forwards may borrow)."""
        if not self._dev_kv_read_owners:
            return
        self.prune_deferred_writes()
        owners_map = self._dev_kv_read_owners.get(id(allocator))
        if not owners_map:
            return
        conflicts: List[_PendingWriteBackup] = []
        for pid in page_ids.reshape(-1).tolist():
            owners = owners_map.get(pid)
            if owners:
                conflicts.extend(owners)
        if conflicts:
            self._sync_deferred_writes(conflicts, count_hazard=True)

    def on_state_slots_alloc(self, slot_ids: torch.Tensor) -> None:
        """Ensure no retired D2H backup still reads ``slot_ids`` before the
        allocator hands them out for reuse."""
        if not self._dev_mamba_read_owners:
            return
        self.prune_deferred_writes()
        owners_map = self._dev_mamba_read_owners
        if not owners_map:
            return
        conflicts: List[_PendingWriteBackup] = []
        for sid in slot_ids.reshape(-1).tolist():
            owners = owners_map.get(sid)
            if owners:
                conflicts.extend(owners)
        if conflicts:
            self._sync_deferred_writes(conflicts, count_hazard=True)

    def wait_pending_host_writes(
        self, host_pool_id: int, host_page_ids: Iterable[int]
    ) -> None:
        """Ensure no retired D2H backup is still writing ``host_page_ids``
        before an H2D load reads them or a new D2H backup overwrites them."""
        if not self._host_write_owners:
            return
        self.prune_deferred_writes()
        owners_map = self._host_write_owners.get(host_pool_id)
        if not owners_map:
            return
        conflicts: List[_PendingWriteBackup] = []
        for pid in host_page_ids:
            owners = owners_map.get(pid)
            if owners:
                conflicts.extend(owners)
        if conflicts:
            self._sync_deferred_writes(conflicts, count_hazard=True)

    def drain_deferred_writes(self) -> None:
        """Synchronize and clear every retired write-through backup."""
        if not self._pending_writes:
            return
        self.prune_deferred_writes()
        while self._pending_writes:
            self._sync_deferred_writes(list(self._pending_writes), count_hazard=False)

    def _release(self, completed: int) -> None:
        for allocator in self._allocators:
            allocator.release_held_pages(completed)
        while self._after and self._after[0].seq <= completed:
            self._after.popleft().callback()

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
            "longest %.1f ms; %d forwards in flight; DMA reads deferred %d, "
            "immediate %d; state-slot loads synced %d, unsynced %d; "
            "deferred write acks async %d, hazard synced %d, pending %d",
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
            len(self._in_flight),
            stats.dma_reads_deferred,
            stats.dma_reads_immediate,
            stats.state_slot_loads_synced,
            stats.state_slot_loads_unsynced,
            stats.deferred_write_acks_async,
            stats.deferred_write_acks_hazard_synced,
            len(self._pending_writes),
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


class _DeferredDmaEvent:
    """Completion of a DMA read whose issue waits on ``after_in_flight``.

    ``query`` reports not ready until the DMA is issued and done.
    ``synchronize`` (a blocking caller) waits for the forwards up to ``seq`` first.
    """

    _warned = False

    def __init__(self, fence: KVFreeFence, issue: Callable[[], object]) -> None:
        self._fence = fence
        self._issue_dma = issue
        self._seq = fence._formed
        self._event = None
        self.issued = False

    def issue(self) -> None:
        if not self.issued:
            self.issued = True
            self._event = self._issue_dma()

    def query(self) -> bool:
        if self._event is None:
            self._fence.retire_completed()
        return self._event is not None and self._event.query()

    def synchronize(self) -> None:
        if self._event is None:
            self._fence.wait_until(self._seq)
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
    event = _DeferredDmaEvent(fence, issue)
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
    _maybe_attach_state_slots(allocator, fence)
    return fence


def _maybe_attach_state_slots(
    allocator: BaseTokenToKVPoolAllocator, fence: KVFreeFence
) -> None:
    """Stamp the static state slot allocator's frees, when there is one; a
    unified pool's state band frees through its chain and stays unstamped."""
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator

    slots = getattr(allocator, "state_slots", None)
    if isinstance(slots, MambaSlotAllocator):
        fence.attach_state_slots(slots)
