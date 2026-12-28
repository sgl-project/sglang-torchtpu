# SPDX-License-Identifier: Apache-2.0
"""Lossless compressed TPU<->host KV transfer engine over Raiden DMA staging.

``CompressedRaidenKVTransfer`` implements the ``TpuDMAKVTransfer`` protocol
using a small Raiden DMA-pinned staging ring (``staging_pages``, default 256)
paired with a chunked host-memory arena storing bit-exact lossless compressed
pages (5-bit ``(Sign, Exp)`` canonical Huffman + 3-bit packed mantissas via
``FP8LosslessCodec``).

Pipeline & concurrency invariants:
- ``backup(device_pages, host_pages)``: acquires staging slots, issues Raiden
  ``d2h(device_pages, staging_slots)``, and asynchronously compresses the
  staged pages across a CPU worker thread pool into the chunked arena before
  releasing the staging slots. The returned ``TransferEvent`` resolves as soon
  as the D2H DMA has landed (device pages can be freed immediately).
- ``load(host_pages, device_pages)``: snapshots any pending backup waiters
  synchronously, then asynchronously waits for those backups (BEFORE acquiring
  any staging slots — making staging-slot deadlocks impossible), acquires
  staging slots, parallel-decompresses directly into Raiden's zero-copy host
  staging pointers, issues Raiden ``h2d(staging_slots, device_pages)``, and
  releases the staging slots once the H2D DMA completes.
- ``free(host_pages)`` / ``clear()``: bumps per-page generation counters so any
  superseded in-flight backup discards cleanly, and recycles compressed chunks
  immediately once active readers finish (zero use-after-free).
"""

from __future__ import annotations

import array
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from sglang_tpu.envs import envs
from sglang_tpu.hicache_compress_codec import (
    DECODE_SCRATCH_PADDING_BYTES,
    DEFAULT_GROUP_BYTES,
    CodecScratch,
    FP8LosslessCodec,
)
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, TransferEvent

logger = logging.getLogger(__name__)

# Default fixed chunk size for the compressed host arena (16 KiB -> <0.8%
# average internal slack on 1 MiB Full pages and <0.25% on 3.5 MiB SWA pages,
# with zero glibc mmap/munmap churn and zero external fragmentation).
_DEFAULT_ARENA_CHUNK_BYTES = 16384
# Poll interval while waiting on asynchronous Raiden DMA futures (poll-only;
# never blocking PJRT Await).
_DMA_POLL_INTERVAL_S = 0.0002
# Periodic stats log cadence (seconds).
_STATS_LOG_INTERVAL_S = 30.0


class _StagingBackend(Protocol):
    """Minimal staging substrate used by ``CompressedRaidenKVTransfer``."""

    layer_num: int
    layer_block_bytes: tuple[int, ...]
    staging_pages: int

    def d2h(
        self, device_pages: list[int], staging_slots: list[int]
    ) -> TransferEvent: ...

    def h2d(
        self, staging_slots: list[int], device_pages: list[int]
    ) -> TransferEvent: ...

    def slot_layer_ptrs(self, staging_slot: int) -> tuple[int, ...] | None: ...

    def read_slot_bytes(self, staging_slot: int) -> list[bytes]: ...

    def write_slot_bytes(self, staging_slot: int, layers: Sequence[bytes]) -> None: ...

    def close(self) -> None: ...


class _RaidenStagingBackend:
    """Production staging backend wrapping a small-ring ``RaidenKVTransfer``.

    Uses zero-copy raw host pointers from ``KVCacheManager`` when available
    (``_impl.get_block_host_pointer`` or ``get_block_ref``), falling back to
    ``read_block_bytes`` / ``write_block_bytes`` if pointer inspection is not
    supported by the installed ``tpu_sync`` wheel.
    """

    def __init__(
        self,
        device_pool: Any,
        staging_pages: int,
        draft_pools: tuple = (),
    ) -> None:
        from sglang_tpu.raiden_transfer import RaidenKVTransfer

        if envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get():
            raise ValueError(
                "SGLANG_TPU_HICACHE_COMPRESS=1 is not supported with "
                "SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM=1 (RDMA host "
                "pulls address uncompressed Raiden host blocks directly)."
            )

        self.staging_pages = max(1, int(staging_pages))
        self._raiden = RaidenKVTransfer(
            device_pool, self.staging_pages, draft_pools=draft_pools
        )
        self.layer_num = self._raiden.layer_num
        self._mgr = self._raiden._mgr

        if self._mgr is None or self.layer_num == 0:
            self.layer_block_bytes: tuple[int, ...] = ()
            self._slot_ptrs: list[tuple[int, ...]] | None = None
            return

        impl = self._mgr._impl
        sizes: list[int] = []
        for l_idx in range(self.layer_num):
            if hasattr(impl, "layer_block_byte_size"):
                sizes.append(int(impl.layer_block_byte_size(l_idx)))
            else:
                t = self._raiden._device_tensors[l_idx][0]
                sizes.append(int(t.nbytes // t.shape[0]))
        self.layer_block_bytes = tuple(sizes)
        self._slot_ptrs = self._discover_slot_ptrs()

    def _discover_slot_ptrs(self) -> list[tuple[int, ...]] | None:
        """Pre-cache raw zero-copy host pointers for every ``(slot, layer)``."""
        if self._mgr is None:
            return None
        impl = self._mgr._impl
        if hasattr(impl, "get_block_host_pointer"):
            try:
                table: list[tuple[int, ...]] = []
                for slot in range(self.staging_pages):
                    ptrs = tuple(
                        int(impl.get_block_host_pointer(l_idx, 0, slot))
                        for l_idx in range(self.layer_num)
                    )
                    if any(p == 0 for p in ptrs):
                        return None
                    table.append(ptrs)
                return table
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "get_block_host_pointer probe failed (%s); trying get_block_ref",
                    exc,
                )

        if hasattr(self._mgr, "get_block_ref"):
            try:
                table = []
                for slot in range(self.staging_pages):
                    ptrs = tuple(
                        int(self._mgr.get_block_ref(l_idx, slot, 0)["ptr"])
                        for l_idx in range(self.layer_num)
                    )
                    if any(p == 0 for p in ptrs):
                        return None
                    table.append(ptrs)
                return table
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "get_block_ref probe failed (%s); falling back to read/write_block_bytes",
                    exc,
                )
        return None

    def d2h(self, device_pages: list[int], staging_slots: list[int]) -> TransferEvent:
        return self._raiden.backup(device_pages, staging_slots)

    def h2d(self, staging_slots: list[int], device_pages: list[int]) -> TransferEvent:
        return self._raiden.load(staging_slots, device_pages)

    def slot_layer_ptrs(self, staging_slot: int) -> tuple[int, ...] | None:
        if self._slot_ptrs is None:
            return None
        return self._slot_ptrs[staging_slot]

    def read_slot_bytes(self, staging_slot: int) -> list[bytes]:
        assert self._mgr is not None
        return [
            self._mgr.read_block_bytes(l_idx, staging_slot)
            for l_idx in range(self.layer_num)
        ]

    def write_slot_bytes(self, staging_slot: int, layers: Sequence[bytes]) -> None:
        assert self._mgr is not None
        for l_idx, payload in enumerate(layers):
            self._mgr.write_block_bytes(l_idx, staging_slot, payload)

    def close(self) -> None:
        self._slot_ptrs = None
        if self._raiden is not None:
            self._raiden._mgr = None
        self._mgr = None


@dataclass
class _ArenaEntry:
    """One stored compressed page in ``_ChunkedCompressedArena``."""

    chunk_ids: np.ndarray | None  # uint32[k] into primary arena, or None if spilled
    spill_buf: bytes | None  # fallback bytes when primary arena is full
    nbytes: int  # exact compressed payload length
    raw_bytes: int  # original uncompressed byte length
    is_raw: bool  # True when stored with PAGE_MODE_RAW
    readers: int = 0
    retired: bool = False


class _ChunkedCompressedArena:
    """Zero-fragmentation fixed-chunk host arena with bounded spill reserve.

    Allocates compressed payloads into fixed-size chunks (16 KiB by default)
    carved from one demand-paged contiguous buffer sized to
    ``arena_budget_bytes``. Chunk IDs are bump-allocated on demand and recycled
    through a LIFO ``array('I')`` free stack, avoiding ``malloc``/``mmap``
    churn while keeping startup cost O(1). If actual compression falls below
    ``1 / slot_ratio`` (or before calibration), overflow spills cleanly into
    tracked ``bytes`` buffers so no page is ever dropped or corrupted.
    """

    def __init__(
        self,
        num_host_pages: int,
        raw_page_bytes: int,
        arena_budget_bytes: int,
        codec: FP8LosslessCodec,
        *,
        chunk_bytes: int | None = None,
    ) -> None:
        self._num_host_pages = num_host_pages
        self._raw_page_bytes = raw_page_bytes
        self._codec = codec

        if chunk_bytes is None:
            if raw_page_bytes >= 65536:
                chunk_bytes = _DEFAULT_ARENA_CHUNK_BYTES
            else:
                chunk_bytes = max(
                    256, min(_DEFAULT_ARENA_CHUNK_BYTES, raw_page_bytes // 4 or 256)
                )
        self.chunk_bytes = int(chunk_bytes)

        budget = max(self.chunk_bytes, int(arena_budget_bytes))
        self.num_chunks = max(1, budget // self.chunk_bytes)
        self.arena_capacity_bytes = self.num_chunks * self.chunk_bytes
        # Linux demand-pages anonymous large allocations, so physical RSS only
        # faults in chunks as compressed pages are actually written.
        self._buf = np.empty(self.arena_capacity_bytes, dtype=np.uint8)

        self._lock = threading.Lock()
        self._next_fresh_chunk = 0
        self._freed_chunks = array.array("I")
        self._slots: list[_ArenaEntry | None] = [None] * num_host_pages

        # Live stats (updated under _lock).
        self.live_pages = 0
        self.live_raw_bytes = 0
        self.live_compressed_bytes = 0
        self.live_raw_fallback_pages = 0
        self.arena_used_chunks = 0
        self.spill_pages = 0
        self.spill_bytes = 0
        self._warned_spill = False

    def _alloc_chunks_locked(self, count: int) -> np.ndarray | None:
        avail_fresh = self.num_chunks - self._next_fresh_chunk
        avail_total = len(self._freed_chunks) + avail_fresh
        if count > avail_total:
            return None
        out = np.empty(count, dtype=np.uint32)
        idx = 0
        freed = self._freed_chunks
        while idx < count and freed:
            out[idx] = freed.pop()
            idx += 1
        if idx < count:
            need = count - idx
            start = self._next_fresh_chunk
            self._next_fresh_chunk = start + need
            out[idx:] = np.arange(start, start + need, dtype=np.uint32)
        self.arena_used_chunks += count
        return out

    def _recycle_chunks_locked(self, chunk_ids: np.ndarray) -> None:
        self._freed_chunks.extend(chunk_ids.tolist())
        self.arena_used_chunks -= int(chunk_ids.size)

    def _retire_entry_locked(self, entry: _ArenaEntry) -> None:
        self.live_pages -= 1
        self.live_raw_bytes -= entry.raw_bytes
        self.live_compressed_bytes -= entry.nbytes
        if entry.is_raw:
            self.live_raw_fallback_pages -= 1
        if entry.spill_buf is not None:
            self.spill_pages -= 1
            self.spill_bytes -= len(entry.spill_buf)
        if entry.readers == 0:
            if entry.chunk_ids is not None:
                self._recycle_chunks_locked(entry.chunk_ids)
                entry.chunk_ids = None
            entry.spill_buf = None
        else:
            entry.retired = True

    def prepare_entry(
        self, src_buf: np.ndarray, nbytes: int, *, raw_bytes: int, is_raw: bool
    ) -> _ArenaEntry:
        """Reserve storage and copy ``src_buf[:nbytes]`` outside any slot install.

        Allows compression + scatter to run completely in parallel across
        worker threads before the caller atomically validates generation and
        commits the entry.
        """
        need_chunks = (
            (nbytes + self.chunk_bytes - 1) // self.chunk_bytes if nbytes > 0 else 0
        )
        chunk_ids: np.ndarray | None = None
        if need_chunks > 0:
            with self._lock:
                chunk_ids = self._alloc_chunks_locked(need_chunks)
        if chunk_ids is not None:
            self._codec.arena_scatter(
                self._buf, self.chunk_bytes, chunk_ids, src_buf, nbytes
            )
            return _ArenaEntry(
                chunk_ids=chunk_ids,
                spill_buf=None,
                nbytes=nbytes,
                raw_bytes=raw_bytes,
                is_raw=is_raw,
            )
        # Spill fallback: primary chunk arena is full.
        spill = bytes(memoryview(src_buf)[:nbytes])
        return _ArenaEntry(
            chunk_ids=None,
            spill_buf=spill,
            nbytes=nbytes,
            raw_bytes=raw_bytes,
            is_raw=is_raw,
        )

    def discard_prepared(self, entry: _ArenaEntry) -> None:
        """Release a prepared (never-installed) entry whose backup was superseded."""
        if entry.chunk_ids is not None:
            with self._lock:
                self._recycle_chunks_locked(entry.chunk_ids)
            entry.chunk_ids = None
        entry.spill_buf = None

    def commit_prepared(self, page_id: int, entry: _ArenaEntry) -> None:
        """Atomically install ``entry`` into ``page_id``, retiring any prior occupant."""
        warn_spill = False
        with self._lock:
            old = self._slots[page_id]
            if old is not None:
                self._retire_entry_locked(old)
            self._slots[page_id] = entry
            self.live_pages += 1
            self.live_raw_bytes += entry.raw_bytes
            self.live_compressed_bytes += entry.nbytes
            if entry.is_raw:
                self.live_raw_fallback_pages += 1
            if entry.spill_buf is not None:
                self.spill_pages += 1
                self.spill_bytes += len(entry.spill_buf)
                if not self._warned_spill:
                    self._warned_spill = True
                    warn_spill = True
        if warn_spill:
            logger.warning(
                "TPU HiCache compressed arena (%.2f GiB) reached capacity; "
                "spilling overflow pages to dynamic host memory. Increase "
                "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO if spill persists.",
                self.arena_capacity_bytes / (1024**3),
            )

    def read_into(self, page_id: int, dst_buf: np.ndarray) -> int:
        """Gather compressed bytes of ``page_id`` into ``dst_buf`` with zeroed tail slack.

        Returns exact compressed byte count ``nbytes``.
        """
        with self._lock:
            entry = self._slots[page_id]
            if entry is None:
                raise KeyError(
                    f"Compressed host KV page {page_id} is not present in arena"
                )
            entry.readers += 1
            chunk_ids = entry.chunk_ids
            spill_buf = entry.spill_buf
            nbytes = entry.nbytes

        try:
            if chunk_ids is not None:
                self._codec.arena_gather(
                    self._buf, self.chunk_bytes, chunk_ids, dst_buf, nbytes
                )
            elif spill_buf is not None:
                dst_buf[:nbytes] = np.frombuffer(spill_buf, dtype=np.uint8)
            # Zero trailing slack past nbytes so unaligned 64-bit loads never
            # observe stale bytes from a previous decompression.
            pad_end = min(dst_buf.size, nbytes + DECODE_SCRATCH_PADDING_BYTES)
            if pad_end > nbytes:
                dst_buf[nbytes:pad_end] = 0
            return nbytes
        finally:
            with self._lock:
                entry.readers -= 1
                if entry.readers == 0 and entry.retired:
                    if entry.chunk_ids is not None:
                        self._recycle_chunks_locked(entry.chunk_ids)
                        entry.chunk_ids = None
                    entry.spill_buf = None

    def free_pages(self, page_ids: Sequence[int]) -> None:
        if not page_ids:
            return
        with self._lock:
            for pid in page_ids:
                if 0 <= pid < self._num_host_pages:
                    entry = self._slots[pid]
                    if entry is not None:
                        self._slots[pid] = None
                        self._retire_entry_locked(entry)

    def clear(self) -> None:
        with self._lock:
            for pid in range(self._num_host_pages):
                entry = self._slots[pid]
                if entry is not None:
                    self._slots[pid] = None
                    self._retire_entry_locked(entry)
            if self.arena_used_chunks == 0:
                self._next_fresh_chunk = 0
                self._freed_chunks = array.array("I")


class _CompressedBackupEvent:
    """Poll-only ``TransferEvent`` for a compressed D2H backup.

    Resolves as soon as every D2H DMA wave of the backup has landed on host
    staging memory so the scheduler can free device pages immediately while CPU
    compression completes in the background.
    """

    def __init__(
        self,
        *,
        fast_dma_event: TransferEvent | None = None,
        d2h_done_event: threading.Event | None = None,
        error_box: list[BaseException | None] | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._fast_dma_event = fast_dma_event
        self._d2h_done_event = d2h_done_event
        self._error_box = error_box
        self._timeout_s = timeout_s
        self._deadline = time.monotonic() + timeout_s

    def _raise_if_failed(self) -> None:
        if self._error_box is not None and self._error_box[0] is not None:
            raise self._error_box[0]

    def query(self) -> bool:
        self._raise_if_failed()
        if self._fast_dma_event is not None:
            return self._fast_dma_event.query()
        assert self._d2h_done_event is not None
        if not self._d2h_done_event.is_set():
            if time.monotonic() > self._deadline:
                raise TimeoutError(
                    f"Compressed Raiden D2H backup still pending after {self._timeout_s}s"
                )
            return False
        self._raise_if_failed()
        return True

    def synchronize(self) -> None:
        self._raise_if_failed()
        if self._fast_dma_event is not None:
            self._fast_dma_event.synchronize()
            self._raise_if_failed()
            return
        assert self._d2h_done_event is not None
        deadline = time.monotonic() + self._timeout_s
        while not self._d2h_done_event.is_set():
            self._raise_if_failed()
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"Compressed Raiden D2H backup did not complete within {self._timeout_s}s"
                )
            self._d2h_done_event.wait(timeout=min(0.01, rem))
        self._raise_if_failed()

    def record(self, *args, **kwargs) -> None:
        return None

    def wait(self, *args, **kwargs) -> None:
        return None


class _CompressedLoadEvent:
    """Poll-only ``TransferEvent`` for a compressed H2D reload.

    Resolves only after every page has been decompressed into staging memory
    and every Raiden H2D DMA wave has completed. Polling or synchronizing also
    triggers immediate reaping of finished H2D staging slots.
    """

    def __init__(
        self,
        reap_fn: Callable[[], None],
        timeout_s: float = 60.0,
    ) -> None:
        self._reap_fn = reap_fn
        self._timeout_s = timeout_s
        self._deadline = time.monotonic() + timeout_s
        self._lock = threading.Lock()
        self._waves_issued = threading.Event()
        self._dma_events: list[TransferEvent] = []
        self._error: BaseException | None = None
        self._completed = False

    def add_dma_event(self, event: TransferEvent) -> None:
        with self._lock:
            self._dma_events.append(event)

    def mark_waves_issued(self) -> None:
        self._waves_issued.set()

    def set_error(self, exc: BaseException) -> None:
        with self._lock:
            if self._error is None:
                self._error = exc
        self._waves_issued.set()

    def _raise_if_failed(self) -> None:
        err = self._error
        if err is not None:
            raise err

    def query(self) -> bool:
        if self._completed:
            return True
        self._raise_if_failed()
        if not self._waves_issued.is_set():
            if time.monotonic() > self._deadline:
                raise TimeoutError(
                    f"Compressed Raiden H2D load still pending after {self._timeout_s}s"
                )
            return False
        self._raise_if_failed()
        with self._lock:
            events = list(self._dma_events)
        for ev in events:
            if not ev.query():
                if time.monotonic() > self._deadline:
                    raise TimeoutError(
                        f"Compressed Raiden H2D load still pending after {self._timeout_s}s"
                    )
                return False
        self._completed = True
        self._reap_fn()
        return True

    def synchronize(self) -> None:
        if self._completed:
            return
        deadline = time.monotonic() + self._timeout_s
        while not self._waves_issued.is_set():
            self._raise_if_failed()
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"Compressed Raiden H2D load did not complete within {self._timeout_s}s"
                )
            self._waves_issued.wait(timeout=min(0.01, rem))
        self._raise_if_failed()
        with self._lock:
            events = list(self._dma_events)
        for ev in events:
            while not ev.query():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Compressed Raiden H2D load did not complete within {self._timeout_s}s"
                    )
                time.sleep(_DMA_POLL_INTERVAL_S)
        self._completed = True
        self._reap_fn()

    def record(self, *args, **kwargs) -> None:
        return None

    def wait(self, *args, **kwargs) -> None:
        return None


def _collect_futures(futs: Sequence[Future[Any]]) -> list[Any]:
    """Wait for every future in ``futs`` to finish before propagating any error.

    Draining all sibling workers prevents a failing task from unwinding into a
    caller's ``finally:`` block and releasing staging slots while sibling
    ``_codec_pool`` threads are still reading or writing those raw slot buffers.
    """
    results: list[Any] = []
    first_exc: BaseException | None = None
    for fut in futs:
        try:
            results.append(fut.result())
        except BaseException as exc:  # noqa: BLE001
            if first_exc is None:
                first_exc = exc
    if first_exc is not None:
        raise first_exc
    return results


def compressed_staging_pages(
    num_host_pages: int, *, requested_staging_pages: int | None = None
) -> int:
    """Compute effective Raiden DMA staging-ring depth (in pages).

    Args:
        num_host_pages: Logical host-page capacity of the pool.
        requested_staging_pages: Explicit staging-ring override, or ``None`` to
            read ``SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES`` and cap small
            pools at 1/4 of ``num_host_pages`` so physical staging never
            dominates the host RAM budget.
    """
    n_pages = max(1, int(num_host_pages))
    if requested_staging_pages is not None:
        return max(1, min(n_pages, max(1, int(requested_staging_pages))))
    req = max(1, int(envs.SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES.get()))
    cap = max(1, n_pages // 4)
    return max(1, min(n_pages, req, cap))


def _count_contiguous_dma_runs(
    staging_slots: Sequence[int], device_pages: Sequence[int]
) -> int:
    """Count contiguous ``(slot+1, dev+1)`` DMA runs after Raiden source-sort.

    Args:
        staging_slots: Staging slot IDs for one H2D wave (in pages).
        device_pages: Destination device page IDs aligned with ``staging_slots``.

    Returns:
        Number of contiguous runs Raiden's ``_sort_page_pairs`` exposes for bulk
        DMA coalescing (1 = fully contiguous; ``len(staging_slots)`` = fully
        scattered single-page copies).
    """
    n = len(staging_slots)
    if n <= 1:
        return n
    pairs = sorted(zip(staging_slots, device_pages, strict=True))
    runs = 1
    prev_s, prev_d = pairs[0]
    for s, d in pairs[1:]:
        if s != prev_s + 1 or d != prev_d + 1:
            runs += 1
        prev_s, prev_d = s, d
    return runs


class CompressedRaidenKVTransfer:
    """Lossless compressed ``TpuDMAKVTransfer`` engine backed by Raiden staging."""

    def __init__(
        self,
        device_pool: Any,
        num_host_pages: int,
        *,
        draft_pools: tuple = (),
        physical_budget_bytes: int | None = None,
        pool_label: str = "kv",
        staging_pages: int | None = None,
        num_threads: int | None = None,
        ordered_slots: bool | None = None,
        max_wave: int | None = None,
        group_bytes: int = DEFAULT_GROUP_BYTES,
        calibration_pages: int = 16,
        refresh_pages: int | None = 128,
        chunk_bytes: int | None = None,
        force_numpy_codec: bool = False,
        staging_backend: _StagingBackend | None = None,
    ) -> None:
        self.device_pool = device_pool
        self.num_host_pages = int(num_host_pages)
        self.pool_label = pool_label

        effective_staging = compressed_staging_pages(
            self.num_host_pages, requested_staging_pages=staging_pages
        )

        if staging_backend is not None:
            self._staging: _StagingBackend = staging_backend
        else:
            self._staging = _RaidenStagingBackend(
                device_pool, effective_staging, draft_pools=draft_pools
            )

        self.layer_num = self._staging.layer_num
        self.layer_block_bytes = self._staging.layer_block_bytes
        self.raw_page_bytes = sum(self.layer_block_bytes)
        self.staging_pages = self._staging.staging_pages
        self._is_noop = self.layer_num == 0 or self.raw_page_bytes == 0

        self._num_threads = max(
            1,
            int(
                num_threads
                if num_threads is not None
                else envs.SGLANG_TPU_HICACHE_COMPRESS_THREADS.get()
            ),
        )
        self._dma_timeout_s = float(envs.SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S.get())
        self._ordered_slots = bool(
            ordered_slots
            if ordered_slots is not None
            else envs.SGLANG_TPU_HICACHE_COMPRESS_ORDERED_SLOTS.get()
        )
        req_max_wave = int(
            max_wave
            if max_wave is not None
            else envs.SGLANG_TPU_HICACHE_COMPRESS_MAX_WAVE.get()
        )
        if req_max_wave > 0:
            self._max_wave = max(1, min(self.staging_pages, req_max_wave))
        else:
            self._max_wave = (
                max(1, self.staging_pages // 2) if self.staging_pages >= 2 else 1
            )

        if self._is_noop:
            self._codec = None
            self._arena = None
            self._closed = False
            logger.info(
                "Compressed Raiden KV transfer ready (no-op): pool=%s, 0 tensors, %d host pages",
                pool_label,
                self.num_host_pages,
            )
            return

        self._codec = FP8LosslessCodec(
            self.layer_block_bytes,
            group_bytes=group_bytes,
            calibration_pages=calibration_pages,
            refresh_pages=refresh_pages,
            force_numpy=force_numpy_codec,
        )

        # Compute physical arena budget after accounting for the DMA-pinned
        # staging ring so total physical host RAM stays within the pool budget.
        staging_bytes = self.staging_pages * self.raw_page_bytes
        slot_ratio = float(envs.SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO.get())
        if physical_budget_bytes is None:
            physical_budget_bytes = int(
                self.num_host_pages * self.raw_page_bytes * slot_ratio
            )
        arena_budget_bytes = max(
            self.raw_page_bytes, int(physical_budget_bytes) - staging_bytes
        )
        self._arena = _ChunkedCompressedArena(
            num_host_pages=self.num_host_pages,
            raw_page_bytes=self.raw_page_bytes,
            arena_budget_bytes=arena_budget_bytes,
            codec=self._codec,
            chunk_bytes=chunk_bytes,
        )

        # Concurrency primitives.
        self._dma_submit_lock = threading.Lock()
        self._slot_cond = threading.Condition()
        self._free_slots: deque[int] = deque(range(self.staging_pages))
        self._free_slots_sorted: list[int] = list(range(self.staging_pages))
        self._active_h2d_leases: list[tuple[TransferEvent, list[int], float]] = []
        self._closed = False

        # Per-page generation tracking & pending-backup synchronization.
        self._meta_lock = threading.Lock()
        self._page_gen: list[int] = [0] * self.num_host_pages
        # Maps host_page_id -> (gen, done_event, error_box).
        self._pending_backups: dict[
            int, tuple[int, threading.Event, list[BaseException | None]]
        ] = {}

        # Throughput, compression, and H2D wave telemetry (updated under _stats_lock).
        self._stats_lock = threading.Lock()
        self._enc_raw_bytes = 0
        self._enc_comp_bytes = 0
        self._enc_time_s = 0.0
        self._enc_pages = 0
        self._enc_raw_fallbacks = 0
        self._dec_raw_bytes = 0
        self._dec_time_s = 0.0
        self._dec_pages = 0
        self._load_ops = 0
        self._load_waves = 0
        self._load_pages = 0
        self._load_contiguous_runs = 0
        self._load_pending_backup_wait_s = 0.0
        self._load_slot_wait_s = 0.0
        self._load_decompress_s = 0.0
        self._load_dma_submit_s = 0.0
        self._load_dma_wait_s = 0.0
        self._load_wall_s = 0.0
        self._last_log_t = time.monotonic()

        # Worker pool & thread-local scratch buffers.
        self._tls = threading.local()
        self._codec_pool = ThreadPoolExecutor(
            max_workers=self._num_threads,
            thread_name_prefix=f"tpu-kv-codec-{pool_label}",
        )
        self._compress_queue: queue.Queue[tuple | None] = queue.Queue()
        self._backup_waves_queue: queue.Queue[tuple | None] = queue.Queue()
        self._load_queue: queue.Queue[tuple | None] = queue.Queue()

        # Dedicated thread for fast-path already-staged D2H waves: NEVER
        # acquires staging slots (only compresses and releases them), so a
        # multi-wave backup waiting on slots can never block slot release.
        self._compress_thread = threading.Thread(
            target=self._compress_loop,
            name=f"tpu-kv-compress-{pool_label}",
            daemon=True,
        )
        self._backup_waves_thread = threading.Thread(
            target=self._backup_waves_loop,
            name=f"tpu-kv-backup-{pool_label}",
            daemon=True,
        )
        self._load_thread = threading.Thread(
            target=self._load_loop,
            name=f"tpu-kv-load-{pool_label}",
            daemon=True,
        )
        self._reaper_thread = threading.Thread(
            target=self._reaper_loop,
            name=f"tpu-kv-reaper-{pool_label}",
            daemon=True,
        )
        self._compress_thread.start()
        self._backup_waves_thread.start()
        self._load_thread.start()
        self._reaper_thread.start()

        logger.info(
            "Compressed Raiden KV transfer ready: pool=%s, layers=%d, "
            "logical_pages=%d, raw_page=%.2f MiB, staging_pages=%d (%.2f MiB), "
            "max_wave=%d, ordered_slots=%s, arena_budget=%.2f GiB, threads=%d, "
            "codec=%s, zero_copy_ptr=%s",
            pool_label,
            self.layer_num,
            self.num_host_pages,
            self.raw_page_bytes / (1024**2),
            self.staging_pages,
            staging_bytes / (1024**2),
            self._max_wave,
            self._ordered_slots,
            self._arena.arena_capacity_bytes / (1024**3),
            self._num_threads,
            "native-c" if self._codec.using_native else "numpy-fallback",
            self._staging.slot_layer_ptrs(0) is not None,
        )

    # ------------------------------------------------------------------ #
    # Staging slot ring & H2D lease reaping
    # ------------------------------------------------------------------ #

    def _free_slot_count_locked(self) -> int:
        return (
            len(self._free_slots_sorted)
            if self._ordered_slots
            else len(self._free_slots)
        )

    def _return_slots_locked(self, slots: Sequence[int]) -> None:
        if self._ordered_slots:
            self._free_slots_sorted.extend(slots)
            self._free_slots_sorted.sort()
        else:
            self._free_slots.extend(slots)

    def _pop_slots_locked(self, count: int) -> list[int]:
        if not self._ordered_slots:
            return [self._free_slots.popleft() for _ in range(count)]
        free = self._free_slots_sorted
        if count <= 1:
            return [free.pop(0)] if count == 1 else []
        # Prefer the lowest contiguous run of length ``count`` so paired
        # device-sorted pages coalesce into a single Raiden bulk DMA.
        limit = len(free) - count + 1
        span = count - 1
        for i in range(limit):
            if free[i + span] - free[i] == span:
                chosen = free[i : i + count]
                del free[i : i + count]
                return chosen
        chosen = free[:count]
        del free[:count]
        return chosen

    def _reap_h2d_leases_locked(self) -> int:
        """Poll active H2D leases and return completed staging slots. Caller holds ``_slot_cond``."""
        if not self._active_h2d_leases:
            return 0
        reaped = 0
        dma_wait_s = 0.0
        now_t = time.perf_counter()
        still_active: list[tuple[TransferEvent, list[int], float]] = []
        for dma_ev, slots, submit_t in self._active_h2d_leases:
            try:
                done = dma_ev.query()
            except Exception:  # noqa: BLE001
                # Error is surfaced via the owning _CompressedLoadEvent; still
                # reclaim the staging slots so the ring cannot leak.
                done = True
            if done:
                self._return_slots_locked(slots)
                reaped += len(slots)
                dma_wait_s += max(0.0, now_t - submit_t)
            else:
                still_active.append((dma_ev, slots, submit_t))
        self._active_h2d_leases = still_active
        if reaped > 0:
            self._slot_cond.notify_all()
            with self._stats_lock:
                self._load_dma_wait_s += dma_wait_s
        return reaped

    def _reap_h2d_leases(self) -> None:
        with self._slot_cond:
            self._reap_h2d_leases_locked()

    def _try_acquire_slots(self, count: int) -> list[int] | None:
        """Non-blocking atomic acquisition of ``count`` staging slots."""
        with self._slot_cond:
            if self._free_slot_count_locked() < count:
                self._reap_h2d_leases_locked()
            if self._free_slot_count_locked() < count:
                return None
            return self._pop_slots_locked(count)

    def _acquire_slots_blocking(self, count: int) -> list[int]:
        """Atomically acquire ``count`` staging slots, reaping H2D leases while waiting."""
        assert 1 <= count <= self.staging_pages
        with self._slot_cond:
            while True:
                if self._closed:
                    raise RuntimeError("CompressedRaidenKVTransfer has been closed")
                if self._free_slot_count_locked() >= count:
                    return self._pop_slots_locked(count)
                if self._reap_h2d_leases_locked() > 0:
                    continue
                timeout = _DMA_POLL_INTERVAL_S if self._active_h2d_leases else 0.005
                self._slot_cond.wait(timeout=timeout)

    def _release_slots(self, slots: Sequence[int]) -> None:
        if not slots:
            return
        with self._slot_cond:
            self._return_slots_locked(slots)
            self._slot_cond.notify_all()

    def _register_h2d_lease(
        self, dma_ev: TransferEvent, slots: list[int], submit_t: float
    ) -> None:
        with self._slot_cond:
            self._active_h2d_leases.append((dma_ev, slots, submit_t))
            self._slot_cond.notify_all()

    def _reaper_loop(self) -> None:
        while True:
            with self._slot_cond:
                while not self._active_h2d_leases and not self._closed:
                    self._slot_cond.wait(timeout=0.05)
                if self._closed and not self._active_h2d_leases:
                    return
                self._reap_h2d_leases_locked()
                if self._active_h2d_leases:
                    self._slot_cond.wait(timeout=_DMA_POLL_INTERVAL_S)

    # ------------------------------------------------------------------ #
    # Thread-local scratch & single-page compress / decompress
    # ------------------------------------------------------------------ #

    def _get_scratch(self) -> CodecScratch:
        scratch = getattr(self._tls, "scratch", None)
        if scratch is None:
            assert self._codec is not None
            scratch = self._codec.make_scratch()
            self._tls.scratch = scratch
        return scratch

    def _submit_d2h(
        self, device_pages: list[int], staging_slots: list[int]
    ) -> TransferEvent:
        with self._dma_submit_lock:
            return self._staging.d2h(device_pages, staging_slots)

    def _submit_h2d(
        self, staging_slots: list[int], device_pages: list[int]
    ) -> TransferEvent:
        with self._dma_submit_lock:
            return self._staging.h2d(staging_slots, device_pages)

    def _poll_dma(self, dma_ev: TransferEvent) -> None:
        deadline = time.monotonic() + self._dma_timeout_s
        while not dma_ev.query():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Raiden staging DMA did not complete within {self._dma_timeout_s}s"
                )
            time.sleep(_DMA_POLL_INTERVAL_S)

    def _compress_one_page(
        self, host_page: int, expected_gen: int, staging_slot: int
    ) -> tuple[int, int, bool, float]:
        """Compress ``staging_slot`` and commit into ``host_page`` if generation still matches."""
        assert self._codec is not None and self._arena is not None
        # Skip unnecessary work if the page was already freed or overwritten.
        with self._meta_lock:
            if self._page_gen[host_page] != expected_gen:
                return 0, 0, False, 0.0

        scratch = self._get_scratch()
        t0 = time.perf_counter()
        ptrs = self._staging.slot_layer_ptrs(staging_slot)
        if ptrs is not None:
            comp_len, is_raw = self._codec.compress_from_ptrs(ptrs, scratch)
        else:
            raw_layers = self._staging.read_slot_bytes(staging_slot)
            arrays = [np.frombuffer(b, dtype=np.uint8) for b in raw_layers]
            layer_ptrs = [int(a.ctypes.data) if a.size > 0 else 0 for a in arrays]
            comp_len, is_raw = self._codec.compress_from_ptrs(layer_ptrs, scratch)

        entry = self._arena.prepare_entry(
            scratch.io_buf,
            comp_len,
            raw_bytes=self.raw_page_bytes,
            is_raw=is_raw,
        )
        elapsed = time.perf_counter() - t0

        with self._meta_lock:
            if self._page_gen[host_page] == expected_gen:
                self._arena.commit_prepared(host_page, entry)
                pending = self._pending_backups.get(host_page)
                if pending is not None and pending[0] == expected_gen:
                    del self._pending_backups[host_page]
                return self.raw_page_bytes, comp_len, is_raw, elapsed

        # Superseded by a concurrent free() or newer backup() — discard cleanly.
        self._arena.discard_prepared(entry)
        return 0, 0, False, elapsed

    def _decompress_one_page(
        self, host_page: int, staging_slot: int
    ) -> tuple[int, float]:
        """Decompress ``host_page`` from arena directly into ``staging_slot``."""
        assert self._codec is not None and self._arena is not None
        scratch = self._get_scratch()
        t0 = time.perf_counter()
        comp_len = self._arena.read_into(host_page, scratch.io_buf)
        ptrs = self._staging.slot_layer_ptrs(staging_slot)
        if ptrs is not None:
            self._codec.decompress_to_ptrs(scratch.io_buf, comp_len, ptrs)
        else:
            outputs = [np.empty(sz, dtype=np.uint8) for sz in self.layer_block_bytes]
            out_ptrs = [int(a.ctypes.data) if a.size > 0 else 0 for a in outputs]
            self._codec.decompress_to_ptrs(scratch.io_buf, comp_len, out_ptrs)
            self._staging.write_slot_bytes(staging_slot, [a.tobytes() for a in outputs])
        elapsed = time.perf_counter() - t0
        return self.raw_page_bytes, elapsed

    def _compress_and_commit_wave(
        self,
        host_pages: list[int],
        gens: list[int],
        staging_slots: list[int],
    ) -> None:
        n = len(host_pages)
        t_wall0 = time.perf_counter()
        if n == 1 or self._num_threads == 1:
            results = [
                self._compress_one_page(h, g, s)
                for h, g, s in zip(host_pages, gens, staging_slots, strict=True)
            ]
        else:
            futs: list[Future[Any]] = []
            try:
                for h, g, s in zip(host_pages, gens, staging_slots, strict=True):
                    futs.append(
                        self._codec_pool.submit(self._compress_one_page, h, g, s)
                    )
            except BaseException:
                for fut in futs:
                    try:
                        fut.result()
                    except BaseException:  # noqa: BLE001
                        pass
                raise
            results = _collect_futures(futs)
        wall_s = time.perf_counter() - t_wall0

        total_raw = 0
        total_comp = 0
        raw_fb = 0
        committed = 0
        for raw_b, comp_b, is_raw, _ in results:
            if raw_b > 0:
                total_raw += raw_b
                total_comp += comp_b
                committed += 1
                if is_raw:
                    raw_fb += 1
        if committed > 0:
            with self._stats_lock:
                self._enc_raw_bytes += total_raw
                self._enc_comp_bytes += total_comp
                self._enc_time_s += wall_s
                self._enc_pages += committed
                self._enc_raw_fallbacks += raw_fb
            self._maybe_log_stats()

    def _decompress_wave(self, host_pages: list[int], staging_slots: list[int]) -> None:
        n = len(host_pages)
        t_wall0 = time.perf_counter()
        if n == 1 or self._num_threads == 1:
            results = [
                self._decompress_one_page(h, s)
                for h, s in zip(host_pages, staging_slots, strict=True)
            ]
        else:
            futs: list[Future[Any]] = []
            try:
                for h, s in zip(host_pages, staging_slots, strict=True):
                    futs.append(
                        self._codec_pool.submit(self._decompress_one_page, h, s)
                    )
            except BaseException:
                for fut in futs:
                    try:
                        fut.result()
                    except BaseException:  # noqa: BLE001
                        pass
                raise
            results = _collect_futures(futs)
        wall_s = time.perf_counter() - t_wall0

        total_raw = sum(r for r, _ in results)
        if total_raw > 0:
            with self._stats_lock:
                self._dec_raw_bytes += total_raw
                self._dec_time_s += wall_s
                self._dec_pages += n
            self._maybe_log_stats()

    # ------------------------------------------------------------------ #
    # Background coordinator loops
    # ------------------------------------------------------------------ #

    def _clear_pending_for_wave(
        self, host_pages: Sequence[int], gens: Sequence[int]
    ) -> None:
        with self._meta_lock:
            for h, g in zip(host_pages, gens, strict=True):
                pending = self._pending_backups.get(h)
                if pending is not None and pending[0] == g:
                    del self._pending_backups[h]

    def _compress_loop(self) -> None:
        """Drain fast-path D2H backups that already hold staging slots (never acquires slots)."""
        while True:
            item = self._compress_queue.get()
            if item is None:
                return
            dma_ev, host_pages, gens, staging_slots, batch_done_ev, err_box = item
            try:
                self._poll_dma(dma_ev)
                self._compress_and_commit_wave(host_pages, gens, staging_slots)
            except BaseException as exc:  # noqa: BLE001
                err_box[0] = exc
                self._clear_pending_for_wave(host_pages, gens)
                logger.error("Compressed Raiden backup failed: %s", exc)
            finally:
                self._release_slots(staging_slots)
                batch_done_ev.set()

    def _backup_waves_loop(self) -> None:
        """Orchestrate multi-wave / busy-ring backups in wave slices."""
        while True:
            item = self._backup_waves_queue.get()
            if item is None:
                return
            (
                device_pages,
                host_pages,
                gens,
                d2h_done_ev,
                batch_done_ev,
                err_box,
            ) = item
            try:
                total = len(host_pages)
                step = self._max_wave
                for start in range(0, total, step):
                    end = min(total, start + step)
                    dev_w = device_pages[start:end]
                    host_w = host_pages[start:end]
                    gen_w = gens[start:end]
                    if self._ordered_slots and len(dev_w) > 1:
                        order = sorted(range(len(dev_w)), key=dev_w.__getitem__)
                        dev_w = [dev_w[i] for i in order]
                        host_w = [host_w[i] for i in order]
                        gen_w = [gen_w[i] for i in order]
                    slots = self._acquire_slots_blocking(len(dev_w))
                    try:
                        dma_ev = self._submit_d2h(dev_w, slots)
                        self._poll_dma(dma_ev)
                        if end == total:
                            # Last D2H wave has landed: unblock device page release.
                            d2h_done_ev.set()
                        self._compress_and_commit_wave(host_w, gen_w, slots)
                    finally:
                        self._release_slots(slots)
            except BaseException as exc:  # noqa: BLE001
                err_box[0] = exc
                self._clear_pending_for_wave(host_pages, gens)
                logger.error("Compressed Raiden multi-wave backup failed: %s", exc)
            finally:
                d2h_done_ev.set()
                batch_done_ev.set()

    def _load_loop(self) -> None:
        while True:
            item = self._load_queue.get()
            if item is None:
                return
            host_pages, device_pages, pending_waiters, load_event = item
            try:
                t_op0 = time.perf_counter()
                # Wait for any in-flight backup of target host_pages BEFORE
                # acquiring any staging slots (guarantees strict DAG ordering
                # and makes staging-slot deadlocks impossible).
                t_bkp0 = time.perf_counter()
                deadline = time.monotonic() + self._dma_timeout_s
                for done_ev, err_box in pending_waiters:
                    while not done_ev.is_set():
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(
                                "Timed out waiting for pending host KV compression "
                                f"before load ({self._dma_timeout_s}s)"
                            )
                        done_ev.wait(timeout=min(0.01, rem))
                    if err_box[0] is not None:
                        raise RuntimeError(
                            f"Preceding backup failed before load: {err_box[0]}"
                        ) from err_box[0]
                bkp_wait_s = time.perf_counter() - t_bkp0

                total = len(host_pages)
                if self._ordered_slots and total > 1:
                    # Sort across the whole op before wave slicing so contiguous
                    # HBM runs (including multi-run allocations returned in
                    # length order and merged ops) stay grouped within waves.
                    order = sorted(range(total), key=device_pages.__getitem__)
                    device_pages = [device_pages[i] for i in order]
                    host_pages = [host_pages[i] for i in order]
                step = self._max_wave
                op_waves = 0
                op_runs = 0
                op_slot_wait_s = 0.0
                op_dec_s = 0.0
                op_dma_sub_s = 0.0
                for start in range(0, total, step):
                    end = min(total, start + step)
                    host_w = host_pages[start:end]
                    dev_w = device_pages[start:end]
                    t_s0 = time.perf_counter()
                    slots = self._acquire_slots_blocking(len(host_w))
                    op_slot_wait_s += time.perf_counter() - t_s0
                    handed_off = False
                    try:
                        t_d0 = time.perf_counter()
                        self._decompress_wave(host_w, slots)
                        op_dec_s += time.perf_counter() - t_d0
                        t_sub0 = time.perf_counter()
                        dma_ev = self._submit_h2d(slots, dev_w)
                        t_sub1 = time.perf_counter()
                        op_dma_sub_s += t_sub1 - t_sub0
                        load_event.add_dma_event(dma_ev)
                        self._register_h2d_lease(dma_ev, slots, t_sub1)
                        handed_off = True
                        op_waves += 1
                        op_runs += _count_contiguous_dma_runs(slots, dev_w)
                    finally:
                        if not handed_off:
                            self._release_slots(slots)
                load_event.mark_waves_issued()
                op_wall_s = time.perf_counter() - t_op0
                with self._stats_lock:
                    self._load_ops += 1
                    self._load_waves += op_waves
                    self._load_pages += total
                    self._load_contiguous_runs += op_runs
                    self._load_pending_backup_wait_s += bkp_wait_s
                    self._load_slot_wait_s += op_slot_wait_s
                    self._load_decompress_s += op_dec_s
                    self._load_dma_submit_s += op_dma_sub_s
                    self._load_wall_s += op_wall_s
                self._maybe_log_stats()
            except BaseException as exc:  # noqa: BLE001
                logger.error("Compressed Raiden load failed: %s", exc)
                load_event.set_error(exc)

    # ------------------------------------------------------------------ #
    # Public TpuDMAKVTransfer API
    # ------------------------------------------------------------------ #

    def backup(self, device_pages: list[int], host_pages: list[int]) -> TransferEvent:
        """Start copying ``device_pages[i]`` -> compressed host slot ``host_pages[i]``."""
        n = len(device_pages)
        assert n == len(host_pages)
        if n == 0 or self._is_noop:
            return NOOP_EVENT
        if self._closed:
            raise RuntimeError("CompressedRaidenKVTransfer has been closed")

        # Keep last occurrence if duplicate host page IDs were ever passed.
        if len(set(host_pages)) != n:
            dedup: dict[int, int] = {}
            for d, h in zip(device_pages, host_pages, strict=True):
                dedup[int(h)] = int(d)
            host_list = list(dedup.keys())
            dev_list = list(dedup.values())
        else:
            dev_list = [int(d) for d in device_pages]
            host_list = [int(h) for h in host_pages]

        batch_done_ev = threading.Event()
        err_box: list[BaseException | None] = [None]
        gens: list[int] = []
        with self._meta_lock:
            for h in host_list:
                self._page_gen[h] += 1
                g = self._page_gen[h]
                gens.append(g)
                self._pending_backups[h] = (g, batch_done_ev, err_box)

        # Fast path: entire batch fits in immediately available staging slots.
        if len(dev_list) <= self.staging_pages:
            slots = self._try_acquire_slots(len(dev_list))
            if slots is not None:
                if self._ordered_slots and len(dev_list) > 1:
                    order = sorted(range(len(dev_list)), key=dev_list.__getitem__)
                    dev_list = [dev_list[i] for i in order]
                    host_list = [host_list[i] for i in order]
                    gens = [gens[i] for i in order]
                try:
                    dma_ev = self._submit_d2h(dev_list, slots)
                except BaseException as exc:
                    err_box[0] = exc
                    self._clear_pending_for_wave(host_list, gens)
                    self._release_slots(slots)
                    batch_done_ev.set()
                    raise
                self._compress_queue.put(
                    (
                        dma_ev,
                        host_list,
                        gens,
                        slots,
                        batch_done_ev,
                        err_box,
                    )
                )
                return _CompressedBackupEvent(
                    fast_dma_event=dma_ev,
                    error_box=err_box,
                    timeout_s=self._dma_timeout_s,
                )

        # Multi-wave / busy-ring fallback: orchestrate asynchronously on backup thread.
        d2h_done_ev = threading.Event()
        self._backup_waves_queue.put(
            (
                dev_list,
                host_list,
                gens,
                d2h_done_ev,
                batch_done_ev,
                err_box,
            )
        )
        return _CompressedBackupEvent(
            d2h_done_event=d2h_done_ev,
            error_box=err_box,
            timeout_s=self._dma_timeout_s,
        )

    def load(self, host_pages: list[int], device_pages: list[int]) -> TransferEvent:
        """Start decompressing ``host_pages[i]`` and H2D-copying into ``device_pages[i]``."""
        n = len(host_pages)
        assert n == len(device_pages)
        if n == 0 or self._is_noop:
            return NOOP_EVENT
        if self._closed:
            raise RuntimeError("CompressedRaidenKVTransfer has been closed")

        host_list = [int(h) for h in host_pages]
        dev_list = [int(d) for d in device_pages]

        # Snapshot causal backup waiters synchronously before returning.
        seen_events: set[int] = set()
        pending_waiters: list[tuple[threading.Event, list[BaseException | None]]] = []
        with self._meta_lock:
            for h in host_list:
                pending = self._pending_backups.get(h)
                if pending is not None:
                    _, done_ev, err_box = pending
                    ev_id = id(done_ev)
                    if ev_id not in seen_events:
                        seen_events.add(ev_id)
                        pending_waiters.append((done_ev, err_box))

        load_event = _CompressedLoadEvent(
            reap_fn=self._reap_h2d_leases,
            timeout_s=self._dma_timeout_s,
        )
        self._load_queue.put((host_list, dev_list, pending_waiters, load_event))
        return load_event

    def free(self, host_pages: Sequence[int]) -> None:
        """Release compressed storage for freed logical host pages."""
        if not host_pages or self._is_noop:
            return
        assert self._arena is not None
        ids = [int(h) for h in host_pages]
        with self._meta_lock:
            for h in ids:
                if 0 <= h < self.num_host_pages:
                    self._page_gen[h] += 1
                    self._pending_backups.pop(h, None)
        self._arena.free_pages(ids)

    def clear(self) -> None:
        """Clear all compressed host pages and supersede any pending backups."""
        if self._is_noop:
            return
        assert self._arena is not None
        with self._meta_lock:
            for h in range(self.num_host_pages):
                self._page_gen[h] += 1
            self._pending_backups.clear()
        self._arena.clear()

    def wait_for_pending_backups(self, timeout_s: float = 60.0) -> None:
        """Block until all currently-queued background compressions finish."""
        if self._is_noop:
            return
        with self._meta_lock:
            waiters = list(
                {id(v[1]): v[1] for v in self._pending_backups.values()}.values()
            )
        deadline = time.monotonic() + timeout_s
        for ev in waiters:
            rem = deadline - time.monotonic()
            if rem <= 0 or not ev.wait(timeout=rem):
                raise TimeoutError("Timed out waiting for pending backups to compress")

    def get_stats(self) -> dict[str, Any]:
        """Snapshot live compression ratio, memory footprint, and codec throughput."""
        if self._is_noop or self._arena is None or self._codec is None:
            return {
                "pool_label": self.pool_label,
                "live_pages": 0,
                "capacity_pages": self.num_host_pages,
                "live_raw_bytes": 0,
                "live_compressed_bytes": 0,
                "compression_ratio": 1.0,
                "arena_used_bytes": 0,
                "arena_capacity_bytes": 0,
                "spill_bytes": 0,
                "raw_fallback_pages": 0,
                "encode_gbps": 0.0,
                "decode_gbps": 0.0,
                "table_epoch": 0,
            }
        with self._arena._lock:
            live_pages = self._arena.live_pages
            live_raw = self._arena.live_raw_bytes
            live_comp = self._arena.live_compressed_bytes
            arena_used = self._arena.arena_used_chunks * self._arena.chunk_bytes
            arena_cap = self._arena.arena_capacity_bytes
            spill_bytes = self._arena.spill_bytes
            live_raw_fb = self._arena.live_raw_fallback_pages
        with self._stats_lock:
            enc_gbps = (
                (self._enc_raw_bytes / 1e9) / self._enc_time_s
                if self._enc_time_s > 0
                else 0.0
            )
            dec_gbps = (
                (self._dec_raw_bytes / 1e9) / self._dec_time_s
                if self._dec_time_s > 0
                else 0.0
            )
            total_raw_fb = self._enc_raw_fallbacks
            enc_pages = self._enc_pages
            dec_pages = self._dec_pages
            load_ops = self._load_ops
            load_waves = self._load_waves
            load_pages = self._load_pages
            load_runs = self._load_contiguous_runs
            load_bkp_wait_s = self._load_pending_backup_wait_s
            load_slot_wait_s = self._load_slot_wait_s
            load_dec_s = self._load_decompress_s
            load_dma_sub_s = self._load_dma_submit_s
            load_dma_wait_s = self._load_dma_wait_s
            load_wall_s = self._load_wall_s
        ratio = (live_raw / live_comp) if live_comp > 0 else 1.0
        return {
            "pool_label": self.pool_label,
            "live_pages": live_pages,
            "capacity_pages": self.num_host_pages,
            "live_raw_bytes": live_raw,
            "live_compressed_bytes": live_comp,
            "compression_ratio": ratio,
            "arena_used_bytes": arena_used,
            "arena_capacity_bytes": arena_cap,
            "spill_bytes": spill_bytes,
            "live_raw_fallback_pages": live_raw_fb,
            "raw_fallback_pages": total_raw_fb,
            "encoded_pages": enc_pages,
            "decoded_pages": dec_pages,
            "encode_gbps": enc_gbps,
            "decode_gbps": dec_gbps,
            "table_epoch": self._codec.active_epoch,
            "load_ops": load_ops,
            "load_waves": load_waves,
            "load_pages": load_pages,
            "load_contiguous_runs": load_runs,
            "load_pending_backup_wait_s": load_bkp_wait_s,
            "load_slot_wait_s": load_slot_wait_s,
            "load_decompress_s": load_dec_s,
            "load_dma_submit_s": load_dma_sub_s,
            "load_dma_wait_s": load_dma_wait_s,
            "load_wall_s": load_wall_s,
        }

    def _maybe_log_stats(self) -> None:
        now = time.monotonic()
        with self._stats_lock:
            if now - self._last_log_t < _STATS_LOG_INTERVAL_S:
                return
            self._last_log_t = now
        st = self.get_stats()
        h2d_suffix = ""
        if st.get("load_waves", 0) > 0:
            h2d_suffix = (
                f", h2d(ops={st['load_ops']} waves={st['load_waves']} "
                f"runs={st['load_contiguous_runs']}/{st['load_pages']} "
                f"bkp_w={st['load_pending_backup_wait_s']:.2f}s "
                f"slot_w={st['load_slot_wait_s']:.2f}s "
                f"dec_w={st['load_decompress_s']:.2f}s "
                f"dma_sub={st['load_dma_submit_s']:.2f}s "
                f"dma_done={st['load_dma_wait_s']:.2f}s "
                f"wall={st['load_wall_s']:.2f}s)"
            )
        logger.info(
            "TPU HiCache compression [%s]: live=%d/%d pages, "
            "raw=%.2f GiB -> comp=%.2f GiB (ratio=%.3fx), "
            "arena=%.2f/%.2f GiB, spill=%.2f MiB, "
            "enc=%.2f GB/s, dec=%.2f GB/s, raw_fallbacks=%d, epoch=%d%s",
            st["pool_label"],
            st["live_pages"],
            st["capacity_pages"],
            st["live_raw_bytes"] / (1024**3),
            st["live_compressed_bytes"] / (1024**3),
            st["compression_ratio"],
            st["arena_used_bytes"] / (1024**3),
            st["arena_capacity_bytes"] / (1024**3),
            st["spill_bytes"] / (1024**2),
            st["encode_gbps"],
            st["decode_gbps"],
            st["raw_fallback_pages"],
            st["table_epoch"],
            h2d_suffix,
        )

    def close(self) -> None:
        """Drain background workers and release staging & arena resources."""
        if self._closed:
            return
        if not self._is_noop:
            try:
                self.wait_for_pending_backups(timeout_s=5.0)
            except TimeoutError:
                pass
            self._compress_queue.put(None)
            self._backup_waves_queue.put(None)
            self._load_queue.put(None)
            with self._slot_cond:
                self._closed = True
                self._slot_cond.notify_all()
            for t in (
                self._compress_thread,
                self._backup_waves_thread,
                self._load_thread,
                self._reaper_thread,
            ):
                t.join(timeout=5.0)
            self._codec_pool.shutdown(wait=True)
        else:
            self._closed = True
        self._staging.close()

    def destroy(self) -> None:
        self.close()
