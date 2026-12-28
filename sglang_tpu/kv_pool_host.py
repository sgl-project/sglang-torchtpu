"""Host-side KV pools for TPU HiCache.

``TpuFusedMHATokenToKVPoolHost`` backs the torch_tpu io backend with plain torch
copies; ``TpuDMAHostKVPool`` backs the TPU DMA io backends with the backend's
host memory. The rest of this docstring describes the TPU DMA pool.

``MHATokenToKVPoolHost`` (the CUDA host pool) allocates split ``[layer, token,
head, dim]`` K/V tensors and moves data with ``sgl_kernel`` kernels — neither
works on TPU. This subclass keeps the HiCache ``HostKVCache`` interface but
delegates storage and transfer to a ``TpuDMAKVTransfer`` engine (raiden unless
``--hicache-io-backend`` names another): the engine owns the host memory and
copies whole pages of the fused device buffer.

HiCache addresses the host pool at **token** granularity, but engines address
**pages**. A page is ``page_size`` consecutive tokens. To keep the two
consistent under fragmentation, this pool allocates and frees at page
granularity and only ever hands out whole, page-aligned token runs, so
``host_index // page_size`` is an exact engine page id.

Scope is L2 (TPU<->host) only; the L3 flat-page accessors raise so a future
storage-backend port has an explicit, loud extension point.
"""

from __future__ import annotations

import functools
import logging
import math
import sys
import threading
from bisect import bisect_left, bisect_right
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterator, List, Optional, Sequence

import numpy as np
import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.hicache_auto_size import register_sizeable_pool
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HostPoolGroup,
    HybridCacheController,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    StackBuildResult,
    StackStrategy,
    build_pool_entry,
    register_stack_strategy,
)
from sglang.srt.mem_cache.memory_pool_host import HostKVCache
from sglang.srt.mem_cache.pool_host.base import (
    host_memory_preflight,
    sync_fixed_hicache_size,
)
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.runtime_context import get_memory, get_schedule
from sglang.srt.utils import next_power_of_2
from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    discard_host_page_metadata,
)
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.tpu_dma_hicache import (
    NOOP_EVENT,
    TPU_HICACHE_IO_BACKEND,
    CombinedFutureEvent,
    TpuDMAKVTransfer,
    TransferEvent,
    canonical_tpu_dma_hicache_backend,
    create_tpu_dma_kv_transfer,
    is_tpu_dma_hicache_backend,
    page_major_tensors,
)
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool

if TYPE_CHECKING:
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

logger = logging.getLogger(__name__)

# Marketing name surfaced as ``layout`` for logs / compatibility reads.
TPU_DMA_LAYOUT = "fused_tpu_dma"


class TpuFusedMHATokenToKVPoolHost(HostKVCache):
    """Host (L2) pool for a TPU fused MHA device pool.

    Stores the device's fused page VERBATIM, page-major
    (``page_first_fused``)::

        kv_buffer[page_num, layer_num, *device_page_shape]

    so a page's all-layer KV round-trips as a contiguous per-page copy with no
    de-interleave / un-pad.

    ``device_page_shape`` is read off the live device tensor rather than
    rebuilt, because it differs per KV layout -- token-major is
    ``(page_size, kv_heads_packed, kv_packing, padded_head_dim)`` while
    seq-along-lane is ``(2*kv_heads, head_dim_lanes // kv_packing, kv_packing,
    page_size)``. The two have the same byte count, so a hardcoded shape sizes
    the pool correctly and then fails at the first scatter.

    INVARIANT this relies on: the host side addresses **whole pages only**.
    Every ``kv_buffer[...]`` here indexes dim 0, and ``_to_page_ids`` discards
    any sub-page offset, so the page interior is never interpreted -- which is
    what lets an opaque blob of either layout round-trip. Token-granular host
    access would break that: under seq-along-lane the token axis is innermost,
    so one token's KV is strided across the whole page rather than contiguous.

    DATA PLANE: plain torch indexing -- no Pallas kernels and no pre-allocated
    staging buffer. Reload (``load_to_device_all``) runs on the
    controller's producer thread: one bulk CPU gather of all layers, one H2D,
    then a native in-place ``index_put`` scatter into each live per-layer device
    buffer (the device pool is a per-layer list, so the write is the only
    per-layer step). One barrier materialises every scatter before the round is
    signalled (no-stale); CompiledForwardShim gates the whole forward on it. The
    H2D overlaps the prior batch's forward (needs TPU_PREMAPPED_BUFFER_SIZE).
    Backup mirrors it: per-layer gather stacked on device, then one D2H + one
    host scatter. pow2 padding keeps the scatter/gather HLOs shape-bucketed.
    """

    device_pool: TpuFusedMHATokenToKVPool

    def __init__(
        self,
        device_pool,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = False,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        pool_label: str = "kv",
    ):
        assert layout == "page_first_fused", layout
        assert not pin_memory
        # Upstream HostKVCache packs MTP-draft KV layers behind the target's
        # (layer_num = target + draft); TPU has no packed draft pools, so the
        # target layer count is the whole pool.
        self.target_layer_num = device_pool.layer_num
        # Upstream HostKVCache takes explicit geometry instead of the device
        # pool; derive it from the live fused pool (get_size_per_token reads
        # self.device_pool / self.page_size and sets self.layer_num).
        self.device_pool = device_pool
        self.page_size = page_size
        self._transfer_device = device_pool.device
        device_capacity = getattr(device_pool, "host_capacity_tokens", None)
        if device_capacity is None:
            device_capacity = device_pool.size
        super().__init__(
            dtype=device_pool.store_dtype,
            device_capacity_tokens=device_capacity,
            size_per_token=self.get_size_per_token(),
            start_layer=device_pool.start_layer,
            end_layer=device_pool.end_layer,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
            layout=layout,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
            pool_label=pool_label,
        )
        self.storage_format_tag = self._storage_format_tag()

    def _storage_format_tag(self) -> str:
        """Storage-key tag for everything that fixes a page's bytes on this
        pool: the device layout with its packing, the store dtype and the page
        dims. A page written under another tag is a miss, never wrong KV. The
        fp8 scales are per-layer model constants, keyed by the model name."""
        shape_tag = "x".join(str(d) for d in self._device_page_shape())
        dtype_tag = str(self.dtype).removeprefix("torch.")
        return f"tpu-{self.device_pool.kv_layout_tag()}-{dtype_tag}-{shape_tag}"

    def _device_page_shape(self) -> tuple:
        """Per-page dims of the device's fused KV tensor, layout and all."""
        dp = self.device_pool
        fused = dp.get_fused_kv_buffer(dp.start_layer)
        return tuple(int(d) for d in fused.shape[1:])

    def get_size_per_token(self):
        dp = self.device_pool
        self.layer_num = dp.layer_num
        # Real (padded) page bytes off the live tensor, so the budget matches
        # what the device actually allocated under either layout.
        fused = dp.get_fused_kv_buffer(dp.start_layer)
        page_bytes = math.prod(self._device_page_shape()) * fused.element_size()
        return page_bytes // self.page_size * self.layer_num

    def init_kv_buffer(self):
        # layout is asserted page_first_fused in __init__, so no re-check here.
        dims = (self.page_num, self.layer_num) + self._device_page_shape()
        alloc_func = ALLOC_MEMORY_FUNCS[self.device_pool.device]
        return alloc_func(
            dims,
            dtype=self.dtype,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
        )

    def _to_page_ids(self, token_indices: torch.Tensor) -> torch.Tensor:
        """token-granular, page-aligned indices -> page-granular ids."""
        return token_indices[:: self.page_size] // self.page_size

    def _padded_ids(self, device_indices: torch.Tensor):
        # Page-id prep with NO device->host round-trip. device_indices is
        # host-born allocator output that was pushed to the device; pulling it
        # back with .cpu() forced a hard sync (single in-order PJRT queue must
        # flush behind the running forward)
        pages = device_indices[:: self.page_size] // self.page_size
        num_pages = pages.shape[0]
        if num_pages == 0:
            return None, 0, 0
        num_padded_pages = next_power_of_2(num_pages)
        if num_padded_pages > num_pages:
            pages = torch.cat(
                [
                    pages,
                    pages[num_pages - 1 : num_pages].expand(
                        num_padded_pages - num_pages
                    ),
                ],
                dim=0,
            )
        return pages, num_pages, num_padded_pages

    def load_to_device_all(
        self,
        device_pool,
        host_indices,
        device_indices,
        io_backend,
    ):
        """Reload evicted KV host->device in ONE bulk pass, on the HiCache
        producer thread.

        One CPU gather of all layers, one H2D, then a native in-place
        ``index_put`` scatter into each live per-layer device buffer (the device
        pool is a per-layer list, so the write is the only per-layer step -- no
        Pallas kernel, no staging). One barrier materialises every scatter
        before the round is signalled (no-stale); CompiledForwardShim gates the
        whole forward on it. Runs while the prior batch's forward executes, so
        the H2D overlaps that compute (needs TPU_PREMAPPED_BUFFER_SIZE set).
        pow2 padding keeps the scatter HLO shape-bucketed (no per-page-count
        recompile).
        """
        if io_backend != "torch_tpu":
            raise ValueError(
                "TpuFusedMHATokenToKVPoolHost.load_to_device_all only "
                f"supports io_backend='torch_tpu', got {io_backend!r}"
            )

        staged = self.load_stage(device_pool, host_indices, device_indices)
        self.load_commit(device_pool, staged)

    def load_stage(self, device_pool, host_indices, device_indices):
        """
        Returns ``(src_all, dst_ids, host_all)`` or None if nothing to load.
        """
        dst_ids, num_pages, num_padded_pages = self._padded_ids(device_indices)
        if num_pages == 0:
            return None

        # host_indices is host-born (move_indices keeps it on CPU); index the
        # CPU host buffer directly. ``.cpu()`` is a no-op here (no sync).
        host_pages = self._to_page_ids(host_indices).cpu()

        # One bulk gather of ALL layers from the host pool + one H2D. The padded
        # tail repeats the last page so the scatter rewrites it idempotently.
        host_all = self.kv_buffer[host_pages]  # [num_pages, layer_num, page, ...]
        if num_padded_pages > num_pages:
            pad = host_all[-1:].expand(
                (num_padded_pages - num_pages,) + tuple(host_all.shape[1:])
            )
            host_all = torch.cat([host_all, pad], dim=0)  # [num_padded_pages, ...]
        # Single async H2D (DMA engine, overlaps the prior forward).
        src_all = host_all.to(device_pool.kv_buffer[0].device, non_blocking=True)

        # host_all rides along to stay alive until the commit (the DMA may
        # still be reading it).
        return src_all, dst_ids, host_all

    def load_commit(self, device_pool, staged):
        """Scheduler-thread half of the reload: scatter the staged tensor into
        the live per-layer device buffers. MUST run on the scheduler thread
        with no forward in flight (BatchDoneCounter drains commits at its gate
        points): the single in-order PJRT queue then orders the scatter before
        the next forward's reads, and the scatter's dependency on ``src_all``
        orders it after the staging DMA -- no host sync anywhere."""
        if staged is None:
            return
        src_all, dst_ids, _host_all = staged
        for layer_id in range(self.layer_num):
            device_pool.kv_buffer[layer_id][dst_ids] = src_all[:, layer_id]

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend
    ):
        # The torch_tpu path uses load_to_device_all (threaded, all
        # layers at once). This per-layer entry point is kept to satisfy the
        # abstract base class; it is not called on this backend.
        raise NotImplementedError(
            "TpuFusedMHATokenToKVPoolHost uses load_to_device_all; "
            "load_to_device_per_layer is not supported on the torch_tpu backend."
        )

    def backup_gather(self, device_pool, device_indices):
        """Gather the evicted pages off-device into ONE
        ``[num_padded_pages, layer_num, ...]`` donation-safe HBM tensor and
        return it for backup_copy_d2h(), or None if nothing to back up.

        Runs INLINE on the scheduler thread (start_writing), so it must not
        block: the donation-safety is provided by PJRT queue ordering, not a
        host sync (see below).
        """
        src_ids, num_pages, num_padded_pages = self._padded_ids(device_indices)
        if num_pages == 0:
            return None
        # Native gather per layer, stacked into one tensor matching the host
        # layout. The stack is the donation-safe HBM copy -- a fresh HBM buffer
        # (advanced-index + stack both copy), decoupled from kv_buffer, so a
        # later forward overwriting those KV slots can't touch it.
        gathered = torch.stack(
            [
                device_pool.kv_buffer[layer_id][src_ids]
                for layer_id in range(self.layer_num)
            ],
            dim=1,
        )
        return gathered, num_pages, num_padded_pages

    def backup_copy_d2h(self, staged, host_indices):
        """Copy the staged (donation-safe) HBM tensor host-ward in ONE D2H and
        scatter it into the host pool. This D2H overlaps the running forward.
        """
        gathered, num_pages, num_padded_pages = staged  # [num_padded_pages, ...]
        host_pages = self._to_page_ids(host_indices).cpu()
        host_all = gathered[:num_pages].to("cpu")  # single D2H, [num_pages, ...]
        self.kv_buffer[host_pages] = host_all

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        # Synchronous gather+drain (tests / non-overlapped path); the controller
        # calls the two phases directly to run the D2H async.
        if io_backend != "torch_tpu":
            raise ValueError(
                "TpuFusedMHATokenToKVPoolHost supports io_backend='torch_tpu', "
                f"got {io_backend!r}"
            )
        staged = self.backup_gather(device_pool, device_indices)
        if staged is None:
            return
        self.backup_copy_d2h(staged, host_indices)

    # -- L3 storage seams ------------------------------------------------ #
    # The host buffer is page-major, so one page's all-layer KV is the
    # contiguous row kv_buffer[page_id] of shape (layer_num, *device_page_shape).
    # Storage backends move that row as one opaque flat blob; the interior keeps
    # the device's packed layout and is never interpreted on the host.

    def _page_id(self, index) -> int:
        # Callers pass the first token slot of a page; drop any sub-page
        # offset, consistent with _to_page_ids.
        return int(index) // self.page_size

    def _page_dims(self) -> tuple:
        return tuple(self.kv_buffer.shape[1:])  # (layer_num, *device_page_shape)

    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        data_page = self.kv_buffer[self._page_id(index)]
        return data_page.flatten() if flat else data_page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(
            self._page_dims(), dtype=self.dtype, device=self.device
        ).flatten()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        self.kv_buffer[self._page_id(index)] = data_page.reshape(self._page_dims())


# Multi-page host allocations (>= 4 pages) claim first-fit contiguous runs
# from the low end (or longest runs when fragmented) to maximize DMA
# coalescing; 1-3 page allocations use best-fit so small gaps are filled
# instead of splitting large contiguous runs. Threshold matches
# ``_MIN_CONTIGUOUS_PAGES`` in ``sglang_tpu/allocator_tpu.py``.
_MIN_CONTIGUOUS_HOST_PAGES = 4


class _ContiguousFreePagePool:
    """Sorted, coalesced free-interval pool for host KV page IDs.

    Maintains non-overlapping, non-adjacent half-open intervals ``[(start, end), ...]``
    in strictly ascending order so page frees coalesce back into contiguous runs
    instead of fragmenting in FIFO eviction order. All tie-breaking is
    deterministic across TP and PP ranks.
    """

    def __init__(self, page_num: int = 0) -> None:
        self._runs: list[tuple[int, int]] = []
        self._num_pages: int = 0
        self.reset(page_num)

    def reset(self, page_num: int) -> None:
        """Reset free pool to a single contiguous run ``[0, page_num)``."""
        if page_num > 0:
            self._runs = [(0, page_num)]
            self._num_pages = page_num
        else:
            self._runs = []
            self._num_pages = 0

    def __len__(self) -> int:
        return self._num_pages

    def __bool__(self) -> bool:
        return self._num_pages > 0

    def num_runs(self) -> int:
        """Number of disjoint contiguous free intervals currently tracked."""
        return len(self._runs)

    def __iter__(self) -> Iterator[int]:
        for start, end in self._runs:
            yield from range(start, end)

    def __contains__(self, page_id: object) -> bool:
        if not isinstance(page_id, int):
            return False
        idx = bisect_right(self._runs, (page_id, sys.maxsize)) - 1
        if idx < 0:
            return False
        start, end = self._runs[idx]
        return start <= page_id < end

    def pop_runs(self, num_pages: int) -> Optional[list[tuple[int, int]]]:
        """Allocate ``num_pages`` pages as ascending half-open runs ``[(s, e), ...]``.

        Args:
            num_pages: Number of host pages to allocate (in pages, non-negative).

        Returns:
            Sorted list of ``(start, end)`` intervals covering exactly
            ``num_pages`` pages, or ``None`` if fewer than ``num_pages`` remain.
        """
        if num_pages < 0:
            raise ValueError(f"num_pages must be non-negative, got {num_pages}")
        if num_pages == 0:
            return []
        if num_pages > self._num_pages:
            return None

        if num_pages < _MIN_CONTIGUOUS_HOST_PAGES:
            # Best-fit single run (tie-breaking by lowest start) so small
            # 1-3 page allocations consume existing small gaps rather than
            # splitting large contiguous runs, while a fresh pool still
            # allocates from page 0.
            best_idx: Optional[int] = None
            best_len = sys.maxsize
            for idx, (start, end) in enumerate(self._runs):
                length = end - start
                if length >= num_pages and length < best_len:
                    best_idx = idx
                    best_len = length
                    if length == num_pages:
                        break
            if best_idx is not None:
                start, end = self._runs[best_idx]
                taken_end = start + num_pages
                if taken_end == end:
                    self._runs.pop(best_idx)
                else:
                    self._runs[best_idx] = (taken_end, end)
                self._num_pages -= num_pages
                return [(start, taken_end)]

            # No single run fits (e.g. only 1-page islands left for a 2-3 page
            # request): take from the low end in ascending order.
            picked: list[tuple[int, int]] = []
            remaining = num_pages
            while remaining > 0:
                start, end = self._runs[0]
                length = end - start
                if length > remaining:
                    taken_end = start + remaining
                    self._runs[0] = (taken_end, end)
                    picked.append((start, taken_end))
                    remaining = 0
                else:
                    self._runs.pop(0)
                    picked.append((start, end))
                    remaining -= length
            self._num_pages -= num_pages
            return picked

        # First-fit single contiguous run from the low end.
        for idx, (start, end) in enumerate(self._runs):
            if end - start >= num_pages:
                taken_end = start + num_pages
                if taken_end == end:
                    self._runs.pop(idx)
                else:
                    self._runs[idx] = (taken_end, end)
                self._num_pages -= num_pages
                return [(start, taken_end)]

        # No single run fits: take the minimum prefix of longest runs
        # (tie-breaking by lowest start for SPMD determinism), then emit
        # picked runs in ascending page-ID order.
        order = sorted(
            range(len(self._runs)),
            key=lambda i: (-(self._runs[i][1] - self._runs[i][0]), self._runs[i][0]),
        )
        chosen: dict[int, int] = {}
        remaining = num_pages
        for idx in order:
            length = self._runs[idx][1] - self._runs[idx][0]
            if length >= remaining:
                chosen[idx] = remaining
                remaining = 0
                break
            chosen[idx] = length
            remaining -= length

        picked = []
        new_runs: list[tuple[int, int]] = []
        for idx, (start, end) in enumerate(self._runs):
            take = chosen.get(idx)
            if take is None:
                new_runs.append((start, end))
            else:
                taken_end = start + take
                picked.append((start, taken_end))
                if taken_end < end:
                    new_runs.append((taken_end, end))
        self._runs = new_runs
        self._num_pages -= num_pages
        return picked

    def pop_pages(self, num_pages: int) -> Optional[list[int]]:
        """Allocate ``num_pages`` pages as an ascending list of page IDs."""
        runs = self.pop_runs(num_pages)
        if runs is None:
            return None
        pages: list[int] = []
        for start, end in runs:
            pages.extend(range(start, end))
        return pages

    def push_pages(self, page_ids: Sequence[int]) -> None:
        """Return ``page_ids`` to the pool, coalescing adjacent intervals."""
        if not page_ids:
            return
        sorted_ids = sorted(int(p) for p in page_ids)
        incoming: list[tuple[int, int]] = []
        run_start = sorted_ids[0]
        run_end = run_start + 1
        for pid in sorted_ids[1:]:
            if pid <= run_end:
                if pid == run_end:
                    run_end += 1
            else:
                incoming.append((run_start, run_end))
                run_start = pid
                run_end = pid + 1
        incoming.append((run_start, run_end))

        if len(incoming) == 1:
            s, e = incoming[0]
            idx = bisect_left(self._runs, (s, s))
            lo = idx
            merged_s, merged_e = s, e
            if lo > 0 and self._runs[lo - 1][1] >= merged_s:
                lo -= 1
                merged_s = self._runs[lo][0]
                if self._runs[lo][1] > merged_e:
                    merged_e = self._runs[lo][1]
            hi = idx
            n_runs = len(self._runs)
            while hi < n_runs and self._runs[hi][0] <= merged_e:
                if self._runs[hi][1] > merged_e:
                    merged_e = self._runs[hi][1]
                hi += 1
            old_pages = sum(re - rs for rs, re in self._runs[lo:hi])
            self._runs[lo:hi] = [(merged_s, merged_e)]
            self._num_pages += (merged_e - merged_s) - old_pages
            return

        merged: list[tuple[int, int]] = []
        i = 0
        j = 0
        n_cur = len(self._runs)
        n_inc = len(incoming)
        total = 0
        while i < n_cur or j < n_inc:
            if j == n_inc or (i < n_cur and self._runs[i][0] <= incoming[j][0]):
                s, e = self._runs[i]
                i += 1
            else:
                s, e = incoming[j]
                j += 1
            if merged and s <= merged[-1][1]:
                if e > merged[-1][1]:
                    total += e - merged[-1][1]
                    merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
                total += e - s
        self._runs = merged
        self._num_pages = total


def _should_compress_tpu_dma_pool(io_backend: str, pool_label: str) -> bool:
    """Return True when lossless host KV compression applies to this DMA pool."""
    if not tpu_envs.SGLANG_TPU_HICACHE_COMPRESS.get():
        return False
    if canonical_tpu_dma_hicache_backend(io_backend) != TPU_HICACHE_IO_BACKEND:
        return False
    # Recurrent Mamba/GDN/KDA state pools are small non-FP8 state tensors.
    return pool_label != "mamba"


def _validated_compress_slot_ratio() -> float:
    """Read and validate ``SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO`` in ``(0, 1]``."""
    ratio = float(tpu_envs.SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO.get())
    if not (0.0 < ratio <= 1.0):
        raise ValueError(
            "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO must be in (0.0, 1.0], "
            f"got {ratio!r}."
        )
    return ratio


def _compressed_pool_physical_budget(
    page_num: int, raw_page_bytes: int, effective_page_bytes: int
) -> int:
    """Physical host RAM budget (bytes) for a compressed DMA host pool.

    ``compressed_staging_pages(page_num)`` already caps the DMA staging ring
    at ``max(1, page_num // 4)`` pages, so the
    ``max(page_num * effective_page_bytes, staging_bytes)`` floor only exceeds
    the nominal compressed budget for tiny pools (``page_num < 4``) or extreme
    ratios (``slot_ratio < 0.25``).

    Args:
        page_num: Logical host-page capacity of the pool.
        raw_page_bytes: Uncompressed byte size of one page across all layers.
        effective_page_bytes: Target compressed byte size of one page
            (``effective_size_per_token * page_size``).
    """
    if page_num <= 0 or raw_page_bytes <= 0:
        return 0
    from sglang_tpu.compressed_raiden_transfer import compressed_staging_pages

    staging_bytes = compressed_staging_pages(page_num) * raw_page_bytes
    return max(page_num * effective_page_bytes, staging_bytes)


class TpuDMAHostKVPool(HostKVCache):
    """Page-granular host KV pool whose storage + transfer live in an engine.

    One instance mirrors one fused device pool: a hybrid sliding-window model
    builds two of these (one per ``SWAKVPool`` sub-pool), each owning an
    engine over just its sub-pool's layers and page-id space.
    """

    # The --hicache-io-backend engine; tpu_dma_host_kv_pool_cls binds another.
    io_backend = TPU_HICACHE_IO_BACKEND

    device_pool: TpuFusedMHATokenToKVPool
    # The hybrid HostPoolGroup reads this directly off every entry; the JIT
    # write-back path is a CUDA kernel feature.
    can_use_write_back_jit = False
    _device_page_translator: Optional[Callable[[List[int]], List[int]]] = None
    _host_page_translator: Optional[Callable[[List[int]], List[int]]] = None
    # Widened controller pages per device page (decode context parallelism),
    # and the packed drafts' own engine when their pages differ from the target's.
    _dcp_pages: int = 1
    draft_transfer: Optional[TpuDMAKVTransfer] = None

    def __init__(
        self,
        device_pool: TpuFusedMHATokenToKVPool,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        layout: str,
        pin_memory: bool = False,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        pool_label: str = "kv",
        mtp_draft_device_pools: tuple = (),
        # MLA flat-layout row width; the engine copies the device pages as they
        # are, so the width comes from page_major_tensors.
        override_kv_cache_dim: Optional[int] = None,
        # True when --hicache-size (fixed GB budget) is active across PP ranks.
        # A PP stage with 0 full-attention layers gets host_size=0 and
        # size_per_token=0 while other stages have host_size > 0; this flag
        # ensures the empty stage still joins the sync_fixed_hicache_size
        # collective (contributing sys.maxsize) instead of deadlocking PP.
        sync_fixed_size: bool = False,
        # Explicit token capacity (rounded up to whole pages), bypassing
        # device-ratio / host_size derivation. Used by opaque PP-peer backing
        # stores on Decode whose dummy device pool allocates a single block.
        host_tokens: Optional[int] = None,
    ):
        del override_kv_cache_dim
        # Packed MTP draft pools share the target's page ids, so one engine
        # moves a page of the target and of every draft together. Under decode
        # context parallelism the controller's page is widened by dcp_size: a
        # target page is the rank's share of one widened page (same page id),
        # while an unsharded draft pages the widened locs at the physical page
        # size, dcp_size draft pages per widened page (_draft_pages).
        self.draft_pools = tuple(mtp_draft_device_pools)
        self._dcp_pages = self._dcp_page_factor(device_pool, page_size)
        self.dtype = device_pool.store_dtype
        self.start_layer = device_pool.start_layer
        self.end_layer = device_pool.end_layer
        self.layer_num = device_pool.layer_num
        self._init_pages(
            device_pool,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
            pin_memory=pin_memory,
            device=device,
            pool_label=pool_label,
            sync_fixed_size=sync_fixed_size,
            host_tokens=host_tokens,
        )

    @staticmethod
    def _dcp_page_factor(device_pool, page_size: int) -> int:
        """Widened controller pages per device page: dcp_size when the device
        pool pages at page_size // dcp_size, else 1."""
        device_page = getattr(device_pool, "page_size", page_size) or page_size
        if device_page >= page_size:
            return 1
        assert page_size % device_page == 0, (page_size, device_page)
        return page_size // device_page

    def _partition_draft_pools(self, device_pool) -> tuple[tuple, tuple]:
        """Split draft pools into those sharing device_pool's widened page
        indexing (same dim-0 page count, or non-DCP) vs unsharded DCP draft
        pools that hold dcp_size token pages per widened page."""
        if self._dcp_pages <= 1 or not self.draft_pools:
            return self.draft_pools, ()
        target_tensors = page_major_tensors(device_pool)
        target_pages = target_tensors[0].shape[0] if target_tensors else None
        sharded = []
        unsharded = []
        for pool in self.draft_pools:
            tensors = page_major_tensors(pool)
            if (
                target_pages is not None
                and tensors
                and tensors[0].shape[0] == target_pages
            ):
                sharded.append(pool)
            else:
                unsharded.append(pool)
        return tuple(sharded), tuple(unsharded)

    def _draft_pages(self, pages: List[int]) -> List[int]:
        """Widened page ids -> the draft's token page ids, in order."""
        f = self._dcp_pages
        return [page * f + j for page in pages for j in range(f)]

    def _init_pages(
        self,
        device_pool,
        *,
        host_to_device_ratio: float,
        host_size: int,
        page_size: int,
        pin_memory: bool,
        device: str,
        pool_label: str,
        sync_fixed_size: bool = False,
        host_tokens: Optional[int] = None,
    ) -> None:
        # The engine owns the host storage, so skip the base allocator setup
        # but retain its sizing and host-memory admission check.
        self.device_pool = device_pool
        self.pool_label = pool_label
        self.page_size = page_size
        self.layout = TPU_DMA_LAYOUT
        self.pin_memory = pin_memory
        self.device = device

        self.size_per_token = self.get_size_per_token()
        use_compress = _should_compress_tpu_dma_pool(self.io_backend, pool_label)
        slot_ratio = _validated_compress_slot_ratio() if use_compress else 1.0
        if use_compress and self.size_per_token > 0:
            self.effective_size_per_token = max(
                1, int(self.size_per_token * slot_ratio)
            )
        else:
            self.effective_size_per_token = self.size_per_token

        # Controller (widened) tokens the device pool holds.
        device_tokens = device_pool.size * self._dcp_pages
        if host_tokens is not None:
            self.page_num = max(
                1, (int(host_tokens) + self.page_size - 1) // self.page_size
            )
            self.size = self.page_num * self.page_size
        else:
            if host_size > 0 or sync_fixed_size:
                local_tokens = (
                    int(host_size * 1e9 // self.effective_size_per_token)
                    if self.effective_size_per_token > 0 and host_size > 0
                    else sys.maxsize
                )
                synced = sync_fixed_hicache_size(local_tokens, max(host_size, 1))
                if synced == sys.maxsize:
                    synced = int(round(device_tokens * host_to_device_ratio))
                self.size = synced
            else:
                self.size = int(round(device_tokens * host_to_device_ratio))
            # Align the pool up to a whole number of pages.
            self.page_num = self.size // self.page_size + 1
            self.size = self.page_num * self.page_size
        self._device_page_translator: Optional[Callable[[List[int]], List[int]]] = None
        self._host_page_translator: Optional[Callable[[List[int]], List[int]]] = None

        if self.size <= device_tokens:
            logger.warning(
                "HiCache %s host pool (%d tokens) is smaller than the device "
                "pool (%d tokens); L2 cache effectiveness is reduced. "
                "Consider increasing --hicache-ratio (or --hicache-size) for "
                "higher L2 cache hit rate.",
                pool_label,
                self.size,
                device_tokens,
            )

        if use_compress and self.size_per_token > 0:
            requested_bytes = _compressed_pool_physical_budget(
                self.page_num,
                self.size_per_token * self.page_size,
                self.effective_size_per_token * self.page_size,
            )
        else:
            requested_bytes = self.size * self.size_per_token
        _, available_bytes = host_memory_preflight([requested_bytes])
        if requested_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory available. Requesting "
                f"{requested_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free. Please reduce the "
                f"size of the hierarchical cache."
            )
        if use_compress:
            logger.info(
                "Allocating compressed %s hierarchical KV host pool: %d tokens "
                "(%d logical pages, %.2f GB raw equiv), %.2f GB physical host "
                "budget (slot_ratio=%.3f).",
                pool_label,
                self.size,
                self.page_num,
                (self.size * self.size_per_token) / 1e9,
                requested_bytes / 1e9,
                slot_ratio,
            )
        else:
            logger.info(
                "Allocating %s hierarchical KV host pool: %d tokens, %.2f GB host memory.",
                pool_label,
                self.size,
                requested_bytes / 1e9,
            )

        sharded_drafts, unsharded_drafts = self._partition_draft_pools(device_pool)
        self.draft_transfer = None
        if use_compress:

            def _raw_page_bytes(pool) -> int:
                return sum(
                    int(np.prod(t.shape[1:])) * t.element_size()
                    for t in page_major_tensors(pool)
                )

            target_raw = _raw_page_bytes(device_pool) + sum(
                _raw_page_bytes(p) for p in sharded_drafts
            )
            draft_raw = self._dcp_pages * sum(
                _raw_page_bytes(p) for p in unsharded_drafts
            )
            total_raw = target_raw + draft_raw
            if unsharded_drafts and total_raw > 0:
                draft_budget = int(requested_bytes * (draft_raw / total_raw))
                target_budget = max(0, requested_bytes - draft_budget)
            else:
                draft_budget = 0
                target_budget = requested_bytes

            if unsharded_drafts:
                self.draft_transfer = create_tpu_dma_kv_transfer(
                    self.io_backend,
                    unsharded_drafts[0],
                    self.page_num * self._dcp_pages,
                    draft_pools=unsharded_drafts[1:],
                    compress=True,
                    physical_budget_bytes=draft_budget,
                    pool_label=f"{pool_label}_draft",
                )
            self.transfer = create_tpu_dma_kv_transfer(
                self.io_backend,
                device_pool,
                self.page_num,
                draft_pools=sharded_drafts,
                compress=True,
                physical_budget_bytes=target_budget,
                pool_label=pool_label,
            )
        else:
            if unsharded_drafts:
                # An unsharded draft page is not the target's widened page: give it
                # an engine of its own over dcp_size host pages per target host page.
                self.draft_transfer = create_tpu_dma_kv_transfer(
                    self.io_backend,
                    unsharded_drafts[0],
                    self.page_num * self._dcp_pages,
                    draft_pools=unsharded_drafts[1:],
                    compress=False,
                )
            self.transfer = create_tpu_dma_kv_transfer(
                self.io_backend,
                device_pool,
                self.page_num,
                draft_pools=sharded_drafts,
                compress=False,
            )

        self.lock = threading.RLock()
        self.clear(_reset_transfer=False)

    def set_page_translators(
        self,
        *,
        host: Optional[Callable[[List[int]], List[int]]] = None,
        device: Optional[Callable[[List[int]], List[int]]] = None,
    ) -> None:
        if host is not None:
            self._host_page_translator = host
        if device is not None:
            self._device_page_translator = device

    # ------------------------------------------------------------------ #
    # Sizing
    # ------------------------------------------------------------------ #

    def get_size_per_token(self) -> int:
        """Host bytes per cached token = device page bytes / page_size.

        Uses the *real* (padded) page byte size of every page-major tensor so
        the host_size GB budget matches the engine's actual per-page allocation,
        not the logical ``2 * head_num * head_dim`` lower bound.
        """

        def pool_page_bytes(pool) -> int:
            return sum(
                int(np.prod(t.shape[1:])) * t.element_size()
                for t in page_major_tensors(pool)
            )

        sharded_drafts, unsharded_drafts = self._partition_draft_pools(self.device_pool)
        f = self._dcp_pages
        page_bytes = (
            pool_page_bytes(self.device_pool)
            + sum(pool_page_bytes(pool) for pool in sharded_drafts)
            + f * sum(pool_page_bytes(pool) for pool in unsharded_drafts)
        )
        return page_bytes // self.page_size

    def init_kv_buffer(self):
        # The engine owns host memory; there is no torch host buffer.
        return None

    # ------------------------------------------------------------------ #
    # Page-granular allocation (token-addressed interface)
    # ------------------------------------------------------------------ #

    def clear(self, *, _reset_transfer: bool = True) -> None:
        with self.lock:
            discard_host_page_metadata(self)
            # Sorted, coalesced free intervals of host *pages* in [0, page_num).
            self.free_pages = _ContiguousFreePagePool(self.page_num)
            if _reset_transfer:
                for attr in ("transfer", "draft_transfer"):
                    engine = getattr(self, attr, None)
                    if engine is not None:
                        clear_fn = getattr(engine, "clear", None)
                        if clear_fn is not None:
                            clear_fn()

    def available_size(self) -> int:
        return len(self.free_pages) * self.page_size

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        """Allocate ``need_size`` token slots as whole pages.

        Returns page-aligned token indices (int64) so ``// page_size`` yields
        exact engine page ids, or ``None`` if the pool is full.
        """
        assert need_size % self.page_size == 0, (
            "host alloc size must be a multiple of page_size"
        )
        num_pages = need_size // self.page_size
        if num_pages == 0:
            return torch.empty(0, dtype=torch.int64)
        with self.lock:
            runs = self.free_pages.pop_runs(num_pages)
        if runs is None:
            return None
        ps = self.page_size
        if len(runs) == 1:
            start, end = runs[0]
            return torch.arange(start * ps, end * ps, dtype=torch.int64)
        return torch.cat(
            [
                torch.arange(start * ps, end * ps, dtype=torch.int64)
                for start, end in runs
            ]
        )

    def free(self, indices: torch.Tensor) -> int:
        if indices.numel() == 0:
            return 0
        page_ids = torch.unique(indices.cpu() // self.page_size).tolist()
        with self.lock:
            discard_host_page_metadata(self, page_ids)
            transfer = getattr(self, "transfer", None)
            draft_transfer = getattr(self, "draft_transfer", None)
            if transfer is not None or draft_transfer is not None:
                host_pages = (
                    self._host_page_translator(page_ids)
                    if self._host_page_translator is not None
                    else page_ids
                )
                if transfer is not None:
                    free_fn = getattr(transfer, "free", None)
                    if free_fn is not None:
                        free_fn(host_pages)
                if draft_transfer is not None:
                    free_fn = getattr(draft_transfer, "free", None)
                    if free_fn is not None:
                        free_fn(self._draft_pages(host_pages))
            self.free_pages.push_pages(page_ids)
        return len(indices)

    def destroy(self) -> None:
        if not getattr(self, "_destroyed", False):
            for attr in ("transfer", "draft_transfer"):
                engine = getattr(self, attr, None)
                if engine is not None:
                    destroy_fn = getattr(engine, "destroy", None)
                    if destroy_fn is not None:
                        destroy_fn()
        super().destroy()

    # ------------------------------------------------------------------ #
    # Transfer (token indices -> engine page ids)
    # ------------------------------------------------------------------ #

    def _to_page_ids(self, token_indices: torch.Tensor) -> List[int]:
        """Whole-page token runs -> page ids, one per page, order preserved."""
        # Indices are host-resident (the transfer path runs with
        # SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=1), so
        # this is a pure host slice+divide. Take the first token of each
        # page-sized run; the runs are page-aligned and contiguous within a page
        # by construction (see ``alloc``).
        return (token_indices[:: self.page_size] // self.page_size).tolist()

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> TransferEvent:
        """D2H for all layers in one engine call; returns its future-event."""
        if host_indices.numel() == 0 or device_indices.numel() == 0:
            return NOOP_EVENT
        device_pages = self._to_page_ids(device_indices)
        host_pages = self._to_page_ids(host_indices)
        discard_host_page_metadata(self, host_pages)
        if self._device_page_translator is not None:
            device_pages = self._device_page_translator(device_pages)
        if self._host_page_translator is not None:
            host_pages = self._host_page_translator(host_pages)
        event = self.transfer.backup(device_pages, host_pages)
        if self.draft_transfer is None:
            return event
        draft = self.draft_transfer.backup(
            self._draft_pages(device_pages), self._draft_pages(host_pages)
        )
        return CombinedFutureEvent((event, draft))

    def load_all_layer(
        self, device_pool, host_indices, device_indices
    ) -> TransferEvent:
        """H2D for all layers in one engine call; returns its future-event."""
        if host_indices.numel() == 0 or device_indices.numel() == 0:
            return NOOP_EVENT
        host_pages = self._to_page_ids(host_indices)
        device_pages = self._to_page_ids(device_indices)
        if self._host_page_translator is not None:
            host_pages = self._host_page_translator(host_pages)
        if self._device_page_translator is not None:
            device_pages = self._device_page_translator(device_pages)
        event = self.transfer.load(host_pages, device_pages)
        if self.draft_transfer is None:
            return event
        draft = self.draft_transfer.load(
            self._draft_pages(host_pages), self._draft_pages(device_pages)
        )
        return CombinedFutureEvent((event, draft))

    def load_to_device_per_layer(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ) -> None:
        # The TPU controllers issue a single all-layer ``load_all_layer``;
        # the per-layer path must never be reached on this pool.
        raise NotImplementedError(
            "TpuDMAHostKVPool uses all-layer loads via load_all_layer(); "
            "load_to_device_per_layer should not be called on this path."
        )

    # ------------------------------------------------------------------ #
    # L3 storage seams (not yet supported on TPU)
    # ------------------------------------------------------------------ #

    def get_data_page(self, index, flat: bool = True):
        raise NotImplementedError(
            f"L3 storage is not supported on --hicache-io-backend {self.io_backend}"
        )

    def get_dummy_flat_data_page(self):
        raise NotImplementedError(
            f"L3 storage is not supported on --hicache-io-backend {self.io_backend}"
        )

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        raise NotImplementedError(
            f"L3 storage is not supported on --hicache-io-backend {self.io_backend}"
        )


@functools.cache
def tpu_dma_host_kv_pool_cls(io_backend: str) -> type[TpuDMAHostKVPool]:
    """The ``TpuDMAHostKVPool`` class whose instances copy with ``io_backend``."""
    canonical = canonical_tpu_dma_hicache_backend(io_backend)
    if canonical == TpuDMAHostKVPool.io_backend:
        return TpuDMAHostKVPool
    return type(
        f"TpuDMAHostKVPool[{canonical}]",
        (TpuDMAHostKVPool,),
        {"io_backend": canonical},
    )


class TpuDMAMambaPoolHost(TpuDMAHostKVPool):
    """Host store for recurrent-state (GDN/KDA) slots, copied by the DMA engine.

    ``TpuMambaPool`` keeps one ``[state_slots, ...]`` tensor per layer and state
    kind, so a slot is one row of each: the engine moves it as a page of one row.
    """

    def __init__(
        self,
        device_pool,
        host_to_device_ratio: float,
        host_size: int,
        *,
        allocator_type: str = "default",
        layout: str = TPU_DMA_LAYOUT,
        sync_fixed_size: bool = False,
    ):
        del allocator_type, layout
        self.num_mamba_layers = device_pool.num_mamba_layers
        self.draft_pools = ()
        self._init_pages(
            device_pool,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=1,
            pin_memory=False,
            device="cpu",
            pool_label="mamba",
            sync_fixed_size=sync_fixed_size,
        )


def tpu_dma_mamba_pool_host_cls(io_backend: str) -> type[TpuDMAMambaPoolHost]:
    """The ``TpuDMAMambaPoolHost`` class whose instances copy with ``io_backend``."""
    canonical = canonical_tpu_dma_hicache_backend(io_backend)
    if canonical == TpuDMAMambaPoolHost.io_backend:
        return TpuDMAMambaPoolHost
    return type(
        f"TpuDMAMambaPoolHost[{canonical}]",
        (TpuDMAMambaPoolHost,),
        {"io_backend": canonical},
    )


def unified_hicache_swa_share(num_swa_groups: int) -> float:
    """SWA's share of the unified host arena: the env override, or the share that
    keeps the device's window-to-full token ratio.

    An SWA logical page takes ``num_swa_groups`` physical pages and a full one
    takes one, so holding ``r`` window tokens per full token needs the byte share
    ``g * r / (1 + g * r)``; the split native host pools keep ``r`` by sizing
    each pool from its device bytes.
    """
    share = tpu_envs.SGLANG_TPU_UNIFIED_HICACHE_SWA_SHARE.get()
    if share is not None:
        return share
    ratio = get_schedule().swa_full_tokens_ratio
    return num_swa_groups * ratio / (1 + num_swa_groups * ratio)


@dataclass
class _UnifiedHostSide:
    pages_per_logical: int
    reclaim_priority: int = 0
    max_share: Optional[float] = None
    live_pages: set[int] = field(default_factory=set)


class _SharedUnifiedDMAHostState:
    """Shared host page arena and single DMA engine for ``TpuUnifiedSWAKVPool``."""

    def __init__(
        self,
        *,
        io_backend: str,
        unified_pool: TpuUnifiedSWAKVPool,
        host_to_device_ratio: float,
        host_size: float,
        page_size: int,
    ):
        self.io_backend = io_backend
        self.page_size = page_size
        self.num_swa_groups = unified_pool.layout.num_swa_groups
        backing = unified_pool.kv_pool
        self.bytes_per_page = sum(buf[0].nbytes for buf in backing.page_buffers())
        if self.bytes_per_page % page_size != 0:
            raise ValueError(
                f"Unified host page bytes ({self.bytes_per_page}) must be "
                f"divisible by page_size ({page_size})."
            )
        self.full_size_per_token = self.bytes_per_page // page_size
        use_compress = _should_compress_tpu_dma_pool(io_backend, "unified")
        slot_ratio = _validated_compress_slot_ratio() if use_compress else 1.0
        if use_compress and self.full_size_per_token > 0:
            effective_full_size_per_token = max(
                1, int(self.full_size_per_token * slot_ratio)
            )
            effective_bytes_per_page = effective_full_size_per_token * page_size
        else:
            effective_full_size_per_token = self.full_size_per_token
            effective_bytes_per_page = self.bytes_per_page

        if host_size > 0:
            tokens = sync_fixed_hicache_size(
                int(host_size * 1e9 // effective_full_size_per_token), host_size
            )
        else:
            tokens = int(unified_pool.size * host_to_device_ratio)
        self.page_num = tokens // page_size + 1
        if self.page_num < self.num_swa_groups:
            raise ValueError(
                f"Unified host KV pool ({self.page_num} physical pages) must fit "
                f"at least one SWA page ({self.num_swa_groups} physical pages)."
            )

        full_tokens = self.page_num * page_size
        if full_tokens <= unified_pool.size:
            logger.warning(
                "HiCache unified host pool (%d tokens) is smaller than the device "
                "pool (%d tokens); L2 cache effectiveness is reduced. "
                "Consider increasing --hicache-ratio (or --hicache-size) for "
                "higher L2 cache hit rate.",
                full_tokens,
                unified_pool.size,
            )

        if use_compress and self.bytes_per_page > 0:
            requested_bytes = _compressed_pool_physical_budget(
                self.page_num, self.bytes_per_page, effective_bytes_per_page
            )
        else:
            requested_bytes = self.page_num * self.bytes_per_page
        _, available_bytes = host_memory_preflight([requested_bytes])
        if requested_bytes > available_bytes:
            raise ValueError(
                f"Not enough host memory available. Requesting "
                f"{requested_bytes / 1e9:.2f} GB but only have "
                f"{available_bytes / 1e9:.2f} GB free. Please reduce the "
                f"size of the hierarchical cache."
            )
        if use_compress:
            logger.info(
                "Allocating compressed unified (%s) hierarchical KV host pool: "
                "%d physical pages (%d full-equiv tokens, %.2f GB raw equiv), "
                "%.2f GB physical host budget (slot_ratio=%.3f).",
                io_backend,
                self.page_num,
                full_tokens,
                (self.page_num * self.bytes_per_page) / 1e9,
                requested_bytes / 1e9,
                slot_ratio,
            )
            self.transfer = create_tpu_dma_kv_transfer(
                io_backend,
                backing,
                self.page_num,
                compress=True,
                physical_budget_bytes=requested_bytes,
                pool_label="unified",
            )
        else:
            logger.info(
                "Allocating unified (%s) hierarchical KV host pool: %d physical pages "
                "(%d full-equiv tokens), %.2f GB host memory.",
                io_backend,
                self.page_num,
                full_tokens,
                requested_bytes / 1e9,
            )
            self.transfer = create_tpu_dma_kv_transfer(
                io_backend, backing, self.page_num, compress=False
            )
        self.lock = threading.RLock()
        self.free_pages = _ContiguousFreePagePool(self.page_num)
        self._compact_swa_free: deque[int] = deque(
            range(self.page_num // self.num_swa_groups)
        )
        self._host_to_compact_swa: dict[int, int] = {}
        self.swa_group_pages = torch.zeros(
            (max(0, self.num_swa_groups - 1), self.page_num), dtype=torch.int32
        )
        self.sides: dict[str, _UnifiedHostSide] = {}
        self.users = 0
        self.destroyed = False

    def register_side(
        self,
        label: str,
        pages_per_logical: int,
        *,
        reclaim_priority: int = 0,
        max_share: Optional[float] = None,
    ) -> None:
        with self.lock:
            self.sides[label] = _UnifiedHostSide(
                pages_per_logical=pages_per_logical,
                reclaim_priority=reclaim_priority,
                max_share=max_share,
            )
            self.users += 1

    def release(self) -> None:
        with self.lock:
            self.users = max(0, self.users - 1)
            if self.users > 0 or self.destroyed:
                return
            self.destroyed = True
            destroy_fn = getattr(self.transfer, "destroy", None)
        if destroy_fn is not None:
            destroy_fn()

    def acquire_layout(self) -> None:
        return None

    def release_layout(self, finish_event=None, transfer_key=None) -> None:
        return None

    def total_bytes(self) -> int:
        return self.page_num * self.bytes_per_page

    def free_bytes(self) -> int:
        with self.lock:
            return len(self.free_pages) * self.bytes_per_page

    def used_bytes(self, label: str) -> int:
        with self.lock:
            side = self.sides[label]
            return len(side.live_pages) * side.pages_per_logical * self.bytes_per_page

    def available_tokens(self, label: str) -> int:
        with self.lock:
            pages = len(self.free_pages) // self.sides[label].pages_per_logical
            return pages * self.page_size

    def live_tokens(self, label: str) -> int:
        with self.lock:
            return len(self.sides[label].live_pages) * self.page_size

    def _required_physical_pages(
        self, requests: Sequence[tuple[str, int]]
    ) -> tuple[list[int], int]:
        logical_counts: list[int] = []
        total_phys = 0
        for label, need_size in requests:
            assert need_size >= 0 and need_size % self.page_size == 0, (
                f"host alloc size must be a non-negative multiple of page_size, got {need_size}"
            )
            num_logical = need_size // self.page_size
            logical_counts.append(num_logical)
            total_phys += num_logical * self.sides[label].pages_per_logical
        return logical_counts, total_phys

    def can_fit_many_then(
        self,
        requests: Sequence[tuple[str, int]],
        following_requests: Sequence[tuple[str, int]],
        *,
        empty: bool = False,
    ) -> bool:
        with self.lock:
            _, first_phys = self._required_physical_pages(requests)
            _, next_phys = self._required_physical_pages(following_requests)
            avail = self.page_num if empty else len(self.free_pages)
            return first_phys + next_phys <= avail

    def alloc_many(
        self, requests: Sequence[tuple[str, int]]
    ) -> Optional[list[torch.Tensor]]:
        with self.lock:
            logical_counts, total_phys = self._required_physical_pages(requests)
            if total_phys > len(self.free_pages):
                return None
            offsets = torch.arange(self.page_size, dtype=torch.int64)
            out: list[torch.Tensor] = []
            for (label, _), num_logical in zip(requests, logical_counts, strict=True):
                if num_logical == 0:
                    out.append(torch.empty(0, dtype=torch.int64))
                    continue
                side = self.sides[label]
                if side.pages_per_logical > 1:
                    step = side.pages_per_logical
                    # Allocate each logical SWA page's primary and companion
                    # physical pages together so ``_expand_pages`` interleaves
                    # them into one contiguous physical run for DMA coalescing.
                    phys = self.free_pages.pop_pages(num_logical * step)
                    assert phys is not None
                    primaries = phys[::step]
                    companions = [
                        phys[i * step + 1 : (i + 1) * step] for i in range(num_logical)
                    ]
                    comp_tensor = torch.tensor(companions, dtype=torch.int32).T
                    self.swa_group_pages[:, primaries] = comp_tensor
                    for pid in primaries:
                        self._host_to_compact_swa[pid] = (
                            self._compact_swa_free.popleft()
                        )
                else:
                    primaries = self.free_pages.pop_pages(num_logical)
                    assert primaries is not None
                side.live_pages.update(primaries)
                page_ids = torch.tensor(primaries, dtype=torch.int64)
                out.append((page_ids[:, None] * self.page_size + offsets).reshape(-1))
            return out

    def translate_swa_host_pages(self, page_ids: List[int]) -> List[int]:
        with self.lock:
            return [self._host_to_compact_swa[pid] for pid in page_ids]

    def alloc(self, label: str, need_size: int) -> Optional[torch.Tensor]:
        res = self.alloc_many(((label, need_size),))
        return None if res is None else res[0]

    def free(self, label: str, indices: torch.Tensor) -> int:
        if indices.numel() == 0:
            return 0
        page_ids = torch.unique(indices.cpu() // self.page_size).tolist()
        with self.lock:
            side = self.sides[label]
            freed: list[int] = []
            for pid in page_ids:
                side.live_pages.remove(pid)
                freed.append(pid)
                if side.pages_per_logical > 1:
                    freed.extend(self.swa_group_pages[:, pid].tolist())
                    self.swa_group_pages[:, pid] = 0
                    cid = self._host_to_compact_swa.pop(pid, None)
                    if cid is not None:
                        self._compact_swa_free.append(cid)
            free_fn = getattr(self.transfer, "free", None)
            if free_fn is not None and freed:
                free_fn(freed)
            self.free_pages.push_pages(freed)
        return len(indices)

    def clear(self, label: str) -> None:
        with self.lock:
            side = self.sides[label]
            freed: list[int] = []
            for pid in sorted(side.live_pages):
                freed.append(pid)
                if side.pages_per_logical > 1:
                    freed.extend(self.swa_group_pages[:, pid].tolist())
                    self.swa_group_pages[:, pid] = 0
                    cid = self._host_to_compact_swa.pop(pid, None)
                    if cid is not None:
                        self._compact_swa_free.append(cid)
            side.live_pages.clear()
            if all(not s.live_pages for s in self.sides.values()):
                clear_fn = getattr(self.transfer, "clear", None)
                if clear_fn is not None:
                    clear_fn()
                self.free_pages.reset(self.page_num)
                self._host_to_compact_swa.clear()
                self._compact_swa_free = deque(
                    range(self.page_num // self.num_swa_groups)
                )
            elif freed:
                free_fn = getattr(self.transfer, "free", None)
                if free_fn is not None:
                    free_fn(freed)
                self.free_pages.push_pages(freed)


class TpuDMAUnifiedHostKVPool(TpuDMAHostKVPool):
    """Full- or SWA-side host KV endpoint sharing one TPU DMA host page arena."""

    def __init__(
        self,
        unified_pool: TpuUnifiedSWAKVPool,
        state: _SharedUnifiedDMAHostState,
        *,
        is_swa: bool,
        pool_label: str,
    ):
        self.io_backend = state.io_backend
        self.device_pool = unified_pool
        self.draft_pools = ()
        self._unified_pool = unified_pool
        self._is_swa = is_swa
        self._pages_per_logical = unified_pool.layout.num_swa_groups if is_swa else 1
        self.pool_label = pool_label
        self.page_size = state.page_size
        self.layout = TPU_DMA_LAYOUT
        self.pin_memory = False
        self.device = "cpu"
        self.dtype = unified_pool.kv_pool.store_dtype
        self.start_layer = 0
        self.layer_num = (
            unified_pool.swa.num_layers if is_swa else unified_pool.full.num_layers
        )
        self.end_layer = self.layer_num

        swa_share = (
            unified_hicache_swa_share(self._pages_per_logical) if is_swa else 0.0
        )
        state.register_side(
            pool_label,
            self._pages_per_logical,
            reclaim_priority=1 if swa_share > 0.0 else 0,
            max_share=swa_share if 0.0 < swa_share < 1.0 else None,
        )
        self._state = state
        self.transfer = state.transfer
        self.lock = state.lock
        self.size_per_token = state.full_size_per_token * self._pages_per_logical
        self.page_num = state.page_num // self._pages_per_logical
        self.size = self.page_num * self.page_size
        self._released = False

    def get_size_per_token(self) -> int:
        return self.size_per_token

    @classmethod
    def build_pair(
        cls,
        unified_pool: TpuUnifiedSWAKVPool,
        *,
        io_backend: str,
        host_to_device_ratio: float,
        host_size: float,
        page_size: int,
    ) -> tuple[TpuDMAUnifiedHostKVPool, TpuDMAUnifiedHostKVPool]:
        state = _SharedUnifiedDMAHostState(
            io_backend=io_backend,
            unified_pool=unified_pool,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
        )
        return (
            cls(unified_pool, state, is_swa=False, pool_label="full"),
            cls(unified_pool, state, is_swa=True, pool_label="swa"),
        )

    @property
    def shared_allocation_domain(self) -> _SharedUnifiedDMAHostState:
        return self._state

    def live_tokens(self) -> int:
        return self._state.live_tokens(self.pool_label)

    def available_size(self) -> int:
        return self._state.available_tokens(self.pool_label)

    def clear(self) -> None:
        with self.lock:
            discard_host_page_metadata(self)
            self._state.clear(self.pool_label)

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        return self._state.alloc(self.pool_label, need_size)

    def free(self, indices: torch.Tensor) -> int:
        with self.lock:
            discard_host_page_metadata(self, self._to_page_ids(indices))
            return self._state.free(self.pool_label, indices)

    def destroy(self) -> None:
        if not self._released:
            self._released = True
            self._state.release()
        HostKVCache.destroy(self)

    def bind_draft_swa_sidecar(self, draft_swa_host_pool: HostKVCache) -> None:
        if not self._is_swa:
            return
        if not isinstance(draft_swa_host_pool, TpuDMAHostKVPool):
            raise TypeError(
                "Unified SWA draft sidecar host pool must be a TpuDMAHostKVPool, "
                f"got {type(draft_swa_host_pool).__name__}."
            )
        host_tr = (
            self._state.translate_swa_host_pages
            if self._pages_per_logical > 1
            else None
        )
        sidecar = self._unified_pool.draft_swa_sidecar
        dev_tr = sidecar.translate_page_list if sidecar is not None else None
        draft_swa_host_pool.set_page_translators(host=host_tr, device=dev_tr)

    def _expand_pages(
        self, token_indices: torch.Tensor, group_pages: Optional[torch.Tensor]
    ) -> List[int]:
        primaries = (token_indices[:: self.page_size].cpu() // self.page_size).to(
            torch.long
        )
        if not self._is_swa or group_pages is None or group_pages.shape[0] == 0:
            return primaries.tolist()
        companions = group_pages[:, primaries].to(torch.long)
        expanded = torch.cat([primaries.unsqueeze(0), companions], dim=0)
        return expanded.T.reshape(-1).tolist()

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ) -> TransferEvent:
        if host_indices.numel() == 0 or device_indices.numel() == 0:
            return NOOP_EVENT
        device_pages = self._expand_pages(
            device_indices, self._unified_pool.swa_group_pages
        )
        host_pages = self._expand_pages(host_indices, self._state.swa_group_pages)
        discard_host_page_metadata(self, self._to_page_ids(host_indices))
        return self.transfer.backup(device_pages, host_pages)

    def load_all_layer(
        self, device_pool, host_indices, device_indices
    ) -> TransferEvent:
        if host_indices.numel() == 0 or device_indices.numel() == 0:
            return NOOP_EVENT
        host_pages = self._expand_pages(host_indices, self._state.swa_group_pages)
        device_pages = self._expand_pages(
            device_indices, self._unified_pool.swa_group_pages
        )
        return self.transfer.load(host_pages, device_pages)


def _unified_swa_layer_mappings(
    kvcache: TpuUnifiedSWAKVPool,
) -> tuple[dict[int, int], dict[int, int]]:
    full = {
        gid - kvcache.start_layer: lid
        for gid, (lid, is_swa) in kvcache.layers_mapping.items()
        if not is_swa
    }
    swa = {
        gid - kvcache.start_layer: lid
        for gid, (lid, is_swa) in kvcache.layers_mapping.items()
        if is_swa
    }
    return full, swa


def _evict_swa_for_device_alloc(cache, required_size: int) -> None:
    available_size = cache.token_to_kv_pool_allocator.swa_available_size()
    shortfall = max(0, required_size - available_size)
    if shortfall > 0:
        cache.evict(
            EvictParams(window_num_tokens={BaseSWAKVPool.WINDOW_SUB_POOL: shortfall})
        )


class _TpuUnifiedSwaStrategy(StackStrategy):
    def matches(self, kvcache, components) -> bool:
        pd_hicache = sys.modules.get("sglang_tpu.pd_decode_swa_hicache")
        if pd_hicache is not None and pd_hicache.is_building_full_only_host_cache():
            return False
        return isinstance(kvcache, TpuUnifiedSWAKVPool) and components == {
            ComponentType.FULL,
            ComponentType.SWA,
        }

    def build(
        self,
        *,
        cache,
        kvcache,
        params,
        server_args,
        load_cache_event,
        storage_backend=None,
        storage_backend_extra_config=None,
        prefetch_threshold=256,
        model_name=None,
        enable_storage_metrics=False,
    ):
        if params.mtp_draft_device_pools:
            raise NotImplementedError(
                "MTP draft KV offload is not supported on TpuUnifiedSWAKVPool."
            )
        if storage_backend is not None:
            raise ValueError(
                "TpuUnifiedSWAKVPool does not support L3 storage "
                f"(--hicache-storage-backend={storage_backend!r})."
            )
        memory = get_memory()
        if not is_tpu_dma_hicache_backend(memory.hicache_io_backend):
            raise ValueError(
                "TpuUnifiedSWAKVPool with --enable-hierarchical-cache requires "
                "a TPU DMA --hicache-io-backend (e.g. 'tpu-sync'), got "
                f"{memory.hicache_io_backend!r}."
            )
        full_layer_mapping, swa_layer_mapping = _unified_swa_layer_mappings(kvcache)
        transfer_layer_id_max = (
            max(full_layer_mapping.keys() | swa_layer_mapping.keys()) + 1
        )
        kv_host_pool, swa_host_pool = TpuDMAUnifiedHostKVPool.build_pair(
            kvcache,
            io_backend=memory.hicache_io_backend,
            host_to_device_ratio=memory.hicache_ratio,
            host_size=memory.hicache_size,
            page_size=params.page_size,
        )
        swa_alloc = params.token_to_kv_pool_allocator.swa_attn_allocator
        host_pool_group = HostPoolGroup(
            [
                build_pool_entry(
                    name=PoolName.KV,
                    host_pool=kv_host_pool,
                    device_pool=kvcache,
                    layer_mapping=full_layer_mapping,
                    transfer_layer_id_max=transfer_layer_id_max,
                    is_anchor=True,
                    host_evict_fn=lambda n: cache.evict_host(n, ComponentType.FULL),
                ),
                build_pool_entry(
                    name=PoolName.SWA,
                    host_pool=swa_host_pool,
                    device_pool=kvcache,
                    layer_mapping=swa_layer_mapping,
                    transfer_layer_id_max=transfer_layer_id_max,
                    host_evict_fn=lambda n: cache.evict_host(n, ComponentType.SWA),
                    device_evict_fn=lambda n: _evict_swa_for_device_alloc(cache, n),
                    device_alloc_fn=swa_alloc.alloc,
                    device_free_fn=swa_alloc.free,
                ),
            ]
        )
        cache_controller = HybridCacheController.create_for_backend(
            params.token_to_kv_pool_allocator,
            host_pool_group,
            params.page_size,
            params.tp_cache_group,
            load_cache_event=load_cache_event,
            attn_cp_group=params.attn_cp_cache_group,
            attn_tp_group=params.attn_tp_cache_group,
            pp_group=params.pp_cache_group,
            write_policy=memory.hicache_write_policy,
            io_backend=memory.hicache_io_backend,
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            transfer_layer_id_max=transfer_layer_id_max,
            enable_storage_metrics=enable_storage_metrics,
            host_memory_mode=memory.hicache_host_memory_mode,
        )
        return StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={
                ComponentType.FULL: kv_host_pool,
                ComponentType.SWA: swa_host_pool,
            },
            pools_desc="Full + SWA (TPU Unified)",
        )


_TPU_UNIFIED_SWA_STRATEGY = _TpuUnifiedSwaStrategy()


def register_unified_hicache_strategy() -> None:
    """Register the TPU unified Full+SWA HiCache stack strategy and sizing entry."""
    register_sizeable_pool(TpuUnifiedSWAKVPool)
    register_stack_strategy(_TPU_UNIFIED_SWA_STRATEGY)
