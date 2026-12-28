# SPDX-License-Identifier: Apache-2.0
"""TPU paged memory allocator.

CPU-resident free-page bookkeeping.

Why CPU bookkeeping on TPU
--------------------------
PJRT compiles a fresh HLO graph for every unique tensor shape it sees.
The upstream allocator keeps ``self.free_pages`` as a device tensor
that shrinks by one entry every page-boundary allocation
(``self.free_pages = self.free_pages[num_new_pages:]``). The gather
``self.free_pages[start_new_pages]`` inside ``alloc_decode`` therefore
sees a different input shape every ``page_size`` decode tokens, which
triggers a ~25 ms TPU recompile per page boundary (~25% of long-decode
wall time at page_size=32).

This subclass keeps the free/release pools as host-resident **CPU torch
tensors** (adapted from the numpy-based CPU-resident allocator in
``sglang-jax``; ported to torch tensors for the torch_tpu backend).
``alloc_decode`` precomputes the
assigned page-IDs on CPU and ships a fixed-shape ``(bs,)`` tensor to the
device-side formula with a direct ``cpu_tensor.to(device)`` — no
``from_numpy`` round-trip. The compiled HLO graph has constant input
shapes regardless of how many pages have been consumed, so PJRT reuses
its cache.

The fix only affects the TPU subclass; the parent
:class:`PagedTokenToKVPoolAllocator` is unchanged for other backends.
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang_tpu._logging import get_logger
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_free_fence import HeldPages, get_kv_free_fence

logger = get_logger(__name__)

# Decode steps where no request starts a new page compute out_cache_loc as
# last_loc + 1 directly (skips ~8 tiny host torch ops). Identical values.
_ALLOC_DECODE_FAST_PATH = tpu_envs.SGLANG_TPU_ALLOC_DECODE_FAST_PATH.get()

# Multi-page allocations (>=4 pages, including 4-5 page SWA preallocs) take
# contiguous runs from the low end; 1-3 page allocations per call and decode
# steps pop from the high end in O(1) so small allocations never fragment
# low-end runs.
_MIN_CONTIGUOUS_PAGES = 4
_STAGED_MERGE_THRESHOLD = 64

# For decode pre-alloc and small extend batches (bs <= 32), write slots directly
# into out_indices using a cached [0..page_size-1] offset vector. This avoids
# allocating 12 O(total_tokens) int64 intermediates (at 600k tokens each temp is
# ~4.8 MiB, exceeding glibc M_MMAP_THRESHOLD and triggering 8-rank mmap/munmap
# storms on TP8 decode).
_ALLOC_EXTEND_SMALL_BS = 32
_PAGE_OFFSETS_CACHE: dict[tuple[int, torch.dtype], torch.Tensor] = {}

# In _try_pop_contiguous_pages fallback, switch from per-run Python slicing to
# vectorized gather/mask once the selected run count exceeds this threshold.
_CONTIGUOUS_VECTORIZE_RUN_THRESHOLD = 32


def _page_offsets(page_size: int, dtype: torch.dtype) -> torch.Tensor:
    key = (page_size, dtype)
    offsets = _PAGE_OFFSETS_CACHE.get(key)
    if offsets is None:
        offsets = torch.arange(page_size, dtype=dtype, device="cpu")
        _PAGE_OFFSETS_CACHE[key] = offsets
    return offsets


def alloc_extend_vectorized_cpu(
    prefix_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    last_loc: torch.Tensor,
    free_pages: torch.Tensor,
    out_indices: torch.Tensor,
    page_size: int,
) -> None:
    """Fill ``out_indices`` like ``alloc_extend_naive`` without a per-request loop.

    Each request contributes three contiguous runs of token slots: the rest of
    its current partial page (continuing from ``last_loc``), whole new pages,
    and a trailing partial page. All inputs are CPU tensors.

    Example with page_size=4, prefix_lens=[3, 0, 5], seq_lens=[9, 2, 8],
    last_loc=[22, -1, 48], and free_pages=[10, 27, 35, 42]:
      prefix_page_end = [4, 0, 8]
      num1 = [1, 0, 3]  # Continue the current page.
      num2 = [4, 0, 0]  # Fill whole new pages.
      num3 = [1, 2, 0]  # Fill a final partial new page.
    Request 0 gets [23, 40, 41, 42, 43, 108], request 1 gets [140, 141],
    and request 2 gets [49, 50, 51]. Free page 42 is unused.
    """
    bs = int(prefix_lens.numel())
    if bs == 0:
        return

    if bs <= _ALLOC_EXTEND_SMALL_BS and out_indices.is_contiguous():
        out_dtype = out_indices.dtype
        offsets = _page_offsets(page_size, out_dtype)
        free_pages_out = (
            free_pages if free_pages.dtype == out_dtype else free_pages.to(out_dtype)
        )
        prefix_list = prefix_lens.tolist()
        seq_list = seq_lens.tolist()
        last_loc_list = last_loc.tolist()
        pos = 0
        page_cursor = 0
        for p, s, ll in zip(prefix_list, seq_list, last_loc_list):
            ext = s - p
            if ext <= 0:
                continue
            rem_in_page = (-p) % page_size
            n1 = ext if ext < rem_in_page else rem_in_page
            if n1 > 0:
                torch.add(
                    offsets[:n1],
                    ll + 1,
                    out=out_indices[pos : pos + n1],
                )
                pos += n1
            rem = ext - n1
            n_full = rem // page_size
            if n_full > 0:
                full_tokens = n_full * page_size
                bases = (
                    free_pages_out[page_cursor : page_cursor + n_full]
                    .mul(page_size)
                    .unsqueeze(1)
                )
                torch.add(
                    bases,
                    offsets,
                    out=out_indices[pos : pos + full_tokens].view(n_full, page_size),
                )
                pos += full_tokens
                page_cursor += n_full
            n3 = rem - n_full * page_size
            if n3 > 0:
                base3 = int(free_pages_out[page_cursor]) * page_size
                torch.add(
                    offsets[:n3],
                    base3,
                    out=out_indices[pos : pos + n3],
                )
                pos += n3
                page_cursor += 1
        return

    prefix_lens = prefix_lens.to(torch.int64)
    seq_lens = seq_lens.to(torch.int64)
    last_loc = last_loc.to(torch.int64)
    free_pages = free_pages.to(torch.int64)

    extend_lens = seq_lens - prefix_lens
    total = int(extend_lens.sum())
    if total == 0:
        return

    prefix_page_end = (prefix_lens + page_size - 1) // page_size * page_size
    num1 = torch.minimum(seq_lens, prefix_page_end) - prefix_lens
    remaining = extend_lens - num1
    num2 = remaining // page_size * page_size
    num3 = remaining - num2
    num_new_pages = num2 // page_size + (num3 > 0).to(torch.int64)
    page_start = torch.cumsum(num_new_pages, 0) - num_new_pages

    # Segment k of request i (k = 0: partial current page, 1: full new pages,
    # 2: partial last page) covers ``seg_len[i, k]`` slots. Segments 0 and 2
    # each continue one page from a base slot; segment 1 spans several pages
    # that need not be contiguous, so its slots look their page up directly.
    seg_len = torch.stack([num1, num2, num3], dim=1)
    zeros = torch.zeros_like(num3)
    if free_pages.numel() > 0:
        last_page_idx = (page_start + num_new_pages - 1).clamp(
            min=0, max=free_pages.numel() - 1
        )
        last_page_base = torch.where(
            num3 > 0, free_pages[last_page_idx] * page_size, zeros
        )
    else:
        last_page_base = zeros
    seg_base = torch.stack([last_loc + 1, zeros, last_page_base], dim=1)

    seg_len_flat = seg_len.reshape(-1)
    seg_base_flat = seg_base.reshape(-1)
    seg_start = torch.cumsum(seg_len_flat, 0) - seg_len_flat
    within = torch.arange(total, dtype=torch.int64) - torch.repeat_interleave(
        seg_start, seg_len_flat, output_size=total
    )
    values = (
        torch.repeat_interleave(seg_base_flat, seg_len_flat, output_size=total) + within
    )
    seg_id = torch.repeat_interleave(
        torch.arange(seg_len_flat.numel(), dtype=torch.int64),
        seg_len_flat,
        output_size=total,
    )
    is_full_seg = seg_id % 3 == 1
    if bool(is_full_seg.any()):
        req_of_slot = seg_id // 3
        page_idx = (page_start[req_of_slot] + within // page_size).clamp(
            max=free_pages.numel() - 1
        )
        full_value = free_pages[page_idx] * page_size + within % page_size
        values = torch.where(is_full_seg, full_value, values)
    out_indices[:total] = values.to(out_indices.dtype)


class TpuPagedTokenToKVPoolAllocator(PagedTokenToKVPoolAllocator):
    # Set by the non-spec host-padding policy; wrapped allocators retain
    # their existing device-return contract.
    defer_decode_upload: bool = False
    extend_indices_on_host = True
    need_sort: bool = False
    # Unified shared-page allocators keep front-slice group allocation; plain
    # TPU paged allocators opt into contiguous sorting under HiCache so H2D
    # load_back DMAs coalesce into long runs even on single-host servers where
    # upstream passes need_sort=False.
    _allow_hicache_contiguous_sort: bool = True

    def clear(self) -> None:
        # Slot 0 is reserved as the dummy-padding page, so page IDs start at 1.
        self.free_pages = torch.arange(
            1, self.num_pages + 1, dtype=torch.int32, device="cpu"
        )
        # None outside a free_group_begin()/free_group_end() pair, as in the parent.
        self.free_group = None
        self.free_page_ids_group = []
        self.staged_pages: list[torch.Tensor] = []
        self.num_staged_pages = 0
        # The parent's PD reuse guard (set_reuse_guard_event) over staged pages.
        self._reuse_guard_event = None
        self._staged_guard_event = None
        # Pages freed while a forward was in flight; see kv_free_fence.py.
        if (
            getattr(self, "kv_free_fence", None) is not None
            and getattr(self, "held_pages", None) is not None
        ):
            get_kv_free_fence(self).clear_logical_frees(self)
        self.held_pages = HeldPages()
        # True while a page sits in free_pages, staged_pages or held_pages; a
        # second release would let a later allocation hand it to two owners.
        self.page_is_free = torch.ones(self.num_pages + 1, dtype=torch.bool)
        self.page_is_free[0] = False
        # Two-ended contiguous allocation relies on need_sort=True keeping free_pages sorted.
        # Upstream kv_cache_configurator only sets need_sort=True for PD modes,
        # which leaves single-host HiCache allocators unsorted and fragments H2D
        # DMA pages down to ~1 page/run under LRU churn. Enable sorting whenever
        # HiCache is active and contiguous allocation is requested.
        if (
            not self.need_sort
            and self._allow_hicache_contiguous_sort
            and tpu_envs.SGLANG_TPU_CONTIGUOUS_ALLOC.get()
        ):
            try:
                from sglang.srt.runtime_context import get_memory

                if get_memory().enable_hierarchical_cache:
                    self.need_sort = True
            except (ImportError, ValueError, RuntimeError, AttributeError):
                logger.debug(
                    "Runtime context unavailable while checking HiCache contiguous sort",
                    exc_info=True,
                )
        self._contiguous_alloc = (
            tpu_envs.SGLANG_TPU_CONTIGUOUS_ALLOC.get() and self.need_sort
        )

    def available_size(self):
        return super().available_size() + self.held_pages.num_pages * self.page_size

    def _maybe_coalesce_staged(self, num_pages: int) -> None:
        """Merge unguarded staged pages before a multi-page allocation only when
        enough pages are staged and the low end is not already contiguous."""
        if (
            not self._contiguous_alloc
            or num_pages < _MIN_CONTIGUOUS_PAGES
            or self._staged_guard_event is not None
            or self.num_staged_pages
            < max(_STAGED_MERGE_THRESHOLD, self.num_pages // 64)
        ):
            return
        if (
            len(self.free_pages) >= num_pages
            and int(self.free_pages[num_pages - 1]) - int(self.free_pages[0])
            == num_pages - 1
        ):
            return
        self.merge_and_sort_free()

    def _ensure_free_pages(self, num_pages: int) -> bool:
        """Make ``free_pages`` hold at least ``num_pages``, taking held pages
        when short."""
        fence = get_kv_free_fence(self)
        if fence is not None and not fence.in_forward_write_target:
            fence.stats.non_forward_allocs += 1
        if num_pages > len(self.free_pages):
            self.merge_and_sort_free()
        short = num_pages - len(self.free_pages)
        if short <= 0:
            return True
        if short > self.held_pages.num_pages:
            return False
        assert fence is not None
        if fence.in_forward_write_target:
            # Device compute runs in launch order, so this forward writes last.
            fence.stats.pages_borrowed += short
            self.free_pages = torch.cat(
                (self.held_pages.borrow(short), self.free_pages)
            )
            if self._contiguous_alloc:
                # Preserve strictly-increasing order required by
                # _try_pop_contiguous_pages after prepending borrowed pages.
                self.free_pages, _ = torch.sort(self.free_pages)
        else:
            # Non-blocking poll first: completed forwards may already have
            # released enough held pages without a blocking wait.
            fence.retire_completed()
            self.merge_and_sort_free()
            if num_pages > len(self.free_pages):
                # Other allocations may be DMA targets, which are not ordered
                # after the forward that may still write these. Wait only up to
                # the earliest forward whose held pages cover the shortfall so
                # newer queued forwards stay pipelined.
                target_seq = self.held_pages.seq_for_pages(
                    num_pages - len(self.free_pages)
                )
                if target_seq is not None:
                    fence.wait_for_seq(target_seq)
                    self.merge_and_sort_free()
                if num_pages > len(self.free_pages):
                    fence.wait_for_in_flight()
                    self.merge_and_sort_free()
        return num_pages <= len(self.free_pages)

    def _select_pages(self, num_pages: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Select ``(picked, remaining)`` without mutating ``self.free_pages``.

        With ``_contiguous_alloc`` on: ``>= _MIN_CONTIGUOUS_PAGES`` takes
        contiguous runs from the low end; smaller counts take from the high end
        in O(1). When off (``SGLANG_TPU_CONTIGUOUS_ALLOC=0`` or ``need_sort=False``),
        slices from the front (legacy front-pop).
        """
        if num_pages <= 0:
            return self.free_pages[:0], self.free_pages
        if not self._contiguous_alloc:
            return self.free_pages[:num_pages], self.free_pages[num_pages:]
        if num_pages >= _MIN_CONTIGUOUS_PAGES:
            return _try_pop_contiguous_pages(self.free_pages, num_pages)
        return self.free_pages[-num_pages:], self.free_pages[:-num_pages]

    def alloc(self, need_size: int, *, return_host: bool = False):
        # DMA consumers can keep the indices on the host; forward allocations
        # retain the device-return contract. Both paths share ownership/fences.
        assert need_size % self.page_size == 0, (
            "The allocation size should be page-aligned"
        )
        num_pages = need_size // self.page_size
        self._maybe_coalesce_staged(num_pages)
        if not self._ensure_free_pages(num_pages):
            return None

        out_pages, remaining = self._select_pages(num_pages)
        self.free_pages = remaining
        self._mark_handed_out(out_pages)

        # Expand to per-token indices on CPU, uploading only for device consumers.
        if num_pages == 0:
            out_indices = torch.empty((0,), dtype=torch.int32, device="cpu")
        else:
            out_indices = torch.empty((need_size,), dtype=torch.int32, device="cpu")
            torch.add(
                out_pages.mul(self.page_size).unsqueeze(1),
                _page_offsets(self.page_size, torch.int32),
                out=out_indices.view(num_pages, self.page_size),
            )
        return (
            out_indices
            if return_host
            else out_indices.to(self.device, non_blocking=True)
        )

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        num_new_pages: int = None,
        out_indices_cpu: torch.Tensor = None,
        return_host: bool = False,
    ):
        if self.debug_mode:
            assert torch.all(
                (last_loc + 1) % self.page_size == prefix_lens % self.page_size
            )

        if num_new_pages is None:
            num_new_pages_item = get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.page_size,
                prefix_lens=prefix_lens_cpu,
            )
        else:
            num_new_pages_item = num_new_pages

        self._maybe_coalesce_staged(num_new_pages_item)
        if not self._ensure_free_pages(num_new_pages_item):
            return None

        # Compute the per-token page indices entirely on host, then do a
        # single H2D copy. Batch-wide tensor operations avoid the per-request
        # Python loop in ``alloc_extend_naive``. ``prefix_lens_cpu`` and
        # ``seq_lens_cpu`` are already mirrors of the device tensors, so only
        # ``last_loc`` needs a D2H copy when it is not already on the host.
        free_pages_cpu, remaining_free_pages = self._select_pages(num_new_pages_item)

        if out_indices_cpu is None:
            out_indices_cpu = torch.empty(
                (extend_num_tokens,),
                dtype=torch.int32,
                device="cpu",
            )
        # A page-aligned prefix leaves no partial page to continue, so last_loc is
        # never read; skip its D2H copy, which waits for the in-flight forward.
        if last_loc.device.type != "cpu" and not bool(
            (prefix_lens_cpu % self.page_size).any()
        ):
            last_loc_cpu = torch.zeros(prefix_lens_cpu.shape, dtype=torch.int64)
        else:
            last_loc_cpu = last_loc.cpu()
        alloc_extend_vectorized_cpu(
            prefix_lens_cpu,
            seq_lens_cpu,
            last_loc_cpu,
            free_pages_cpu,
            out_indices_cpu,
            self.page_size,
        )
        out_indices = (
            out_indices_cpu
            if return_host
            else out_indices_cpu.to(self.device, non_blocking=True)
        )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        self.free_pages = remaining_free_pages
        self._mark_handed_out(free_pages_cpu)
        return out_indices.int()

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        out_indices_cpu: torch.Tensor | None = None,
    ):
        """``out_indices_cpu``: optional caller-owned host (bs,) buffer filled
        with the returned locations, so host consumers skip a D2H readback.
        Requires a host-resident ``last_loc``."""
        if out_indices_cpu is not None and last_loc.device.type != "cpu":
            raise ValueError("out_indices_cpu requires a host-resident last_loc")
        if self.debug_mode:
            assert torch.all(
                (last_loc + 2) % self.page_size == seq_lens % self.page_size
            )

        # Everything below is computed on CPU torch tensors; we never
        # index into ``self.free_pages`` from a device kernel, so its
        # size doesn't affect any HLO.
        need_new_pages = (seq_lens_cpu % self.page_size == 1).to(torch.int32)
        num_new_pages = int(need_new_pages.sum())

        if not self._ensure_free_pages(num_new_pages):
            return None

        bs = int(seq_lens.shape[0])
        # ``per_req_new_page[i]`` = page-ID assigned to req i if it
        # needs a fresh page, else 0 (multiplied by 0 in the formula
        # below — the sentinel is harmless).
        fast = (
            _ALLOC_DECODE_FAST_PATH
            and num_new_pages == 0
            and last_loc.device.type == "cpu"
        )
        per_req_new_page = (
            None if fast else torch.zeros(bs, dtype=torch.int32, device="cpu")
        )
        if num_new_pages > 0:
            if self._contiguous_alloc:
                new_page_ids = self.free_pages[-num_new_pages:]
                self.free_pages = self.free_pages[:-num_new_pages]
            else:
                new_page_ids = self.free_pages[:num_new_pages]
                self.free_pages = self.free_pages[num_new_pages:]
            start_new_pages = torch.cumsum(need_new_pages, 0) - need_new_pages
            mask = need_new_pages.to(torch.bool)
            per_req_new_page[mask] = new_page_ids[start_new_pages[mask].long()]
            self._mark_handed_out(new_page_ids)

        #   need_new_pages[i] == 1  →  out_indices[i] = new_page * page_size
        #   need_new_pages[i] == 0  →  out_indices[i] = last_loc + 1
        if last_loc.device.type == "cpu":
            # Host-resident: last_loc is host, so run the formula on CPU and
            # H2D once (no per-bucket device compile of the allocator formula).
            if fast:
                # No request crosses a page: the formula is last_loc + 1
                # (same dtype as the full formula's result).
                host_indices = last_loc + 1
            else:
                host_indices = (last_loc + 1) * (1 - need_new_pages) + (
                    per_req_new_page * self.page_size * need_new_pages
                )
            if out_indices_cpu is not None:
                out_indices_cpu.copy_(host_indices)
            out_indices = (
                host_indices
                if self.defer_decode_upload
                else host_indices.to(self.device, non_blocking=True)
            )
        else:
            # Device formula on fixed-shape (bs,) inputs (bs is bucketed).
            per_req_new_page_dev = per_req_new_page.to(self.device, non_blocking=True)
            need_new_pages_dev = need_new_pages.to(self.device, non_blocking=True)
            out_indices = (last_loc + 1) * (1 - need_new_pages_dev) + (
                per_req_new_page_dev * self.page_size * need_new_pages_dev
            )

        if self.debug_mode:
            assert len(torch.unique(out_indices)) == len(out_indices)

        return out_indices.int()

    def _mark_handed_out(self, page_ids: torch.Tensor) -> None:
        if page_ids.numel() == 0:
            return
        ids = page_ids.long()
        if not bool(self.page_is_free[ids].all()):
            raise RuntimeError(
                "KV page allocator handed out pages that are not free: "
                f"{ids[~self.page_is_free[ids]].tolist()}"
            )
        self.page_is_free[ids] = False

    def _mark_released(self, page_ids: torch.Tensor) -> None:
        if page_ids.numel() == 0:
            return
        ids = page_ids.long()
        already_free = self.page_is_free[ids]
        if bool(already_free.any()):
            raise RuntimeError(
                "KV page allocator released pages that are already free: "
                f"{ids[already_free].tolist()}"
            )
        unique_ids, counts = torch.unique(ids, return_counts=True)
        if unique_ids.numel() != ids.numel():
            raise RuntimeError(
                "KV page allocator released pages twice in one call: "
                f"{unique_ids[counts > 1].tolist()}"
            )
        self.page_is_free[ids] = True

    def _release_page_ids(self, *page_ids: torch.Tensor) -> None:
        """Keep every page-id release path on the host pool's int32 dtype."""
        normalized = tuple(
            page_id.to(device="cpu", dtype=torch.int32) for page_id in page_ids
        )
        self._mark_released(torch.cat(normalized))
        num_pages = sum(page_id.numel() for page_id in normalized)
        fence = get_kv_free_fence(self)
        if fence is not None:
            fence.record_logical_free(self, num_pages=num_pages)
        tag = None if fence is None else fence.hold_tag(num_pages=num_pages)
        if tag is None:
            super()._release_page_ids(*normalized)
        else:
            self.held_pages.push(tag, torch.cat(normalized))

    def release_held_pages(self, completed: int) -> None:
        released = self.held_pages.pop_released(completed)
        if released:
            super()._release_page_ids(*released)

    def free(self, free_index: torch.Tensor) -> None:
        # Page pools are host-resident int32 tensors. Scheduler locations can
        # be int64, so normalize before the parent derives and reinserts page
        # IDs; otherwise torch.cat promotes the pool and the next decode-page
        # assignment fails against its int32 destination.
        if free_index.device.type != "cpu":
            free_index = free_index.cpu()
        free_index = free_index.to(dtype=torch.int32)
        super().free(free_index)

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int) -> None:
        # Radix-cache node values are int64. Normalize to host-resident int32 so
        # torch.cat does not promote the release pool, keeping the free pages
        # int32 for subsequent decode assignments.
        if free_index.device.type != "cpu":
            free_index = free_index.cpu()
        free_index = free_index.to(dtype=torch.int32)
        super().free_segment(free_index, start_pos=start_pos)


def host_return_allocators(allocator) -> list[TpuPagedTokenToKVPoolAllocator]:
    """TPU allocators behind ``allocator`` that can return host-resident indices.

    Empty when any inner allocator would keep its device-return contract. An SWA
    allocator qualifies when both inner allocators are plain TPU allocators; its
    full-to-SWA mapping is host-resident on TPU.
    """
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    if isinstance(allocator, TpuPagedTokenToKVPoolAllocator):
        return [allocator]
    if isinstance(allocator, SWATokenToKVPoolAllocator):
        inner = [allocator.full_attn_allocator, allocator.swa_attn_allocator]
        if all(isinstance(a, TpuPagedTokenToKVPoolAllocator) for a in inner) and (
            allocator.full_to_swa_index_mapping.device.type == "cpu"
        ):
            return inner
    return []


def _try_pop_contiguous_pages(
    free_pages: torch.Tensor, num_pages: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ``num_pages`` from strictly-increasing sorted ``free_pages``,
    preferring a single contiguous run else longest runs first (SPMD-stable)."""
    n = free_pages.numel()
    assert 0 < num_pages <= n, f"num_pages={num_pages} out of range for n={n}"
    if num_pages == 1 or num_pages == n:
        return free_pages[:num_pages], free_pages[num_pages:]
    if int(free_pages[num_pages - 1]) - int(free_pages[0]) == num_pages - 1:
        return free_pages[:num_pages], free_pages[num_pages:]

    breaks = (
        torch.nonzero(free_pages[1:] != free_pages[:-1] + 1, as_tuple=False).reshape(-1)
        + 1
    )
    starts = torch.cat((torch.zeros(1, dtype=torch.int64), breaks))
    ends = torch.cat((breaks, torch.tensor([n], dtype=torch.int64)))
    lengths = ends - starts

    fits = torch.nonzero(lengths >= num_pages, as_tuple=False).reshape(-1)
    if fits.numel() > 0:
        s = int(starts[int(fits[0])])
        e = s + num_pages
        return free_pages[s:e], torch.cat((free_pages[:s], free_pages[e:]))

    # No single run fits: take the minimum prefix of longest runs via
    # cumsum/searchsorted. For heavily fragmented pools (> 32 runs), vectorize
    # the gather and remaining-pool filter to avoid thousands of small slices.
    order = torch.argsort(lengths, descending=True, stable=True)
    cum = torch.cumsum(lengths[order], 0)
    m = int(torch.searchsorted(cum, num_pages)) + 1
    sel = order[:m]
    sel_starts_t = starts[sel]
    sel_lens = lengths[sel].clone()
    sel_lens[-1] -= int(cum[m - 1]) - num_pages

    if m > _CONTIGUOUS_VECTORIZE_RUN_THRESHOLD:
        run_out_starts = torch.cumsum(sel_lens, 0) - sel_lens
        within = torch.arange(num_pages, dtype=torch.int64) - torch.repeat_interleave(
            run_out_starts, sel_lens, output_size=num_pages
        )
        picked_idx = (
            torch.repeat_interleave(sel_starts_t, sel_lens, output_size=num_pages)
            + within
        )
        picked = free_pages[picked_idx]
        taken_mask = torch.zeros(n, dtype=torch.bool)
        taken_mask[picked_idx] = True
        remaining = free_pages[~taken_mask]
        return picked, remaining

    sel_starts = sel_starts_t.tolist()
    sel_lens_list = sel_lens.tolist()

    picked = torch.cat(
        [free_pages[s : s + ln] for s, ln in zip(sel_starts, sel_lens_list)]
    )
    taken = sorted((s, s + ln) for s, ln in zip(sel_starts, sel_lens_list))
    kept: list[torch.Tensor] = []
    prev = 0
    for s, e in taken:
        if prev < s:
            kept.append(free_pages[prev:s])
        prev = e
    if prev < n:
        kept.append(free_pages[prev:n])
    remaining = torch.cat(kept) if kept else free_pages[:0]
    return picked, remaining
