import logging
from typing import Dict, Optional

import numpy as np
import torch

from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_npu, is_tpu
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect, resolve_level

logger = logging.getLogger(__name__)

_is_npu = is_npu()
_is_tpu = is_tpu()

if _is_npu:
    import torch_npu

    from sglang.srt.hardware_backend.npu.allocator_npu import (
        NPUPagedTokenToKVPoolAllocator,
    )

if _is_tpu:
    from sglang_tpu.allocator_tpu import (
        TpuPagedTokenToKVPoolAllocator,
    )


_HOST_PAGE_OFFSETS_CACHE: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_HOST_PAGE_TABLE_NP_CACHE: dict[tuple[int, np.dtype], np.ndarray] = {}
_WINDOW_POOL_NAMES = (BaseSWAKVPool.WINDOW_SUB_POOL,)
_SWAKV_POOL_TRANSLATE = None


def _uses_stock_swa_translate(kvcache) -> bool:
    global _SWAKV_POOL_TRANSLATE
    if _SWAKV_POOL_TRANSLATE is None:
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

        _SWAKV_POOL_TRANSLATE = SWAKVPool.translate_loc_from_full_to_swa
    return (
        kvcache is not None
        and getattr(type(kvcache), "translate_loc_from_full_to_swa", None)
        is _SWAKV_POOL_TRANSLATE
    )


def _get_host_page_offsets(page_size: int, dtype: torch.dtype) -> torch.Tensor:
    key = (page_size, dtype)
    offsets = _HOST_PAGE_OFFSETS_CACHE.get(key)
    if offsets is None:
        offsets = torch.arange(page_size, dtype=dtype, device="cpu")
        _HOST_PAGE_OFFSETS_CACHE[key] = offsets
    return offsets


def _get_host_page_table_np(
    num_pages: int, page_size: int, dtype
) -> Optional[np.ndarray]:
    needed = num_pages + 1
    if num_pages <= 0 or needed * page_size > 16_777_216:
        return None
    key = (page_size, dtype)
    tbl = _HOST_PAGE_TABLE_NP_CACHE.get(key)
    if tbl is None or tbl.shape[0] < needed:
        np_dtype = np.dtype(dtype)
        base = np.arange(needed, dtype=np_dtype)[:, None] * np_dtype.type(page_size)
        offs = np.arange(page_size, dtype=np_dtype)[None, :]
        tbl = base + offs
        _HOST_PAGE_TABLE_NP_CACHE[key] = tbl
    return tbl


# free_swa releases whatever the mapping points at, so an entry that reads as the
# padding slot would push slot 0 into the SWA free list and hand it out twice.
_SWA_PEER_MAPPED = Invariant("swa.peer_mapped", Bucket.FATAL_UNCONTAINABLE, IsTrue())
# free_full leaves the mapping alone, so a live entry would strand its SWA peer.
_SWA_PEER_RELEASED = Invariant("swa.peer_released", Bucket.GUARD, IsTrue())


class SWATokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Allocator for SWA hybrid KV cache."""

    # Per-request SWA ring (BaseSWAKVPool.swa_req_ring_size). Class default so
    # subclasses that bypass this __init__ read False.
    _swa_req_ring = False

    @property
    def has_window_pool(self) -> bool:
        return True

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: BaseSWAKVPool,
        need_sort: bool,
        req_to_token_pool=None,
    ):
        assert isinstance(kvcache, BaseSWAKVPool)
        self._size_full = size
        self._size_swa = size_swa
        self.dtype = dtype
        self.device = device
        self.page_size = page_size

        full_kv_pool = getattr(kvcache, "full_kv_pool", None)
        swa_kv_pool = getattr(kvcache, "swa_kv_pool", None)

        if page_size == 1:
            self.full_attn_allocator = TokenToKVPoolAllocator(
                size,
                dtype,
                device,
                full_kv_pool,
                need_sort,
            )
            self.swa_attn_allocator = TokenToKVPoolAllocator(
                size_swa,
                dtype,
                device,
                swa_kv_pool,
                need_sort,
            )
        else:
            platform_allocator_cls = current_platform.get_paged_allocator_cls()
            if platform_allocator_cls is not None:
                PagedTokenToKVPoolAllocatorClass = platform_allocator_cls
            elif _is_npu:
                PagedTokenToKVPoolAllocatorClass = NPUPagedTokenToKVPoolAllocator
            elif _is_tpu:
                PagedTokenToKVPoolAllocatorClass = TpuPagedTokenToKVPoolAllocator
            else:
                PagedTokenToKVPoolAllocatorClass = PagedTokenToKVPoolAllocator
            self.full_attn_allocator = PagedTokenToKVPoolAllocatorClass(
                size,
                page_size,
                dtype,
                device,
                full_kv_pool,
                need_sort,
            )
            self.swa_attn_allocator = PagedTokenToKVPoolAllocatorClass(
                size_swa,
                page_size,
                dtype,
                device,
                swa_kv_pool,
                need_sort,
            )
        # Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
        # alloc_decode see -1 on the SWA side as well.
        # On TPU the index bookkeeping that drives this mapping (last_loc and
        # free_index) is host-resident (#29), so keep the mapping on CPU too: the
        # hot translate / free_swa / attention-metadata-host paths then gather
        # without a device round-trip. Alloc writes carry device indices and align
        # to mapping.device explicitly. NPU/CUDA keep it on the accelerator.
        mapping_device = "cpu" if _is_tpu else device
        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.zeros(
                    size + self.page_size,
                    dtype=torch.int64,
                    device=mapping_device,
                ),
                torch.tensor([-1], dtype=torch.int64, device=mapping_device),
            ]
        )

        self.need_sort = need_sort
        self.free_pages = None
        self.release_pages = None
        self.free_group = None
        self.swa_free_group = []
        self.swa_page_ids_group = []

        self._kvcache = kvcache

        # Per-request SWA ring: the paged SWA indices built here are unused and
        # SWA capacity is bounded by req slots, not tokens.
        ring_size = kvcache.swa_req_ring_size
        self._swa_req_ring = ring_size is not None
        self._req_to_token_pool = req_to_token_pool
        if self._swa_req_ring:
            assert req_to_token_pool is not None, (
                "per-request SWA ring: capacity is counted in req slots"
            )
            self._swa_ring_cost = (
                (ring_size + self.page_size - 1) // self.page_size
            ) * self.page_size
            # Total SWA capacity is every req slot's ring; all slots are free here.
            self._size_swa = req_to_token_pool.available_size() * self._swa_ring_cost
            logger.info(
                "SWA per-request ring accounting enabled: "
                f"ring_size={ring_size}, ring_cost_tokens={self._swa_ring_cost}, "
                f"size_swa={self._size_swa} (paged size_swa={size_swa} bypassed)"
            )
        else:
            self._swa_ring_cost = 0

        self.clear()
        self._kvcache.register_mapping(self.full_to_swa_index_mapping)

    @property
    def swa_req_ring(self) -> bool:
        return self._swa_req_ring

    @property
    def swa_ring_cost_tokens(self) -> int:
        return self._swa_ring_cost

    def available_size(self):
        if self._swa_req_ring:
            # The SWA ring is pre-allocated per slot and reused by decode, so it
            # never constrains token growth; full attention is the real limiter.
            return self.full_attn_allocator.available_size()
        return min(
            self.full_attn_allocator.available_size(),
            self.swa_attn_allocator.available_size(),
        )

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def window_pool_names(self):
        return _WINDOW_POOL_NAMES

    def _get_mapping_caches(self, mapping: torch.Tensor, ps: int) -> tuple[np.ndarray, np.ndarray]:
        if getattr(self, "_cached_mapping_tensor", None) is not mapping:
            self._cached_mapping_tensor = mapping
            self._cached_mapping_np = mapping.numpy()
            self._cached_map2d_np = (
                self._cached_mapping_np[:-1].reshape(-1, ps)
                if (mapping.numel() - 1) % ps == 0
                else None
            )
            self._cached_map2d_ps = ps
        elif getattr(self, "_cached_map2d_ps", None) != ps:
            self._cached_map2d_np = (
                self._cached_mapping_np[:-1].reshape(-1, ps)
                if (mapping.numel() - 1) % ps == 0
                else None
            )
            self._cached_map2d_ps = ps
        return self._cached_mapping_np, self._cached_map2d_np

    def reclaim_for_prealloc(self, tree_cache, demand) -> str | None:
        """Free room for a decode-node preallocation; None means it is ready.

        Returns a description of the shortfall when it cannot be met, for the
        caller to attach to whichever request it was admitting. Separate
        buffers make the sliding-window side the only one that needs
        reclaiming here, since the full side is priced by the caller's budget
        and state slots (in a pool of their own) by the caller's state check.
        """
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        (swa_tokens,) = demand.checked(self.window_pool_names()).window_tokens.values()
        available = self.swa_available_size()
        if available < swa_tokens:
            tree_cache.evict_for_alloc(
                KVDemand(
                    window_tokens=dict.fromkeys(self.window_pool_names(), swa_tokens)
                )
            )
            available = self.swa_available_size()
        if available < swa_tokens:
            return (
                f"SWA eviction insufficient: needed={swa_tokens}, available={available}"
            )
        return None

    def swa_capacity_and_available(self, *, full_capacity, swa_capacity):
        return (
            (full_capacity, self.full_available_size()),
            (swa_capacity, self.swa_available_size()),
        )

    def evict_to_free_tokens(self, tree_cache, num_tokens: int) -> None:
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        if tree_cache is None or not tree_cache.supports_prefix_sharing():
            return
        if (
            self.full_available_size() < num_tokens
            or self.swa_available_size() < num_tokens
        ):
            tree_cache.evict_for_alloc(KVDemand.same_tokens(self, num_tokens))

    def owner_available_size(self):
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self):
        return self.full_attn_allocator.available_size()

    def swa_available_size(self):
        if self._swa_req_ring:
            # Ring-based availability: free request slots * per-slot ring cost.
            return self._req_to_token_pool.available_size() * self._swa_ring_cost
        return self.swa_attn_allocator.available_size()

    @property
    def size(self):
        return min(self._size_full, self._size_swa)

    @property
    def size_swa(self):
        return self._size_swa

    @property
    def size_full(self):
        return self._size_full

    def debug_print(self) -> str:
        msg = ""
        msg += f"#swa-available-size: {self.swa_available_size()}, "
        msg += (
            f"#full-attn-available-size: {self.full_attn_allocator.available_size()}, "
        )
        return msg

    def get_kvcache(self):
        return self._kvcache

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        assert self._kvcache.full_to_swa_index_mapping is not None
        return self._kvcache.translate_loc_from_full_to_swa(kv_indices)

    def id_spaces(self) -> Dict[str, IdSpace]:
        """Full ids index the full sub-pool as they are; the window maps them."""
        return {
            IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, id(self))),
            IdSpaceKind.SLIDING_WINDOW: IdSpace(
                key=(IdSpaceKind.SLIDING_WINDOW, id(self)),
                write=self.translate_loc_from_full_to_swa,
            ),
        }

    def translate_swa_indices_for_transfer(
        self, kv_indices: torch.Tensor
    ) -> torch.Tensor:
        """Map full-pool token ids to SWA-buffer token ids for PD transfer."""
        if (
            _is_tpu
            and kv_indices.device.type == "cpu"
            and self.full_to_swa_index_mapping.device.type == "cpu"
            and _uses_stock_swa_translate(self._kvcache)
            and getattr(self._kvcache, "full_to_swa_index_mapping", None)
            is self.full_to_swa_index_mapping
        ):
            mapping_np, _ = self._get_mapping_caches(
                self.full_to_swa_index_mapping, self.page_size
            )
            return torch.from_numpy(
                mapping_np[kv_indices.numpy()].astype(np.int32, copy=False)
            )
        return self.translate_loc_from_full_to_swa(kv_indices)

    def translate_swa_pages_cpu(
        self, kv_indices: torch.Tensor, page_shift: int
    ) -> Optional[torch.Tensor]:
        """Fused host SWA lookup + page-id shift when stock CPU mapping applies."""
        if (
            _is_tpu
            and kv_indices.device.type == "cpu"
            and self.full_to_swa_index_mapping.device.type == "cpu"
            and type(self).translate_swa_indices_for_transfer
            is SWATokenToKVPoolAllocator.translate_swa_indices_for_transfer
            and _uses_stock_swa_translate(self._kvcache)
            and getattr(self._kvcache, "full_to_swa_index_mapping", None)
            is self.full_to_swa_index_mapping
        ):
            mapping_np, _ = self._get_mapping_caches(
                self.full_to_swa_index_mapping, self.page_size
            )
            return torch.from_numpy(
                (mapping_np[kv_indices.numpy()] >> page_shift).astype(
                    np.int32, copy=False
                )
            )
        return None

    def alloc(self, need_size: int):
        assert self.page_size == 1
        if need_size > self.full_attn_allocator.available_size():
            return None
        if need_size > self.swa_attn_allocator.available_size():
            return None

        alloc_full_indices = self.full_attn_allocator.alloc(need_size)
        alloc_swa_indices = self.swa_attn_allocator.alloc(need_size)
        assert alloc_full_indices is not None
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(alloc_full_indices, alloc_swa_indices)
        return alloc_full_indices

    def new_pages_available(self, num_full_pages: int, num_swa_pages: int) -> bool:
        full_ok = (
            num_full_pages
            <= self.full_attn_allocator.available_size() // self.page_size
        )
        if self._swa_req_ring:
            # SWA ring rows are pre-allocated per slot; no per-token SWA paging.
            return full_ok
        return full_ok and (
            num_swa_pages <= self.swa_attn_allocator.available_size() // self.page_size
        )

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        extend_num_tokens: int,
        out_indices_cpu: Optional[torch.Tensor] = None,
        return_host: bool = False,
    ):
        """``out_indices_cpu``: optional caller-owned host (extend_num_tokens,)
        buffer filled with the returned full-attention locations. Requires inner
        allocators that accept it (TPU)."""
        assert self.page_size > 1
        # Opt-in: inner allocators return host indices for later padded upload.
        host_kwargs = {"return_host": True} if return_host else {}

        num_new_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
        )
        if not self.new_pages_available(num_new_pages, num_new_pages):
            return None

        full_alloc_kwargs = {"num_new_pages": num_new_pages, **host_kwargs}
        if out_indices_cpu is not None:
            full_alloc_kwargs["out_indices_cpu"] = out_indices_cpu

        if self._swa_req_ring:
            # Ring mode pages full KV only; full_to_swa_index_mapping stays unwritten.
            return self.full_attn_allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
                **full_alloc_kwargs,
            )

        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        swa_alloc_kwargs = {"num_new_pages": num_new_pages, **host_kwargs}
        if out_indices_cpu is not None:
            # Host SWA locations as well, so the mapping update below reads
            # neither result back from the device.
            swa_alloc_kwargs["return_host"] = True

        alloc_full_indices = self.full_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            **full_alloc_kwargs,
        )
        alloc_swa_indices = self.swa_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            swa_last_loc,
            extend_num_tokens,
            **swa_alloc_kwargs,
        )
        assert alloc_full_indices is not None
        assert alloc_swa_indices is not None

        self.set_full_to_swa_mapping(
            alloc_full_indices if out_indices_cpu is None else out_indices_cpu,
            alloc_swa_indices,
        )

        return alloc_full_indices

    def alloc_extend_swa_tail(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        extend_num_tokens: int,
        swa_tail_len: int,
        out_indices_cpu: Optional[torch.Tensor] = None,
        return_host: bool = False,
    ):
        """Allocate full KV for the whole extend and SWA KV only for the tail."""
        ps = self.page_size
        assert ps > 1
        assert seq_lens_cpu.numel() == 1, "SWA tail allocation currently supports bs=1"
        assert prefix_lens_cpu.numel() == 1
        assert 0 <= swa_tail_len <= extend_num_tokens
        host_kwargs = {"return_host": True} if return_host else {}

        prefix0 = int(prefix_lens_cpu[0])
        seq0 = int(seq_lens_cpu[0])
        num_full_pages = (seq0 + ps - 1) // ps - (prefix0 // ps)
        num_swa_pages = (swa_tail_len + ps - 1) // ps
        if not self.new_pages_available(num_full_pages, num_swa_pages):
            return None

        if self._swa_req_ring:
            # See alloc_extend: full KV only.
            if out_indices_cpu is not None:
                host_kwargs["out_indices_cpu"] = out_indices_cpu
            return self.full_attn_allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
                num_new_pages=num_full_pages,
                **host_kwargs,
            )

        mapping = self.full_to_swa_index_mapping
        tail_start = extend_num_tokens - swa_tail_len
        if (
            _is_tpu
            and (return_host or out_indices_cpu is not None)
            and prefix0 % ps == 0
            and swa_tail_len > 0
            and tail_start % ps == 0
            and mapping.device.type == "cpu"
            and (mapping.numel() - 1) % ps == 0
            and isinstance(self.full_attn_allocator, TpuPagedTokenToKVPoolAllocator)
            and isinstance(self.swa_attn_allocator, TpuPagedTokenToKVPoolAllocator)
            and not self.full_attn_allocator.debug_mode
            and not self.swa_attn_allocator.debug_mode
        ):
            full_pages = self.full_attn_allocator.alloc_pages_host(num_full_pages)
            assert full_pages is not None
            swa_pages = self.swa_attn_allocator.alloc_pages_host(num_swa_pages)
            assert swa_pages is not None

            full_tbl_np = _get_host_page_table_np(
                self.full_attn_allocator.num_pages, ps, np.int32
            )
            swa_tbl_np = _get_host_page_table_np(
                self.swa_attn_allocator.num_pages, ps, np.int64
            )
            tail_page_start = tail_start // ps
            n_whole = swa_tail_len // ps
            rem = swa_tail_len % ps
            has_host_out = (
                out_indices_cpu is not None
                and out_indices_cpu.device.type == "cpu"
                and out_indices_cpu.dtype == torch.int32
                and out_indices_cpu.numel() >= extend_num_tokens
            )
            if full_tbl_np is not None and swa_tbl_np is not None:
                full_np = full_pages.numpy()
                swa_np = swa_pages.numpy()
                if has_host_out:
                    alloc_full_indices = out_indices_cpu[:extend_num_tokens]
                    out_np = alloc_full_indices.numpy()
                    if num_full_pages == 1:
                        out_np[:] = full_tbl_np[int(full_np[0]), :extend_num_tokens]
                    else:
                        full_rem = extend_num_tokens % ps
                        if full_rem == 0:
                            out_np.reshape(num_full_pages, ps)[:] = full_tbl_np[full_np]
                        else:
                            full_whole = extend_num_tokens // ps
                            if full_whole > 0:
                                out_np[: full_whole * ps].reshape(full_whole, ps)[:] = (
                                    full_tbl_np[full_np[:full_whole]]
                                )
                            out_np[full_whole * ps :] = full_tbl_np[
                                full_np[full_whole], :full_rem
                            ]
                elif num_full_pages == 1:
                    alloc_full_indices = _get_host_page_offsets(ps, torch.int32)[
                        :extend_num_tokens
                    ] + (int(full_np[0]) * ps)
                else:
                    alloc_full_indices = torch.from_numpy(
                        full_tbl_np[full_np].reshape(-1)[:extend_num_tokens]
                    )
                _, map2d_np = self._get_mapping_caches(mapping, ps)
                tail_full_np = full_np[tail_page_start:]
                if n_whole > 0:
                    map2d_np[tail_full_np[:n_whole]] = swa_tbl_np[swa_np[:n_whole]]
                if rem > 0:
                    map2d_np[tail_full_np[n_whole], :rem] = swa_tbl_np[
                        swa_np[n_whole], :rem
                    ]
                if tail_page_start > 0:
                    map2d_np[full_np[:tail_page_start]] = 0
                self._bump_swa_map_version()
                return alloc_full_indices

            offsets_i32 = _get_host_page_offsets(ps, torch.int32)
            if num_full_pages == 1:
                alloc_full_indices = offsets_i32[:extend_num_tokens] + (
                    int(full_pages[0]) * ps
                )
            else:
                alloc_full_indices = (
                    full_pages.unsqueeze(1) * ps + offsets_i32
                ).reshape(-1)[:extend_num_tokens]
            if has_host_out:
                out_indices_cpu[:extend_num_tokens].copy_(alloc_full_indices)
                alloc_full_indices = out_indices_cpu[:extend_num_tokens]

            offsets_i64 = _get_host_page_offsets(ps, torch.int64)
            mapping_2d = mapping[:-1].view(-1, ps)
            full_pages_i64 = full_pages.to(torch.int64)
            swa_pages_i64 = swa_pages.to(torch.int64)
            tail_full_pages = full_pages_i64[tail_page_start:]
            if n_whole > 0:
                mapping_2d[tail_full_pages[:n_whole]] = (
                    swa_pages_i64[:n_whole].unsqueeze(1) * ps + offsets_i64
                )
            if rem > 0:
                f_base = int(tail_full_pages[n_whole]) * ps
                s_base = int(swa_pages_i64[n_whole]) * ps
                mapping[f_base : f_base + rem] = s_base + offsets_i64[:rem]
            if tail_page_start > 0:
                mapping_2d[full_pages_i64[:tail_page_start]] = 0
            self._bump_swa_map_version()
            return alloc_full_indices

        alloc_full_indices = self.full_attn_allocator.alloc_extend(
            prefix_lens,
            prefix_lens_cpu,
            seq_lens,
            seq_lens_cpu,
            last_loc,
            extend_num_tokens,
            num_new_pages=num_full_pages,
            **host_kwargs,
        )
        assert alloc_full_indices is not None

        if swa_tail_len == 0:
            return alloc_full_indices

        swa_prefix_lens_cpu = torch.zeros((1,), dtype=torch.int64)
        swa_seq_lens_cpu = torch.tensor([swa_tail_len], dtype=torch.int64)
        if return_host:
            swa_prefix_lens = swa_prefix_lens_cpu
            swa_seq_lens = swa_seq_lens_cpu
            swa_last_loc = torch.tensor([-1], dtype=torch.int64)
        else:
            device = self.device
            swa_prefix_lens = torch.zeros((1,), dtype=torch.int64, device=device)
            swa_seq_lens = async_h2d([swa_tail_len], dtype=torch.int64, device=device)
            swa_last_loc = async_h2d([-1], dtype=torch.int64, device=device)

        alloc_swa_indices = self.swa_attn_allocator.alloc_extend(
            swa_prefix_lens,
            swa_prefix_lens_cpu,
            swa_seq_lens,
            swa_seq_lens_cpu,
            swa_last_loc,
            swa_tail_len,
            num_new_pages=num_swa_pages,
            **host_kwargs,
        )
        assert alloc_swa_indices is not None

        # TPU mappings live on CPU. Slice after the copy so request-dependent
        # lengths do not accumulate native TPU slice compilations in host RAM.
        mapping_full_indices = alloc_full_indices.to(
            self.full_to_swa_index_mapping.device
        )
        self.set_full_to_swa_mapping(
            mapping_full_indices[-swa_tail_len:], alloc_swa_indices
        )
        if swa_tail_len < extend_num_tokens:
            non_tail = mapping_full_indices[:-swa_tail_len]
            mapping = self.full_to_swa_index_mapping
            if (
                _is_tpu
                and mapping.device.type == "cpu"
                and int(prefix_lens_cpu[0]) % self.page_size == 0
                and non_tail.numel() >= self.page_size
                and (mapping.numel() - 1) % self.page_size == 0
            ):
                ps = self.page_size
                n_full = (non_tail.numel() // ps) * ps
                whole_pages = (non_tail[:n_full:ps] // ps).to(torch.int64)
                self._bump_swa_map_version()
                mapping[:-1].view(-1, ps)[whole_pages] = 0
                if n_full < non_tail.numel():
                    mapping[non_tail[n_full:].to(torch.int64)] = 0
            else:
                self.clear_full_to_swa_mapping(non_tail)
        return alloc_full_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,  # last_loc for full layers
        out_indices_cpu: Optional[torch.Tensor] = None,
    ):
        """``out_indices_cpu``: optional caller-owned host (bs,) buffer filled
        with the returned full-attention locations. Requires a host-resident
        ``last_loc`` and inner allocators that accept it (TPU)."""
        assert self.page_size > 1
        full_alloc_kwargs = {}
        if out_indices_cpu is not None:
            full_alloc_kwargs["out_indices_cpu"] = out_indices_cpu
        if self._swa_req_ring:
            # See alloc_extend: slot-addressed ring, so full-attention KV only.
            return self.full_attn_allocator.alloc_decode(
                seq_lens, seq_lens_cpu, last_loc, **full_alloc_kwargs
            )

        swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        # Host copy of the SWA locations as well, so the mapping update below
        # reads neither result back from the device.
        swa_indices_cpu = None
        swa_alloc_kwargs = {}
        if out_indices_cpu is not None:
            swa_indices_cpu = torch.empty_like(out_indices_cpu)
            swa_alloc_kwargs["out_indices_cpu"] = swa_indices_cpu

        alloc_full_indices = self.full_attn_allocator.alloc_decode(
            seq_lens, seq_lens_cpu, last_loc, **full_alloc_kwargs
        )
        alloc_swa_indices = self.swa_attn_allocator.alloc_decode(
            seq_lens, seq_lens_cpu, swa_last_loc, **swa_alloc_kwargs
        )

        if alloc_full_indices is None or alloc_swa_indices is None:
            return None

        if out_indices_cpu is not None:
            mapping = self.full_to_swa_index_mapping
            mapping[out_indices_cpu.to(mapping.device, torch.int64)] = (
                swa_indices_cpu.to(mapping.device, torch.int64)
            )
        elif _is_npu:
            indices_2d = alloc_full_indices.to(torch.int64).unsqueeze(-1)
            torch_npu.npu_scatter_nd_update_(
                self.full_to_swa_index_mapping,
                indices_2d,
                alloc_swa_indices.to(torch.int64),
            )
        elif _is_tpu:
            # TPU mapping is host-resident; align the device alloc indices to it.
            mapping = self.full_to_swa_index_mapping
            mapping[alloc_full_indices.to(mapping.device, torch.int64)] = (
                alloc_swa_indices.to(mapping.device, torch.int64)
            )
        else:
            self.full_to_swa_index_mapping[alloc_full_indices] = alloc_swa_indices

        return alloc_full_indices

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        # NOTE: the API is not idempotent.
        # SWA first: it reads the mapping, and a cache action later in this group
        # can re-point free_index at a different SWA slot.
        self.free_swa(free_index)
        self.free_full(free_index)

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        if full_indices.numel() == 0:
            return
        assert full_indices.numel() == swa_indices.numel()
        mapping = self.full_to_swa_index_mapping
        if _is_tpu:
            # TPU mapping is host-resident (see __init__) while alloc indices are
            # device-resident; align both operands to the mapping's device.
            # (TODO Qinghan: int64 is not native on TPU; further optimization needed)
            mapping[full_indices.to(mapping.device, torch.int64)] = swa_indices.to(
                mapping.device, mapping.dtype
            )
        else:
            full_indices = full_indices.to(torch.int64)
            swa_indices = swa_indices.to(mapping.dtype)
            mapping[full_indices] = swa_indices

    def _bump_swa_map_version(self) -> None:
        m = self.full_to_swa_index_mapping
        m._tpu_swa_map_version = getattr(m, "_tpu_swa_map_version", 0) + 1

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        self._bump_swa_map_version()
        if _is_tpu:
            # TPU mapping is host-resident (see __init__) while the alloc indices
            # are device-resident; align to the mapping's device before clearing.
            mapping = self.full_to_swa_index_mapping
            mapping[full_indices.to(mapping.device, torch.int64)] = 0
            return
        full_indices = full_indices.to(torch.int64)
        if _is_npu:
            # NPU: aclnnIndexFill is unoptimized; direct assignment avoids the overhead.
            self.full_to_swa_index_mapping[full_indices] = 0
        else:
            # CUDA: index_fill_ passes the 0 as a kernel argument; mapping[idx] = 0
            # copies a host-resident scalar and blocks until the stream drains.
            self.full_to_swa_index_mapping.index_fill_(0, full_indices, 0)

    def free_swa(self, free_index: torch.Tensor):
        """Release the SWA peers of an arbitrary slot set and clear their mapping.
        No-op for a per-request ring, which owns no paged SWA peers. Otherwise
        synchronizes at page_size > 1; kv-row segments use free_swa_segment()."""
        if self._swa_req_ring or free_index.numel() == 0:
            return

        if _is_tpu:
            # TPU: mapping is host-resident and the free_index bookkeeping is
            # host-side (#29/#107). Gather/scatter on the mapping's device using
            # the raw (non-page-expanded) indices; free() handles placement.
            # Do NOT route through _expand_to_full_pages here — its torch.unique
            # produces a variable output shape and reintroduces the per-page TPU
            # recompiles the host-resident redesign removed.
            mapping = self.full_to_swa_index_mapping
            if free_index.device.type == "cpu" and mapping.device.type == "cpu":
                mapping_np, _ = self._get_mapping_caches(mapping, self.page_size)
                idx_np = free_index.numpy()
                raw_swa = mapping_np[idx_np]
                mapping_np[idx_np] = 0
                self._bump_swa_map_version()
                swa_np = raw_swa[raw_swa > 0]
                if swa_np.size == 0:
                    return
                swa_indices = torch.from_numpy(swa_np.astype(np.int32, copy=False))
            else:
                idx = free_index.to(mapping.device)
                swa_indices = mapping[idx]
                swa_indices = swa_indices[swa_indices > 0]
                mapping[idx] = 0
                self._bump_swa_map_version()
            if self.free_group is not None:
                # Defer ownership to free_group_end (matches the path below, which
                # stores resolved swa_indices in swa_free_group).
                self.swa_free_group.append(swa_indices)
            else:
                self.swa_attn_allocator.free(swa_indices)
            return

        if self.page_size == 1:
            self._free_swa_pages(free_index, start_pos=0)
            return

        # The expansion gathers slots this caller never allocated, which read as
        # the padding slot; `_release_swa` filters them once per group.
        mapping_indices = self._expand_to_full_pages(free_index)
        swa_indices = self.full_to_swa_index_mapping[mapping_indices]
        self.clear_full_to_swa_mapping(mapping_indices)

        if self.free_group is not None:
            # Resolve ownership now. A cache action later in this group may
            # install a new mapping for the same full index.
            self.swa_free_group.append(swa_indices)
            return

        self._release_swa(swa_indices)

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int):
        """free_swa() for a kv-row segment; same start-alignment contract as
        free_segment(), and fixed-shape at every page size. No-op for a
        per-request ring, as in free_swa()."""
        if self._swa_req_ring or free_index.numel() == 0:
            return
        self._free_swa_pages(free_index, start_pos=start_pos)

    def _free_swa_pages(self, free_index: torch.Tensor, start_pos: int):
        ps = self.page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        if current_platform.keeps_swa_index_mapping_on_host():
            # The mapping is host-resident (see __init__), and so are the kv rows
            # segment frees are cut from (the host-resident req_to_token table).
            assert free_index.device.type == "cpu", (
                "SWA segment frees need host indices; "
                "SGLANG_TPU_REQ_TO_TOKEN_ON_HOST=0 is not supported with SWA"
            )
        full_page_representatives = free_index[::ps]
        # torch_npu's transfer_to_npu aliases Tensor.is_cuda to Tensor.is_npu.
        if not _is_npu and free_index.is_cuda:
            swa_pages = self._free_swa_pages_cuda(full_page_representatives)
        else:
            swa_pages = self._free_swa_pages_none_cuda(full_page_representatives)

        if self._swa_req_ring:
            # Ring slots are owned by the req slot, never lent by the paged
            # allocator; returning them over-credits its available_size().
            return

        if self.free_group is not None:
            # Resolve ownership now, as above.
            self.swa_page_ids_group.append(swa_pages)
            return

        self.swa_attn_allocator.free_page_ids(swa_pages)
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def _free_swa_pages_none_cuda(
        self, full_page_representatives: torch.Tensor
    ) -> torch.Tensor:
        ps = self.page_size
        mapping = self.full_to_swa_index_mapping
        if (
            _is_tpu
            and full_page_representatives.device.type == "cpu"
            and mapping.device.type == "cpu"
        ):
            mapping_np, _ = self._get_mapping_caches(mapping, ps)
            swa_tokens_np = mapping_np[full_page_representatives.numpy()]
            if resolve_level() >= InvariantCheckLevel.WARN:
                expect(
                    _SWA_PEER_MAPPED,
                    torch.from_numpy(swa_tokens_np > 0),
                    msg="caller wants free_full",
                )
            swa_tokens = torch.from_numpy(swa_tokens_np)
        else:
            swa_tokens = mapping[full_page_representatives]
            if resolve_level() >= InvariantCheckLevel.WARN:
                expect(_SWA_PEER_MAPPED, swa_tokens > 0, msg="caller wants free_full")

        if ps == 1:
            swa_pages = swa_tokens
            self.clear_full_to_swa_mapping(full_page_representatives)
        else:
            swa_pages = swa_tokens // ps
            mapping = self.full_to_swa_index_mapping
            if (
                _is_tpu
                and mapping.device.type == "cpu"
                and not self.swa_attn_allocator.debug_mode
                and (mapping.numel() - 1) % ps == 0
            ):
                whole_pages = (full_page_representatives // ps).to(torch.int64)
                self._bump_swa_map_version()
                mapping[:-1].view(-1, ps)[whole_pages] = 0
            else:
                # Both pools page in step (alloc_extend / alloc_decode drive them
                # with one seq_lens), so a rep's peer page is the whole peer page.
                mapping_indices = self._expand_to_full_pages(full_page_representatives)
                if self.swa_attn_allocator.debug_mode:
                    ref = mapping[mapping_indices].cpu()
                    assert torch.equal(
                        torch.sort(swa_pages.cpu())[0],
                        torch.unique(ref[ref > 0] // ps),
                    ), "swa pages do not match the mapped pages"

                self.clear_full_to_swa_mapping(mapping_indices)
        return swa_pages

    def _free_swa_pages_cuda(
        self, full_page_representatives: torch.Tensor
    ) -> torch.Tensor:
        ps = self.page_size
        check_page_mappings = ps > 1 and self.swa_attn_allocator.debug_mode
        swa_pages, peers_mapped, page_mappings_valid = get_and_clear_swa_pages(
            full_page_representatives,
            self.full_to_swa_index_mapping,
            ps,
            check_page_mappings=check_page_mappings,
        )
        expect(_SWA_PEER_MAPPED, peers_mapped, msg="caller wants free_full")
        if check_page_mappings:
            assert page_mappings_valid is not None
            # JIT checks within pages; sorting catches duplicate SWA pages.
            sorted_swa_pages = torch.sort(swa_pages).values
            assert torch.all(page_mappings_valid) & torch.all(
                sorted_swa_pages[1:] != sorted_swa_pages[:-1]
            ), "swa pages do not match the mapped pages"
        return swa_pages

    def _release_swa(self, swa_indices: torch.Tensor):
        if self.page_size > 1:
            # Set-shaped frees only (see free_swa): drop the padding-slot entries
            # the page expansion picked up.
            swa_indices = swa_indices[swa_indices > 0]
        self.swa_attn_allocator.free(swa_indices)
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def free_full(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        # Checked at enqueue: a cache action later in this group may pair the
        # slot again, and that new peer is not this call's to judge.
        mapping = self.full_to_swa_index_mapping
        if resolve_level() >= InvariantCheckLevel.WARN:
            if (
                _is_tpu
                and free_index.device.type == "cpu"
                and mapping.device.type == "cpu"
            ):
                mapping_np, _ = self._get_mapping_caches(mapping, self.page_size)
                ok = torch.from_numpy(mapping_np[free_index.numpy()] == 0)
            else:
                ok = mapping[free_index.to(mapping.device)] == 0
            expect(_SWA_PEER_RELEASED, ok, msg="caller wants free")
        self.full_attn_allocator.free(free_index)
        assert (
            self.full_attn_allocator.available_size() <= self.full_attn_allocator.size
        )

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        # SWA first, as in free(): it reads the mapping that a later cache
        # action in this group may re-point.
        self.free_swa_segment(free_index, start_pos=start_pos)
        self.full_attn_allocator.free_segment(free_index, start_pos=start_pos)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        mapping = self.full_to_swa_index_mapping
        ps = self.page_size
        if resolve_level() >= InvariantCheckLevel.WARN:
            check_index = (
                free_index[::ps]
                if (
                    _is_tpu
                    and mapping.device.type == "cpu"
                    and ps > 1
                    and not self.full_attn_allocator.debug_mode
                )
                else free_index
            )
            expect(
                _SWA_PEER_RELEASED,
                mapping[check_index.to(mapping.device)] == 0,
                msg="caller wants free_segment",
            )
        self.full_attn_allocator.free_segment(free_index, start_pos=start_pos)

    def free_group_begin(self):
        super().free_group_begin()
        self.swa_free_group = []
        self.swa_page_ids_group = []
        # No full-side pile here: the full allocator's own group defers those.
        self.full_attn_allocator.free_group_begin()

    def free_group_end(self):
        super().free_group_end()
        if self.swa_page_ids_group:
            swa_page_ids_group = self.swa_page_ids_group
            self.swa_page_ids_group = []
            if not self._swa_req_ring:
                self.swa_attn_allocator.free_page_ids(torch.cat(swa_page_ids_group))
        if self.swa_free_group:
            swa_free_group = self.swa_free_group
            self.swa_free_group = []
            self._release_swa(torch.cat(swa_free_group))
        self.full_attn_allocator.free_group_end()
        assert (
            self.full_attn_allocator.available_size() <= self.full_attn_allocator.size
        )
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def _expand_to_full_pages(self, indices: torch.Tensor) -> torch.Tensor:
        # Duplicates are kept: deduplicating would be a torch.unique whose
        # data-dependent output shape synchronizes the scheduler stream, and
        # every consumer ends in the paged free's own page dedup anyway.
        base = (indices // self.page_size) * self.page_size
        page_offsets = torch.arange(
            self.page_size, dtype=indices.dtype, device=indices.device
        )
        expanded = (base[:, None] + page_offsets[None, :]).reshape(-1)
        if self.swa_attn_allocator.debug_mode:
            # Reference unique on CPU: the expansion must cover exactly the
            # touched pages, on every caller's real input.
            got = torch.unique(expanded.cpu() // self.page_size)
            ref = torch.unique(indices.cpu() // self.page_size)
            assert torch.equal(got, ref), "expansion page set mismatch"
        return expanded

    def resize(self, config) -> None:
        size_full = int(config.full_max_total_num_tokens)
        size_swa = int(config.swa_max_total_num_tokens)
        self._size_full = size_full
        if not self._swa_req_ring:
            # Ring capacity follows the req slot count, not the token config.
            self._size_swa = size_swa
        for alloc, sz in (
            (self.full_attn_allocator, size_full),
            (self.swa_attn_allocator, size_swa),
        ):
            alloc.size = int(sz)
            if self.page_size > 1:
                alloc.num_pages = int(sz) // self.page_size
        self.clear()

    def clear(self):
        self.swa_attn_allocator.clear()
        self.full_attn_allocator.clear()
        # Note: the last item is -1, we don't clear it, see the comment in __init__
        self.full_to_swa_index_mapping[:-1].fill_(0)
        self._bump_swa_map_version()
        self.free_group = None
        self.swa_free_group = []
        self.swa_page_ids_group = []

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        return self._kvcache.get_cpu_copy(
            indices,
            mamba_indices=mamba_indices,
            req_pool_index=req_pool_index,
        )

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        return self._kvcache.load_cpu_copy(
            kv_cache_cpu,
            indices,
            mamba_indices=mamba_indices,
            req_pool_index=req_pool_index,
        )


class PureSWATokenToKVPoolAllocator(SWATokenToKVPoolAllocator):
    """Single-pool allocator for models whose every layer is sliding-window attention."""

    def __init__(
        self,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: BaseSWAKVPool,
        need_sort: bool,
    ):
        assert page_size == 1
        assert isinstance(kvcache, BaseSWAKVPool)

        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self.need_sort = need_sort
        self._size_full = self._size_swa = size_swa

        self.swa_attn_allocator = TokenToKVPoolAllocator(
            size_swa,
            dtype,
            device,
            kvcache.swa_kv_pool,
            need_sort,
        )
        self.full_attn_allocator = self.swa_attn_allocator

        self.full_to_swa_index_mapping = torch.cat(
            [
                torch.arange(size_swa + page_size, dtype=torch.int64, device=device),
                torch.tensor([-1], dtype=torch.int64, device=device),
            ]
        )

        self.free_pages = None
        self.release_pages = None
        self.free_group = None

        self._kvcache = kvcache
        self.swa_attn_allocator.clear()
        self._kvcache.register_mapping(self.full_to_swa_index_mapping)

    def available_size(self):
        return self.swa_attn_allocator.available_size()

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        from sglang.srt.mem_cache.prefill_budget import SWAPrefillBudget

        return SWAPrefillBudget(
            self,
            tree_cache,
            num_mixed_decode_tokens=num_mixed_decode_tokens,
            all_swa=True,
        )

    def owner_available_size(self):
        """What the token pool can serve now: its full-attention side."""
        return self.full_available_size()

    def full_available_size(self):
        return self.swa_attn_allocator.available_size()

    def swa_available_size(self):
        return self.swa_attn_allocator.available_size()

    def new_pages_available(self, num_full_pages: int, num_swa_pages: int) -> bool:
        avail = self.swa_attn_allocator.available_size() // self.page_size
        return num_full_pages <= avail and num_swa_pages <= avail

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
        return kv_indices

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        # Registered with the KV pool and read by the attention kernels.
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator has no full->SWA mapping to rewrite"
        )

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator has no full->SWA mapping to clear"
        )

    def alloc(self, need_size: int):
        assert self.page_size == 1
        return self.swa_attn_allocator.alloc(need_size)

    def alloc_extend(self, *args, **kwargs):
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator does not support page_size > 1."
        )

    def alloc_decode(self, *args, **kwargs):
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator does not support page_size > 1."
        )

    def alloc_extend_swa_tail(self, *args, **kwargs):
        raise NotImplementedError(
            "PureSWATokenToKVPoolAllocator does not support page_size > 1."
        )

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        if self.free_group is None:
            self.swa_attn_allocator.free(free_index[free_index > 0])
        else:
            self.free_group.append(self._copy_for_free_group(free_index))
        assert self.swa_attn_allocator.available_size() <= self.swa_attn_allocator.size

    def free_swa(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        if self.free_group is None:
            self.swa_attn_allocator.free(free_index[free_index > 0])
        else:
            self.free_group.append(self._copy_for_free_group(free_index))

    def free_swa_segment(self, free_index: torch.Tensor, *, start_pos: int):
        self.free_swa(free_index)

    def free_full(self, free_index: torch.Tensor):
        # All-SWA models have no full-attention pool, so there is nothing to
        # release once the SWA side is gone.
        return

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        # Single pool: the parent's split into an SWA and a full half would
        # release the same slots twice.
        self.free(free_index)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        return

    # Not inherited: the SWA parent's hooks drive the SWA piles and the full
    # allocator's group, which this pure-SWA variant does not have.
    def free_group_begin(self):
        BaseTokenToKVPoolAllocator.free_group_begin(self)

    def free_group_end(self):
        pending, self.free_group = self.free_group, None
        if pending:
            self.free(torch.cat(pending))

    def clear(self):
        self.swa_attn_allocator.clear()
        self.free_group = None


def is_swa_req_ring(allocator) -> bool:
    return isinstance(allocator, SWATokenToKVPoolAllocator) and allocator.swa_req_ring
