import logging
from typing import Dict, Optional

import torch

from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.utils import get_num_new_pages
from sglang.srt.platforms import current_platform
from sglang.srt.utils import is_npu
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect

logger = logging.getLogger(__name__)

_is_npu = is_npu()

if _is_npu:
    import torch_npu

    from sglang.srt.hardware_backend.npu.allocator_npu import (
        NPUPagedTokenToKVPoolAllocator,
    )


# free_swa releases whatever the mapping points at, so an entry that reads as the
# padding slot would push slot 0 into the SWA free list and hand it out twice.
_SWA_PEER_MAPPED = Invariant("swa.peer_mapped", Bucket.FATAL_UNCONTAINABLE, IsTrue())
# free_full leaves the mapping alone, so a live entry would strand its SWA peer.
_SWA_PEER_RELEASED = Invariant("swa.peer_released", Bucket.GUARD, IsTrue())


class SWATokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """Allocator for SWA hybrid KV cache."""

    # Class defaults so subclasses that bypass this __init__ read False: the
    # per-request SWA ring (BaseSWAKVPool.swa_req_ring_size), and a host-resident
    # full-to-SWA mapping (only this __init__ places the mapping on the host).
    _swa_req_ring = False
    # The SWA sub-allocator's page when finer than the full one; None pages
    # both sides alike (and covers subclasses that bypass this __init__).
    _swa_page_size: Optional[int] = None
    _mapping_on_host = False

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
        swa_page_size: Optional[int] = None,
    ):
        assert isinstance(kvcache, BaseSWAKVPool)
        self._size_full = size
        self._size_swa = size_swa
        self.dtype = dtype
        self.device = device
        self.page_size = page_size
        # The SWA sub-allocator may page finer than the full one: a window
        # page divides the full page, so every window page lies inside one
        # full page and window page boundaries stay at sequence positions
        # that are multiples of swa_page_size on both sides.
        if swa_page_size is not None and swa_page_size != page_size:
            assert swa_page_size > 1 and page_size % swa_page_size == 0, (
                f"swa_page_size {swa_page_size} must divide page_size {page_size}"
            )
            self._swa_page_size = swa_page_size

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
                self.swa_page_size,
                dtype,
                device,
                swa_kv_pool,
                need_sort,
            )
        # Trailing -1: a last_loc of -1 (no prefix) indexes it, so alloc_extend and
        # alloc_decode see -1 on the SWA side as well.
        # Where the index bookkeeping that drives this mapping (last_loc and
        # free_index) is host-resident (TPU, #29), the platform keeps the mapping
        # on CPU too: the hot translate / free_swa / attention-metadata-host paths
        # then gather without a device round-trip. Alloc writes carry device
        # indices and align to mapping.device explicitly. NPU/CUDA keep it on the
        # accelerator. Read once here: every method below follows this placement.
        self._mapping_on_host = current_platform.keeps_swa_index_mapping_on_host()
        mapping_device = "cpu" if self._mapping_on_host else device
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
            assert self.swa_page_size == self.page_size, (
                "per-request SWA ring: the ring pages with the full allocator"
            )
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
    def swa_page_size(self) -> int:
        return self.page_size if self._swa_page_size is None else self._swa_page_size

    @property
    def finer_swa_pages(self) -> bool:
        """Whether the window pool pages finer than the full pool."""
        return self._swa_page_size is not None

    def check_decode_capacity(
        self,
        *,
        num_tokens: int,
        tree_cache,
        requests=None,
        spec_algorithm=None,
    ) -> bool:
        # A request can cross a window page without crossing a full page, so a
        # count of full-page crossings undercounts the window side. The
        # non-speculative step takes one token per request at kv_committed_len.
        if (
            not self.finer_swa_pages
            or requests is None
            or (spec_algorithm is not None and not spec_algorithm.is_none())
        ):
            return super().check_decode_capacity(
                num_tokens=num_tokens,
                tree_cache=tree_cache,
                requests=requests,
                spec_algorithm=spec_algorithm,
            )
        # num_tokens must cover the full-page crossings of the same tokens, as
        # ScheduleBatch.new_tokens_required_next_decode counts them.
        swa_tokens = self.swa_page_size * sum(
            1 for r in requests if r.kv.kv_committed_len % self.swa_page_size == 0
        )
        if (
            tree_cache is not None
            and tree_cache.supports_prefix_sharing()
            and (
                self.full_available_size() < num_tokens
                or self.swa_available_size() < swa_tokens
            )
        ):
            from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

            # Each pool evicts only its own shortfall: a step that crosses a
            # window page only must not evict reusable full-attention prefixes.
            tree_cache.evict_for_alloc(
                KVDemand(
                    full_tokens=num_tokens,
                    window_tokens={
                        name: swa_tokens for name in self.window_pool_names()
                    },
                )
            )
        return (
            self.full_available_size() >= num_tokens
            and self.swa_available_size() >= swa_tokens
        )

    @property
    def extend_indices_on_host(self) -> bool:
        return (
            self.full_attn_allocator.extend_indices_on_host
            and self.swa_attn_allocator.extend_indices_on_host
            and self.full_to_swa_index_mapping.device.type == "cpu"
        )

    @property
    def swa_ring_cost_tokens(self) -> int:
        return self._swa_ring_cost

    @property
    def index_dtype(self) -> torch.dtype:
        return self.full_attn_allocator.index_dtype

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
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        return (BaseSWAKVPool.WINDOW_SUB_POOL,)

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

    def evict_for_decode(self, tree_cache, seq_lens_cpu: torch.Tensor) -> None:
        """Make room for one decode token per request when the window pool pages
        finer than the full one, each pool evicting for its own page crossings."""
        assert self.finer_swa_pages
        if tree_cache is None or not tree_cache.supports_prefix_sharing():
            return
        from sglang.srt.mem_cache.kv.alloc.demand import KVDemand

        full_tokens = self.page_size * get_num_new_pages(
            seq_lens_cpu, self.page_size, decode=True
        )
        swa_tokens = self.swa_page_size * get_num_new_pages(
            seq_lens_cpu, self.swa_page_size, decode=True
        )
        if (
            self.full_available_size() < full_tokens
            or self.swa_available_size() < swa_tokens
        ):
            tree_cache.evict_for_alloc(
                KVDemand(
                    full_tokens=full_tokens,
                    window_tokens={
                        name: swa_tokens for name in self.window_pool_names()
                    },
                )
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
        return self.translate_loc_from_full_to_swa(kv_indices)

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
            num_swa_pages
            <= self.swa_attn_allocator.available_size() // self.swa_page_size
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
        num_new_swa_pages = (
            num_new_pages
            if self.swa_page_size == self.page_size
            else get_num_new_pages(
                seq_lens=seq_lens_cpu,
                page_size=self.swa_page_size,
                prefix_lens=prefix_lens_cpu,
            )
        )
        if not self.new_pages_available(num_new_pages, num_new_swa_pages):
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

        # A page-aligned prefix leaves no partial page to continue, so the inner
        # allocator never reads last_loc; skip the translate, a D2H read when the
        # mapping lives on the host.
        if bool((prefix_lens_cpu % self.page_size).any()):
            swa_last_loc = self.translate_loc_from_full_to_swa(last_loc)
        else:
            swa_last_loc = last_loc
        swa_alloc_kwargs = {"num_new_pages": num_new_swa_pages, **host_kwargs}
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
        return_host: bool = False,
    ):
        """Allocate full KV for the whole extend and SWA KV only for the tail.

        ``return_host``: return the full-attention locations on the host and
        skip their upload, for a caller that writes them into a host-resident
        request table. Needs allocators that compute indices on the host
        (``extend_indices_on_host``) and no per-request SWA ring."""
        assert self.page_size > 1
        assert len(seq_lens_cpu) == 1, "SWA tail allocation currently supports bs=1"
        assert len(prefix_lens_cpu) == 1
        assert 0 <= swa_tail_len <= extend_num_tokens
        if return_host and not self.extend_indices_on_host:
            raise ValueError(
                "return_host needs allocators that compute extend indices on the host"
            )

        num_full_pages = get_num_new_pages(
            seq_lens=seq_lens_cpu, page_size=self.page_size, prefix_lens=prefix_lens_cpu
        )
        num_swa_pages = (swa_tail_len + self.swa_page_size - 1) // self.swa_page_size
        if not self.new_pages_available(num_full_pages, num_swa_pages):
            return None

        if self._swa_req_ring:
            if return_host:
                # A ring's rows are not fenced: a P/D receive into them needs
                # the upload's read-back wait.
                raise ValueError(
                    "return_host is not supported with a per-request SWA ring"
                )
            # See alloc_extend: full KV only.
            return self.full_attn_allocator.alloc_extend(
                prefix_lens,
                prefix_lens_cpu,
                seq_lens,
                seq_lens_cpu,
                last_loc,
                extend_num_tokens,
                num_new_pages=num_full_pages,
            )

        # Allocators that compute indices on the host (TPU) also keep the
        # full-to-SWA mapping there: take host indices and upload the full
        # ones once, instead of reading device indices back for the mapping
        # (a read-back that waits for the queued forward).
        on_host = self.extend_indices_on_host
        host_kwargs = {"return_host": True} if on_host else {}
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
        alloc_full_indices_host = alloc_full_indices if on_host else None
        if on_host and not return_host:
            alloc_full_indices = alloc_full_indices_host.to(
                self.device, non_blocking=True
            )

        if swa_tail_len == 0:
            return alloc_full_indices

        device = "cpu" if on_host else self.device
        swa_prefix_lens = torch.zeros((1,), dtype=torch.int64, device=device)
        swa_prefix_lens_cpu = torch.zeros((1,), dtype=torch.int64)
        swa_seq_lens = async_h2d([swa_tail_len], dtype=torch.int64, device=device)
        swa_seq_lens_cpu = torch.tensor([swa_tail_len], dtype=torch.int64)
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
        mapping_full_indices = (
            alloc_full_indices_host
            if on_host
            else alloc_full_indices.to(self.full_to_swa_index_mapping.device)
        )
        self.set_full_to_swa_mapping(
            mapping_full_indices[-swa_tail_len:], alloc_swa_indices
        )
        if swa_tail_len < extend_num_tokens:
            self.clear_full_to_swa_mapping(mapping_full_indices[:-swa_tail_len])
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

        if self.finer_swa_pages:
            # The two sides cross pages at different tokens: check both before
            # either allocator takes a page, so a refusal leaves nothing behind.
            full_pages = get_num_new_pages(seq_lens_cpu, self.page_size, decode=True)
            swa_pages = get_num_new_pages(seq_lens_cpu, self.swa_page_size, decode=True)
            if not self.new_pages_available(full_pages, swa_pages):
                return None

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
        elif self._mapping_on_host:
            # Host-resident mapping; align the device alloc indices to it.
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
        # can re-point free_index at a different SWA slot. The full side returns
        # every page a slot touches, so with finer window pages the window side
        # returns every window peer of those pages, not only the touched ones.
        if self.finer_swa_pages:
            # Once per page: the touched full pages, every slot of each.
            mapping = self.full_to_swa_index_mapping
            pages = torch.unique(
                free_index.to(mapping.device, torch.int64) // self.page_size
            )
            self.free_swa(
                self._expand_to_full_pages(pages * self.page_size),
                whole_full_pages=True,
            )
        else:
            self.free_swa(free_index)
        self.free_full(free_index)

    def set_full_to_swa_mapping(
        self, full_indices: torch.Tensor, swa_indices: torch.Tensor
    ) -> None:
        if full_indices.numel() == 0:
            return
        assert full_indices.numel() == swa_indices.numel()
        mapping = self.full_to_swa_index_mapping
        if self._mapping_on_host:
            # Host-resident mapping (see __init__) while alloc indices are
            # device-resident; align both operands to the mapping's device.
            # (TODO Qinghan: int64 is not native on TPU; further optimization needed)
            mapping[full_indices.to(mapping.device, torch.int64)] = swa_indices.to(
                mapping.device, mapping.dtype
            )
        else:
            full_indices = full_indices.to(torch.int64)
            swa_indices = swa_indices.to(mapping.dtype)
            mapping[full_indices] = swa_indices

    def clear_full_to_swa_mapping(self, full_indices: torch.Tensor) -> None:
        if full_indices.numel() == 0:
            return
        if self._mapping_on_host:
            # Host-resident mapping (see __init__) while the alloc indices are
            # device-resident; align to the mapping's device before clearing.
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

    def free_swa(self, free_index: torch.Tensor, *, whole_full_pages: bool = False):
        """Release the SWA peers of an arbitrary slot set and clear their mapping.
        No-op for a per-request ring, which owns no paged SWA peers. Otherwise
        synchronizes at page_size > 1; kv-row segments use free_swa_segment().
        ``whole_full_pages``: the set already lists every slot of each page it
        touches, so it needs no expansion."""
        if self._swa_req_ring or free_index.numel() == 0:
            return

        if self._mapping_on_host:
            # Host-resident mapping, and the free_index bookkeeping is host-side
            # too (TPU, #29/#107). Gather/scatter on the mapping's device using
            # the raw (non-page-expanded) indices; free() handles placement.
            # Do NOT route through _expand_to_full_pages here — its torch.unique
            # produces a variable output shape and reintroduces the per-page TPU
            # recompiles the host-resident redesign removed.
            mapping = self.full_to_swa_index_mapping
            idx = free_index.to(mapping.device)
            if self.finer_swa_pages and not whole_full_pages:
                # The paged free returns each window page a slot touches, so
                # clear every slot mapped into those pages. Host-side (the
                # mapping's device), fixed-shape: no device recompile.
                idx = self._expand_to_full_pages(idx, page_size=self.swa_page_size)
            swa_indices = mapping[idx]
            swa_indices = swa_indices[swa_indices > 0]
            mapping[idx] = 0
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
        # the padding slot; `_release_swa` filters them once per group. It
        # covers the window pages the slots touch, which never reach outside
        # their full page (swa_page_size divides page_size).
        mapping_indices = (
            free_index
            if whole_full_pages
            else self._expand_to_full_pages(free_index, page_size=self.swa_page_size)
        )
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
        ps = self.swa_page_size
        assert start_pos % ps == 0, f"segment start {start_pos} is not page-aligned"
        if self._mapping_on_host:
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
        ps = self.swa_page_size
        swa_tokens = self.full_to_swa_index_mapping[full_page_representatives]
        expect(_SWA_PEER_MAPPED, swa_tokens > 0, msg="caller wants free_full")

        if ps == 1:
            swa_pages = swa_tokens
            mapping_indices = full_page_representatives
        else:
            swa_pages = swa_tokens // ps
            # alloc_extend / alloc_decode drive both pools with one seq_lens and
            # the window page divides the full page, so a rep's window page is
            # the peer of the ps full slots starting at the rep.
            mapping_indices = self._expand_to_full_pages(
                full_page_representatives, page_size=ps
            )
            if self.swa_attn_allocator.debug_mode:
                ref = self.full_to_swa_index_mapping[mapping_indices].cpu()
                assert torch.equal(
                    torch.sort(swa_pages.cpu())[0],
                    torch.unique(ref[ref > 0] // ps),
                ), "swa pages do not match the mapped pages"

        self.clear_full_to_swa_mapping(mapping_indices)
        return swa_pages

    def _free_swa_pages_cuda(
        self, full_page_representatives: torch.Tensor
    ) -> torch.Tensor:
        ps = self.swa_page_size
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
        if self.swa_page_size > 1:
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
        expect(
            _SWA_PEER_RELEASED,
            mapping[free_index.to(mapping.device)] == 0,
            msg="caller wants free",
        )
        self.full_attn_allocator.free(free_index)
        assert (
            self.full_attn_allocator.available_size() <= self.full_attn_allocator.size
        )

    def free_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        # SWA first, as in free(): it reads the mapping that a later cache
        # action in this group may re-point.
        if self.finer_swa_pages:
            # The full side returns the whole last page, so the window side
            # returns every window peer of each full page the segment touches.
            # The start is full-page aligned: one slot per full page.
            assert start_pos % self.page_size == 0, (
                f"segment start {start_pos} is not page-aligned"
            )
            mapping = self.full_to_swa_index_mapping
            page_slots = free_index[:: self.page_size].to(mapping.device, torch.int64)
            self.free_swa(self._expand_to_full_pages(page_slots), whole_full_pages=True)
        else:
            self.free_swa_segment(free_index, start_pos=start_pos)
        self.full_attn_allocator.free_segment(free_index, start_pos=start_pos)

    def free_full_segment(self, free_index: torch.Tensor, *, start_pos: int):
        if free_index.numel() == 0:
            return
        mapping = self.full_to_swa_index_mapping
        expect(
            _SWA_PEER_RELEASED,
            mapping[free_index.to(mapping.device)] == 0,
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

    def _expand_to_full_pages(
        self, indices: torch.Tensor, *, page_size: Optional[int] = None
    ) -> torch.Tensor:
        # Duplicates are kept: deduplicating would be a torch.unique whose
        # data-dependent output shape synchronizes the scheduler stream, and
        # every consumer ends in the paged free's own page dedup anyway.
        # ``page_size`` (default: the full page) is the block to expand to.
        ps = self.page_size if page_size is None else page_size
        base = (indices // ps) * ps
        page_offsets = torch.arange(ps, dtype=indices.dtype, device=indices.device)
        expanded = (base[:, None] + page_offsets[None, :]).reshape(-1)
        if self.swa_attn_allocator.debug_mode:
            # Reference unique on CPU: the expansion must cover exactly the
            # touched pages, on every caller's real input.
            got = torch.unique(expanded.cpu() // ps)
            ref = torch.unique(indices.cpu() // ps)
            assert torch.equal(got, ref), "expansion page set mismatch"
        return expanded

    def resize(self, config) -> None:
        size_full = int(config.full_max_total_num_tokens)
        size_swa = int(config.swa_max_total_num_tokens)
        self._size_full = size_full
        if not self._swa_req_ring:
            # Ring capacity follows the req slot count, not the token config.
            self._size_swa = size_swa
        for alloc, sz, ps in (
            (self.full_attn_allocator, size_full, self.page_size),
            (self.swa_attn_allocator, size_swa, self.swa_page_size),
        ):
            alloc.size = int(sz)
            if ps > 1:
                alloc.num_pages = int(sz) // ps
        self.clear()

    def clear(self):
        self.swa_attn_allocator.clear()
        self.full_attn_allocator.clear()
        # Note: the last item is -1, we don't clear it, see the comment in __init__
        self.full_to_swa_index_mapping[:-1].fill_(0)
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
        # One pool, one page: nothing builds this allocator with a finer window.
        assert not self.finer_swa_pages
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


def finer_window_pages(allocator) -> bool:
    """Whether ``allocator`` pages its window pool finer than its full pool."""
    return (
        isinstance(allocator, SWATokenToKVPoolAllocator) and allocator.finer_swa_pages
    )


def window_page_size_of(allocator) -> int:
    """The page an allocator hands out and retires window rows in: the SWA
    allocator's own SWA page, the full page for every other allocator."""
    if isinstance(allocator, SWATokenToKVPoolAllocator):
        return allocator.swa_page_size
    return allocator.page_size
