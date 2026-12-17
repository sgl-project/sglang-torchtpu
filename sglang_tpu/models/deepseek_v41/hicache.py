# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 host KV tier on the raiden DMA engine (SGLANG_TPU_DSV41_HICACHE).

Why: at Layout 2 the replicated FULL pool holds a few million tokens per rank, and
     AgentX prefixes that fall out of it are recomputed; a host copy turns those
     misses into host-to-device page copies.
What a host page holds: per 256-token FULL page, on every kv_source layer, the
     FP8 main-KV words int32 [R, 128], their fp32 scales [R] and the packed FP8
     index keys int32 [P * 33, 128] (rows per page: 256 / 256 / 66 at ratio 1,
     128 / 128 / 33 at ratio 2). Nothing else has page state a prefix hit
     reuses: the target's SWA lives in per-request windows that encoder replay
     rebuilds on every prefix hit (the pool has no paged SWA under replay), the
     ratio-2 pair rings are request-scoped (reset when a slot is allocated; a
     page boundary leaves no pending pair), the decoder-replay layers keep only
     that window, and the DSpark draft's pool is a per-request ring with no
     kv_source layer. An HBM hit reuses the same pages and rebuilds the rest the
     same way, so restoring those page bytes makes a host hit an HBM hit.
How: raiden copies runs of dim-0 blocks and needs one dim-0 block count across
     the tensors one manager wraps, so the tensors are grouped by (rows per page,
     row bytes), one manager each; a page is a run of rows-per-page blocks.
     ``DSV41HiCacheStrategy`` builds the host pool and a
     ``TpuDMAHybridCacheController`` for the FULL-only tree; the shim's
     whole-batch gate holds the consuming extend until the copies land.
     ``install`` registers it all, and the server-argument resolution, only when
     the flag is on.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from typing import Any, NamedTuple, Optional, Sequence
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.pool_host import HostPoolGroup
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_memory
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_pool_host import TPU_DMA_LAYOUT, TpuDMAHostKVPool
from sglang_tpu.models.deepseek_v41.memory_pool import (
    FULL_PAGE_TOKENS,
    DSV41TPUTokenToKVPool,
)
from sglang_tpu.tpu_dma_hicache import (
    NOOP_EVENT,
    CombinedFutureEvent,
    TransferEvent,
    is_tpu_dma_hicache_backend,
    register_tpu_dma_hicache_backend,
)
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

logger = logging.getLogger(__name__)

# The engine name the host pool builds its copier with; the server argument stays
# --hicache-io-backend raiden.
DSV41_RAIDEN_ENGINE = "raiden_dsv41"
# The V4.1 attention backend; it is the only reader of the pool.
DSV41_ATTENTION_BACKEND = "dsv4"
# At most one counter line per this many seconds (after the first of each kind).
_STATS_LOG_INTERVAL_S = 60.0
# Write-backs row-checked regardless of SGLANG_TPU_DSV41_HICACHE_ROW_CHECK_S, and
# the passed-check count between two log lines after them. Arbitrary.
_ROW_CHECK_FIRST = 4
_ROW_CHECK_LOG_EVERY = 30


# ---------------------------------------------------------------------- #
# The page tensors
# ---------------------------------------------------------------------- #


class PageTensor(NamedTuple):
    """One kv_source buffer a FULL page spans: ``getattr(owner, attr)[index]``
    holds ``rows_per_page`` dim-0 rows of each page, page-major from row 0."""

    name: str
    owner: Any
    attr: str
    index: int
    rows_per_page: int

    def tensor(self) -> torch.Tensor:
        return getattr(self.owner, self.attr)[self.index]

    def row_bytes(self) -> int:
        t = self.tensor()
        return math.prod(t.shape[1:]) * t.element_size()


def page_tensors(pool: DSV41TPUTokenToKVPool) -> tuple[PageTensor, ...]:
    """The FULL-page tensors of ``pool``: per ratio, per kv_source layer, the main
    words, the main scales and the index keys."""
    specs = []
    for ratio in sorted(pool.kv_pools):
        main = pool.kv_pools[ratio]
        if main is None:
            continue
        rows = FULL_PAGE_TOKENS // ratio
        index = pool.index_pools[ratio]
        layout = index.layout
        if layout.page_offset != 0 or rows % layout.page_size:
            raise ValueError(
                f"DSV4.1 HiCache needs index pages from row 0 that tile a FULL "
                f"page; got {layout} at ratio {ratio}"
            )
        index_rows = rows // layout.page_size * layout.page_stride
        for i, layer in enumerate(pool.sources_by_ratio[ratio]):
            specs += [
                PageTensor(f"L{layer}.words", main, "kv_buffer", i, rows),
                PageTensor(f"L{layer}.scales", main, "scale_buffer", i, rows),
                PageTensor(
                    f"L{layer}.index", index, "index_k_with_scale_buffer", i, index_rows
                ),
            ]
    return tuple(specs)


def full_pages(pool: DSV41TPUTokenToKVPool) -> int:
    """FULL page ids the pool's buffers address (page 0 is reserved)."""
    return -(-(pool.full_size + FULL_PAGE_TOKENS) // FULL_PAGE_TOKENS)


def page_bytes(specs: Sequence[PageTensor]) -> int:
    return sum(spec.rows_per_page * spec.row_bytes() for spec in specs)


def _page_runs(
    src_pages: Sequence[int], dst_pages: Sequence[int]
) -> tuple[list[int], list[int], list[int]]:
    """Coalesce consecutive (src, dst) page pairs once per transfer using
    vectorized NumPy diff for long transfers (>= 64 pages)."""
    n = len(src_pages)
    if n == 0:
        return [], [], []
    if n < 64:
        src_off, dst_off, sizes = [], [], []
        for src, dst in zip(src_pages, dst_pages, strict=True):
            if (
                sizes
                and src == src_off[-1] + sizes[-1]
                and dst == dst_off[-1] + sizes[-1]
            ):
                sizes[-1] += 1
            else:
                src_off.append(src)
                dst_off.append(dst)
                sizes.append(1)
        return src_off, dst_off, sizes
    import numpy as np

    src_a = np.asarray(src_pages, dtype=np.int64)
    dst_a = np.asarray(dst_pages, dtype=np.int64)
    if src_a.shape[0] != dst_a.shape[0]:
        raise ValueError("src_pages and dst_pages must have equal length")
    breaks = np.empty(n, dtype=bool)
    breaks[0] = True
    breaks[1:] = (np.diff(src_a) != 1) | (np.diff(dst_a) != 1)
    starts = np.flatnonzero(breaks)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    return (
        src_a[starts].tolist(),
        dst_a[starts].tolist(),
        (ends - starts).tolist(),
    )


def _segments(
    src_pages: Sequence[int], dst_pages: Sequence[int], rows: int
) -> tuple[list[int], list[int], list[int]]:
    """Raiden (src block, dst block, block count) runs copying ``src_pages[i]`` to
    ``dst_pages[i]`` at ``rows`` blocks per page; pages consecutive on both sides
    share one run."""
    from sglang_tpu.envs import extend_host_fast_enabled

    if extend_host_fast_enabled() and len(src_pages) >= 64:
        src_runs, dst_runs, counts = _page_runs(src_pages, dst_pages)
        return (
            [s * rows for s in src_runs],
            [d * rows for d in dst_runs],
            [c * rows for c in counts],
        )
    src_off, dst_off, sizes = [], [], []
    for src, dst in zip(src_pages, dst_pages, strict=True):
        if (
            sizes
            and src * rows == src_off[-1] + sizes[-1]
            and dst * rows == (dst_off[-1] + sizes[-1])
        ):
            sizes[-1] += rows
        else:
            src_off.append(src * rows)
            dst_off.append(dst * rows)
            sizes.append(rows)
    return src_off, dst_off, sizes


# ---------------------------------------------------------------------- #
# The raiden engine
# ---------------------------------------------------------------------- #


def _make_manager(tensors: list[torch.Tensor], host_blocks: int):
    """A raiden manager over ``tensors`` with ``host_blocks`` host blocks each, as
    ``RaidenKVTransfer`` builds its own (no control server)."""
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

    from sglang_tpu.raiden_transfer import _transfer_parallelism

    return KVCacheManager(
        [[t] for t in tensors],
        local_control_port=0,
        host_blocks_to_allocate=host_blocks,
        parallelism=_transfer_parallelism(),
        timeout_s=float(tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()),
        unsafe_skip_buffer_lock=True,
    )


class _Group(NamedTuple):
    rows_per_page: int
    row_bytes: int
    members: tuple[int, ...]
    manager: Any


class DSV41RaidenKVTransfer:
    """``TpuDMAKVTransfer`` over a V4.1 pool's FULL-page tensors, one raiden
    manager per (rows per page, row bytes).

    Raiden keeps raw device pointers of the tensors it wraps, so they are bound
    once and held here: the KV hand-back then writes them in place (``copy_``)
    instead of swapping the pool's references. A transfer refuses to run if the
    pool no longer holds the bound tensors. The pointers stay the pool's memory
    only while every program writing these tensors donates them (torch_tpu's
    ``copy_`` re-points the tensor to the program's output, and ``data_ptr()``
    follows the storage, not the buffer), so sampled write-backs compare raiden's
    host rows with torch's device rows and raise on a difference."""

    def __init__(self, device_pool, num_host_pages: int, draft_pools: tuple = ()):
        if draft_pools:
            raise NotImplementedError("DSV4.1 HiCache copies no draft pool")
        if not isinstance(device_pool, DSV41TPUTokenToKVPool):
            raise TypeError(
                f"{DSV41_RAIDEN_ENGINE} copies DSV41TPUTokenToKVPool pages, got "
                f"{type(device_pool).__name__}"
            )
        self.device_pool = device_pool
        self.num_host_pages = num_host_pages
        self.specs = page_tensors(device_pool)
        pages = full_pages(device_pool)
        for spec in self.specs:
            if spec.tensor().shape[0] != pages * spec.rows_per_page:
                raise ValueError(
                    f"{spec.name} has {spec.tensor().shape[0]} rows, not {pages} "
                    f"pages of {spec.rows_per_page}"
                )
        self._bound = tuple(spec.tensor() for spec in self.specs)
        # Raiden then issues copies on its background thread (read at construction).
        os.environ["RAIDEN_ENABLE_ASYNC_DISPATCH"] = "1"
        keyed: dict[tuple[int, int], list[int]] = {}
        for i, spec in enumerate(self.specs):
            keyed.setdefault((spec.rows_per_page, spec.row_bytes()), []).append(i)
        self.groups = tuple(
            _Group(
                rows_per_page=rows,
                row_bytes=row_bytes,
                members=tuple(members),
                manager=_make_manager(
                    [self._bound[i] for i in members], num_host_pages * rows
                ),
            )
            for (rows, row_bytes), members in keyed.items()
        )
        logger.info(
            "DSV41 HiCache raiden engine: %d tensors in %d managers %s, %d host "
            "pages of %d B",
            len(self.specs),
            len(self.groups),
            [
                (g.rows_per_page, g.row_bytes, [self.specs[i].name for i in g.members])
                for g in self.groups
            ],
            num_host_pages,
            page_bytes(self.specs),
        )
        self._row_check_s = tpu_envs.SGLANG_TPU_DSV41_HICACHE_ROW_CHECK_S.get()
        self._row_checks = 0
        self._last_row_check = 0.0
        if self._row_check_s >= 0:
            # The reserved page 0 into a still-free host page: proves the check's
            # reads at boot and compiles its device gathers before serving.
            self._issue("d2h", [0], [0]).synchronize()
            self._check_rows(device_page=0, host_page=0)

    def _row_check_due(self) -> bool:
        if self._row_check_s < 0:
            return False
        if self._row_checks <= _ROW_CHECK_FIRST:
            return True
        return time.monotonic() - self._last_row_check >= self._row_check_s

    def _check_rows(self, *, device_page: int, host_page: int) -> None:
        """Raise unless raiden's host copy of ``device_page`` (landed in
        ``host_page``) equals the device rows torch reads, first and last row of
        every tensor. The page must not change in between: tree pages under
        write-back stay locked until their ack."""
        start = time.perf_counter()
        bad, nonzero = [], 0
        for group in self.groups:
            rows = (0, group.rows_per_page - 1)
            for layer, member in enumerate(group.members):
                tensor = self._bound[member]
                index = torch.tensor(
                    [device_page * group.rows_per_page + r for r in rows],
                    device=tensor.device,
                )
                device_rows = torch.index_select(tensor, 0, index).cpu().contiguous()
                for k, r in enumerate(rows):
                    want = device_rows[k].numpy().tobytes()
                    got = group.manager.read_block_bytes(
                        layer, host_page * group.rows_per_page + r
                    )
                    nonzero += any(want)
                    if got != want:
                        bad.append(f"{self.specs[member].name} row {r}")
        self._row_checks += 1
        self._last_row_check = time.monotonic()
        if bad:
            raise RuntimeError(
                f"DSV4.1 HiCache row check: device page {device_page} -> host page "
                f"{host_page} differs on {len(bad)} rows ({', '.join(bad[:6])}): "
                "raiden copies memory the pool no longer uses, so a program wrote "
                "these tensors without donating them; host hits would be stale"
            )
        if self._row_checks <= _ROW_CHECK_FIRST + 1 or not (
            self._row_checks % _ROW_CHECK_LOG_EVERY
        ):
            logger.info(
                "DSV41 HiCache row check %d passed: device page %d -> host page %d, "
                "%d tensors, %d nonzero rows, %.1f ms",
                self._row_checks,
                device_page,
                host_page,
                len(self.specs),
                nonzero,
                (time.perf_counter() - start) * 1e3,
            )

    def _check_bound(self) -> None:
        for spec, bound in zip(self.specs, self._bound):
            if spec.tensor() is not bound:
                raise RuntimeError(
                    f"DSV4.1 HiCache: the pool replaced {spec.name} after raiden "
                    "bound it; a copy now would read or write a stale buffer"
                )

    def _issue(self, op: str, src_pages, dst_pages) -> TransferEvent:
        from sglang_tpu.envs import extend_host_fast_enabled
        from sglang_tpu.raiden_transfer import RaidenFutureEvent

        self._check_bound()
        if not src_pages:
            return NOOP_EVENT
        events = []
        if extend_host_fast_enabled():
            src_runs, dst_runs, counts = _page_runs(src_pages, dst_pages)
            for group in self.groups:
                r = group.rows_per_page
                args = (
                    [s * r for s in src_runs],
                    [d * r for d in dst_runs],
                    [c * r for c in counts],
                )
                future = getattr(group.manager, op)(*args)
                events.append(RaidenFutureEvent(future))
            return CombinedFutureEvent(events)
        for group in self.groups:
            args = _segments(src_pages, dst_pages, group.rows_per_page)
            future = getattr(group.manager, op)(*args)
            events.append(RaidenFutureEvent(future))
        return CombinedFutureEvent(events)

    def backup(self, device_pages: list[int], host_pages: list[int]) -> TransferEvent:
        event = self._issue("d2h", device_pages, host_pages)
        if device_pages and self._row_check_due():
            # Blocks this write-back (and torch's read waits for in-flight
            # forwards); once a minute by default.
            event.synchronize()
            self._check_rows(device_page=device_pages[-1], host_page=host_pages[-1])
        return event

    def load(self, host_pages: list[int], device_pages: list[int]) -> TransferEvent:
        return self._issue("h2d", host_pages, device_pages)


def _raiden_engine(device_pool, num_host_pages: int, draft_pools: tuple = ()):
    return DSV41RaidenKVTransfer(device_pool, num_host_pages, draft_pools=draft_pools)


# ---------------------------------------------------------------------- #
# The host pool
# ---------------------------------------------------------------------- #


def host_tokens(pool: DSV41TPUTokenToKVPool, *, page_bytes_: int) -> int:
    """Host pool tokens per rank: SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS, else
    --hicache-size GB, else --hicache-ratio x the FULL pool."""
    tokens = tpu_envs.SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS.get()
    if tokens > 0:
        return tokens
    memory = get_memory()
    if memory.hicache_size > 0:
        return int(memory.hicache_size * 1e9) // page_bytes_ * FULL_PAGE_TOKENS
    return int(pool.full_size * memory.hicache_ratio)


class DSV41TPUDMAHostKVPool(TpuDMAHostKVPool):
    """Host pages of a V4.1 pool's FULL-page tensors, in raiden host memory.

    Sized in tokens of the FULL pool (``full_size``): the core pool's ``size``
    counts SWA tokens, which are not offloaded."""

    io_backend = DSV41_RAIDEN_ENGINE

    def __init__(self, device_pool: DSV41TPUTokenToKVPool, *, page_size: int):
        if page_size != FULL_PAGE_TOKENS:
            raise ValueError(f"DSV4.1 HiCache pages are {FULL_PAGE_TOKENS} tokens")
        self.draft_pools = ()
        self.dtype = device_pool.store_dtype
        self.start_layer = device_pool.start_layer
        self.end_layer = device_pool.end_layer
        self.layer_num = device_pool.layer_num
        self.device_pool = device_pool
        self.pool_label = "kv"
        self.page_size = page_size
        self.layout = TPU_DMA_LAYOUT
        self.pin_memory = False
        self.device = "cpu"
        self._device_page_translator = None
        self._host_page_translator = None
        self.size_per_token = self.get_size_per_token()
        tokens = host_tokens(
            device_pool, page_bytes_=self.size_per_token * FULL_PAGE_TOKENS
        )
        self.page_num = max(1, -(-tokens // page_size))
        self.size = self.page_num * page_size
        requested_bytes = self.size * self.size_per_token
        self._admit(requested_bytes)
        logger.info(
            "DSV41 HiCache host pool: %d pages (%d tokens, %.2f GB, %d B/token) per "
            "rank over a %d-token FULL pool; write_policy=%s load_sync=%s",
            self.page_num,
            self.size,
            requested_bytes / 1e9,
            self.size_per_token,
            device_pool.full_size,
            get_memory().hicache_write_policy,
            tpu_envs.SGLANG_TPU_DSV41_HICACHE_LOAD_SYNC.get(),
        )
        from sglang_tpu.tpu_dma_hicache import create_tpu_dma_kv_transfer

        self.transfer = create_tpu_dma_kv_transfer(
            self.io_backend, device_pool, self.page_num
        )
        self.lock = threading.RLock()
        self.clear()

    @staticmethod
    def _admit(requested_bytes: int) -> None:
        from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

        _, available_bytes = host_memory_preflight([requested_bytes])
        if requested_bytes > available_bytes:
            raise ValueError(
                f"DSV4.1 HiCache needs {requested_bytes / 1e9:.2f} GB of host memory, "
                f"{available_bytes / 1e9:.2f} GB is free; lower "
                "SGLANG_TPU_DSV41_HICACHE_HOST_TOKENS"
            )

    def get_size_per_token(self) -> int:
        return page_bytes(page_tensors(self.device_pool)) // self.page_size

    def clear(self) -> None:
        with self.lock:
            self.free_pages = deque(range(self.page_num))


# ---------------------------------------------------------------------- #
# The controller
# ---------------------------------------------------------------------- #


class _Stats:
    """Load-back and write-through counters, logged at most once a minute."""

    def __init__(self, page_size: int):
        self.page_size = page_size
        self.loads = self.load_pages = 0
        self.writes = self.write_pages = 0
        self.load_sync_s = 0.0
        self._last_log = 0.0

    def count(self, *, load: bool, tokens: int, host_pool) -> None:
        pages = tokens // self.page_size
        if load:
            first = self.loads == 0
            self.loads += 1
            self.load_pages += pages
        else:
            first = self.writes == 0
            self.writes += 1
            self.write_pages += pages
        now = time.monotonic()
        if first or now - self._last_log >= _STATS_LOG_INTERVAL_S:
            self._last_log = now
            used = host_pool.page_num - len(host_pool.free_pages)
            logger.info(
                "DSV41 HiCache: load_backs=%d load_tokens=%d write_throughs=%d "
                "write_tokens=%d host_pages_used=%d/%d load_sync_s=%.3f",
                self.loads,
                self.load_pages * self.page_size,
                self.writes,
                self.write_pages * self.page_size,
                used,
                host_pool.page_num,
                self.load_sync_s,
            )


class DSV41TpuDMAHybridCacheController(TpuDMAHybridCacheController):
    """The TPU DMA hybrid controller with the V4.1 load fence and counters."""

    @classmethod
    def create_for_backend(cls, *args, **kwargs):
        return cls(*args, **kwargs)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._load_sync = tpu_envs.SGLANG_TPU_DSV41_HICACHE_LOAD_SYNC.get()
        self.dsv41_stats = _Stats(self.page_size)

    def _host_pool(self):
        return self.mem_pool_host.anchor_entry.host_pool

    def start_writing(self) -> None:
        tokens = sum(len(op.device_indices) for op in self.write_queue)
        super().start_writing()
        if tokens:
            self.dsv41_stats.count(
                load=False, tokens=tokens, host_pool=self._host_pool()
            )

    def start_loading(self) -> int:
        tokens = sum(len(op.device_indices) for op in self.load_queue)
        if tokens and self._load_sync and self.kv_free_fence is not None:
            start = time.perf_counter()
            self.kv_free_fence.wait_for_in_flight()
            self.dsv41_stats.load_sync_s += time.perf_counter() - start
        producer = super().start_loading()
        if tokens:
            self.dsv41_stats.count(
                load=True, tokens=tokens, host_pool=self._host_pool()
            )
        return producer


# ---------------------------------------------------------------------- #
# The stack strategy
# ---------------------------------------------------------------------- #


def _check_supported(kvcache, params, storage_backend: Optional[str]) -> None:
    problems = []
    if not isinstance(kvcache, DSV41TPUTokenToKVPool):
        problems.append(f"the pool is {type(kvcache).__name__}, not the V4.1 TPU pool")
    elif kvcache.request_window is None or kvcache.swa_kv_pool is not None:
        problems.append(
            "the target SWA is paged: the tier copies no SWA, so it needs "
            "--enable-encoder-swa-bounded-replay (per-request windows)"
        )
    if storage_backend is not None:
        problems.append(f"no L3 storage (--hicache-storage-backend {storage_backend})")
    if params.mtp_draft_device_pools or params.sidecar_draft_device_pools:
        problems.append("no packed or sidecar draft KV")
    if problems:
        raise ValueError("SGLANG_TPU_DSV41_HICACHE: " + "; ".join(problems))


class DSV41HiCacheStrategy(hybrid_pool_assembler.StackStrategy):
    """Host stack of the FULL-only tree over a ``DSV41TPUTokenToKVPool``.

    Registered ahead of core's DeepSeek-V4 strategy, whose host pools read CUDA
    buffer descriptions the TPU pool does not have."""

    def matches(self, kvcache, components) -> bool:
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        # Every V4 pool, so a pool this tier cannot copy fails in build, loudly.
        return (
            isinstance(kvcache, DeepSeekV4TokenToKVPool)
            and components == {ComponentType.FULL}
            and is_tpu_dma_hicache_backend(get_memory().hicache_io_backend)
        )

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
    ) -> hybrid_pool_assembler.StackBuildResult:
        _check_supported(kvcache, params, storage_backend)
        host_pool = DSV41TPUDMAHostKVPool(kvcache, page_size=params.page_size)
        layers = kvcache.layer_num
        host_pool_group = HostPoolGroup(
            [
                hybrid_pool_assembler.build_pool_entry(
                    name=PoolName.KV,
                    host_pool=host_pool,
                    device_pool=kvcache,
                    layer_mapping={layer: layer for layer in range(layers)},
                    transfer_layer_id_max=layers,
                    is_anchor=True,
                )
            ]
        )
        cache_controller = hybrid_pool_assembler._build_cache_controller(
            params=params,
            host_pool_group=host_pool_group,
            transfer_layer_id_max=layers,
            load_cache_event=load_cache_event,
            storage_backend=None,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=None,
            enable_storage_metrics=enable_storage_metrics,
            cache_controller_cls=DSV41TpuDMAHybridCacheController,
        )
        return hybrid_pool_assembler.StackBuildResult(
            host_pool_group=host_pool_group,
            cache_controller=cache_controller,
            component_host_pools={ComponentType.FULL: host_pool},
            pools_desc=(
                f"DSV4.1 FULL pages ({len(host_pool.transfer.specs)} kv_source "
                "tensors: main words, scales, index K)"
            ),
        )


# ---------------------------------------------------------------------- #
# Server arguments
# ---------------------------------------------------------------------- #


def _resolve_hicache_args(server_args, previous) -> None:
    """handle_hicache_ratio_default: turn the tier's server arguments on. The host
    size is the tier's own (``host_tokens``), so auto-sizing stays off."""
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.arg_groups.overrides import declare_resolution

    cfg = resolving_view(server_args)
    wanted = {
        "enable_hierarchical_cache": True,
        "hicache_io_backend": "raiden",
        "hicache_mem_layout": "page_first_fused",
        "hicache_write_policy": tpu_envs.SGLANG_TPU_DSV41_HICACHE_WRITE_POLICY.get(),
        "hicache_host_memory_fraction": None,
    }
    fields = {k: v for k, v in wanted.items() if getattr(cfg, k) != v}
    if fields:
        declare_resolution(server_args, "SGLANG_TPU_DSV41_HICACHE", **fields)
    previous(server_args)


def _allow_dsv41_offload(server_args, previous) -> None:
    """handle_hicache: accept a TPU DMA engine for the V4.1 attention backend,
    which ``validate_kv_offload_pools`` rejects as an MLA model without a host
    pool; ``DSV41HiCacheStrategy`` is that host pool."""
    from sglang_tpu import tpu_platform

    original = tpu_platform.validate_kv_offload_pools

    def validate(*, io_backend, attention_backend, attention_backends, **kwargs):
        backends = {b for b in (attention_backend, *attention_backends) if b}
        if is_tpu_dma_hicache_backend(io_backend) and backends == {
            DSV41_ATTENTION_BACKEND
        }:
            return
        original(
            io_backend=io_backend,
            attention_backend=attention_backend,
            attention_backends=attention_backends,
            **kwargs,
        )

    with patch.object(tpu_platform, "validate_kv_offload_pools", validate):
        previous(server_args)


# ---------------------------------------------------------------------- #
# The DSpark draft
# ---------------------------------------------------------------------- #


def no_draft_host_copy(original, worker):
    """AROUND BaseSpecWorker._build_hicache_draft_plan: a V4.1 target's DSpark draft
    gets no host copy. Its pool is a per-request ring with no kv_source page,
    which the draft refills from the replayed target rows on any prefix hit;
    the core plan would make it a sidecar that this tier refuses."""
    from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan

    target_runner = worker.target_worker.model_runner
    if not isinstance(target_runner.token_to_kv_pool, DSV41TPUTokenToKVPool):
        return original(worker)
    target_runner.mtp_draft_device_pools = ()
    target_runner.mtp_draft_mamba_pools = ()
    return HiCacheDraftPlan()


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.speculative.base_spec_worker.BaseSpecWorker"
            "._build_hicache_draft_plan",
            no_draft_host_copy,
            HookType.AROUND,
        )
    ]


_installed = False


def install() -> None:
    """Register the engine, the stack strategy and the argument resolution, once
    per process, when SGLANG_TPU_DSV41_HICACHE is on; nothing otherwise."""
    global _installed
    if _installed or not tpu_envs.SGLANG_TPU_DSV41_HICACHE.get():
        return
    _installed = True
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook

    register_tpu_dma_hicache_backend(DSV41_RAIDEN_ENGINE, _raiden_engine)
    hybrid_pool_assembler.register_stack_strategy(DSV41HiCacheStrategy())
    register_resolution_hook("handle_hicache_ratio_default")(_resolve_hicache_args)
    register_resolution_hook("handle_hicache")(_allow_dsv41_offload)
    logger.info("SGLANG_TPU_DSV41_HICACHE: DSV4.1 host KV tier installed")
