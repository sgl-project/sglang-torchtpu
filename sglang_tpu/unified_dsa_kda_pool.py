# SPDX-License-Identifier: Apache-2.0
"""Unified KV pool for DSA + KDA hybrids (GLM-5.3-Flash): one page pool for both.

With ``--enable-unified-memory`` the KDA recurrent state of a request lives in
pages of the DSA KV pool instead of a pool of its own, so the split between
attention tokens and recurrent state follows the workload instead of
``--max-mamba-cache-size``.

Units. A page id ``p`` names row ``p`` of every DSA layer's buffers: the NoPE
buffer (``[P, page_size, 4, 128]`` uint8, 64 KiB at page 128) and the index-key
buffer (``[P, rows, 4, 256]`` uint8, 8 KiB). A state slot owns ``U`` page ids.
One KDA head's recurrent state (``d_k x d_v`` f32, 64 KiB) fills one NoPE row,
and one eighth of the layer's conv taps (``(K-1) * conv_dim / H`` f32) fits in the
index-key row of the same ``(buffer, page)``. GLM-5.3-Flash at TP8 has 11 DSA
layers, 34 KDA layers and 8 KDA heads per rank: 272 head positions over 11
buffers, so ``U = 25`` pages (3 positions unused), 19.3 MiB per slot instead of
the 18.2 MiB of the separate pool.

Placement. KDA layer ``l < (L // M) * M`` keeps all its heads in DSA buffer
``l % M`` at slot columns ``(l // M) * H + h``; the remaining layers spread their
heads over the buffers at the trailing columns. Only the KDA forward reads
these rows (as typed views); the DSA ops never see a page a slot owns.

Allocation. Token pages and slot pages come from one free list, the TPU paged
allocator's: a slot takes ``U`` pages with one ``alloc``. Slot ids index a
device table ``slot_units[S + 1, U]`` of page ids that the KDA forward reads;
slot 0 is the padding slot and points at ``U`` sink pages the allocator never
hands out.

Forward. Each KDA layer gathers its rows of the batch's slots into a dense
``[B + 1 + B, ...]`` state (working rows, then tracking rows), runs the fused
conv1d + KDA kernel on it unchanged, and scatters the rows back.

Scope (v1): single host, no speculative decoding, no HiCache, no P/D, no
context parallelism, the pooled-indexer raw ring on.
"""

from __future__ import annotations

import functools
import logging
import math
from typing import Dict, List, Optional, Tuple

import msgspec
import torch

from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
from sglang_tpu.mamba_pool import TpuMambaPool
from sglang_tpu.unified_dsa_kda_ops import (
    gather_page_rows,
    gather_page_state,
    gather_page_words,
    scatter_page_rows,
    scatter_page_state,
    scatter_page_words,
)

logger = logging.getLogger(__name__)

# Slot ids a unified pool can name; the table costs 4 * U bytes per id.
DEFAULT_SLOT_IDS = 8192


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


class DsaKdaUnitLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Where each KDA layer's per-head state sits in a slot's pages.

    ``placement[l]`` lists ``(buffer, columns, heads)`` groups: heads ``heads``
    of KDA layer ``l`` live in DSA buffer ``buffer`` at slot columns ``columns``.
    """

    num_dsa_buffers: int
    num_kda_layers: int
    heads: int
    units_per_slot: int
    head_state_bytes: int
    conv_chunk_bytes: int
    nope_page_bytes: int
    index_page_bytes: int
    placement: Tuple[Tuple[Tuple[int, Tuple[int, ...], Tuple[int, ...]], ...], ...]

    @property
    def used_positions(self) -> int:
        return self.num_kda_layers * self.heads

    @property
    def slot_bytes(self) -> int:
        return (
            self.units_per_slot
            * self.num_dsa_buffers
            * (self.nope_page_bytes + self.index_page_bytes)
        )


def build_unit_layout(
    *,
    num_dsa_buffers: int,
    num_kda_layers: int,
    heads: int,
    head_state_bytes: int,
    conv_layer_bytes: int,
    nope_page_bytes: int,
    index_page_bytes: int,
) -> DsaKdaUnitLayout:
    """Place every KDA head of every layer on a ``(DSA buffer, slot column)``."""
    m, n, h = num_dsa_buffers, num_kda_layers, heads
    if m <= 0 or n <= 0 or h <= 0:
        raise ValueError(f"bad unified DSA/KDA geometry: M={m} L={n} H={h}")
    if head_state_bytes > nope_page_bytes:
        raise ValueError(
            f"a KDA head's recurrent state ({head_state_bytes} B) does not fit one "
            f"DSA NoPE page row ({nope_page_bytes} B)"
        )
    if conv_layer_bytes % h:
        raise ValueError(f"conv state of {conv_layer_bytes} B does not split in {h}")
    conv_chunk = conv_layer_bytes // h
    if conv_chunk > index_page_bytes:
        raise ValueError(
            f"a KDA conv chunk ({conv_chunk} B) does not fit one DSA index-key "
            f"page row ({index_page_bytes} B)"
        )
    full_rounds = n // m
    base_cols = full_rounds * h
    placement = []
    for layer in range(full_rounds * m):
        buf = layer % m
        col0 = (layer // m) * h
        placement.append(((buf, tuple(range(col0, col0 + h)), tuple(range(h))),))
    rest_layers = n - full_rounds * m
    for r in range(rest_layers):
        groups: Dict[int, Tuple[List[int], List[int]]] = {}
        for head in range(h):
            q = r * h + head
            buf, col = q % m, base_cols + q // m
            cols, hs = groups.setdefault(buf, ([], []))
            cols.append(col)
            hs.append(head)
        placement.append(
            tuple((buf, tuple(cols), tuple(hs)) for buf, (cols, hs) in groups.items())
        )
    for groups in placement:
        for _, cols, _ in groups:
            # The forward slices each group's columns.
            assert cols == tuple(range(cols[0], cols[0] + len(cols))), cols
    units = base_cols + math.ceil(rest_layers * h / m)
    return DsaKdaUnitLayout(
        num_dsa_buffers=m,
        num_kda_layers=n,
        heads=h,
        units_per_slot=units,
        head_state_bytes=head_state_bytes,
        conv_chunk_bytes=conv_chunk,
        nope_page_bytes=nope_page_bytes,
        index_page_bytes=index_page_bytes,
        placement=tuple(placement),
    )


# A KDA float32 word lives in a page row's (4, C) uint8 tile: byte j of word
# (a, c) is row element (a, j, c), the order Mosaic packs a uint8 tile into
# 32-bit words. The copy kernels read and write rows as float32 words, so no
# byte shuffling or bitcast runs in XLA (a size-4 minor axis there pads into
# a relayout, and a bitcast between int32 and float32 copies).


def _page_words(words: torch.Tensor, row_shape) -> torch.Tensor:
    """float32 [n, w] -> float32 [n, A, C] words of page rows shaped
    ``row_shape`` ([A, 4, C]), zero-padded."""
    word_shape = (row_shape[0], row_shape[-1])
    capacity = math.prod(word_shape)
    if words.shape[-1] != capacity:
        words = torch.nn.functional.pad(words, (0, capacity - words.shape[-1]))
    return words.reshape(words.shape[0], *word_shape).contiguous()


def _take_words(words: torch.Tensor, count: int) -> torch.Tensor:
    """The first ``count`` words of each row of ``words`` [n, ...]."""
    if math.prod(words.shape[1:]) == count:
        return words
    return words.reshape(words.shape[0], -1)[:, :count]


# ---------------------------------------------------------------------------
# Enablement
# ---------------------------------------------------------------------------


DSA_KDA_RESOLUTION_SOURCE = "tpu.unified_dsa_kda_pool"


def is_dsa_kda_hf_config(hf_config) -> bool:
    """A DSA model whose linear-attention layers are KDA (GLM-5.3-Flash)."""
    from sglang.srt.configs.model_config import is_deepseek_dsa

    if hf_config is None or not is_deepseek_dsa(hf_config):
        return False
    text = hf_config.get_text_config()
    linear = getattr(text, "linear_attn_config", None)
    return bool(linear and linear.get("kda_layers"))


def resolve_dsa_kda_unified(server_args, hf_config) -> None:
    """Under ``--enable-unified-memory``, size the state-slot id space of a DSA +
    KDA model instead of its state memory: slots take KV pages on demand."""
    from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view

    if not is_dsa_kda_hf_config(hf_config):
        return
    cfg = resolving_view(server_args)
    reason = unsupported_reason(cfg)
    if reason is not None:
        raise ValueError(reason)
    declare_resolution(
        server_args,
        DSA_KDA_RESOLUTION_SOURCE,
        max_mamba_cache_size=DEFAULT_SLOT_IDS,
    )


def dsa_kda_unified_requested(server_args=None) -> bool:
    """Whether server-args resolution chose the unified DSA + KDA pool."""
    from sglang.srt.runtime_context import get_server_args

    if server_args is None:
        try:
            server_args = get_server_args()
        except ValueError:
            return False
    overrides = getattr(server_args, "_resolved_overrides", None) or ()
    return any(source == DSA_KDA_RESOLUTION_SOURCE for source, _ in overrides)


def unsupported_reason(server_args) -> Optional[str]:
    """Why the unified DSA/KDA pool cannot serve ``server_args``, or None."""
    from sglang_tpu.envs import envs as tpu_envs

    prefix = "--enable-unified-memory for DSA + KDA models"
    if server_args.speculative_algorithm is not None:
        return f"{prefix} does not support speculative decoding yet."
    if server_args.enable_hierarchical_cache:
        return f"{prefix} does not support HiCache yet."
    if server_args.disaggregation_mode != "null":
        return f"{prefix} does not support P/D disaggregation yet."
    if (server_args.pp_size or 1) > 1:
        return f"{prefix} does not support pipeline parallelism yet."
    if (server_args.dcp_size or 1) > 1:
        return f"{prefix} does not support decode context parallelism yet."
    if (server_args.dp_size or 1) > 1:
        return f"{prefix} does not support data parallelism yet."
    if not tpu_envs.SGLANG_TPU_DSA_KPOOL_RAW_RING.get():
        return f"{prefix} needs SGLANG_TPU_DSA_KPOOL_RAW_RING=1."
    if server_args.disable_radix_cache:
        return None
    if server_args.mamba_radix_cache_strategy != "extra_buffer":
        return f"{prefix} supports --mamba-radix-cache-strategy extra_buffer only."
    return None


# ---------------------------------------------------------------------------
# State pool
# ---------------------------------------------------------------------------


def _padded(count: int) -> int:
    size = 8
    while size < count:
        size *= 4
    return size


class TpuUnifiedKDAStatePool(TpuMambaPool):
    """KDA state held in the DSA pool's pages; this pool keeps the slot table.

    ``slot_units[slot]`` lists the slot's ``U`` page ids. The table is the only
    tensor this pool owns, and the only state it hands to direct_compile; the
    KDA forward reads it in-graph and writes the DSA buffers it addresses.
    """

    unified = True

    def __init__(self, *, size: int, **kwargs):
        # One state row per layer instead of size + 1: the inherited buffers
        # are never read or lifted, but shared code reads the attributes.
        super().__init__(size=0, **kwargs)
        self.size = size
        self.layout: Optional[DsaKdaUnitLayout] = None
        self.dsa_pool = None
        self.slot_units: Optional[torch.Tensor] = None
        self.slot_units_cpu: Optional[torch.Tensor] = None
        self._conv_shape: Optional[Tuple[int, int, int]] = None
        self._rec_shape: Optional[Tuple[int, int, int]] = None
        self._state_copy_warmed = False

    @classmethod
    def cache_bytes_per_request(cls, cache_params):
        # State lives in the KV pool's pages; the budget charges nothing apart.
        return 0

    # -- binding --

    def bind(
        self,
        *,
        dsa_pool,
        layout: DsaKdaUnitLayout,
        sink_pages: torch.Tensor,
        cache_params,
    ) -> None:
        self.dsa_pool = dsa_pool
        self.layout = layout
        u = layout.units_per_slot
        table = sink_pages.to(torch.int32).reshape(1, u).repeat(self.size + 1, 1)
        self.slot_units_cpu = table
        self.slot_units = table.to(self.device)
        n_v, d_v, d_k = cache_params.shape.temporal
        km1, conv_dim = cache_params.shape.conv[0]
        self._rec_shape = (n_v, d_k, d_v)
        self._conv_shape = (km1, 1, conv_dim)
        logger.info(
            "Unified DSA/KDA pool: %d KDA layers x %d heads over %d DSA buffers, "
            "%d pages per state slot (%.1f MiB), %d slot ids",
            layout.num_kda_layers,
            layout.heads,
            layout.num_dsa_buffers,
            u,
            layout.slot_bytes / (1 << 20),
            self.size,
        )

    def write_slot_units(self, slots: torch.Tensor, pages: torch.Tensor) -> None:
        """Point ``slots`` (CPU ids) at ``pages`` ([n, U] CPU page ids)."""
        self.slot_units_cpu[slots.long()] = pages.to(torch.int32)
        count = slots.numel()
        bucket = _padded(count)
        ids = torch.nn.functional.pad(slots.to(torch.int64), (0, bucket - count))
        rows = self.slot_units_cpu[ids]
        from sglang_tpu.host_upload import upload

        self.slot_units.index_copy_(
            0, upload(ids, self.device), upload(rows, self.device)
        )

    def warmup_slot_table(self, max_count: int) -> None:
        """Compile the table write of every bucket up to ``max_count`` slots."""
        bucket = 8
        while bucket <= _padded(max_count):
            ids = torch.zeros(bucket, dtype=torch.int64)
            self.write_slot_units(ids, self.slot_units_cpu[ids])
            bucket *= 4

    # -- the state the compiled forward lifts --

    def get_state(self) -> list[torch.Tensor]:
        return [self.slot_units]

    def set_state(self, state: list[torch.Tensor]) -> None:
        assert len(state) == 1, len(state)
        self.slot_units = state[0]

    def _copy_states(self):
        return []

    def mamba2_layer_cache(self, layer_idx: int):
        raise RuntimeError("the unified DSA/KDA pool has no per-layer state tensors")

    # -- forward helpers (called inside the compiled forward) --

    def _buffers(self, buf: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pool = self.dsa_pool
        return pool.nope_buffer[buf], pool.index_key_buffer[buf]

    # Only slices and int indexing below: a Python list used as an index becomes
    # a host tensor the compiled forward cannot take as a constant.

    def page_units(self, slots: torch.Tensor) -> torch.Tensor:
        """Page lists [n, U] of ``slots`` (device ids); slot -1 lists page -1,
        which the page copies skip."""
        units = self.slot_units.index_select(0, slots.clamp(min=0).long())
        return torch.where(slots.unsqueeze(1) >= 0, units, -1)

    def paged_layer(self, layer_idx: int) -> Optional[Tuple[torch.Tensor, int]]:
        """(nope buffer, first unit column) when every head of the layer sits in
        one DSA buffer, so the KDA kernel can read its recurrent state in
        place; None for a layer split across buffers."""
        (entry, *rest) = self.layout.placement[layer_idx]
        buf, cols, heads = entry
        if rest or tuple(heads) != tuple(range(self._rec_shape[0])):
            return None
        return self._buffers(buf)[0], cols[0]

    def gather_layer_conv(self, layer_idx: int, units: torch.Tensor) -> torch.Tensor:
        """The conv half of :meth:`gather_layer_state`, for a paged layer."""
        n_v = self._rec_shape[0]
        km1, _, conv_dim = self._conv_shape
        ((buf, cols, _),) = self.layout.placement[layer_idx]
        index = self._buffers(buf)[1]
        pages = units[:, cols[0] : cols[0] + n_v].reshape(-1)
        conv = gather_page_words(index, pages)
        conv = _take_words(conv, self.layout.conv_chunk_bytes // 4)
        return conv.reshape(units.shape[0], km1, 1, conv_dim)

    def scatter_layer_conv(
        self, layer_idx: int, units: torch.Tensor, conv: torch.Tensor
    ) -> None:
        """The conv half of :meth:`scatter_layer_state`, for a paged layer."""
        n_v = self._rec_shape[0]
        b = units.shape[0]
        ((buf, cols, _),) = self.layout.placement[layer_idx]
        index = self._buffers(buf)[1]
        pages = units[:, cols[0] : cols[0] + n_v].reshape(-1)
        words = conv.reshape(b * n_v, self.layout.conv_chunk_bytes // 4)
        scatter_page_words(index, pages, _page_words(words, index.shape[1:]))

    def gather_layer_state(
        self, layer_idx: int, units: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(conv [B, K-1, 1, C], recurrent [B, n_v, d_k, d_v]) of the slots whose
        page lists are ``units`` ([B, U] int); rows of -1 lists are undefined."""
        lay = self.layout
        b = units.shape[0]
        n_v, d_k, d_v = self._rec_shape
        km1, _, conv_dim = self._conv_shape
        chunk_words = lay.conv_chunk_bytes // 4
        rec_by_head: List[Optional[torch.Tensor]] = [None] * n_v
        conv_by_head: List[Optional[torch.Tensor]] = [None] * n_v
        whole = None
        for buf, cols, heads in lay.placement[layer_idx]:
            nope, index = self._buffers(buf)
            k = len(cols)
            pages = units[:, cols[0] : cols[0] + k].reshape(-1)
            rec, conv = gather_page_state(nope, index, pages)
            rec = _take_words(rec, d_k * d_v).reshape(b, k, d_k, d_v)
            conv = _take_words(conv, chunk_words).reshape(b, k, chunk_words)
            if tuple(heads) == tuple(range(n_v)):
                whole = (conv, rec)
                continue
            for i, head in enumerate(heads):
                rec_by_head[head] = rec[:, i : i + 1]
                conv_by_head[head] = conv[:, i : i + 1]
        if whole is not None:
            conv, rec = whole
        else:
            rec = torch.cat(rec_by_head, dim=1)
            conv = torch.cat(conv_by_head, dim=1)
        rec = rec.reshape(b, n_v, d_k, d_v)
        conv = conv.reshape(b, km1, 1, conv_dim)
        return conv, rec

    def scatter_layer_state(
        self,
        layer_idx: int,
        units: torch.Tensor,
        conv: torch.Tensor,
        rec: torch.Tensor,
    ) -> None:
        """Write rows of ``conv`` / ``rec`` back to the pages ``units`` names;
        rows of -1 lists are dropped."""
        lay = self.layout
        b = units.shape[0]
        n_v, d_k, d_v = self._rec_shape
        chunk_words = lay.conv_chunk_bytes // 4
        rec = rec.reshape(b, n_v, d_k * d_v)
        conv = conv.reshape(b, n_v, chunk_words)
        for buf, cols, heads in lay.placement[layer_idx]:
            nope, index = self._buffers(buf)
            k = len(cols)
            pages = units[:, cols[0] : cols[0] + k].reshape(-1)
            if tuple(heads) == tuple(range(n_v)):
                rec_h, conv_h = rec, conv
            else:
                rec_h = torch.cat([rec[:, h : h + 1] for h in heads], dim=1)
                conv_h = torch.cat([conv[:, h : h + 1] for h in heads], dim=1)
            scatter_page_state(
                nope,
                index,
                pages,
                _page_words(rec_h.reshape(b * k, -1), nope.shape[1:]),
                _page_words(conv_h.reshape(b * k, -1), index.shape[1:]),
            )

    # -- slot copies (radix copy-on-write) --

    @torch.no_grad()
    def copy_from(self, src_indices: torch.Tensor, dst_indices: torch.Tensor):
        if src_indices.numel() == 0:
            return
        if src_indices.device.type != "cpu" or dst_indices.device.type != "cpu":
            raise ValueError("unified KDA state copies take CPU slot ids")
        src = self.slot_units_cpu[src_indices.long()].reshape(-1)
        dst = self.slot_units_cpu[dst_indices.long()].reshape(-1)
        self._copy_pages(src, dst)

    def _copy_pages(self, src: torch.Tensor, dst: torch.Tensor) -> None:
        from sglang_tpu.host_upload import upload

        count = src.numel()
        bucket = _padded(count)
        sink = self.slot_units_cpu[0, :1].to(torch.int32)
        pad = sink.repeat(bucket - count)
        src = torch.cat((src.to(torch.int32), pad))
        dst = torch.cat((dst.to(torch.int32), pad))
        compiled_page_copy()(
            self._page_buffers(), upload(src, self.device), upload(dst, self.device)
        )

    def _page_buffers(self) -> List[torch.Tensor]:
        pool = self.dsa_pool
        return [*pool.nope_buffer, *pool.index_key_buffer]

    @torch.no_grad()
    def warmup_state_copy(self, max_requests: int):
        if self._state_copy_warmed or self.layout is None:
            return
        from torch_tpu._internal.sync.sync import synchronize

        from sglang_tpu.host_upload import upload

        states = self._page_buffers()
        synchronize(states, wait=True)
        u = self.layout.units_per_slot
        bucket = 8
        while bucket <= _padded(max_requests * u):
            zeros = torch.zeros(bucket, dtype=torch.int32)
            sink = self.slot_units_cpu[0, 0].item()
            ids = upload(zeros + sink, self.device)
            compiled_page_copy()(states, ids, upload(zeros + sink, self.device))
            bucket *= 4
        synchronize(self._page_buffers(), wait=True)
        self._state_copy_warmed = True

    def clear_slots(self, indices: torch.Tensor):
        # The kernel masks a fresh request's state read (has_initial_state).
        return

    def get_cpu_copy(self, indices):
        raise NotImplementedError("unified DSA/KDA pool: no host offload")

    def load_cpu_copy(self, mamba_cache_cpu, indices):
        raise NotImplementedError("unified DSA/KDA pool: no host offload")

    def _iter_transfer_state_entries(self):
        raise NotImplementedError("unified DSA/KDA pool: no P/D transfer")


@functools.cache
def compiled_page_copy():
    """``buf[dst] = buf[src]`` for every DSA page buffer, one compiled program per
    bucket. Padding pairs copy the sink page onto itself."""
    from sglang_tpu.compilation.direct_compile import direct_compile
    from sglang_tpu.mamba_state_copy import _CallStates

    pools = _CallStates()

    def copy(src, dst):
        for buf in pools.states:
            scatter_page_rows(buf, dst, gather_page_rows(buf, src))
        return src[:1]

    compiled = direct_compile(
        copy,
        specialization_key=lambda src, dst: (
            tuple(src.shape),
            tuple((tuple(t.shape), t.dtype) for t in pools.states),
        ),
        kv_pool=pools,
    )

    def run(states, src, dst):
        pools.states = list(states)
        try:
            # direct_compile rebinds the donated buffers in place on return.
            return compiled(src, dst)
        finally:
            pools.states = []

    return run


# ---------------------------------------------------------------------------
# Slot allocator
# ---------------------------------------------------------------------------


class TpuUnifiedKDASlotAllocator:
    """State slots whose pages come from the token allocator's free list.

    Implements the ``MambaSlotAllocator`` surface. A slot id names a row of the
    pool's ``slot_units`` table; ``alloc`` takes ``U`` pages per slot with one
    page allocation and records them, ``free`` returns them through the token
    allocator (so a free group defers them with the tokens).
    """

    def __init__(self, *, pool: TpuUnifiedKDAStatePool, token_allocator):
        self.pool = pool
        self.token_allocator = token_allocator
        self.units = pool.layout.units_per_slot
        self.size = pool.size
        self.device = "cpu"
        self.clear()

    def clear(self):
        self.free_ids = list(range(self.size, 0, -1))
        self.slot_pages: Dict[int, torch.Tensor] = {}

    def translate(self, slot_ids: torch.Tensor) -> torch.Tensor:
        return slot_ids

    def _page_tokens(self) -> int:
        return self.units * self.token_allocator.page_size

    def available_size(self) -> int:
        by_pages = self.token_allocator.available_size() // self._page_tokens()
        return min(by_pages, len(self.free_ids))

    def schedulable_available_size(self) -> int:
        return self.available_size()

    def slots_fit(self, count: int) -> bool:
        return self.available_size() >= count

    @property
    def free_slots(self) -> torch.Tensor:
        return torch.tensor(self.free_ids, dtype=torch.int64)

    def alloc_group_begin(self, num_reqs: int):
        """Takes nothing ahead: slots share the pages with the tokens."""

    def alloc_group_end(self):
        pass

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        if need_size <= 0:
            return torch.empty((0,), dtype=torch.int64)
        if need_size > len(self.free_ids):
            return None
        tokens = need_size * self._page_tokens()
        if self.token_allocator.available_size() < tokens:
            self.token_allocator.reclaim_for_slots(tokens)
        locs = self.token_allocator.alloc(tokens, return_host=True)
        if locs is None:
            return None
        page = self.token_allocator.page_size
        pages = (locs[::page] // page).to(torch.int32).reshape(need_size, self.units)
        ids = [self.free_ids.pop() for _ in range(need_size)]
        slots = torch.tensor(ids, dtype=torch.int64)
        for sid, row in zip(ids, pages):
            self.slot_pages[sid] = row
        self.pool.write_slot_units(slots, pages)
        return slots

    def free(self, free_index: torch.Tensor, *, owned: bool = False):
        if free_index.numel() == 0:
            return
        page = self.token_allocator.page_size
        rows = []
        for sid in free_index.reshape(-1).tolist():
            if sid <= 0:
                continue
            rows.append(self.slot_pages.pop(int(sid)))
            self.free_ids.append(int(sid))
        if rows:
            pages = torch.cat(rows).to(torch.int32)
            self.token_allocator.free(pages * page)

    def is_slot_allocated(self, slot) -> bool:
        return int(slot) in self.slot_pages

    def allocator_state_str(self) -> str:
        return (
            f"unified KDA slots: {len(self.slot_pages)} held, "
            f"{self.available_size()} takeable ({self.units} pages each)"
        )


# ---------------------------------------------------------------------------
# Token allocator and admission budget
# ---------------------------------------------------------------------------


class TpuUnifiedDSAKDAAllocator(TpuPagedTokenToKVPoolAllocator):
    """The TPU paged allocator, minus the sink pages, pricing state slots in pages.

    The prefix cache evicts tokens first (a leaf takes its state with it), then
    cached states, until a demand in pages fits.
    """

    def __init__(
        self, size, page_size, dtype, device, kvcache, need_sort, *, units_per_slot: int
    ):
        self.units_per_slot = units_per_slot
        super().__init__(
            size - units_per_slot * page_size,
            page_size=page_size,
            dtype=dtype,
            device=device,
            kvcache=kvcache,
            need_sort=need_sort,
        )
        first_sink = self.num_pages + 1
        self.sink_pages = torch.arange(
            first_sink, first_sink + units_per_slot, dtype=torch.int32
        )
        self._tree_cache = None
        self.req_to_token_pool = None
        self.reclaim_stats = {"token_evictions": 0, "state_evictions": 0}

    @property
    def slot_tokens(self) -> int:
        return self.units_per_slot * self.page_size

    def create_prefill_budget(self, tree_cache, *, num_mixed_decode_tokens=0):
        self._tree_cache = tree_cache
        return UnifiedKDAPrefillBudget(
            self, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )

    def evict_to_free_tokens(self, tree_cache, num_tokens: int) -> bool | None:
        if tree_cache is None or not tree_cache.supports_prefix_sharing():
            return None
        self._tree_cache = tree_cache
        self._reclaim(tree_cache, num_tokens)
        return self.available_size() >= num_tokens

    def reclaim_for_slots(self, tokens: int) -> None:
        """Make room for a slot allocation of ``tokens`` page tokens."""
        tree = self._tree_cache
        if tree is None or not tree.supports_prefix_sharing():
            return
        self._reclaim(tree, tokens)

    def _pending_free_tokens(self) -> int:
        group = self.free_group
        if not group:
            return 0
        pages = torch.unique(
            torch.cat([g.reshape(-1) for g in group]) // self.page_size
        )
        return pages.numel() * self.page_size

    def _reclaim(self, tree_cache, num_tokens: int) -> None:
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams

        def short() -> int:
            return num_tokens - self.available_size() - self._pending_free_tokens()

        for _ in range(64):
            need = short()
            if need <= 0:
                return
            result = tree_cache.evict(EvictParams(num_tokens=need))
            self.reclaim_stats["token_evictions"] += result.num_tokens_evicted
            if short() <= 0:
                return
            freed = (
                result.num_tokens_evicted + result.mamba_num_evicted * self.slot_tokens
            )
            need = short()
            if not tree_cache.supports_mamba():
                if freed == 0:
                    return
                continue
            states = max(1, -(-need // self.slot_tokens))
            res2 = tree_cache.evict(EvictParams(mamba_num=states))
            self.reclaim_stats["state_evictions"] += res2.mamba_num_evicted
            freed += res2.num_tokens_evicted + res2.mamba_num_evicted * self.slot_tokens
            if freed == 0:
                return

    def debug_print(self) -> str:
        return (
            f"unified DSA/KDA: free tokens={self.available_size()} "
            f"reclaim={self.reclaim_stats}"
        )


class UnifiedKDAPrefillBudget(PrefillBudget):
    """A token budget over the shared pages, a state slot priced at its pages."""

    has_state_slots = True

    def __init__(self, allocator, tree_cache, *, num_mixed_decode_tokens: int = 0):
        super().__init__(
            allocator, tree_cache, num_mixed_decode_tokens=num_mixed_decode_tokens
        )
        self.state_slot_cost = allocator.slot_tokens
        self._table = allocator.req_to_token_pool

    def _available_and_evictable(self):
        tree = self.tree_cache
        evictable = 0
        if tree is not None:
            if tree.supports_mamba():
                evictable = tree.full_evictable_size()
                evictable += tree.mamba_evictable_size() * self.state_slot_cost
            else:
                evictable = tree.evictable_size()
        return self.allocator.available_size() + evictable

    def request_state_slots(self, req) -> int:
        table = self._table
        return table.state.pending_request_slots(table, req)

    def request_held_state_slots(self, req) -> int:
        table = self._table
        return table.state.held_request_slots(table, req)

    def state_slots_fit(self, state_slots: int) -> bool:
        return state_slots * self.state_slot_cost <= self.remaining_total


# ---------------------------------------------------------------------------
# Construction (KVCacheConfigurator hook)
# ---------------------------------------------------------------------------


def _layout_for(kvc, dsa_pool) -> DsaKdaUnitLayout:
    from sglang.srt.configs.hybrid_arch import mambaish_config

    params = mambaish_config(kvc.model_config).mamba2_cache_params
    n_v, d_v, d_k = params.shape.temporal
    km1, conv_dim = params.shape.conv[0]
    if any(buf is None for buf in dsa_pool.index_key_buffer):
        raise ValueError(
            "the unified DSA/KDA pool needs an index-key buffer on every DSA layer"
        )
    nope = dsa_pool.nope_buffer[0]
    index = dsa_pool.index_key_buffer[0]
    if nope.dim() != 4 or index.dim() != 4 or nope.shape[2] != 4 or index.shape[2] != 4:
        raise ValueError(
            f"KDA state words need DSA page rows shaped [A, 4, C]; got NoPE {tuple(nope.shape[1:])}, index {tuple(index.shape[1:])}"
        )
    return build_unit_layout(
        num_dsa_buffers=len(dsa_pool.nope_buffer),
        num_kda_layers=len(params.layers),
        heads=n_v,
        head_state_bytes=d_k * d_v * 4,
        conv_layer_bytes=km1 * conv_dim * 4,
        nope_page_bytes=nope[0].numel() * nope.element_size(),
        index_page_bytes=index[0].numel() * index.element_size(),
    )


def build_unified_dsa_kda_allocator(
    kvc, *, sizes, token_to_kv_pool, req_to_token_pool, need_sort: bool
):
    """The shared allocator for ``token_to_kv_pool`` (a HybridLinearKVPool over the
    split DSA pool); installs the slot allocator into the request table's state."""
    from sglang.srt.runtime_context import get_schedule

    state_pool = req_to_token_pool.mamba_pool
    assert isinstance(state_pool, TpuUnifiedKDAStatePool), type(state_pool)
    dsa_pool = token_to_kv_pool.full_kv_pool
    layout = _layout_for(kvc, dsa_pool)
    allocator = TpuUnifiedDSAKDAAllocator(
        sizes.max_total_num_tokens,
        page_size=get_schedule().page_size,
        dtype=kvc.kv_cache_dtype,
        device=kvc.device,
        kvcache=token_to_kv_pool,
        need_sort=need_sort,
        units_per_slot=layout.units_per_slot,
    )
    from sglang.srt.configs.hybrid_arch import mambaish_config

    state_pool.bind(
        dsa_pool=dsa_pool,
        layout=layout,
        sink_pages=allocator.sink_pages,
        cache_params=mambaish_config(kvc.model_config).mamba2_cache_params,
    )
    allocator.req_to_token_pool = req_to_token_pool
    slots = TpuUnifiedKDASlotAllocator(pool=state_pool, token_allocator=allocator)
    req_to_token_pool.mamba_allocator = slots
    state_pool.warmup_slot_table(req_to_token_pool.size * 3)
    logger.info(
        "Unified DSA/KDA allocator: %d token pages shared with state slots "
        "(%d pages each), %d sink pages",
        allocator.num_pages,
        layout.units_per_slot,
        layout.units_per_slot,
    )
    return allocator


def build_dsa_kda_token_allocator(original, configurator, *args, **kwargs):
    """AROUND ``KVCacheConfigurator._build_token_to_kv_pool_allocator``: the
    shared allocator for a target worker on the unified DSA + KDA pool."""
    if (
        configurator.is_draft_worker
        or kwargs.get("token_to_kv_pool_allocator") is not None
        or not dsa_kda_unified_requested()
    ):
        return original(configurator, *args, **kwargs)
    from sglang.srt.mem_cache.kv_cache_configurator import _need_sorted_free_pages

    return build_unified_dsa_kda_allocator(
        configurator,
        sizes=kwargs["sizes"],
        token_to_kv_pool=kwargs["token_to_kv_pool"],
        req_to_token_pool=kwargs["req_to_token_pool"],
        need_sort=_need_sorted_free_pages(),
    )


def account_slot_pages(original, storage, *args, **kwargs):
    """AROUND ``StaticKVStorage.usage``: on the unified DSA + KDA pool, the pages
    state slots hold leave the token sub-pool's capacity, and every unheld slot
    id counts as free, so the idle conservation checks balance."""
    usage = original(storage, *args, **kwargs)
    allocator = storage._allocator
    if not isinstance(allocator, TpuUnifiedDSAKDAAllocator):
        return usage
    slots = allocator.state_slots
    held_tokens = len(slots.slot_pages) * allocator.slot_tokens
    adjusted = []
    for u in usage:
        if u.metrics == "full":
            u = msgspec.structs.replace(u, capacity=u.capacity - held_tokens)
        elif u.metrics == "mamba":
            u = msgspec.structs.replace(u, available=len(slots.free_ids))
        adjusted.append(u)
    return tuple(adjusted)
