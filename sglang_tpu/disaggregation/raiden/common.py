"""Shared helpers for the raiden prefill/decode disaggregation backend.

Holds what both sides of the transport need: the package logger, the port and
chunk-size constants, the peer-endpoint formatter, and the KV-cache grouping
that turns a device pool into the per-namespace tensor lists raiden registers.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.mem_cache.memory_pool import (
    BLOCK_MAJOR,
    HybridLinearKVPool,
    KVCache,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.utils.network import NetworkAddress
from sglang_tpu.disaggregation.raiden.pool_spans import (
    _BLOCK_MAJOR_KV_RANK,
    StateShard,
)
from sglang_tpu.disaggregation.raiden.serde import (
    BLOCK_MAJOR_KV_LAYOUT,
    PER_LAYER_KV_LAYOUT,
)
from sglang_tpu.dsv4.dsv4_memory_pool import (
    _TPU_STATE_SLOT_STRIDE_PAGES,
    DSV4TPUTokenToKVPool,
    TPUCompressStatePool,
    TPUDeepSeekV4CSAKVPool,
    TPUDeepSeekV4HCAKVPool,
    TPUDeepSeekV4IndexerPool,
    TPUDeepSeekV4SWAKVPool,
)
from sglang_tpu.kv_pool import (
    TpuSeqAlongLaneKVPool,
    TpuSplitMLATokenToKVPool,
)
from sglang_tpu.mamba_pool import TpuMambaPool
from sglang_tpu.profile_metadata import clean_req_id
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool, _DraftSwaSidecar

_NULL_CONTEXT = contextlib.nullcontext()
_PIPELINE_REQ_ID_PREFIXES = ("swa:", "state:", "ring:")


def strip_transfer_req_id_prefix(req_id: str) -> str:
    """Strip known Raiden transport prefixes (reshard/SWA/state/ring)."""
    key = req_id.removeprefix("resharded_transfer_")
    for prefix in _PIPELINE_REQ_ID_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def is_profiler_enabled() -> bool:
    """Whether PyTorch profiling is active anywhere in this process.

    Checks PyTorch's process-wide ``_is_profiler_enabled`` flag alongside the
    thread-local ``_profiler_enabled()`` check so spans emitted from Raiden's
    background threads (ZMQ listener, reshard push, pipeline coordinator) are
    recorded while a ``torch.profiler.profile`` session is active.
    """
    return bool(
        getattr(torch.autograd.profiler, "_is_profiler_enabled", False)
    ) or bool(torch.autograd._profiler_enabled())


def _trace_num_tokens(manager: Any, req_id: str, num_blocks: int) -> int:
    # State transfers move recurrent-state rows rather than KV token pages.
    if req_id.removeprefix("resharded_transfer_").startswith("state:"):
        return 0
    # Block-aligned KV token capacity (num_blocks * page_size).
    page_size = int(getattr(getattr(manager, "kv_args", None), "page_size", 0) or 0)
    return num_blocks * page_size


def record_trace_meta_locked(
    manager: Any, req_id: str, uuid: int, num_blocks: int
) -> None:
    """Record ``(uuid, num_tokens)`` for completion spans (caller holds ``_state_lock``)."""
    meta = getattr(manager, "_transfer_trace_meta", None)
    if meta is None:
        meta = {}
        manager._transfer_trace_meta = meta
    key = req_id.removeprefix("resharded_transfer_")
    meta[key] = (uuid, _trace_num_tokens(manager, key, num_blocks))


def record_trace_meta(manager: Any, req_id: str, uuid: int, num_blocks: int) -> None:
    """Record completion trace metadata under ``_state_lock`` when profiling is active."""
    if not is_profiler_enabled():
        return
    lock = getattr(manager, "_state_lock", None)
    if lock is None:
        return
    with lock:
        record_trace_meta_locked(manager, req_id, uuid, num_blocks)


def discard_trace_meta_locked(manager: Any, req_id: str) -> None:
    meta = getattr(manager, "_transfer_trace_meta", None)
    if meta:
        meta.pop(req_id.removeprefix("resharded_transfer_"), None)


def trace_transfer_span(
    manager: Any,
    name: str,
    *,
    room: Optional[int],
    req_id: str,
    uuid: int,
    num_blocks: Optional[int] = None,
    num_tokens: Optional[int] = None,
    emit_blocks: bool = True,
    emit_room_if_derived: bool = False,
) -> contextlib.AbstractContextManager[Any]:
    """Return a ``record_function`` span when profiling is active, else a no-op.

    When ``emit_room_if_derived`` is True and ``uuid != room`` (pipeline
    stage-parts, early parts, SWA/state twins, and ring halves), includes
    ``room=<room>`` so sub-transfer registration/submit spans correlate with
    the room-level completion span (``uuid=<room>``).
    """
    if not is_profiler_enabled():
        return _NULL_CONTEXT
    room_ids = getattr(manager, "_room_request_ids", None)
    raw_rid = room_ids.get(room) if (room is not None and room_ids) else None
    resolved_rid = clean_req_id(raw_rid if raw_rid is not None else req_id)
    if num_tokens is None and num_blocks is not None:
        num_tokens = _trace_num_tokens(manager, req_id, num_blocks)
    parts = [f"uuid={uuid}"]
    if emit_room_if_derived and room is not None and uuid != room:
        parts.append(f"room={room}")
    parts.append(f"request_id={resolved_rid}")
    if num_tokens is not None:
        parts.append(f"num_tokens={num_tokens}")
    if num_blocks is not None and emit_blocks:
        parts.append(f"num_blocks={num_blocks}")
    return torch.profiler.record_function(f"{name}#{','.join(parts)}#")


# One logger for the whole package, deliberately keeping the name of the module
# this code used to live in: emitted record names and the existing test
# monkeypatch target "…raiden.conn.logger" both depend on it.
logger = logging.getLogger("sglang_tpu.disaggregation.raiden.conn")

# Pages are announced to the decode in pieces of at least this many tokens. A
# raiden read costs about the same whether it moves 16 pages or 200, so
# announcing every prefill step would spend more on rendezvous than it hides;
# pieces of this size keep the overlap while costing a few reads per request.
CHUNK_ANNOUNCE_TOKENS = 8192

# Ports each rank reserves: control+data for full, SWA, state, unified draft, and raw ring.
PORTS_PER_RANK = 10
SWA_PORT_OFFSET = 2
STATE_PORT_OFFSET = 4
DRAFT_PORT_OFFSET = 6
RING_PORT_OFFSET = 8

# Base of the per-rank control ports (`base + 10*local_rank`). Not 30000: that
# puts rank 0 on the default HTTP serving port, and the engine wins the bind --
# uvicorn then dies with EADDRINUSE and takes the server down before any
# transfer is attempted.
DEFAULT_KV_PORT = 31000


def _tcp_endpoint(ip: str, port: int) -> str:
    """``tcp://`` endpoint of a peer rank's rendezvous socket.

    Peer addresses travel as bare literals (``rank_ip`` from the bootstrap
    server, the ip frame of PULL_REQ / RESHARD_REQ); an IPv6 literal must be
    bracketed before a port is appended or the port merges into the address.
    The bracket is also what ``_send_multipart_locked`` keys the IPv6 socket
    option on.
    """
    return NetworkAddress(host=ip, port=int(port)).to_tcp()


@dataclass(frozen=True)
class RaidenKVCacheGroups:
    """Page-compatible cache groups registered with independent Raiden engines."""

    full: List[Any]
    swa: List[Any]
    # One global layer ID per tensor; a block-major bundle is named by its first.
    full_layer_ids: List[int] = field(default_factory=list)
    swa_layer_ids: List[int] = field(default_factory=list)
    # Pool kind per full tensor when they are not all per-head attention KV:
    # "" for per-head KV, else what a split sparse-MLA pool names its buffer
    # (TpuSplitMLATokenToKVPool.transfer_page_entries).
    full_kinds: List[str] = field(default_factory=list)
    # Ranks that split each page of a full tensor (split sparse-MLA pool,
    # TpuSplitMLATokenToKVPool.transfer_page_shards); empty when none does.
    full_shards: List[int] = field(default_factory=list)
    # DCP ranks that stripe whole pages of a full tensor (split sparse-MLA pool,
    # TpuSplitMLATokenToKVPool.transfer_page_stripes); empty when none does.
    full_stripes: List[int] = field(default_factory=list)
    # Ring pages per request slot of each full tensor kept in a per-request
    # ring (TpuSplitMLATokenToKVPool.transfer_ring_entries), else 0; empty
    # when none is.
    full_ring: List[int] = field(default_factory=list)
    # Pages of each full tensor per target page: a separate draft pool paged at
    # page_size beside a DCP-striped target (dcp_draft_pool_uses_token_pages)
    # holds attn_dcp_size pages per widened target page; empty when all are 1.
    full_page_scale: List[int] = field(default_factory=list)
    # Trailing tensors of full / swa that belong to a separate draft pool.
    num_draft_full: int = 0
    num_draft_swa: int = 0
    # Per-rank KV head counts of the separate draft pool (equal to the draft's
    # total_kv_heads on a TP=1 pipeline producer).
    draft_kv_head_num: Optional[int] = None
    draft_swa_kv_head_num: Optional[int] = None
    # Trailing full tensors after the draft's: the PD hidden pool (pd_hidden_pool.py).
    num_hidden_full: int = 0
    # Per-layer request-state tensors (GDN/Mamba rows or DSV4 compressor rings).
    state: List[torch.Tensor] = field(default_factory=list)
    state_type: StateType = StateType.MAMBA
    state_max_blocks: int = 1
    # How each GDN/Mamba state tensor is head-sharded over attention TP.
    state_shards: List[StateShard] = field(default_factory=list)
    # Maps a request's mamba slot to the state row a transfer moves.
    committed_state_row: Optional[Callable[[int], int]] = None
    # Optional host-side metadata pack/unpack hooks accompanying state_blocks.
    read_state_meta: Optional[Callable[[Sequence[int]], bytes]] = None
    write_state_meta: Optional[Callable[[Sequence[int], bytes], None]] = None
    # Shared-buffer Full+SWA pool: SWA rides on the single full engine via companion pages.
    unified_swa_pool: Optional[TpuUnifiedSWAKVPool] = None
    # Separate homogeneous draft KV tensor group when the target uses TpuUnifiedSWAKVPool.
    draft: List[torch.Tensor] = field(default_factory=list)
    draft_is_swa: bool = False
    draft_swa_sidecar: Optional[_DraftSwaSidecar] = None
    # True when any KV pool uses the 5D token-minor SEQ_ALONG_LANE layout.
    seq_along_lane: bool = False
    # Pool-reported sliding window when the scheduler has no paged SWA allocator
    # (e.g. --enable-encoder-swa-bounded-replay keeps SWA in a request window).
    sliding_window_size: Optional[int] = None


def _is_seq_along_lane_pool(pool: Optional[KVCache]) -> bool:
    if pool is None:
        return False
    if isinstance(pool, TpuSeqAlongLaneKVPool):
        return True
    if isinstance(pool, TpuUnifiedSWAKVPool):
        return isinstance(pool.kv_pool, TpuSeqAlongLaneKVPool)
    if isinstance(pool, SWAKVPool):
        return isinstance(pool.full_kv_pool, TpuSeqAlongLaneKVPool) or isinstance(
            pool.swa_kv_pool, TpuSeqAlongLaneKVPool
        )
    if isinstance(pool, HybridLinearKVPool):
        return isinstance(getattr(pool, "full_kv_pool", None), TpuSeqAlongLaneKVPool)
    return False


def _assert_root_buffers(name: str, buffers: Sequence[torch.Tensor]) -> None:
    for idx, buf in enumerate(buffers):
        if isinstance(buf, torch.Tensor) and buf._is_view():
            raise RuntimeError(
                f"Raiden requires root tensors (not views) for {name}[{idx}] "
                "so PJRT buffer registration remains valid."
            )


def _assert_tpu_page_tile_aligned(name: str, buffers: Sequence[torch.Tensor]) -> None:
    for idx, buf in enumerate(buffers):
        if not isinstance(buf, torch.Tensor):
            continue
        if buf.ndim < 3 or buf.shape[-2] % 8 != 0 or buf.shape[-1] % 128 != 0:
            raise RuntimeError(
                f"Raiden TPU page DMA requires {name}[{idx}] shape {tuple(buf.shape)} "
                "to have minor tile dims (multiple of 8, multiple of 128) so "
                "pages never interleave inside XLA (8, 128) HBM tiles."
            )


def kv_layout_of(tensors: Sequence[torch.Tensor]) -> str:
    """The P/D layout tag of the registered full-attention KV tensors."""
    if any(len(tensor.shape) == _BLOCK_MAJOR_KV_RANK for tensor in tensors):
        return BLOCK_MAJOR_KV_LAYOUT
    return PER_LAYER_KV_LAYOUT


def _is_block_major(pool) -> bool:
    # Duck-typed test doubles, which are not KVCaches, are layer-major.
    return isinstance(pool, KVCache) and pool.kv_pool_layout() == BLOCK_MAJOR


def _block_major_groups(pool: KVCache) -> Optional[RaidenKVCacheGroups]:
    """One bundle per page namespace for a block-major pool, else None.

    The bundle row holds every layer of a page, so it is registered whole; its
    strided per-layer ``kv_buffer`` views are never registered. An SWA pool is
    block-major when both its sub-pools are; one block-major sub-pool next to a
    layer-major one is refused.
    """
    if isinstance(pool, SWAKVPool) and _is_block_major(
        pool.full_kv_pool
    ) != _is_block_major(pool.swa_kv_pool):
        raise ValueError(
            "an SWA pool's full and SWA sub-pools must both be block-major or "
            "both layer-major"
        )
    if _is_block_major(pool):
        has_layers = pool.layer_num > 0
        groups = RaidenKVCacheGroups(
            full=pool.page_buffers() if has_layers else [],
            swa=[],
            full_layer_ids=[pool.start_layer] if has_layers else [],
        )
    elif isinstance(pool, SWAKVPool) and _is_block_major(pool.full_kv_pool):
        mapping = pool.layers_mapping
        full_ids = sorted(layer for layer, (_, swa) in mapping.items() if not swa)
        swa_ids = sorted(layer for layer, (_, swa) in mapping.items() if swa)
        groups = RaidenKVCacheGroups(
            full=pool.full_kv_pool.page_buffers() if full_ids else [],
            swa=pool.swa_kv_pool.page_buffers() if swa_ids else [],
            full_layer_ids=full_ids[:1],
            swa_layer_ids=swa_ids[:1],
        )
    else:
        return None
    _assert_root_buffers("block-major full KV", groups.full)
    _assert_root_buffers("block-major SWA KV", groups.swa)
    return groups


def _draft_page_scale(full, full_ring, full_stripes, draft) -> int:
    """Pages of a separate draft pool per page of the target's ``full``: the
    target's DCP size for a draft paged at page_size beside a DCP-striped
    target, whose pages tile each widened target page, else 1."""
    dcp = max(full_stripes, default=1)
    paged = [buf for buf, ring in zip(full, full_ring, strict=True) if not ring]
    if dcp > 1 and paged and draft:
        if int(draft[0].shape[0]) == dcp * int(paged[0].shape[0]):
            return dcp
    return 1


def get_raiden_kv_caches(
    pool: KVCache, draft_pool: Optional[KVCache] = None
) -> RaidenKVCacheGroups:
    """Group per-layer device KV tensors by their page-index namespace.

    The TPU fused KV pool stores one [num_blocks, page_size, ...] tensor per
    layer in ``kv_buffer`` and exposes them via ``get_fused_kv_buffer``. Hybrid
    SWA pools allocate full-attention and sliding-window pages independently, so
    they must not share one Raiden block-id list. Speculative decoding uses the
    same page indices for target and draft KV, so append the draft tensors to
    the matching namespace and move them in the same Raiden transfer. Hybrid
    linear-attention pools contribute GDN state rows; ``DSV4TPUTokenToKVPool``
    contributes its compressed full-page sub-pools, SWA pages, and 32-page
    request compressor state rings. A block-major pool contributes one bundle
    per namespace. The split sparse-MLA pool, alone or under a hybrid pool,
    contributes several page buffers per layer (``transfer_page_buffers``).
    """

    def group_one(current_pool: KVCache) -> RaidenKVCacheGroups:
        if isinstance(current_pool, TpuUnifiedSWAKVPool):
            shared_buffers = current_pool.kv_pool.page_buffers()
            _assert_root_buffers("unified shared KV", shared_buffers)
            full_ids = sorted(
                layer
                for layer, (_, swa) in current_pool.layers_mapping.items()
                if not swa
            )
            return RaidenKVCacheGroups(
                full=shared_buffers,
                swa=[],
                full_layer_ids=full_ids,
                swa_layer_ids=[],
                unified_swa_pool=current_pool,
            )
        if hasattr(current_pool, "raiden_full_buffers"):
            dsv41_full = list(current_pool.raiden_full_buffers())
            dsv41_swa = list(current_pool.raiden_swa_buffers())
            _assert_root_buffers("DSV4.1 full KV", dsv41_full)
            _assert_root_buffers("DSV4.1 SWA KV", dsv41_swa)
            _assert_tpu_page_tile_aligned("DSV4.1 full KV", dsv41_full)
            _assert_tpu_page_tile_aligned("DSV4.1 SWA KV", dsv41_swa)
            return RaidenKVCacheGroups(full=dsv41_full, swa=dsv41_swa)
        if isinstance(current_pool, DSV4TPUTokenToKVPool):
            dsv4_full: List[torch.Tensor] = []
            if isinstance(current_pool.c4_kv_pool, TPUDeepSeekV4CSAKVPool):
                dsv4_full.extend(current_pool.c4_kv_pool.nope_buffer)
                dsv4_full.extend(current_pool.c4_kv_pool.rope_buffer)
            if isinstance(current_pool.c4_indexer_kv_pool, TPUDeepSeekV4IndexerPool):
                dsv4_full.extend(
                    current_pool.c4_indexer_kv_pool.index_k_with_scale_buffer
                )
            if isinstance(current_pool.c128_kv_pool, TPUDeepSeekV4HCAKVPool):
                dsv4_full.extend(current_pool.c128_kv_pool.k_buffer)
            dsv4_swa: List[torch.Tensor] = (
                list(current_pool.swa_kv_pool.k_buffer)
                if isinstance(current_pool.swa_kv_pool, TPUDeepSeekV4SWAKVPool)
                else []
            )
            _assert_root_buffers("DSV4 full KV", dsv4_full)
            _assert_root_buffers("DSV4 SWA KV", dsv4_swa)
            return RaidenKVCacheGroups(full=dsv4_full, swa=dsv4_swa)
        bundles = _block_major_groups(current_pool)
        if bundles is not None:
            return bundles
        is_hybrid = isinstance(current_pool, HybridLinearKVPool)
        split_pool = current_pool.full_kv_pool if is_hybrid else current_pool
        if isinstance(split_pool, TpuSplitMLATokenToKVPool):
            paged = split_pool.transfer_page_entries()
            entries = paged + split_pool.transfer_ring_entries()
            split_buffers = [buf for _, _, buf in entries]
            _assert_root_buffers("split MLA KV", split_buffers)
            split_ids = [layer for _, layer, _ in entries]
            if is_hybrid:
                # The hybrid pool's split pool is dense over its full layers.
                mapping = current_pool.full_attention_layer_id_mapping
                global_ids = {dense: layer for layer, dense in mapping.items()}
                split_ids = [global_ids[layer] for layer in split_ids]
            return RaidenKVCacheGroups(
                full=split_buffers,
                swa=[],
                full_layer_ids=split_ids,
                swa_layer_ids=[],
                full_kinds=[kind for kind, _, _ in entries],
                full_shards=[
                    split_pool.transfer_page_shards(kind) for kind, _, _ in entries
                ],
                full_stripes=[
                    split_pool.transfer_page_stripes(kind) for kind, _, _ in entries
                ],
                full_ring=[
                    0 if index < len(paged) else split_pool.raw_ring_pages_cnt
                    for index in range(len(entries))
                ],
            )

        layers_mapping = getattr(current_pool, "layers_mapping", None)
        start = current_pool.start_layer
        if isinstance(current_pool, HybridLinearKVPool):
            # Only full-attention layers own KV; GDN layers ship as state.
            layer_ids = sorted(current_pool.full_attention_layer_id_mapping)
            buffers = [
                current_pool.get_fused_kv_buffer(layer_id) for layer_id in layer_ids
            ]
        elif hasattr(current_pool, "get_fused_kv_buffer"):
            layer_ids = (
                sorted(layers_mapping)
                if layers_mapping
                else list(range(start, start + current_pool.layer_num))
            )
            buffers = [
                current_pool.get_fused_kv_buffer(layer_id) for layer_id in layer_ids
            ]
        elif hasattr(current_pool, "kv_buffer"):
            buffers = list(current_pool.kv_buffer)
            layer_ids = (
                sorted(layers_mapping)
                if layers_mapping
                else list(range(start, start + len(buffers)))
            )
        else:
            raise RuntimeError(
                "Raiden backend requires a fused KV pool exposing kv_buffer; got "
                f"{type(current_pool).__name__}"
            )
        if layers_mapping:
            full = []
            swa = []
            full_ids = []
            swa_ids = []
            for layer_id, buf in zip(layer_ids, buffers, strict=True):
                (swa if layers_mapping[layer_id][1] else full).append(buf)
                (swa_ids if layers_mapping[layer_id][1] else full_ids).append(layer_id)
            return RaidenKVCacheGroups(
                full=full, swa=swa, full_layer_ids=full_ids, swa_layer_ids=swa_ids
            )
        return RaidenKVCacheGroups(
            full=buffers, swa=[], full_layer_ids=layer_ids, swa_layer_ids=[]
        )

    # Lazy: the experimental spec package loads after the platform.
    from sglang_tpu.experimental.speculative.pd_hidden_pool import get_pd_hidden_pool

    hidden_pool = get_pd_hidden_pool() if draft_pool is not None else None
    if hidden_pool is not None:
        # The decode builds the draft KV from these rows, so it never travels.
        draft_pool = None

    groups = group_one(pool)
    full, swa = list(groups.full), list(groups.swa)
    full_ids, swa_ids = list(groups.full_layer_ids), list(groups.swa_layer_ids)
    full_kinds = list(groups.full_kinds) or [""] * len(full)
    full_shards = list(groups.full_shards) or [1] * len(full)
    full_stripes = list(groups.full_stripes) or [1] * len(full)
    full_ring = list(groups.full_ring) or [0] * len(full)
    full_page_scale = [1] * len(full)
    seq_along_lane = _is_seq_along_lane_pool(pool)
    num_draft_full = num_draft_swa = num_hidden_full = 0
    draft_kv_head_num: Optional[int] = None
    draft_swa_kv_head_num: Optional[int] = None
    draft: List[torch.Tensor] = []
    draft_is_swa = False
    draft_swa_sidecar: Optional[_DraftSwaSidecar] = None
    if draft_pool is not None and draft_pool is not pool:
        draft_groups = group_one(draft_pool)
        if groups.unified_swa_pool is not None:
            if draft_groups.full and draft_groups.swa:
                raise RuntimeError(
                    "Raiden does not support mixed full/SWA draft KV pools on "
                    "TpuUnifiedSWAKVPool."
                )
            draft_is_swa = bool(draft_groups.swa)
            draft = list(draft_groups.swa if draft_is_swa else draft_groups.full)
            draft_swa_sidecar = groups.unified_swa_pool.draft_swa_sidecar
            _assert_root_buffers("unified draft KV", draft)
        elif hasattr(pool, "raiden_full_buffers"):
            if draft_groups.full:
                raise RuntimeError(
                    "Raiden DSV4.1 draft KV transfer supports SWA-only drafts; "
                    f"got {len(draft_groups.full)} full-attention draft buffers."
                )
            draft_is_swa = bool(draft_groups.swa)
            draft = list(draft_groups.swa)
            _assert_root_buffers("DSV4.1 draft SWA KV", draft)
            _assert_tpu_page_tile_aligned("DSV4.1 draft SWA KV", draft)
        else:
            num_draft_full, num_draft_swa = (
                len(draft_groups.full),
                len(draft_groups.swa),
            )
            draft_scale = _draft_page_scale(
                full, full_ring, full_stripes, draft_groups.full
            )
            full.extend(draft_groups.full)
            swa.extend(draft_groups.swa)
            full_ids.extend(draft_groups.full_layer_ids)
            swa_ids.extend(draft_groups.swa_layer_ids)
            full_kinds.extend(draft_groups.full_kinds or [""] * num_draft_full)
            full_shards.extend(draft_groups.full_shards or [1] * num_draft_full)
            full_stripes.extend(draft_groups.full_stripes or [1] * num_draft_full)
            full_ring.extend(draft_groups.full_ring or [0] * num_draft_full)
            full_page_scale.extend([draft_scale] * num_draft_full)
        full_draft_pool = getattr(draft_pool, "full_kv_pool", draft_pool)
        swa_draft_pool = getattr(draft_pool, "swa_kv_pool", draft_pool)
        draft_kv_head_num = getattr(full_draft_pool, "head_num", None)
        draft_swa_kv_head_num = getattr(swa_draft_pool, "head_num", None)
        seq_along_lane = seq_along_lane or _is_seq_along_lane_pool(draft_pool)

    if hidden_pool is not None:
        full.append(hidden_pool.buffer)
        full_ids.append(0)
        full_kinds.append("")
        full_shards.append(1)
        full_stripes.append(1)
        full_ring.append(0)
        full_page_scale.append(1)
        num_hidden_full = 1

    state: List[torch.Tensor] = []
    state_type = StateType.MAMBA
    state_max_blocks = 1
    state_shards: List[StateShard] = []
    committed_state_row = None
    read_state_meta = None
    write_state_meta = None
    if hasattr(pool, "raiden_state_buffers"):
        state = list(pool.raiden_state_buffers())
        _assert_root_buffers("DSV4.1 pair state", state)
        _assert_tpu_page_tile_aligned("DSV4.1 pair state", state)
        state_type = StateType.DSV4_REQUEST_STATE
        state_max_blocks = int(getattr(pool, "raiden_state_max_blocks", 1))
        if (
            draft_pool is not None
            and state
            and getattr(draft_pool, "swa_valid_from", None) is not None
            and hasattr(draft_pool, "pack_swa_valid_from")
        ):
            read_state_meta = draft_pool.pack_swa_valid_from
            write_state_meta = draft_pool.unpack_swa_valid_from
    elif isinstance(pool, DSV4TPUTokenToKVPool):
        state = [
            p.state_buffer
            for p in (*pool.compress_state_pools, *pool.indexer_compress_state_pools)
            if isinstance(p, TPUCompressStatePool)
        ]
        _assert_root_buffers("DSV4 compressor state", state)
        state_type = StateType.DSV4_REQUEST_STATE
        state_max_blocks = _TPU_STATE_SLOT_STRIDE_PAGES
        read_state_meta = pool.pack_req_state_meta
        write_state_meta = pool.unpack_req_state_meta
    elif isinstance(pool, HybridLinearKVPool) and isinstance(
        pool.mamba_pool, TpuMambaPool
    ):
        state = pool.mamba_pool.get_state()
        committed_state_row = pool.mamba_pool.committed_row
        # In get_state order: both walk the conv kinds, then the recurrent state.
        state_shards = [
            StateShard(
                kind="conv" if name == "conv" else "ssm",
                layer_id=int(layer_id),
                axis=axis,
                groups=groups,
            )
            for (name, _, axis, layer_id), groups in zip(
                pool.mamba_pool._iter_transfer_state_entries(),
                pool.mamba_pool.get_state_conv_shard_groups(),
                strict=True,
            )
        ]

    # A raw ring's blocks are ring pages by request slot (full_ring); a draft
    # paged at page_size counts its pages per target page (full_page_scale).
    paged_full = {
        int(buf.shape[0]) // scale
        for buf, ring, scale in zip(full, full_ring, full_page_scale, strict=True)
        if not ring
    }
    for name, block_counts in (
        ("full KV", paged_full),
        ("SWA KV", {int(buf.shape[0]) for buf in swa}),
        ("GDN state", {int(buf.shape[0]) for buf in state}),
        ("draft KV", {int(buf.shape[0]) for buf in draft}),
    ):
        if len(block_counts) > 1:
            raise RuntimeError(
                f"Raiden requires uniform {name} block counts; got "
                f"{sorted(block_counts)}"
            )
    sliding_window_size = (
        getattr(pool, "sliding_window", None)
        or getattr(pool, "sliding_window_size", None)
        or getattr(draft_pool, "sliding_window", None)
        or getattr(draft_pool, "sliding_window_size", None)
    )
    return RaidenKVCacheGroups(
        full=full,
        swa=swa,
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        full_kinds=full_kinds if any(full_kinds) else [],
        full_shards=full_shards if any(n > 1 for n in full_shards) else [],
        full_stripes=full_stripes if any(n > 1 for n in full_stripes) else [],
        full_ring=full_ring if any(full_ring) else [],
        full_page_scale=full_page_scale if any(n > 1 for n in full_page_scale) else [],
        num_draft_full=num_draft_full,
        num_draft_swa=num_draft_swa,
        draft_kv_head_num=draft_kv_head_num,
        draft_swa_kv_head_num=draft_swa_kv_head_num,
        num_hidden_full=num_hidden_full,
        state=state,
        state_type=state_type,
        state_max_blocks=state_max_blocks,
        state_shards=state_shards,
        committed_state_row=committed_state_row,
        read_state_meta=read_state_meta,
        write_state_meta=write_state_meta,
        unified_swa_pool=groups.unified_swa_pool,
        draft=draft,
        draft_is_swa=draft_is_swa,
        draft_swa_sidecar=draft_swa_sidecar,
        seq_along_lane=seq_along_lane,
        sliding_window_size=(
            int(sliding_window_size) if sliding_window_size is not None else None
        ),
    )
