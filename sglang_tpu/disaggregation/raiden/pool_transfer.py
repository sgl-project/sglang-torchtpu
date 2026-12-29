"""Layer-addressed Raiden transfers from a pipeline to DP, TP, or matching PP
stages, and from a tensor-parallel prefill whose attention-TP ranks each hold
every KV page (a split sparse-MLA pool) to an attention-DP decode. A pipeline
stage may itself be several attention-TP ranks that each hold every KV page:
its rank 0 sends the pages, and every rank its heads' share of the state."""

from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import json
import logging
import math
import os
import threading
import time
from types import SimpleNamespace
from typing import Any, Sequence
from urllib.parse import urlsplit

import msgspec

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils.network import NetworkAddress
from sglang_tpu.disaggregation.raiden import dram_offload_channel as raiden_offload
from sglang_tpu.disaggregation.raiden import (
    pool_ring_engine,
    pool_side_engine,
)
from sglang_tpu.disaggregation.raiden.common import (
    _NULL_CONTEXT,
    is_profiler_enabled,
    record_trace_meta,
    strip_transfer_req_id_prefix,
    trace_transfer_span,
)
from sglang_tpu.disaggregation.raiden.host_pool import (
    StagingAdmission,
    ranks_per_node,
    slot_host_bytes,
)
from sglang_tpu.disaggregation.raiden.pipeline_final_chunks import FinalChunks
from sglang_tpu.disaggregation.raiden.pool_spans import (
    _BLOCK_MAJOR_KV_RANK,
    _HEAD_MAJOR_KV_RANK,
    _kv_rank,
    _new_transfer_state,
    group_ranks,
    head_runs,
    is_draft_pool,
    is_last_page_pool,
    is_replicated_pool,
    is_state_pool,
    is_swa_pool,
    parse_req_id,
    part_destination_blocks,
    part_req_id,
    part_spans,
    part_uuid,
    pool_is_seq_along_lane,
    pool_kind,
    pool_kv_heads,
    ring_req_id,
    splits_head_packs,
    stage_group,
    stage_req_id,
    stage_uuid,
)
from sglang_tpu.disaggregation.raiden.pull_scheduler import (
    VALID_PULL_SCHEDULES,
    PullCandidate,
    PullTelemetry,
    select_next_wspt_candidate,
)
from sglang_tpu.disaggregation.raiden.serde import (
    MessageTag,
    read_aux_blob,
    write_aux_blob,
)
from sglang_tpu.disaggregation.raiden.state_sharding import (
    normalize_conv_shard_groups,
    resolve_conv_shard_groups,
)
from sglang_tpu.envs import envs

logger = logging.getLogger(__name__)

# Error texts of tpu-sync kv_cache/reshard/request_block_registry.cc.
_REGISTRATION_CANCELLED = "Request block registration was cancelled"
_MISSING_REGISTRATION = "Missing producer block registration"
_EARLY_COMPLETION = "Only an empty producer registration may complete before"
# tpu-sync plans at most 2**20 copies per transfer (pages x pools x consumer ranks).
_TPU_SYNC_MAX_TRANSFER_COPIES = 1 << 20
# Minimum active fallback wait interval (25 ms -> max 40 Hz) for the opt-in
# Decode rank-0 pull pump thread. Native TPU H2D DMA completes 40-80 ms after
# coordinate_transfer returns without an async DMA callback; polling at 500 Hz
# (2 ms) contends on Chip-0 locks and skews TP0/TP1 run_batch latency, while
# event-driven wakeups (_on_pull_future_done, PIPELINE_READY, slot release)
# still wake the pump immediately with timeout=None when idle.
_PUMP_ACTIVE_FALLBACK_MIN_S = 0.025


def _parse_tcp_endpoint(endpoint: str) -> tuple[str, int]:
    """Parse ``tcp://host:port`` or ``tcp://[ipv6]:port`` into ``(host, port)``."""
    parsed = urlsplit(endpoint)
    if parsed.scheme != "tcp" or not parsed.hostname or parsed.port is None:
        raise ValueError(f"Invalid Raiden TCP endpoint: {endpoint!r}")
    return parsed.hostname, int(parsed.port)


def _pipeline_offload_paired_info_index(
    infos: Sequence[dict], *, decode_attn_tp_rank: int, decode_attn_tp_size: int
) -> int | None:
    """Index in ``infos`` of the prefill worker paired 1-to-1 with decode rank
    ``decode_attn_tp_rank`` for DRAM offload host transfers, or None when worker
    counts do not match.

    ``CommonKVReceiver._setup_bootstrap_infos`` iterates target TP ranks outer
    and target PP ranks in reverse order inner, populating ``info["pp_rank"]``.
    We reconstruct ``worker_rank = pp_rank * prefill_tp_size + info_tp_rank``
    so pairing matches ``RaidenPoolTransfer.rank`` regardless of ``infos`` order.
    """
    if not infos or len(infos) != decode_attn_tp_size:
        return None
    prefill_pp_size = max(int(info.get("pp_rank", 0)) for info in infos) + 1
    if len(infos) % prefill_pp_size != 0:
        return None
    prefill_tp_size = len(infos) // prefill_pp_size
    for idx, info in enumerate(infos):
        info_tp_rank = (
            int(info["attn_tp_rank"])
            if "attn_tp_rank" in info
            else idx // prefill_pp_size
        )
        worker_rank = int(info.get("pp_rank", 0)) * prefill_tp_size + info_tp_rank
        if worker_rank == decode_attn_tp_rank:
            return idx
    return None


def _pool(tag: str, tensor, *, index: int, region: str) -> dict:
    """One pool over a whole ``[num_blocks, ...]`` tensor, its block a row."""
    size = math.prod(int(n) for n in tensor.shape[1:]) * tensor.element_size()
    return dict(
        tag=tag,
        storage_index=index,
        base_offset_bytes=0,
        block_stride_bytes=size,
        num_blocks=int(tensor.shape[0]),
        dtype_tag=str(tensor.dtype).removeprefix("torch."),
        regions=[
            dict(
                name=region,
                offset_bytes=0,
                stride_bytes=size,
                unit_bytes=size,
                num_units=1,
            )
        ],
    )


def pool_manifest(groups: Any, attn_tp_size: int = 1) -> list[dict]:
    """Name each local KV page tensor and state tensor by kind and model layer.

    A tensor of per-head attention KV is ``fa`` or ``swa``; a pool that names
    its own buffers (``groups.full_kinds``) keeps those names. A block-major
    bundle is one pool whose block is the whole row,
    ``<kind>.l<first>+<count>``; it pairs only with a bundle of the same
    layers. Target and draft KV pools carry ``seq_along_lane`` when they are
    SEQ_ALONG_LANE; the PD hidden pool is always fused. The state pools
    (state_pools) follow the KV pools.
    """
    target_sal, draft_sal = groups.target_seq_along_lane, groups.draft_seq_along_lane
    pools = []
    per_head = []
    full_kinds = list(getattr(groups, "full_kinds", ()))
    full_shards = list(getattr(groups, "full_shards", ()))
    full_stripes = list(getattr(groups, "full_stripes", ()))
    full_ring = list(getattr(groups, "full_ring", ()))
    for kind, tensors, layer_ids, num_draft, num_hidden, kinds in (
        (
            "fa",
            groups.full,
            groups.full_layer_ids,
            groups.num_draft_full,
            groups.num_hidden_full,
            full_kinds,
        ),
        ("swa", groups.swa, groups.swa_layer_ids, groups.num_draft_swa, 0, []),
    ):
        if len(tensors) != len(layer_ids):
            raise ValueError(f"Raiden {kind} pools need one global layer ID per tensor")
        num_target = len(tensors) - num_draft - num_hidden
        for index, (tensor, layer) in enumerate(zip(tensors, layer_ids)):
            base = (kinds[index] if kinds else "") or kind
            # Draft layer IDs restart at 0, so they need their own namespace; the
            # PD hidden rows have their own page geometry, hence their own class.
            if index < num_target:
                tag_kind = base
            elif index < num_target + num_draft:
                tag_kind = f"draft.{base}"
            else:
                tag_kind = f"pdhid.{base}"
            tag = f"{tag_kind}.l{int(layer)}"
            if not is_replicated_pool(tag):
                per_head.append(tensor)
                if _kv_rank(tensor) == _BLOCK_MAJOR_KV_RANK:
                    tag += f"+{int(tensor.shape[1])}"
            pools.append(_pool(tag, tensor, index=len(pools), region="kv"))
            if index < num_target:
                if target_sal:
                    pools[-1]["seq_along_lane"] = True
            elif index < num_target + num_draft:
                if draft_sal:
                    pools[-1]["seq_along_lane"] = True
            if kind == "fa" and full_shards and full_shards[index] > 1:
                # This rank holds its 1/shards of every page (a split latent or
                # index-key cache); tpu-sync does not read it.
                pools[-1]["shards"] = int(full_shards[index])
            if kind == "fa" and full_stripes and full_stripes[index] > 1:
                # This rank holds whole pages striped by DCP rank; tpu-sync does
                # not read it.
                pools[-1]["stripes"] = int(full_stripes[index])
            if kind == "fa" and full_ring and full_ring[index]:
                # Blocks are ring pages by request slot, not page ids.
                pools[-1]["ring_pages"] = int(full_ring[index])
    if not groups.full and not getattr(groups, "state", ()):
        raise ValueError(
            "Raiden pipeline transfer needs full-attention KV or "
            "linear-attention state in every stage"
        )
    if len({_kv_rank(tensor) for tensor in per_head}) > 1:
        raise ValueError("Raiden pipeline KV layers must share one page layout")
    pools += state_pools(groups, attn_tp_size, first_index=len(pools))
    tags = [pool["tag"] for pool in pools]
    if len(tags) != len(set(tags)):
        raise ValueError("Raiden pipeline transfer requires distinct global layer IDs")
    return pools


def state_pools(groups: Any, attn_tp_size: int, *, first_index: int = 0) -> list[dict]:
    """One pool per linear-attention state tensor, ``gdn.<kind>.l<layer>``, its
    block a request's row.

    Each carries ``shard``, which tpu-sync does not read: the row is ``outer``
    repeats of ``dim`` units of ``unit_bytes`` along the head-sharded axis,
    ``full_dim`` units over all of the attention-TP group, in sub-blocks of
    ``groups`` units that are sharded one by one.
    """
    tensors = list(getattr(groups, "state", ()))
    shards = list(getattr(groups, "state_shards", ()))
    if tensors and len(shards) != len(tensors):
        raise NotImplementedError(
            "Raiden pipeline transfer needs the attention-TP shard layout of "
            "every state tensor, which only GDN (linear-attention) state gives"
        )
    pools = []
    seen: dict[tuple, int] = {}
    for tensor, shard in zip(tensors, shards):
        if shard.axis is None:
            raise NotImplementedError(
                "Raiden pipeline transfer does not move state that every "
                "attention-TP rank holds whole"
            )
        row = [int(n) for n in tensor.shape[1:]]
        dim = row[shard.axis]
        if shard.groups is not None:
            try:
                _, logical_full_dim = resolve_conv_shard_groups(
                    shard.groups, attn_tp_size, expected_local_dim=dim
                )
            except ValueError as exc:
                raise ValueError(
                    f"Raiden pipeline transfer: {shard.kind} state of layer "
                    f"{shard.layer_id} holds {dim} units for sub-blocks "
                    f"{shard.groups} on each of {attn_tp_size} attention-TP "
                    "ranks, so they do not shard evenly"
                ) from exc
            norm_groups = normalize_conv_shard_groups(shard.groups)
        else:
            logical_full_dim = dim * attn_tp_size
            norm_groups = None
        # A layer's second conv tensor is conv1, and so on.
        nth = seen[shard.kind, shard.layer_id] = (
            seen.get((shard.kind, shard.layer_id), -1) + 1
        )
        kind = f"{shard.kind}{nth or ''}"
        pool = _pool(
            f"gdn.{kind}.l{shard.layer_id}",
            tensor,
            index=first_index + len(pools),
            region="state",
        )
        pool["shard"] = dict(
            dim=dim,
            full_dim=logical_full_dim,
            unit_bytes=math.prod(row[shard.axis + 1 :]) * tensor.element_size(),
            outer=math.prod(row[: shard.axis]),
            groups=norm_groups,
        )
        pools.append(pool)
    return pools


def materialized_storage_layout(tensor, getter):
    """Read the layout of the live storage backing an FP8 cache dtype view."""
    layout = getter(tensor)
    if layout is None and str(tensor.dtype) in (
        "torch.float8_e4m3fn",
        "torch.float8_e5m2",
    ):
        import torch

        # An FP8 dtype view can retain uint8 base storage. Matching that dtype
        # lets the layout getter inspect the native storage reference.
        layout = getter(tensor.view(torch.uint8))
    return layout


def layout_fingerprint(
    pools: Sequence[dict], tensors: Sequence[Any], getter, *, ships_pd_hidden: bool
) -> str:
    """Compare per-class page geometry and materialized layout across layer
    subsets; the per-rank head count is left out so a tensor-parallel consumer
    matches its producer, and a state row counts at its full width so a
    tensor-parallel producer matches its consumer. ships_pd_hidden makes both
    ends agree on SGLANG_TPU_PD_DECODE_DRAFT_PREFILL, which the skipped pdhid
    pools cannot."""
    classes = {}
    draft_classes = {}
    schema = "sglang-fused-kv-v2"
    for pool, tensor in zip(pools, tensors):
        # Only the last stage holds the PD hidden pool, whose pages match no target
        # class; both ends build it from the same geometry (pd_hidden_pool.py).
        if pool_kind(pool["tag"]).startswith("pdhid."):
            continue
        layout = materialized_storage_layout(tensor, getter)
        if layout is None:
            raise ValueError("Raiden pipeline KV must have a materialized TPU layout")
        major, tiles, bits = layout
        if is_state_pool(pool["tag"]):
            schema = "sglang-gdn-state-v1"
            kind = pool_kind(pool["tag"])
            signature = _state_signature(pool, tensor, major, tiles)
            if classes.setdefault(kind, signature) != signature:
                raise ValueError(f"Raiden {kind} layers have differing row layouts")
            continue
        draft_pool = is_draft_pool(pool["tag"])
        if is_replicated_pool(pool["tag"]):
            # No axis is per head: both ends hold the same page, or a rank of a
            # split cache 1/shards of its first axis, placed by byte offset.
            pool_schema = "sglang-split-mla-kv-v1"
            page_shape = [int(n) for n in tensor.shape[1:]]
            shards = int(pool.get("shards", 1))
            if shards > 1:
                if not _splits_by_page_rows(tensor, major, tiles):
                    raise ValueError(
                        f"Raiden pipeline transfer: the device layout of split pool "
                        f"{pool['tag']} {list(tensor.shape)} (minor_to_major "
                        f"{[int(n) for n in major]}, tiles {tiles}) does not keep a "
                        "rank's share of a page in one byte range"
                    )
                page_shape[0] *= shards
        elif pool_is_seq_along_lane(pool):
            # Axis 1, the per-rank 2 * kv_heads, is left out.
            pool_schema = "sglang-seq-along-lane-kv-v1"
            page_shape = [int(n) for n in tensor.shape[2:]]
        elif _kv_rank(tensor) == _HEAD_MAJOR_KV_RANK:
            # Axis 1, the per-rank 2 * kv_heads, is left out.
            pool_schema = "sglang-rpa-seq-kv-v1"
            page_shape = [int(tensor.shape[2]), int(tensor.shape[3])]
        elif _kv_rank(tensor) == _BLOCK_MAJOR_KV_RANK:
            # Axis 1, the layer count, differs between stages; the tag carries it.
            pool_schema = "sglang-block-major-kv-v1"
            page_shape = [int(n) for n in tensor.shape[2:]]
        else:
            pool_schema = None
            page_shape = [
                int(tensor.shape[1]),
                int(tensor.shape[3]),
                int(tensor.shape[4]),
            ]
        signature = dict(
            page_shape=page_shape,
            dtype=pool["dtype_tag"],
            minor_to_major=[int(n) for n in major],
            tiles=[[int(n) for n in tile] for tile in tiles],
            element_bits=int(bits or tensor.element_size() * 8),
        )
        if draft_pool:
            # Only the last prefill stage and the decode hold draft pools, and
            # the draft may use a different page layout/dtype from the target
            # (e.g. BF16 fused draft alongside FP8 SEQ_ALONG_LANE target). Keep
            # draft consistency checked locally without altering the target
            # fingerprint shared across all PP stages.
            draft_kind = pool_kind(pool["tag"])
            if draft_kind in draft_classes and draft_classes[draft_kind] != signature:
                raise ValueError(
                    f"Raiden {draft_kind} layers have differing page layouts"
                )
            draft_classes[draft_kind] = signature
            continue
        if pool_schema is not None:
            schema = pool_schema
        kind = pool_kind(pool["tag"])
        if kind in classes and classes[kind] != signature:
            raise ValueError(f"Raiden {kind} layers have differing page layouts")
        classes[kind] = signature
    fields = dict(schema=schema, classes=classes)
    if ships_pd_hidden:
        fields["pd_hidden"] = True
    value = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(value.encode()).hexdigest()


def _splits_by_page_rows(tensor, major, tiles) -> bool:
    """Whether a rank's share of a page, a slab of axis 1, is one byte range
    at the same offset in the whole page: the axes in natural order, and no
    tile reaching axis 1."""
    rank = len(tensor.shape)
    natural = [int(n) for n in major] == list(range(rank - 1, -1, -1))
    return natural and all(len(tile) <= rank - 2 for tile in tiles)


def _state_signature(pool: dict, tensor, major, tiles) -> dict:
    """What both ends of a state transfer must share: the full-width row.

    The row's bytes move by byte offset between tensors of different widths,
    so they must be the row's elements in row-major order on both ends, which
    no shared layout tag can say. That holds when the device keeps the axes in
    their natural order and its one tile either is a single row high or spans
    the last axis, without padding either of the two last axes.
    """
    rank = len(tensor.shape)
    natural = [int(n) for n in major] == list(range(rank - 1, -1, -1))
    tiles = [[int(n) for n in tile] for tile in tiles]
    rows, width = int(tensor.shape[-2]), int(tensor.shape[-1])
    if not (
        natural
        and len(tiles) == 1
        and len(tiles[0]) == 2
        and rows % tiles[0][0] == 0
        and width % tiles[0][1] == 0
        and (tiles[0][0] == 1 or tiles[0][1] == width)
    ):
        raise ValueError(
            f"Raiden pipeline transfer: the device layout of state pool "
            f"{pool['tag']} {list(tensor.shape)} (minor_to_major "
            f"{[int(n) for n in major]}, tiles {tiles}) does not keep a row's "
            "bytes in row-major order, so attention-TP head shards cannot be "
            "placed by byte offset"
        )
    shard = pool["shard"]
    return dict(
        row=[shard["outer"], shard["full_dim"], shard["unit_bytes"]],
        groups=shard["groups"],
        dtype=pool["dtype_tag"],
    )


def _ships_pd_hidden() -> bool:
    """Whether this P/D pair moves draft-input hidden rows instead of draft KV."""
    from sglang.srt.runtime_context import get_spec
    from sglang_tpu.experimental import pd_decode_draft_prefill

    return pd_decode_draft_prefill() and get_spec().speculative_algorithm is not None


def destination_blocks(
    pools: Sequence[dict],
    full: list[int],
    swa: list[int],
    source_full_count: int,
    source_swa_count: int,
) -> dict:
    """Clip a cached prefix and omit the decode-only trailing token page."""
    tags, blocks, counts, skips = [], [], [], []
    for pool in pools:
        is_swa = is_swa_pool(pool["tag"])
        local = list(swa if is_swa else full)
        remote_count = source_swa_count if is_swa else source_full_count
        if len(local) > remote_count:
            local = local[:remote_count]
        if not local:
            continue
        tags.append(pool["tag"])
        blocks.extend(local)
        counts.append(len(local))
        skips.append((remote_count - len(local)) * pool["block_stride_bytes"])
    return dict(
        transfer_pool_tags=tags,
        dst_device_block_ids=blocks,
        dst_block_counts=counts,
        dst_skip_bytes=skips,
    )


def legacy_slot_host_bytes(tensors, max_blocks, getter):
    """Match the legacy native constructor's uniform host-storage page size."""
    first = tensors[0]
    layout = materialized_storage_layout(first, getter)
    if layout is None:
        raise ValueError("Legacy Raiden pools require materialized page layouts")
    major, tiles, _ = layout
    major = tuple(int(n) for n in major)
    if sorted(major) != list(range(len(first.shape))) or major[-1] != 0:
        raise ValueError("Legacy Raiden pools require block-major page layouts")
    page_bytes = math.prod(first.shape[1:]) * first.element_size()
    uniform = all(
        tuple(tensor.shape) == tuple(first.shape)
        and tensor.element_size() == first.element_size()
        for tensor in tensors
    )
    if not uniform and tiles:
        tile = tuple(int(n) for n in tiles[0])
        if len(tile) != 2 or min(tile) <= 0:
            raise ValueError("Legacy Raiden pools require a two-dimensional tile")
        height, width = tile
        minor_width, minor_height = major[:2]
        elements = (
            ((int(first.shape[minor_width]) + width - 1) // width)
            * ((int(first.shape[minor_height]) + height - 1) // height)
            * height
            * width
        )
        for index, dimension in enumerate(first.shape):
            if index not in (0, minor_width, minor_height):
                elements *= int(dimension)
        page_bytes = elements * first.element_size()
    return int(page_bytes) * len(tensors) * max_blocks


def legacy_mirror_slots(pools, slot_bytes: int, ceiling: int, budget: float):
    """Bound full mirrors plus one temporary replacement of an initial storage."""
    if {pool["storage_index"] for pool in pools} != set(range(len(pools))):
        raise ValueError("Legacy Raiden pipeline pools need one pool per storage")
    if any(pool["base_offset_bytes"] != 0 for pool in pools):
        raise ValueError("Legacy Raiden pipeline pools need zero storage offsets")
    extents = [pool["block_stride_bytes"] * pool["num_blocks"] for pool in pools]
    extents = [((extent + 4095) // 4096) * 4096 for extent in extents]
    initial_per_slot = slot_bytes // len(pools)
    for slots in range(ceiling, 0, -1):
        initial = ((initial_per_slot * slots + 4095) // 4096) * 4096
        final = sum(max(initial, extent) for extent in extents)
        # The native allocator creates and copies a replacement before freeing
        # that storage's original buffer; other storages retain their mirrors.
        peak = final + (initial if any(n > initial for n in extents) else 0)
        if peak <= budget:
            return slots, peak
    raise ValueError(
        "Raiden pipeline full mirrors need at least "
        f"{peak / 1024**3:.2f} GiB per rank including pool replacement, but "
        f"SGLANG_RAIDEN_HOST_POOL_GB allows {budget / 1024**3:.2f} GiB; "
        "raise the host budget, lower max-total-tokens, or use a wheel with "
        "bounded pool staging"
    )


def warn_if_staging_exceeds_premapped(staging_bytes: int, premapped_bytes: int) -> bool:
    """Full-mirror staging is carved out of libtpu's premapped DMA buffer; staging
    past the buffer is DMA-mapped as each copy lands, and those mappings stall the
    decode steps. Returns whether the staging exceeds the buffer."""
    if staging_bytes <= premapped_bytes:
        return False
    logger.warning(
        "Raiden host staging of %.1f GiB per rank exceeds libtpu's premapped DMA "
        "buffer of %.1f GiB; set TPU_PREMAPPED_BUFFER_SIZE above the staging size.",
        staging_bytes / 1024**3,
        premapped_bytes / 1024**3,
    )
    return True


class Receive(msgspec.Struct):
    full: list[int]
    # The decode's blocks on the second engine (pool_side_engine), if any.
    side: list[int]
    aux_index: int | None
    ranks: set[int]
    sources: dict[int, dict]
    future: concurrent.futures.Future | None = None
    accepted: bool = False
    deadline: float = 0.0
    endpoints: tuple[str, ...] = ()
    next_attempt: float = 0.0
    armed_until: float = 0.0
    # Early parts by index and stage groups by group: _new_transfer_state().
    parts: dict[int, dict] = {}
    groups: dict[int, dict] = {}
    expected_parts: int | None = None
    # Stage metadata by source stage, and the stages whose first-token
    # metadata arrived.
    stage: dict[int, dict] = {}
    aux_ranks: set[int] = set()
    # Staging reservations held: the room for the closing transfer,
    # (room, "p", index) per early part and (room, "g", group) per group.
    admitted_keys: set = set()
    # The ring page the request's last page lands in, for pools kept in a
    # per-request ring (pool_ring_engine.destination).
    ring_page: int | None = None
    # Twins (pool_side_engine) of the closing transfer, key (), and of each
    # stage group, key ("g", group): _new_transfer_state() and their
    # coordinate arguments. A twin is staged with its full-attention transfer.
    twins: dict[tuple, dict] = {}
    # Ring halves (pool_ring_engine) of the same transfers, likewise.
    rings: dict[tuple, dict] = {}
    # Total full-attention pages held on the prefill worker for this room
    # (decode prefix pages + pages transferred), used by WSPT pull scheduling.
    p0_held_pages: int = 0
    # Per-room monotonic timestamps (seconds) for Decode rank-0 pull telemetry.
    first_ready_at: float = 0.0
    first_dispatch_at: float = 0.0
    last_landed_at: float = 0.0
    telemetry_recorded: bool = False


class StagingPlan(msgspec.Struct, frozen=True):
    slots: int
    mode: str
    options: dict = {}
    mirror_peak: int = 0
    native_slot_bytes: int = 0


class RaidenPoolTransfer:
    """One named-pool engine per worker, sharing its pipeline's reshard
    controller; a pool family with another block count, such as a hybrid
    pool's sliding-window layers, gets a second engine (pool_side_engine), and
    a decode's raw ring a third (pool_ring_engine)."""

    # The second engine's link, when a pool family has an engine of its own.
    side: pool_side_engine.SideLink | None = None
    # The ring engine's link, on a decode that keeps raw rows in a ring.
    ring: pool_ring_engine.RingLink | None = None
    # (rank, workers) on a tensor-parallel producer: its ranks all hold every
    # page, and page i of a transfer moves from rank i % workers.
    stripe: tuple[int, int] | None = None
    # Attention-TP ranks of this pipeline stage on a prefill whose stages are
    # tensor-parallel groups; 1 otherwise. Its ranks all hold every page, and
    # rank 0 of the stage (_stage_sends_pages) sends them; each rank sends its
    # heads' share of a state row.
    stage_tp: int = 1
    full_rank: int | None = None
    full_workers: int = 0
    # (rank, attention TP) on a tensor-parallel producer of per-head KV: its
    # ranks each hold their heads' share of every page, and each sends its
    # heads to the consumer ranks that hold them (pool_spans.head_runs).
    head_shard: tuple[int, int] | None = None
    draft_kv_heads: int | None = None
    draft_swa_kv_heads: int | None = None

    def __init__(self, manager, groups):
        from tpu_sync.api.torch.reshard_client import ReshardClient
        from tpu_sync.rpc import raiden_service_pb2

        self.manager = manager
        self.producer = manager.disaggregation_mode == DisaggregationMode.PREFILL
        self._check_support(raiden_service_pb2)
        self.hbm_mem_type = raiden_service_pb2.MEMORY_TYPE_HBM
        self.lock = threading.RLock()
        self.draft_kv_heads = getattr(groups, "draft_kv_head_num", None)
        self.draft_swa_kv_heads = getattr(groups, "draft_swa_kv_head_num", None)
        # A pool family with another block count gets an engine of its own.
        self.pools, side_pools = pool_side_engine.split_manifest(
            pool_manifest(groups, manager.attn_tp_size)
        )
        family = pool_side_engine.family_of(side_pools)
        self._check_pools(family)
        # The producer's full-attention unit holds all of these, so the layout
        # fingerprint covers them whichever engines wrap them here.
        all_pools, all_tensors = self.pools, list(groups.full)
        # A raw ring has another block count too, and an engine of its own.
        self.pools, self.tensors, ring_pools, ring_tensors = pool_ring_engine.split(
            all_pools, all_tensors
        )
        if not self.pools and family is None:
            raise ValueError(
                "Raiden pipeline transfer requires at least one KV or state pool"
            )
        if not self.producer and not self.pools:
            raise ValueError(
                "Raiden pipeline decode requires at least one full-attention pool"
            )
        if ring_pools:
            pool_ring_engine.check_support(self, ring_pools, family)
        if family is not None:
            pool_side_engine.require_bounded_staging(family)
        # One worker per pipeline stage or attention-TP rank, or per rank of
        # every stage, stage by stage. Rank 0 hosts the shared controller and,
        # on a tensor-parallel decode, plans every transfer for all ranks.
        self.rank = manager.pp_rank * manager.attn_tp_size + manager.attn_tp_rank
        self.workers = manager.pp_size * manager.attn_tp_size
        self._split_among_ranks()
        self.client_type = ReshardClient
        self._init_overlap_state()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1 if self.producer else self.coord_workers,
            thread_name_prefix="raiden-pipeline-transfer",
        )
        self.sent = {}
        self.replies = {}
        self.release_requests = {}
        self.receives: dict[int, Receive] = {}
        # Per-room [full_pages, side_pages] actually registered for native
        # transfer on this producer (post decode-prefix skip and striping).
        self._transferred_page_counts: dict[int, list[int]] = {}
        self.cleared = set()
        self.done_send = set()
        self.done_recv = set()
        self.failed = set()
        self.retired = set()
        self.controller, dispatch, side_addresses, ring_addresses = self._rendezvous(
            side=family, ring=bool(ring_pools)
        )
        self.client = ReshardClient(self.controller)
        self.unit_fields = dict(
            job_name="sglang",
            job_replica_id=self.controller,
            data_name="prefill" if self.producer else "decode",
            data_replica_idx=self.rank if self.full_rank is None else self.full_rank,
        )
        self.unit = SimpleNamespace(**self.unit_fields)
        # A tensor-parallel decode receives one transfer into every rank's
        # engine; a stage or DP replica receives into its own unit only.
        self.dst_units = [
            SimpleNamespace(
                **(
                    self.unit_fields
                    | {"data_replica_idx": self.rank - manager.attn_tp_rank + rank}
                )
            )
            for rank in range(manager.attn_tp_size)
        ]
        self.max_blocks = manager._max_request_blocks()
        side_slots = side_blocks = reserved = 0
        if family is not None:
            # The second engine stages its family's blocks; this one, full pages.
            side_slots, side_blocks, reserved = pool_side_engine.plan_slots(
                manager, family, family.tensors(groups), self.tensors, self.max_blocks
            )
        if ring_pools:
            # A ring half is admitted with its transfer's twin (_admit), and
            # stages one ring page.
            reserved += side_slots * slot_host_bytes(ring_tensors, 1)
        if self.pools:
            staging = self._plan_staging(reserved_bytes=reserved)
        else:
            # A pipeline stage with zero full-attention layers (only linear-
            # attention state) runs no full-attention engine and registers no
            # unit on the full-attention store; the stages with full-attention
            # layers cover dense transfer_rank 0..full_workers-1 instead.
            staging = StagingPlan(slots=max(1, side_slots), mode="none")
        # A twin's blocks are admitted with its full-attention transfer.
        # Only rank 0 coordinates pulls across all attention-TP ranks, so cap
        # concurrent in-flight pulls on rank 0 while non-zero ranks keep full
        # staging capacity and immediately register twin expectations.
        rank0_pull_cap = (
            self.max_inflight_pulls
            if (
                self.max_inflight_pulls > 0
                and not self.producer
                and manager.attn_tp_rank == 0
            )
            else None
        )
        self.admission = StagingAdmission(
            staging.slots * self.max_blocks,
            side_slots * side_blocks if family is not None else None,
            max_in_flight=rank0_pull_cap,
        )
        if self.pools:
            self.engine = self._start_engine(
                tensors=self.tensors,
                max_blocks=self.max_blocks,
                slots=staging.slots,
                dispatch=dispatch,
                worker_rank=self.full_rank,
                parallelism=self.full_workers,
            )
        else:
            self.engine = None
        if ring_pools:
            self.ring = pool_ring_engine.build(
                self,
                pools=ring_pools,
                tensors=ring_tensors,
                addresses=ring_addresses,
                slots=side_slots,
            )
        if self.engine is not None:
            fingerprint = self._register_pools(
                engine=self.engine,
                client=self.client,
                unit=self.unit,
                pools=self.pools,
                tensors=self.tensors,
                staging_options=staging.options,
                fingerprint_of=(all_pools, all_tensors),
                transfer_rank=self.full_rank,
                transfer_parallelism=self.full_workers,
            )
        else:
            fingerprint = ""
        if self.ring is not None:
            pool_ring_engine.register_unit(self, fingerprint)
        if family is not None:
            self.side = pool_side_engine.build(
                self,
                family=family,
                pools=side_pools,
                tensors=family.tensors(groups),
                addresses=side_addresses,
                slots=side_slots,
                max_blocks=side_blocks,
            )
        self._log_ready(staging=staging, fingerprint=fingerprint)
        if (
            not self.producer
            and manager.attn_tp_rank == 0
            and self.pull_pump_interval_s > 0.0
        ):
            self.start_pump()

    def _init_overlap_state(self) -> None:
        """Early-part and stage-group configuration and state, both off by default."""
        self.early_parts = envs.SGLANG_RAIDEN_PIPELINE_EARLY_PARTS.get()
        self.part_min_pages = max(1, envs.SGLANG_RAIDEN_PIPELINE_PART_PAGES.get())
        self.max_transfer_pages = max(
            0, envs.SGLANG_RAIDEN_PIPELINE_MAX_TRANSFER_PAGES.get()
        )
        self.max_inflight_pulls = max(
            0, envs.SGLANG_RAIDEN_PIPELINE_MAX_INFLIGHT_PULLS.get()
        )
        self.pull_schedule = (
            envs.SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE.get().strip().lower()
        )
        if self.pull_schedule not in VALID_PULL_SCHEDULES:
            raise ValueError(
                "SGLANG_RAIDEN_PIPELINE_PULL_SCHEDULE must be one of "
                f"{VALID_PULL_SCHEDULES}, got {self.pull_schedule!r}"
            )
        self.pull_pump_interval_s = max(
            0.0, float(envs.SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS.get()) / 1000.0
        )
        if 0.0 < self.pull_pump_interval_s < _PUMP_ACTIVE_FALLBACK_MIN_S:
            logger.warning(
                "SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS=%.1f ms is below the %.1f ms "
                "Chip-0 contention floor; clamping active fallback poll interval "
                "to %.1f ms (event wakeups remain immediate)",
                self.pull_pump_interval_s * 1000.0,
                _PUMP_ACTIVE_FALLBACK_MIN_S * 1000.0,
                _PUMP_ACTIVE_FALLBACK_MIN_S * 1000.0,
            )
        self.pull_pump_effective_interval_s = (
            max(self.pull_pump_interval_s, _PUMP_ACTIVE_FALLBACK_MIN_S)
            if self.pull_pump_interval_s > 0.0
            else 0.0
        )
        self.pull_rpc_equiv_pages = max(
            1, int(envs.SGLANG_RAIDEN_PIPELINE_PULL_RPC_EQUIV_PAGES.get())
        )
        self.pull_aging_factor = max(
            0.0, float(envs.SGLANG_RAIDEN_PIPELINE_PULL_AGING_FACTOR.get())
        )
        self.pull_min_aging_wait_s = max(
            0.0, float(envs.SGLANG_RAIDEN_PIPELINE_PULL_MIN_AGING_WAIT_S.get())
        )
        self._pump_stop: threading.Event | None = None
        self._pump_wake: threading.Event | None = None
        self._pump_thread: threading.Thread | None = None
        self._pull_telemetry = PullTelemetry()
        self._slot_released_in_poll = False
        self.stage_parts = (
            envs.SGLANG_RAIDEN_PIPELINE_STAGE_PARTS.get() and self.producer
        )
        self.stage_group_size = max(1, envs.SGLANG_RAIDEN_PIPELINE_STAGE_GROUP.get())
        self.coord_workers = max(1, envs.SGLANG_RAIDEN_PIPELINE_COORD_WORKERS.get())
        self.early_close = (
            envs.SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE.get() and self.producer
        )
        if self.early_close and self.stage_parts:
            raise ValueError(
                "SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE moves each stage's share in the "
                "closing transfer, which stage groups replace; unset "
                "SGLANG_RAIDEN_PIPELINE_STAGE_PARTS"
            )
        if self.stripe is not None and (
            self.early_parts or self.stage_parts or self.early_close
        ):
            raise ValueError(
                "SGLANG_RAIDEN_PIPELINE_EARLY_PARTS, SGLANG_RAIDEN_PIPELINE_STAGE_PARTS "
                "and SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE overlap the transfer with a "
                "pipeline-parallel prefill only; unset them on a tensor-parallel "
                "prefill"
            )
        # A head-sharded prefill offers each finished chunk as an early part;
        # stage groups and the early close split the transfer by pipeline stage.
        if self.head_shard is not None and (self.stage_parts or self.early_close):
            raise ValueError(
                "SGLANG_RAIDEN_PIPELINE_STAGE_PARTS and "
                "SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE overlap the transfer with a "
                "pipeline-parallel prefill only; unset them on a tensor-parallel "
                "prefill"
            )
        if self.stage_tp > 1 and (
            self.early_parts or self.stage_parts or self.early_close
        ):
            raise NotImplementedError(
                "SGLANG_RAIDEN_PIPELINE_EARLY_PARTS, SGLANG_RAIDEN_PIPELINE_STAGE_PARTS "
                "and SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE overlap the transfer with "
                "pipeline stages of one attention-TP rank only; unset them on a "
                f"prefill whose stages are {self.stage_tp} attention-TP ranks"
            )
        if self.early_close and get_parallel().pp_async_batch_depth < 1:
            raise ValueError(
                "SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE needs --pp-async-batch-depth 1: "
                "the last stage closes its share on the deferred output send"
            )
        if not self.producer and self.early_parts:
            try:
                decode_radix = get_disagg().disaggregation_decode_enable_radix_cache
            except ValueError:
                decode_radix = False
            if decode_radix:
                raise ValueError(
                    "SGLANG_RAIDEN_PIPELINE_EARLY_PARTS does not support "
                    "--disaggregation-decode-enable-radix-cache; unset "
                    "SGLANG_RAIDEN_PIPELINE_EARLY_PARTS on decode"
                )
        # Producer: this stage's final chunks until their KV is handed off.
        self.final_chunks = FinalChunks(self) if self.producer else None
        # A ReshardClient owns one socket, so each coordinating thread has its own.
        self._thread_clients = threading.local()
        # Producer: a room's early parts, and this stage's closing part.
        self.early: dict[int, dict] = {}
        self.stage: dict[int, dict] = {}
        self.fence_executor = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="raiden-stage-fence"
            )
            if self.stage_parts
            else None
        )

    def _check_support(self, raiden_service_pb2) -> None:
        """Reject topologies and native builds the pipeline transfer cannot serve."""
        manager = self.manager
        if manager.attn_cp_size != 1:
            raise ValueError("Raiden pipeline transfer requires attention CP=1")
        if self.producer and manager.attn_tp_size == 1 and manager.pp_size <= 1:
            raise ValueError(
                "Raiden pipeline transfer requires a pipeline producer with "
                "attention TP=1, or a tensor-parallel one"
            )
        if manager.attn_tp_size != 1 and manager.pp_size != 1 and not self.producer:
            raise ValueError(
                "Raiden pipeline transfer takes attention TP>1 with pipeline "
                "stages on the prefill only"
            )
        if (
            "wire_pool_indices"
            not in raiden_service_pb2.StartTransferRequest.DESCRIPTOR.fields_by_name
        ):
            raise RuntimeError(
                "Raiden pipeline transfer requires tpu-sync PP pool-resharding support"
            )

    def _split_among_ranks(self) -> None:
        """How a producer's attention-TP ranks split a transfer: a pipeline
        stage's rank 0 sends its pages (stage_tp), or every rank sends its
        heads of every per-head page (head_shard), or the ranks stripe pages
        they all hold whole (stripe)."""
        manager = self.manager
        if not self.producer or manager.attn_tp_size == 1:
            return
        if manager.pp_size > 1:
            self.stage_tp = manager.attn_tp_size
        elif self._pools_are_per_head():
            self.head_shard = (manager.attn_tp_rank, manager.attn_tp_size)
            self._check_head_packs()
        else:
            self.stripe = (self.rank, self.workers)

    def _check_head_packs(self) -> None:
        """Refuse at startup a per-head pool whose rank holds part of an fp8
        pack, which no transfer from this prefill could move."""
        tp = self.head_shard[1]
        for pool, tensor in zip(self.pools, self.tensors):
            heads = pool_kv_heads(
                pool,
                tensor,
                self._total_kv_heads(),
                draft_total_kv_heads=self.draft_kv_heads,
                draft_swa_total_kv_heads=self.draft_swa_kv_heads,
                src_tp=tp,
            )
            if splits_head_packs(pool, tensor, heads, tp):
                raise NotImplementedError(
                    f"Raiden pipeline transfer moves whole 32-bit packs of KV, but "
                    f"{pool['tag']} packs two of its {heads} kv-heads into each "
                    f"word and each of {tp} attention-TP ranks holds one; use a "
                    "bf16 KV cache (--kv-cache-dtype bfloat16) on both engines"
                )

    def _pools_are_per_head(self) -> bool:
        """Whether this worker's KV pools are per-head KV, of which each
        attention-TP rank holds its heads' share, rather than pages every rank
        holds whole (is_replicated_pool)."""
        return not any(is_replicated_pool(pool["tag"]) for pool in self.pools)

    def _check_pools(self, family) -> None:
        """Reject pools a tensor-parallel producer cannot move, be it the
        whole prefill or one pipeline stage of it. It holds its heads' share
        of per-head KV and of linear-attention state, and the whole of every
        other page. Its ranks either all send their heads of every per-head
        page, or split the whole pages between them, so one producer cannot
        hold both kinds."""
        manager = self.manager
        if manager.attn_tp_size == 1 or not self.producer:
            return
        if (
            family is not None
            and family is not pool_side_engine.STATE
            and manager.pp_size > 1
        ):
            raise NotImplementedError(
                "Raiden pipeline transfer moves from a pipeline stage of "
                f"{manager.attn_tp_size} attention-TP ranks only pages every rank "
                f"holds whole and linear-attention state, not {family.cargo}; "
                "run the prefill with --tp-size 1"
            )
        per_head = [
            pool["tag"] for pool in self.pools if not is_replicated_pool(pool["tag"])
        ]
        if per_head and manager.pp_size > 1:
            raise NotImplementedError(
                "Raiden pipeline transfer moves from a pipeline stage of "
                f"{manager.attn_tp_size} attention-TP ranks only KV pages every "
                f"rank holds whole, but {per_head[0]} is per-head KV; run the "
                "prefill with --tp-size 1"
            )
        if per_head and family is not None and family is not pool_side_engine.STATE:
            raise NotImplementedError(
                "Raiden pipeline transfer moves a tensor-parallel prefill's "
                f"per-head KV without a second engine for {family.cargo}; "
                "disable hybrid SWA memory on the prefill"
            )
        bundles = [tag for tag in per_head if "+" in tag]
        if bundles:
            raise NotImplementedError(
                "Raiden pipeline transfer slices a tensor-parallel prefill's "
                f"per-head KV by layer, but {bundles[0]} is a block-major bundle; "
                "unset SGLANG_TPU_USE_BLOCK_MAJOR_KV on the prefill"
            )
        if per_head and len(per_head) != len(self.pools):
            whole = next(p["tag"] for p in self.pools if is_replicated_pool(p["tag"]))
            raise NotImplementedError(
                "Raiden pipeline transfer moves from a tensor-parallel prefill "
                "either per-head KV or KV pages every attention-TP rank holds "
                f"whole, not both: {per_head[0]} is per-head and {whole} is whole; "
                f"unset {envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name} on the prefill."
            )
        split = [pool["tag"] for pool in self.pools if pool.get("shards", 1) > 1]
        if split:
            raise NotImplementedError(
                "Raiden pipeline transfer moves from a tensor-parallel prefill "
                f"only whole pages, but {split[0]} is split across ranks."
            )

    def _rendezvous(
        self, *, side, ring: bool = False
    ) -> tuple[str, str, tuple[str, str] | None, tuple[str, str] | None]:
        """Host the shared reshard controller on rank 0 and hand every worker its
        (reshard service, Raiden controller) addresses, plus the second store's
        when a pool family has its own engine (``side``, the family or None)
        and the ring store's with ``ring``."""
        from tpu_sync.api.torch.reshard_store import RaidenId, ReshardStore

        manager = self.manager
        self.store = None
        self.side_store = None
        self.ring_store = None
        addresses = None
        if self.rank == 0:
            # tpu-sync's ReshardStore formats "<store_server_ip>:<port>" when
            # binding its gRPC RaidenController; a bare IPv6 literal must be
            # bracketed so gRPC parses host and port instead of failing DNS.
            store_ip = (
                f"[{manager.local_ip}]"
                if ":" in manager.local_ip and not manager.local_ip.startswith("[")
                else manager.local_ip
            )

            def store(data_name: str):
                return ReshardStore(
                    RaidenId(
                        job_name="sglang",
                        job_replica_id=NetworkAddress(
                            manager.local_ip, manager._control_port
                        ).to_host_port_str(),
                        data_name=data_name,
                        data_replica_idx=0,
                    ),
                    store_server_ip=store_ip,
                )

            def store_addresses(owned) -> tuple[str, str]:
                return (
                    NetworkAddress(
                        manager.local_ip, owned.reshard_service_port
                    ).to_host_port_str(),
                    owned.raiden_controller_address,
                )

            self.store = store("pipeline")
            addresses = store_addresses(self.store)
            if side is not None:
                with pool_side_engine.private_native_servers():
                    self.side_store = store(side.store_name)
                addresses += store_addresses(self.side_store)
            if ring:
                with pool_side_engine.private_native_servers():
                    self.ring_store = store(pool_ring_engine.STORE_NAME)
                addresses += store_addresses(self.ring_store)
        pp_group = get_parallel().pp_group if manager.pp_size > 1 else None
        if pp_group is not None:
            addresses = pp_group.broadcast_object(addresses, src=0)
        if manager.attn_tp_size > 1:
            addresses = get_parallel().attn_tp_group.broadcast_object(addresses, src=0)
        # Rank 0 decides from its own layers; every worker must agree with it.
        local = side is not None
        if local != (len(addresses) >= 4):
            raise ValueError(
                "Raiden pipeline workers disagree on the sliding-window engine: "
                f"rank {self.rank} has {'' if local else 'no '}sliding-window "
                f"layers but rank 0 has {'none' if local else 'some'}; with hybrid "
                "SWA memory every pipeline stage needs sliding-window layers, so "
                "pick a stage layout that gives each stage some, or "
                f"{pool_side_engine.DISABLE_HYBRID_SWA}"
            )
        # A ring comes with a second store (pool_ring_engine.check_support).
        if ring != (len(addresses) == 6):
            raise ValueError(
                "Raiden pipeline workers disagree on the raw ring engine: rank "
                f"{self.rank} has {'a' if ring else 'no'} raw ring but rank 0 has "
                f"{'none' if ring else 'one'}; set SGLANG_TPU_DSA_KPOOL_RAW_RING "
                "alike on every rank"
            )
        if pp_group is not None:
            stage_has_full = pp_group.all_gather_object(bool(self.pools))
        else:
            stage_has_full = [bool(self.pools)]
        full_stages = [r for r, has in enumerate(stage_has_full) if has]
        if not full_stages:
            raise ValueError(
                "Raiden pipeline transfer requires at least one stage with "
                "full-attention pools"
            )
        self.full_workers = len(full_stages) * manager.attn_tp_size
        self.full_rank = (
            full_stages.index(manager.pp_rank) * manager.attn_tp_size
            + manager.attn_tp_rank
            if self.pools
            else None
        )
        return (
            addresses[0],
            addresses[1],
            addresses[2:4] if local else None,
            addresses[4:6] if ring else None,
        )

    def _plan_staging(self, *, reserved_bytes: int) -> StagingPlan:
        """Stage through bounded per-pool leases when the installed Raiden
        supports them, and through checked full mirrors otherwise;
        ``reserved_bytes`` of the budget belong to the second engine."""
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        # Every tensor counts at max_blocks: the engine sizes each layer's host
        # buffer for num_slots * max_blocks rows, whatever a transfer stages.
        slots = self.manager._num_slots(
            self.tensors, self.max_blocks, reserved_bytes=reserved_bytes
        )
        parameters = inspect.signature(KVCacheManager.register_pools).parameters
        if not {"staging_leases", "staging_blocks_per_pool"} <= parameters.keys():
            return self._plan_full_mirrors(slots=slots, parameters=parameters)
        return StagingPlan(
            slots=slots,
            mode="leases",
            options=dict(
                staging_leases=slots,
                staging_blocks_per_pool=[
                    1 if is_last_page_pool(pool["tag"]) else self.max_blocks
                    for pool in self.pools
                ],
            ),
        )

    def _plan_full_mirrors(self, *, slots: int, parameters) -> StagingPlan:
        """Bound legacy full host mirrors by this rank's share of the host budget."""
        import torch

        manager = self.manager
        if os.environ.get("RAIDEN_SHM_KEY"):
            raise ValueError(
                "Legacy pipeline full mirrors do not support RAIDEN_SHM_KEY"
            )
        if set(parameters) != {"self", "pools"}:
            raise RuntimeError("Unsupported Raiden register_pools signature")
        from torch_tpu._internal.sync.sync import synchronize

        synchronize(self.tensors, wait=True)
        initial_slot_bytes = legacy_slot_host_bytes(
            self.tensors,
            self.max_blocks,
            torch.tpu.get_device_layout_if_materialized,
        )
        local_ranks = ranks_per_node(
            manager.attn_tp_size,
            manager.attn_dp_size,
            manager.system_dp_size,
            get_parallel().nnodes,
            manager.attn_cp_size,
            manager.pp_size,
        )
        budget = envs.SGLANG_RAIDEN_HOST_POOL_GB.get() * 1024**3 / local_ranks
        slots, mirror_peak = legacy_mirror_slots(
            pools=self.pools,
            slot_bytes=initial_slot_bytes,
            ceiling=slots,
            budget=budget,
        )
        premapped = os.environ.get("TPU_PREMAPPED_BUFFER_SIZE")
        if premapped is not None:
            warn_if_staging_exceeds_premapped(
                staging_bytes=mirror_peak, premapped_bytes=int(premapped)
            )
        return StagingPlan(
            slots=slots,
            mode="full_mirrors",
            mirror_peak=mirror_peak,
            native_slot_bytes=initial_slot_bytes,
        )

    def _start_engine(
        self,
        *,
        tensors: list[Any],
        max_blocks: int,
        slots: int,
        dispatch: str,
        port_offset: int = 0,
        worker_rank: int | None = None,
        parallelism: int | None = None,
    ):
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        manager = self.manager
        rank = self.rank if worker_rank is None else worker_rank
        streams = self.workers if parallelism is None else parallelism
        return KVCacheManager(
            kv_caches=tensors,
            node_id=rank,
            local_control_port=manager._control_port + port_offset,
            max_blocks=max_blocks,
            num_slots=slots,
            timeout_s=manager._timeout_s,
            listener_port=0,
            parallelism=streams,
            raiden_controller_address=dispatch,
            worker_id=f"worker_{rank}",
        )

    def _register_pools(
        self,
        *,
        engine,
        client,
        unit,
        pools,
        tensors,
        staging_options: dict,
        fingerprint_of: tuple[list[dict], list[Any]] | None = None,
        transfer_rank: int | None = None,
        transfer_parallelism: int | None = None,
    ) -> str:
        """Register the named layer pools natively and this worker's unit with
        the controller; returns the layout fingerprint peers must match, over
        the pools and tensors ``fingerprint_of`` when they are not the
        engine's own."""
        import torch

        engine.register_pools(pools, **staging_options)
        fingerprint = layout_fingerprint(
            *(fingerprint_of or (pools, tensors)),
            torch.tpu.get_device_layout_if_materialized,
            ships_pd_hidden=_ships_pd_hidden(),
        )
        self._register_unit(
            engine=engine,
            client=client,
            unit=unit,
            pools=pools,
            fingerprint=fingerprint,
            transfer_rank=transfer_rank,
            transfer_parallelism=transfer_parallelism,
        )
        return fingerprint

    def _register_unit(
        self,
        *,
        engine,
        client,
        unit,
        pools,
        fingerprint: str,
        transfer_rank: int | None = None,
        transfer_parallelism: int | None = None,
    ) -> None:
        """Register the work unit of ``engine``, which wraps ``pools``."""
        client.register_work_unit(
            unit=unit,
            shards=[engine.transfer_address],
            control_plane_rpc_address=engine.listener_address,
            pool_manifest=pools,
            layout_fingerprint=fingerprint,
            page_tokens=self.manager.kv_args.page_size,
            transfer_parallelism=(
                self.workers if transfer_parallelism is None else transfer_parallelism
            ),
            transfer_rank=self.rank if transfer_rank is None else transfer_rank,
        )

    def _log_ready(self, *, staging: StagingPlan, fingerprint: str) -> None:
        manager = self.manager
        logger.info(
            "Raiden pipeline ready: mode=%s pp=%d/%d tp=%d/%d local_rank=%d "
            "page_tokens=%d staging=%s slots=%d native_slot_bytes=%d mirror_peak_bytes=%d "
            "max_transfer_pages=%d max_inflight_pulls=%d pull_schedule=%s pull_pump_ms=%.1f "
            "pull_aging_factor=%.2f pull_min_aging_wait_s=%.2f "
            "layout_fingerprint=%s pools=%s",
            "prefill" if self.producer else "decode",
            manager.pp_rank,
            manager.pp_size,
            manager.attn_tp_rank,
            manager.attn_tp_size,
            manager._local_rank,
            manager.kv_args.page_size,
            staging.mode,
            staging.slots,
            staging.native_slot_bytes,
            staging.mirror_peak,
            self.max_transfer_pages,
            self.max_inflight_pulls,
            self.pull_schedule,
            self.pull_pump_effective_interval_s * 1000.0,
            self.pull_aging_factor,
            self.pull_min_aging_wait_s,
            fingerprint,
            json.dumps(self.pools, sort_keys=True),
        )

    def _send(self, endpoint, frames):
        self.manager._send_multipart_locked(endpoint, frames)

    @staticmethod
    def _validate_room(room: int) -> None:
        if not 0 < room < (1 << 63):
            raise ValueError(
                "Raiden pipeline bootstrap_room must be a positive signed 64-bit "
                "integer for the native transfer UUID"
            )

    # ----- producer: early parts -------------------------------------------

    def offer_part(self, room: int, start: int, block_ids: list[int]) -> None:
        """Offer full-attention pages that are final before the prefill ends.

        Pages gather until they make part_min_pages; each such run registers
        as its own native transfer once the decode has named the room, and the
        decode pulls it while the pipeline keeps computing. Pages still
        gathering when the prefill ends ride the closing transfer.
        """
        if not self.early_parts or not block_ids:
            return
        self._validate_room(room)
        mgr = self.manager
        with self.lock:
            if (
                mgr.is_aborted(room)
                or room in self.sent
                or room in self.stage
                or room in self.failed
            ):
                return
            state = self.early.setdefault(room, dict(offered=0, pending=None, parts=[]))
            p_start, p_blocks = state["pending"] or (start, [])
            if p_start + len(p_blocks) != start:
                raise ValueError(
                    f"Raiden pipeline room {room} offered pages out of order"
                )
            p_blocks = p_blocks + [int(b) for b in block_ids]
            if len(p_blocks) < self.part_min_pages:
                state["pending"] = (p_start, p_blocks)
                return
            state["pending"] = None
            self._reply_part(room, self._add_part(state, p_start, p_blocks))

    def _add_part(self, state: dict, start: int, pages: list[int]) -> dict:
        """Append the part of ``pages``, the room's pages from ``start`` on."""
        part = dict(
            index=len(state["parts"]),
            start=start,
            full=pages,
            registered=False,
            replied=set(),
            done=False,
            expires=time.monotonic() + self.manager._timeout_s,
        )
        state["parts"].append(part)
        state["offered"] = start + len(pages)
        return part

    def _transfer_page_cap(self, room) -> int:
        """Maximum pages per transfer part so one transfer stays within
        tpu-sync's 2**20 copy-plan limit (pages x pools x consumer ranks).
        Returns 0 if consumer metadata has not arrived yet."""
        replies = self.replies.get(room)
        max_stripe = (
            max((int(v) for v in self._dst_page_stripes(room).values()), default=1)
            if replies
            else 1
        )
        if self.max_transfer_pages > 0:
            cap = self.max_transfer_pages
        else:
            if not replies:
                return 0
            dst_attn_tp = max(
                (int(meta.get("attn_tp_size") or 1) for meta in replies.values()),
                default=1,
            )
            pool_count = max(
                (int(meta.get("pool_count") or 0) for meta in replies.values()),
                default=0,
            ) or (len(getattr(self, "pools", ())) * self.manager.pp_size)
            copies_per_page = max(1, pool_count * dst_attn_tp)
            cap = max(1, _TPU_SYNC_MAX_TRANSFER_COPIES // copies_per_page)
        if max_stripe > 1:
            cap = max(max_stripe, (cap // max_stripe) * max_stripe)
        return cap

    def _cap_closing(self, room, full: list[int]) -> None:
        """Offer what a closing transfer would hold beyond the per-transfer
        page cap as sequential parts of that many pages. Hold the manager's
        state lock."""
        cap = self._transfer_page_cap(room)
        offered = self.early.get(room, {}).get("offered", 0)
        if not cap or self.stripe is not None or len(full) - offered <= cap:
            return
        state = self.early.setdefault(room, dict(offered=0, pending=None, parts=[]))
        # Pages still gathering for an early part move with these parts.
        state["pending"] = None
        while len(full) - state["offered"] > cap:
            start = state["offered"]
            self._add_part(state, start, full[start : start + cap])

    def _prefix_pages(self, room) -> int:
        """Pages of the request the decode already holds (its radix cache).
        The room's transfers leave them out, and count pages from there on."""
        prefixes = {
            int(meta.get("prefix_len", 0))
            for meta in self.replies.get(room, {}).values()
        }
        if len(prefixes) > 1:
            raise ValueError(
                f"Raiden pipeline consumers of room {room} disagree on their prefix"
            )
        prefix_len = prefixes.pop() if prefixes else 0
        if not prefix_len:
            return 0
        page_tokens = self.manager.kv_args.page_size
        max_stripe = (
            max((int(v) for v in self._dst_page_stripes(room).values()), default=1)
            if self.replies.get(room)
            else 1
        )
        align_tokens = page_tokens * max_stripe
        if prefix_len % align_tokens:
            raise ValueError(
                f"Raiden pipeline room {room}: the decode's prefix of {prefix_len} "
                f"tokens does not end on a page of {align_tokens}"
            )
        if self.early_parts or self.stage_parts or self.stripe is not None:
            raise ValueError(
                "A decode prefix (decode radix cache) moves in a pipeline-parallel "
                "prefill's closing transfer only; unset "
                "SGLANG_RAIDEN_PIPELINE_EARLY_PARTS and "
                "SGLANG_RAIDEN_PIPELINE_STAGE_PARTS"
            )
        return prefix_len // page_tokens

    def _close(self, room, full: list[int], side: list[int], aux: bytes) -> None:
        """Make the room's closing transfer, and the parts a long one is cut
        into, from the pages after the decode's prefix. Hold the manager's
        state lock."""
        all_full = [int(b) for b in full]
        skip = self._prefix_pages(room)
        if skip > len(all_full) or (skip == len(all_full) > 0 and self.moves_state):
            raise ValueError(
                f"Raiden pipeline room {room}: the decode's prefix of {skip} pages "
                f"covers the request's {len(all_full)}"
            )
        remaining = all_full[skip:]
        self._cap_closing(room, remaining)
        self.sent[room] = self._closing_entry(
            room, remaining, [int(b) for b in side], aux, skip=skip, all_full=all_full
        )

    def _close_again(self, room) -> None:
        """Close the room again once its first consumer names a prefix: a
        stage may close before the decode's request reaches it. Nothing of the
        room is registered or announced before that request. Hold the
        manager's state lock."""
        item = self.sent.get(room)
        if item is None:
            return
        self.early.pop(room, None)
        # Prefer the full un-skipped page list captured by _close() (which is
        # populated even when close_early() ran before send_blocks was filled
        # at finalize), falling back to send_blocks otherwise.
        full = item.get("all_full")
        if full is None:
            full = list(self.manager._prefill.send_blocks.get(room, []))
        self._close(room, full, item["side"], item["aux"])

    def _dst_attn_tp(self, room) -> int:
        widths = {int(meta["attn_tp_size"]) for meta in self.replies[room].values()}
        if len(widths) != 1:
            raise ValueError(
                "Raiden pipeline consumers of one request disagree on attention TP"
            )
        return widths.pop()

    def _page_shards(self) -> dict:
        """``{pool kind: ranks}`` for this worker's pools whose pages its
        attention-TP ranks split."""
        return {
            pool_kind(pool["tag"]): int(pool["shards"])
            for pool in self.pools
            if pool.get("shards", 1) > 1
        }

    def _page_stripes(self) -> dict:
        """``{pool kind: dcp_size}`` for this worker's pools whose whole pages
        are striped across DCP ranks."""
        return {
            pool_kind(pool["tag"]): int(pool["stripes"])
            for pool in self.pools
            if pool.get("stripes", 1) > 1
        }

    def _dst_ring(self, room) -> bool:
        """Whether the room's consumers keep the last page of the last-page
        pools in a ring, so that it moves as the transfer's ring half
        (pool_ring_engine)."""
        rings = {bool(meta.get("ring")) for meta in self.replies[room].values()}
        if len(rings) != 1:
            raise ValueError(
                "Raiden pipeline consumers of one request disagree on the raw ring"
            )
        if not rings.pop():
            return False
        if self.side is None or self.stripe is not None:
            raise NotImplementedError(
                "Raiden pipeline transfer fills a decode's raw ring from a "
                "pipeline-parallel prefill with a second engine only; unset "
                "SGLANG_TPU_DSA_KPOOL_RAW_RING on the decode"
            )
        return True

    def _dst_page_shards(self, room) -> dict:
        splits = {
            json.dumps(meta.get("page_shards", {}), sort_keys=True)
            for meta in self.replies[room].values()
        }
        if len(splits) != 1:
            raise ValueError(
                "Raiden pipeline consumers of one request disagree on page splits"
            )
        return json.loads(splits.pop())

    def _dst_page_stripes(self, room) -> dict:
        stripes = {
            json.dumps(meta.get("page_stripes", {}), sort_keys=True)
            for meta in self.replies[room].values()
        }
        if len(stripes) != 1:
            raise ValueError(
                "Raiden pipeline consumers of one request disagree on page stripes"
            )
        return json.loads(stripes.pop())

    @staticmethod
    def _owned_page_count(pages: list[int], stripe: tuple[int, int] | None) -> int:
        """Number of pages in ``pages`` owned by this worker under ``stripe``."""
        if not pages:
            return 0
        if stripe is None:
            return len(pages)
        rank, workers = stripe
        return len(range(rank, len(pages), workers))

    def take_transferred_page_counts(self, room: int) -> tuple[int, int]:
        """Pop and return ``(full_pages, side_pages)`` actually registered for
        native transfer of ``room`` on this producer.

        Returns ``(0, 0)`` if the room closed or aborted without registering
        any pages (for example before ``PIPELINE_REQ`` arrived or when the
        decode prefix skipped every full page and no side pages moved).
        """
        with self.lock:
            counts_map = self.__dict__.get("_transferred_page_counts")
            if not counts_map:
                return (0, 0)
            counts = counts_map.pop(room, None)
            if counts is None:
                return (0, 0)
            return (int(counts[0]), int(counts[1]))

    def _register_blocks(
        self,
        room,
        *,
        req_id: str,
        uuid: int,
        full: list[int],
        side: list[int],
        with_side: bool,
        start: int = 0,
    ) -> bool:
        """Register one transfer's pages, sliced for the consumer's attention
        TP, and with ``with_side`` its twin over the second engine's blocks
        ``side``; a registration that cannot be made fails the room."""
        try:
            self._prefix_pages(room)  # refuses a prefix this mode cannot move
            dst_attn_tp = self._dst_attn_tp(room)
            has_pages = bool(full)
            ring = []
            to_ring = with_side and self._dst_ring(room)
            registered_full = 0
            registered_side = 0
            owns_primary = False
            if self.engine is not None:
                spans = part_spans(
                    self.pools,
                    self.tensors,
                    full,
                    side,
                    dst_attn_tp,
                    self._total_kv_heads(),
                    draft_total_kv_heads=self.draft_kv_heads,
                    draft_swa_total_kv_heads=self.draft_swa_kv_heads,
                    with_swa=with_side,
                    stripe=self.stripe,
                    page_shards=self._dst_page_shards(room),
                    page_stripes=self._dst_page_stripes(room),
                    start=start,
                    src_shard=self.head_shard,
                )
                owns_primary = self._owns_pages(full, room)
                if not owns_primary:
                    # A share without a page registers nothing: the controller
                    # then plans no transfer from this worker.
                    full, spans = [], []
                if to_ring:
                    # The last page lands in another engine of the decode.
                    ring = [entry for entry in spans if is_last_page_pool(entry.tag)]
                    spans = [
                        entry for entry in spans if not is_last_page_pool(entry.tag)
                    ]
                with trace_transfer_span(
                    self.manager,
                    "KV_Cache_Prefill_Register_Blocks",
                    room=room,
                    req_id=req_id,
                    uuid=uuid,
                    num_blocks=len(full),
                    emit_room_if_derived=True,
                ):
                    self.client.register_request_blocks(
                        req_id=req_id,
                        uuid=uuid,
                        unit=self.unit,
                        block_ids=full,
                        pool_spans=spans,
                    )
                registered_full = self._owned_page_count(full, self.stripe)
            if with_side:
                pool_side_engine.register_twin(
                    self, req_id=req_id, uuid=uuid, blocks=side, dst_attn_tp=dst_attn_tp
                )
                if side:
                    if self.side is not None:
                        registered_side = len(side)
                    elif (
                        owns_primary
                        and self.engine is not None
                        and any(is_swa_pool(pool["tag"]) for pool in self.pools)
                    ):
                        registered_side = self._owned_page_count(side, self.stripe)
            if self.engine is not None:
                pool_ring_engine.register(
                    self,
                    req_id=req_id,
                    uuid=uuid,
                    spans=ring,
                    # Every worker on the full-attention engine registers the
                    # ring half (empty if it holds no raw rows) so the decode
                    # names all of them with contiguous transfer_rank 0..K-1.
                    empty=to_ring and has_pages,
                )
        except Exception as error:
            self._fail_room(
                room, f"Raiden pipeline registration of {req_id} failed: {error}"
            )
            return False
        counts_map = self.__dict__.setdefault("_transferred_page_counts", {})
        counts = counts_map.setdefault(room, [0, 0])
        counts[0] += registered_full
        counts[1] += registered_side
        return True

    @property
    def moves_state(self) -> bool:
        """Whether the second engine carries linear-attention state, so a
        request's blocks there are its state rows."""
        return self.side is not None and self.side.family is pool_side_engine.STATE

    def _total_kv_heads(self) -> int:
        """KV heads of the model, for slicing per-head KV by attention-TP
        rank; a pool without a kv-head axis leaves it unset."""
        return int(getattr(self.manager.kv_args, "total_kv_head_num", 0) or 0)

    @property
    def _stage_sends_pages(self) -> bool:
        """Whether this worker sends its pipeline stage's pages: the stage's
        attention-TP rank 0, of ranks that all hold them."""
        return self.stage_tp == 1 or self.manager.attn_tp_rank == 0

    def _owns_pages(self, full: list[int], room) -> bool:
        """Whether this worker moves any of a transfer's pages ``full``: a
        stage without full-attention pools owns none, a tensor-parallel
        producer's rank owns none of a transfer shorter than its rank, and of a
        pipeline stage's ranks the first owns them all. A rank holding its
        heads' share moves its heads of every page unless the room's consumer
        is dealt none of them (head_runs)."""
        if not self.pools or not self._stage_sends_pages:
            return False
        if self.head_shard is not None:
            return bool(full) and self._sends_heads(room)
        return self.stripe is None or len(full) > self.stripe[0]

    def _sends_heads(self, room) -> bool:
        """Whether some consumer rank of ``room`` is dealt a head of this
        rank, in any of its pools' head counts."""
        if not self.replies.get(room):
            return False
        rank, tp = self.head_shard
        dst_attn_tp = self._dst_attn_tp(room)
        return any(
            head_runs(
                src_tp=tp, src_rank=rank, dst_tp=dst_attn_tp, total_kv_heads=heads
            )
            for heads in self._pool_head_counts()
        )

    def _pool_head_counts(self) -> set[int]:
        """The kv-head counts that shard this worker's per-head pools."""
        return {
            pool_kv_heads(
                pool,
                tensor,
                self._total_kv_heads(),
                draft_total_kv_heads=self.draft_kv_heads,
                draft_swa_total_kv_heads=self.draft_swa_kv_heads,
                src_tp=self.head_shard[1],
            )
            for pool, tensor in zip(self.pools, self.tensors)
        }

    def _worker_fields(self) -> dict:
        """This worker among its engine's: its transfer rank and their count
        (a pipeline stage's rank is its pipeline rank; a stage of ``stage_tp``
        attention-TP ranks holds that many consecutive ranks, and says so)."""
        fields = dict(
            rank=self.rank, workers=self.workers, pp_size=self.manager.pp_size
        )
        if self.stage_tp > 1:
            fields["stage_tp"] = self.stage_tp
        return fields

    @staticmethod
    def _source_workers(meta: dict) -> int:
        """Workers of the engine that sent READY metadata ``meta``."""
        return int(meta.get("workers", meta["pp_size"]))

    def _source_metadata(self, **fields) -> bytes:
        extra = {} if self.engine is not None else {"full_engine": False}
        return json.dumps(
            dict(
                controller=self.controller,
                unit=self.unit_fields,
                **self._worker_fields(),
                pool_tags=self._pool_tags(),
                **extra,
                **fields,
            )
        ).encode()

    def _pool_tags(self) -> list[str]:
        """Every layer tag of this worker, on any of its engines."""
        tags = [pool["tag"] for pool in self.pools]
        tags += self.side.tags if self.side is not None else []
        return tags + (self.ring.tags if self.ring is not None else [])

    def _announce(self, room, item: dict, payload: bytes, aux: bytes, key: str) -> None:
        """Send a PIPELINE_READY frame to every consumer not yet told."""
        for endpoint in self.replies[room]:
            if endpoint in item[key]:
                continue
            self._send(
                endpoint, [MessageTag.PIPELINE_READY, str(room).encode(), payload, aux]
            )
            item[key].add(endpoint)

    def _reply_part(self, room, part) -> None:
        if not self.replies.get(room) or room in self.failed:
            return
        if not part["registered"]:
            if not self._register_blocks(
                room,
                req_id=part_req_id(room, part["index"]),
                uuid=part_uuid(room, part["index"]),
                full=part["full"],
                side=[],
                with_side=False,
                start=part["start"],
            ):
                return
            part["registered"] = True
            if not self._owns_pages(part["full"], room):
                # No engine reports a part this worker has no page of, and its
                # empty registration is left to the controller (_poll_producer).
                part["done"] = True
        payload = self._source_metadata(
            part=part["index"], start=part["start"], full=len(part["full"])
        )
        self._announce(room, part, payload, b"", "replied")

    # ----- producer: stage groups ------------------------------------------

    def make_fence(self, output: Any) -> concurrent.futures.Future:
        """A completion fence for the forward that produced ``output``.

        One element of the output is copied to the host on a worker thread; the
        copy can only finish once the producing execution, which also wrote
        this stage's KV, has completed. torch_tpu's materialization query is
        true as soon as the output buffer exists, so it cannot fence the writes.
        """
        probe = output.reshape(-1)[:1]
        return self.fence_executor.submit(probe.cpu)

    def stage_ready(
        self, room: int, full: list[int], side: list[int], fence: Any
    ) -> None:
        """This stage launched the room's final chunk: full/side are its page
        ids here and fence the make_fence() future of that forward."""
        if not self.stage_parts:
            return
        self._validate_room(room)
        mgr = self.manager
        with self.lock:
            if mgr.is_aborted(room) or room in self.stage or room in self.failed:
                return
            self.stage[room] = self._new_stage_entry(full, side, fence)
            self._advance_stage(room)

    def advance_stages(self) -> None:
        """Register every stage part whose fence has completed. The scheduler
        calls this on each launch: a request reaches the transfer queue's poll
        only after its result point, which is too late."""
        if not self.stage_parts:
            return
        with self.lock:
            for room, entry in list(self.stage.items()):
                if not entry["ready"] and room not in self.failed:
                    self._advance_stage(room)

    def _new_stage_entry(self, full, side, fence) -> dict:
        return dict(
            full=[int(b) for b in full],
            side=[int(b) for b in side],
            fence=fence,
            ready=False,
            registered=False,
            replied=set(),
            aux=None,
            aux_replied=set(),
            done=False,
            expires=time.monotonic() + self.manager._timeout_s,
        )

    def _advance_stage(self, room) -> None:
        entry = self.stage[room]
        if not entry["ready"]:
            fence = entry["fence"]
            # A probe that failed never fences: the part waits for finalize.
            if fence is not None and (not fence.done() or fence.exception()):
                return
            entry["fence"] = None
            entry["ready"] = True
            state = self.early.get(room)
            start = state["offered"] if state else 0
            if entry["full"] and start >= len(entry["full"]):
                # The closing transfer keeps one full-attention page.
                start = len(entry["full"]) - 1
            entry["start"] = start
            entry["parts"] = len(state["parts"]) if state else 0
            if state:
                # Pages still gathering for an early part move with this one.
                state["pending"] = None
        self._reply_stage(room)

    def _reply_stage(self, room) -> None:
        entry = self.stage[room]
        if not entry["ready"] or not self.replies.get(room) or room in self.failed:
            return
        mgr = self.manager
        group = stage_group(mgr.pp_rank, self.stage_group_size)
        if not entry["registered"]:
            full = entry["full"][entry["start"] :]
            req_id = stage_req_id(room, group)
            if not self._register_blocks(
                room,
                req_id=req_id,
                uuid=stage_uuid(room, group),
                full=full,
                side=entry["side"],
                with_side=True,
                start=entry["start"],
            ):
                return
            entry["registered"] = True
            owns_pages = self._owns_pages(full, room)
            # Pipeline poll() settles at room granularity under uuid=room.
            record_trace_meta(
                mgr,
                str(room),
                room,
                len(entry["full"]) if owns_pages else 0,
            )
            if not owns_pages:
                if not pool_side_engine.settle_half(self, req_id):
                    entry["done"] = True
        payload = self._source_metadata(
            stage=True,
            group=group,
            group_ranks=group_ranks(group, self.stage_group_size, mgr.pp_size),
            start=entry["start"],
            full=len(entry["full"]) - entry["start"],
            parts=entry["parts"],
            **{pool_side_engine.count_key(self): len(entry["side"])},
            **pool_side_engine.source_fields(self),
        )
        self._announce(room, entry, payload, b"", "replied")
        if entry["aux"] is not None:
            aux_meta = json.dumps(dict(**self._worker_fields(), aux_only=True)).encode()
            self._announce(room, entry, aux_meta, entry["aux"], "aux_replied")

    def _early_settled(self, room) -> bool:
        state = self.early.get(room)
        return state is None or all(part["done"] for part in state["parts"])

    def _expire_parts(self) -> None:
        """Cancel unclaimed early and stage parts of aborted, failed or expired rooms."""
        mgr = self.manager
        now = time.monotonic()
        group = stage_group(mgr.pp_rank, self.stage_group_size)
        for room, entry in self.stage.items():
            if not entry["done"] and self._cancel_unclaimed(
                room,
                entry,
                expired=now >= entry["expires"],
                req_id=stage_req_id(room, group),
                uuid=stage_uuid(room, group),
            ):
                entry["fence"] = None
        for room, state in self.early.items():
            for part in state["parts"]:
                if not part["done"]:
                    self._cancel_unclaimed(
                        room,
                        part,
                        expired=now >= part["expires"],
                        req_id=part_req_id(room, part["index"]),
                        uuid=part_uuid(room, part["index"]),
                    )

    def _cancel_unclaimed(
        self, room, item: dict, *, expired: bool, req_id, uuid
    ) -> bool:
        """Settle a producer part of a dead room unless the decode claimed it,
        in which case the native transfer settles it."""
        aborted = room in self.manager._aborted
        if not (aborted or expired or room in self.failed):
            return False
        if not pool_side_engine.cancel_unclaimed(
            self, req_id, uuid, registered=item["registered"]
        ):
            return False
        item["done"] = True
        if aborted or expired:
            self.failed.add(room)
        return True

    # ----- producer: closing transfer --------------------------------------

    def _closing_entry(
        self,
        room,
        full: list[int],
        side: list[int],
        aux: bytes,
        *,
        skip: int = 0,
        all_full: list[int] | None = None,
    ):
        """The room's closing transfer: the pages its early parts left, the
        second engine's blocks (``side``) and the first-token metadata. Hold
        the manager's state lock."""
        state = self.early.get(room)
        start = state["offered"] if state else 0
        if full and start >= len(full):
            # Keep the full-attention page the decode's completion
            # is keyed on in the closing transfer.
            start = len(full) - 1
        # The pages register with the consumer's head geometry, so
        # registration waits for the first consumer request.
        return dict(
            full=full[start:],
            start=start,
            skip=skip,
            all_full=all_full,
            parts=len(state["parts"]) if state else 0,
            side=side,
            aux=aux,
            expires=time.monotonic() + self.manager._timeout_s,
            registered=False,
            replied=set(),
        )

    def close_early(
        self, room: int, full: list[int], side: list[int], aux: bytes = b""
    ) -> None:
        """SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE: register and announce this
        stage's share of the closing transfer before its result point. Its
        pages may still be written: the transfer runtime reads registered pages
        only when the decode coordinates the transfer, which it does once every
        stage has announced."""
        self._validate_room(room)
        mgr = self.manager
        mismatch = None
        with self.lock:
            with mgr._state_lock:
                if room in mgr._aborted or room in self.sent or room in self.failed:
                    return
                try:
                    self._close(room, full, side, aux)
                except ValueError as error:
                    mismatch = str(error)
                    self._abort_room(room, mismatch)
            if mismatch is not None:
                for endpoint in self.replies.get(room, {}):
                    mgr._reply_room_failed(
                        room=room, endpoint=endpoint, reason=mismatch
                    )
                return
            for part in self.early.get(room, {}).get("parts", []):
                self._reply_part(room, part)
            self._reply(room)

    def _check_early_close_entry_locked(
        self, item: dict, full: list[int], side: list[int]
    ) -> str | None:
        """Validate an early-closed room's pages against the result point's
        ``(full, side)`` lists (after decode radix ``skip`` and early/capped
        parts ``start``). Returns an error string on mismatch, else ``None``.
        Hold both ``self.lock`` and ``self.manager._state_lock``."""
        skip = item.get("skip", 0)
        expected_tail = full[skip + item["start"] :]
        all_full = item.get("all_full")
        part_mismatch = (
            all_full is not None
            and item["start"] > 0
            and all_full[skip : skip + item["start"]]
            != full[skip : skip + item["start"]]
        )
        if item["full"] != expected_tail or part_mismatch or item["side"] != side:
            return (
                f"the pages registered before the result point "
                f"({len(item['full'])} full, {len(item['side'])} window) "
                f"differ from the result point's "
                f"({len(expected_tail)}, {len(side)})"
            )
        return None

    def verify_early_close_ready(
        self, room: int, final_full: list[int], side: list[int]
    ) -> bool:
        """Return True only when ``room`` closed early with complete metadata,
        settled without failure, has no duplicate full pages across prior
        chunks and ``final_full``, and matches the exact ``(full, side)``
        validation ``finalize_send()`` will run at the result point."""
        mgr = self.manager
        with self.lock:
            with mgr._state_lock:
                if (
                    self.stage_parts
                    or room in mgr._aborted
                    or room in self.failed
                    or room not in self.sent
                    or room not in self.done_send
                ):
                    return False
                item = self.sent[room]
                if not item.get("registered", False):
                    return False
                if mgr.pp_rank == mgr.pp_size - 1 and not item["aux"]:
                    return False
                accumulated = list(mgr._prefill.send_blocks.get(room, []))
                seen = set(accumulated)
                for block in final_full:
                    if block in seen:
                        return False
                    seen.add(block)
                full = accumulated + list(final_full)
                return self._check_early_close_entry_locked(item, full, side) is None

    def finalize_send(self, room: int, aux_index: int | None) -> bool:
        self._validate_room(room)
        mgr = self.manager
        late_aux = False
        mismatch = None
        with self.lock:
            with mgr._state_lock:
                if room in mgr._aborted:
                    return False
                full = list(mgr._prefill.send_blocks.get(room, []))
                side = pool_side_engine.sent_blocks(self, room)
                aux = (
                    b""
                    if aux_index is None
                    else read_aux_blob(
                        mgr.kv_args.aux_data_ptrs, mgr.kv_args.aux_item_lens, aux_index
                    )
                )
                if self.stage_parts:
                    entry = self.stage.get(room)
                    if entry is None:
                        entry = self.stage[room] = self._new_stage_entry(
                            full, side, None
                        )
                    # The forward has certainly completed at the result point.
                    entry["fence"] = None
                    entry["aux"] = aux
                elif room in self.sent:
                    # Closed early: check its pages (after any decode radix
                    # prefix ``skip`` and early/capped parts ``start``), and
                    # give a last-stage share sent without first-token metadata
                    # the result point's.
                    item = self.sent[room]
                    mismatch = self._check_early_close_entry_locked(item, full, side)
                    if mismatch is not None:
                        self._abort_room(room, mismatch)
                    elif not item["aux"] and aux and mgr.pp_rank == mgr.pp_size - 1:
                        item["aux"] = aux
                        late_aux = True
                else:
                    try:
                        self._close(room, full, side, aux)
                    except ValueError as error:
                        mismatch = str(error)
                        self._abort_room(room, mismatch)
                mgr.update_status(room, KVPoll.Transferring)
            if mismatch is not None:
                for endpoint in self.replies.get(room, {}):
                    mgr._reply_room_failed(
                        room=room, endpoint=endpoint, reason=mismatch
                    )
                return False
            # Registration calls the controller, so it runs outside the
            # manager's state lock.
            if self.stage_parts:
                self._advance_stage(room)
            else:
                if late_aux:
                    self._announce_aux(room)
                # Parts cut from a long closing transfer (_cap_closing) go first.
                for part in self.early.get(room, {}).get("parts", []):
                    self._reply_part(room, part)
                self._reply(room)
            return room not in self.failed

    def _abort_room(self, room, reason: str) -> None:
        """Fail a room as an abort does: the producer poll cancels its closing
        transfer if unclaimed, and a claimed one keeps the room's pages until
        it settles. Hold the manager's state lock."""
        mgr = self.manager
        logger.error("Raiden pipeline rank%d room %s: %s", self.rank, room, reason)
        mgr._mark_aborted_locked(room)
        mgr._fail_room_locked(room, reason, preserve_reason=True)
        mgr.update_status(room, KVPoll.Failed)

    def _announce_aux(self, room) -> None:
        """Send the first-token metadata alone to every decode already told of
        the room's closing share; later ones get it with the share."""
        item = self.sent[room]
        mgr = self.manager
        meta = json.dumps(dict(**self._worker_fields(), aux_only=True))
        for endpoint in item["replied"]:
            self._send(
                endpoint,
                [
                    MessageTag.PIPELINE_READY,
                    str(room).encode(),
                    meta.encode(),
                    item["aux"],
                ],
            )

    def _fail_room(self, room, reason: str) -> None:
        """Fail one room and record why; its sender or receiver concludes it on
        the next poll."""
        with self.manager._state_lock:
            self._fail_room_held(room, reason)

    def _fail_room_held(self, room, reason: str) -> None:
        """_fail_room for a caller already holding the manager's state lock."""
        logger.error("Raiden pipeline rank%d room %s: %s", self.rank, room, reason)
        self.failed.add(room)
        self.manager._fail_room_locked(room, reason, preserve_reason=True)

    def _reply(self, room):
        item = self.sent.get(room)
        if item is None or not self.replies.get(room) or room in self.failed:
            return
        if not item["registered"]:
            if not self._register_blocks(
                room,
                req_id=str(room),
                uuid=room,
                full=item["full"],
                side=item["side"],
                with_side=True,
                start=item["start"],
            ):
                self.retired.add(room)
                return
            item["registered"] = True
            owns_pages = self._owns_pages(item["full"], room)
            record_trace_meta(
                self.manager,
                str(room),
                room,
                (int(item.get("start", 0)) + len(item["full"])) if owns_pages else 0,
            )
            if not owns_pages:
                # No engine reports a transfer this worker has no page of.
                if not pool_side_engine.settle_half(self, str(room)):
                    self.done_send.add(room)
        payload = self._source_metadata(
            full=len(item["full"]),
            start=item["start"],
            parts=item["parts"],
            **{pool_side_engine.count_key(self): len(item["side"])},
            **pool_side_engine.source_fields(self),
        )
        self._announce(room, item, payload, item["aux"], "replied")

    # ----- consumer --------------------------------------------------------

    def register_decode(
        self, room, full, side, aux_index, infos, *, ring_page=None, prefix_len=0
    ):
        """``full`` are the pages after the ``prefix_len`` tokens this decode
        already holds (its radix cache), which the prefill then leaves out."""
        self._validate_room(room)
        mgr = self.manager
        if ring_page is None and self.ring is not None:
            raise ValueError(f"Raiden pipeline room {room} names no raw ring page")
        endpoints = tuple(
            NetworkAddress(info["rank_ip"], int(info["rank_port"])).to_tcp()
            for info in infos
        )
        # A pipeline stage hears its own stage. A DP or TP decode hears every
        # worker of the producer, its stages or its attention-TP ranks or
        # every attention-TP rank of every stage
        # (RaidenKVManager._resolve_rank_mapping), and the bootstrap names
        # each of them once.
        if mgr.pp_size > 1:
            ranks = {int(info["pp_rank"]) for info in infos}
        else:
            ranks = set(range(len(infos)))
        if len(ranks) != len(infos) or len(set(endpoints)) != len(infos):
            raise ValueError("Raiden pipeline sources must be distinct workers")
        page_tokens = max(
            1, int(getattr(getattr(mgr, "kv_args", None), "page_size", 1) or 1)
        )
        p0_held_pages = max(1, (int(prefix_len) // page_tokens) + len(full))
        with self.lock:
            self.receives[room] = Receive(
                full=list(full),
                side=list(side),
                aux_index=aux_index,
                ranks=ranks,
                sources={},
                deadline=time.monotonic() + mgr._timeout_s,
                endpoints=endpoints,
                ring_page=ring_page,
                p0_held_pages=p0_held_pages,
            )
        if prefix_len and mgr.attn_tp_rank == 0:
            logger.info(
                "Raiden pipeline room %s: this decode holds %d tokens, receives %d pages",
                room,
                prefix_len,
                len(full),
            )
        record_trace_meta(mgr, str(room), room, len(full))
        endpoint = NetworkAddress(mgr.local_ip, mgr.rank_port).to_tcp()
        page_stripes = self._page_stripes()
        offload_channel = getattr(mgr, "dram_offload_channel", None)
        offload_enabled = offload_channel is not None
        base_consumer = dict(
            attn_tp_size=mgr.attn_tp_size,
            attn_tp_rank=mgr.attn_tp_rank,
            page_shards=self._page_shards(),
            **(dict(page_stripes=page_stripes) if page_stripes else {}),
            prefix_len=int(prefix_len),
            pool_count=len(self.pools),
            **pool_ring_engine.consumer_fields(self),
        )
        if offload_enabled:
            base_consumer["kv_offload"] = True
            base_consumer["offload_peer_pp_size"] = (
                raiden_offload.decode_dram_offload_peer_pp_size()
            )
        paired_idx = (
            _pipeline_offload_paired_info_index(
                infos,
                decode_attn_tp_rank=mgr.attn_tp_rank,
                decode_attn_tp_size=mgr.attn_tp_size,
            )
            if offload_enabled
            else None
        )
        default_consumer = json.dumps(base_consumer).encode()
        for idx, info in enumerate(infos):
            peer = NetworkAddress(info["rank_ip"], int(info["rank_port"])).to_tcp()
            consumer_bytes = default_consumer
            if paired_idx is not None and idx == paired_idx:
                with mgr._state_lock:
                    prefix_blocks, prefix_swa_blocks = (
                        offload_channel.offered_blocks_for_pipeline_locked(room, peer)
                    )
                paired_extra: dict[str, Any] = {}
                geom_fn = getattr(offload_channel, "host_pool_geometry", None)
                if callable(geom_fn):
                    geom = geom_fn()
                    if geom:
                        paired_extra["offload_host_geometry"] = [list(g) for g in geom]
                if prefix_blocks or prefix_swa_blocks:
                    paired_extra["prefix_blocks"] = prefix_blocks
                    paired_extra["prefix_swa_blocks"] = prefix_swa_blocks
                if paired_extra:
                    consumer_bytes = json.dumps(base_consumer | paired_extra).encode()
            self._send(
                peer,
                [
                    MessageTag.PIPELINE_REQ,
                    str(room).encode(),
                    endpoint.encode(),
                    consumer_bytes,
                ],
            )

    def on_message(self, msg) -> bool:
        """Process one pipeline control frame.

        Returns True on Decode when a ``PIPELINE_READY`` frame completes the
        required source set for a closing transfer, early part, or stage group
        so the listener thread can trigger ``maybe_start_pull(room)``
        immediately without waiting for the next scheduler poll tick.
        """
        mgr = self.manager
        room = int(msg[1])
        if msg[0] in (MessageTag.PIPELINE_RELEASE, MessageTag.PIPELINE_REQ):
            # Producer frames call the controller, so they run outside the
            # manager's state lock.
            error = None
            with self.lock:
                with mgr._state_lock:
                    failed_reason = mgr._tombstone_reason_locked(room)
                if failed_reason is None:
                    try:
                        self._on_producer_message(room, msg)
                    except ValueError as exc:
                        error = exc
            if error is not None:
                if msg[0] == MessageTag.PIPELINE_REQ and len(msg) >= 3:
                    mgr._reply_room_failed(
                        room=room,
                        endpoint=msg[2].decode(),
                        reason=f"Raiden pipeline transfer: {error}",
                    )
                raise error
            if failed_reason is not None and msg[0] == MessageTag.PIPELINE_REQ:
                mgr._require_frames(msg, MessageTag.PIPELINE_REQ, 4)
                mgr._reply_room_failed(
                    room=room, endpoint=msg[2].decode(), reason=failed_reason
                )
            return False
        with self.lock, mgr._state_lock:
            if room in mgr._aborted:
                return False
            mgr._require_frames(msg, MessageTag.PIPELINE_READY, 4)
            request = self.receives.get(room)
            if request is None:
                return False
            meta = json.loads(msg[2])
            rank = int(meta["rank"])
            if rank not in request.ranks:
                raise ValueError(f"Unexpected pipeline source rank {rank}")
            pp_size = int(meta["pp_size"])
            workers = self._source_workers(meta)
            expected = set(range(workers)) if mgr.pp_size == 1 else {mgr.pp_rank}
            if request.ranks != expected or mgr.pp_size not in (1, pp_size):
                raise ValueError(
                    "Raiden decode must use DP or the same pipeline stage count"
                )
            if meta.get("aux_only"):
                # A stage-groups room's first-token metadata, from the last stage.
                self._write_aux(request, msg[3])
                request.aux_ranks.add(rank)
                return False
            if mgr.pp_size > 1 and set(meta["pool_tags"]) != set(self._pool_tags()):
                raise ValueError(
                    "Matching pipelines must own the same layers per stage, "
                    "in the same KV layout (SGLANG_TPU_USE_BLOCK_MAJOR_KV)"
                )
            if meta.get("part") is None:
                pool_side_engine.check_agreement(self, meta)
            if meta.get("stage"):
                request.stage[rank] = meta
                group_ranks_list = meta.get("group_ranks")
                ready = bool(
                    group_ranks_list
                    and all(int(r) in request.stage for r in group_ranks_list)
                )
            elif meta.get("part") is not None:
                part = request.parts.setdefault(
                    int(meta["part"]), _new_transfer_state()
                )
                part["sources"][rank] = meta
                ready = set(part["sources"]) == request.ranks
            else:
                request.sources[rank] = meta
                # A DP/TP decode hears every worker; of a pipeline's, only the
                # last one holds the sampled token and the draft hidden states.
                if mgr.pp_size > 1 or rank == workers - 1:
                    self._write_aux(request, msg[3])
                ready = set(request.sources) == request.ranks
            if ready and request.first_ready_at == 0.0:
                request.first_ready_at = time.monotonic()
            return ready

    def _write_aux(self, request, blob: bytes) -> None:
        mgr = self.manager
        if request.aux_index is not None and blob:
            write_aux_blob(
                mgr.kv_args.aux_data_ptrs,
                mgr.kv_args.aux_item_lens,
                request.aux_index,
                blob,
            )

    def _on_producer_message(self, room, msg):
        mgr = self.manager
        if msg[0] == MessageTag.PIPELINE_RELEASE:
            mgr._require_frames(msg, MessageTag.PIPELINE_RELEASE, 3)
            if not self.producer:
                raise ValueError("A pipeline release must target a prefill worker")
            decode_pp_size = int(msg[2])
            if decode_pp_size not in (1, mgr.pp_size):
                raise ValueError("Pipeline release has an incompatible stage count")
            self.release_requests[room] = dict(pp_size=decode_pp_size, next_attempt=0.0)
            self._try_release(room)
            return
        mgr._require_frames(msg, MessageTag.PIPELINE_REQ, 4)
        if not self.producer:
            raise ValueError("A pipeline request must target a prefill worker")
        endpoint = msg[2].decode()
        consumer = json.loads(msg[3])
        offload_channel = getattr(mgr, "dram_offload_channel", None)
        is_paired = (
            offload_channel is not None
            and consumer.get("attn_tp_rank") is not None
            and int(consumer["attn_tp_rank"]) == self.rank
        )
        prefill_geom = None
        if is_paired and "offload_host_geometry" in consumer:
            geom_fn = getattr(offload_channel, "host_pool_geometry", None)
            if callable(geom_fn):
                g = geom_fn()
                if g:
                    prefill_geom = g
        refusal = raiden_offload.pipeline_offload_refusal(
            decode_enabled=bool(consumer.get("kv_offload", False)),
            decode_attn_tp=int(consumer.get("attn_tp_size", 0)),
            prefill_workers=self.workers,
            decode_peer_pp_size=int(consumer.get("offload_peer_pp_size", 1)),
            prefill_pp_size=mgr.pp_size,
            decode_host_geometry=consumer.get("offload_host_geometry")
            if is_paired
            else None,
            prefill_host_geometry=prefill_geom,
        )
        if refusal is not None:
            raise ValueError(refusal)
        with mgr._state_lock:
            cleared = getattr(mgr, "_cleared_rooms", None)
            if room in mgr._aborted or (cleared is not None and room in cleared):
                return
            if is_paired:
                decode_ip, decode_port = _parse_tcp_endpoint(endpoint)
                prefix_blocks = [int(x) for x in consumer.get("prefix_blocks", ())]
                prefix_swa_blocks = [
                    int(x) for x in consumer.get("prefix_swa_blocks", ())
                ]
                mgr._prefill.decode_addr[room] = (decode_ip, decode_port)
                offload_channel.accept_prefix_offer_locked(
                    room, prefix_blocks, prefix_swa_blocks
                )
        is_first = not self.replies.get(room)
        self.replies.setdefault(room, {})[endpoint] = consumer
        skip = self._prefix_pages(room)
        if is_first:
            with mgr._state_lock:
                item = self.sent.get(room)
                needs_cap = (
                    item is not None
                    and self.stripe is None
                    and 0 < self._transfer_page_cap(room) < len(item["full"])
                )
                if skip or needs_cap:
                    self._close_again(room)
        for part in self.early.get(room, {}).get("parts", []):
            self._reply_part(room, part)
        if room in self.stage:
            self._reply_stage(room)
        self._reply(room)

    def _room_already_failed_locked(self, room: int) -> bool:
        """Whether ``room`` is aborted, natively failed, or already marked
        ``KVPoll.Failed`` (for example by peer heartbeat before
        ``receiver.poll()`` ran ``_conclude_failed()``).

        Hold ``self.lock`` and ``self.manager._state_lock`` (strict lock order:
        ``pipeline.lock -> _state_lock -> _status_lock``).
        """
        mgr = self.manager
        if room in mgr._aborted or room in self.failed:
            return True
        is_failed_locked = getattr(mgr, "_is_failed_locked", None)
        if callable(is_failed_locked):
            if is_failed_locked(room):
                return True
        elif str(room) in getattr(mgr, "_failed", ()):
            return True
        check_status = getattr(mgr, "check_status", None)
        if callable(check_status) and check_status(room) == KVPoll.Failed:
            return True
        return False

    def start_pump(self) -> None:
        """Start the dedicated single-writer Decode rank-0 pull pump thread."""
        if self._pump_thread is not None and self._pump_thread.is_alive():
            return
        self._pump_stop = threading.Event()
        self._pump_wake = threading.Event()
        self._pump_thread = threading.Thread(
            target=self._pump_loop,
            name="raiden-pipeline-pull-pump",
            daemon=True,
        )
        self._pump_thread.start()

    def stop_pump(self) -> None:
        """Stop the Decode rank-0 pull pump thread if running."""
        stop = self._pump_stop
        wake = self._pump_wake
        thread = self._pump_thread
        if stop is not None:
            stop.set()
        if wake is not None:
            wake.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._pump_thread = None

    def _wake_pump(self) -> None:
        """Wake the pull pump thread without acquiring any lock."""
        wake = self._pump_wake
        if wake is not None:
            wake.set()

    def _on_pull_future_done(self, _future) -> None:
        """Lock-free completion callback for pull coordination futures."""
        self._wake_pump()

    def _pump_active_rank0(self) -> bool:
        return (
            self._pump_thread is not None
            and not self.producer
            and self.manager.attn_tp_rank == 0
        )

    def _pump_fallback_timeout_s(self) -> float:
        """Active fallback poll timeout (seconds) when a pull is in flight.

        Floors small positive ``SGLANG_RAIDEN_PIPELINE_PULL_PUMP_MS`` values at
        ``_PUMP_ACTIVE_FALLBACK_MIN_S`` (25 ms = 40 Hz) so an opt-in pump never
        burns Chip-0 CPU polling native completion at 500 Hz while event wakeups
        (``_on_pull_future_done``, ``PIPELINE_READY``, slot release) remain
        immediate.
        """
        return max(_PUMP_ACTIVE_FALLBACK_MIN_S, self.pull_pump_interval_s)

    def _pump_loop(self) -> None:
        """Single-writer Decode rank-0 pull loop.

        Drains native engine completions via ``_try_drain_engine`` (preserving
        the exact ``_drain_lock -> pipeline.lock -> _state_lock -> _status_lock``
        lock order) and dispatches the next highest-priority pull as soon as a
        staging slot opens, without waiting for the scheduler's multi-step poll
        interval. Sleeps indefinitely on ``_pump_wake`` when idle (0% CPU).
        """
        mgr = self.manager
        stop = self._pump_stop
        wake = self._pump_wake
        mgr_stop = getattr(mgr, "_stop_listener", None)
        interval = self._pump_fallback_timeout_s()
        while stop is not None and not stop.is_set():
            if mgr_stop is not None and mgr_stop.is_set():
                break
            # Clear before draining/dispatching so any concurrent wake.set()
            # published after a state mutation is never lost before wait().
            if wake is not None:
                wake.clear()
            try:
                drain = getattr(mgr, "_try_drain_engine", None)
                if callable(drain):
                    drain()
                else:
                    self.poll()
                has_active = self._dispatch_ready_pulls(catch_value_errors=True)
            except Exception:
                logger.exception("Raiden pipeline pull pump iteration failed")
                has_active = True
            if stop.is_set() or (mgr_stop is not None and mgr_stop.is_set()):
                break
            if wake is not None:
                wake.wait(timeout=interval if has_active else None)

    def _room_started_locked(self, room: int) -> bool:
        """Whether ``room`` has admitted its closing transfer (or all stage
        groups), matching ``_maybe_start_pull_room_locked``'s return contract.
        Hold ``self.lock`` and ``self.manager._state_lock``."""
        if room in self.done_recv:
            return True
        request = self.receives.get(room)
        if request is None:
            return False
        if request.stage:
            if set(request.stage) != request.ranks:
                return False
            groups = {int(meta["group"]) for meta in request.stage.values()}
            return bool(groups) and all(
                (state := request.groups.get(group)) is not None
                and (state["accepted"] or state["future"] is not None or state["done"])
                for group in groups
            )
        return bool(request.accepted or request.future is not None)

    def _has_active_or_pending_pulls_locked(self) -> bool:
        """Whether any pull is in flight or ready/retrying on Decode rank 0.
        Hold ``self.lock`` and ``self.manager._state_lock``."""
        if len(self.admission) > 0:
            return True
        for room, request in self.receives.items():
            if room in self.done_recv or room in self.cleared:
                continue
            if self._room_already_failed_locked(room):
                continue
            if request.future is not None:
                return True
            if any(
                state["future"] is not None
                for state in (
                    *request.parts.values(),
                    *request.groups.values(),
                    *request.twins.values(),
                    *request.rings.values(),
                )
            ):
                return True
            if any(
                not (state["accepted"] or state["future"] is not None or state["done"])
                and set(state["sources"]) == request.ranks
                for state in request.parts.values()
            ):
                return True
            if (
                not request.stage
                and not request.accepted
                and set(request.sources) == request.ranks
            ):
                return True
            if request.stage:
                by_group: dict[int, list[dict]] = {}
                for meta in request.stage.values():
                    by_group.setdefault(int(meta["group"]), []).append(meta)
                for group, metas in by_group.items():
                    ranks = sorted(int(m["rank"]) for m in metas)
                    if ranks != sorted(int(r) for r in metas[0]["group_ranks"]):
                        continue
                    state = request.groups.get(group)
                    if state is None or not (
                        state["accepted"]
                        or state["future"] is not None
                        or state["done"]
                    ):
                        return True
        return False

    def _dispatch_ready_pulls(self, *, catch_value_errors: bool = False) -> bool:
        """Single-writer dispatch pass across all ready Decode rank-0 rooms."""
        with self.lock, self.manager._state_lock:
            if self.pull_schedule == "wspt":
                return self._dispatch_wspt_locked(catch_value_errors=catch_value_errors)
            for room in list(self.receives):
                try:
                    self._maybe_start_pull_room_locked(room)
                except ValueError as exc:
                    if not catch_value_errors:
                        raise
                    self._fail_room_held(room, str(exc))
            return self._has_active_or_pending_pulls_locked()

    def _submit_part_locked(
        self,
        room: int,
        request: Receive,
        index: int,
        *,
        start: int,
        count: int,
        sources: list[dict],
        aged: bool = False,
        concurrent_multipart: int = 0,
    ) -> bool:
        mgr = self.manager
        part = request.parts[index]
        if not self._admit(room, request, ("p", index)):
            return False
        if mgr.attn_tp_rank != 0:
            part["accepted"] = True
            return True
        if request.first_dispatch_at == 0.0:
            request.first_dispatch_at = time.monotonic()
        self._pull_telemetry.record_dispatch(
            room,
            is_nonfinal_part=True,
            aged=aged,
            concurrent_multipart=concurrent_multipart,
        )
        part["future"] = self._submit_pull(
            sources,
            range(self._source_workers(sources[0])),
            req_id=part_req_id(room, index),
            uuid=part_uuid(room, index),
            args=part_destination_blocks(
                self.pools,
                request.full,
                request.side,
                start=start,
                count=count,
                source_swa_count=None,
            ),
        )
        return True

    def _submit_closing_locked(
        self,
        room: int,
        request: Receive,
        *,
        sources: list[dict],
        args: dict,
        twin: dict | None,
        ring: dict | None,
        aged: bool = False,
        concurrent_multipart: int = 0,
    ) -> bool:
        mgr = self.manager
        paired = twin is not None or ring is not None
        if not self._admit(room, request, twin=paired):
            return False
        mgr.update_status(room, KVPoll.Transferring)
        ranks = list(range(self._source_workers(sources[0])))
        pool_side_engine.start_twin(
            self,
            room,
            request,
            key=(),
            twin=twin,
            metas=sources,
            ranks=ranks,
            ring=ring is not None,
        )
        pool_ring_engine.start(self, room, request, key=(), ring=ring, metas=sources)
        if mgr.attn_tp_rank != 0:
            request.accepted = True
            return True
        if request.first_dispatch_at == 0.0:
            request.first_dispatch_at = time.monotonic()
        self._pull_telemetry.record_dispatch(
            room,
            is_nonfinal_part=False,
            aged=aged,
            concurrent_multipart=concurrent_multipart,
        )
        request.future = self._submit_pull(
            sources, ranks, req_id=str(room), uuid=room, args=args
        )
        return True

    def _submit_stage_group_locked(
        self,
        room: int,
        request: Receive,
        group: int,
        *,
        metas: list[dict],
        ranks: list[int],
        args: dict,
        twin: dict | None,
        ring: dict | None,
        is_nonfinal: bool,
        aged: bool = False,
        concurrent_multipart: int = 0,
    ) -> bool:
        mgr = self.manager
        state = request.groups.setdefault(group, _new_transfer_state())
        paired = twin is not None or ring is not None
        if not self._admit(room, request, ("g", group), twin=paired):
            return False
        metas = sorted(metas, key=lambda m: int(m["rank"]))
        pool_side_engine.start_twin(
            self,
            room,
            request,
            key=("g", group),
            twin=twin,
            metas=metas,
            ranks=ranks,
            ring=ring is not None,
        )
        pool_ring_engine.start(
            self, room, request, key=("g", group), ring=ring, metas=metas
        )
        full_metas = [meta for meta in metas if meta.get("full_engine", True)]
        if not full_metas or not args["transfer_pool_tags"]:
            state["accepted"] = True
            if twin is not None and self.side is not None:
                self.side.book.feed(stage_req_id(room, group), "fa", "received")
            else:
                state["done"] = True
            return True
        if mgr.attn_tp_rank != 0:
            state["accepted"] = True
            return True
        if request.first_dispatch_at == 0.0:
            request.first_dispatch_at = time.monotonic()
        self._pull_telemetry.record_dispatch(
            room,
            is_nonfinal_part=is_nonfinal,
            aged=aged,
            concurrent_multipart=concurrent_multipart,
        )
        state["future"] = self._submit_pull(
            full_metas,
            ranks,
            req_id=stage_req_id(room, group),
            uuid=stage_uuid(room, group),
            args=args,
        )
        if set(request.stage) == request.ranks:
            mgr.update_status(room, KVPoll.Transferring)
        return True

    def _build_wspt_candidate_locked(
        self, room: int, request: Receive, *, now: float
    ) -> tuple[PullCandidate, tuple] | None:
        """Build the next runnable WSPT transfer candidate for ``room``, or None."""
        p0_held_pages = max(1, request.p0_held_pages or len(request.full))
        total_transfer_pages = len(request.full)
        closing_ready = set(request.sources) == request.ranks
        closing_pages = 0
        if closing_ready:
            first_src = next(iter(request.sources.values()))
            closing_pages = int(first_src.get("full", 0))

        # 1. Next runnable early part (ascending index order within the room).
        undone_parts = 0
        undone_part_pages = 0
        next_part: tuple[int, int, int, list[dict]] | None = None
        for index in sorted(request.parts):
            part = request.parts[index]
            if part["done"]:
                continue
            undone_parts += 1
            if part["sources"]:
                undone_part_pages += int(
                    next(iter(part["sources"].values())).get("full", 0)
                )
            if (
                next_part is None
                and not (part["accepted"] or part["future"] is not None)
                and set(part["sources"]) == request.ranks
                and now >= part["next_attempt"]
            ):
                sources = [part["sources"][r] for r in sorted(request.ranks)]
                addresses = {s["controller"] for s in sources}
                geometries = {(s["start"], s["full"]) for s in sources}
                if len(addresses) != 1 or len(geometries) != 1:
                    raise ValueError(
                        "Raiden pipeline sources disagree on an early part's pages"
                    )
                start, count = geometries.pop()
                next_part = (index, start, count, sources)

        if next_part is not None:
            index, start, count, sources = next_part
            if not self.admission.has_capacity(self.max_blocks):
                return None
            total_parts = (
                request.expected_parts
                if request.expected_parts is not None
                else len(request.parts)
            )
            rem_transfers = undone_parts + (0 if room in self.done_recv else 1)
            rem_pages = undone_part_pages + (
                0 if room in self.done_recv else closing_pages
            )
            return (
                PullCandidate(
                    room=room,
                    kind="part",
                    index=index,
                    p0_held_pages=p0_held_pages,
                    remaining_transfers=max(1, rem_transfers),
                    remaining_pages=rem_pages,
                    total_transfers=max(1, total_parts + 1),
                    total_transfer_pages=total_transfer_pages,
                    closing_ready=closing_ready,
                    first_ready_at=request.first_ready_at,
                    deadline=request.deadline,
                    twin=False,
                ),
                (index, start, count, sources),
            )

        # 2. Stage-group transfers (when stage_parts is active on producer).
        if request.stage:
            parts_set = {int(meta["parts"]) for meta in request.stage.values()}
            if len(parts_set) != 1:
                raise ValueError("Raiden pipeline stages disagree on early part count")
            request.expected_parts = parts_set.pop()
            by_group: dict[int, list[dict]] = {}
            for meta in request.stage.values():
                by_group.setdefault(int(meta["group"]), []).append(meta)
            undone_groups = 0
            chosen_group = None
            for group, metas in sorted(by_group.items()):
                state = request.groups.setdefault(group, _new_transfer_state())
                if state["done"]:
                    state["accepted"] = True
                    continue
                undone_groups += 1
                if (
                    chosen_group is not None
                    or state["accepted"]
                    or state["future"] is not None
                    or now < state["next_attempt"]
                ):
                    continue
                ranks = sorted(int(m["rank"]) for m in metas)
                if ranks != sorted(int(r) for r in metas[0]["group_ranks"]):
                    continue
                side_key = pool_side_engine.count_key(self)
                geometries = {
                    (int(m["start"]), int(m["full"]), int(m[side_key])) for m in metas
                }
                if len(geometries) != 1:
                    raise ValueError(
                        "Raiden pipeline stages of a group disagree on pages"
                    )
                start, count, side_count = geometries.pop()
                group_tags = set().union(*(set(m["pool_tags"]) for m in metas))
                args = part_destination_blocks(
                    self.pools,
                    request.full,
                    request.side,
                    start=start,
                    count=count,
                    source_swa_count=side_count,
                    only_tags=group_tags,
                    last_page=True,
                )
                twin = pool_side_engine.twin_destination(
                    self, request, count=side_count, only_tags=group_tags
                )
                ring = pool_ring_engine.destination(
                    self, request, start=start, count=count, only_tags=group_tags
                )
                reason = pool_side_engine.unplaceable(self, args, twin)
                if reason is not None:
                    self._fail_room_held(room, f"group {group}: {reason}")
                    return None
                paired = twin is not None or ring is not None
                twin_blocks = self.side.max_blocks if paired else 0
                if not self.admission.has_capacity(self.max_blocks, twin_blocks):
                    continue
                chosen_group = (group, metas, ranks, args, twin, ring, count, paired)
            if chosen_group is None:
                return None
            group, metas, ranks, args, twin, ring, count, paired = chosen_group
            rem_transfers = max(1, undone_parts + undone_groups)
            return (
                PullCandidate(
                    room=room,
                    kind="stage",
                    index=group,
                    p0_held_pages=p0_held_pages,
                    remaining_transfers=rem_transfers,
                    remaining_pages=undone_part_pages + count * max(1, undone_groups),
                    total_transfers=max(1, len(by_group) + len(request.parts)),
                    total_transfer_pages=total_transfer_pages,
                    closing_ready=(set(request.stage) == request.ranks),
                    first_ready_at=request.first_ready_at,
                    deadline=request.deadline,
                    twin=paired,
                ),
                (group, metas, ranks, args, twin, ring, undone_groups > 1),
            )

        # 3. Closing transfer (once all ready early parts are started/done).
        if (
            not closing_ready
            or request.accepted
            or request.future is not None
            or now < request.next_attempt
        ):
            return None
        sources, args, twin, ring = self._plan_closing(room, request)
        reason = pool_side_engine.unplaceable(self, args, twin)
        if reason is not None:
            self._fail_room_held(room, reason)
            return None
        if not args["transfer_pool_tags"]:
            # Zero-page closing transfer: release prefill immediately without
            # consuming a staging slot.
            for endpoint in request.endpoints:
                self._send(
                    endpoint,
                    [
                        MessageTag.PIPELINE_RELEASE,
                        str(room).encode(),
                        str(self.manager.pp_size).encode(),
                    ],
                )
            self.done_recv.add(room)
            return None
        paired = twin is not None or ring is not None
        twin_blocks = self.side.max_blocks if paired else 0
        if not self.admission.has_capacity(self.max_blocks, twin_blocks):
            return None
        total_parts = (
            request.expected_parts
            if request.expected_parts is not None
            else len(request.parts)
        )
        return (
            PullCandidate(
                room=room,
                kind="closing",
                index=None,
                p0_held_pages=p0_held_pages,
                remaining_transfers=max(1, undone_parts + 1),
                remaining_pages=undone_part_pages + closing_pages,
                total_transfers=max(1, total_parts + 1),
                total_transfer_pages=total_transfer_pages,
                closing_ready=True,
                first_ready_at=request.first_ready_at,
                deadline=request.deadline,
                twin=paired,
            ),
            (sources, args, twin, ring),
        )

    def _dispatch_wspt_locked(self, *, catch_value_errors: bool = False) -> bool:
        """Dispatch ready pulls in Smith's-rule (WSPT) + aging order on Decode
        rank 0 without latching FIFO head-of-line reservations. Hold
        ``self.lock`` and ``self.manager._state_lock``."""
        mgr = self.manager
        now = time.monotonic()

        # Pass 1: resume any pending twin/ring retries on already-accepted rooms
        # and retire zero-page closing transfers that need no staging slot.
        for room, request in list(self.receives.items()):
            if room in self.done_recv or room in self.cleared:
                continue
            if self._room_already_failed_locked(room):
                continue
            if request.accepted or request.future is not None:
                pool_side_engine.resume_twin(self, request, key=())
                pool_ring_engine.resume(self, request, key=())
            for group, state in request.groups.items():
                if state["accepted"] or state["future"] is not None:
                    pool_side_engine.resume_twin(self, request, key=("g", group))
                    pool_ring_engine.resume(self, request, key=("g", group))
            if (
                not request.stage
                and not request.accepted
                and request.future is None
                and set(request.sources) == request.ranks
                and now >= request.next_attempt
                and all(
                    p["accepted"] or p["future"] is not None or p["done"]
                    for p in request.parts.values()
                )
            ):
                try:
                    _sources, args, twin, _ring = self._plan_closing(room, request)
                except ValueError as exc:
                    if not catch_value_errors:
                        raise
                    self._fail_room_held(room, str(exc))
                    continue
                reason = pool_side_engine.unplaceable(self, args, twin)
                if reason is not None:
                    self._fail_room_held(room, reason)
                    continue
                if not args["transfer_pool_tags"]:
                    for endpoint in request.endpoints:
                        self._send(
                            endpoint,
                            [
                                MessageTag.PIPELINE_RELEASE,
                                str(room).encode(),
                                str(mgr.pp_size).encode(),
                            ],
                        )
                    self.done_recv.add(room)

        # Pass 2: select and admit the highest-WSPT runnable transfer while
        # staging capacity remains.
        while self.admission.has_capacity(self.max_blocks):
            now = time.monotonic()
            candidates: list[PullCandidate] = []
            payloads: dict[int, tuple] = {}
            for room, request in list(self.receives.items()):
                if room in self.done_recv or room in self.cleared:
                    continue
                if self._room_already_failed_locked(room):
                    continue
                try:
                    built = self._build_wspt_candidate_locked(room, request, now=now)
                except ValueError as exc:
                    if not catch_value_errors:
                        raise
                    self._fail_room_held(room, str(exc))
                    continue
                if built is not None:
                    cand, payload = built
                    candidates.append(cand)
                    payloads[room] = payload
            chosen, was_aged = select_next_wspt_candidate(
                candidates,
                now=now,
                rpc_equiv_pages=self.pull_rpc_equiv_pages,
                aging_factor=self.pull_aging_factor,
                timeout_s=mgr._timeout_s,
                min_aging_wait_s=self.pull_min_aging_wait_s,
            )
            if chosen is None:
                break
            concurrent_multipart = sum(1 for c in candidates if c.total_transfers > 1)
            request = self.receives[chosen.room]
            payload = payloads[chosen.room]
            if chosen.kind == "part":
                index, start, count, sources = payload
                ok = self._submit_part_locked(
                    chosen.room,
                    request,
                    index,
                    start=start,
                    count=count,
                    sources=sources,
                    aged=was_aged,
                    concurrent_multipart=concurrent_multipart,
                )
            elif chosen.kind == "stage":
                group, metas, ranks, args, twin, ring, is_nonfinal = payload
                ok = self._submit_stage_group_locked(
                    chosen.room,
                    request,
                    group,
                    metas=metas,
                    ranks=ranks,
                    args=args,
                    twin=twin,
                    ring=ring,
                    is_nonfinal=is_nonfinal,
                    aged=was_aged,
                    concurrent_multipart=concurrent_multipart,
                )
            else:
                sources, args, twin, ring = payload
                ok = self._submit_closing_locked(
                    chosen.room,
                    request,
                    sources=sources,
                    args=args,
                    twin=twin,
                    ring=ring,
                    aged=was_aged,
                    concurrent_multipart=concurrent_multipart,
                )
            if not ok:
                break

        return self._has_active_or_pending_pulls_locked()

    def maybe_start_pull(self, room):
        mgr = self.manager
        if self._pump_active_rank0():
            # Strict single-writer dispatch: only the pull pump submits pulls
            # on Decode rank 0; callers wake it without taking pipeline.lock.
            self._wake_pump()
            with self.lock, mgr._state_lock:
                if self._room_already_failed_locked(room):
                    return False
                return self._room_started_locked(room)
        with self.lock, mgr._state_lock:
            if (
                self.pull_schedule == "wspt"
                and not self.producer
                and mgr.attn_tp_rank == 0
            ):
                if self._room_already_failed_locked(room):
                    return False
                if room not in self.receives:
                    return False
                # Isolate malformed candidate geometry to the failing room so a
                # bad peer room cannot abort an innocent caller's poll pass.
                self._dispatch_wspt_locked(catch_value_errors=True)
                if self._room_already_failed_locked(room):
                    return False
                return self._room_started_locked(room)
            return self._maybe_start_pull_room_locked(room)

    def _maybe_start_pull_room_locked(self, room) -> bool:
        mgr = self.manager
        # Guard against the listener thread starting a pull (and resetting
        # status back to KVPoll.Transferring) after heartbeat or native
        # failure marked the room Failed before receiver.poll() ran
        # _conclude_failed() to insert ``room`` into ``mgr._aborted``.
        if self._room_already_failed_locked(room):
            return False
        request = self.receives.get(room)
        if request is None:
            return False
        if not self._start_parts(room, request):
            return False
        if request.stage:
            return self._start_stages(room, request)
        if set(request.sources) != request.ranks:
            return False
        if request.accepted or request.future is not None:
            pool_side_engine.resume_twin(self, request, key=())
            pool_ring_engine.resume(self, request, key=())
            return True
        if time.monotonic() < request.next_attempt:
            return False
        sources, args, twin, ring = self._plan_closing(room, request)
        reason = pool_side_engine.unplaceable(self, args, twin)
        if reason is not None:
            self._fail_room_held(room, reason)
            return False
        if not args["transfer_pool_tags"]:
            if mgr.attn_tp_rank == 0:
                for endpoint in request.endpoints:
                    self._send(
                        endpoint,
                        [
                            MessageTag.PIPELINE_RELEASE,
                            str(room).encode(),
                            str(mgr.pp_size).encode(),
                        ],
                    )
            self.done_recv.add(room)
            return True
        return self._submit_closing_locked(
            room, request, sources=sources, args=args, twin=twin, ring=ring
        )

    def _plan_closing(
        self, room, request
    ) -> tuple[list[dict], dict, dict | None, dict | None]:
        """The stages' READY metadata of the closing transfer, by rank, and the
        destination pages of the transfer, of its twin and of its ring half."""
        sources = [request.sources[rank] for rank in sorted(request.ranks)]
        addresses = {source["controller"] for source in sources}
        # A producer without early parts leaves out start and parts.
        side_key = pool_side_engine.count_key(self)
        geometries = {
            (
                source["full"],
                source[side_key],
                source.get("start", 0),
                source.get("parts", 0),
            )
            for source in sources
        }
        if len(addresses) != 1 or len(geometries) != 1:
            raise ValueError(
                "Raiden pipeline sources disagree on request geometry or controller"
            )
        source_full, source_side, start, parts = geometries.pop()
        request.expected_parts = parts
        if set(request.parts) != set(range(parts)):
            raise ValueError(
                f"Raiden pipeline room {room} closed with {parts} early parts "
                f"but announced {sorted(request.parts)}"
            )
        args = part_destination_blocks(
            self.pools,
            request.full,
            request.side,
            start=start,
            count=source_full,
            source_swa_count=source_side,
            last_page=True,
        )
        twin = pool_side_engine.twin_destination(self, request, count=source_side)
        if twin is not None and not (
            args["transfer_pool_tags"] or twin["transfer_pool_tags"]
        ):
            twin = None  # the decode already holds every page
        ring = pool_ring_engine.destination(
            self, request, start=start, count=source_full
        )
        return sources, args, twin, ring

    def _submit_pull(self, metas, ranks, *, req_id: str, uuid: int, args: dict):
        """Coordinate one transfer from the source stages ``ranks``, announced
        in their READY metadata ``metas``, into every attention-TP rank of
        this decode, skipping stages that run no full-attention engine."""
        full_metas = [meta for meta in metas if meta.get("full_engine", True)]
        address = full_metas[0]["controller"]
        if len(metas) == 1 and len(ranks) > 1:
            src_units = [
                SimpleNamespace(**(full_metas[0]["unit"] | {"data_replica_idx": rank}))
                for rank in ranks
            ]
        else:
            src_units = [SimpleNamespace(**meta["unit"]) for meta in full_metas]
        future = self.executor.submit(
            self._coordinate,
            address,
            src_units=src_units,
            dst_units=self.dst_units,
            req_id=req_id,
            uuid=uuid,
            use_block_chunks=True,
            is_sender=True,
            dst_mem_type=self.hbm_mem_type,
            src_controller_address=address,
            dst_controller_address=self.controller,
            **args,
        )
        future.add_done_callback(self._on_pull_future_done)
        return future

    def _admit(self, room, request, key: tuple = (), *, twin: bool = False) -> bool:
        """Reserve host staging for one native transfer of the room and, with
        ``twin``, for its twin on the second engine; its ring half, which
        stages one ring page, is counted as a twin. Raiden seats every
        transfer in its own staging slot, so a room moving early parts or
        several stage groups holds one reservation per transfer."""
        key = (room, *key) if key else room
        if key in request.admitted_keys:
            return True
        twin_blocks = self.side.max_blocks if twin else 0
        if (
            self.pull_schedule == "wspt"
            and not self.producer
            and self.manager.attn_tp_rank != 0
        ):
            # Under WSPT interleaving, rank 0 may dispatch rooms out of FIFO
            # arrival order while bounding global concurrent in-flight transfers
            # across every attention-TP rank via its own StagingAdmission.
            # Charging announced-but-unscheduled early parts on non-zero ranks
            # would fill all local slots (e.g. 46 parts > 30 slots) and latch
            # _waiting, blocking TwinBook.expect() for interleaved rooms. Still
            # validate single-transfer pool bounds loudly.
            self.admission.validate_transfer(key, self.max_blocks, twin_blocks)
            return True
        if not self.admission.admit(key, self.max_blocks, twin_blocks):
            return False
        request.admitted_keys.add(key)
        return True

    def _release_admission(self, room, request, key: tuple = ()) -> None:
        key = (room, *key) if key else room
        if key in request.admitted_keys:
            request.admitted_keys.discard(key)
            self.admission.release(key)
            self._slot_released_in_poll = True

    def _release_all_admission(self, room, request) -> None:
        if request.admitted_keys:
            self._slot_released_in_poll = True
        for key in request.admitted_keys:
            self.admission.release(key)
        request.admitted_keys.clear()
        # A transfer of the room still at the head of the line would otherwise
        # block every later admission.
        waiting = self.admission.waiting
        if waiting == room or (isinstance(waiting, tuple) and waiting[0] == room):
            self.admission.forget(waiting)

    def _start_parts(self, room, request) -> bool:
        """Start every early part all stages have announced. False only when
        staging admission has to be retried."""
        for index in sorted(request.parts):
            part = request.parts[index]
            if part["accepted"] or part["future"] is not None:
                continue
            if part["done"]:
                # Rank 0 started it for this attention-TP rank, and it landed.
                part["accepted"] = True
                continue
            if set(part["sources"]) != request.ranks:
                continue
            if time.monotonic() < part["next_attempt"]:
                continue
            sources = [part["sources"][rank] for rank in sorted(request.ranks)]
            addresses = {source["controller"] for source in sources}
            geometries = {(source["start"], source["full"]) for source in sources}
            if len(addresses) != 1 or len(geometries) != 1:
                raise ValueError(
                    "Raiden pipeline sources disagree on an early part's pages"
                )
            start, count = geometries.pop()
            if not self._submit_part_locked(
                room, request, index, start=start, count=count, sources=sources
            ):
                return False
        return True

    def _coordinate(self, address: str, **kwargs):
        """coordinate_transfer on this worker thread's own client."""
        clients = self._thread_clients.__dict__.setdefault("by_address", {})
        if address not in clients:
            clients[address] = self.client_type(address)
        span = _NULL_CONTEXT
        if is_profiler_enabled():
            req_id = str(kwargs.get("req_id", ""))
            try:
                room: int | None = parse_req_id(strip_transfer_req_id_prefix(req_id))[0]
            except ValueError:
                room = None
            span = trace_transfer_span(
                self.manager,
                "KV_Cache_Decode_Submit_Load",
                room=room,
                req_id=req_id,
                uuid=int(kwargs.get("uuid", 0)),
                # dst_block_counts is per-layer; max gives the KV page count.
                num_blocks=max(kwargs.get("dst_block_counts") or (), default=0),
                emit_room_if_derived=True,
            )
        with span:
            return clients[address].coordinate_transfer(**kwargs)

    def _start_stages(self, room, request) -> bool:
        """Start each stage group's transfer once all of its stages have
        announced. True once every stage has announced."""
        mgr = self.manager
        parts = {int(meta["parts"]) for meta in request.stage.values()}
        if len(parts) != 1:
            raise ValueError("Raiden pipeline stages disagree on early part count")
        request.expected_parts = parts.pop()
        by_group: dict[int, list[dict]] = {}
        for meta in request.stage.values():
            by_group.setdefault(int(meta["group"]), []).append(meta)
        for group, metas in sorted(by_group.items()):
            ranks = sorted(int(meta["rank"]) for meta in metas)
            if ranks != sorted(int(r) for r in metas[0]["group_ranks"]):
                continue  # a stage of this group is still computing
            state = request.groups.setdefault(group, _new_transfer_state())
            if state["accepted"] or state["future"] is not None:
                pool_side_engine.resume_twin(self, request, key=("g", group))
                pool_ring_engine.resume(self, request, key=("g", group))
                continue
            if state["done"]:
                # Rank 0 started it for this attention-TP rank, and it landed.
                state["accepted"] = True
                continue
            if time.monotonic() < state["next_attempt"]:
                continue
            side_key = pool_side_engine.count_key(self)
            geometries = {
                (int(m["start"]), int(m["full"]), int(m[side_key])) for m in metas
            }
            if len(geometries) != 1:
                raise ValueError("Raiden pipeline stages of a group disagree on pages")
            start, count, side_count = geometries.pop()
            group_tags = set().union(*(set(m["pool_tags"]) for m in metas))
            args = part_destination_blocks(
                self.pools,
                request.full,
                request.side,
                start=start,
                count=count,
                source_swa_count=side_count,
                only_tags=group_tags,
                last_page=True,
            )
            twin = pool_side_engine.twin_destination(
                self, request, count=side_count, only_tags=group_tags
            )
            ring = pool_ring_engine.destination(
                self, request, start=start, count=count, only_tags=group_tags
            )
            reason = pool_side_engine.unplaceable(self, args, twin)
            if reason is not None:
                self._fail_room_held(room, f"group {group}: {reason}")
                return False
            paired = twin is not None or ring is not None
            if not self._admit(room, request, ("g", group), twin=paired):
                return False
            metas = sorted(metas, key=lambda m: int(m["rank"]))
            pool_side_engine.start_twin(
                self,
                room,
                request,
                key=("g", group),
                twin=twin,
                metas=metas,
                ranks=ranks,
                ring=ring is not None,
            )
            pool_ring_engine.start(
                self, room, request, key=("g", group), ring=ring, metas=metas
            )
            full_metas = [meta for meta in metas if meta.get("full_engine", True)]
            if not full_metas or not args["transfer_pool_tags"]:
                state["accepted"] = True
                if twin is not None and self.side is not None:
                    self.side.book.feed(stage_req_id(room, group), "fa", "received")
                else:
                    state["done"] = True
                continue
            if mgr.attn_tp_rank != 0:
                state["accepted"] = True
                continue
            state["future"] = self._submit_pull(
                full_metas,
                ranks,
                req_id=stage_req_id(room, group),
                uuid=stage_uuid(room, group),
                args=args,
            )
        if set(request.stage) != request.ranks:
            return False
        mgr.update_status(room, KVPoll.Transferring)
        return True

    def _stages_landed(self, request) -> bool:
        """Every group landed, the last stage's metadata arrived and the early
        parts landed."""
        if not request.stage or set(request.stage) != request.ranks:
            return False
        groups = {int(meta["group"]) for meta in request.stage.values()}
        return (
            set(request.groups) == groups
            and all(state["done"] for state in request.groups.values())
            and max(request.ranks) in request.aux_ranks
            and (not request.parts or self._parts_landed(request))
        )

    def _parts_landed(self, request) -> bool:
        return request.expected_parts is not None and all(
            request.parts[index]["done"] for index in range(request.expected_parts)
        )

    def _receive_settled(self, request) -> bool:
        """No coordination of the room is outstanding and its parts landed."""
        return (
            request.future is None
            and all(
                state["future"] is None
                for state in [
                    *request.groups.values(),
                    *request.twins.values(),
                    *request.rings.values(),
                ]
            )
            and (not request.parts or self._parts_landed(request))
        )

    def _try_release(self, room):
        release = self.release_requests.get(room)
        if (
            release is None
            or room not in self.sent
            or room in self.done_send | self.failed
            or time.monotonic() < release["next_attempt"]
        ):
            return
        # An unregistered room has nothing native to claim or release.
        registered = self.sent[room]["registered"]
        if registered and release["pp_size"] == 1:
            if not pool_side_engine.cancel_unclaimed(
                self, str(room), room, registered=True
            ):
                return
        elif registered:
            try:
                pool_side_engine.complete_twin(self, str(room))
                pool_ring_engine.complete(self, str(room))
                self.client.complete_request_blocks(str(room), room, self.unit)
            except RuntimeError as error:
                if _EARLY_COMPLETION not in str(error):
                    raise
                release["next_attempt"] = time.monotonic() + 0.05
                return
        self.done_send.add(room)
        self.retired.add(room)

    def active(self, room):
        with self.lock:
            if self.producer:
                parts = self.early.get(room, {}).get("parts", [])
                entry = self.stage.get(room)
                return (
                    (room in self.sent and room not in self.done_send | self.failed)
                    or any(part["registered"] and not part["done"] for part in parts)
                    or (entry is not None and entry["registered"] and not entry["done"])
                )
            request = self.receives.get(room)
            return request is not None and (
                request.future is not None
                or (request.accepted and room not in self.done_recv | self.failed)
                or time.monotonic() < request.armed_until
                or any(
                    state["future"] is not None
                    or time.monotonic() < state["armed_until"]
                    or (
                        state["accepted"]
                        and not state["done"]
                        and room not in self.failed
                    )
                    for state in [
                        *request.parts.values(),
                        *request.groups.values(),
                        *request.twins.values(),
                        *request.rings.values(),
                    ]
                )
            )

    def _stage_landed(self, room: int, group: int, *, failed: bool = False) -> None:
        """A stage group's transfer settled natively: it landed, or failed."""
        if self.producer:
            entry = self.stage.get(room)
            if (
                entry is not None
                and not entry["done"]
                and group == stage_group(self.manager.pp_rank, self.stage_group_size)
            ):
                entry["done"] = True
                self.client.complete_request_blocks(
                    stage_req_id(room, group), stage_uuid(room, group), self.unit
                )
                pool_side_engine.complete_twin(self, stage_req_id(room, group))
                pool_ring_engine.complete(self, stage_req_id(room, group))
            return
        request = self.receives.get(room)
        if request is not None:
            # Rank 0 starts a group for every attention-TP rank, so it can land
            # here before this rank has reached it in _start_stages.
            state = request.groups.setdefault(group, _new_transfer_state())
            state["armed_until"] = 0.0
            if not failed:
                state["done"] = True
            self._release_admission(room, request, ("g", group))
            self.admission.forget((room, "g", group))

    def _part_landed(self, room: int, index: int, *, failed: bool = False) -> None:
        """An early part's transfer settled natively: it landed, or failed."""
        if self.producer:
            parts = self.early.get(room, {}).get("parts", [])
            if index < len(parts) and not parts[index]["done"]:
                parts[index]["done"] = True
                self.client.complete_request_blocks(
                    part_req_id(room, index), part_uuid(room, index), self.unit
                )
            return
        request = self.receives.get(room)
        if request is not None:
            # As for groups: it can land before every stage announced it here.
            state = request.parts.setdefault(index, _new_transfer_state())
            state["armed_until"] = 0.0
            if not failed:
                state["done"] = True
            self._release_admission(room, request, ("p", index))
            # Landed before this rank admitted it: it no longer waits in line.
            self.admission.forget((room, "p", index))

    def _settle_coordination(self, room, request) -> None:
        """Take a finished coordinate_transfer. A registration the producer has
        yet to make is retried until the room's deadline; any other error
        fails the room."""
        future, request.future = request.future, None
        retry = self._settle_future(room, request, future, req_id=str(room))
        if retry is None:
            request.accepted = True
        elif retry:
            if not self._paired_live(request, key=()):
                self._release_admission(room, request)
            request.next_attempt = time.monotonic() + 0.05

    @staticmethod
    def _paired_live(request, *, key: tuple) -> bool:
        """Whether the twin or the ring half of transfer ``key`` still holds
        the staging reservation they share with it."""
        twin = pool_side_engine.twin_live(request, key=key)
        return twin or pool_ring_engine.live(request, key=key)

    def _settle_transfer(
        self, room, request, state: dict, *, key: tuple | None, req_id: str
    ):
        """_settle_coordination for one early part, stage group, twin or ring
        half; a twin or ring half (``key`` None) is staged with its
        full-attention transfer."""
        future, state["future"] = state["future"], None
        retry = self._settle_future(room, request, future, req_id=req_id, state=state)
        if retry is None:
            state["accepted"] = True
        elif retry:
            if key is not None and not self._paired_live(request, key=key):
                self._release_admission(room, request, key)
            state["next_attempt"] = time.monotonic() + 0.05

    def _settle_future(
        self, room, request, future, *, req_id: str, state: dict | None = None
    ) -> bool | None:
        """None when the controller accepted the transfer, True to retry it,
        False when it failed the room. The transfer, ``state`` or else the
        closing transfer, stays armed while a push of it can still land."""
        mgr = self.manager
        error = future.exception()
        if error is None and future.result():
            self._arm(room, request, state)
            return None
        text = "the controller did not accept it" if error is None else str(error)
        missing = _MISSING_REGISTRATION in text
        if missing and not (
            room in mgr._aborted or time.monotonic() >= request.deadline
        ):
            return True
        if not missing and _REGISTRATION_CANCELLED not in text:
            # The controller arms the receivers before the senders, so a push
            # can still land in the room's pages until the native deadline.
            self._arm(room, request, state)
        self._fail_room(room, f"Raiden pipeline transfer {req_id} failed: {text}")
        return False

    def _arm(self, room, request, state: dict | None) -> None:
        """Hold the room's pages for one native deadline, while a push of the
        transfer can land in them, unless its landing has been reported."""
        until = time.monotonic() + self.manager._timeout_s
        if state is None:
            if room not in self.done_recv:
                request.armed_until = until
        elif not state["done"]:
            state["armed_until"] = until

    def poll(self) -> tuple[set[str], set[str], set[str]]:
        """Settle native completions and deadlines; returns the sent, received
        and failed rooms for the manager to record."""
        mgr = self.manager
        slot_released = False
        with self.lock:
            self._slot_released_in_poll = False
            status = (
                mgr._poll_engine_status(name="pipeline", engine=self.engine)
                if self.engine is not None
                else None
            )
            if self.side is not None:
                status = pool_side_engine.merge(
                    self,
                    pool_ring_engine.feed(self, status),
                    mgr._poll_engine_status(
                        name=self.side.family.store_name, engine=self.side.engine
                    ),
                )
            if status is not None:
                self._record_native_status(*status)
            if self.producer:
                self._poll_producer()
            else:
                for room, request in self.receives.items():
                    self._poll_receive(room, request)
            sent_rooms = {
                str(room) for room in self.done_send if self._early_settled(room)
            }
            received_rooms = {
                str(room)
                for room in self.done_recv
                if room in self.receives and self._receive_settled(self.receives[room])
            }
            if not self.producer and mgr.attn_tp_rank == 0 and received_rooms:
                now = time.monotonic()
                for room_str in received_rooms:
                    request = self.receives.get(int(room_str))
                    if request is not None and not request.telemetry_recorded:
                        request.telemetry_recorded = True
                        self._pull_telemetry.record_room_settled(
                            first_ready_at=request.first_ready_at,
                            first_dispatch_at=request.first_dispatch_at,
                            last_landed_at=request.last_landed_at or now,
                            settled_at=now,
                        )
            failed_rooms = {str(room) for room in self.failed}
            for room in list(self.cleared):
                if not self.active(room):
                    self._forget(room)
            slot_released = self._slot_released_in_poll
        if slot_released:
            self._wake_pump()
        return sent_rooms, received_rooms, failed_rooms

    def _record_native_status(self, sent, received, failed) -> None:
        mgr = self.manager
        now = time.monotonic()
        for transfers, done in ((sent, self.done_send), (received, self.done_recv)):
            for t in transfers:
                room, key = parse_req_id(mgr._norm_req_id(t.req_id))
                if key is None:
                    done.add(room)
                    if room in self.receives:
                        self.receives[room].armed_until = 0.0
                        self.receives[room].last_landed_at = now
                elif isinstance(key, tuple):
                    self._stage_landed(room, key[1])
                    if room in self.receives:
                        self.receives[room].last_landed_at = now
                else:
                    self._part_landed(room, key)
                    if room in self.receives:
                        self.receives[room].last_landed_at = now
        for t in failed:
            room, key = parse_req_id(mgr._norm_req_id(t.req_id))
            self.failed.add(room)
            if key is None:
                if room in self.receives:
                    self.receives[room].armed_until = 0.0
            elif isinstance(key, tuple):
                self._stage_landed(room, key[1], failed=True)
            else:
                self._part_landed(room, key, failed=True)

    def _poll_producer(self) -> None:
        mgr = self.manager
        self._expire_parts()
        for room, entry in list(self.stage.items()):
            if not entry["ready"] and room not in self.failed:
                self._advance_stage(room)
            if entry["done"] and entry["aux"] is not None:
                self.done_send.add(room)
        for room in (self.done_send | self.failed) - self.retired:
            if room in self.sent:
                item = self.sent[room]
                if room in self.failed and room not in self.done_send:
                    if not pool_side_engine.cancel_unclaimed(
                        self, str(room), room, registered=item["registered"]
                    ):
                        # At least one half was already claimed; complete the
                        # claimed halves cleanly, tolerating an unclaimed peer.
                        if self._owns_pages(item["full"], room):
                            try:
                                self.client.complete_request_blocks(
                                    str(room), room, self.unit
                                )
                            except RuntimeError as error:
                                if _EARLY_COMPLETION not in str(error):
                                    raise
                        try:
                            pool_side_engine.complete_twin(self, str(room))
                        except RuntimeError as error:
                            if _EARLY_COMPLETION not in str(error):
                                raise
                        try:
                            pool_ring_engine.complete(self, str(room))
                        except RuntimeError as error:
                            if _EARLY_COMPLETION not in str(error):
                                raise
                else:
                    # An empty registration is left to the controller: completing
                    # it could come before the decode claims the transfer.
                    if self._owns_pages(item["full"], room):
                        self.client.complete_request_blocks(str(room), room, self.unit)
                    pool_side_engine.complete_twin(self, str(room))
                    pool_ring_engine.complete(self, str(room))
            self.retired.add(room)
        for room, item in self.sent.items():
            self._try_release(room)
            if room in self.done_send | self.failed:
                continue
            if room in mgr._aborted or time.monotonic() >= item["expires"]:
                if pool_side_engine.cancel_unclaimed(
                    self, str(room), room, registered=item["registered"]
                ):
                    if room in self.release_requests and room not in mgr._aborted:
                        self.done_send.add(room)
                    else:
                        self.failed.add(room)
                    self.retired.add(room)

    def _poll_receive(self, room, request) -> None:
        mgr = self.manager
        if request.future is not None and request.future.done():
            self._settle_coordination(room, request)
        for key, state in request.twins.items():
            if state["future"] is not None and state["future"].done():
                self._settle_transfer(
                    room,
                    request,
                    state,
                    key=None,
                    req_id=self.side.family.twin_id(room, key),
                )
        for key, state in request.rings.items():
            if state["future"] is not None and state["future"].done():
                self._settle_transfer(
                    room,
                    request,
                    state,
                    key=None,
                    req_id=ring_req_id(pool_side_engine._key_req_id(room, key)),
                )
        for group, state in request.groups.items():
            if state["future"] is not None and state["future"].done():
                self._settle_transfer(
                    room,
                    request,
                    state,
                    key=("g", group),
                    req_id=stage_req_id(room, group),
                )
        for index, state in request.parts.items():
            if state["future"] is not None and state["future"].done():
                self._settle_transfer(
                    room,
                    request,
                    state,
                    key=("p", index),
                    req_id=part_req_id(room, index),
                )
        if request.stage:
            if room not in self.failed and not self._pump_active_rank0():
                # As from maybe_start_pull: _start_stages can fail the room.
                # When the dedicated rank-0 pull pump is active, it is the sole
                # writer for stage-group dispatch.
                with mgr._state_lock:
                    self._start_stages(room, request)
            if self._stages_landed(request):
                self.done_recv.add(room)
        transfers = [*request.parts.values(), *request.groups.values()]
        if (
            (request.accepted or any(state["accepted"] for state in transfers))
            and mgr.attn_tp_rank != 0
            and room not in self.done_recv | self.failed
            and time.monotonic() >= request.deadline + mgr._timeout_s
        ):
            # Rank 0 submits by its deadline and the native transfer deadline
            # bounds the landing after that.
            self.failed.add(room)
        settled = room in self.failed or (
            room in self.done_recv
            and (not request.parts or self._parts_landed(request))
        )
        now = time.monotonic()
        if (
            settled
            and request.future is None
            and now >= request.armed_until
            and all(
                state["future"] is None and now >= state["armed_until"]
                for state in [
                    *transfers,
                    *request.twins.values(),
                    *request.rings.values(),
                ]
            )
        ):
            self._release_all_admission(room, request)

    def clear(self, room):
        with self.lock:
            if self.active(room):
                self.cleared.add(room)
            else:
                self._forget(room)

    def _forget(self, room):
        self.sent.pop(room, None)
        self.early.pop(room, None)
        self.stage.pop(room, None)
        self.replies.pop(room, None)
        self.release_requests.pop(room, None)
        counts_map = self.__dict__.get("_transferred_page_counts")
        if counts_map is not None:
            counts_map.pop(room, None)
        request = self.receives.pop(room, None)
        if request is not None:
            self._release_all_admission(room, request)
        self.done_send.discard(room)
        self.done_recv.discard(room)
        self.failed.discard(room)
        self.retired.discard(room)
        self.cleared.discard(room)
        self.admission.forget(room)
        pool_side_engine.forget(self, room)
        pool_ring_engine.forget(self, room)
