"""A decode's raw ring in a pool transfer, through a third native engine.

A decode with a DSA raw ring (SGLANG_TPU_DSA_KPOOL_RAW_RING) keeps the pooled
indexer's raw rows of each request in a ring: tensors of ``slots * ring_pages``
blocks, not one block per page. tpu-sync's KVCacheManager requires every
storage it wraps to hold the same number of blocks, so the ring cannot share
the full-attention engine, and the second engine (pool_side_engine) is taken
by a pool family. The decode wraps the ring in a third engine instead.

A producer keeps the raw rows page-indexed in its own engine and has no ring.
Of a request it sends the last page of raw rows only (pool_spans.
last_page_spans). For a decode with a ring it registers that page as a native
transfer of its own, ``ring:<req_id>``, next to the closing transfer or stage
group ``<req_id>`` it belongs to: from the producer's own engine and
controller into the decode's ring engine and the ring store's controller,
where it lands in the request's ring page.

That transfer is the ring half of ``<req_id>``: the book (pool_side_engine.
TwinBook) reports ``<req_id>`` settled only once it settled too. The book
belongs to the second engine's link, so a ring needs a worker with one.

A DCP decode's DFlash draft takes the third engine instead of a ring
(RaidenKVCacheGroups.full_page_scale): its pool is whole on every DCP rank and
paged at page_size, ``attn_dcp_size`` pages per widened target page, so it too
holds another block count. The producer keeps the draft page-indexed in its
own engine. For a decode that says so (consumer_fields) it moves the draft in
no other transfer: the ring half of the closing transfer carries the draft's
every page of the request, and lands page ``g`` on the draft's page
``full[g // dcp] * dcp + g % dcp``. A raw ring and such a draft cannot share
the engine.

Functions run under RaidenPoolTransfer.lock unless they say otherwise.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from types import SimpleNamespace
from typing import Any, Optional

from sglang_tpu.disaggregation.raiden.common import (
    _NULL_CONTEXT,
    RING_PORT_OFFSET,
    is_profiler_enabled,
    strip_transfer_req_id_prefix,
    trace_transfer_span,
)
from sglang_tpu.disaggregation.raiden.pool_side_engine import (
    _key_req_id,
    _twin_key,
    cancel_unclaimed,
    private_native_servers,
)
from sglang_tpu.disaggregation.raiden.pool_spans import (
    RING_HALF,
    RING_PREFIX,
    _new_transfer_state,
    is_last_page_pool,
    parse_req_id,
    part_destination_blocks,
    ring_req_id,
    ring_uuid,
)

logger = logging.getLogger(__name__)

# Data name of the ring's reshard store.
STORE_NAME = "pipeline-ring"


class RingLink:
    """A decode worker's ring engine and its work unit."""

    def __init__(
        self,
        *,
        pools: list[dict],
        tensors: list[Any],
        controller: str,
        unit_fields: dict,
        dst_units: list,
        slots: int,
        blocks: int = 1,
    ):
        self.pools = pools
        self.tensors = tensors
        self.controller = controller
        self.unit_fields = unit_fields
        self.unit = SimpleNamespace(**unit_fields)
        self.dst_units = dst_units
        self.slots = slots
        # Blocks of each pool one transfer lands (staging_blocks).
        self.blocks = blocks
        # Req ids whose ring half settled natively on this rank, landed or
        # failed, until the room is forgotten; one can settle here before
        # this rank registers the room or reaches the transfer.
        self.settled: set[str] = set()
        self.engine = None
        self.client = None
        self.executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    @property
    def tags(self) -> list[str]:
        return [pool["tag"] for pool in self.pools]

    @property
    def draft(self) -> bool:
        """Whether the engine holds a DCP decode's draft, not a raw ring."""
        return any(_scaled(pool) for pool in self.pools)


def _scaled(pool: dict) -> bool:
    """A draft pool paged at page_size beside a DCP-striped target."""
    return int(pool.get("page_scale", 1)) > 1


def staging_blocks(pools: list[dict], max_blocks: int) -> int:
    """Blocks of each of the third engine's ``pools`` that one transfer
    lands: a raw ring's one page, or the draft's pages of a request of
    ``max_blocks`` target pages."""
    scale = max((int(pool.get("page_scale", 1)) for pool in pools), default=1)
    return scale * max_blocks if scale > 1 else 1


# ----- construction ------------------------------------------------------


def split(
    pools: list[dict], tensors: list[Any]
) -> tuple[list[dict], list[Any], list[dict], list[Any]]:
    """The pools and tensors of the full-attention engine and those of the
    ring engine (a raw ring's, or a DCP decode's draft paged at page_size),
    each with storage indices local to the engine that wraps it."""
    ring = [bool(pool.get("ring_pages")) or _scaled(pool) for pool in pools]
    kinds = []
    for kept in (False, True):
        chosen = [dict(pool) for pool, r in zip(pools, ring) if r == kept]
        for index, pool in enumerate(chosen):
            pool["storage_index"] = index
        kinds += [chosen, [t for t, r in zip(tensors, ring) if r == kept]]
    return tuple(kinds)


def check_support(transfer, pools: list[dict], family) -> None:
    """Refuse a ring, or a draft paged at page_size, this transfer cannot
    move."""
    if transfer.producer:
        raise ValueError(
            "A prefill on the Raiden pipeline transfer keeps the raw rows by "
            "page; unset SGLANG_TPU_DSA_KPOOL_RAW_RING on the prefill"
        )
    drafts = [pool["tag"] for pool in pools if _scaled(pool)]
    other = [
        pool["tag"]
        for pool in pools
        if not _scaled(pool) and not is_last_page_pool(pool["tag"])
    ]
    if other:
        raise NotImplementedError(
            "Raiden pipeline transfer lands only a request's last page of raw "
            f"rows in a ring, but {other[0]} is kept in one"
        )
    if drafts and len(drafts) != len(pools):
        raise NotImplementedError(
            "Raiden pipeline transfer keeps a DCP decode's draft paged at "
            f"page_size ({drafts[0]}) in the engine a raw ring takes; unset "
            "SGLANG_TPU_DSA_KPOOL_RAW_RING on the decode"
        )
    if family is None and drafts:
        raise NotImplementedError(
            "Raiden pipeline transfer pairs a DCP decode's draft with its "
            "transfers through the second engine's book, and this decode has "
            "no second engine"
        )
    if family is None:
        raise NotImplementedError(
            "Raiden pipeline transfer pairs a decode's raw ring with its "
            "transfers through the second engine's book, and this decode has "
            "no second engine; unset SGLANG_TPU_DSA_KPOOL_RAW_RING on the decode"
        )


def build(
    transfer,
    *,
    pools: list[dict],
    tensors: list[Any],
    addresses: tuple[str, str],
    slots: int,
) -> RingLink:
    """The ring link of a decode worker: its engine started and its pools
    registered natively. register_unit() completes it."""
    from tpu_sync.api.torch.reshard_client import ReshardClient

    controller, dispatch = addresses
    blocks = staging_blocks(pools, transfer.max_blocks)
    unit_fields = transfer.unit_fields | {"job_replica_id": controller}
    link = RingLink(
        pools=pools,
        tensors=tensors,
        controller=controller,
        unit_fields=unit_fields,
        dst_units=[
            SimpleNamespace(
                **(unit_fields | {"data_replica_idx": unit.data_replica_idx})
            )
            for unit in transfer.dst_units
        ],
        slots=slots,
        blocks=blocks,
    )
    link.client = ReshardClient(controller)
    link.executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=transfer.coord_workers,
        thread_name_prefix="raiden-pipeline-ring",
    )
    with private_native_servers():
        # The rank's reserved control port for the ring engine (conn.py).
        link.engine = transfer._start_engine(
            tensors=tensors,
            max_blocks=blocks,
            slots=slots,
            dispatch=dispatch,
            port_offset=RING_PORT_OFFSET,
        )
    # A transfer lands one ring page per pool, or a request's draft pages.
    link.engine.register_pools(
        pools, staging_leases=slots, staging_blocks_per_pool=[blocks] * len(pools)
    )
    return link


def register_unit(transfer, fingerprint: str) -> None:
    """Register the ring engine's work unit with the ring store, under the
    layout fingerprint of the full-attention unit: the producer's unit that
    sends the ring pages is its full-attention one."""
    link = transfer.ring
    transfer._register_unit(
        engine=link.engine,
        client=link.client,
        unit=link.unit,
        pools=link.pools,
        fingerprint=fingerprint,
    )
    logger.info(
        "Raiden pipeline ring engine ready: rank=%d slots=%d pools=%d "
        "controller=%s layout_fingerprint=%s",
        transfer.rank,
        link.slots,
        len(link.pools),
        link.controller,
        fingerprint,
    )


def consumer_fields(transfer) -> dict:
    """What a decode with a ring, or with its draft in the third engine,
    tells the producer of a room; a decode without either says nothing."""
    link = transfer.ring
    if link is None:
        return {}
    return dict(draft_half=True) if link.draft else dict(ring=True)


# ----- producer ----------------------------------------------------------


def register(
    transfer, *, req_id: str, uuid: int, spans: list[Any], empty: bool = False
) -> None:
    """Register ``spans``, the last-page spans of ``req_id``, as its ring
    half, on the worker's own engine. A stage without a last-page pool, or a
    transfer without a page, has none. One that cannot register cancels the
    transfer and its twin, which nothing has claimed yet, and raises.

    With ``empty`` a worker without such spans registers the half all the
    same, with no block: tpu-sync takes a transfer only from source transfer
    ranks contiguous from zero, so the decode names every worker of a
    pipeline of tensor-parallel stages (start), of which only the ranks that
    send pages have the last page to send. No engine reports an empty half,
    so it settles here, and it is left to the controller as the empty share
    of a transfer is (RaidenPoolTransfer._poll_producer)."""
    link = transfer.side
    sends = any(entry.spans for entry in spans)
    if not sends:
        if not empty:
            return
        spans = []
    ring_blocks = list(spans[0].block_ids) if sends else []
    r_req_id = ring_req_id(req_id)
    r_uuid = ring_uuid(req_id)
    span = _NULL_CONTEXT
    if is_profiler_enabled():
        try:
            room: Optional[int] = parse_req_id(strip_transfer_req_id_prefix(req_id))[0]
        except ValueError:
            room = None
        span = trace_transfer_span(
            transfer.manager,
            "KV_Cache_Prefill_Register_Blocks",
            room=room,
            req_id=r_req_id,
            uuid=r_uuid,
            num_blocks=len(ring_blocks),
            emit_room_if_derived=True,
        )
    try:
        with span:
            transfer.client.register_request_blocks(
                req_id=r_req_id,
                uuid=r_uuid,
                unit=transfer.unit,
                block_ids=ring_blocks,
                pool_spans=spans,
            )
    except Exception:
        try:
            cancel_unclaimed(transfer, req_id, uuid, registered=True)
        except Exception as error:
            logger.error(
                "Raiden pipeline rank%d: cancelling %s after its ring half "
                "failed to register also failed: %s",
                transfer.rank,
                req_id,
                error,
            )
        raise
    link.ring_registered.add(req_id)
    link.book.expect(req_id, req_id in link.registered, ring=True)
    if not sends:
        link.ring_empty.add(req_id)
        link.book.feed(req_id, RING_HALF, "sent")


def complete(transfer, req_id: str) -> None:
    """complete_request_blocks for the ring half of ``req_id``, if it has one
    registered; it counts as registered until the call succeeds."""
    link = transfer.side
    if link is None or req_id not in link.ring_registered:
        return
    if req_id in link.ring_empty:
        # An empty half is left to the controller: completing it could come
        # before the decode claims the ring transfer.
        link.ring_empty.discard(req_id)
    else:
        transfer.client.complete_request_blocks(
            ring_req_id(req_id), ring_uuid(req_id), transfer.unit
        )
    link.ring_registered.discard(req_id)


# ----- native completion -------------------------------------------------


def feed(transfer, status) -> tuple[list, list, list] | None:
    """Feed the ring halves settled natively to the book, and return
    ``status``, the settled transfers of the worker's own engine, without
    them. A producer sends a ring half from its own engine, which reports it
    among the others; a decode's lands in its ring engine."""
    book = transfer.side.book
    mgr = transfer.manager
    kinds = ("sent", "received", "failed")
    if not transfer.producer:
        link = transfer.ring
        if link is None:
            return status
        ring_status = mgr._poll_engine_status(name=STORE_NAME, engine=link.engine)
        for kind, settled in zip(kinds, ring_status or ()):
            for t in settled:
                req_id = mgr._norm_req_id(t.req_id).removeprefix(RING_PREFIX)
                _settled(transfer, req_id)
                book.feed(req_id, RING_HALF, kind)
        return status
    if status is None:
        return None
    rest: tuple[list, list, list] = ([], [], [])
    for kind, settled, kept in zip(kinds, status, rest):
        for t in settled:
            req_id = mgr._norm_req_id(t.req_id)
            if req_id.startswith(RING_PREFIX):
                book.feed(req_id.removeprefix(RING_PREFIX), RING_HALF, kind)
            else:
                kept.append(t)
    return rest


def _settled(transfer, req_id: str) -> None:
    """Decode: the ring half of ``req_id`` settled natively on this rank, so
    no push of it can land any more."""
    transfer.ring.settled.add(req_id)
    room, key = parse_req_id(req_id)
    request = transfer.receives.get(room)
    state = None if request is None else request.rings.get(_twin_key(key))
    if state is not None:
        state["done"] = True
        state["armed_until"] = 0.0


# ----- decode ------------------------------------------------------------


def destination(
    transfer, request, *, start: int, count: int, only_tags=None
) -> dict | None:
    """Destination of the ring half of a closing transfer or stage group that
    moves the request's pages [start, start + count): its last page of every
    ring pool, or of those in ``only_tags``, lands whole in the request's
    ring page. None when it has none: without a ring, or when this decode
    holds none of those pages, as for a last page kept among the pages
    (pool_spans.part_destination_blocks). With the draft in the third engine,
    the closing transfer's half lands the draft's pages [0, start + count) of
    the request, and a stage group has none."""
    link = transfer.ring
    if link is not None and link.draft:
        if only_tags is not None:
            return None
        args = part_destination_blocks(
            link.pools,
            request.full,
            [],
            start=0,
            count=start + count,
            source_swa_count=None,
        )
        return args if args["transfer_pool_tags"] else None
    stripes = max((int(p.get("stripes", 1)) for p in transfer.pools), default=1)
    stripe_start = start // stripes
    stripe_end = (start + count + stripes - 1) // stripes
    if link is None or not list(request.full)[stripe_start:stripe_end]:
        return None
    tags = [tag for tag in link.tags if only_tags is None or tag in only_tags]
    if not tags:
        return None
    return dict(
        transfer_pool_tags=tags,
        dst_device_block_ids=[int(request.ring_page)] * len(tags),
        dst_block_counts=[1] * len(tags),
        dst_skip_bytes=[0] * len(tags),
    )


def live(request, *, key: tuple) -> bool:
    """Whether the ring half of transfer ``key`` is accepted or coordinating
    and has not settled: it shares that transfer's staging reservation."""
    state = request.rings.get(key)
    return (
        state is not None
        and (state["accepted"] or state["future"] is not None)
        and not state["done"]
    )


def start(
    transfer, room: int, request, *, key: tuple, ring: dict | None, metas: list[dict]
) -> None:
    """Start the ring half ``ring`` (destination()) of the transfer ``key`` of
    the room, if it has one: rank 0 coordinates it on the link's threads;
    another attention-TP rank waits for its ring engine to report the
    landing. ``metas`` are the READY metadata of the transfer's stages."""
    link = transfer.ring
    if link is None or ring is None:
        return
    req_id = _key_req_id(room, key)
    state = request.rings.get(key)
    if state is None:
        state = request.rings[key] = _new_transfer_state()
        state["done"] = req_id in link.settled
    if transfer.manager.attn_tp_rank != 0:
        state["accepted"] = True
        return
    if state["accepted"] or state["future"] is not None or state["done"]:
        return
    tags = set(ring["transfer_pool_tags"])
    state["kwargs"] = dict(
        src_units=[SimpleNamespace(**meta["unit"]) for meta in _sources(metas, tags)],
        dst_units=link.dst_units,
        req_id=ring_req_id(req_id),
        uuid=ring_uuid(req_id),
        use_block_chunks=True,
        is_sender=True,
        dst_mem_type=transfer.hbm_mem_type,
        src_controller_address=metas[0]["controller"],
        dst_controller_address=link.controller,
        **ring,
    )
    _submit(transfer, state)


def _sources(metas: list[dict], tags: set) -> list[dict]:
    """The workers, of those that sent the READY metadata ``metas``, that
    registered the ring half of pools ``tags``: every worker on the
    full-attention engine (whose transfer_rank values are contiguous from
    zero), with empty spans on workers that hold no raw rows."""
    del tags
    return [meta for meta in metas if meta.get("full_engine", True)]


def resume(transfer, request, *, key: tuple) -> None:
    """Coordinate a ring half again whose coordination asked for a retry,
    once its full-attention transfer has moved on."""
    state = request.rings.get(key)
    if (
        state is None
        or "kwargs" not in state
        or state["accepted"]
        or state["future"] is not None
        or state["done"]
        or time.monotonic() < state["next_attempt"]
    ):
        return
    _submit(transfer, state)


def _submit(transfer, state: dict) -> None:
    kwargs = state["kwargs"]
    state["future"] = transfer.ring.executor.submit(
        transfer._coordinate, kwargs["src_controller_address"], **kwargs
    )


# ----- lifetime ----------------------------------------------------------


def forget(transfer, room: int) -> None:
    link = transfer.ring
    if link is not None:
        link.settled = {r for r in link.settled if parse_req_id(r)[0] != room}
    side = transfer.side
    if side is not None:
        side.ring_empty = {r for r in side.ring_empty if parse_req_id(r)[0] != room}
