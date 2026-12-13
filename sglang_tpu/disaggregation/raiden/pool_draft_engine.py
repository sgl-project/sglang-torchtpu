"""A DCP decode's unsharded draft KV in a pool transfer, through its own engine.

Under decode context parallelism (dcp_size > 1), target KV pools hold widened
pages (N blocks) while speculative draft KV pools remain unsharded
(N * dcp_size token-page blocks). tpu-sync's KVCacheManager requires every
storage in one engine to hold the same number of blocks, so a DCP decode wraps
its draft KV pools in a dedicated engine (using DRAFT_PORT_OFFSET) while the
producer keeps draft pools in its own full-attention engine and registers
``draft:<req_id>`` next to ``<req_id>``.

Functions run under RaidenPoolTransfer.lock unless they say otherwise.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from types import SimpleNamespace
from typing import Any, Optional

from sglang_tpu.disaggregation.raiden.common import DRAFT_PORT_OFFSET
from sglang_tpu.disaggregation.raiden.pool_side_engine import (
    _key_req_id,
    cancel_unclaimed,
    private_native_servers,
)
from sglang_tpu.disaggregation.raiden.pool_spans import (
    DRAFT_HALF,
    DRAFT_PREFIX,
    _new_transfer_state,
    draft_req_id,
    draft_uuid,
    is_draft_pool,
    parse_req_id,
)

logger = logging.getLogger(__name__)

STORE_NAME = "pipeline-draft"


class DraftLink:
    """A DCP decode worker's draft KV engine and its work unit."""

    def __init__(
        self,
        *,
        pools: list[dict],
        tensors: list[Any],
        controller: str,
        unit_fields: dict,
        dst_units: list,
        max_blocks: int,
        slots: int,
    ):
        self.pools = pools
        self.tensors = tensors
        self.controller = controller
        self.unit_fields = unit_fields
        self.unit = SimpleNamespace(**unit_fields)
        self.dst_units = dst_units
        self.max_blocks = max_blocks
        self.slots = slots
        self.settled: set[str] = set()
        self.engine = None
        self.client = None
        self.executor: Optional[concurrent.futures.ThreadPoolExecutor] = None

    @property
    def tags(self) -> list[str]:
        return [pool["tag"] for pool in self.pools]


def split(
    pools: list[dict], tensors: list[Any]
) -> tuple[list[dict], list[Any], list[dict], list[Any]]:
    """Split non-ring draft KV pools out of full-attention pools, re-indexing
    storage_index locally for each engine."""
    is_draft = [is_draft_pool(pool["tag"]) for pool in pools]
    kinds = []
    for kept in (False, True):
        chosen = [dict(pool) for pool, d in zip(pools, is_draft) if d == kept]
        for index, pool in enumerate(chosen):
            pool["storage_index"] = index
        kinds += [chosen, [t for t, d in zip(tensors, is_draft) if d == kept]]
    return tuple(kinds)


def build(
    transfer,
    *,
    pools: list[dict],
    tensors: list[Any],
    addresses: tuple[str, str],
    max_blocks: int,
    slots: int,
) -> DraftLink:
    """Start the draft KV engine on a DCP decode worker."""
    from tpu_sync.api.torch.reshard_client import ReshardClient

    controller, dispatch = addresses
    unit_fields = transfer.unit_fields | {"job_replica_id": controller}
    link = DraftLink(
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
        max_blocks=max_blocks,
        slots=slots,
    )
    link.client = ReshardClient(controller)
    link.executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=transfer.coord_workers,
        thread_name_prefix="raiden-pipeline-draft",
    )
    with private_native_servers():
        link.engine = transfer._start_engine(
            tensors=tensors,
            max_blocks=max_blocks,
            slots=slots,
            dispatch=dispatch,
            port_offset=DRAFT_PORT_OFFSET,
        )
    link.engine.register_pools(
        pools, staging_leases=slots, staging_blocks_per_pool=[max_blocks] * len(pools)
    )
    return link


def register_unit(transfer, fingerprint: str) -> None:
    """Register the draft engine's work unit under the full-attention fingerprint."""
    link = transfer.draft
    transfer._register_unit(
        engine=link.engine,
        client=link.client,
        unit=link.unit,
        pools=link.pools,
        fingerprint=fingerprint,
    )
    logger.info(
        "Raiden pipeline draft engine ready: rank=%d slots=%d max_blocks=%d "
        "pools=%d controller=%s layout_fingerprint=%s",
        transfer.rank,
        link.slots,
        link.max_blocks,
        len(link.pools),
        link.controller,
        fingerprint,
    )


def consumer_fields(transfer) -> dict:
    """Tell the producer that this DCP decode receives draft pools on its draft engine."""
    return {} if transfer.draft is None else dict(draft_engine=True)


def register(
    transfer, *, req_id: str, uuid: int, spans: list[Any], empty: bool = False
) -> None:
    """Producer: register draft pool spans as ``draft:<req_id>`` on self.engine."""
    link = transfer.side
    sends = any(entry.spans for entry in spans)
    if not sends:
        if not empty:
            return
        spans = []
    try:
        transfer.client.register_request_blocks(
            req_id=draft_req_id(req_id),
            uuid=draft_uuid(req_id),
            unit=transfer.unit,
            block_ids=list(spans[0].block_ids) if sends else [],
            pool_spans=spans,
        )
    except Exception:
        try:
            cancel_unclaimed(transfer, req_id, uuid, registered=True)
        except Exception as error:
            logger.error(
                "Raiden pipeline rank%d: cancelling %s after its draft half "
                "failed to register also failed: %s",
                transfer.rank,
                req_id,
                error,
            )
        raise
    link.draft_registered.add(req_id)
    link.book.expect(req_id, req_id in link.registered, draft=True)
    if not sends:
        link.draft_empty.add(req_id)
        link.book.feed(req_id, DRAFT_HALF, "sent")


def complete(transfer, req_id: str) -> None:
    """Producer: complete_request_blocks for ``draft:<req_id>`` if registered."""
    link = transfer.side
    if link is None or req_id not in link.draft_registered:
        return
    if req_id in link.draft_empty:
        link.draft_empty.discard(req_id)
    else:
        transfer.client.complete_request_blocks(
            draft_req_id(req_id), draft_uuid(req_id), transfer.unit
        )
    link.draft_registered.discard(req_id)


def feed(transfer, status) -> tuple[list, list, list] | None:
    """Feed natively settled draft halves into TwinBook and strip them from status."""
    book = transfer.side.book
    mgr = transfer.manager
    kinds = ("sent", "received", "failed")
    if not transfer.producer:
        link = transfer.draft
        if link is None:
            return status
        draft_status = mgr._poll_engine_status(name=STORE_NAME, engine=link.engine)
        for kind, settled in zip(kinds, draft_status or ()):
            for t in settled:
                req_id = mgr._norm_req_id(t.req_id).removeprefix(DRAFT_PREFIX)
                _settled(transfer, req_id)
                book.feed(req_id, DRAFT_HALF, kind)
        return status
    if status is None:
        return None
    rest: tuple[list, list, list] = ([], [], [])
    for kind, settled, kept in zip(kinds, status, rest):
        for t in settled:
            req_id = mgr._norm_req_id(t.req_id)
            if req_id.startswith(DRAFT_PREFIX):
                book.feed(req_id.removeprefix(DRAFT_PREFIX), DRAFT_HALF, kind)
            else:
                kept.append(t)
    return rest


def _settled(transfer, req_id: str) -> None:
    link = transfer.draft
    link.settled.add(req_id)
    room, key = parse_req_id(req_id)
    request = transfer.receives.get(room)
    if request is None:
        return
    dkey = (
        () if key is None else (("g", key[1]) if isinstance(key, tuple) else ("p", key))
    )
    state = request.drafts.get(dkey)
    if state is not None:
        state["done"] = True
        state["armed_until"] = 0.0


def destination(
    transfer, request, *, start: int, count: int, only_tags=None
) -> dict | None:
    """Destination token-page block IDs for the draft half of [start, start+count)."""
    link = transfer.draft
    if link is None or count <= 0:
        return None
    dcp_size = max(
        (int(p.get("stripes", 1)) for p in getattr(transfer, "pools", ())),
        default=1,
    )
    draft_full = [int(p) * dcp_size + j for p in request.full for j in range(dcp_size)]
    local = draft_full[start : start + count]
    if not local:
        return None
    tags = [tag for tag in link.tags if only_tags is None or tag in only_tags]
    if not tags:
        return None
    blocks = []
    counts = []
    skips = []
    for pool in link.pools:
        if pool["tag"] not in tags:
            continue
        blocks.extend(local)
        counts.append(len(local))
        skips.append((count - len(local)) * pool["block_stride_bytes"])
    return dict(
        transfer_pool_tags=tags,
        dst_device_block_ids=blocks,
        dst_block_counts=counts,
        dst_skip_bytes=skips,
    )


def live(request, *, key: tuple) -> bool:
    state = request.drafts.get(key)
    return (
        state is not None
        and (state["accepted"] or state["future"] is not None)
        and not state["done"]
    )


def start(
    transfer, room: int, request, *, key: tuple, draft: dict | None, metas: list[dict]
) -> None:
    link = transfer.draft
    if link is None or draft is None:
        return
    req_id = _key_req_id(room, key)
    state = request.drafts.get(key)
    if state is None:
        state = request.drafts[key] = _new_transfer_state()
        state["done"] = req_id in link.settled
    if transfer.manager.attn_tp_rank != 0:
        state["accepted"] = True
        return
    if state["accepted"] or state["future"] is not None or state["done"]:
        return
    full_metas = [meta for meta in metas if meta.get("full_engine", True)]
    state["kwargs"] = dict(
        src_units=[SimpleNamespace(**meta["unit"]) for meta in full_metas],
        dst_units=link.dst_units,
        req_id=draft_req_id(req_id),
        uuid=draft_uuid(req_id),
        use_block_chunks=True,
        is_sender=True,
        dst_mem_type=transfer.hbm_mem_type,
        src_controller_address=full_metas[0]["controller"],
        dst_controller_address=link.controller,
        **draft,
    )
    _submit(transfer, state)


def resume(transfer, request, *, key: tuple) -> None:
    state = request.drafts.get(key)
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
    state["future"] = transfer.draft.executor.submit(
        transfer._coordinate, kwargs["src_controller_address"], **kwargs
    )


def forget(transfer, room: int) -> None:
    link = transfer.draft
    if link is not None:
        link.settled = {r for r in link.settled if parse_req_id(r)[0] != room}
    side = transfer.side
    if side is not None:
        side.draft_empty = {r for r in side.draft_empty if parse_req_id(r)[0] != room}


def close(transfer) -> None:
    link = transfer.draft
    if link is None:
        return
    if link.executor is not None:
        link.executor.shutdown(wait=False)
    if link.engine is not None:
        try:
            link.engine.close()
        except Exception:
            pass
