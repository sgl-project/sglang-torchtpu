"""Raiden channel of the KV offload to decode DRAM.

The offload moves pages between the HiCache host pools of a prefill rank and
the decode rank it serves, with native host-to-host reads. This is its
transport: the control messages on the manager's listener socket, the offer in
PULL_REQ, and the host reads in flight. It knows no cache; the L2 extension in
``sglang_tpu/disaggregation/decode_dram_offload`` drives it and binds the host
pool whose pages move.

- Push: VICTIM_PUSH offers registered host pages; VICTIM_ACK says whether
  the decode stored them.
- Recall: PULL_REQ names the host pages the decode offers, PREFIX_PULL asks for
  a range of them, PREFIX_READY says they are registered for the prefill's read.

A hybrid sliding-window model moves two page sets, each through its own host
pool: the full-attention KV and the last sliding window, which ends where the
full pages end. A recall takes the whole offered window or nothing.

A pair that cannot offload fails its requests with the reason instead of
running without the offload (``peer_switch_mismatch``, ``resharding_refusal``).
"""

from __future__ import annotations

import secrets
import time
from typing import (
    Any,
    Callable,
    Container,
    ContextManager,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

import msgspec
import zmq

from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    HostPageMetadata,
    discard_host_page_metadata,
)
from sglang_tpu.disaggregation.decode_dram_offload.reshard_host_store import (
    ReshardPoolLayout,
    ReshardPush,
)
from sglang_tpu.disaggregation.raiden import sender as raiden_sender
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint, logger
from sglang_tpu.disaggregation.raiden.serde import (
    PrefixPull,
    PrefixReady,
    VictimAck,
    VictimPush,
    VictimTailPush,
)
from sglang_tpu.envs import envs as tpu_envs

_SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM


class _PrefillHostPeers(Protocol):
    decode_addr: Mapping[int, Tuple[str, int]]


class DramOffloadControl(Protocol):
    """Room ownership and control transport required by the host-cache channel.

    A closed room must stay in ``_aborted`` until its accepted host reads
    settle; its native registrations cannot be recycled by a new room.
    The P/D backend supplies this control interface.
    """

    _state_lock: ContextManager[Any]
    _status_lock: ContextManager[Any]
    _prefill: _PrefillHostPeers
    _aborted: Container[int]
    request_status: Container[int]
    local_ip: str
    rank_port: int
    attn_tp_rank: int
    bootstrap_timeout: float

    @staticmethod
    def _monotonic() -> float: ...

    @staticmethod
    def _room_of(req_id: str) -> Optional[int]: ...

    @staticmethod
    def _is_room_transfer(req_id: str, room: int) -> bool: ...

    def _send_multipart_locked(self, endpoint: str, frames: List[bytes]) -> None: ...


def peer_switch_mismatch(*, decode_enabled: bool) -> Optional[str]:
    """Why this prefill cannot serve a decode: the switch is on for one role
    only."""
    mine = _SWITCH.get()
    if mine == decode_enabled:
        return None
    on, off = ("this engine", "its decode") if mine else ("its decode", "this engine")
    return (
        f"{_SWITCH.name} is on for {on} and off for {off}; "
        "set it to the same value on both roles"
    )


def resharding_refusal(
    *, decode_enabled: bool, src_attn_tp: int = 0, dst_attn_tp: int = 0
) -> Optional[str]:
    """Why a prefill refuses a decode that asks for a resharded (different
    attention TP) transfer: the switch differs between roles, or prefill
    attention TP is not a strict multiple of decode attention TP."""
    mismatch = peer_switch_mismatch(decode_enabled=decode_enabled)
    if mismatch is not None:
        return mismatch
    if not _SWITCH.get():
        return None
    if src_attn_tp > dst_attn_tp > 0 and src_attn_tp % dst_attn_tp == 0:
        return None
    return (
        f"{_SWITCH.name}=1 supports resharding only when prefill attention TP "
        f"({src_attn_tp}) is a multiple larger than decode attention TP "
        f"({dst_attn_tp}); adjust attention TP or unset {_SWITCH.name}"
    )


class PrefixRegistration(msgspec.Struct, frozen=True):
    """The decode's READY reply to a pull: where the prefill reads the full
    pages from, and the window pages of a hybrid model. ``uuid`` 0 refuses
    the pull; ``swa_uuid`` 0 registered no window."""

    uuid: int = 0
    endpoint: str = ""
    swa_uuid: int = 0
    swa_endpoint: str = ""
    page_metadata: List[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: List[bytes] = msgspec.field(default_factory=list)

    @property
    def refused(self) -> bool:
        return self.uuid == 0

    @property
    def has_window(self) -> bool:
        return self.swa_uuid != 0


class _RecallState(msgspec.Struct):
    """Prefill: one room's recall of the prefix its decode offered."""

    offered_at: float
    # The offered host page ids, until the puller takes them, and the offered
    # window pages of a hybrid model.
    blocks: Optional[List[int]]
    swa_blocks: List[int]
    # The decode's READY reply, once in.
    ready: Optional[PrefixRegistration] = None
    # Settled, pulled or not: the room may leave Bootstrapping.
    resolved: bool = False


class _OfferState(msgspec.Struct):
    """Decode: the host pages a room offers, full and window (emptied once the
    queue lets go of them), and the prefill rank that may ask for them."""

    pages: List[int]
    swa_pages: List[int]
    prefill_addr: str = ""
    advertised_via_bootstrap: bool = False
    prefill_addrs: Dict[int, str] = msgspec.field(default_factory=dict)


class ReshardPushPart(msgspec.Struct, frozen=True):
    """Decode: one prefill writer's share of an asymmetric victim push."""

    seq: int
    writer: int
    ack_endpoint: str
    blocks: List[int]
    swa_blocks: List[int]
    uuid: int
    swa_uuid: int
    address: str
    swa_address: str
    layout: ReshardPoolLayout
    swa_layout: ReshardPoolLayout
    page_metadata: List[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: List[bytes] = msgspec.field(default_factory=list)

    @classmethod
    def of(cls, push: VictimPush) -> ReshardPushPart:
        def build_layout(
            tensors: list, page_bytes: int, window: bool
        ) -> ReshardPoolLayout:
            return ReshardPoolLayout(
                writer=push.writer,
                writers=push.writers,
                tensors=tuple(
                    (str(d), tuple(int(x) for x in shape)) for d, shape in tensors
                ),
                page_bytes=page_bytes,
                window=window,
            )

        return cls(
            seq=push.seq,
            writer=push.writer,
            ack_endpoint=push.ack_endpoint,
            blocks=list(push.blocks),
            swa_blocks=list(push.swa_blocks),
            uuid=push.uuid,
            swa_uuid=push.swa_uuid,
            address=push.address,
            swa_address=push.swa_address,
            layout=build_layout(push.layout, push.page_bytes, False),
            swa_layout=build_layout(push.swa_layout, push.swa_page_bytes, True),
            page_metadata=list(push.page_metadata),
            swa_page_metadata=list(push.swa_page_metadata),
        )


class DramOffloadChannel:
    # Shares the manager's listener socket, state lock and room bookkeeping,
    # so it takes the manager itself. Built early in the manager's __init__:
    # nothing of the manager is read here.
    def __init__(self, manager: DramOffloadControl) -> None:
        self._mgr = manager
        # Host read id -> monotonic time its poll began raising on every poll;
        # past the transfer deadline the read is failed.
        self._poll_failing_since: Dict[str, float] = {}
        self._poll_deadline_s = float(
            tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()
        )
        # The HiCache host pools whose pages move, (full, sliding window or
        # None), bound by the L2 extension.
        self._host_pools: Tuple[Any, Any] = (None, None)
        self._host_metadata: Tuple[Any, Any] = (None, None)
        # This engine's native host reads by request id, as source or as
        # destination: None while the transport may still read or write the pages,
        # then whether the read succeeded. A room's reads outlive its cleanup
        # until they settle. ``_read_transfers`` has the pending ones' pools.
        self._reads: Dict[str, Optional[bool]] = {}
        self._read_transfers: Dict[str, Any] = {}
        self._recalls: Dict[int, _RecallState] = {}
        # Recall, prefill: the prompt pages each room resumes from without a
        # recall, as the ranks agreed; an offer no longer than that opens none.
        self._covered_pages: Dict[int, int] = {}
        self.filtered_offers = 0
        self._offers: Dict[int, _OfferState] = {}
        # Push, prefill: the decode's answer by seq of this prefill's open
        # pushes, None until it arrives.
        self._replies: Dict[int, Optional[bool]] = {}
        # Push, prefill: the declined tail pushes whose prefix the decode lacked.
        self._prefix_missing: set = set()
        # Push, decode: pushes received and not yet taken, by (prefill, seq).
        self._pushes: Dict[Tuple[str, int], VictimPush] = {}
        # Asymmetric attention TP (src_tp > dst_tp): pushes, pools, offers, and
        # per-room ((decode_ip, decode_port), writers, writer_index) on prefill.
        self._reshard_pushes: Dict[Tuple[str, int], ReshardPush] = {}
        self._reshard_pools: Any = None
        self._reshard_offers: Dict[int, _OfferState] = {}
        self._reshard_peers: Dict[int, Tuple[Tuple[str, int], int, int]] = {}

    @property
    def _lock(self) -> Any:
        return self._mgr._state_lock

    def message_handlers(self) -> Dict[bytes, Callable]:
        return {
            PrefixPull.TAG: self._on_prefix_pull,
            PrefixReady.TAG: self._on_prefix_ready,
            VictimPush.TAG: self._on_victim_push,
            VictimTailPush.TAG: self._on_victim_tail_push,
            VictimAck.TAG: self._on_victim_ack,
        }

    def forget_room_locked(self, room: int) -> None:
        self._recalls.pop(room, None)
        self._covered_pages.pop(room, None)
        self._offers.pop(room, None)
        self._reshard_offers.pop(room, None)
        self._reshard_peers.pop(room, None)
        for req_id in [
            req_id
            for req_id, done in self._reads.items()
            if done is not None and req_id.startswith(f"{room}#px")
        ]:
            del self._reads[req_id]

    def _send(self, *, endpoint: str, message: Any) -> bool:
        # A peer that cannot be reached costs only this recall or push; the
        # heartbeat fails the peer's rooms.
        try:
            self._mgr._send_multipart_locked(endpoint, message.to_frames())
        except zmq.ZMQError as exc:
            if exc.errno not in raiden_sender.ROOM_SCOPED_SEND_ERRNOS:
                raise
            logger.warning(
                "RaidenKVManager rank%d: %s to %s failed (errno %s): %s",
                self._mgr.attn_tp_rank,
                type(message).__name__,
                endpoint,
                exc.errno,
                exc,
            )
            return False
        return True

    # ----- native host reads, shared by recall and push -------------------------

    def bind_host_pools(
        self, full: Any, swa: Any = None, *, retain_metadata: bool = True
    ) -> None:
        with self._lock:
            self._host_pools = (full, swa)
            self._host_metadata = (
                HostPageMetadata(full, retain=retain_metadata),
                HostPageMetadata(swa, retain=retain_metadata),
            )

    def export_host_metadata(
        self, pages: List[int], *, swa: bool = False
    ) -> List[bytes]:
        return self._host_metadata[swa].export(pages) if pages else []

    def restore_host_metadata(
        self, pages: List[int], rows: List[bytes], *, swa: bool = False
    ) -> None:
        if pages or rows:
            self._host_metadata[swa].restore(pages, rows)

    def clear_host_metadata(self) -> None:
        for table in self._host_metadata:
            table.clear()

    def host_pool_geometry(self) -> Tuple[Tuple[int, int, str], ...]:
        """Logical page sizes and byte layouts of the actual host landing pools."""
        with self._lock:
            return tuple(
                (pool.page_size, pool.size_per_token, pool.layout)
                for pool in self._host_pools
                if pool is not None
            )

    def _host_transfer(self, swa: bool):
        return self._host_pools[swa].transfer

    def host_control_address(self, *, swa: bool = False) -> str:
        """Where a peer reads this engine's registered host pages from."""
        transfer = self._host_transfer(swa)
        return transfer.host_control_address(self._mgr.local_ip)

    def register_host_read(
        self, req_id: str, uuid: int, pages: List[int], *, swa: bool = False
    ) -> bool:
        """Register this engine's host ``pages`` (of its SWA pool with ``swa``)
        as the source of a peer's read. An accepted registration keeps the
        pages owned by the native read until it settles."""
        with self._lock:
            return self._register_host_read_locked(req_id, uuid, pages, swa=swa)

    def _register_host_read_locked(
        self, req_id: str, uuid: int, pages: List[int], *, swa: bool = False
    ) -> bool:
        transfer = self._host_transfer(swa)
        try:
            transfer.register_read(req_id, uuid, pages)
        except Exception as exc:  # noqa: BLE001 - the caller declines the transfer
            logger.warning("Cannot register host read %s: %s", req_id, exc)
            return False
        self._reads[req_id] = None
        self._read_transfers[req_id] = transfer
        return True

    def start_host_read(
        self,
        req_id: str,
        uuid: int,
        endpoint: str,
        remote: List[int],
        local: List[int],
        *,
        swa: bool = False,
    ) -> bool:
        """Read a peer's registered host pages into this engine's host pages
        (of its SWA pool with ``swa``)."""
        pool = self._host_pools[swa]
        return self._start_read(
            req_id,
            uuid,
            endpoint,
            remote,
            local,
            self._host_transfer(swa),
            discard_metadata=lambda: discard_host_page_metadata(pool, local),
        )

    def _start_read(
        self,
        req_id: str,
        uuid: int,
        endpoint: str,
        remote: List[int],
        local: List[int],
        transfer: Any,
        *,
        discard_metadata: Optional[Callable[[], None]] = None,
    ) -> bool:
        with self._lock:
            if self._mgr._room_of(req_id) in self._mgr._aborted:
                return False
            try:
                if discard_metadata is not None:
                    discard_metadata()
                transfer.start_read(req_id, uuid, endpoint, remote, local)
            except Exception as exc:  # noqa: BLE001 - the caller gives the read up
                logger.warning("Cannot start host read %s: %s", req_id, exc)
                return False
            self._reads[req_id] = None
            self._read_transfers[req_id] = transfer
            return True

    def cancel_unposted_sources(self, req_ids: Sequence[str]) -> None:
        """An optional fast path for a declined push. Raiden registrations drain
        through their native completion or transfer deadline."""
        return

    def bind_reshard_pools(self, pools: Any) -> None:
        with self._lock:
            self._reshard_pools = pools

    def start_reshard_read(
        self,
        req_id: str,
        uuid: int,
        endpoint: str,
        remote: List[int],
        local: List[int],
        *,
        writer: int,
        swa: bool = False,
    ) -> bool:
        """Read a prefill writer's registered host pages into this decode rank's
        matching writer pool."""
        pools = self._reshard_pools
        discard = (
            (lambda: pools.discard_metadata(local, writer=writer, swa=swa))
            if hasattr(pools, "discard_metadata")
            else None
        )
        return self._start_read(
            req_id,
            uuid,
            endpoint,
            remote,
            local,
            pools.transfer(writer, swa=swa),
            discard_metadata=discard,
        )

    def poll_host_reads(self, req_ids: Sequence[str]) -> Optional[bool]:
        """None while the transport may still read or write any of the reads' pages,
        then whether all succeeded. A read whose record is gone did not."""
        with self._lock:
            results = [self._reads.get(req_id, False) for req_id in req_ids]
        return None if None in results else all(results)

    def forget_host_reads(self, req_ids: Sequence[str]) -> None:
        with self._lock:
            for req_id in req_ids:
                if self._reads.get(req_id) is not None:
                    del self._reads[req_id]

    def host_read_pending_locked(self, room: int) -> bool:
        return any(
            done is None and self._mgr._is_room_transfer(req_id, room)
            for req_id, done in self._reads.items()
        )

    def pending_host_reads_locked(self) -> List[str]:
        return [req_id for req_id, done in self._reads.items() if done is None]

    def drain_host_reads(self) -> None:
        # HiCache's wrapper is the sole native-report owner; it caches reports
        # for push and recall alike. Never poll its manager directly.
        with self._lock:
            pending = self.pending_host_reads_locked()
            if not pending:
                return
            with self._mgr._status_lock:
                live_rooms = set(self._mgr.request_status)
            for req_id in pending:
                transfer = self._read_transfers[req_id]
                try:
                    status = transfer.poll_transfer(req_id)
                except Exception as exc:
                    status = self._poll_kept_failing(req_id, exc)
                    if status is None:
                        continue
                else:
                    self._poll_failing_since.pop(req_id, None)
                if status is None:
                    continue
                transfer.forget_transfer(req_id)
                del self._read_transfers[req_id]
                room = self._mgr._room_of(req_id)
                if room is not None and (status == "sent" or room not in live_rooms):
                    # Nobody asks for the outcome of a recall's source or of a
                    # cleared room; a failed read fails neither role's room.
                    del self._reads[req_id]
                else:
                    self._reads[req_id] = status != "failed"

    def _poll_kept_failing(self, req_id: str, exc: Exception) -> Optional[str]:
        """A poll that has raised for longer than the transfer deadline fails
        the read, so its pages are released like any failed read; until then
        the first failure is logged and the read stays pending."""
        now = self._mgr._monotonic()
        since = self._poll_failing_since.setdefault(req_id, now)
        if now - since > self._poll_deadline_s:
            del self._poll_failing_since[req_id]
            logger.error(
                "Host read %s: poll has raised for %.0fs, past the %.0fs transfer "
                "deadline; the read is failed (%s)",
                req_id,
                now - since,
                self._poll_deadline_s,
                exc,
            )
            return "failed"
        if since == now:
            logger.warning("Cannot poll host read %s: %s", req_id, exc)
        return None

    # ----- recall, prefill side (prefill_dram_prefix_puller.PrefillDramPrefixPuller) --------------

    @staticmethod
    def prefix_req_id(room: int, *, swa: bool = False) -> str:
        # Shaped like a chunk id so the manager's room bookkeeping covers it.
        return f"{room}#pxs" if swa else f"{room}#px"

    def accept_prefix_offer_locked(
        self, room: int, blocks: List[int], swa_blocks: List[int]
    ) -> None:
        if not blocks or room in self._recalls:
            return
        covered = self._covered_pages.get(room)
        if covered is not None and len(blocks) <= covered:
            # The prefill resumes at least this deep from its own cache: open no
            # recall, so the offer cannot hold the room in Bootstrapping.
            self.filtered_offers += 1
            return
        self._recalls[room] = _RecallState(
            offered_at=time.time(), blocks=list(blocks), swa_blocks=list(swa_blocks)
        )

    def note_covered_prefix(self, room: int, pages: int) -> None:
        """Record the prompt pages ``room`` resumes from without a recall, as
        every rank agreed (prefill_dram_prefix_puller.PrefillDramPrefixPuller)."""
        with self._lock:
            self._covered_pages[room] = pages

    def forget_covered_prefix(self, room: int) -> None:
        with self._lock:
            self._covered_pages.pop(room, None)

    def prefix_pull_open_locked(self, room: int) -> bool:
        """Whether the room must stay in Bootstrapping: the decode offered pages
        and the puller has not settled the recall. A recall that makes no
        progress for the bootstrap timeout is given up on."""
        recall = self._recalls.get(room)
        if recall is None or recall.resolved:
            return False
        if time.time() - recall.offered_at > self._mgr.bootstrap_timeout:
            logger.warning(
                "RaidenKVManager rank%d room %s: decode prefix pull did not "
                "settle in %.0fs, computing the prompt instead",
                self._mgr.attn_tp_rank,
                room,
                self._mgr.bootstrap_timeout,
            )
            recall.resolved = True
            return False
        return True

    def prefix_ready(self, room: int) -> Optional[PrefixRegistration]:
        """The decode's READY reply to the room's pull, if in."""
        with self._lock:
            recall = self._recalls.get(room)
            if recall is None or recall.resolved:
                return None
            return recall.ready

    def take_prefix_offer(self, room: int) -> Optional[Tuple[List[int], List[int]]]:
        """The host page ids the decode offered, full and window, handed out
        once."""
        with self._lock:
            recall = self._recalls.get(room)
            if recall is None or recall.resolved or recall.blocks is None:
                return None
            blocks, recall.blocks = recall.blocks, None
            return blocks, recall.swa_blocks

    def resolve_prefix_pull(self, room: int) -> None:
        """The recall is settled, pulled or not; the room may leave Bootstrapping."""
        with self._lock:
            recall = self._recalls.get(room)
            if recall is not None:
                recall.resolved = True

    def accept_reshard_req_locked(
        self,
        room: int,
        *,
        decode_ip: str,
        decode_port: int,
        dst_attn_tp: int,
        blocks: List[int],
        swa_blocks: List[int],
    ) -> None:
        """Record the asymmetric decode peer and offered reshard prefix for ``room``."""
        src_tp = int(getattr(self._mgr, "attn_tp_size", 1))
        writers = max(1, src_tp // max(1, dst_attn_tp))
        writer = int(self._mgr.attn_tp_rank) % writers
        self._reshard_peers[room] = ((decode_ip, decode_port), writers, writer)
        self.accept_prefix_offer_locked(room, blocks, swa_blocks)

    def ask_prefix_pull(self, room: int, first_page: int, num_pages: int) -> bool:
        """Ask the decode to register offered pages [first_page, +num_pages)."""
        with self._lock:
            if room in self._mgr._aborted:
                return False
            addr = self._mgr._prefill.decode_addr.get(room)
            writer = -1
            if addr is None:
                peer = self._reshard_peers.get(room)
                if peer is not None:
                    addr, _, writer = peer
            if addr is None:
                return False
        return self._send(
            endpoint=_tcp_endpoint(ip=addr[0], port=addr[1]),
            message=PrefixPull(
                room=room,
                first_page=first_page,
                num_pages=num_pages,
                writer=writer,
            ),
        )

    def _on_prefix_ready(self, msg: List[bytes]) -> None:
        ready = PrefixReady.from_frames(msg)
        with self._lock:
            # A late reply to a cleared room is dropped.
            recall = self._recalls.get(ready.room)
            if recall is not None and ready.room not in self._mgr._aborted:
                recall.ready = PrefixRegistration(
                    uuid=ready.uuid,
                    endpoint=ready.endpoint,
                    swa_uuid=ready.swa_uuid,
                    swa_endpoint=ready.swa_endpoint,
                    page_metadata=ready.page_metadata,
                    swa_page_metadata=ready.swa_page_metadata,
                )

    # ----- recall, decode side (decode_dram_prefix_offerer.DecodeDramPrefixOfferer) ---------------

    def offer_resident_prefix(
        self, room: int, page_ids: List[int], swa_page_ids: Sequence[int] = ()
    ) -> None:
        """Offer the host pages of the room's held prefix for recall, with the
        window pages that end where they end on a hybrid model. Called before
        the room's PULL_REQ is sent, which names them to the prefill."""
        with self._lock:
            if page_ids and room not in self._mgr._aborted:
                self._offers[room] = _OfferState(
                    pages=[int(x) for x in page_ids],
                    swa_pages=[int(x) for x in swa_page_ids],
                )

    def offer_reshard_prefix(
        self, room: int, page_ids: Sequence[int], swa_page_ids: Sequence[int] = ()
    ) -> None:
        """Offer page ids out of this decode rank's reshard-layout store."""
        with self._lock:
            if page_ids and room not in self._mgr._aborted:
                self._reshard_offers[room] = _OfferState(
                    pages=[int(x) for x in page_ids],
                    swa_pages=[int(x) for x in swa_page_ids],
                )

    def offered_reshard_blocks_locked(
        self, room: int, bootstrap_infos: List[dict]
    ) -> Tuple[List[int], List[int]]:
        """Page ids offered in RESHARD_REQ; records each writer's prefill endpoint."""
        offer = self._reshard_offers.get(room)
        if offer is None:
            return [], []
        offer.prefill_addrs = {
            writer: _tcp_endpoint(ip=info["rank_ip"], port=info["rank_port"])
            for writer, info in enumerate(bootstrap_infos)
        }
        return offer.pages, offer.swa_pages

    def release_prefix_offer(self, room: int) -> None:
        # A late PREFIX_PULL must not register pages the queue relinquished;
        # it is still answered, with a refusal.
        with self._lock:
            for offer in (self._offers.get(room), self._reshard_offers.get(room)):
                if offer is not None:
                    offer.pages = offer.swa_pages = []

    def resident_prefix(self, room: int) -> Tuple[List[int], List[int]]:
        """Snapshot the pages for a separate bootstrap handshake.

        Pulls for this offer wait until the transport binds its reply endpoint.
        """
        with self._lock:
            offer = self._offers.get(room)
            if offer is None:
                return [], []
            offer.advertised_via_bootstrap = True
            return list(offer.pages), list(offer.swa_pages)

    def set_prefill_endpoint(self, room: int, endpoint: str) -> None:
        """Bind the return address after the P/D peer acknowledges the offer."""
        with self._lock:
            offer = self._offers.get(room)
            if offer is not None:
                offer.prefill_addr = endpoint

    def host_prefix_pending(self, room: int) -> bool:
        with self._lock:
            return self.host_read_pending_locked(room)

    def offered_blocks_locked(
        self, room: int, bootstrap_infos: List[dict]
    ) -> Tuple[List[int], List[int]]:
        """The host pages the room's PULL_REQ offers, full and window; records
        the prefill rank that may ask for them."""
        offer = self._offers.get(room)
        if offer is None:
            return [], []
        offer.prefill_addr = _tcp_endpoint(
            ip=bootstrap_infos[0]["rank_ip"], port=bootstrap_infos[0]["rank_port"]
        )
        return offer.pages, offer.swa_pages

    def _on_prefix_pull(self, msg: List[bytes]) -> None:
        # Any refusal answers with uuid 0, so the prefill computes the prompt
        # at once; a prefix read never fails the decode's own room.
        req = PrefixPull.from_frames(msg)
        if req.writer >= 0:
            self._on_reshard_prefix_pull(req)
            return
        room = req.room
        registration = PrefixRegistration()
        with self._lock:
            offer = self._offers.get(room)
            # Some transports bind the reply address after advertising the pages.
            if offer is None or (
                offer.advertised_via_bootstrap and not offer.prefill_addr
            ):
                return
            wanted = offer.pages[req.first_page : req.first_page + req.num_pages]
            if room in self._mgr._aborted or len(wanted) != req.num_pages:
                logger.warning(
                    "RaidenKVManager rank%d room %s: PREFIX_PULL for pages [%d, %d) "
                    "of %d offered cannot be served, refusing",
                    self._mgr.attn_tp_rank,
                    room,
                    req.first_page,
                    req.first_page + req.num_pages,
                    len(offer.pages),
                )
            else:
                registration = self._register_pull_locked(room, wanted, offer.swa_pages)
        self._send(
            endpoint=offer.prefill_addr,
            message=PrefixReady(
                room=room,
                uuid=registration.uuid,
                endpoint=registration.endpoint,
                swa_uuid=registration.swa_uuid,
                swa_endpoint=registration.swa_endpoint,
                page_metadata=registration.page_metadata,
                swa_page_metadata=registration.swa_page_metadata,
            ),
        )

    def _register_pull_locked(
        self, room: int, pages: List[int], swa_pages: List[int]
    ) -> PrefixRegistration:
        """Register the pulled ``pages``, and the offered window with them, as
        the sources of the prefill's reads; a refusal if either registration
        fails. The prefill reads from the host pools' own control endpoints."""
        # Independent prefills share a decoder's native UUID map; zero means
        # no transfer, as in _announce_chunk.
        try:
            metadata = self.export_host_metadata(pages)
            swa_metadata = self.export_host_metadata(swa_pages, swa=True)
        except Exception:  # noqa: BLE001 - refuse the recall without registering reads
            logger.exception("Cannot export prefix host metadata for room %s", room)
            return PrefixRegistration()
        uuid = secrets.randbelow((1 << 63) - 1) + 1
        if not self._register_host_read_locked(self.prefix_req_id(room), uuid, pages):
            return PrefixRegistration()
        if not swa_pages:
            return PrefixRegistration(
                uuid=uuid,
                endpoint=self.host_control_address(),
                page_metadata=metadata,
            )
        # The full pages' registration stays owned by its native read when the
        # window's is refused: raiden cannot withdraw it.
        swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
        if not self._register_host_read_locked(
            self.prefix_req_id(room, swa=True), swa_uuid, swa_pages, swa=True
        ):
            return PrefixRegistration()
        return PrefixRegistration(
            uuid=uuid,
            endpoint=self.host_control_address(),
            swa_uuid=swa_uuid,
            swa_endpoint=self.host_control_address(swa=True),
            page_metadata=metadata,
            swa_page_metadata=swa_metadata,
        )

    @staticmethod
    def reshard_prefix_req_id(room: int, writer: int, *, swa: bool = False) -> str:
        return f"{room}#px{'s' * swa}.w{writer}"

    def _on_reshard_prefix_pull(self, req: PrefixPull) -> None:
        room, writer = req.room, req.writer
        registration = PrefixRegistration()
        with self._lock:
            offer = self._reshard_offers.get(room)
            if offer is None:
                return
            reply_endpoint = offer.prefill_addrs.get(writer)
            if reply_endpoint is None:
                return
            wanted = offer.pages[req.first_page : req.first_page + req.num_pages]
            if room in self._mgr._aborted or len(wanted) != req.num_pages:
                logger.warning(
                    "RaidenKVManager rank%d room %s: writer %d PREFIX_PULL for "
                    "pages [%d, %d) of %d offered cannot be served, refusing",
                    self._mgr.attn_tp_rank,
                    room,
                    writer,
                    req.first_page,
                    req.first_page + req.num_pages,
                    len(offer.pages),
                )
            else:
                registration = self._register_reshard_pull_locked(
                    room, writer, wanted, offer.swa_pages
                )
        self._send(
            endpoint=reply_endpoint,
            message=PrefixReady(
                room=room,
                uuid=registration.uuid,
                endpoint=registration.endpoint,
                swa_uuid=registration.swa_uuid,
                swa_endpoint=registration.swa_endpoint,
                page_metadata=registration.page_metadata,
                swa_page_metadata=registration.swa_page_metadata,
            ),
        )

    def _register_reshard_pull_locked(
        self, room: int, writer: int, pages: List[int], swa_pages: List[int]
    ) -> PrefixRegistration:
        pools = self._reshard_pools
        if pools is None or not pools.has(writer):
            return PrefixRegistration()
        if swa_pages and not pools.has(writer, swa=True):
            return PrefixRegistration()
        try:
            metadata = (
                pools.export_metadata(writer, pages, swa=False)
                if hasattr(pools, "export_metadata")
                else []
            )
            swa_metadata = (
                pools.export_metadata(writer, swa_pages, swa=True)
                if swa_pages and hasattr(pools, "export_metadata")
                else []
            )
        except Exception:  # noqa: BLE001 - refuse the recall without registering reads
            logger.exception(
                "Cannot export reshard prefix host metadata for room %s writer %d",
                room,
                writer,
            )
            return PrefixRegistration()
        uuid = secrets.randbelow((1 << 63) - 1) + 1
        transfer = pools.transfer(writer, swa=False)
        req_id = self.reshard_prefix_req_id(room, writer, swa=False)
        try:
            transfer.register_read(req_id, uuid, pages)
        except Exception as exc:  # noqa: BLE001 - prefill computes instead
            logger.warning("Cannot register reshard host read %s: %s", req_id, exc)
            return PrefixRegistration()
        self._reads[req_id] = None
        self._read_transfers[req_id] = transfer
        endpoint = transfer.host_control_address(self._mgr.local_ip)
        if not swa_pages:
            return PrefixRegistration(
                uuid=uuid,
                endpoint=endpoint,
                page_metadata=metadata,
            )
        if not pools.has(writer, swa=True):
            return PrefixRegistration()
        swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
        while swa_uuid == uuid:
            swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
        swa_transfer = pools.transfer(writer, swa=True)
        swa_req_id = self.reshard_prefix_req_id(room, writer, swa=True)
        try:
            swa_transfer.register_read(swa_req_id, swa_uuid, swa_pages)
        except Exception as exc:  # noqa: BLE001 - prefill computes instead
            logger.warning("Cannot register reshard host read %s: %s", swa_req_id, exc)
            return PrefixRegistration()
        self._reads[swa_req_id] = None
        self._read_transfers[swa_req_id] = swa_transfer
        return PrefixRegistration(
            uuid=uuid,
            endpoint=endpoint,
            swa_uuid=swa_uuid,
            swa_endpoint=swa_transfer.host_control_address(self._mgr.local_ip),
            page_metadata=metadata,
            swa_page_metadata=swa_metadata,
        )

    # ----- push (prefill_dram_victim_pusher.py, decode_dram_victim_receiver.py) ------------------------

    def decode_peer(self, room: int) -> Optional[Tuple[str, int]]:
        """(ip, port) of the decode rank whose PULL_REQ or RESHARD_REQ named the room."""
        with self._lock:
            addr = self._mgr._prefill.decode_addr.get(room)
            if addr is not None:
                return addr
            peer = self._reshard_peers.get(room)
            return None if peer is None else peer[0]

    def reshard_route(self, room: int) -> Optional[Tuple[int, int]]:
        """(writers, writer_index) when ``room`` serves a resharded decode, else None."""
        with self._lock:
            peer = self._reshard_peers.get(room)
            return None if peer is None else (peer[1], peer[2])

    def send_reshard_victim_push(
        self,
        *,
        decode: Tuple[str, int],
        prefill: str,
        seq: int,
        writer: int,
        writers: int,
        tokens: List[int],
        blocks: List[int],
        uuid: int,
        extra_key: Optional[str],
        cache_salt: Optional[str],
        window_pages: int,
        layout: ReshardPoolLayout,
        swa_layout: Optional[ReshardPoolLayout] = None,
        swa_blocks: Sequence[int] = (),
        swa_uuid: int = 0,
        page_metadata: Sequence[bytes] = (),
        swa_page_metadata: Sequence[bytes] = (),
    ) -> bool:
        """Offer this prefill writer's registered host pages to its decode rank."""
        with self._lock:
            self._replies[seq] = None

        def wire(pool_layout: Optional[ReshardPoolLayout]) -> list:
            return [
                [d, list(shape)]
                for d, shape in (pool_layout.tensors if pool_layout else ())
            ]

        return self._send(
            endpoint=_tcp_endpoint(ip=decode[0], port=decode[1]),
            message=VictimPush(
                prefill=prefill,
                seq=seq,
                ack_endpoint=_tcp_endpoint(
                    ip=self._mgr.local_ip, port=self._mgr.rank_port
                ),
                tokens=list(tokens) if writer == 0 else [],
                blocks=list(blocks),
                uuid=uuid,
                address=self.host_control_address(),
                swa_blocks=list(swa_blocks),
                swa_uuid=swa_uuid,
                swa_address=self.host_control_address(swa=True) if swa_blocks else "",
                extra_key=extra_key,
                cache_salt=cache_salt,
                page_metadata=list(page_metadata),
                swa_page_metadata=list(swa_page_metadata),
                writer=writer,
                writers=writers,
                window_pages=window_pages,
                layout=wire(layout),
                page_bytes=layout.page_bytes,
                swa_layout=wire(swa_layout),
                swa_page_bytes=swa_layout.page_bytes if swa_layout else 0,
            ),
        )

    def send_victim_push(
        self,
        *,
        decode: Tuple[str, int],
        prefill: str,
        seq: int,
        tokens: List[int],
        blocks: List[int],
        uuid: int,
        extra_key: Optional[str],
        cache_salt: Optional[str],
        swa_blocks: Sequence[int] = (),
        swa_uuid: int = 0,
        page_metadata: Sequence[bytes] = (),
        swa_page_metadata: Sequence[bytes] = (),
        first_page: int = 0,
    ) -> bool:
        """Offer registered host pages for decode to pull into its host pools;
        with ``first_page``, only those after the decode's held prefix (a
        VictimTailPush). A message that cannot be sent is a declined push."""
        with self._lock:
            self._replies[seq] = None
        message_type = VictimTailPush if first_page else VictimPush
        return self._send(
            endpoint=_tcp_endpoint(ip=decode[0], port=decode[1]),
            message=message_type(
                prefill=prefill,
                seq=seq,
                ack_endpoint=_tcp_endpoint(
                    ip=self._mgr.local_ip, port=self._mgr.rank_port
                ),
                tokens=tokens,
                blocks=blocks,
                uuid=uuid,
                address=self.host_control_address(),
                swa_blocks=list(swa_blocks),
                swa_uuid=swa_uuid if swa_blocks else 0,
                swa_address=self.host_control_address(swa=True) if swa_blocks else "",
                extra_key=extra_key,
                cache_salt=cache_salt,
                page_metadata=list(page_metadata),
                swa_page_metadata=list(swa_page_metadata),
                first_page=first_page,
            ),
        )

    def victim_reply(self, seq: int) -> Optional[bool]:
        """Whether the decode stored push ``seq``; None until it answers."""
        with self._lock:
            return self._replies.get(seq)

    def victim_prefix_missing(self, seq: int) -> bool:
        """Whether the decode declined tail push ``seq`` for a missing prefix."""
        with self._lock:
            return seq in self._prefix_missing

    def forget_victim(self, seq: int) -> None:
        with self._lock:
            self._replies.pop(seq, None)
            self._prefix_missing.discard(seq)

    def _on_victim_ack(self, msg: List[bytes]) -> None:
        ack = VictimAck.from_frames(msg)
        with self._lock:
            # A late answer to a push that already settled is dropped.
            if ack.seq in self._replies:
                self._replies[ack.seq] = ack.stored
                if ack.prefix_missing:
                    self._prefix_missing.add(ack.seq)

    def _on_victim_push(self, msg: List[bytes]) -> None:
        push = VictimPush.from_frames(msg)
        with self._lock:
            if push.writers <= 1:
                self._pushes[(push.prefill, push.seq)] = push
                return
            entry = self._reshard_pushes.setdefault(
                (push.prefill, push.seq), ReshardPush()
            )
            if push.tokens:
                entry.header = push
            if push.uuid and push.writer >= 0:
                entry.parts[push.writer] = ReshardPushPart.of(push)

    def received_reshard_pushes(self) -> Dict[Tuple[str, int], ReshardPush]:
        with self._lock:
            return dict(self._reshard_pushes)

    def take_reshard_push(self, key: Tuple[str, int]) -> Optional[ReshardPush]:
        with self._lock:
            return self._reshard_pushes.pop(key, None)

    def _on_victim_tail_push(self, msg: List[bytes]) -> None:
        push = VictimTailPush.from_frames(msg)
        with self._lock:
            self._pushes[(push.prefill, push.seq)] = push

    def received_pushes(self) -> Dict[Tuple[str, int], VictimPush]:
        """Pushes received and not yet taken."""
        with self._lock:
            return dict(self._pushes)

    def take_push(self, key: Tuple[str, int]) -> Optional[VictimPush]:
        with self._lock:
            return self._pushes.pop(key, None)

    def send_victim_ack(
        self, *, endpoint: str, seq: int, stored: bool, prefix_missing: bool = False
    ) -> None:
        """Tell the prefill rank whether its push was stored, and for a
        declined tail push whether its prefix was missing here. A lost answer
        lets the push time out there as declined."""
        self._send(
            endpoint=endpoint,
            message=VictimAck(seq=seq, stored=stored, prefix_missing=prefix_missing),
        )
