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
  a range of them, PREFIX_READY says they are registered for the prefill's read;
  PREFIX_DROP says the prefill gave the recall up and starts no read of them.

A hybrid sliding-window model moves two page sets, each through its own host
pool: the full-attention KV and the last sliding window, which ends where the
full pages end. A recall takes the whole offered window or nothing.

A windowed speculative draft (every draft layer is a sliding-window layer,
its KV a HiCache DRAFT_SWA sidecar of the target's window) adds a third page
set: the draft's window. The sidecar host pool is addressed by the window's
host page ids, so it moves for the same page ids as the window, through its
own host pool, and settles with it: a window without its draft window is not
used. Both roles must move it or neither (``draft_window_mismatch``).

A pipeline-parallel prefill's stages hold other block layouts than a
tensor-parallel decode rank. Such a decode keeps each stage's pages in a pool
of that stage's layout (``bind_stage_pools``): a stage pushes to and pulls
from the rank that hosts its pool, with the same messages marked by stage.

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

from sglang_tpu.disaggregation.decode_dram_offload.decode_stage_branches import (
    StagePush,
)
from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    HostPageMetadata,
    discard_host_page_metadata,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    StagePoolLayout,
    hosting_rank,
    pack_tokens,
    unpack_tokens,
)
from sglang_tpu.disaggregation.raiden import sender as raiden_sender
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint, logger
from sglang_tpu.disaggregation.raiden.serde import (
    PrefixDrop,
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
    # None on a decode.
    _prefill: Optional[_PrefillHostPeers]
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


def resharding_refusal(*, decode_enabled: bool) -> Optional[str]:
    """Why a prefill refuses a decode that asks for a resharded (different
    attention TP) transfer: the switch is on here, or on the decode only (it
    would then run without the offload and never say so); None otherwise."""
    if not _SWITCH.get():
        return peer_switch_mismatch(decode_enabled=decode_enabled)
    return (
        f"{_SWITCH.name}=1 does not support resharding: the decode "
        "runs at a different attention TP size than this prefill; use equal "
        f"attention TP on both roles or unset {_SWITCH.name}"
    )


class PrefixRegistration(msgspec.Struct, frozen=True):
    """The decode's READY reply to a pull: where the prefill reads the full
    pages from, and the window pages of a hybrid model. ``uuid`` 0 refuses
    the pull; ``swa_uuid`` 0 registered no window; ``draft_swa_uuid`` 0
    registered no draft window."""

    uuid: int = 0
    endpoint: str = ""
    swa_uuid: int = 0
    swa_endpoint: str = ""
    page_metadata: List[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: List[bytes] = msgspec.field(default_factory=list)
    draft_swa_uuid: int = 0
    # Draft sidecars of a pipeline stage, under the same UUIDs and page ids.
    draft_endpoint: str = ""
    draft_swa_endpoint: str = ""

    @property
    def refused(self) -> bool:
        return self.uuid == 0

    @property
    def has_window(self) -> bool:
        return self.swa_uuid != 0

    @property
    def has_draft_window(self) -> bool:
        return self.draft_swa_uuid != 0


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


class StagePushPart(msgspec.Struct, frozen=True):
    """Decode: one stage's share of a pushed branch, as the receiver reads it."""

    seq: int
    stage: int
    ack_endpoint: str
    blocks: List[int]
    swa_blocks: List[int]
    uuid: int
    address: str
    swa_address: str
    layout: StagePoolLayout
    swa_layout: StagePoolLayout
    # The stage's draft sidecars, None on a stage without draft layers.
    draft_address: str = ""
    draft_layout: Optional[StagePoolLayout] = None
    draft_swa_address: str = ""
    draft_swa_layout: Optional[StagePoolLayout] = None
    # The pages each window of ``swa_blocks`` ends after; () for one window,
    # at the end.
    window_ends: Tuple[int, ...] = ()

    @classmethod
    def of(cls, push: VictimPush) -> StagePushPart:
        def layout(tensors: list, page_bytes: int, window: bool) -> StagePoolLayout:
            return StagePoolLayout(
                stage=push.stage,
                stages=push.stages,
                tensors=tuple(
                    (str(d), tuple(int(x) for x in shape)) for d, shape in tensors
                ),
                page_bytes=page_bytes,
                window=window,
            )

        return cls(
            seq=push.seq,
            stage=push.stage,
            ack_endpoint=push.ack_endpoint,
            blocks=list(push.blocks),
            swa_blocks=list(push.swa_blocks),
            window_ends=tuple(push.window_ends),
            uuid=push.uuid,
            address=push.address,
            swa_address=push.swa_address,
            layout=layout(push.layout, push.page_bytes, False),
            swa_layout=layout(push.swa_layout, push.swa_page_bytes, True),
            draft_address=push.draft_address,
            draft_layout=(
                layout(push.draft_layout, push.draft_page_bytes, False)
                if push.draft_address
                else None
            ),
            draft_swa_address=push.draft_swa_address,
            draft_swa_layout=(
                layout(push.draft_swa_layout, push.draft_swa_page_bytes, True)
                if push.draft_swa_address
                else None
            ),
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
        # None, the draft's window sidecar or None), bound by the L2
        # extension. The sidecar is addressed by the window's page ids and
        # carries no page metadata of its own.
        self._host_pools: Tuple[Any, Any, Any] = (None, None, None)
        self._host_metadata: Tuple[Any, Any] = (None, None)
        # Set once the L2 extension bound the pools: only then does this
        # engine know whether it moves a draft window.
        self._host_pools_bound = False
        # A pipeline stage's sidecar of a draft's full-attention KV, addressed
        # by the page ids of the full pool.
        self._draft_full_pool: Any = None
        # This engine's native host reads by request id, as source or as
        # destination: None while the transport may still read or write the pages,
        # then whether the read succeeded. A room's reads outlive its cleanup
        # until they settle. ``_read_transfers`` has the pending ones' pools.
        self._reads: Dict[str, Optional[bool]] = {}
        self._read_transfers: Dict[str, Any] = {}
        self._recalls: Dict[int, _RecallState] = {}
        # Recall, prefill: the prompt pages each room resumes from without a
        # recall, as the ranks agreed (the same on every stage of a pipeline);
        # an offer no longer than that opens none.
        self._covered_pages: Dict[int, int] = {}
        # Pipeline stage: the rooms whose offer was dropped as covered. Every
        # other decode rank names the same offer in its own request, some
        # after the room left bootstrap and its coverage was forgotten: those
        # are dropped too, uncounted.
        self._declined_offers: set = set()
        self.filtered_offers = 0
        self._offers: Dict[int, _OfferState] = {}
        # Push, prefill: the decode's answer by seq of this prefill's open
        # pushes, None until it arrives.
        self._replies: Dict[int, Optional[bool]] = {}
        # Push, prefill: the declined tail pushes whose prefix the decode lacked.
        self._prefix_missing: set = set()
        # Push, decode: pushes received and not yet taken, by (prefill, seq).
        self._pushes: Dict[Tuple[str, int], VictimPush] = {}
        # A pipeline-parallel prefill's pushes, by (prefill, seq), and the
        # pools in its stages' layouts (decode_stage_branches.StagePoolSet).
        self._stage_pushes: Dict[Tuple[str, int], StagePush] = {}
        self._stage_pools: Any = None
        # Decode: the page ids a room offers out of the stage pools.
        self._stage_offers: Dict[int, _OfferState] = {}
        # Pipeline stage: the decode ranks that asked for a room's KV, as
        # (ranks of the decode, {rank: endpoint}); a push goes to them.
        self._stage_peers: Dict[int, Tuple[int, Dict[int, str]]] = {}

    @property
    def _lock(self) -> Any:
        return self._mgr._state_lock

    def message_handlers(self) -> Dict[bytes, Callable]:
        return {
            PrefixPull.TAG: self._on_prefix_pull,
            PrefixReady.TAG: self._on_prefix_ready,
            PrefixDrop.TAG: self._on_prefix_drop,
            VictimPush.TAG: self._on_victim_push,
            VictimTailPush.TAG: self._on_victim_tail_push,
            VictimAck.TAG: self._on_victim_ack,
        }

    def forget_room_locked(self, room: int) -> None:
        self._recalls.pop(room, None)
        self._covered_pages.pop(room, None)
        self._declined_offers.discard(room)
        self._offers.pop(room, None)
        self._stage_offers.pop(room, None)
        # A leaf's route keeps its own reference to the peers.
        self._stage_peers.pop(room, None)
        for req_id in [
            req_id
            for req_id, done in self._reads.items()
            if done is not None and self._is_prefix_read(req_id, room)
        ]:
            del self._reads[req_id]

    def _is_prefix_read(self, req_id: str, room: int) -> bool:
        return req_id.startswith(f"{room}#px")

    def _send(self, *, endpoint: str, message: Any) -> bool:
        return self._send_frames(
            endpoint, message.to_frames(), what=type(message).__name__
        )

    def _send_frames(self, endpoint: str, frames: List[bytes], *, what: str) -> bool:
        # A peer that cannot be reached costs only this recall or push; the
        # heartbeat fails the peer's rooms.
        try:
            self._mgr._send_multipart_locked(endpoint, frames)
        except zmq.ZMQError as exc:
            if exc.errno not in raiden_sender.ROOM_SCOPED_SEND_ERRNOS:
                raise
            logger.warning(
                "RaidenKVManager rank%d: %s to %s failed (errno %s): %s",
                self._mgr.attn_tp_rank,
                what,
                endpoint,
                exc.errno,
                exc,
            )
            return False
        return True

    # ----- native host reads, shared by recall and push -------------------------

    def bind_host_pools(
        self,
        full: Any,
        swa: Any = None,
        draft_swa: Any = None,
        *,
        draft_full: Any = None,
        retain_metadata: bool = True,
    ) -> None:
        """Bind the host pools whose pages move. ``draft_swa`` is the host
        pool of a windowed draft's DRAFT_SWA sidecar, whose pages are the
        ``swa`` pool's page ids; None without such a draft. ``draft_full`` is
        a pipeline stage's sidecar of a draft's full-attention KV, whose pages
        are the ``full`` pool's page ids; only the stages move one."""
        if draft_swa is not None and swa is None:
            raise ValueError(
                "a draft window sidecar needs the SWA host pool it follows"
            )
        with self._lock:
            self._host_pools = (full, swa, draft_swa)
            self._draft_full_pool = draft_full
            self._host_metadata = (
                HostPageMetadata(full, retain=retain_metadata),
                HostPageMetadata(swa, retain=retain_metadata),
            )
            self._host_pools_bound = True

    def moves_draft_window(self) -> Optional[bool]:
        """Whether this engine's offload moves the draft's window with each
        window; None until the L2 extension bound the host pools."""
        if not self._host_pools_bound:
            return None
        return self._host_pools[2] is not None

    def draft_window_mismatch(self, *, decode_moves: bool) -> Optional[str]:
        """Why this prefill cannot serve a decode: one role moves the draft's
        window sidecar and the other does not, so a branch one role moved
        without it would be read with it by the other. None when they agree,
        and before this engine's pools are bound."""
        mine = self.moves_draft_window()
        if mine is None or mine == bool(decode_moves):
            return None
        with_it, without = (
            ("this engine", "its decode") if mine else ("its decode", "this engine")
        )
        return (
            f"{_SWITCH.name}: {with_it} moves the speculative draft's window "
            f"(HiCache DRAFT_SWA sidecar) and {without} does not; run the same "
            "draft, with the same HiCache draft plan, on both roles"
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

    def _host_pool(
        self, swa: bool, draft: bool = False, draft_full: bool = False
    ) -> Any:
        """The full host pool, the SWA one with ``swa``, or the draft's window
        sidecar with ``draft``. The sidecar's pages are the SWA pool's page ids.
        With ``draft_full``, a stage's sidecar of the draft's full KV, at the
        full pool's page ids."""
        if draft_full:
            return self._draft_full_pool
        return self._host_pools[2 if draft else int(swa)]

    def _host_transfer(self, swa: bool, draft: bool = False, draft_full: bool = False):
        return self._host_pool(swa, draft, draft_full).transfer

    def host_control_address(
        self, *, swa: bool = False, draft: bool = False, draft_full: bool = False
    ) -> str:
        """Where a peer reads this engine's registered host pages from."""
        transfer = self._host_transfer(swa, draft, draft_full)
        return transfer.host_control_address(self._mgr.local_ip)

    def register_host_read(
        self,
        req_id: str,
        uuid: int,
        pages: List[int],
        *,
        swa: bool = False,
        draft: bool = False,
        draft_full: bool = False,
    ) -> bool:
        """Register this engine's host ``pages`` (of its SWA pool with ``swa``,
        of the draft's window sidecar with ``draft``, of its full-attention
        one with ``draft_full``) as the source of a
        peer's read. An accepted registration keeps the pages owned by the
        native read until it settles."""
        with self._lock:
            return self._register_host_read_locked(
                req_id, uuid, pages, swa=swa, draft=draft, draft_full=draft_full
            )

    def _register_host_read_locked(
        self,
        req_id: str,
        uuid: int,
        pages: List[int],
        *,
        swa: bool = False,
        draft: bool = False,
        draft_full: bool = False,
    ) -> bool:
        transfer = self._host_transfer(swa, draft, draft_full)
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
        draft: bool = False,
        draft_full: bool = False,
    ) -> bool:
        """Read a peer's registered host pages into this engine's host pages
        (of its SWA pool with ``swa``, of the draft's window sidecar with
        ``draft``, of its full-attention one with ``draft_full``)."""
        pool = self._host_pool(swa, draft, draft_full)
        return self._start_read(
            req_id, uuid, endpoint, remote, local, pool.transfer, pool=pool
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
        pool: Any = None,
    ) -> bool:
        with self._lock:
            if self._mgr._room_of(req_id) in self._mgr._aborted:
                return False
            try:
                if pool is not None:
                    discard_host_page_metadata(pool, local)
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

    # ----- stage-layout pools of a pipeline-parallel prefill, decode side -----------

    def bind_stage_pools(self, pools: Any) -> None:
        with self._lock:
            self._stage_pools = pools

    def start_stage_read(
        self,
        req_id: str,
        uuid: int,
        endpoint: str,
        remote: List[int],
        local: List[int],
        *,
        stage: int,
        swa: bool = False,
        draft: bool = False,
    ) -> bool:
        """Read a prefill stage's registered host pages into the pool this
        rank keeps in that stage's layout."""
        return self._start_read(
            req_id,
            uuid,
            endpoint,
            remote,
            local,
            self._stage_pools.transfer(stage, swa=swa, draft=draft),
        )

    def received_stage_pushes(self) -> Dict[Tuple[str, int], StagePush]:
        """A pipeline-parallel prefill's pushes received and not yet taken."""
        with self._lock:
            return dict(self._stage_pushes)

    def take_stage_push(self, key: Tuple[str, int]) -> Optional[StagePush]:
        with self._lock:
            return self._stage_pushes.pop(key, None)

    def offer_stage_prefix(
        self, room: int, page_ids: Sequence[int], window_ids: Sequence[int] = ()
    ) -> None:
        """Offer the page ids of the room's stored prefix: the same ids in
        every stage pool, so every stage asks its hosting rank for them."""
        with self._lock:
            if page_ids and room not in self._mgr._aborted:
                self._stage_offers[room] = _OfferState(
                    pages=[int(x) for x in page_ids],
                    swa_pages=[int(x) for x in window_ids],
                )

    def stage_offer_locked(self, room: int) -> Tuple[List[int], List[int]]:
        """The page ids the room's request for KV names to the stages."""
        offer = self._stage_offers.get(room)
        return ([], []) if offer is None else (offer.pages, offer.swa_pages)

    def _on_stage_prefix_pull(self, req: PrefixPull) -> None:
        """A stage asks for its share of offered pages; any refusal answers
        with uuid 0, so the stage lets the prefill compute the prompt."""
        room, stage = req.room, req.stage
        registration = PrefixRegistration()
        with self._lock:
            offer = self._stage_offers.get(room)
            wanted = (
                offer.pages[req.first_page : req.first_page + req.num_pages]
                if offer is not None
                else []
            )
            if room in self._mgr._aborted or len(wanted) != req.num_pages:
                logger.warning(
                    "RaidenKVManager rank%d room %s: stage %d PREFIX_PULL for "
                    "pages [%d, %d) cannot be served, refusing",
                    self._mgr.attn_tp_rank,
                    room,
                    stage,
                    req.first_page,
                    req.first_page + req.num_pages,
                )
            else:
                registration = self._register_stage_pull_locked(
                    room, stage, wanted, offer.swa_pages
                )
        self._send(
            endpoint=req.reply_endpoint,
            message=PrefixReady(
                room=room,
                uuid=registration.uuid,
                endpoint=registration.endpoint,
                swa_uuid=registration.swa_uuid,
                swa_endpoint=registration.swa_endpoint,
                draft_endpoint=registration.draft_endpoint,
                draft_swa_endpoint=registration.draft_swa_endpoint,
            ),
        )

    def _register_stage_pull_locked(
        self, room: int, stage: int, pages: List[int], window: List[int]
    ) -> PrefixRegistration:
        pools = self._stage_pools
        if pools is None or not pools.has(stage):
            # This rank hosts no pool of that stage.
            return PrefixRegistration()
        # (window, draft sidecar, pages): a sidecar is registered at the page
        # ids, and under the UUID, of the pool it follows.
        wanted = [(False, False, pages)]
        if window:
            wanted.append((True, False, window))
        if pools.has(stage, draft=True):
            wanted.append((False, True, pages))
        if window and pools.has(stage, swa=True, draft=True):
            wanted.append((True, True, window))
        uuids = {
            swa: secrets.randbelow((1 << 63) - 1) + 1
            for swa in {swa for swa, _, _ in wanted}
        }
        endpoints = {}
        for swa, draft, part in wanted:
            transfer = pools.transfer(stage, swa=swa, draft=draft)
            req_id = self.stage_prefix_req_id(room, stage, swa=swa, draft=draft)
            try:
                transfer.register_read(req_id, uuids[swa], part)
            except Exception as exc:  # noqa: BLE001 - the stage computes instead
                logger.warning("Cannot register host read %s: %s", req_id, exc)
                # An accepted registration stays owned by its native read.
                return PrefixRegistration()
            self._reads[req_id] = None
            self._read_transfers[req_id] = transfer
            endpoints[(swa, draft)] = transfer.host_control_address(self._mgr.local_ip)
        return PrefixRegistration(
            uuid=uuids[False],
            endpoint=endpoints[(False, False)],
            swa_uuid=uuids.get(True, 0),
            swa_endpoint=endpoints.get((True, False), ""),
            draft_endpoint=endpoints.get((False, True), ""),
            draft_swa_endpoint=endpoints.get((True, True), ""),
        )

    @staticmethod
    def stage_prefix_req_id(
        room: int, stage: int, *, swa: bool = False, draft: bool = False
    ) -> str:
        # Room-shaped, like prefix_req_id; the stage keeps a rank that hosts
        # several stages apart.
        return f"{room}#px{'s' * swa}{'d' * draft}.s{stage}"

    # ----- pipeline-parallel prefill, stage side --------------------------------------

    def pipeline_consumer_fields(self, room: int) -> Dict[str, Any]:
        """Decode: what a room's pipeline request adds for the offload, the
        same to every stage: the offered page ids name a page in every stage
        pool."""
        with self._lock:
            pages, window = self.stage_offer_locked(room)
            return dict(kv_offload=True, offer=list(pages), offer_window=list(window))

    def on_pipeline_request(
        self, room: int, endpoint: str, consumer: Dict[str, Any]
    ) -> None:
        """Stage: a decode rank asked for the room's KV. Record the rank, and
        the prefix it offers before the room can leave bootstrap."""
        with self._lock:
            ranks = int(consumer["attn_tp_size"])
            peers = self._stage_peers.setdefault(room, (ranks, {}))
            peers[1][int(consumer["attn_tp_rank"])] = endpoint
            offer = consumer.get("offer")
            if (
                offer
                and room not in self._mgr._aborted
                and room not in self._declined_offers
                and self.accept_prefix_offer_locked(
                    room, offer, consumer.get("offer_window") or []
                )
            ):
                self._declined_offers.add(room)

    def stage_decode_peers(self, room: int) -> Optional[Tuple[int, Dict[int, str]]]:
        with self._lock:
            return self._stage_peers.get(room)

    def ask_stage_prefix_pull(
        self, room: int, first_page: int, num_pages: int, *, stage: int
    ) -> bool:
        """Ask the decode rank that hosts this stage's pool to register the
        stage's share of offered pages [first_page, +num_pages)."""
        with self._lock:
            peers = self._stage_peers.get(room)
            if room in self._mgr._aborted or peers is None:
                return False
            endpoint = peers[1].get(hosting_rank(stage, peers[0]))
        if endpoint is None:
            return False
        return self._send(
            endpoint=endpoint,
            message=PrefixPull(
                room=room,
                first_page=first_page,
                num_pages=num_pages,
                stage=stage,
                reply_endpoint=_tcp_endpoint(
                    ip=self._mgr.local_ip, port=self._mgr.rank_port
                ),
            ),
        )

    def send_stage_push(
        self,
        *,
        peers: Tuple[int, Dict[int, str]],
        prefill: str,
        seq: int,
        stage: int,
        stages: int,
        tokens: List[int],
        blocks: List[int],
        swa_blocks: Sequence[int],
        uuid: int,
        extra_key: Optional[str],
        cache_salt: Optional[str],
        window_pages: int,
        layout: StagePoolLayout,
        swa_layout: Optional[StagePoolLayout],
        draft_layout: Optional[StagePoolLayout] = None,
        draft_swa_layout: Optional[StagePoolLayout] = None,
        window_ends: Sequence[int] = (),
        announce: bool = False,
    ) -> bool:
        """Offer this stage's registered host pages to the decode rank that
        hosts its pool. Stage zero also sends the branch's tokens to every
        decode rank, which is what the ranks agree on."""
        ranks, endpoints = peers
        host = hosting_rank(stage, ranks)
        with self._lock:
            self._replies[seq] = None
        ack_endpoint = _tcp_endpoint(ip=self._mgr.local_ip, port=self._mgr.rank_port)

        # Packed: a prompt of hundreds of thousands of tokens goes to every
        # decode rank from the thread that launches the stage's steps.
        token_bytes = pack_tokens(tokens) if stage == 0 else b""

        def wire(pool_layout: Optional[StagePoolLayout]) -> list:
            return [
                [d, list(shape)]
                for d, shape in (pool_layout.tensors if pool_layout else ())
            ]

        def message(carries_pages: bool) -> VictimPush:
            return VictimPush(
                prefill=prefill,
                seq=seq,
                ack_endpoint=ack_endpoint,
                tokens=[],
                token_bytes=token_bytes,
                blocks=list(blocks) if carries_pages else [],
                uuid=uuid if carries_pages else 0,
                address=self.host_control_address() if carries_pages else "",
                swa_blocks=list(swa_blocks) if carries_pages else [],
                swa_address=(
                    self.host_control_address(swa=True)
                    if carries_pages and swa_blocks
                    else ""
                ),
                extra_key=extra_key,
                cache_salt=cache_salt,
                window_ends=list(window_ends),
                announce=announce,
                stage=stage,
                stages=stages,
                window_pages=window_pages,
                layout=wire(layout) if carries_pages else [],
                page_bytes=layout.page_bytes if carries_pages else 0,
                swa_layout=wire(swa_layout) if carries_pages else [],
                swa_page_bytes=(
                    swa_layout.page_bytes if carries_pages and swa_layout else 0
                ),
                **(
                    dict(
                        draft_address=self.host_control_address(draft_full=True),
                        draft_layout=wire(draft_layout),
                        draft_page_bytes=draft_layout.page_bytes,
                    )
                    if carries_pages and draft_layout is not None
                    else {}
                ),
                # Whatever window pages this message brings: the decode
                # builds a stage's pools from the first part it sees, which is
                # an announcement without a page, and declines a later part
                # that brings a pool the first did not name.
                **(
                    dict(
                        draft_swa_address=self.host_control_address(draft=True),
                        draft_swa_layout=wire(draft_swa_layout),
                        draft_swa_page_bytes=draft_swa_layout.page_bytes,
                    )
                    if carries_pages and draft_swa_layout is not None
                    else {}
                ),
            )

        ok = True
        tokens_only = None
        for rank in range(ranks) if stage == 0 else (host,):
            endpoint = endpoints.get(rank)
            if endpoint is None:
                return False
            if rank == host:
                frames = message(True).to_frames()
            else:
                # The same for every other rank: a long prompt is encoded once.
                tokens_only = tokens_only or message(False).to_frames()
                frames = tokens_only
            ok = ok and self._send_frames(endpoint, frames, what="VictimPush")
        return ok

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
                if room is not None and (
                    status == "sent" or not self._is_live_room(room)
                ):
                    # Nobody asks for the outcome of a recall's source or of a
                    # cleared room; a failed read fails neither role's room.
                    del self._reads[req_id]
                else:
                    self._reads[req_id] = status != "failed"

    def _is_live_room(self, room: int) -> bool:
        # By membership: a pipeline stage's status table is a PPConsensusStore,
        # which does not iterate.
        with self._mgr._status_lock:
            return room in self._mgr.request_status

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
    def prefix_req_id(
        room: int, *, swa: bool = False, draft: bool = False, draft_full: bool = False
    ) -> str:
        # Shaped like a chunk id so the manager's room bookkeeping covers it.
        if draft_full:
            return f"{room}#pxf"
        if draft:
            return f"{room}#pxd"
        return f"{room}#pxs" if swa else f"{room}#px"

    def accept_prefix_offer_locked(
        self, room: int, blocks: List[int], swa_blocks: List[int]
    ) -> bool:
        """Open the room's recall of the offered prefix. Returns whether the
        offer was dropped instead, as covered."""
        if not blocks or room in self._recalls:
            return False
        covered = self._covered_pages.get(room)
        if covered is not None and len(blocks) <= covered:
            # The prefill resumes at least this deep from its own cache: open no
            # recall, so the offer cannot hold the room in Bootstrapping.
            self.filtered_offers += 1
            return True
        self._recalls[room] = _RecallState(
            offered_at=time.time(), blocks=list(blocks), swa_blocks=list(swa_blocks)
        )
        return False

    def decline_prefix_offer(self, room: int) -> None:
        """Pipeline stage: drop the room's open offer, which arrived before the
        room's coverage was noted and is no longer than it, as an offer that
        arrives after the note is dropped. The stage asked the decode for
        nothing, so nothing is owed to it: the decode keeps the offered pages
        pinned only until its own queues let go of the request. The room
        counts as bootstrapped at once, as a room that was offered nothing."""
        with self._lock:
            if self._recalls.pop(room, None) is None:
                # Cleared since (an abort): nothing holds the room.
                return
            self.filtered_offers += 1
            self._declined_offers.add(room)
        self._mgr.finish_bootstrap_if_decode_requested(room, allow_create=True)

    def note_covered_prefix(self, room: int, pages: int) -> None:
        """Record the prompt pages ``room`` resumes from without a recall: as
        every rank agreed (prefill_dram_prefix_puller.PrefillDramPrefixPuller),
        or as a pipeline stage matched them in the room's first slot in the
        bootstrap queue, where every stage's tree is the same
        (stage_prefill_ops.StageRecallOps.covered)."""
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

    def publish_settled_rooms(self, rooms: Sequence[int]) -> None:
        """Pipeline stage: let the rooms whose recall settled, or waited past
        the bootstrap timeout, count as bootstrapped. Stage zero decides from
        what every stage published and no stage polls its senders for it, so a
        room the pipeline request could not publish is published here."""
        with self._lock:
            held = [room for room in rooms if room in self._recalls]
        for room in held:
            self._mgr.finish_bootstrap_if_decode_requested(room, allow_create=True)

    def ask_prefix_pull(
        self, room: int, first_page: int, num_pages: int
    ) -> Optional[str]:
        """Ask the decode to register offered pages [first_page, +num_pages).
        Returns the decode's endpoint, for ``drop_prefix_pull``; None if the
        ask was not sent."""
        with self._lock:
            addr = self._mgr._prefill.decode_addr.get(room)
            if room in self._mgr._aborted or addr is None:
                return None
        endpoint = _tcp_endpoint(ip=addr[0], port=addr[1])
        sent = self._send(
            endpoint=endpoint,
            message=PrefixPull(room=room, first_page=first_page, num_pages=num_pages),
        )
        return endpoint if sent else None

    def drop_prefix_pull(
        self, endpoint: str, room: int, *, full: bool, window: bool = True
    ) -> None:
        """Tell the decode this rank starts no read of what it registered for
        the room's pull: the draft's window, the window pages with ``window``,
        and the full pages with ``full``.
        An abort may have dropped the room's ``decode_addr`` by now, so the
        caller keeps the ``endpoint`` it asked."""
        self._send(
            endpoint=endpoint, message=PrefixDrop(room=room, full=full, window=window)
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
                    draft_swa_uuid=ready.draft_swa_uuid,
                    draft_endpoint=ready.draft_endpoint,
                    draft_swa_endpoint=ready.draft_swa_endpoint,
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

    def release_prefix_offer(self, room: int) -> None:
        # A late PREFIX_PULL must not register pages the queue relinquished;
        # it is still answered, with a refusal.
        with self._lock:
            for offer in (self._offers.get(room), self._stage_offers.get(room)):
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
        if req.stage >= 0:
            self._on_stage_prefix_pull(req)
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
                draft_swa_uuid=registration.draft_swa_uuid,
                draft_swa_endpoint=registration.draft_swa_endpoint,
            ),
        )

    def _on_prefix_drop(self, msg: List[bytes]) -> None:
        # On a prefill these ids are its own reads, which still write their
        # landing pages.
        if self._mgr._prefill is not None:
            return
        drop = PrefixDrop.from_frames(msg)
        dropped = [self.prefix_req_id(drop.room, draft=True)]
        if drop.window:
            dropped.append(self.prefix_req_id(drop.room, swa=True))
        if drop.full:
            dropped.append(self.prefix_req_id(drop.room))
        with self._lock:
            # Raiden cannot cancel the registrations: they stop holding the
            # offer here, and the transfer drops their expiry at the deadline.
            # They can outlive the room's offer, which its cleanup forgets.
            for req_id in dropped:
                self._withdraw_host_read_locked(req_id)

    def withdraw_host_reads(self, req_ids: Sequence[str]) -> None:
        """Forget the registrations no peer will read any more, instead of
        holding them to the native deadline."""
        with self._lock:
            for req_id in req_ids:
                self._withdraw_host_read_locked(req_id)

    def _withdraw_host_read_locked(self, req_id: str) -> None:
        """Forget a registered read no peer will start, unless it settled."""
        if req_id in self._reads and self._reads[req_id] is None:
            del self._reads[req_id]
            self._poll_failing_since.pop(req_id, None)
            self._read_transfers.pop(req_id).withdraw_read(req_id)

    def _register_pull_locked(
        self, room: int, pages: List[int], swa_pages: List[int]
    ) -> PrefixRegistration:
        """Register the pulled ``pages``, and the offered window with them, as
        the sources of the prefill's reads; a refusal if either registration
        fails. With a draft window sidecar, the draft's window is registered
        on the sidecar pool for the window's page ids too, and a refusal of
        it refuses the pull: the prefill must not take the window without it.
        The prefill reads from the host pools' own control endpoints."""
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
        swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
        if not self._register_host_read_locked(
            self.prefix_req_id(room, swa=True), swa_uuid, swa_pages, swa=True
        ):
            # The refusal starts no read of the full pages either.
            self._withdraw_host_read_locked(self.prefix_req_id(room))
            return PrefixRegistration()
        draft_swa_uuid, draft_swa_endpoint = 0, ""
        if self._host_pools[2] is not None:
            # The sidecar's pages of the window are the window's page ids.
            draft_swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
            if not self._register_host_read_locked(
                self.prefix_req_id(room, draft=True),
                draft_swa_uuid,
                swa_pages,
                draft=True,
            ):
                # As above: the refusal starts none of the pull's reads.
                self._withdraw_host_read_locked(self.prefix_req_id(room))
                self._withdraw_host_read_locked(self.prefix_req_id(room, swa=True))
                return PrefixRegistration()
            draft_swa_endpoint = self.host_control_address(draft=True)
        return PrefixRegistration(
            uuid=uuid,
            endpoint=self.host_control_address(),
            swa_uuid=swa_uuid,
            swa_endpoint=self.host_control_address(swa=True),
            page_metadata=metadata,
            swa_page_metadata=swa_metadata,
            draft_swa_uuid=draft_swa_uuid,
            draft_swa_endpoint=draft_swa_endpoint,
        )

    # ----- push (prefill_dram_victim_pusher.py, decode_dram_victim_receiver.py) ------------------------

    def decode_peer(self, room: int) -> Optional[Tuple[str, int]]:
        """(ip, port) of the decode rank whose PULL_REQ named the room."""
        with self._lock:
            return self._mgr._prefill.decode_addr.get(room)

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
        page_metadata: Sequence[bytes] = (),
        swa_page_metadata: Sequence[bytes] = (),
        first_page: int = 0,
    ) -> bool:
        """Offer registered host pages for decode to pull into its host pools;
        with ``first_page``, only those after the decode's held prefix (a
        VictimTailPush). With a draft window sidecar bound, the push names
        the sidecar pool's endpoint: the caller registered the draft's window
        there for ``swa_blocks``. A message that cannot be sent is a declined
        push."""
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
                swa_address=self.host_control_address(swa=True) if swa_blocks else "",
                extra_key=extra_key,
                cache_salt=cache_salt,
                page_metadata=list(page_metadata),
                swa_page_metadata=list(swa_page_metadata),
                first_page=first_page,
                draft_swa_address=(
                    self.host_control_address(draft=True)
                    if swa_blocks and self._host_pools[2] is not None
                    else ""
                ),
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
        if push.token_bytes:
            # On this listener thread, not in the decode's scheduler loop.
            push.tokens = unpack_tokens(push.token_bytes)
        with self._lock:
            if push.stages <= 0:
                self._pushes[(push.prefill, push.seq)] = push
                return
            entry = self._stage_pushes.setdefault((push.prefill, push.seq), StagePush())
            if push.token_bytes or push.tokens or (push.announce and push.stage == 0):
                entry.header = push
            if push.uuid:
                entry.parts[push.stage] = StagePushPart.of(push)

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
