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

A pair that cannot offload fails its requests with the reason instead of
running without the offload (``peer_switch_mismatch``, ``resharding_refusal``).
"""

from __future__ import annotations

import os
import secrets
import time
from array import array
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
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import push_manifest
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


def decode_dram_offload_peer_pp_size() -> int:
    """Prefill PP stage count mirrored by a pipeline decode's DRAM offload store.

    Returns 1 outside pipeline-decode DRAM offload. Otherwise:
    - Uses ``SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE`` when explicitly set (> 0).
    - Infers stage count from ``SGLANG_PP_LAYER_PARTITION`` when set with >1 stages.
    - Defaults to 1 (non-PP pipeline transfer).
    """
    if not _SWITCH.get() or not tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get():
        return 1
    configured = int(tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE.get())
    if configured < 0:
        raise ValueError(
            f"{tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE.name} must be >= 0, "
            f"got {configured}"
        )
    if configured > 0:
        return configured
    raw_partition = os.getenv("SGLANG_PP_LAYER_PARTITION", "").strip()
    if raw_partition:
        parts = [p.strip() for p in raw_partition.split(",") if p.strip()]
        if len(parts) > 1:
            return len(parts)
    return 1


def pipeline_offload_refusal(
    *,
    decode_enabled: bool,
    decode_attn_tp: int,
    prefill_workers: int,
    decode_peer_pp_size: int,
    prefill_pp_size: int,
    decode_host_geometry: Optional[Sequence[Sequence[Any]]] = None,
    prefill_host_geometry: Optional[Sequence[Sequence[Any]]] = None,
) -> Optional[str]:
    """Why a pipeline prefill refuses a decode for DRAM offload, or None."""
    mismatch = peer_switch_mismatch(decode_enabled=decode_enabled)
    if mismatch is not None or not _SWITCH.get():
        return mismatch
    if decode_attn_tp != prefill_workers:
        return (
            f"{_SWITCH.name}=1 over Raiden pipeline transfer requires equal "
            f"worker counts across roles for 1-to-1 host-pool pairing "
            f"(prefill pp*attn_tp={prefill_workers}, decode attn_tp={decode_attn_tp})"
        )
    if decode_peer_pp_size != prefill_pp_size:
        return (
            f"{_SWITCH.name}=1 over Raiden pipeline transfer requires the "
            f"decode opaque host pool to mirror the prefill's {prefill_pp_size} "
            f"pipeline stages, but decode configured peer_pp_size={decode_peer_pp_size}; "
            f"set {tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PEER_PP_SIZE.name}={prefill_pp_size} "
            "or matching SGLANG_PP_LAYER_PARTITION on decode"
        )
    if decode_host_geometry is not None and prefill_host_geometry is not None:
        dec_norm = tuple(tuple(row) for row in decode_host_geometry)
        pre_norm = tuple(tuple(row) for row in prefill_host_geometry)
        if dec_norm != pre_norm:
            return (
                f"{_SWITCH.name}=1 over Raiden pipeline transfer: paired host "
                f"pool geometry mismatch between prefill {pre_norm} and decode "
                f"{dec_norm} (check SGLANG_PP_LAYER_PARTITION, page size, KV "
                "dtype, and draft sidecar config on both roles)"
            )
    return None


class PrefixRegistration(msgspec.Struct, frozen=True):
    """The decode's READY reply to a pull: where the prefill reads the full
    pages from, and the window (plus optional draft-window sidecar) pages of a
    hybrid model. ``uuid`` 0 refuses the pull; ``swa_uuid`` 0 registered no
    window; ``draft_swa_uuid`` 0 registered no draft-window sidecar."""

    uuid: int = 0
    endpoint: str = ""
    swa_uuid: int = 0
    swa_endpoint: str = ""
    draft_swa_uuid: int = 0
    draft_swa_endpoint: str = ""
    page_metadata: List[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: List[bytes] = msgspec.field(default_factory=list)
    draft_swa_page_metadata: List[bytes] = msgspec.field(default_factory=list)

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
        # The HiCache host pools whose pages move:
        # (full, sliding window or None, draft SWA sidecar or None), bound by
        # the L2 extension.
        self._host_pools: Tuple[Any, Any, Any] = (None, None, None)
        self._host_metadata: Tuple[Any, Any, Any] = (None, None, None)
        # Optional non-blocking listener callback invoked when a new recall
        # offer is accepted on prefill (used by PP lockstep to uplink early).
        self._on_offer_accepted: Optional[
            Callable[[int, List[int], List[int]], None]
        ] = None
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
        # Push, decode: pushes received and not yet taken, by (prefill, seq),
        # along with listener-precomputed blake2b agreement manifests so the
        # decode scheduler main thread never hashes long token lists inline.
        self._pushes: Dict[Tuple[str, int], VictimPush] = {}
        self._push_manifests: Dict[Tuple[str, int], Tuple[Any, ...]] = {}
        self._push_token_arrays: Dict[Tuple[str, int], array] = {}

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
        self._offers.pop(room, None)
        for req_id in (
            self.prefix_req_id(room),
            self.prefix_req_id(room, swa=True),
            self.prefix_req_id(room, draft_swa=True),
        ):
            if self._reads.get(req_id) is not None:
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

    @staticmethod
    def _pool_slot(*, swa: bool = False, draft_swa: bool = False) -> int:
        if swa and draft_swa:
            raise ValueError("swa and draft_swa are mutually exclusive pool selectors")
        if draft_swa:
            return 2
        return 1 if swa else 0

    def bind_host_pools(
        self,
        full: Any,
        swa: Any = None,
        draft_swa: Any = None,
        *,
        retain_metadata: bool = True,
    ) -> None:
        with self._lock:
            self._host_pools = (full, swa, draft_swa)
            self._host_metadata = (
                HostPageMetadata(full, retain=retain_metadata),
                HostPageMetadata(swa, retain=retain_metadata),
                HostPageMetadata(draft_swa, retain=retain_metadata),
            )

    @property
    def has_draft_swa(self) -> bool:
        return self._host_pools[2] is not None

    def set_on_offer_accepted(
        self, callback: Optional[Callable[[int, List[int], List[int]], None]]
    ) -> None:
        """Register a non-blocking callback invoked on prefill when a recall
        offer is accepted (must not re-enter the manager's state lock)."""
        with self._lock:
            self._on_offer_accepted = callback

    def export_host_metadata(
        self, pages: List[int], *, swa: bool = False, draft_swa: bool = False
    ) -> List[bytes]:
        slot = self._pool_slot(swa=swa, draft_swa=draft_swa)
        return self._host_metadata[slot].export(pages) if pages else []

    def restore_host_metadata(
        self,
        pages: List[int],
        rows: List[bytes],
        *,
        swa: bool = False,
        draft_swa: bool = False,
    ) -> None:
        slot = self._pool_slot(swa=swa, draft_swa=draft_swa)
        if pages or rows:
            self._host_metadata[slot].restore(pages, rows)

    def clear_host_metadata(self) -> None:
        for table in self._host_metadata:
            if table is not None:
                table.clear()

    def host_pool_geometry(self) -> Tuple[Tuple[int, int, str], ...]:
        """Logical page sizes and byte layouts of the actual host landing pools."""
        with self._lock:
            return tuple(
                (int(pool.page_size), int(pool.size_per_token), str(pool.layout))
                for pool in self._host_pools
                if pool is not None
                and hasattr(pool, "size_per_token")
                and hasattr(pool, "layout")
            )

    def _host_transfer(self, *, swa: bool = False, draft_swa: bool = False):
        return self._host_pools[self._pool_slot(swa=swa, draft_swa=draft_swa)].transfer

    def host_control_address(
        self, *, swa: bool = False, draft_swa: bool = False
    ) -> str:
        """Where a peer reads this engine's registered host pages from."""
        transfer = self._host_transfer(swa=swa, draft_swa=draft_swa)
        return transfer.host_control_address(self._mgr.local_ip)

    def register_host_read(
        self,
        req_id: str,
        uuid: int,
        pages: List[int],
        *,
        swa: bool = False,
        draft_swa: bool = False,
    ) -> bool:
        """Register this engine's host ``pages`` (full, SWA, or draft-SWA
        sidecar) as the source of a peer's read. An accepted registration keeps
        the pages owned by the native read until it settles."""
        with self._lock:
            return self._register_host_read_locked(
                req_id, uuid, pages, swa=swa, draft_swa=draft_swa
            )

    def _register_host_read_locked(
        self,
        req_id: str,
        uuid: int,
        pages: List[int],
        *,
        swa: bool = False,
        draft_swa: bool = False,
    ) -> bool:
        transfer = self._host_transfer(swa=swa, draft_swa=draft_swa)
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
        draft_swa: bool = False,
    ) -> bool:
        """Read a peer's registered host pages into this engine's host pages
        (full, SWA, or draft-SWA sidecar)."""
        slot = self._pool_slot(swa=swa, draft_swa=draft_swa)
        with self._lock:
            if self._mgr._room_of(req_id) in self._mgr._aborted:
                return False
            transfer = self._host_transfer(swa=swa, draft_swa=draft_swa)
            try:
                discard_host_page_metadata(self._host_pools[slot], local)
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

    def withdraw_unpublished_reads(self, req_ids: Sequence[str]) -> None:
        """Withdraw registered source reads that were never advertised to any
        peer (for example after a partial multi-pool registration failure before
        sending VICTIM_PUSH)."""
        with self._lock:
            for req_id in req_ids:
                self._withdraw_host_read_locked(req_id)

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

    def has_pending_host_reads(self) -> bool:
        """Fast check for whether any native host read is currently in flight."""
        return bool(self._read_transfers)

    def pending_host_reads_locked(self) -> List[str]:
        return [req_id for req_id, done in self._reads.items() if done is None]

    def drain_host_reads(self) -> None:
        # HiCache's wrapper is the sole native-report owner; it caches reports
        # for push and recall alike. Never poll its manager directly.
        if not self._read_transfers:
            return
        with self._lock:
            pending = self.pending_host_reads_locked()
            if not pending:
                return
            pending_rooms = {
                room
                for req_id in pending
                if (room := self._mgr._room_of(req_id)) is not None
            }
            with self._mgr._status_lock:
                # PPConsensusStore supports ``__contains__`` but not iteration;
                # check only the pending room ids with ``in``.
                live_rooms = {
                    room for room in pending_rooms if room in self._mgr.request_status
                }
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
    def prefix_req_id(room: int, *, swa: bool = False, draft_swa: bool = False) -> str:
        # Shaped like a chunk id so the manager's room bookkeeping covers it.
        if draft_swa:
            return f"{room}#pxd"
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
        blocks_copy = list(blocks)
        swa_copy = list(swa_blocks)
        self._recalls[room] = _RecallState(
            offered_at=time.time(), blocks=blocks_copy, swa_blocks=swa_copy
        )
        cb = self._on_offer_accepted
        if cb is not None:
            cb(room, blocks_copy, swa_copy)

    def _finish_pp_bootstrap_if_needed(self, room: int) -> None:
        """Advance a PP prefill stage's bootstrap status once recall settles."""
        if (
            getattr(self._mgr, "_pipeline", None) is not None
            and getattr(self._mgr, "pp_size", 1) > 1
            and self._mgr._prefill is not None
        ):
            self._mgr.finish_bootstrap_if_decode_requested(room, allow_create=True)

    def note_covered_prefix(self, room: int, pages: int) -> None:
        """Record the prompt pages ``room`` resumes from without a recall, as
        every rank agreed (prefill_dram_prefix_puller.PrefillDramPrefixPuller).
        If an unstarted offer is already covered, resolve it immediately so PP
        stages that saw the offer before coverage can leave Bootstrapping."""
        resolved_here = False
        with self._lock:
            self._covered_pages[room] = pages
            recall = self._recalls.get(room)
            if (
                recall is not None
                and not recall.resolved
                and recall.blocks is not None
                and len(recall.blocks) <= pages
            ):
                recall.resolved = True
                recall.blocks = None
                self.filtered_offers += 1
                resolved_here = True
        if resolved_here:
            self._finish_pp_bootstrap_if_needed(room)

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
        self._finish_pp_bootstrap_if_needed(room)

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
        self,
        endpoint: str,
        room: int,
        *,
        full: bool,
        swa: bool = True,
        draft_swa: bool = True,
    ) -> None:
        """Tell the decode this rank starts no read of what it registered for
        the room's pull: the full/window/draft-window halves marked True.
        An abort may have dropped the room's ``decode_addr`` by now, so the
        caller keeps the ``endpoint`` it asked."""
        self._send(
            endpoint=endpoint,
            message=PrefixDrop(room=room, full=full, swa=swa, draft_swa=draft_swa),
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
                    draft_swa_uuid=ready.draft_swa_uuid,
                    draft_swa_endpoint=ready.draft_swa_endpoint,
                    page_metadata=ready.page_metadata,
                    swa_page_metadata=ready.swa_page_metadata,
                    draft_swa_page_metadata=ready.draft_swa_page_metadata,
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
            offer = self._offers.get(room)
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

    def offered_blocks_for_pipeline_locked(
        self, room: int, peer_endpoint: str
    ) -> Tuple[List[int], List[int]]:
        """The host pages a pipeline decode rank offers to its paired prefill
        worker ``peer_endpoint``, recording that worker as the sole puller."""
        offer = self._offers.get(room)
        if offer is None:
            return [], []
        offer.prefill_addr = peer_endpoint
        return list(offer.pages), list(offer.swa_pages)

    def _on_prefix_pull(self, msg: List[bytes]) -> None:
        # Any refusal answers with uuid 0, so the prefill computes the prompt
        # at once; a prefix read never fails the decode's own room.
        req = PrefixPull.from_frames(msg)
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
                draft_swa_uuid=registration.draft_swa_uuid,
                draft_swa_endpoint=registration.draft_swa_endpoint,
                page_metadata=registration.page_metadata,
                swa_page_metadata=registration.swa_page_metadata,
                draft_swa_page_metadata=registration.draft_swa_page_metadata,
            ),
        )

    def _on_prefix_drop(self, msg: List[bytes]) -> None:
        # On a prefill these ids are its own reads, which still write their
        # landing pages.
        if self._mgr._prefill is not None:
            return
        drop = PrefixDrop.from_frames(msg)
        dropped = []
        if drop.full:
            dropped.append(self.prefix_req_id(drop.room))
        if drop.swa:
            dropped.append(self.prefix_req_id(drop.room, swa=True))
        if drop.draft_swa:
            dropped.append(self.prefix_req_id(drop.room, draft_swa=True))
        with self._lock:
            # Raiden cannot cancel the registrations: they stop holding the
            # offer here, and the transfer drops their expiry at the deadline.
            # They can outlive the room's offer, which its cleanup forgets.
            for req_id in dropped:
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
        """Register the pulled ``pages``, and the offered window (plus optional
        windowed draft sidecar sharing the window page ids) with them, as the
        sources of the prefill's reads; a refusal if any registration fails.
        The prefill reads from the host pools' own control endpoints."""
        # Independent prefills share a decoder's native UUID map; zero means
        # no transfer, as in _announce_chunk.
        with_draft = bool(swa_pages) and self.has_draft_swa
        try:
            metadata = self.export_host_metadata(pages)
            swa_metadata = self.export_host_metadata(swa_pages, swa=True)
            draft_swa_metadata = (
                self.export_host_metadata(swa_pages, draft_swa=True)
                if with_draft
                else []
            )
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
        draft_swa_uuid = 0
        draft_swa_endpoint = ""
        if with_draft:
            draft_swa_uuid = secrets.randbelow((1 << 63) - 1) + 1
            if not self._register_host_read_locked(
                self.prefix_req_id(room, draft_swa=True),
                draft_swa_uuid,
                swa_pages,
                draft_swa=True,
            ):
                self._withdraw_host_read_locked(self.prefix_req_id(room))
                self._withdraw_host_read_locked(self.prefix_req_id(room, swa=True))
                return PrefixRegistration()
            draft_swa_endpoint = self.host_control_address(draft_swa=True)
        return PrefixRegistration(
            uuid=uuid,
            endpoint=self.host_control_address(),
            swa_uuid=swa_uuid,
            swa_endpoint=self.host_control_address(swa=True),
            draft_swa_uuid=draft_swa_uuid,
            draft_swa_endpoint=draft_swa_endpoint,
            page_metadata=metadata,
            swa_page_metadata=swa_metadata,
            draft_swa_page_metadata=draft_swa_metadata,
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
        draft_swa_page_metadata: Sequence[bytes] = (),
        first_page: int = 0,
    ) -> bool:
        """Offer registered host pages for decode to pull into its host pools;
        with ``first_page``, only those after the decode's held prefix (a
        VictimTailPush). A message that cannot be sent is a declined push."""
        with self._lock:
            self._replies[seq] = None
        with_draft = bool(swa_blocks) and self.has_draft_swa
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
                draft_swa_address=(
                    self.host_control_address(draft_swa=True) if with_draft else ""
                ),
                extra_key=extra_key,
                cache_salt=cache_salt,
                page_metadata=list(page_metadata),
                swa_page_metadata=list(swa_page_metadata),
                draft_swa_page_metadata=(
                    list(draft_swa_page_metadata) if with_draft else []
                ),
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

    def _store_received_push(self, push: VictimPush) -> None:
        """Precompute the agreement manifest on the ZMQ listener thread before
        acquiring ``_lock`` (``mgr._state_lock``), then publish both atomically."""
        key = (push.prefill, push.seq)
        manifest = (
            *key,
            *push_manifest(
                push.tokens,
                push.extra_key,
                push.cache_salt,
                len(push.blocks),
                len(push.swa_blocks),
                push.first_page,
            ),
        )
        token_array = array("q", push.tokens)
        with self._lock:
            self._pushes[key] = push
            self._push_manifests[key] = manifest
            self._push_token_arrays[key] = token_array

    def _on_victim_push(self, msg: List[bytes]) -> None:
        self._store_received_push(VictimPush.from_frames(msg))

    def _on_victim_tail_push(self, msg: List[bytes]) -> None:
        self._store_received_push(VictimTailPush.from_frames(msg))

    def received_pushes(self) -> Dict[Tuple[str, int], VictimPush]:
        """Pushes received and not yet taken."""
        with self._lock:
            return dict(self._pushes)

    def precomputed_push_manifest(
        self, key: Tuple[str, int]
    ) -> Optional[Tuple[Any, ...]]:
        """Agreement manifest precomputed on the listener thread for ``key``."""
        with self._lock:
            return self._push_manifests.get(key)

    def precomputed_push_token_array(self, key: Tuple[str, int]) -> Optional[array]:
        """``array('q')`` of push tokens prebuilt on the listener thread."""
        with self._lock:
            return self._push_token_arrays.get(key)

    def take_push(self, key: Tuple[str, int]) -> Optional[VictimPush]:
        with self._lock:
            self._push_manifests.pop(key, None)
            self._push_token_arrays.pop(key, None)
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
