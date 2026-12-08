"""Raiden channel of the prefill L2 extension into decode DRAM.

The extension (``sglang_tpu/disaggregation/l2_extension``) moves pages between
a prefill rank's HiCache host pools and a slab of host pages on each decode
rank it reaches, rank to rank, with native host-to-host reads. This is its
transport: the control messages on the manager's listener socket and the
prefill's host reads in flight. It keeps no page metadata; the prefill's
remote index owns every location.

- Grant: L2EXT_GRANT_REQ asks a decode rank for a share of its slab and, sent
  again every heartbeat, renews it; L2EXT_GRANT answers with the share.
- Spill: L2EXT_SPILL names the prefill's registered host pages and the slab
  slots they go to; the decode reads them and answers L2EXT_SPILL_DONE.
- Fill: L2EXT_FILL asks the decode to register slots as a read source;
  L2EXT_FILL_READY says they are, and the prefill reads them.

Raiden host transfers are pull-only, so the decode starts every spill read
and the prefill every fill read. On the decode the listener thread only hands
a message to the slab agent (l2_extension/decode_slab.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import zmq

from sglang_tpu.disaggregation.decode_dram_offload.host_page_metadata import (
    HostPageMetadata,
    discard_host_page_metadata,
)
from sglang_tpu.disaggregation.raiden import sender as raiden_sender
from sglang_tpu.disaggregation.raiden.common import _tcp_endpoint, logger
from sglang_tpu.disaggregation.raiden.serde import (
    L2ExtFill,
    L2ExtFillReady,
    L2ExtGrant,
    L2ExtGrantReq,
    L2ExtRelease,
    L2ExtSpill,
    L2ExtSpillDone,
)
from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager


_SWITCH = tpu_envs.SGLANG_ENABLE_PREFILL_L2_EXTENSION


def l2_switch_mismatch(*, decode_enabled: bool) -> Optional[str]:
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


def l2_resharding_refusal(*, decode_enabled: bool) -> Optional[str]:
    """Why a prefill refuses a decode at another attention TP size: the
    extension moves pages rank to rank. None when the switch is off on both."""
    if not _SWITCH.get():
        return l2_switch_mismatch(decode_enabled=decode_enabled)
    return (
        f"{_SWITCH.name}=1 does not support resharding: the decode runs at a "
        "different attention TP size than this prefill; use equal attention TP "
        f"on both roles or unset {_SWITCH.name}"
    )


def fill_req_id(room: int, *, swa: bool = False) -> str:
    """Id of a fill's read on the prefill. Shaped like a chunk id of its room,
    so the manager's room bookkeeping (abort, clear, active IO) covers it."""
    return f"{room}#l2fs" if swa else f"{room}#l2f"


class L2ExtensionChannel:
    # Shares the manager's listener socket, state lock and room bookkeeping,
    # so it takes the manager itself. Built early in the manager's __init__:
    # nothing of the manager is read here.
    def __init__(self, manager: RaidenKVManager) -> None:
        self._mgr = manager
        # Decode: the slab agent, bound once the slab is built.
        self._slab: Any = None
        # Prefill: the latest grant of each decode rank and when it came, by
        # the decode rank's listener endpoint, and the answers to this rank's
        # spills and fills by seq (None until in).
        self._grants: Dict[str, Tuple[L2ExtGrant, float]] = {}
        self._spill_done: Dict[int, Optional[L2ExtSpillDone]] = {}
        self._fill_ready: Dict[int, Optional[bool]] = {}
        # Prefill: rooms the fill path settled, and when each held room was
        # first asked about; once a fill path is bound (``hold_rooms_for_fill``),
        # a room leaves Bootstrapping only once settled.
        self._fill_timeout_s: Optional[float] = None
        self._fill_resolved: set = set()
        self._fill_held_since: Dict[int, float] = {}
        # Prefill, native host reads: the HiCache host pools whose pages move
        # (full, sliding window or None) and their page metadata.
        self._host_pools: Tuple[Any, Any] = (None, None)
        self._host_metadata: Tuple[Any, Any] = (None, None)
        # Read id -> None while raiden may still read or write its pages,
        # then whether it succeeded; ``_read_transfers`` has the pending ones'
        # pools.
        self._reads: Dict[str, Optional[bool]] = {}
        self._read_transfers: Dict[str, Any] = {}
        self._poll_failing_since: Dict[str, float] = {}
        self._poll_deadline_s = float(
            tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()
        )

    @property
    def _lock(self) -> Any:
        return self._mgr._state_lock

    def message_handlers(self) -> Dict[bytes, Callable]:
        return {
            L2ExtGrantReq.TAG: self._to_slab(L2ExtGrantReq),
            L2ExtSpill.TAG: self._to_slab(L2ExtSpill),
            L2ExtFill.TAG: self._to_slab(L2ExtFill),
            L2ExtRelease.TAG: self._to_slab(L2ExtRelease),
            L2ExtGrant.TAG: self._on_grant,
            L2ExtSpillDone.TAG: self._on_spill_done,
            L2ExtFillReady.TAG: self._on_fill_ready,
        }

    def send(self, endpoint: str, message: Any) -> bool:
        """Send ``message``; a peer that cannot be reached costs only this
        message (False), as a lost answer does: the asker times out."""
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

    def reply_endpoint(self) -> str:
        """This rank's listener, where its peers answer."""
        return _tcp_endpoint(ip=self._mgr.local_ip, port=self._mgr.rank_port)

    def forget_room_locked(self, room: int) -> None:
        self._fill_resolved.discard(room)
        self._fill_held_since.pop(room, None)
        for req_id in (fill_req_id(room), fill_req_id(room, swa=True)):
            if self._reads.get(req_id) is not None:
                del self._reads[req_id]

    # ----- decode: everything goes to the slab agent ------------------------

    def bind_slab(self, slab: Any) -> None:
        self._slab = slab

    def _to_slab(self, message_type: Any) -> Callable[[List[bytes]], None]:
        def handle(msg: List[bytes]) -> None:
            message = message_type.from_frames(msg)
            if self._slab is None:
                logger.warning(
                    "RaidenKVManager rank%d: %s before the L2 extension slab "
                    "exists, dropped",
                    self._mgr.attn_tp_rank,
                    message_type.__name__,
                )
                return
            self._slab.submit(message)

        return handle

    def pd_transfers_in_flight(self) -> int:
        return self._mgr.pd_transfers_in_flight()

    # ----- prefill: grants and answers ---------------------------------------

    def decode_peer(self, room: int) -> Optional[str]:
        """Listener endpoint of the decode rank whose PULL_REQ named the room."""
        with self._lock:
            addr = self._mgr._prefill.decode_addr.get(room)
        return None if addr is None else _tcp_endpoint(ip=addr[0], port=addr[1])

    def grants(self) -> Dict[str, Tuple[L2ExtGrant, float]]:
        """The latest grant of each decode rank this rank asked, refusals
        too, with the monotonic time it came."""
        with self._lock:
            return dict(self._grants)

    def forget_grant(self, endpoint: str) -> None:
        with self._lock:
            self._grants.pop(endpoint, None)

    def _on_grant(self, msg: List[bytes]) -> None:
        grant = L2ExtGrant.from_frames(msg)
        with self._lock:
            self._grants[grant.decode_endpoint] = (grant, self._mgr._monotonic())

    def send_spill(self, endpoint: str, spill: L2ExtSpill) -> bool:
        with self._lock:
            self._spill_done[spill.seq] = None
        return self.send(endpoint, spill)

    def spill_done(self, seq: int) -> Optional[L2ExtSpillDone]:
        with self._lock:
            return self._spill_done.get(seq)

    def forget_spill(self, seq: int) -> None:
        with self._lock:
            self._spill_done.pop(seq, None)

    def _on_spill_done(self, msg: List[bytes]) -> None:
        done = L2ExtSpillDone.from_frames(msg)
        with self._lock:
            # A late answer to a spill that already settled is dropped.
            if done.seq in self._spill_done:
                self._spill_done[done.seq] = done

    def send_fill(self, endpoint: str, fill: L2ExtFill) -> bool:
        with self._lock:
            self._fill_ready[fill.seq] = None
        return self.send(endpoint, fill)

    def fill_ready(self, seq: int) -> Optional[bool]:
        with self._lock:
            return self._fill_ready.get(seq)

    def forget_fill(self, seq: int) -> None:
        with self._lock:
            self._fill_ready.pop(seq, None)

    def _on_fill_ready(self, msg: List[bytes]) -> None:
        ready = L2ExtFillReady.from_frames(msg)
        with self._lock:
            if ready.seq in self._fill_ready:
                self._fill_ready[ready.seq] = ready.ok

    # ----- prefill: holding a room in Bootstrapping for its fill -------------

    def hold_rooms_for_fill(self, timeout_s: float) -> None:
        """From now on, hold every room in Bootstrapping until the fill path
        settles it, for at most ``timeout_s``."""
        self._fill_timeout_s = float(timeout_s)

    def fill_open_locked(self, room: int) -> bool:
        """Whether the room must stay in Bootstrapping: the fill path has not
        settled it yet. A room held for the fill timeout is let go; the fill
        path then admits it with whatever is local."""
        if self._fill_timeout_s is None or room in self._fill_resolved:
            return False
        now = self._mgr._monotonic()
        since = self._fill_held_since.setdefault(room, now)
        if now - since <= self._fill_timeout_s:
            return True
        logger.warning(
            "RaidenKVManager rank%d room %s: L2 extension fill did not settle "
            "in %.0fs, computing the prompt instead",
            self._mgr.attn_tp_rank,
            room,
            self._fill_timeout_s,
        )
        self._fill_resolved.add(room)
        return False

    def resolve_fill(self, room: int) -> None:
        """The fill path settled the room, filled or not."""
        with self._lock:
            self._fill_resolved.add(room)

    # ----- prefill: native host reads ----------------------------------------

    def bind_host_pools(self, full: Any, swa: Any = None) -> None:
        with self._lock:
            self._host_pools = (full, swa)
            # The prefill owns its pages' metadata: nothing retained for a peer.
            self._host_metadata = (
                HostPageMetadata(full, retain=False),
                HostPageMetadata(swa, retain=False),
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

    def host_control_address(self, *, swa: bool = False) -> str:
        """Where a peer reads this engine's registered host pages from."""
        return self._host_pools[swa].transfer.host_control_address(self._mgr.local_ip)

    def register_host_read(
        self, req_id: str, uuid: int, pages: List[int], *, swa: bool = False
    ) -> bool:
        """Register this engine's host ``pages`` (of its SWA pool with ``swa``)
        as the source of a peer's read. An accepted registration keeps the
        pages owned by the native read until it settles."""
        with self._lock:
            transfer = self._host_pools[swa].transfer
            try:
                transfer.register_read(req_id, uuid, pages)
            except Exception as exc:  # noqa: BLE001 - the caller gives the spill up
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
        """Read a peer's registered pages into this engine's host pages (of
        its SWA pool with ``swa``); no device page or staging slot is used."""
        with self._lock:
            if self._mgr._room_of(req_id) in self._mgr._aborted:
                return False
            pool = self._host_pools[swa]
            try:
                discard_host_page_metadata(pool, local)
                pool.transfer.start_read(req_id, uuid, endpoint, remote, local)
            except Exception as exc:  # noqa: BLE001 - the caller gives the read up
                logger.warning("Cannot start host read %s: %s", req_id, exc)
                return False
            self._reads[req_id] = None
            self._read_transfers[req_id] = pool.transfer
            return True

    def poll_host_reads(self, req_ids: Sequence[str]) -> Optional[bool]:
        """None while raiden may still read or write any of the reads' pages,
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
        """Take the settled reports of this engine's host reads. Only the
        scheduler drains: HiCache's transfer wrapper owns the native reports."""
        with self._lock:
            for req_id in self.pending_host_reads_locked():
                transfer = self._read_transfers[req_id]
                try:
                    status = transfer.poll_transfer(req_id)
                except Exception as exc:
                    status = self._poll_kept_failing(req_id, exc)
                else:
                    self._poll_failing_since.pop(req_id, None)
                if status is None:
                    continue
                transfer.forget_transfer(req_id)
                del self._read_transfers[req_id]
                self._reads[req_id] = status != "failed"

    def _poll_kept_failing(self, req_id: str, exc: Exception) -> Optional[str]:
        """A poll that has raised for longer than the transfer deadline fails
        the read, so its pages are released like any failed read."""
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
