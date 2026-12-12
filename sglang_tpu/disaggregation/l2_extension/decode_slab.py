"""Decode side of the L2 extension: lend a slab of host pages to the prefills.

The decode keeps no tree and no index, and its scheduler takes no part. Each
rank builds a standalone raiden host pool (the slab) and runs one agent
thread that serves the peer prefill ranks over the raiden channel
(raiden/l2_extension_channel.py):

- GRANT: the slab is split into equal shares; a prefill rank gets one, keeps
  it with heartbeats, and allocates and evicts inside it itself.
- SPILL: read the prefill's registered pages into slots of its share. The
  agent starts these reads only between P/D receives and under a byte-rate
  cap, so spills yield to live P/D transfers.
- FILL: register slots of the share as the source of the prefill's read.
- RELEASE: drop the share.

Every native read or registration owns its slots until raiden reports it
settled; a share whose prefill is gone (lease expired, a new incarnation from
the same endpoint, RELEASE) is reused only after its slots drained. A share
issued anew gets a new ``grant_epoch``, so the prefill drops what it stored
in the old one. The ranks of one decode share ``decode_epoch``, which a
restart changes.
"""

from __future__ import annotations

import collections
import logging
import secrets
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import msgspec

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

logger = logging.getLogger(__name__)

# Arbitrary: twelve missed heartbeats of the prefill (decode_registry.py).
LEASE_S = 120.0
# Arbitrary: spill reads in flight per rank, and per share; bounds how much of
# the receive path spills take at once.
_MAX_SPILL_READS = 4
_MAX_SPILLS_PER_SHARE = 2
# Arbitrary: fill registrations in flight per share.
_MAX_FILLS_PER_SHARE = 8
# Agent loop wait with work in flight, and when idle.
_BUSY_WAIT_S = 0.002
_IDLE_WAIT_S = 0.05
# Arbitrary: often enough to follow a run, rare enough to stay quiet.
_LOG_INTERVAL_S = 30.0


class SlabPool(msgspec.Struct, frozen=True):
    """One raiden host pool of the slab: full-attention or sliding-window
    pages. ``transfer`` is a RaidenKVTransfer (raiden_transfer.py)."""

    transfer: Any
    num_pages: int
    page_bytes: int
    endpoint: str


class _TokenBucket:
    """Bytes a rank may start reading; refills at ``rate`` bytes per second
    up to one second of it. A read larger than the bucket starts once the
    bucket is full."""

    def __init__(self, rate: float, now: float) -> None:
        self.rate = max(1.0, float(rate))
        self.capacity = self.rate
        self.level = self.capacity
        self._at = now

    def take(self, nbytes: int, now: float) -> bool:
        self.level = min(self.capacity, self.level + (now - self._at) * self.rate)
        self._at = now
        if self.level < min(nbytes, self.capacity):
            return False
        self.level -= nbytes
        return True


class _Share(msgspec.Struct):
    index: int
    prefill_epoch: int
    reply_endpoint: str
    grant_epoch: int
    renewed_at: float
    # Spills and fills of the share in flight.
    spills: int = 0
    fills: int = 0
    # No new work once fenced: its prefill is gone. The index is reused only
    # after its work drained.
    fenced: bool = False

    @property
    def busy(self) -> bool:
        return self.spills > 0 or self.fills > 0


class _Queued(msgspec.Struct):
    share: _Share
    spill: L2ExtSpill
    queued_at: float
    nbytes: int


class _Op(msgspec.Struct):
    """A native read (spill) or registration (fill) and the slots it owns."""

    share: _Share
    seq: int
    is_spill: bool
    transfer_ids: List[Tuple[Any, str]]
    slots: List[Tuple[bool, int]]
    started_at: float
    # A part did not start: the parts that did drain, then it fails.
    failed: bool = False


class DecodeL2Slab:
    """A decode rank's slab and its agent. ``submit`` takes messages from the
    listener thread; everything else runs on the agent thread (``step``)."""

    def __init__(
        self,
        *,
        full: SlabPool,
        swa: Optional[SlabPool],
        shares: int,
        decode_epoch: int,
        decode_endpoint: str,
        format_tag: str,
        send: Callable[[str, Any], bool],
        pd_in_flight: Callable[[], int],
        rx_bytes_per_s: float,
        pd_queue_max: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if shares < 1:
            raise ValueError(f"the slab needs at least one share, got {shares}")
        self._pools = (full, swa)
        self._per_share = (
            full.num_pages // shares,
            swa.num_pages // shares if swa is not None else 0,
        )
        if self._per_share[0] < 1 or (swa is not None and self._per_share[1] < 1):
            raise ValueError(
                f"a slab of {full.num_pages} full and "
                f"{swa.num_pages if swa is not None else 0} sliding-window pages "
                f"cannot be split into {shares} shares"
            )
        self._num_shares = shares
        self._decode_epoch = decode_epoch
        self._decode_endpoint = decode_endpoint
        self._format_tag = format_tag
        self._send = send
        self._pd_in_flight = pd_in_flight
        self._pd_queue_max = pd_queue_max
        self._clock = clock
        self._bucket = _TokenBucket(rx_bytes_per_s, clock())
        # A queued spill must start before the prefill's registration of its
        # pages expires at raiden's deadline.
        self._max_queue_s = 0.5 * tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()
        self._inbox: Deque[Any] = collections.deque()
        self._wake = threading.Event()
        self._shares: Dict[int, _Share] = {}
        self._queue: Deque[_Queued] = collections.deque()
        self._ops: List[_Op] = []
        self._busy_slots: set = set()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.stats = dict.fromkeys(
            (
                "grants",
                "refused",
                "fenced",
                "released",
                "expired",
                "spills",
                "spill_reads",
                "spilled_pages",
                "spill_failed",
                "spill_deferred",
                "spill_bytes",
                "paced_pd",
                "paced_rate",
                "fills",
                "fill_failed",
            ),
            0,
        )
        self._last_log = 0.0
        # Agent loop iterations, and the time spent in them, since start.
        self._wakeups = 0
        self._busy_us = 0

    # ----- threads ------------------------------------------------------------

    def submit(self, message: Any) -> None:
        """Hand a message to the agent; any thread."""
        self._inbox.append(message)
        self._wake.set()

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name="l2-ext-slab-agent", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            start = time.perf_counter()
            try:
                self.step()
            except Exception:  # noqa: BLE001 - the agent outlives one bad step
                logger.exception("L2 extension slab agent step failed")
            # Time the agent holds the GIL against the decode scheduler.
            self._busy_us += int((time.perf_counter() - start) * 1e6)
            self._wakeups += 1
            busy = bool(self._ops or self._queue)
            self._wake.wait(_BUSY_WAIT_S if busy else _IDLE_WAIT_S)
            self._wake.clear()

    def step(self) -> None:
        """One agent iteration: messages, settled work, then queued spills."""
        now = self._clock()
        while self._inbox:
            self._handle(self._inbox.popleft(), now)
        self._poll_ops(now)
        self._expire_leases(now)
        self._start_queued_spills(now)
        self._log_stats(now)

    def has_work(self) -> bool:
        return bool(self._ops or self._queue or self._inbox)

    # ----- messages -------------------------------------------------------------

    def _handle(self, message: Any, now: float) -> None:
        if isinstance(message, L2ExtGrantReq):
            self._on_grant_req(message, now)
        elif isinstance(message, L2ExtSpill):
            self._on_spill(message, now)
        elif isinstance(message, L2ExtFill):
            self._on_fill(message, now)
        elif isinstance(message, L2ExtRelease):
            share = self._share_of(message.reply_endpoint)
            if share is not None and share.prefill_epoch == message.prefill_epoch:
                self._fence(share, "released")

    def _share_of(self, reply_endpoint: str) -> Optional[_Share]:
        """The live share of the prefill rank at ``reply_endpoint``."""
        for share in self._shares.values():
            if share.reply_endpoint == reply_endpoint and not share.fenced:
                return share
        return None

    def _share_by_grant(self, prefill_epoch: int, grant_epoch: int) -> Optional[_Share]:
        for share in self._shares.values():
            if (
                share.grant_epoch == grant_epoch
                and share.prefill_epoch == prefill_epoch
                and not share.fenced
            ):
                return share
        return None

    def _on_grant_req(self, req: L2ExtGrantReq, now: float) -> None:
        if req.format_tag != self._format_tag:
            self._refuse(
                req,
                f"KV format {req.format_tag!r} differs from this decode's "
                f"{self._format_tag!r}",
            )
            return
        share = self._share_of(req.reply_endpoint)
        if share is not None and share.prefill_epoch != req.prefill_epoch:
            # A new incarnation of the same prefill rank: the old one's slots
            # drain before anyone reuses them.
            self._fence(share, "fenced")
            share = None
        if share is None:
            share = self._new_share(req, now)
            if share is None:
                self._refuse(
                    req,
                    f"all {self._num_shares} shares are held "
                    "(SGLANG_L2_EXT_DECODE_SHARES)",
                )
                return
        share.renewed_at = now
        self._reply_grant(share)

    def _new_share(self, req: L2ExtGrantReq, now: float) -> Optional[_Share]:
        free = [i for i in range(self._num_shares) if i not in self._shares]
        if not free:
            return None
        share = _Share(
            index=free[0],
            prefill_epoch=req.prefill_epoch,
            reply_endpoint=req.reply_endpoint,
            grant_epoch=secrets.randbits(62) | 1,
            renewed_at=now,
        )
        self._shares[share.index] = share
        self.stats["grants"] += 1
        return share

    def _reply_grant(self, share: _Share) -> None:
        full, swa = self._pools
        per_full, per_swa = self._per_share
        self._send(
            share.reply_endpoint,
            L2ExtGrant(
                prefill_epoch=share.prefill_epoch,
                decode_epoch=self._decode_epoch,
                decode_endpoint=self._decode_endpoint,
                grant_epoch=share.grant_epoch,
                endpoint=full.endpoint,
                first_page=share.index * per_full,
                num_pages=per_full,
                swa_endpoint=swa.endpoint if swa is not None else "",
                swa_first_page=share.index * per_swa,
                swa_num_pages=per_swa,
                pd_in_flight=self._pd_in_flight(),
            ),
        )

    def _refuse(self, req: L2ExtGrantReq, reason: str) -> None:
        self.stats["refused"] += 1
        logger.warning(
            "[l2-ext] slab refuses a share to %s: %s", req.reply_endpoint, reason
        )
        self._send(
            req.reply_endpoint,
            L2ExtGrant(
                prefill_epoch=req.prefill_epoch,
                decode_epoch=self._decode_epoch,
                decode_endpoint=self._decode_endpoint,
                refused=reason,
            ),
        )

    def _fence(self, share: _Share, reason: str) -> None:
        share.fenced = True
        self.stats[reason] += 1
        for queued in [q for q in self._queue if q.share is share]:
            self._queue.remove(queued)
            share.spills -= 1
            self._spill_done(share, queued.spill.seq, ok=False, deferred=True)
        self._drop_drained_shares()

    def _drop_drained_shares(self) -> None:
        for index, share in list(self._shares.items()):
            if share.fenced and not share.busy:
                del self._shares[index]

    def _expire_leases(self, now: float) -> None:
        for share in list(self._shares.values()):
            if not share.fenced and now - share.renewed_at > LEASE_S:
                logger.warning(
                    "[l2-ext] slab share %d of %s expired: no heartbeat for %.0fs",
                    share.index,
                    share.reply_endpoint,
                    now - share.renewed_at,
                )
                self._fence(share, "expired")

    def _absolute(
        self, share: _Share, slots: List[int], *, swa: bool
    ) -> Optional[List[int]]:
        """Pool page ids of share-relative ``slots``; None if any is outside."""
        per = self._per_share[swa]
        if any(not 0 <= s < per for s in slots) or len(set(slots)) != len(slots):
            return None
        return [share.index * per + s for s in slots]

    # ----- spills ---------------------------------------------------------------

    def _on_spill(self, spill: L2ExtSpill, now: float) -> None:
        self.stats["spills"] += 1
        share = self._share_by_grant(spill.prefill_epoch, spill.grant_epoch)
        if share is None:
            logger.warning(
                "[l2-ext] slab: spill %d of an unknown or fenced share (prefill "
                "epoch %x, grant %x), declined",
                spill.seq,
                spill.prefill_epoch,
                spill.grant_epoch,
            )
            self.stats["spill_failed"] += 1
            # Never started, so no slot was written.
            self._send(
                spill.reply_endpoint,
                L2ExtSpillDone(seq=spill.seq, ok=False, deferred=True),
            )
            return
        if (
            self._absolute(share, spill.slots, swa=False) is None
            or (spill.swa_slots and self._pools[1] is None)
            or self._absolute(share, spill.swa_slots, swa=True) is None
        ):
            self.stats["spill_failed"] += 1
            self._spill_done(share, spill.seq, ok=False)
            return
        full, swa = self._pools
        nbytes = len(spill.slots) * full.page_bytes + (
            len(spill.swa_slots) * swa.page_bytes if spill.swa_slots else 0
        )
        share.spills += 1
        self._queue.append(
            _Queued(share=share, spill=spill, queued_at=now, nbytes=nbytes)
        )

    def _start_queued_spills(self, now: float) -> None:
        """Start queued spills in order, while the rank has no more P/D
        receives in flight than allowed and the byte-rate cap has room."""
        for queued in list(self._queue):
            if now - queued.queued_at > self._max_queue_s:
                self._queue.remove(queued)
                queued.share.spills -= 1
                self.stats["spill_deferred"] += 1
                self._spill_done(
                    queued.share, queued.spill.seq, ok=False, deferred=True
                )
                self._drop_drained_shares()
        if not self._queue:
            return
        running = sum(1 for op in self._ops if op.is_spill)
        while self._queue and running < _MAX_SPILL_READS:
            queued = self._next_startable()
            if queued is None:
                return
            if self._pd_in_flight() > self._pd_queue_max:
                self.stats["paced_pd"] += 1
                return
            if not self._bucket.take(queued.nbytes, now):
                self.stats["paced_rate"] += 1
                return
            self._queue.remove(queued)
            self._start_spill(queued, now)
            running += 1

    def _next_startable(self) -> Optional[_Queued]:
        """The oldest queued spill whose share has spill room and whose slots
        no settling read or registration still owns."""
        per_share: Dict[int, int] = collections.Counter(
            op.share.index for op in self._ops if op.is_spill
        )
        for queued in self._queue:
            spill = queued.spill
            if per_share[queued.share.index] >= _MAX_SPILLS_PER_SHARE:
                continue
            slots = self._slot_keys(queued.share, spill.slots, spill.swa_slots)
            if not self._busy_slots.intersection(slots):
                return queued
        return None

    def _slot_keys(self, share: _Share, slots: List[int], swa_slots: List[int]):
        return [(False, p) for p in self._absolute(share, slots, swa=False)] + [
            (True, p) for p in self._absolute(share, swa_slots, swa=True) or []
        ]

    def _start_spill(self, queued: _Queued, now: float) -> None:
        share, spill = queued.share, queued.spill
        op = _Op(
            share=share,
            seq=spill.seq,
            is_spill=True,
            transfer_ids=[],
            slots=self._slot_keys(share, spill.slots, spill.swa_slots),
            started_at=now,
        )
        parts = [(False, spill.endpoint, spill.pages, spill.slots)]
        if spill.swa_slots:
            parts.append((True, spill.swa_endpoint, spill.swa_pages, spill.swa_slots))
        for swa, endpoint, pages, slots in parts:
            transfer = self._pools[swa].transfer
            req_id = f"l2s:{spill.prefill_epoch:x}:{spill.seq}" + (
                ":swa" if swa else ""
            )
            try:
                transfer.start_read(
                    req_id,
                    spill.uuid,
                    endpoint,
                    list(pages),
                    self._absolute(share, slots, swa=swa),
                )
            except Exception as exc:  # noqa: BLE001 - the spill fails, the slab lives
                logger.warning(
                    "[l2-ext] slab cannot start spill read %s: %s", req_id, exc
                )
                op.failed = True
                break
            op.transfer_ids.append((transfer, req_id))
        self.stats["spill_reads"] += 1
        self.stats["spill_bytes"] += queued.nbytes
        self._track(op)

    def _spill_done(
        self, share: _Share, seq: int, *, ok: bool, deferred: bool = False
    ) -> None:
        self._send(
            share.reply_endpoint, L2ExtSpillDone(seq=seq, ok=ok, deferred=deferred)
        )

    # ----- fills ----------------------------------------------------------------

    def _on_fill(self, fill: L2ExtFill, now: float) -> None:
        self.stats["fills"] += 1
        share = self._share_by_grant(fill.prefill_epoch, fill.grant_epoch)
        if share is None:
            self.stats["fill_failed"] += 1
            logger.warning(
                "[l2-ext] slab: fill %d of an unknown or fenced share, refused",
                fill.seq,
            )
            self._send(fill.reply_endpoint, L2ExtFillReady(seq=fill.seq, ok=False))
            return
        full_ids = self._absolute(share, fill.slots, swa=False)
        swa_ids = self._absolute(share, fill.swa_slots, swa=True)
        if (
            full_ids is None
            or swa_ids is None
            or (fill.swa_slots and self._pools[1] is None)
            or share.fills >= _MAX_FILLS_PER_SHARE
        ):
            self.stats["fill_failed"] += 1
            self._send(share.reply_endpoint, L2ExtFillReady(seq=fill.seq, ok=False))
            return
        op = _Op(
            share=share,
            seq=fill.seq,
            is_spill=False,
            transfer_ids=[],
            slots=self._slot_keys(share, fill.slots, fill.swa_slots),
            started_at=now,
        )
        parts = [(False, fill.uuid, full_ids)]
        if fill.swa_slots:
            parts.append((True, fill.swa_uuid, swa_ids))
        for swa, uuid, ids in parts:
            transfer = self._pools[swa].transfer
            req_id = f"l2f:{fill.prefill_epoch:x}:{fill.seq}" + (":swa" if swa else "")
            try:
                transfer.register_read(req_id, uuid, ids)
            except Exception as exc:  # noqa: BLE001 - the fill is refused
                logger.warning("[l2-ext] slab cannot register fill %s: %s", req_id, exc)
                op.failed = True
                break
            op.transfer_ids.append((transfer, req_id))
        share.fills += 1
        self._track(op)
        if op.failed:
            self.stats["fill_failed"] += 1
        self._send(share.reply_endpoint, L2ExtFillReady(seq=fill.seq, ok=not op.failed))

    # ----- work in flight ---------------------------------------------------------

    def _track(self, op: _Op) -> None:
        self._ops.append(op)
        self._busy_slots.update(op.slots)

    def _poll_ops(self, now: float) -> None:
        """Retire the reads and registrations raiden reports settled. Until
        then their slots stay owned, whatever the prefill does."""
        for op in list(self._ops):
            statuses = []
            for transfer, req_id in op.transfer_ids:
                try:
                    statuses.append(transfer.poll_transfer(req_id))
                except Exception as exc:  # noqa: BLE001 - retried next step
                    logger.warning("[l2-ext] slab cannot poll %s: %s", req_id, exc)
                    statuses.append(None)
            if None in statuses:
                continue
            for transfer, req_id in op.transfer_ids:
                transfer.forget_transfer(req_id)
            self._ops.remove(op)
            self._busy_slots.difference_update(op.slots)
            ok = not op.failed and "failed" not in statuses
            if op.is_spill:
                op.share.spills -= 1
                if ok:
                    self.stats["spilled_pages"] += len(op.slots)
                else:
                    self.stats["spill_failed"] += 1
                self._spill_done(op.share, op.seq, ok=ok)
            else:
                op.share.fills -= 1
        self._drop_drained_shares()

    def _log_stats(self, now: float) -> None:
        if now - self._last_log < _LOG_INTERVAL_S:
            return
        self._last_log = now
        live = sum(1 for s in self._shares.values() if not s.fenced)
        logger.info(
            "[l2-ext] slab shares=%d/%d queued=%d in_flight=%d "
            "agent_wakeups=%d agent_busy_ms=%d %s",
            live,
            self._num_shares,
            len(self._queue),
            len(self._ops),
            self._wakeups,
            self._busy_us // 1000,
            " ".join(f"{k}={v}" for k, v in self.stats.items() if v),
        )


def slab_page_counts(
    *,
    budget_bytes: float,
    full_page_bytes: int,
    swa_page_bytes: int,
    full_pages_per_window_page: int,
) -> Tuple[int, int]:
    """(full pages, sliding-window pages) of a slab of ``budget_bytes``. Every
    stored segment that is a resume point holds a whole window, whatever its
    length, so window pages are sized by count against the full pages, not by
    the device pools' bytes: split by bytes, the window pages hold far fewer
    windows than the segments need, and the index evicts segments for window
    room long before the full pages fill."""
    if not swa_page_bytes:
        return int(budget_bytes // full_page_bytes), 0
    per_window = max(1, full_pages_per_window_page)
    full_pages = int(budget_bytes // (full_page_bytes + swa_page_bytes / per_window))
    return full_pages, full_pages // per_window


def _slab_pool(device_pool: Any, num_pages: int, local_ip: str) -> SlabPool:
    from sglang_tpu.disaggregation.l2_extension.page_format import page_bytes
    from sglang_tpu.raiden_transfer import RaidenKVTransfer

    nbytes = page_bytes(device_pool)
    transfer = RaidenKVTransfer(device_pool, num_pages, serve_host_reads=True)
    return SlabPool(
        transfer=transfer,
        num_pages=num_pages,
        page_bytes=nbytes,
        endpoint=transfer.host_control_address(local_ip),
    )


def build_decode_slab(*, scheduler: Any, channel: Any, lockstep: Any) -> DecodeL2Slab:
    """Build this decode rank's slab over its device pools' page shapes and
    bind it to ``channel``; the agent thread is started by the caller. On a
    hybrid model the budget holds one sliding-window page per
    SGLANG_L2_EXT_DECODE_FULL_PAGES_PER_WINDOW_PAGE full pages
    (slab_page_counts)."""
    import torch.distributed as dist

    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.disaggregation.l2_extension.page_format import (
        format_tag,
        page_bytes,
    )

    kvcache = scheduler.token_to_kv_pool_allocator.get_kvcache()
    if isinstance(kvcache, SWAKVPool):
        full_pool, swa_pool = kvcache.full_kv_pool, kvcache.swa_kv_pool
    else:
        full_pool, swa_pool = kvcache, None
    full_pages, swa_pages = slab_page_counts(
        budget_bytes=tpu_envs.SGLANG_L2_EXT_DECODE_SIZE_GB.get() * 1e9,
        full_page_bytes=page_bytes(full_pool),
        swa_page_bytes=page_bytes(swa_pool) if swa_pool is not None else 0,
        full_pages_per_window_page=(
            tpu_envs.SGLANG_L2_EXT_DECODE_FULL_PAGES_PER_WINDOW_PAGE.get()
        ),
    )
    local_ip = channel._mgr.local_ip
    full = _slab_pool(full_pool, full_pages, local_ip)
    swa = _slab_pool(swa_pool, swa_pages, local_ip) if swa_pool is not None else None
    server_args = scheduler.server_args
    # The ranks of one decode share its epoch: a prefill tells them apart
    # from other decodes and from this decode's earlier incarnations by it.
    epoch = lockstep.reduce([[secrets.randbits(62) | 1]], dist.ReduceOp.MIN)[0][0]
    ranks_per_host = max(1, server_args.tp_size // max(1, server_args.nnodes))
    slab = DecodeL2Slab(
        full=full,
        swa=swa,
        shares=tpu_envs.SGLANG_L2_EXT_DECODE_SHARES.get(),
        decode_epoch=epoch,
        decode_endpoint=channel.reply_endpoint(),
        format_tag=format_tag(
            device_pools=(full_pool, swa_pool),
            model_path=server_args.model_path,
            revision=server_args.revision,
        ),
        send=channel.send,
        pd_in_flight=channel.pd_transfers_in_flight,
        rx_bytes_per_s=tpu_envs.SGLANG_L2_EXT_SPILL_RX_LIMIT_MBPS.get()
        * 1e6
        / ranks_per_host,
        pd_queue_max=tpu_envs.SGLANG_L2_EXT_SPILL_PD_QUEUE_MAX.get(),
    )
    channel.bind_slab(slab)
    logger.info(
        "[l2-ext] slab ready: %d full pages (%.2f GB)%s in %d shares, epoch %x",
        full.num_pages,
        full.num_pages * full.page_bytes / 1e9,
        f", {swa.num_pages} sliding-window pages ({swa.num_pages * swa.page_bytes / 1e9:.2f} GB)"
        if swa is not None
        else "",
        slab._num_shares,
        epoch,
    )
    return slab
