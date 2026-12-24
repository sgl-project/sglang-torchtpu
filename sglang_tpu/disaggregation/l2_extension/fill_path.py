"""Prefill side of the fill: read a prompt's pages back from decode DRAM.

When a request reaches the bootstrap queue, the ranks agree on how deep it
resumes from this engine's own cache, and look its prompt up in the remote
index (remote_index.py). If the index resumes it at least
``SGLANG_L2_EXT_FILL_MIN_PAGES`` deeper, the prefill asks the decode that
holds those pages to register them (L2EXT_FILL), reads them into reserved host
pages, and inserts them as a host-only path before the request leaves the
bootstrap queue; normal admission then loads them into HBM. The pages are
local again, so their index entries go: the tier is exclusive.

The room stays in Bootstrapping until the fill settles, for at most
``SGLANG_L2_EXT_FILL_TIMEOUT_S``; a fill that does not make it in time is
given up and the request computes its prompt. Fills read in the direction P/D
transfers leave idle (decode to prefill).

Every rank takes each step of a fill (open, reserve, start, insert, give up)
in the same scheduler step, after the ranks reduced their local view.
"""

from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List, Optional, Sequence

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    host_page_ids,
    offer_limit,
    prefix_radix_key,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    alloc_host_pages_agreed,
)
from sglang_tpu.disaggregation.l2_extension.context import (
    LATENCY_BUCKETS,
    PrefillL2Context,
    latency_bucket,
    log_stats,
)
from sglang_tpu.disaggregation.l2_extension.decode_registry import grant_base
from sglang_tpu.disaggregation.l2_extension.host_tier import (
    host_backed_path,
    insert_host_path,
    lock_path,
    unlock_path,
)
from sglang_tpu.disaggregation.l2_extension.remote_index import (
    FillPlan,
    chain_hashes,
    chain_root,
)
from sglang_tpu.disaggregation.raiden.l2_extension_channel import fill_req_id
from sglang_tpu.disaggregation.raiden.serde import L2ExtFill, L2ExtGrant
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Arbitrary: the share of the prefill's host pool that landings of fills in
# flight may hold, leaving the rest for the prefill's own backups.
_MAX_INFLIGHT_POOL_FRACTION = 0.5
# Arbitrary, far past one message round trip: a decode that has not answered
# a FILL by then (restarted, unreachable) is given up on.
_ANSWER_TIMEOUT_S = 10.0


def _fill_uuid(prefill_epoch: int, seq: int, *, swa: bool) -> int:
    payload = f"fill:{prefill_epoch}:{seq}:{int(swa)}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return (int.from_bytes(digest, "little") & ((1 << 63) - 1)) or 1


class _Fill(msgspec.Struct):
    """One request's fill: pages [plan.first_page, plan.end_page) from one
    decode, joined to the prefill's own host-backed prefix before it."""

    seq: int
    room: int
    plan: FillPlan
    # This rank's share the FILL went to, whose base the read adds to the
    # slots; None when no FILL went out (no share, or the send failed).
    grant: Optional[L2ExtGrant]
    # Host KV indices of the prefill's own prefix the fill joins; ``locks``
    # host-lock that path until the insert.
    have_indices: Any
    locks: List[Any]
    opened_at: float
    # Host KV indices reserved for the filled pages and the window, None
    # until every rank's decode registered them.
    new_indices: Any = None
    swa_indices: Any = None
    read_ids: List[str] = msgspec.field(default_factory=list)
    started: bool = False
    # Set once every rank saw the reads settle: True only if all succeeded.
    agreed_done: Optional[bool] = None


class _FilledPin(msgspec.Struct, frozen=True):
    """A committed fill's tree lock, held until its request leaves the queues."""

    req: Any
    node_id: int
    receipt: Any
    num_tokens: int
    swa_tokens: int


class PrefillFillPath:
    def __init__(self, ctx: PrefillL2Context, *, timeout_s: float) -> None:
        self._ctx = ctx
        self._cache = ctx.cache
        self._tier = ctx.tier
        self._channel = ctx.channel
        self._lockstep = ctx.lockstep
        self._index = ctx.index
        self._page_size = ctx.page_size
        self._host_pool = ctx.host_pool
        self._swa_host_pool = ctx.swa_host_pool
        self._timeout_s = timeout_s
        self._min_pages = tpu_envs.SGLANG_L2_EXT_FILL_MIN_PAGES.get()
        self._max_inflight_tokens = int(
            _MAX_INFLIGHT_POOL_FRACTION * self._host_pool.size
        )
        self._max_inflight_swa_tokens = (
            int(_MAX_INFLIGHT_POOL_FRACTION * self._swa_host_pool.size)
            if self._swa_host_pool is not None
            else 0
        )
        self._fills: Dict[int, _Fill] = {}
        # Rooms looked up already: a room is looked up once, when it first
        # appears in the queue.
        self._seen: set = set()
        self._pins: Dict[int, _FilledPin] = {}
        # Fills of dropped requests, in the same order on every rank: their
        # landings are freed once no rank's read can still write them.
        self._zombies: List[_Fill] = []
        self._next_seq = 1
        self.stats = dict.fromkeys(
            (
                "lookups",
                "hits",
                "fills",
                "filled_tokens",
                "filled_swa_tokens",
                "refused",
                "no_memory",
                "over_budget",
                "timeouts",
                "failed",
                "integrity_failures",
                "unbacked_prefix",
                *(f"fill_{bucket}" for bucket in LATENCY_BUCKETS),
            ),
            0,
        )
        self._last_log = [0.0]

    # ----- bootstrap-queue hooks -------------------------------------------------

    def advance(self, reqs: List[Any], *, waiting_reqs: Sequence[Any]) -> None:
        """One scheduler step over the bootstrap queue, in queue order on
        every rank; ``waiting_reqs`` is the scheduler's waiting queue."""
        self.free_settled_landings()
        self._unpin_departed(queued_reqs=[*reqs, *waiting_reqs])
        log_stats(self._stats_line(), "fill", self._last_log)
        fresh = [req for req in reqs if req.bootstrap_room not in self._seen]
        fills = [
            self._fills[r.bootstrap_room]
            for r in reqs
            if r.bootstrap_room in self._fills
        ]
        if not fresh and not fills:
            return
        now = time.monotonic()
        rows = [self._local_coverage(req) for req in fresh]
        rows += [self._local_progress(fill, now) for fill in fills]
        low = self._lockstep.reduce(
            [[v for row in rows for v in row]], dist.ReduceOp.MIN
        )[0]
        for i, req in enumerate(fresh):
            covered, have = low[2 * i], low[2 * i + 1]
            self._seen.add(req.bootstrap_room)
            self._look_up(req, covered=covered, have=have)
        base = 2 * len(fresh)
        ready = []
        for i, fill in enumerate(fills):
            answered, registered, settled, done = low[base + 4 * i : base + 4 * i + 4]
            if settled < 0:
                self.stats["timeouts"] += 1
                self._abandon(fill)
            elif not fill.started and answered:
                if registered:
                    ready.append(fill)
                else:
                    self.stats["refused"] += 1
                    self._abandon(fill)
            elif fill.started and settled:
                fill.agreed_done = bool(done)
                self._channel.resolve_fill(fill.room)
        if ready:
            self._start_agreed_reads(ready)

    def _local_coverage(self, req: Any) -> List[int]:
        """[pages resumed from the device and host tiers, pages of those
        whose KV is a completed host copy] on this rank. Matching can split
        a node, so every rank matches."""
        page = self._page_size
        tokens = offer_limit(req=req, page_size=page)
        if tokens <= 0:
            return [0, 0]
        key = prefix_radix_key(req=req, num_tokens=tokens)
        match, path = self._match_host_backed(key, tokens)
        have = sum(node.num_tokens for node in path)
        return [(match.device_prefix_len + match.host_hit_length) // page, have // page]

    def _match_host_backed(self, key: Any, max_tokens: int):
        """Match ``key`` (which splits the node it ends in) and take the
        nodes from the root whose FULL KV is a completed host copy, up to
        ``max_tokens``: (the match, those nodes)."""
        match = self._cache.match_prefix(MatchPrefixParams(key=key))
        if match.last_visited_node_id is None:
            return match, []
        return match, host_backed_path(
            self._tier, match.last_visited_node_id, max_tokens
        )

    def _local_progress(self, fill: _Fill, now: float) -> List[int]:
        """[decode answered, registered, reads settled, reads done] on this
        rank; a rank past the timeout reports -1 as settled, which every rank
        reads as giving up."""
        if fill.agreed_done is not None:
            return [0, 0, 0, 0]
        if now - fill.opened_at > self._timeout_s:
            return [0, 0, -1, 0]
        if not fill.started:
            ready = self._channel.fill_ready(fill.seq)
            if ready is None and (
                fill.grant is None or now - fill.opened_at > _ANSWER_TIMEOUT_S
            ):
                # No answer will come: refused on this rank, so on every rank.
                return [1, 0, 0, 0]
            return [int(ready is not None), int(bool(ready)), 0, 0]
        done = self._channel.poll_host_reads(fill.read_ids)
        return [0, 0, int(done is not None), int(done is True)]

    def _look_up(self, req: Any, *, covered: int, have: int) -> None:
        """Open a fill for a room whose prompt the index resumes at least
        ``SGLANG_L2_EXT_FILL_MIN_PAGES`` past what is local; settle the room
        otherwise. Every rank looks up the same replicated index."""
        room = req.bootstrap_room
        limit = offer_limit(req=req, page_size=self._page_size)
        if limit <= 0:
            self._channel.resolve_fill(room)
            return
        # Every whole page of the prompt: a run comes back even when its last
        # page holds the prompt's last token, which the prefill computes, so
        # ghosts are looked for on all of them and the index up to ``limit``.
        whole = len(req.origin_input_ids) // self._page_size * self._page_size
        all_hashes, _ = chain_hashes(
            req.origin_input_ids[:whole],
            page_size=self._page_size,
            start=chain_root(req.extra_key, req.cache_salt),
        )
        hashes = all_hashes[: limit // self._page_size]
        # Counted with or without a decode: a returning run nobody kept.
        self._ctx.policy.reach_ghosts(
            all_hashes, first_page=covered, now=self._ctx.clock.now
        )
        if not self._index.decodes():
            self._channel.resolve_fill(room)
            return
        self.stats["lookups"] += 1
        plan = self._index.lookup(
            hashes, first_page=have, min_end_page=covered + self._min_pages
        )
        if plan is None:
            self._channel.resolve_fill(room)
            return
        self.stats["hits"] += 1
        if not self._within_budget(plan):
            self.stats["over_budget"] += 1
            self._channel.resolve_fill(room)
            return
        self._open(req, plan, have=have)

    def _within_budget(self, plan: FillPlan) -> bool:
        page = self._page_size
        tokens = (plan.end_page - plan.first_page) * page
        swa_tokens = len(plan.swa_slots) * page
        return (
            self._inflight_tokens() + tokens <= self._max_inflight_tokens
            and self._inflight_swa_tokens() + swa_tokens
            <= self._max_inflight_swa_tokens
        )

    def _open(self, req: Any, plan: FillPlan, *, have: int) -> None:
        page = self._page_size
        _, path = self._match_host_backed(
            prefix_radix_key(req=req, num_tokens=have * page), have * page
        )
        have_indices = [
            self._tier.host_indices(node.node_id, ComponentType.FULL) for node in path
        ]
        have_tensor = (
            torch.cat(have_indices)
            if have_indices
            else torch.empty(0, dtype=torch.int64)
        )
        if len(have_tensor) != have * page:
            # The ranks agreed on the coverage of this step's tree, the same
            # on every rank: not reachable unless the tree changed since.
            logger.warning(
                "L2 fill of room %s lost its host prefix", req.bootstrap_room
            )
            self._channel.resolve_fill(req.bootstrap_room)
            return
        fill = _Fill(
            seq=self._next_seq,
            room=req.bootstrap_room,
            plan=plan,
            grant=None,
            have_indices=have_tensor,
            locks=lock_path(self._cache, path),
            opened_at=time.monotonic(),
        )
        self._next_seq += 1
        for segment in plan.segments:
            segment.pins += 1
        self._index.touch(plan.segments)
        self._fills[fill.room] = fill
        # A rank whose decode share is gone sends nothing, and every rank
        # gives the fill up in the next step.
        peer = self._ctx.registry.peer(plan.decode)
        if peer is None:
            return
        endpoint, grant = peer
        sent = self._channel.send_fill(
            endpoint,
            L2ExtFill(
                prefill_epoch=self._ctx.prefill_epoch,
                grant_epoch=grant.grant_epoch,
                reply_endpoint=self._channel.reply_endpoint(),
                seq=fill.seq,
                uuid=_fill_uuid(self._ctx.prefill_epoch, fill.seq, swa=False),
                slots=plan.slots,
                swa_uuid=_fill_uuid(self._ctx.prefill_epoch, fill.seq, swa=True)
                if plan.swa_slots
                else 0,
                swa_slots=plan.swa_slots,
            ),
        )
        if sent:
            fill.grant = grant

    def _start_agreed_reads(self, fills: List[_Fill]) -> None:
        """Reserve landing pages and start the reads of fills every rank's
        decode registered; one any rank cannot serve is given up by all."""
        fills = [fill for fill in fills if self._reserve_landing(fill)]
        started = self._lockstep.reduce(
            [[int(self._start_reads(fill))] for fill in fills], dist.ReduceOp.MIN
        )
        for fill, (ok,) in zip(fills, started):
            if not ok:
                self.stats["failed"] += 1
                self._abandon(fill)

    def _reserve_landing(self, fill: _Fill) -> bool:
        page = self._page_size
        full_tokens = (fill.plan.end_page - fill.plan.first_page) * page
        swa_tokens = len(fill.plan.swa_slots) * page
        self._make_host_room(self._host_pool, full_tokens, ComponentType.FULL)
        self._make_host_room(self._swa_host_pool, swa_tokens, ComponentType.SWA)
        landings = alloc_host_pages_agreed(
            lockstep=self._lockstep,
            pools=[(self._host_pool, full_tokens), (self._swa_host_pool, swa_tokens)],
        )
        if landings is None:
            self.stats["no_memory"] += 1
            self._abandon(fill)
            return False
        fill.new_indices, fill.swa_indices = landings
        return True

    def _make_host_room(self, pool: Any, tokens: int, component: ComponentType) -> None:
        """Evict from ``pool`` until every rank has room for ``tokens``; full
        pages the device still holds are reclaimed when eviction is not enough
        (under write-through most of a small host pool copies the device)."""
        if not tokens:
            return
        short = self._lockstep.max(max(0, tokens - pool.available_size()))
        if not short:
            return
        freed = self._cache.evict_host(short, component)
        if freed < short and component == ComponentType.FULL:
            self._tier.reclaim_device_copies(self._cache, short - freed)

    def _start_reads(self, fill: _Fill) -> bool:
        """Start the fill's native reads from the slots this rank's decode
        registered: the full pages, then the window of a hybrid model."""
        fill.started = True
        peer = self._ctx.registry.peer(fill.plan.decode)
        grant = fill.grant
        # The decode registered the slots of the share the FILL named; a share
        # issued anew since would place them elsewhere.
        if peer is None or grant is None or peer[1].grant_epoch != grant.grant_epoch:
            return False
        parts = [(False, grant.endpoint, fill.plan.slots, fill.new_indices)]
        if fill.plan.swa_slots:
            parts.append(
                (True, grant.swa_endpoint, fill.plan.swa_slots, fill.swa_indices)
            )
        for swa, endpoint, slots, indices in parts:
            pool = self._swa_host_pool if swa else self._host_pool
            base = grant_base(grant, swa=swa)
            read_id = fill_req_id(fill.room, swa=swa)
            # A read that started keeps its landing owned even when the other
            # one of the fill does not start.
            if not self._channel.start_host_read(
                read_id,
                _fill_uuid(self._ctx.prefill_epoch, fill.seq, swa=swa),
                endpoint,
                [base + slot for slot in slots],
                host_page_ids(pool, indices),
                swa=swa,
            ):
                return False
            fill.read_ids.append(read_id)
        return True

    def insert_filled_prefix(self, req: Any) -> bool:
        """Insert the request's filled pages as it leaves bootstrap; whether a
        fill was inserted."""
        fill = self._fills.pop(req.bootstrap_room, None)
        if fill is None:
            return False
        if not fill.agreed_done:
            self.stats["failed"] += int(fill.agreed_done is False)
            self._discard(fill)
            return False
        restored = False
        try:
            self._channel.restore_host_metadata(
                host_page_ids(self._host_pool, fill.new_indices), fill.plan.metadata
            )
            self._channel.restore_host_metadata(
                host_page_ids(self._swa_host_pool, fill.swa_indices)
                if fill.swa_indices is not None
                else [],
                fill.plan.swa_metadata,
                swa=True,
            )
            restored = True
        except Exception:  # noqa: BLE001 - decline on every rank before insertion
            logger.exception("Cannot restore filled host page metadata")
        if not self._lockstep.all(restored):
            self.stats["integrity_failures"] += 1
            self._discard(fill)
            return False
        page = self._page_size
        key = prefix_radix_key(req=req, num_tokens=fill.plan.end_page * page)
        if not self._prefix_backed(key):
            self.stats["unbacked_prefix"] += 1
            self._discard(fill)
            return False
        node_id = insert_host_path(
            self._cache,
            key,
            torch.cat([fill.have_indices, fill.new_indices]),
            page,
            swa_indices=fill.swa_indices,
            reused_tokens=len(fill.have_indices),
        )
        unlock_path(self._cache, fill.locks)
        self._unpin_segments(fill)
        for segment in fill.plan.segments:
            segment.filled = True
        if node_id is None:
            self.stats["failed"] += 1
            return False
        # The pages are local again: the tier is exclusive.
        self._index.drop_segments(fill.plan.segments)
        swa_tokens = len(fill.plan.swa_slots) * page
        self._pins[req.bootstrap_room] = _FilledPin(
            req=req,
            node_id=node_id,
            receipt=self._cache.inc_host_lock_ref(node_id).to_dec_params(),
            num_tokens=len(fill.new_indices),
            swa_tokens=swa_tokens,
        )
        self.stats["fills"] += 1
        self.stats["filled_tokens"] += len(fill.new_indices)
        self.stats["filled_swa_tokens"] += swa_tokens
        self.stats[f"fill_{latency_bucket(time.monotonic() - fill.opened_at)}"] += 1
        return True

    def _prefix_backed(self, key: Any) -> bool:
        """Whether every node the tree already holds on ``key``'s path has a
        completed host copy. A host-only path below a node on the device
        without one would be orphaned when write-through eviction deletes
        that node, so the fill is given up instead; the tree is the same on
        every rank, and so is the outcome."""
        match = self._cache.match_prefix(MatchPrefixParams(key=key))
        if match.last_visited_node_id is None:
            return True
        return all(
            node.host_backed for node in self._tier.path(match.last_visited_node_id)
        )

    def drop_departed(self, queued_reqs: Sequence[Any]) -> None:
        """Drop the fills of requests that left the bootstrap queue without a
        commit (failed or aborted). Queue membership is the same on every
        rank, so the drop is in step."""
        queued = {req.bootstrap_room for req in queued_reqs}
        for room in [room for room in self._fills if room not in queued]:
            self._discard(self._fills.pop(room))
        self._seen.intersection_update(queued)

    def release_all(self) -> None:
        """Before a cache reset or memory release, which core issues only on
        an idle engine: no fill may be in flight."""
        if self._fills or self._zombies:
            raise RuntimeError("L2 fills are in flight; the engine is not idle")
        self._seen.clear()
        for room in list(self._pins):
            self._unpin(room)

    def holds_work(self) -> bool:
        """Fills in flight or landings outside the tree; the same on every rank."""
        return bool(self._zombies) or bool(self._fills)

    def free_settled_landings(self) -> None:
        """Free the landings of dropped fills in the step in which their reads
        settled on every rank: host evictions depend on the free room, so the
        ranks' pools must stay equal."""
        if not self._zombies and not self._fills:
            return
        self._channel.drain_host_reads()
        if not self._zombies:
            return
        settled = self._lockstep.reduce(
            [
                [int(self._channel.poll_host_reads(fill.read_ids) is not None)]
                for fill in self._zombies
            ],
            dist.ReduceOp.MIN,
        )
        keep = []
        for fill, (done,) in zip(self._zombies, settled):
            if done:
                self._channel.forget_host_reads(fill.read_ids)
                self._free_landing(fill)
            else:
                keep.append(fill)
        self._zombies = keep

    # ----- helpers ------------------------------------------------------------------

    def _inflight_tokens(self) -> int:
        page = self._page_size
        return (
            sum(
                (f.plan.end_page - f.plan.first_page) * page
                for f in self._fills.values()
            )
            + sum(p.num_tokens for p in self._pins.values())
            + sum(len(f.new_indices) for f in self._zombies)
        )

    def _inflight_swa_tokens(self) -> int:
        page = self._page_size
        return page * sum(
            len(f.plan.swa_slots) for f in (*self._fills.values(), *self._zombies)
        ) + sum(p.swa_tokens for p in self._pins.values())

    def _abandon(self, fill: _Fill) -> None:
        self._fills.pop(fill.room, None)
        self._discard(fill)
        self._channel.resolve_fill(fill.room)

    def _discard(self, fill: _Fill) -> None:
        unlock_path(self._cache, fill.locks)
        self._unpin_segments(fill)
        if fill.new_indices is not None:
            # Freed by free_settled_landings once every rank's read settled.
            self._zombies.append(fill)

    def _unpin_segments(self, fill: _Fill) -> None:
        for segment in fill.plan.segments:
            segment.pins -= 1
        self._channel.forget_fill(fill.seq)

    def _free_landing(self, fill: _Fill) -> None:
        self._host_pool.free(fill.new_indices)
        if fill.swa_indices is not None:
            self._swa_host_pool.free(fill.swa_indices)

    def _unpin(self, room: int) -> None:
        pin = self._pins.pop(room, None)
        if pin is not None:
            self._cache.dec_host_lock_ref(pin.node_id, pin.receipt)

    def _unpin_departed(self, *, queued_reqs: List[Any]) -> None:
        """Unlock the paths of requests no longer queued: admission locked the
        path for the request before it left the waiting queue, or it is gone."""
        if not self._pins:
            return
        queued = {id(req) for req in queued_reqs}
        for room, pin in list(self._pins.items()):
            if id(pin.req) not in queued:
                self._unpin(room)

    def _stats_line(self) -> Dict[str, int]:
        line = dict(self.stats)
        ghost_tokens = self._ctx.policy.stats["ghost_hit_tokens"]
        filled = line["filled_tokens"]
        # Reusable coverage: KV that came back and was found remote, in permille.
        line["reusable_coverage_permille"] = (
            filled * 1000 // (filled + ghost_tokens) if filled + ghost_tokens else 0
        )
        line["in_flight"] = len(self._fills)
        return line
