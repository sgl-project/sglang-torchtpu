"""Prefill side of the recall: pull a prefix the decode holds in its DRAM into
the prefill's own DRAM (HiCache host pool), with the sliding window that ends
where the prefix ends on a hybrid model.

The decode names the pushed prefix it holds in its PULL_REQ
(decode_dram_prefix_offerer.py); the prefill asks for the page range it lacks
(PREFIX_PULL), the decode registers those host pages (PREFIX_READY), and the
prefill reads them into reserved host pages and inserts them as a host-only
node before the request leaves the bootstrap queue. Only normal prefill
admission loads these pages into HBM, so the recall uses no device page and no
staging slot on either role.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    log_offload_stats,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    device_resident_tokens,
    host_backed_prefix,
    host_page_ids,
    insert_host_prefix,
    lock_host_path,
    offer_limit,
    prefix_radix_key,
    reclaim_full_host_duplicates,
    unlock_host_path,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    alloc_host_pages_agreed,
)
from sglang_tpu.disaggregation.decode_dram_offload.verify_log import CAUSE_LANDING
from sglang_tpu.disaggregation.raiden.dram_offload_channel import (
    PrefixRegistration,
)

# Arbitrary: the share of the prefill's host pool that landings of in-flight
# recalls may hold, leaving the rest for the prefill's own backups.
_MAX_INFLIGHT_POOL_FRACTION = 0.5

logger = logging.getLogger(__name__)


class _PullProposal(msgspec.Struct, frozen=True):
    """What one rank could pull for a request, before the ranks agree."""

    # The decode's page ids of the whole offered prefix, and of its window.
    blocks: List[int]
    swa_blocks: List[int]
    # This rank's own host-backed prefix: its last node, its pages and its
    # host KV indices per node.
    node: Any
    have_pages: int
    have_indices: List[Any]


class DramPrefixPullPlan(msgspec.Struct):
    """One request's pull: the offered page range asked for and what it joins."""

    # Full pages read from the decode: [first_page, +num_pages), ending at M.
    first_page: int
    num_pages: int
    # The decode's page ids of the asked range.
    remote: List[int]
    # Host KV indices of the prefill's own prefix [0, first_page) the pulled
    # pages join; ``locks`` host-lock that whole path until commit.
    have_indices: Any
    locks: List[Any]
    # Host KV indices reserved for pages [first_page, M), None until every
    # rank has READY.
    new_indices: Any = None
    # Hybrid sliding-window models: the decode's page ids of the window that
    # ends at M, and the host pages reserved for it.
    swa_remote: List[int] = msgspec.field(default_factory=list)
    swa_indices: Any = None
    # The native reads that started; ``started`` once the decode's READY was
    # acted on, while the pull is only asked for before.
    read_ids: List[str] = msgspec.field(default_factory=list)
    started: bool = False
    # Set once every rank saw the read settle: True only if it succeeded everywhere.
    agreed_done: Optional[bool] = None
    ready: Optional[PrefixRegistration] = None


class _RecalledPrefixPin(msgspec.Struct, frozen=True):
    """A committed pull's tree lock, held until its request leaves the queues."""

    req: Any
    node: Any
    receipt: Any
    # Pulled tokens the lock keeps unevictable, full and window.
    num_tokens: int
    swa_tokens: int


class PrefillDramPrefixPuller:
    """Prefill side: recall a prompt prefix the decode holds in RAM into this
    engine's own host pages, for the requests of one bootstrap queue.

    Every rank must make the same tree decisions, so each step of a recall
    (ask, allocate, start, insert, give up) is taken by all ranks in the same
    scheduler step, after they reduced their local view. A hybrid
    sliding-window model's recall also reads the window that ends where the
    offered prefix ends, into the SWA host pool.
    """

    def __init__(self, ctx: DramOffloadWorkerContext) -> None:
        self._channel = ctx.channel
        self._cache = ctx.cache
        self._page_size = ctx.page_size
        self._host_pool = ctx.host_pool
        self._swa_host_pool = ctx.swa_host_pool
        self._window_pages = ctx.window_tokens // ctx.page_size
        self._lockstep = ctx.lockstep
        # Log only (verify_log.py); None unless switched on, on rank 0.
        self._verify = ctx.verify
        # Landing pages of in-flight recalls sit outside the tree until
        # commit, so they are capped to leave host room for the prefill's own
        # backups.
        self._max_inflight_tokens = int(
            _MAX_INFLIGHT_POOL_FRACTION * self._host_pool.size
        )
        self._max_inflight_swa_tokens = (
            int(_MAX_INFLIGHT_POOL_FRACTION * self._swa_host_pool.size)
            if self._swa_host_pool is not None
            else 0
        )
        self._plans: Dict[int, DramPrefixPullPlan] = {}
        # Offers taken off the channel, until every rank holds the room's:
        # the listener thread can drop a room's channel state at any time.
        self._offered: Dict[int, Tuple[List[int], List[int]]] = {}
        # The prompt pages each queued room resumes from without a recall, as
        # the ranks agreed when the room first appeared.
        self._covered_pages: Dict[int, int] = {}
        self._filtered_here = 0
        self._pins: Dict[int, _RecalledPrefixPin] = {}
        # Plans of dropped requests, in the same order on every rank: their
        # landings are freed once no rank's read can still write them.
        self._zombies: List[DramPrefixPullPlan] = []
        self.stats = dict.fromkeys(
            (
                "offers",
                "pulls",
                "pulled_tokens",
                "pulled_swa_tokens",
                "skipped_local_host",
                "filtered_offers",
                "no_memory",
                "over_budget",
                "adopted_backup_tokens",
                "failed",
            ),
            0,
        )
        self._last_log = [0.0]

    # ----- bootstrap-queue hooks (scheduler thread) ----------------------------

    def advance(
        self,
        reqs: List[Any],
        *,
        waiting_reqs: Sequence[Any],
        push_under_pressure: Optional[bool] = None,
    ) -> bool:
        """One scheduler step over the bootstrap queue, in queue order on every
        rank. ``waiting_reqs`` is the scheduler's waiting queue. With a push
        pressure vote, also return whether all ranks must check for a victim.
        READY can reserve pages after the vote, so it requires a fresh check."""
        self.free_settled_host_landings()
        self._unpin_departed(queued_reqs=[*reqs, *waiting_reqs])
        filtered = getattr(self._channel, "filtered_offers", 0)
        if isinstance(filtered, int):
            # Dropped as they arrived; this engine's own drops are added there.
            self.stats["filtered_offers"] = filtered + self._filtered_here
        log_offload_stats(self.stats, "recall", self._last_log)
        if self._verify is not None:
            log_offload_stats(
                self._verify.recalls, "recall-exit", self._verify.last_log["recall"]
            )
        if not reqs and push_under_pressure is None:
            return False
        rooms = [req.bootstrap_room for req in reqs]
        rows = [self._local_recall_flags(room) for room in rooms]
        # A room's coverage is matched once, when it first appears. The queue is
        # the same on every rank, so every rank matches the same rooms in step.
        fresh = [req for req in reqs if req.bootstrap_room not in self._covered_pages]
        rows += [[self._local_covered_pages(req), 0, 0, 0] for req in fresh]
        if push_under_pressure is not None:
            rows.append([int(push_under_pressure), 0, 0, 0])
        agreed = self._lockstep.reduce(rows, dist.ReduceOp.MIN)
        select_push = (
            bool(agreed.pop()[0]) if push_under_pressure is not None else False
        )
        for req, (pages, _, _, _) in zip(fresh, agreed[len(rooms) :]):
            self._covered_pages[req.bootstrap_room] = pages
            self._channel.note_covered_prefix(req.bootstrap_room, pages)
        del agreed[len(rooms) :]
        proposals = {}
        ready = []
        for req, room, (offered, settled, done, ready_in) in zip(reqs, rooms, agreed):
            plan = self._plans.get(room)
            if offered:
                # Every rank holds the offer and the agreed coverage.
                if not self._drop_covered_offer(room):
                    proposals[room] = self._propose_pull(req)
            elif settled and not plan.started:
                # A refused READY: given up before any landing page is
                # reserved, so a refusal evicts nothing from host RAM.
                self.stats["failed"] += 1
                self._abandon_pull(room, outcome="refused")
            elif settled:
                plan.agreed_done = bool(done)
                if self._verify is not None:
                    self._verify.recall_settled(room)
                self._channel.resolve_prefix_pull(room)
            elif ready_in:
                ready.append(room)
        if proposals:
            self._ask_decode_for_agreed_ranges(proposals)
        if ready:
            self._start_agreed_reads(ready)
        return select_push or bool(ready)

    def _local_recall_flags(self, room: int) -> List[int]:
        """[offer to take, read settled, read done, READY in] on this rank."""
        plan = self._plans.get(room)
        if plan is None:
            if room not in self._offered:
                offer = self._channel.take_prefix_offer(room)
                if offer is not None:
                    self._offered[room] = offer
                    if self._verify is not None:
                        self._verify.recall_offer_seen(room)
            # An offer taken before the ranks agreed on the room's coverage.
            # Coverage and offer length are the same on every rank, so a rank
            # still waiting for the offer drops it as it arrives.
            self._drop_covered_offer(room)
            return [int(room in self._offered), 0, 0, 0]
        if not plan.started:
            ready = self._channel.prefix_ready(room)
            if ready is not None and self._verify is not None:
                self._verify.recall_ready(room)
            if ready is not None and ready.refused:
                # A refused pull is settled without a read.
                return [0, 1, 0, 0]
            return [0, 0, 0, int(ready is not None)]
        if plan.agreed_done is not None:
            return [0, 0, 0, 0]
        # A hybrid pull is settled once both its reads are, done if both are.
        done = self._channel.poll_host_reads(plan.read_ids)
        return [0, int(done is not None), int(done is True), 0]

    def _local_covered_pages(self, req: Any) -> int:
        """The prompt pages this rank resumes from without a recall: its device
        and host match up to the longest prefix a decode can offer."""
        page = self._page_size
        tokens = offer_limit(req=req, page_size=page)
        if tokens <= 0:
            return 0
        key = prefix_radix_key(req=req, num_tokens=tokens)
        match = self._cache.match_prefix(MatchPrefixParams(key=key))
        return (match.device_prefix_len + match.host_hit_length) // page

    def _drop_covered_offer(self, room: int) -> bool:
        """Drop a taken offer no longer than the room's agreed coverage: the
        request resumes at least as deep from this engine's own cache."""
        covered = self._covered_pages.get(room)
        offer = self._offered.get(room)
        if covered is None or offer is None or len(offer[0]) > covered:
            return False
        del self._offered[room]
        self._filtered_here += 1
        self.stats["filtered_offers"] += 1
        self._channel.resolve_prefix_pull(room)
        self._log_recall_done(room, "filtered")
        return True

    def _log_recall_done(self, room: int, outcome: str, adopted: int = 0) -> None:
        """Verification log: the room's offer ended this way on this rank."""
        if self._verify is not None:
            self._verify.recall_done(room, outcome=outcome, adopted_tokens=adopted)

    def _propose_pull(self, req: Any) -> Optional[_PullProposal]:
        """What this rank could pull of the offer every rank holds; None when
        it needs nothing. Matching can split a node, so every rank matches."""
        room = req.bootstrap_room
        blocks, swa_blocks = self._offered.pop(room)
        self.stats["offers"] += 1
        page = self._page_size
        tokens = len(blocks) * page
        if self._verify is not None:
            self._verify.recall_proposed(room, offered_tokens=tokens)
        # The prefill computes at least the last prompt token.
        if not 0 < tokens <= offer_limit(req=req, page_size=page):
            self._log_recall_done(room, "offer_too_long")
            return None
        if not self._window_fits_offer(blocks, swa_blocks):
            self._log_recall_done(room, "window_mismatch")
            return None
        key = prefix_radix_key(req=req, num_tokens=tokens)
        match = self._cache.match_prefix(MatchPrefixParams(key=key))
        # Reuse the part of the prefix this engine already holds in host RAM.
        node, have, have_indices = host_backed_prefix(self._cache, key, tokens, page)
        covered = match.device_prefix_len + match.host_hit_length >= tokens
        if covered or (have >= tokens and not swa_blocks):
            self.stats["skipped_local_host"] += 1
            self._log_recall_done(room, "held_locally")
            return None
        if have >= tokens:
            # The full KV is here and only the window is missing: read the
            # full pages again with it, and the insert frees the duplicates.
            node, have, have_indices = self._cache.tree_core.root_node, 0, []
        if self._verify is not None:
            self._verify.recall_proposed(
                room,
                offered_tokens=tokens,
                have_tokens=have,
                device_resident_tokens=device_resident_tokens(
                    self._cache, key, have, tokens, page
                ),
            )
        return _PullProposal(
            blocks=blocks,
            swa_blocks=swa_blocks,
            node=node,
            have_pages=have // page,
            have_indices=have_indices,
        )

    def _window_fits_offer(self, blocks: List[int], swa_blocks: List[int]) -> bool:
        """A hybrid model resumes at the offered length only with the window
        that ends there: the offer must carry one whole window (or the whole
        prefix when that is shorter). A full-only model carries no window."""
        return len(swa_blocks) == min(len(blocks), self._window_pages)

    def _ask_decode_for_agreed_ranges(
        self, proposals: Dict[int, Optional[_PullProposal]]
    ) -> None:
        """Ask the decode for a room's pages only once every rank agreed on
        the range: the offered length, and the shortest local prefix of any
        rank as its start, so that every rank reads the same pages. A rank
        that holds more reads pages it has; the insert frees those."""
        page = self._page_size
        budget = (self._max_inflight_tokens - self._inflight_tokens()) // page
        swa_budget = (
            self._max_inflight_swa_tokens - self._inflight_swa_tokens()
        ) // page
        # MIN of a value and of its negation gives its minimum and maximum.
        rows = [
            [0, 0, 0, 0]
            if p is None
            else [1, len(p.blocks), -len(p.blocks), p.have_pages]
            for p in proposals.values()
        ]
        *agreed, (budget, swa_budget, _, _) = self._lockstep.reduce(
            [*rows, [budget, swa_budget, 0, 0]], dist.ReduceOp.MIN
        )
        asked = []
        for (room, proposal), (ok, want, neg_want, first) in zip(
            proposals.items(), agreed
        ):
            count = want - first
            window = min(want, self._window_pages)
            if not ok or want != -neg_want or count > budget or window > swa_budget:
                self.stats["over_budget"] += int(bool(ok) and want == -neg_want)
                self._channel.resolve_prefix_pull(room)
                # A rank that proposed nothing has logged its own reason.
                self._log_recall_done(
                    room,
                    "other_rank_needs_nothing"
                    if not ok
                    else "ranks_disagree"
                    if want != -neg_want
                    else "over_budget",
                )
                continue
            budget -= count
            swa_budget -= window
            have = (
                torch.cat(proposal.have_indices)
                if proposal.have_indices
                else torch.empty(0, dtype=torch.int64)
            )
            self._plans[room] = DramPrefixPullPlan(
                first_page=first,
                num_pages=count,
                remote=list(proposal.blocks[first:want]),
                have_indices=have[: first * page],
                swa_remote=list(proposal.swa_blocks),
                locks=lock_host_path(self._cache, proposal.node),
            )
            asked.append(room)
            if self._verify is not None:
                self._verify.recall_asked(
                    room, pulled_tokens=count * page, swa_tokens=window * page
                )
        sent = self._lockstep.reduce(
            [
                [
                    int(
                        self._channel.ask_prefix_pull(
                            room, plan.first_page, plan.num_pages
                        )
                    )
                ]
                for room in asked
                for plan in [self._plans[room]]
            ],
            dist.ReduceOp.MIN,
        )
        for room, (ok,) in zip(asked, sent):
            if not ok:
                self._abandon_pull(room, outcome="ask_not_sent")

    def _start_agreed_reads(self, rooms: List[int]) -> None:
        """Reserve landing pages and start the reads of rooms whose READY every
        rank holds; a room any rank cannot serve is given up by all."""
        rooms = [room for room in rooms if self._reserve_host_landing(room)]
        started = self._lockstep.reduce(
            [[int(self._start_read(room))] for room in rooms], dist.ReduceOp.MIN
        )
        for room, (ok,) in zip(rooms, started):
            if not ok:
                self.stats["failed"] += 1
                self._abandon_pull(room, outcome="read_not_started")
            elif self._verify is not None:
                self._verify.recall_read_started(room)

    def insert_recalled_host_prefix(self, req: Any) -> bool:
        """Insert the request's recalled pages; whether a recall was inserted."""
        room = req.bootstrap_room
        plan = self._plans.pop(room, None)
        if plan is None:
            return False
        if not plan.agreed_done:
            self.stats["failed"] += 1
            self._discard_plan(plan)
            self._log_recall_done(
                room, "read_failed" if plan.agreed_done is False else "unsettled"
            )
            return False
        restored = False
        try:
            self._channel.restore_host_metadata(
                host_page_ids(self._host_pool, plan.new_indices),
                plan.ready.page_metadata,
            )
            self._channel.restore_host_metadata(
                host_page_ids(self._swa_host_pool, plan.swa_indices)
                if plan.swa_indices is not None
                else [],
                plan.ready.swa_page_metadata,
                swa=True,
            )
            restored = True
        except Exception:  # noqa: BLE001 - decline on every rank before insertion
            logger.exception("Cannot restore recalled host page metadata")
        if not self._lockstep.all(restored):
            self.stats["failed"] += 1
            self._discard_plan(plan)
            self._log_recall_done(room, "metadata_not_restored")
            return False
        adopted_before = self.stats["adopted_backup_tokens"]
        node, _ = insert_host_prefix(
            self._cache,
            prefix_radix_key(
                req=req,
                num_tokens=(plan.first_page + plan.num_pages) * self._page_size,
            ),
            torch.cat([plan.have_indices, plan.new_indices]),
            self._page_size,
            swa_indices=plan.swa_indices,
            reused_tokens=len(plan.have_indices),
            stats=self.stats,
        )
        inserted = node is not None
        if inserted:
            swa_tokens = len(plan.swa_remote) * self._page_size
            self._pins[req.bootstrap_room] = _RecalledPrefixPin(
                req=req,
                node=node,
                receipt=self._cache.inc_host_lock_ref(node).to_dec_params(),
                num_tokens=plan.num_pages * self._page_size,
                swa_tokens=swa_tokens,
            )
            self.stats["pulls"] += 1
            self.stats["pulled_tokens"] += len(plan.new_indices)
            self.stats["pulled_swa_tokens"] += swa_tokens
        unlock_host_path(self._cache, plan.locks)
        self._log_recall_done(
            room,
            "inserted" if inserted else "not_inserted",
            self.stats["adopted_backup_tokens"] - adopted_before,
        )
        return inserted

    def drop_departed(self, queued_reqs: Sequence[Any]) -> None:
        """Drop the plans of requests that left the bootstrap queue without a
        commit (failed or aborted). Queue membership is the same on every
        rank, so the drop is in step."""
        queued = {req.bootstrap_room for req in queued_reqs}
        for room in [room for room in self._plans if room not in queued]:
            self._discard_plan(self._plans.pop(room))
            self._log_recall_done(room, "request_gone")
        for room in [room for room in self._offered if room not in queued]:
            del self._offered[room]
            self._log_recall_done(room, "request_gone_before_agreement")
        for room in [room for room in self._covered_pages if room not in queued]:
            del self._covered_pages[room]
            self._channel.forget_covered_prefix(room)

    def release_all(self) -> None:
        """Before a cache reset or memory release, which core issues only on
        an idle engine: no recall may be in flight; a paused engine's waiting
        requests still hold their pins."""
        if self._plans or self._zombies:
            raise RuntimeError("prefix recalls are in flight; the engine is not idle")
        self._offered.clear()
        for room in list(self._covered_pages):
            self._channel.forget_covered_prefix(room)
        self._covered_pages.clear()
        for room in list(self._pins):
            self._unpin(room)

    def holds_host_landing_pages(self) -> bool:
        """Landing pages outside normal admission; the same on every rank."""
        return bool(self._zombies) or any(
            plan.new_indices is not None for plan in self._plans.values()
        )

    def free_settled_host_landings(self) -> None:
        """Free the landings of dropped requests in the step in which their
        read has settled on every rank: host evictions depend on the free room,
        so the ranks' pools must stay equal. The paused loop also calls this: an
        aborted last request leaves no sender to poll, but its read may still
        write the destination pages."""
        if not self.holds_host_landing_pages():
            return
        # Drained here for the step's polls of in-flight reads as well.
        self._channel.drain_host_reads()
        settled = self._lockstep.reduce(
            [[int(not self._read_still_pending(plan))] for plan in self._zombies],
            dist.ReduceOp.MIN,
        )
        keep = []
        for plan, (done,) in zip(self._zombies, settled):
            if done:
                self._free_landing(plan)
            else:
                keep.append(plan)
        self._zombies = keep

    # ----- steps ---------------------------------------------------------------

    def _inflight_tokens(self) -> int:
        return (
            sum(p.num_pages * self._page_size for p in self._plans.values())
            + sum(p.num_tokens for p in self._pins.values())
            + sum(len(p.new_indices) for p in self._zombies)
        )

    def _inflight_swa_tokens(self) -> int:
        """Window tokens reserved by pulls not yet admitted, zombies included."""
        return self._page_size * sum(
            len(p.swa_remote) for p in (*self._plans.values(), *self._zombies)
        ) + sum(p.swa_tokens for p in self._pins.values())

    def _reserve_host_landing(self, room: int) -> bool:
        """Reserve the host pages the pull lands in: the full pages, and the
        window pages of a hybrid model, each in its own pool."""
        plan = self._plans[room]
        full_tokens = plan.num_pages * self._page_size
        swa_tokens = len(plan.swa_remote) * self._page_size
        self._make_host_room(self._host_pool, full_tokens, ComponentType.FULL)
        self._make_host_room(self._swa_host_pool, swa_tokens, ComponentType.SWA)
        landings = alloc_host_pages_agreed(
            lockstep=self._lockstep,
            pools=[(self._host_pool, full_tokens), (self._swa_host_pool, swa_tokens)],
        )
        if landings is None:
            self.stats["no_memory"] += 1
            self._abandon_pull(room, outcome="no_memory")
            return False
        plan.new_indices, plan.swa_indices = landings
        return True

    def _make_host_room(self, pool: Any, tokens: int, component: ComponentType) -> None:
        """Evict from ``pool`` until every rank has room for ``tokens``; full
        pages the device still holds are reclaimed when eviction is not enough."""
        if not tokens:
            return
        short = self._lockstep.max(max(0, tokens - pool.available_size()))
        if not short:
            return
        if self._verify is None:
            self._evict_host_for_landing(short, component)
            return
        with self._verify.evicting_for(CAUSE_LANDING):
            self._evict_host_for_landing(short, component)

    def _evict_host_for_landing(self, short: int, component: ComponentType) -> None:
        freed = self._cache.evict_host(short, component)
        if freed < short and component == ComponentType.FULL:
            reclaim_full_host_duplicates(self._cache, short - freed)

    def _start_read(self, room: int) -> bool:
        """Start the pull's native reads from the pages the decode registered:
        the full pages, then the window pages of a hybrid model."""
        plan = self._plans[room]
        plan.started = True
        # None once an abort dropped the room since the ranks agreed on READY.
        ready = self._channel.prefix_ready(room)
        if ready is None or ready.refused:
            return False
        if ready.has_window != bool(plan.swa_remote):
            return False
        plan.ready = ready
        # A read that started keeps its landing owned also when the other one
        # of the pull does not start.
        if not self._start_full_read(room, plan, ready):
            return False
        return not plan.swa_remote or self._start_window_read(room, plan, ready)

    def _start_full_read(
        self, room: int, plan: DramPrefixPullPlan, ready: PrefixRegistration
    ) -> bool:
        read_id = self._channel.prefix_req_id(room)
        started = self._channel.start_host_read(
            read_id,
            ready.uuid,
            ready.endpoint,
            plan.remote,
            host_page_ids(self._host_pool, plan.new_indices),
        )
        if started:
            plan.read_ids.append(read_id)
        return started

    def _start_window_read(
        self, room: int, plan: DramPrefixPullPlan, ready: PrefixRegistration
    ) -> bool:
        read_id = self._channel.prefix_req_id(room, swa=True)
        started = self._channel.start_host_read(
            read_id,
            ready.swa_uuid,
            ready.swa_endpoint,
            plan.swa_remote,
            host_page_ids(self._swa_host_pool, plan.swa_indices),
            swa=True,
        )
        if started:
            plan.read_ids.append(read_id)
        return started

    def _unpin(self, room: int) -> None:
        # A cache reset unpins first (release_all), so the node is still live.
        pin = self._pins.pop(room, None)
        if pin is not None:
            self._cache.dec_host_lock_ref(pin.node, pin.receipt)

    def _unpin_departed(self, *, queued_reqs: List[Any]) -> None:
        """Unlock the paths of requests no longer queued: admission locked the
        path for the request before it left the waiting queue, or it is gone.
        Queue membership is the same on every rank, so the unlock is in step."""
        if not self._pins:
            return
        queued = {id(req) for req in queued_reqs}
        for room, pin in list(self._pins.items()):
            if id(pin.req) not in queued:
                self._unpin(room)

    def _abandon_pull(self, room: int, *, outcome: str = "abandoned") -> None:
        self._discard_plan(self._plans.pop(room))
        self._channel.resolve_prefix_pull(room)
        self._log_recall_done(room, outcome)

    def _discard_plan(self, plan: DramPrefixPullPlan) -> None:
        unlock_host_path(self._cache, plan.locks)
        if plan.new_indices is not None:
            # Freed by free_settled_host_landings once every rank's read settled.
            self._zombies.append(plan)

    def _free_landing(self, plan: DramPrefixPullPlan) -> None:
        self._host_pool.free(plan.new_indices)
        if plan.swa_indices is not None:
            self._swa_host_pool.free(plan.swa_indices)

    def _read_still_pending(self, plan: DramPrefixPullPlan) -> bool:
        return self._channel.poll_host_reads(plan.read_ids) is None
