"""Prefill side of the spill: keep the coldest of L2 already copied to decode DRAM.

The tier is exclusive: a host leaf whose pages are in decode DRAM is evicted
first and becomes an index entry (remote_index.py), so eviction never waits
for a copy. To have such leaves ready, the engine keeps a frontier: the
coldest ``SGLANG_L2_EXT_SPILL_AHEAD_TOKENS`` of the host leaves that the spill
policy wants (spill_policy.py) should already be spilled. Each step it spills
the cold end of what is not, a radix node's own pages at a time with the
window that ends at the node on a hybrid model, to the decode that served the
session when it has room, else to the decode with the most room.

Every attention-TP rank holds its own slice of a node and spills it to its
peer decode rank, so every step's decisions are agreed first:

1. One reduction carries the agreed clock, whether any rank's decode view
   changed, the decodes' P/D loads and every spill's local outcome.
2. Spills every rank settled are committed to the index, or given up; the
   slots of a spill whose decode never answered stay out of use until no
   native read can still write them.
3. A batch is proposed from the replicated tree and index; it starts only if
   every rank proposed the same nodes.

A spill's host pages stay locked until its source registration settled.
"""

from __future__ import annotations

import hashlib
import heapq
import logging
import time
import weakref
from typing import Any, Dict, List, Optional, Tuple

import msgspec
import torch.distributed as dist

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    host_page_ids,
    lock_host_path,
    path_token_count,
    unlock_host_path,
    window_host_pages,
)
from sglang_tpu.disaggregation.l2_extension.context import (
    LATENCY_BUCKETS,
    PrefillL2Context,
    latency_bucket,
    log_stats,
)
from sglang_tpu.disaggregation.l2_extension.remote_index import Segment
from sglang_tpu.disaggregation.raiden.serde import L2ExtSpill
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Arbitrary: nodes one step may start spilling (a cold leaf brings its
# single-child ancestors along, so a batch holds a few whole runs).
MAX_BATCH = 32
# Arbitrary: on a hybrid model, spill from the cold end of the window LRU
# first once the SWA host pool could take only this many more windows, since
# window pressure evicts whole host leaves too.
_SWA_PRESSURE_WINDOWS = 8
# Arbitrary: host leaves one scan looks at, at most. A scan orders every
# host leaf, so it runs at most every _SCAN_INTERVAL_MS of agreed clock while
# the engine serves, and every _SCAN_INTERVAL_STEPS steps of an idle engine,
# whose steps are cheap.
_SCAN_LIMIT = 4096
_SCAN_INTERVAL_MS = 250
_SCAN_INTERVAL_STEPS = 8
# Arbitrary: steps between rechecks of a decode only some ranks hold.
_PARTIAL_RECHECK_STEPS = 64
# Spilled leaves take access stamps counting up from here, so they stay older
# than any live node (the tree's counter starts at 0) yet never tie.
_SPILLED_STAMP_BASE = -1.0e15


def spill_req_id(prefill_epoch: int, seq: int, *, swa: bool = False) -> str:
    return f"l2s:{prefill_epoch:x}:{seq}" + (":swa" if swa else "")


def _spill_uuid(prefill_epoch: int, seq: int) -> int:
    digest = hashlib.blake2b(f"{prefill_epoch}:{seq}".encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") & ((1 << 63) - 1)) or 1


class _Candidate(msgspec.Struct, frozen=True):
    node: Any
    first_page: int
    hashes: List[int]
    pages: List[int]
    swa_pages: List[int]
    hint: int
    # An ancestor of the candidate before it in the batch: it goes to the same
    # decode, so a resume through both reads from one.
    follows: bool = False

    def fingerprint(self) -> Tuple[int, int]:
        payload = msgspec.msgpack.encode(
            (
                self.node.id,
                self.first_page,
                self.hashes[-1].to_bytes(16, "little"),
                len(self.swa_pages),
            )
        )
        digest = hashlib.blake2b(payload, digest_size=16).digest()
        return tuple(int.from_bytes(digest[i : i + 8], "little") >> 1 for i in (0, 8))


class _Spill(msgspec.Struct):
    seq: int
    candidate: _Candidate
    decode: int
    share: int
    slots: List[int]
    swa_slots: List[int]
    locks: List[Any]
    started_at: float
    # The node's access stamp when the spill started; a local hit since then
    # keeps the node off the front of the eviction order.
    accessed_at: float
    metadata: List[bytes] = msgspec.field(default_factory=list)
    swa_metadata: List[bytes] = msgspec.field(default_factory=list)
    read_ids: List[str] = msgspec.field(default_factory=list)
    # Every rank registered its pages and the spill message went out.
    sent: bool = False
    # The decode's answer: True stored, False declined; None until in.
    stored: Optional[bool] = None
    deferred: bool = False
    timed_out: bool = False


class _Quarantine(msgspec.Struct):
    decode: int
    share: int
    slots: List[int]
    swa_slots: List[int]
    since: float


class PrefillSpillEngine:
    def __init__(self, ctx: PrefillL2Context) -> None:
        self._ctx = ctx
        self._cache = ctx.cache
        self._channel = ctx.channel
        self._lockstep = ctx.lockstep
        self._registry = ctx.registry
        self._index = ctx.index
        self._policy = ctx.policy
        self._hashes = ctx.hashes
        self._page_size = ctx.page_size
        self._spill_ahead = tpu_envs.SGLANG_L2_EXT_SPILL_AHEAD_TOKENS.get()
        max_inflight = tpu_envs.SGLANG_L2_EXT_SPILL_MAX_INFLIGHT_PAGES.get()
        # About 5% of the host pool by default.
        self._max_inflight_pages = (
            max_inflight
            if max_inflight is not None
            else max(1, ctx.host_pool.page_num // 20)
        )
        self._pd_queue_max = tpu_envs.SGLANG_L2_EXT_SPILL_PD_QUEUE_MAX.get()
        deadline = float(tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get())
        # The decode may queue a spill for half the deadline, then read for up
        # to the deadline; past twice that it is not coming.
        self._spill_timeout_s = 2 * deadline
        # A spill nobody answered may still be written into its slots until
        # raiden's deadline on the decode passed.
        self._quarantine_s = 2 * deadline
        self._spills: Dict[int, _Spill] = {}
        self._quarantine: List[_Quarantine] = []
        self._next_seq = 1
        self._stamp = _SPILLED_STAMP_BASE
        # Spilled node -> the access stamp its commit gave it; a later access
        # (a local hit) changes the node's stamp.
        self._spilled_stamp: weakref.WeakKeyDictionary[Any, float] = (
            weakref.WeakKeyDictionary()
        )
        # Leaf -> the decode that served its session (a placement hint only).
        self._served_by: weakref.WeakKeyDictionary[Any, int] = (
            weakref.WeakKeyDictionary()
        )
        self._loads: Dict[int, int] = {}
        self._steps = 0
        self._agree_steps = 0
        # Agreed wall clock in ms at the last reduction, and at the last scan.
        self._now_ms = 0
        self._last_scan_ms = 0
        self.stats = dict.fromkeys(
            (
                "spills",
                "spilled_tokens",
                "spilled_no_window",
                "spill_declined",
                "spill_deferred",
                "spill_timeout",
                "spill_no_room",
                "spilled_evicted_tokens",
                "spilled_then_hit",
                "evicted_unspilled_tokens",
                "evicted_unspilled_no_grant",
                "evicted_unspilled_filtered",
                "evicted_unspilled_frontier_behind",
                "paced_pd",
                "decodes_dropped",
                "batches_disagreed",
                *(f"spill_{bucket}" for bucket in LATENCY_BUCKETS),
            ),
            0,
        )
        self._last_log = [0.0]

    # ----- bootstrap and cache hooks -------------------------------------------

    def note_served(self, node: Any, decode: int) -> None:
        if node is not None and decode:
            self._served_by[node] = decode

    def has_spills_in_flight(self) -> bool:
        return bool(self._spills)

    def release_all(self) -> None:
        """Before a cache reset, which core issues only on an idle engine: no
        spill may be in flight. Stored pages no longer match the new tree."""
        if self._spills:
            raise RuntimeError("L2 spills are in flight; the engine is not idle")
        # Quarantined slots stay out of the free lists until they expire.
        for decode in self._index.decodes():
            self._index.clear_segments(decode)
        self._spilled_stamp.clear()
        self._served_by.clear()
        self._hashes.clear()
        self._policy.clear()

    def on_host_leaf_evicted(self, node: Any) -> None:
        """A host leaf leaves the tree: count it as spilled or lost, and leave
        a ghost of a lost one for the adaptive policy."""
        hashes = self._hashes.of(node)
        tokens = len(node.key.token_ids)
        placed_on = 0
        if hashes is not None and hashes[1] and self._index.contains(hashes[1]):
            placed_on = self._index.decode_of(hashes[1][0])
            self.stats["spilled_evicted_tokens"] += tokens
            stamp = self._spilled_stamp.get(node)
            if stamp is not None and node.last_access_time != stamp:
                self.stats["spilled_then_hit"] += 1
        else:
            path_tokens = path_token_count(self._cache, node)
            if not self._registry.agreed:
                reason = "no_grant"
            elif not self._policy.eligible(
                node, path_tokens=path_tokens, now=self._ctx.clock.now
            ):
                reason = "filtered"
            else:
                reason = "frontier_behind"
            self.stats["evicted_unspilled_tokens"] += tokens
            self.stats[f"evicted_unspilled_{reason}"] += tokens
            if hashes is not None and hashes[1]:
                self._policy.on_evicted_unspilled(
                    node,
                    end_hash=hashes[1][-1],
                    path_tokens=path_tokens,
                    now=self._ctx.clock.now,
                )
        self._policy.inherit(node)
        # The parent is the run's next leaf: it goes where the run went, so a
        # resume through both reads from one decode.
        served = placed_on or self._served_by.get(node)
        if served and node.parent is not None:
            if placed_on:
                self._served_by[node.parent] = placed_on
            else:
                self._served_by.setdefault(node.parent, served)

    # ----- the step ---------------------------------------------------------------

    def advance(self, *, serving: bool, may_start: bool = True) -> None:
        """Every bootstrap step, every rank, from replicated state only.
        Spills settle every step while the engine serves or has any in flight.
        New ones start on the scan cadence, idle or not, since the gaps
        between requests are when the frontier catches up. An idle engine
        with a full frontier starts none and goes idle; a flush waits for the
        spills in flight (is_fully_idle). ``may_start=False`` only settles (a
        paused engine, a memory release)."""
        self._registry.heartbeat()
        self._steps += 1
        idle_scan = (
            may_start and not serving and self._steps % _SCAN_INTERVAL_STEPS == 0
        )
        if not (serving or idle_scan or self._spills or self._quarantine):
            return
        self._agree_and_settle()
        if may_start and (
            idle_scan or self._now_ms - self._last_scan_ms >= _SCAN_INTERVAL_MS
        ):
            self._last_scan_ms = self._now_ms
            self._start_agreed_batch()
        log_stats(self._stats_line(), "spill", self._last_log)

    def _agree_and_settle(self) -> None:
        """Reduction 1: clock, decode view, loads, spill and quarantine outcomes."""
        self._channel.drain_host_reads()
        decodes = list(self._registry.agreed)
        spills = list(self._spills.values())
        now = time.monotonic()
        row = [int(time.time() * 1000), int(self._registry.changed())]
        row += [self._registry.pd_load(d) for d in decodes]
        for spill in spills:
            row += self._local_outcome(spill, now)
        row += [int(now - q.since > self._quarantine_s) for q in self._quarantine]
        low, high = self._lockstep.min_max(row)
        self._now_ms = low[0]
        self._ctx.clock.now = low[0] // 1000
        self._agree_steps += 1
        # A decode only some ranks hold is rechecked now and then even when no
        # view changed, so its shares can be given back.
        changed = high[1] or (
            self._registry.has_partial()
            and self._agree_steps % _PARTIAL_RECHECK_STEPS == 0
        )
        pos = 2
        self._loads = dict(zip(decodes, high[pos : pos + len(decodes)]))
        pos += len(decodes)
        for spill in spills:
            settled, ok = low[pos], low[pos + 1]
            timed_out = high[pos + 2]
            pos += 3
            if settled:
                self._settle(spill, ok=bool(ok), timed_out=bool(timed_out), now=now)
        expired = low[pos:]
        self._release_quarantine([bool(x) for x in expired])
        if changed:
            self._apply_decode_changes(*self._registry.resync(now=low[0] // 1000))

    def _local_outcome(self, spill: _Spill, now: float) -> List[int]:
        """[settled, stored, timed out] on this rank. Settled once the decode
        answered (or never will) and this rank's registrations drained."""
        if spill.sent and spill.stored is None:
            done = self._channel.spill_done(spill.seq)
            if done is not None:
                spill.stored, spill.deferred = done.ok, done.deferred
            elif now - spill.started_at > self._spill_timeout_s:
                spill.stored, spill.timed_out = False, True
        answered = not spill.sent or spill.stored is not None
        reads = (
            self._channel.poll_host_reads(spill.read_ids) if spill.read_ids else True
        )
        settled = answered and reads is not None
        ok = settled and spill.sent and bool(spill.stored) and reads is True
        return [int(settled), int(ok), int(spill.timed_out)]

    def _settle(self, spill: _Spill, *, ok: bool, timed_out: bool, now: float) -> None:
        del self._spills[spill.seq]
        self._channel.forget_host_reads(spill.read_ids)
        self._channel.forget_spill(spill.seq)
        unlock_host_path(self._cache, spill.locks)
        live_share = self._index.share_id(spill.decode) == spill.share
        if ok and live_share:
            candidate = spill.candidate
            self._index.commit(
                Segment(
                    decode=spill.decode,
                    first_page=candidate.first_page,
                    hashes=candidate.hashes,
                    slots=spill.slots,
                    swa_slots=spill.swa_slots,
                    metadata=spill.metadata,
                    swa_metadata=spill.swa_metadata,
                )
            )
            node = candidate.node
            if node.last_access_time == spill.accessed_at and node.evicted:
                self._mark_evict_first(node)
            self.stats["spills"] += 1
            self.stats["spilled_tokens"] += len(candidate.hashes) * self._page_size
            self.stats["spilled_no_window"] += int(
                self._ctx.window_pages > 0 and not spill.swa_slots
            )
            self.stats[f"spill_{latency_bucket(now - spill.started_at)}"] += 1
            return
        if timed_out:
            self.stats["spill_timeout"] += 1
            if live_share:
                self._quarantine.append(
                    _Quarantine(
                        decode=spill.decode,
                        share=spill.share,
                        slots=spill.slots,
                        swa_slots=spill.swa_slots,
                        since=now,
                    )
                )
            return
        self.stats["spill_deferred" if spill.deferred else "spill_declined"] += 1
        if live_share:
            self._index.free(spill.decode, spill.slots, spill.swa_slots)

    def _release_quarantine(self, expired: List[bool]) -> None:
        """Free the quarantined slots every rank saw expire; ``expired`` holds
        a flag for each entry from before this step's settling added more."""
        for quarantine, done in zip(list(self._quarantine), expired):
            if not done:
                continue
            self._quarantine.remove(quarantine)
            if self._index.share_id(quarantine.decode) == quarantine.share:
                self._index.free(
                    quarantine.decode, quarantine.slots, quarantine.swa_slots
                )

    def _apply_decode_changes(self, dropped: List[int], added: List[Any]) -> None:
        for decode in dropped:
            self._index.drop_decode(decode)
            self.stats["decodes_dropped"] += 1
        self._quarantine = [q for q in self._quarantine if q.decode not in dropped]
        for agreed in added:
            self._index.add_decode(
                agreed.decode,
                num_pages=agreed.num_pages,
                swa_num_pages=agreed.swa_num_pages,
            )

    def _mark_evict_first(self, node: Any) -> None:
        """Make a spilled leaf the first host eviction victim: its pages are
        in decode DRAM, evicting it loses nothing. A later local hit restamps
        it like any node."""
        self._stamp += 1.0
        node.last_access_time = self._stamp
        core = self._cache.tree_core
        for lru in core.host_lru_lists.values():
            if lru.in_list(node):
                lru.reset_node_lru(node)
        self._spilled_stamp[node] = self._stamp

    # ----- proposing and starting a batch ---------------------------------------

    def _inflight_pages(self) -> int:
        return sum(len(s.slots) + len(s.swa_slots) for s in self._spills.values())

    def _start_agreed_batch(self) -> None:
        """Reduction 2: start the batch every rank proposed alike."""
        if not self._registry.agreed:
            return
        ready = self._channel.pd_transfers_in_flight() <= self._pd_queue_max
        candidates = self._propose() if ready else []
        if not ready:
            self.stats["paced_pd"] += 1
        row = [int(ready), len(candidates)]
        for i in range(MAX_BATCH):
            if i < len(candidates):
                row += [*candidates[i].fingerprint(), candidates[i].hint]
            else:
                row += [0, 0, 0]
        low, high = self._lockstep.min_max(row)
        if not low[0] or low[1] != high[1] or not low[1]:
            if low[1] != high[1]:
                self.stats["batches_disagreed"] += 1
            return
        agreed = []
        for i, candidate in enumerate(candidates):
            base = 2 + 3 * i
            if low[base : base + 2] != high[base : base + 2]:
                self.stats["batches_disagreed"] += 1
                return
            hint = low[base + 2] if low[base + 2] == high[base + 2] else 0
            agreed.append(msgspec.structs.replace(candidate, hint=hint))
        self._start(agreed)

    def _propose(self) -> List[_Candidate]:
        """The cold end of the frontier not spilled yet, up to the batch and
        in-flight limits; from replicated state only."""
        budget = self._max_inflight_pages - self._inflight_pages()
        if budget <= 0:
            return []
        busy = {id(s.candidate.node) for s in self._spills.values()}
        frontier = 0
        candidates: List[_Candidate] = []
        for leaf in self._cold_leaves():
            if frontier >= self._spill_ahead or len(candidates) >= MAX_BATCH:
                break
            if id(leaf) in busy:
                continue
            leaf_hashes = self._hashes.of(leaf)
            if leaf_hashes is None or not leaf_hashes[1]:
                continue
            path_tokens = (leaf_hashes[0] + len(leaf_hashes[1])) * self._page_size
            if not self._policy.eligible(
                leaf, path_tokens=path_tokens, now=self._ctx.clock.now
            ):
                continue
            # The leaf, then the single-child ancestors of the same run: a
            # parent becomes a leaf only as its child is evicted, too late to
            # spill it then.
            for follows, node in enumerate(self._run_of(leaf, busy)):
                frontier += len(node.key.token_ids)
                candidate = self._unspilled(node, hint=self._served_by.get(leaf, 0))
                if candidate is None:
                    continue
                cost = len(candidate.pages) + len(candidate.swa_pages)
                # The first spill may exceed the budget: it could never start.
                if cost > budget and (candidates or self._spills):
                    return candidates
                budget -= cost
                candidates.append(
                    msgspec.structs.replace(candidate, follows=bool(follows))
                )
                if len(candidates) >= MAX_BATCH:
                    return candidates
        return candidates

    def _run_of(self, leaf: Any, busy: set) -> List[Any]:
        """The leaf and its ancestors up to the first one that is shared,
        not in host RAM, still being written to it, or being spilled."""
        root = self._cache.tree_core.root_node
        run = [leaf]
        node = leaf.parent
        while (
            node is not root
            and len(node.children) == 1
            and id(node) not in busy
            and node.component_data[ComponentType.FULL].host_value is not None
            and node.write_through_pending_id is None
        ):
            run.append(node)
            node = node.parent
        return run

    def _unspilled(self, node: Any, *, hint: int) -> Optional[_Candidate]:
        """The node as a spill candidate; None if it is stored already, with
        its resume point when it has one."""
        hashes = self._hashes.of(node)
        if hashes is None or not hashes[1]:
            return None
        first_page, node_hashes = hashes
        stored = self._index.contains(node_hashes)
        if stored and self._index.resumes_at(node_hashes[-1]):
            return None
        path_tokens = (first_page + len(node_hashes)) * self._page_size
        candidate = self._candidate(node, first_page, node_hashes, path_tokens)
        # Stored already, but with no window at this node's end: spilled
        # again only to add that resume point, if host RAM still has it.
        if candidate is None or (stored and not candidate.swa_pages):
            return None
        return msgspec.structs.replace(candidate, hint=hint)

    def _cold_leaves(self):
        """Host leaves coldest first: the end of the window LRU first under
        window pressure, then in the full KV eviction order."""
        core = self._cache.tree_core
        leaves = core.evictable_host_leaves
        seen = set()
        swa_pool = self._ctx.swa_host_pool
        if (
            swa_pool is not None
            and swa_pool.available_size()
            < _SWA_PRESSURE_WINDOWS * self._ctx.window_pages * self._page_size
        ):
            lru = core.host_lru_lists[ComponentType.SWA]
            x = lru.get_lru_no_host_lock()
            for _ in range(_SCAN_LIMIT):
                if x is None:
                    break
                if x in leaves:
                    seen.add(id(x))
                    yield x
                x = lru.get_prev_no_host_lock(x)
        priority = core.eviction_strategy.get_priority
        for node in heapq.nsmallest(
            _SCAN_LIMIT, leaves, key=lambda n: (priority(n), n.id)
        ):
            if id(node) not in seen:
                yield node

    def _candidate(
        self, node: Any, first_page: int, hashes: List[int], path_tokens: int
    ) -> Optional[_Candidate]:
        data = node.component_data[ComponentType.FULL]
        if data.host_value is None:
            return None
        pages = host_page_ids(self._ctx.host_pool, data.host_value)
        swa_pages = (
            window_host_pages(
                self._cache,
                self._ctx.swa_host_pool,
                node,
                tokens=path_tokens,
                window_tokens=self._ctx.window_pages * self._page_size,
            )
            if self._ctx.window_pages
            else []
        )
        return _Candidate(
            node=node,
            first_page=first_page,
            hashes=hashes,
            pages=pages,
            # A window gone from host RAM: the run is stored without a resume
            # point at its end (counted as spilled_no_window).
            swa_pages=swa_pages or [],
            hint=self._served_by.get(node, 0),
        )

    def _place(self, candidate: _Candidate, run_decode: Optional[int]) -> Optional[int]:
        """The decode the rest of the run went to (``run_decode``), else the
        serving decode, while it has room; else the decode with the most room,
        then the least P/D load."""
        pages, swa_pages = len(candidate.pages), len(candidate.swa_pages)
        decodes = self._index.decodes()
        for preferred in (run_decode, candidate.hint):
            if preferred in decodes:
                free, swa_free = self._index.free_pages(preferred)
                if free >= pages and swa_free >= swa_pages:
                    return preferred
        if not decodes:
            return None
        return min(
            decodes,
            key=lambda d: (-self._index.free_pages(d)[0], self._loads.get(d, 0), d),
        )

    def _start(self, candidates: List[_Candidate]) -> None:
        """Allocate slots, lock and register each node's pages, then send the
        spills every rank could register."""
        spills = []
        previous = None
        for candidate in candidates:
            decode = self._place(candidate, previous if candidate.follows else None)
            previous = decode
            slots = (
                self._index.alloc(
                    decode, len(candidate.pages), len(candidate.swa_pages)
                )
                if decode is not None
                else None
            )
            if slots is None:
                self.stats["spill_no_room"] += 1
                continue
            seq = self._next_seq
            self._next_seq += 1
            spill = _Spill(
                seq=seq,
                candidate=candidate,
                decode=decode,
                share=self._index.share_id(decode),
                slots=slots[0],
                swa_slots=slots[1],
                locks=lock_host_path(self._cache, candidate.node),
                started_at=time.monotonic(),
                accessed_at=candidate.node.last_access_time,
            )
            self._spills[seq] = spill
            spills.append(spill)
        registered = self._lockstep.reduce(
            [[int(self._register(spill))] for spill in spills], dist.ReduceOp.MIN
        )
        for spill, (ok,) in zip(spills, registered):
            spill.sent = bool(ok) and self._send(spill)

    def _register(self, spill: _Spill) -> bool:
        """Snapshot the pages' metadata and register them as the source of the
        decode's read: full pages, then the window under the same uuid on the
        SWA host pool. An accepted registration drains before the spill settles."""
        candidate = spill.candidate
        try:
            spill.metadata = self._channel.export_host_metadata(candidate.pages)
            spill.swa_metadata = self._channel.export_host_metadata(
                candidate.swa_pages, swa=True
            )
        except Exception:  # noqa: BLE001 - all ranks give the spill up
            logger.exception("Cannot export host metadata for spill %s", spill.seq)
            return False
        uuid = _spill_uuid(self._ctx.prefill_epoch, spill.seq)
        for swa, pages in ((False, candidate.pages), (True, candidate.swa_pages)):
            if not pages:
                continue
            req_id = spill_req_id(self._ctx.prefill_epoch, spill.seq, swa=swa)
            if not self._channel.register_host_read(req_id, uuid, pages, swa=swa):
                return False
            spill.read_ids.append(req_id)
        return True

    def _send(self, spill: _Spill) -> bool:
        peer = self._registry.peer(spill.decode)
        if peer is None:
            return False
        endpoint, _ = peer
        candidate = spill.candidate
        return self._channel.send_spill(
            endpoint,
            L2ExtSpill(
                prefill_epoch=self._ctx.prefill_epoch,
                grant_epoch=peer[1].grant_epoch,
                reply_endpoint=self._channel.reply_endpoint(),
                seq=spill.seq,
                uuid=_spill_uuid(self._ctx.prefill_epoch, spill.seq),
                endpoint=self._channel.host_control_address(),
                pages=candidate.pages,
                slots=spill.slots,
                swa_endpoint=self._channel.host_control_address(swa=True)
                if candidate.swa_pages
                else "",
                swa_pages=candidate.swa_pages,
                swa_slots=spill.swa_slots,
            ),
        )

    def _stats_line(self) -> Dict[str, int]:
        line = dict(self.stats)
        spilled = line["spilled_evicted_tokens"]
        lost = line["evicted_unspilled_tokens"]
        # Coverage of host evictions, in permille.
        line["coverage_permille"] = (
            spilled * 1000 // (spilled + lost) if spilled + lost else 0
        )
        line["inflight_pages"] = self._inflight_pages()
        line["quarantined"] = len(self._quarantine)
        line["remote_segments"] = self._index.num_segments()
        for decode in self._index.decodes():
            line[f"remote_used_{decode:x}"] = self._index.used_pages(decode)
        line.update(self._index.stats)
        line.update(self._policy.stats)
        return line
