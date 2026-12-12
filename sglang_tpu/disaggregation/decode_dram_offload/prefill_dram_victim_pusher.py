"""Prefill side of the push: offload cold host-backed branches to decode DRAM.

The prefill caches every session as usual and records, at each request's
bootstrap commit, which decode serves the session. When its host pool runs low
it takes the tracked host-backed session with the oldest path end, host-locks
it and offers its host pages (VICTIM_PUSH), with the window pages that end
where they end on a hybrid sliding-window model. The decode pulls them into
its host pages, inserts the session and answers (VICTIM_ACK). On a stored
session the prefill makes its own copy the next eviction victim.

The prefill remembers, on each node of a stored or recalled path, which decode
holds the path up to it. A later push to that decode leaves out the longest
such prefix (VICTIM_TAIL_PUSH): shared prefixes and grown sessions are not
sent again. A decode that no longer holds the prefix declines; the prefill
forgets it there, so the session's next push is whole.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
import weakref
from array import array
from typing import Any, Dict, List, Optional, Tuple

import msgspec
import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    host_pages,
    is_live_host_backed_leaf,
    leaf_of,
    lock_host_path,
    mark_next_victim,
    path_token_count,
    path_tokens,
    unlock_host_path,
    window_host_pages,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    push_manifest,
)
from sglang_tpu.disaggregation.decode_dram_offload.verify_log import (
    SKIP_INFLIGHT_CAP,
    SKIP_NO_PRESSURE,
    SKIP_NOT_SERVING,
    full_host_tokens,
    is_victim_marked,
)

logger = logging.getLogger(__name__)

# Arbitrary: bounds the host pages a prefill pins and a decode holds at once.
MAX_INFLIGHT = 4
# Arbitrary: push once the host pool could take only about two more sessions.
_PUSH_FULL_FREE_TOKENS = 65536
# Arbitrary: on a hybrid model, also once the SWA host pool could take only
# this many more windows.
_PUSH_SWA_FREE_WINDOWS = 4
# Arbitrary, well past one RAM-to-RAM push of a session and the decode's
# agreement rounds.
_ACK_TIMEOUT_S = 60.0
# Arbitrary: often enough to follow a sweep, rare enough to stay quiet.
_LOG_INTERVAL_S = 30.0

# Victim paths take access stamps counting up from here, so they stay older
# than any live node (the tree's counter starts at 0) yet never tie.
_VICTIM_STAMP_BASE = -1.0e15


def log_offload_stats(stats: Dict[str, int], what: str, last: List[float]) -> None:
    now = time.monotonic()
    if now - last[0] < _LOG_INTERVAL_S:
        return
    last[0] = now
    logger.info(
        "[dram-offload] %s %s",
        what,
        " ".join(f"{k}={v}" for k, v in stats.items() if v),
    )


class _PushInFlight(msgspec.Struct):
    seq: int
    # The pushed leaf; ``locks`` host-lock its whole path until the push
    # settles, since the decode reads pages of every node of it.
    leaf: Any
    locks: List[Any]
    sent_at: float
    # The accepted native registrations of the leaf's pages (full, then the
    # window of a hybrid model); ``registered`` once all were accepted.
    read_ids: List[str] = msgspec.field(default_factory=list)
    registered: bool = False
    # The decode's answer; False also once the offer could not be sent, timed
    # out or failed. The registration still drains before the push settles.
    stored: Optional[bool] = None
    # The decode peer, and the pages of the path it holds and the push leaves out.
    decode: Any = None
    first_page: int = 0
    # The decode did not answer before the timeout.
    no_reply: bool = False


def victim_transfer_id(prefill: str, seq: int, *, swa: bool = False) -> str:
    return f"victim:{prefill}:{seq}" + (":swa" if swa else "")


def _transfer_uuid(prefill: str, seq: int) -> int:
    digest = hashlib.blake2b(f"{prefill}:{seq}".encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") & ((1 << 63) - 1)) or 1


class PrefillDramVictimPusher:
    """Pushes host-backed sessions near eviction to their decodes."""

    def __init__(self, ctx: DramOffloadWorkerContext) -> None:
        self._channel = ctx.channel
        self._cache = ctx.cache
        self._host_pool = ctx.host_pool
        self._swa_host_pool = ctx.swa_host_pool
        self._window_tokens = ctx.window_tokens
        self._page_size = ctx.page_size
        self._lockstep = ctx.lockstep
        # Log only (verify_log.py); None unless switched on, on rank 0.
        self._verify = ctx.verify
        # Incarnation shared by this prefill's ranks: independent prefills and
        # restarts cannot alias push labels on one decode.
        epoch = self._lockstep.reduce([[secrets.randbits(62)]], dist.ReduceOp.MIN)[0][0]
        self._namespace = f"{epoch:x}"
        # Exact cached leaf -> (decode peer, semantic fingerprint). Weak keys
        # disappear with eviction and retain independent shared-prefix branches.
        self._routes = weakref.WeakKeyDictionary()
        self._pushes: Dict[int, _PushInFlight] = {}
        # Path length last pushed, or found unpushable, per session.
        self._pushed_len = weakref.WeakKeyDictionary()
        self._next_seq = 1
        self._victim_stamp = _VICTIM_STAMP_BASE
        # Node -> {decode peer: tokens of the path up to the node it holds}.
        # Set from agreed outcomes only (a stored push, a recall), so it is the
        # same on every rank.
        self._held_by = weakref.WeakKeyDictionary()
        # Decode peers that left a tail push unanswered: a decode from before
        # tail pushes drops their tag. They get whole pushes only.
        self._no_tail_pushes = set()
        self.stats = dict.fromkeys(
            (
                "started",
                "stored",
                "declined",
                "tail_pushes",
                "tail_pages_skipped",
                "prefix_missing",
            ),
            0,
        )
        self._last_log = [0.0]

    def note_decode_of(self, req: Any, *, recalled: bool) -> None:
        """Carry the actual decode peer to the request's cache checkpoint.
        ``recalled``: the request's cached prefix was just read from that
        decode, which therefore holds it."""
        peer = self._channel.decode_peer(req.bootstrap_room)
        if peer is not None:
            req._pd_victim_decode_peer = peer
        self.track_host_leaf(req, on_decode=recalled)

    def track_host_leaf(self, req: Any, *, on_decode: bool = False) -> None:
        # Set by note_decode_of(); a request that never reached its commit has none.
        peer = getattr(req, "_pd_victim_decode_peer", None)
        node_id = req.last_node
        if node_id is None:
            # Matching can split a node, so every rank matches, with a peer or
            # not: the listener thread can drop a room's peer on one rank.
            key = RadixKey(
                array("q", req.origin_input_ids),
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
            ).page_aligned(self._page_size)
            match = self._cache.match_prefix(MatchPrefixParams(key=key))
            node_id = match.best_match_node
        if self._verify is not None:
            self._verify.note_reaccess(
                self._path_nodes(self._cache.tree_core.node_by_id(node_id))
            )
        node = leaf_of(self._cache, node_id)
        if node is not None and peer is not None:
            tokens = path_tokens(self._cache, node)
            self._routes[node] = (
                peer,
                push_manifest(tokens, node.key.extra_key, node.key.cache_salt),
            )
            if on_decode:
                # Not pushed back at the length it was recalled at.
                self._pushed_len[node] = len(tokens)
                self._record_held(node, peer)

    def advance(self, *, serving: bool, selection_agreed: bool = True) -> None:
        """Every bootstrap step, every rank; no tree decision uses a local
        clock. Pushes start only while the engine serves requests: an engine
        left alone settles the pushes in flight and goes idle, so that it can
        be flushed. ``serving`` comes from replicated scheduler queues;
        ``selection_agreed`` must be shared, never a rank-local pressure test."""
        self.retire_settled_pushes()
        if serving and selection_agreed:
            self._start_push_if_agreed(serving=serving)
        elif self._verify is not None:
            # The shared vote that skips the selection is the pressure vote.
            self._verify.note_selection(
                SKIP_NO_PRESSURE if serving else SKIP_NOT_SERVING
            )
        log_offload_stats(self.stats, "push", self._last_log)
        if self._verify is not None:
            self._log_verification()

    def _log_verification(self) -> None:
        verify = self._verify
        for stats, what in (
            (verify.evict, "evict-verify"),
            (verify.skips, "push-skip"),
            (verify.copy_life, "push-copy-life"),
        ):
            log_offload_stats(stats, what, verify.last_log[what])
        verify.gauge("prefill", interval_s=_LOG_INTERVAL_S, read=self._gauge)

    def _gauge(self) -> Dict[str, int]:
        """What the prefill holds now. Walks the held-prefix record: called
        once per log interval, with the verification log on."""
        core = self._cache.tree_core
        held_host = held_device = held_nodes = marked = 0
        for node in list(self._held_by):
            if not self._held_by.get(node) or not self._is_live(node):
                continue
            held_nodes += 1
            tokens = len(node.key.token_ids)
            if full_host_tokens(node):
                held_host += tokens
                marked += tokens if is_victim_marked(node) else 0
            elif node.component_data[ComponentType.FULL].value is not None:
                held_device += tokens
        host = self._host_pool
        return {
            "host_used_tokens": host.size - host.available_size(),
            "host_size_tokens": host.size,
            "held_by_decode_host_tokens": held_host,
            "held_by_decode_device_tokens": held_device,
            "held_by_decode_nodes": held_nodes,
            "victim_marked_host_tokens": marked,
            "marked_copies": self._verify.marked_copies(),
            "duplicate_tokens": sum(
                len(node.key.token_ids)
                for node in list(getattr(core, "full_host_duplicates", {}).values())
            ),
            "routes": len(self._routes),
            "pushes_inflight": len(self._pushes),
        }

    def _is_live(self, node: Any) -> bool:
        try:
            return self._cache.tree_core.node_by_id(node.id) is node
        except KeyError:
            return False

    def held_to_end(self, node: Any) -> bool:
        """Whether the record says a decode holds the path to ``node``'s end."""
        held = self._held_by.get(node)
        return bool(held) and max(held.values()) >= path_token_count(self._cache, node)

    def host_drop_facts(self, node: Any) -> Dict[str, bool]:
        """What this pusher knows of a node whose host copy the tree is about
        to drop, as verify_log.classify_host_drop takes it. Reads only; for
        the verification log."""
        facts = {
            "held_to_end": self.held_to_end(node),
            "push_in_flight": any(
                node is n
                for push in self._pushes.values()
                for n in self._path_nodes(push.leaf)
            ),
            "route_known": node in self._routes,
            "pushed_at_this_length": self._pushed_len.get(node)
            == path_token_count(self._cache, node),
        }
        if facts["route_known"] and not facts["held_to_end"]:
            facts["path_in_host"] = (
                host_pages(self._cache, self._host_pool, node) is not None
            )
            facts["window_in_host"] = (
                window_host_pages(
                    self._cache,
                    self._swa_host_pool,
                    node,
                    tokens=path_token_count(self._cache, node),
                    window_tokens=self._window_tokens,
                )
                is not None
            )
        return facts

    def _under_host_pressure(self) -> bool:
        host_free = self._cache.cache_controller.mem_pool_host.available_size()
        return host_free < _PUSH_FULL_FREE_TOKENS or (
            self._swa_host_pool is not None
            and self._swa_host_pool.available_size()
            < _PUSH_SWA_FREE_WINDOWS * self._window_tokens
        )

    def has_pushes_in_flight(self) -> bool:
        return bool(self._pushes)

    def release_all(self) -> None:
        """Before a cache reset or memory release, which core issues only on
        an idle engine: no push may be in flight."""
        if self._pushes:
            raise RuntimeError("victim pushes are in flight; the engine is not idle")
        self._routes.clear()
        self._pushed_len.clear()

    def retire_settled_pushes(self) -> None:
        """Retire the pushes whose outcome every rank has."""
        if not self._pushes:
            return
        self._channel.drain_host_reads()
        now = time.monotonic()
        pushes = list(self._pushes.values())
        rows = []
        # This rank's own view of each push, for the verification log.
        local = {}
        for push in pushes:
            if push.stored is None:
                push.stored = self._channel.victim_reply(push.seq)
                if push.stored is None and now - push.sent_at > _ACK_TIMEOUT_S:
                    push.stored = False
                    push.no_reply = True
            if self._verify is not None and push.stored is not None:
                self._verify.push_replied(push.seq)
            if push.stored is False:
                self._channel.cancel_unposted_sources(push.read_ids)
            # Accepted registrations drain even when another one was refused.
            sent = self._channel.poll_host_reads(push.read_ids)
            if sent is not None and not push.registered:
                sent = False
            if sent is False:
                push.stored = False
            settled = push.stored is not None and sent is not None
            local[push.seq] = (push.stored, sent)
            missing = bool(push.first_page) and self._channel.victim_prefix_missing(
                push.seq
            )
            rows.append(
                [
                    int(settled),
                    int(settled and push.stored and sent),
                    int(missing),
                    int(push.no_reply),
                ]
            )
        # A rank that failed makes every rank treat the push as declined, so
        # no tree diverges; the tail-push outcomes also count only on all ranks.
        agreed = self._lockstep.reduce(rows, dist.ReduceOp.MIN)
        for push, (settled, ok, missing, no_reply) in zip(pushes, agreed):
            if settled:
                self.stats["stored" if ok else "declined"] += 1
                self._finish_push(
                    push,
                    stored=bool(ok),
                    prefix_missing=bool(missing),
                    no_reply=bool(no_reply),
                )
                self._log_push_done(
                    push, local[push.seq], bool(ok), bool(missing), bool(no_reply)
                )

    def _log_push_done(
        self,
        push: _PushInFlight,
        local: Tuple[Optional[bool], Optional[bool]],
        stored: bool,
        prefix_missing: bool,
        no_reply: bool,
    ) -> None:
        if self._verify is None:
            return
        self._verify.push_done(
            push.seq,
            stored=stored,
            prefix_missing=bool(push.first_page) and prefix_missing,
            no_reply=no_reply,
            local_reply=local[0],
            local_read_ok=local[1],
        )

    def _finish_push(
        self,
        push: _PushInFlight,
        *,
        stored: bool,
        prefix_missing: bool = False,
        no_reply: bool = False,
    ) -> None:
        self._channel.forget_host_reads(push.read_ids)
        del self._pushes[push.seq]
        unlock_host_path(self._cache, push.locks)
        self._channel.forget_victim(push.seq)
        if stored:
            self._record_held(push.leaf, push.decode)
            # The decode holds the session now: its path here goes first in
            # every eviction order.
            self._victim_stamp = mark_next_victim(
                self._cache, push.leaf.id, self._victim_stamp
            )
            if self._verify is not None:
                self._verify.note_stored_push(push.leaf)
        elif push.first_page and prefix_missing:
            # The decode dropped the prefix: push the session whole next time.
            self.stats["prefix_missing"] += 1
            self._forget_held(push.leaf, push.decode)
            self._pushed_len.pop(push.leaf, None)
        elif push.first_page and no_reply:
            self._no_tail_pushes.add(push.decode)

    def _path_nodes(self, node: Any) -> List[Any]:
        """The nodes from the root's child down to ``node``."""
        root = self._cache.tree_core.root_node
        nodes = []
        while node is not None and node is not root:
            nodes.append(node)
            node = node.parent
        return nodes[::-1]

    def _record_held(self, leaf: Any, peer: Any) -> None:
        """``peer`` holds the path to ``leaf``, and so the path to each node of it."""
        if peer is None:
            return
        tokens = 0
        for node in self._path_nodes(leaf):
            tokens += len(node.key.token_ids)
            self._held_by.setdefault(node, {})[peer] = tokens

    def _forget_held(self, leaf: Any, peer: Any) -> None:
        for node in self._path_nodes(leaf):
            held = self._held_by.get(node)
            if held is not None:
                held.pop(peer, None)

    def _held_prefix_pages(self, leaf: Any, peer: Any, num_pages: int) -> int:
        """Whole pages of the path to ``leaf`` that ``peer`` is known to hold,
        leaving at least one page to push."""
        if peer in self._no_tail_pushes:
            return 0
        root = self._cache.tree_core.root_node
        node = leaf
        while node is not None and node is not root:
            tokens = self._held_by.get(node, {}).get(peer)
            if tokens is not None:
                return max(0, min(tokens // self._page_size, num_pages - 1))
            node = node.parent
        return 0

    def _start_push_if_agreed(self, *, serving: bool) -> None:
        """Start a push in a step where every rank serves requests, is under
        host pressure, picked the same leaf and holds it whole in host RAM."""
        # Why this rank's selection does not run, in the order it is tested.
        skip = (
            SKIP_NOT_SERVING
            if not serving
            else SKIP_INFLIGHT_CAP
            if len(self._pushes) >= MAX_INFLIGHT
            else None
            if self._under_host_pressure()
            else SKIP_NO_PRESSURE
        )
        if self._verify is not None:
            self._verify.note_selection(skip)
        picked = self._pick_coldest_host_leaf() if skip is None else None
        # [picked, the leaf's fingerprint (2 values), its tokens, its host
        # pages, its window pages, the pages the decode holds]
        row = [0, 0, 0, 0, 0, 0, 0]
        if picked is not None:
            decode, leaf, path, pages, swa_pages = picked
            row = [
                1,
                *push_manifest(path, leaf.key.extra_key, leaf.key.cache_salt),
                len(path),
                len(pages),
                len(swa_pages),
                self._held_prefix_pages(leaf, decode, len(pages)),
            ]
        low, high = self._lockstep.min_max(row)
        # Every rank leaves out the shortest held prefix of any rank.
        agreed = bool(low[0]) and low[:-1] == high[:-1]
        if self._verify is not None and skip is None:
            self._verify.note_selection_outcome(
                picked=picked is not None, agreed=agreed
            )
        if not agreed:
            return
        first_page = low[-1]
        pages = pages[first_page:]
        # Not again at this length, stored or not.
        self._pushed_len[leaf] = len(path)
        seq = self._next_seq
        self._next_seq += 1
        uuid = _transfer_uuid(self._namespace, seq)
        push = _PushInFlight(
            seq=seq,
            leaf=leaf,
            locks=lock_host_path(self._cache, leaf),
            sent_at=time.monotonic(),
            decode=decode,
            first_page=first_page,
        )
        self._pushes[seq] = push
        self.stats["started"] += 1
        if first_page:
            self.stats["tail_pushes"] += 1
            self.stats["tail_pages_skipped"] += first_page
        if self._verify is not None:
            self._verify.push_started(
                seq,
                tail=bool(first_page),
                path_tokens=len(path),
                pushed_tokens=len(pages) * self._page_size,
                skipped_tokens=first_page * self._page_size,
                swa_tokens=len(swa_pages) * self._page_size,
                inflight=len(self._pushes),
            )
        # Snapshot under the same host pin as the KV read. A metadata owner may
        # need to resolve an outstanding seal before the page can leave.
        metadata = swa_metadata = None
        try:
            metadata = self._channel.export_host_metadata(pages)
            swa_metadata = self._channel.export_host_metadata(swa_pages, swa=True)
        except Exception:  # noqa: BLE001 - all ranks decline before registering
            logger.exception("Cannot export host metadata for victim push %s", seq)
        if not self._lockstep.all(metadata is not None and swa_metadata is not None):
            push.stored = False
            self._note_not_sent(push)
            return
        push.registered = self._register_leaf_pages(push, uuid, pages, swa_pages)
        if not self._lockstep.all(push.registered) or not (
            self._channel.send_victim_push(
                decode=decode,
                prefill=self._namespace,
                seq=seq,
                tokens=path,
                blocks=pages,
                swa_blocks=swa_pages,
                uuid=uuid,
                extra_key=leaf.key.extra_key,
                cache_salt=leaf.key.cache_salt,
                page_metadata=metadata,
                swa_page_metadata=swa_metadata,
                first_page=first_page,
            )
        ):
            push.stored = False
            self._note_not_sent(push)

    def _note_not_sent(self, push: _PushInFlight) -> None:
        if self._verify is not None:
            self._verify.push_not_sent(push.seq)

    def _register_leaf_pages(
        self, push: _PushInFlight, uuid: int, pages: List[int], swa_pages: List[int]
    ) -> bool:
        """Register the leaf's host pages as the sources of the decode's reads:
        the full pages, and on a hybrid model the window pages under the same
        UUID on their own pool. An accepted registration stays in ``read_ids``
        when a later one is refused: it drains before the push settles."""
        for swa, part in ((False, pages), (True, swa_pages)):
            if not part:
                continue
            read_id = victim_transfer_id(self._namespace, push.seq, swa=swa)
            if not self._channel.register_host_read(read_id, uuid, part, swa=swa):
                return False
            push.read_ids.append(read_id)
        return True

    def _pick_coldest_host_leaf(
        self,
    ) -> Optional[Tuple[Tuple[str, int], Any, List[int], List[int], List[int]]]:
        """(decode peer, leaf, its path tokens, its host pages, its window
        pages) of the oldest leaf owned by a known decode whose whole path,
        and window, is in host RAM now. A leaf whose backup is still pending
        is a candidate again once it completed."""
        busy = {push.leaf for push in self._pushes.values()}
        # Counts, per step, the tracked leaves passed over; log only.
        skipped = (
            self._verify.note_candidate_skip
            if self._verify is not None
            else lambda reason: None
        )
        candidates = []
        for node, (peer, fingerprint) in list(self._routes.items()):
            pushable = is_live_host_backed_leaf(self._cache, node)
            if pushable is None:
                self._routes.pop(node, None)
            if not pushable or node in busy:
                skipped(
                    "dropped_by_tree"
                    if pushable is None
                    else "not_a_host_leaf"
                    if not pushable
                    else "push_in_flight"
                )
                continue
            pushed_tokens = self._pushed_len.get(node)
            # Revisited routes commonly have no new tokens to push. Check
            # current ancestor metadata before copying their whole token path.
            if pushed_tokens is not None and pushed_tokens == path_token_count(
                self._cache, node
            ):
                skipped("pushed_at_this_length")
                continue
            candidates.append((node.last_access_time, fingerprint, peer, node))
        # Coldest first, and only up to the first whole one: each later check
        # copies the path's pages and tokens. The sort is stable, so ties pick
        # what a minimum over every whole candidate would.
        candidates.sort(key=lambda x: x[:2])
        for _, _, peer, node in candidates:
            # Cheapest check first: once the SWA host pool is full, many cold
            # leaves keep their full pages but lose their window, and stay
            # candidates every step. Only the returned leaf's path is copied.
            swa_pages = window_host_pages(
                self._cache,
                self._swa_host_pool,
                node,
                tokens=path_token_count(self._cache, node),
                window_tokens=self._window_tokens,
            )
            if swa_pages is None:
                skipped("window_not_in_host")
                continue
            pages = host_pages(self._cache, self._host_pool, node)
            if pages is None:
                skipped("path_not_in_host")
                continue
            return peer, node, path_tokens(self._cache, node), pages, swa_pages
        return None
