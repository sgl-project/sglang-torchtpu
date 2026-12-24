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
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Arbitrary: bounds the host pages a prefill pins and a decode holds at once.
MAX_INFLIGHT = 4
# Arbitrary: push once the host pool could take only about two more sessions.
_PUSH_FULL_FREE_TOKENS = 65536
# Arbitrary: on a hybrid model, SWA host pool is intentionally tiny (~0.05x Full)
# and evicts on demand; triggering Full KV pushes on SWA free windows latches
# pressure permanently even when Full DRAM has megatokens free. Default 0 gates
# pushes on Full host pressure; explicit >0 overrides also require Full <= 50% free.
_PUSH_SWA_FREE_WINDOWS = 0


def _max_inflight() -> int:
    raw = tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT.get()
    return MAX_INFLIGHT if raw is None else max(1, raw)


def _push_full_free_tokens() -> int:
    raw = tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PUSH_FULL_FREE_TOKENS.get()
    return _PUSH_FULL_FREE_TOKENS if raw is None else max(0, raw)


def _push_swa_free_windows() -> int:
    raw = tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_PUSH_SWA_FREE_WINDOWS.get()
    return _PUSH_SWA_FREE_WINDOWS if raw is None else max(0, raw)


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
    # Under PP lockstep, pushes wait in a lightweight pre-registration stage
    # ("push_prep", seq) until every PP stage confirms it holds the leaf and
    # exported host metadata, avoiding Raiden source-pin leaks on partial miss.
    awaiting_prep: bool = False
    prep_ok: bool = False
    prep_uuid: int = 0
    prep_path: Optional[List[int]] = None
    prep_pages: List[int] = msgspec.field(default_factory=list)
    prep_swa_pages: List[int] = msgspec.field(default_factory=list)
    prep_with_draft: bool = False
    prep_metadata: Optional[List[bytes]] = None
    prep_swa_metadata: Optional[List[bytes]] = None
    prep_draft_swa_metadata: Optional[List[bytes]] = None


def victim_transfer_id(
    prefill: str, seq: int, *, swa: bool = False, draft_swa: bool = False
) -> str:
    if draft_swa:
        return f"victim:{prefill}:{seq}:draft_swa"
    return f"victim:{prefill}:{seq}" + (":swa" if swa else "")


def _transfer_uuid(prefill: str, seq: int) -> int:
    digest = hashlib.blake2b(f"{prefill}:{seq}".encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") & ((1 << 63) - 1)) or 1


def _route_room_token(room: Optional[int]) -> int:
    """Return a non-negative 63-bit token for the request room that bound a
    route to its Decode instance (0 when unavailable).

    Why we match on the request's ``bootstrap_room`` rather than
    ``(decode_ip, decode_port)`` or ``decode_ip``:
    - Each Decode TP rank binds its own ``rank_port``, so ``decode_port``
      differs across PP0..PP(N-1) even for a single Decode instance.
    - A multi-host Decode instance spans multiple ``decode_ip`` values across
      its TP ranks.
    - Every request's ``bootstrap_room`` is identical across all prefill ranks
      (PP and TP) and maps 1-to-1 to a single Decode instance, so matching on
      ``route_token`` prevents split pushes across Decode instances (including
      co-located instances on the same IP) without false rejections.
    """
    if room is None:
        return 0
    digest = hashlib.blake2b(f"room:{int(room)}".encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "little") >> 1) or 1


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
        # Incarnation shared by this prefill's ranks: independent prefills and
        # restarts cannot alias push labels on one decode.
        epoch = self._lockstep.reduce([[secrets.randbits(62)]], dist.ReduceOp.MIN)[0][0]
        self._namespace = f"{epoch:x}"
        # Exact cached leaf -> (decode peer, semantic fingerprint, route room token).
        # Weak keys disappear with eviction and retain independent shared-prefix branches.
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
            req._pd_victim_decode_room = int(req.bootstrap_room)
        self.track_host_leaf(req, on_decode=recalled)

    def track_host_leaf(self, req: Any, *, on_decode: bool = False) -> None:
        # Set by note_decode_of(); a request that never reached its commit has none.
        peer = getattr(req, "_pd_victim_decode_peer", None)
        route_room = getattr(req, "_pd_victim_decode_room", None)
        if route_room is None:
            route_room = getattr(req, "bootstrap_room", None)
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
        node = leaf_of(self._cache, node_id)
        if node is not None and peer is not None:
            tokens = path_tokens(self._cache, node)
            self._routes[node] = (
                peer,
                push_manifest(tokens, node.key.extra_key, node.key.cache_salt),
                _route_room_token(route_room),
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
        log_offload_stats(self.stats, "push", self._last_log)

    def _under_host_pressure(self) -> bool:
        host_free = self._cache.cache_controller.mem_pool_host.available_size()
        if host_free < _push_full_free_tokens():
            return True
        swa_free_windows = _push_swa_free_windows()
        if self._swa_host_pool is None or swa_free_windows <= 0:
            return False
        full_size = getattr(self._host_pool, "size", 0)
        if full_size > 0 and host_free > full_size // 2:
            return False
        return (
            self._swa_host_pool.available_size()
            < swa_free_windows * self._window_tokens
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
        """Retire the pushes whose outcome every rank has (and on PP, finish
        async pre-registration readiness checks before registering sources)."""
        if not self._pushes:
            return
        self._channel.drain_host_reads()
        now = time.monotonic()
        if self._lockstep.is_pp:
            prep_pushes = [p for p in self._pushes.values() if p.awaiting_prep]
            if prep_pushes:
                prep_items = []
                for push in prep_pushes:
                    timed_out = now - push.sent_at > _ACK_TIMEOUT_S
                    ok = push.prep_ok and not timed_out
                    prep_items.append((("push_prep", push.seq), [1, int(ok)]))
                prep_agreed = self._lockstep.reduce_keyed_min(prep_items)
                for push, (ready, all_ok) in zip(prep_pushes, prep_agreed):
                    if not ready:
                        continue
                    push.awaiting_prep = False
                    self._lockstep.clear_report(("push_prep", push.seq))
                    if not all_ok:
                        push.stored = False
                        continue
                    self._register_and_send_prepared_push(push)
        pushes = [p for p in self._pushes.values() if not p.awaiting_prep]
        if not pushes:
            return
        if self._lockstep.is_pp:
            # If any downstream PP stage already failed locally (e.g. failed
            # registration or send), cancel unposted sources on every stage
            # immediately instead of waiting for _ACK_TIMEOUT_S.
            cancel_flags = self._lockstep.reduce(
                [
                    [int(self._lockstep.has_peer_failure(("push_done", push.seq)))]
                    for push in pushes
                ],
                dist.ReduceOp.MAX,
            )
            for push, (should_cancel,) in zip(pushes, cancel_flags):
                if should_cancel and push.stored is None:
                    push.stored = False
        rows = []
        for push in pushes:
            if push.stored is None:
                push.stored = self._channel.victim_reply(push.seq)
                if push.stored is None and now - push.sent_at > _ACK_TIMEOUT_S:
                    push.stored = False
                    push.no_reply = True
            if push.stored is False:
                self._channel.cancel_unposted_sources(push.read_ids)
            # Accepted registrations drain even when another one was refused.
            sent = self._channel.poll_host_reads(push.read_ids)
            if sent is not None and not push.registered:
                sent = False
            if sent is False:
                push.stored = False
            settled = push.stored is not None and sent is not None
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
        agreed = self._lockstep.reduce_keyed_min(
            [(("push_done", push.seq), row) for push, row in zip(pushes, rows)]
        )
        for push, (settled, ok, missing, no_reply) in zip(pushes, agreed):
            if settled:
                self.stats["stored" if ok else "declined"] += 1
                self._finish_push(
                    push,
                    stored=bool(ok),
                    prefix_missing=bool(missing),
                    no_reply=bool(no_reply),
                )

    def _finish_push(
        self,
        push: _PushInFlight,
        *,
        stored: bool,
        prefix_missing: bool = False,
        no_reply: bool = False,
    ) -> None:
        self._lockstep.clear_report(("push_prep", push.seq))
        self._lockstep.clear_report(("push_done", push.seq))
        self._channel.forget_host_reads(push.read_ids)
        del self._pushes[push.seq]
        unlock_host_path(self._cache, push.locks)
        self._channel.forget_victim(push.seq)
        if stored:
            if push.leaf is not None:
                self._record_held(push.leaf, push.decode)
                # The decode holds the session now: its path here goes first in
                # every eviction order.
                self._victim_stamp = mark_next_victim(
                    self._cache, push.leaf.id, self._victim_stamp
                )
        elif push.first_page and prefix_missing:
            # The decode dropped the prefix: push the session whole next time.
            self.stats["prefix_missing"] += 1
            if push.leaf is not None:
                self._forget_held(push.leaf, push.decode)
                self._pushed_len.pop(push.leaf, None)
        elif push.first_page and no_reply:
            if push.decode is not None:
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
        picked = (
            self._pick_coldest_host_leaf()
            if serving
            and len(self._pushes) < _max_inflight()
            and self._under_host_pressure()
            else None
        )
        # [picked, the leaf's fingerprint (2 values), its tokens, its host
        # pages, its window pages, its decode-route token, the pages the decode
        # holds]
        row = [0, 0, 0, 0, 0, 0, 0, 0]
        if picked is not None:
            decode, leaf, path, pages, swa_pages = picked
            route = self._routes.get(leaf)
            route_token = route[2] if route is not None else 0
            row = [
                1,
                *push_manifest(path, leaf.key.extra_key, leaf.key.cache_salt),
                len(path),
                len(pages),
                len(swa_pages),
                route_token,
                self._held_prefix_pages(leaf, decode, len(pages)),
            ]
        low, high = self._lockstep.min_max(row)
        # Every rank leaves out the shortest held prefix of any rank.
        if not low[0] or low[:-1] != high[:-1]:
            return
        first_page = low[-1]
        if self._lockstep.is_pp:
            target_fp = (low[1], low[2])
            target_tokens, target_pages, target_swa_pages = low[3], low[4], low[5]
            target_route_token = low[6]
            picked_route = self._routes.get(picked[1]) if picked is not None else None
            picked_route_token = picked_route[2] if picked_route is not None else 0
            if picked is None or (
                push_manifest(
                    picked[2], picked[1].key.extra_key, picked[1].key.cache_salt
                )
                != target_fp
                or len(picked[2]) != target_tokens
                or len(picked[3]) != target_pages
                or len(picked[4]) != target_swa_pages
                or picked_route_token != target_route_token
            ):
                picked = self._find_host_leaf_by_manifest(
                    target_fp,
                    target_tokens,
                    target_pages,
                    target_swa_pages,
                    target_route_token,
                )
        seq = self._next_seq
        self._next_seq += 1
        uuid = _transfer_uuid(self._namespace, seq)
        if picked is not None:
            decode, leaf, path, pages, swa_pages = picked
            pages = pages[first_page:]
            # Not again at this length, stored or not.
            self._pushed_len[leaf] = len(path)
            locks = lock_host_path(self._cache, leaf)
        else:
            decode = leaf = path = None
            pages, swa_pages, locks = [], [], []
        push = _PushInFlight(
            seq=seq,
            leaf=leaf,
            locks=locks,
            sent_at=time.monotonic(),
            decode=decode,
            first_page=first_page,
            stored=False if picked is None else None,
        )
        self._pushes[seq] = push
        self.stats["started"] += 1
        if first_page:
            self.stats["tail_pushes"] += 1
            self.stats["tail_pages_skipped"] += first_page
        # Snapshot under the same host pin as the KV read. A metadata owner may
        # need to resolve an outstanding seal before the page can leave.
        with_draft = bool(swa_pages) and (
            getattr(self._channel, "has_draft_swa", False) is True
        )
        metadata = swa_metadata = draft_swa_metadata = None
        if picked is not None:
            try:
                metadata = self._channel.export_host_metadata(pages)
                swa_metadata = self._channel.export_host_metadata(swa_pages, swa=True)
                draft_swa_metadata = (
                    self._channel.export_host_metadata(swa_pages, draft_swa=True)
                    if with_draft
                    else []
                )
            except Exception:  # noqa: BLE001 - all ranks decline before registering
                logger.exception("Cannot export host metadata for victim push %s", seq)
        local_meta_ok = (
            picked is not None
            and metadata is not None
            and swa_metadata is not None
            and draft_swa_metadata is not None
        )
        if self._lockstep.is_pp:
            # Agree asynchronously across all PP stages BEFORE registering
            # Raiden read sources so a downstream stage missing the leaf/backup
            # never pins PP0..PP(k-1) host sources for the 60s transfer timeout.
            push.awaiting_prep = True
            push.prep_ok = local_meta_ok
            push.prep_uuid = uuid
            push.prep_path = path
            push.prep_pages = pages
            push.prep_swa_pages = swa_pages
            push.prep_with_draft = with_draft
            push.prep_metadata = metadata
            push.prep_swa_metadata = swa_metadata
            push.prep_draft_swa_metadata = draft_swa_metadata
            push.stored = None
            self._lockstep.report(("push_prep", seq), [1, int(local_meta_ok)])
            return
        agreed_meta_ok = self._lockstep.all(local_meta_ok)
        if not agreed_meta_ok:
            push.stored = False
            return
        if local_meta_ok:
            push.registered = self._register_leaf_pages(push, uuid, pages, swa_pages)
        agreed_reg = self._lockstep.all(push.registered)
        if not agreed_reg or not local_meta_ok or not push.registered:
            push.stored = False
            return
        send_kwargs: Dict[str, Any] = dict(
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
        if with_draft:
            send_kwargs["draft_swa_page_metadata"] = draft_swa_metadata
        if not self._channel.send_victim_push(**send_kwargs):
            push.stored = False

    def _register_and_send_prepared_push(self, push: _PushInFlight) -> None:
        """Register host pages and send VICTIM_PUSH once all PP stages agreed."""
        pages = push.prep_pages
        swa_pages = push.prep_swa_pages
        path = push.prep_path
        metadata = push.prep_metadata
        swa_metadata = push.prep_swa_metadata
        draft_swa_metadata = push.prep_draft_swa_metadata
        with_draft = push.prep_with_draft
        # Drop references to large lists once sent or failed.
        push.prep_path = None
        push.prep_pages = []
        push.prep_swa_pages = []
        push.prep_metadata = None
        push.prep_swa_metadata = None
        push.prep_draft_swa_metadata = None
        if not push.prep_ok or push.leaf is None or path is None:
            push.stored = False
            return
        push.registered = self._register_leaf_pages(
            push, push.prep_uuid, pages, swa_pages
        )
        if not push.registered:
            push.stored = False
            return
        send_kwargs: Dict[str, Any] = dict(
            decode=push.decode,
            prefill=self._namespace,
            seq=push.seq,
            tokens=path,
            blocks=pages,
            swa_blocks=swa_pages,
            uuid=push.prep_uuid,
            extra_key=push.leaf.key.extra_key,
            cache_salt=push.leaf.key.cache_salt,
            page_metadata=metadata,
            swa_page_metadata=swa_metadata,
            first_page=push.first_page,
        )
        if with_draft:
            send_kwargs["draft_swa_page_metadata"] = draft_swa_metadata
        if not self._channel.send_victim_push(**send_kwargs):
            push.stored = False

    def _register_leaf_pages(
        self, push: _PushInFlight, uuid: int, pages: List[int], swa_pages: List[int]
    ) -> bool:
        """Register the leaf's host pages as the sources of the decode's reads:
        the full pages, and on a hybrid model the window pages (plus optional
        windowed draft sidecar sharing SWA page ids) under the same UUID on
        their own pools. Any registration accepted before a later one fails is
        provably unpublished (VICTIM_PUSH is never sent) and withdrawn
        immediately when the channel supports it."""

        def _withdraw_on_failure() -> bool:
            withdraw = getattr(self._channel, "withdraw_unpublished_reads", None)
            if callable(withdraw) and push.read_ids:
                withdraw(list(push.read_ids))
                push.read_ids.clear()
            return False

        for swa, part in ((False, pages), (True, swa_pages)):
            if not part:
                continue
            read_id = victim_transfer_id(self._namespace, push.seq, swa=swa)
            if not self._channel.register_host_read(read_id, uuid, part, swa=swa):
                return _withdraw_on_failure()
            push.read_ids.append(read_id)
        if swa_pages and (getattr(self._channel, "has_draft_swa", False) is True):
            read_id = victim_transfer_id(self._namespace, push.seq, draft_swa=True)
            if not self._channel.register_host_read(
                read_id, uuid, swa_pages, draft_swa=True
            ):
                return _withdraw_on_failure()
            push.read_ids.append(read_id)
        return True

    def _find_host_leaf_by_manifest(
        self,
        target_fp: Tuple[int, int],
        target_tokens: int,
        target_pages: int,
        target_swa_pages: int,
        target_route_token: Optional[int] = None,
    ) -> Optional[Tuple[Tuple[str, int], Any, List[int], List[int], List[int]]]:
        """Resolve the exact leaf chosen by PP0 on a downstream PP stage.

        When ``target_route_token`` is supplied, also require the leaf's bound
        Decode route token to match PP0's so a session switching Decode
        instances in multi-Decode deployments can never split one victim push
        across two different Decode servers.
        """
        busy = {push.leaf for push in self._pushes.values()}
        for node, (peer, fingerprint, route_token) in list(self._routes.items()):
            if fingerprint != target_fp or node in busy:
                continue
            if target_route_token is not None and route_token != target_route_token:
                continue
            if not is_live_host_backed_leaf(self._cache, node):
                continue
            tokens = path_token_count(self._cache, node)
            if tokens != target_tokens:
                continue
            swa_pages = window_host_pages(
                self._cache,
                self._swa_host_pool,
                node,
                tokens=tokens,
                window_tokens=self._window_tokens,
            )
            if swa_pages is None or len(swa_pages) != target_swa_pages:
                continue
            pages = host_pages(self._cache, self._host_pool, node)
            if pages is None or len(pages) != target_pages:
                continue
            path = path_tokens(self._cache, node)
            if (
                push_manifest(path, node.key.extra_key, node.key.cache_salt)
                == target_fp
            ):
                return peer, node, path, pages, swa_pages
        return None

    def _pick_coldest_host_leaf(
        self,
    ) -> Optional[Tuple[Tuple[str, int], Any, List[int], List[int], List[int]]]:
        """(decode peer, leaf, its path tokens, its host pages, its window
        pages) of the oldest leaf owned by a known decode whose whole path,
        and window, is in host RAM now. A leaf whose backup is still pending
        is a candidate again once it completed."""
        busy = {push.leaf for push in self._pushes.values()}
        candidates = []
        for node, (peer, fingerprint, _route_token) in list(self._routes.items()):
            pushable = is_live_host_backed_leaf(self._cache, node)
            if pushable is None:
                self._routes.pop(node, None)
            if not pushable or node in busy:
                continue
            pushed_tokens = self._pushed_len.get(node)
            # Revisited routes commonly have no new tokens to push. Check
            # current ancestor metadata before copying their whole token path.
            if pushed_tokens is not None and pushed_tokens == path_token_count(
                self._cache, node
            ):
                continue
            comp_data = getattr(node, "component_data", ())
            if any(
                getattr(cd, "lock_ref", 0) > 0 or getattr(cd, "host_lock_ref", 0) > 0
                for cd in comp_data
            ):
                continue
            full_session_ref = (
                int(getattr(comp_data[0], "session_ref", 0) or 0) if comp_data else 0
            )
            candidates.append(
                (
                    full_session_ref > 0,
                    full_session_ref,
                    node.last_access_time,
                    fingerprint,
                    peer,
                    node,
                )
            )
        # Prefer unreferenced (session_ref == 0) leaves first to mirror
        # FullComponent's session-aware eviction order, then coldest first.
        # The sort is stable, so ties pick what a minimum over every whole
        # candidate would.
        candidates.sort(key=lambda x: x[:4])
        for _, _, _, _, peer, node in candidates:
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
                continue
            pages = host_pages(self._cache, self._host_pool, node)
            if pages is None:
                continue
            return peer, node, path_tokens(self._cache, node), pages, swa_pages
        return None
