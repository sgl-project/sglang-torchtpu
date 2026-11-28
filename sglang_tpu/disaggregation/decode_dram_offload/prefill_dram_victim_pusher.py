"""Prefill side of the push: offload cold host-backed branches to decode DRAM.

The prefill caches every session as usual and records, at each request's
bootstrap commit, which decode serves the session. When its host pool runs low
it takes the tracked host-backed session with the oldest path end, host-locks
it and offers its host pages (VICTIM_PUSH), with the window pages that end
where they end on a hybrid sliding-window model. The decode pulls them into
its host pages, inserts the session and answers (VICTIM_ACK). On a stored
session the prefill makes its own copy the next eviction victim.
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
from sglang.srt.mem_cache.common import page_align_floor
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    host_pages,
    is_live_host_backed_leaf,
    leaf_of,
    lock_host_path,
    mark_next_victim,
    path_nodes,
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
# Arbitrary: on a hybrid model, also once the SWA host pool could take only
# this many more windows.
_PUSH_SWA_FREE_WINDOWS = 4
# Bounded wait for decode's preflight VictimOfferAck before retiring a lost
# control-socket offer without registering any native host reads.
OFFER_ACK_TIMEOUT_S = 5.0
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
    decode: Tuple[str, int] = ("", 0)
    tokens: List[int] = msgspec.field(default_factory=list)
    pages: List[int] = msgspec.field(default_factory=list)
    swa_pages: List[int] = msgspec.field(default_factory=list)
    # "offer" while awaiting preflight VictimOfferAck; "transfer" once accepted
    # and native host reads are registered.
    phase: str = "offer"
    # The accepted native registrations of the leaf's pages (full, then the
    # window of a hybrid model); ``registered`` once all were accepted.
    read_ids: List[str] = msgspec.field(default_factory=list)
    registered: bool = False
    # The decode's answer; False also once the offer could not be sent, timed
    # out or failed. The registration still drains before the push settles.
    stored: Optional[bool] = None


def victim_transfer_id(
    prefill: str, seq: int, *, swa: bool = False, draft: bool = False
) -> str:
    return (
        f"victim:{prefill}:{seq}"
        + (":swa" if swa else "")
        + (":draft" if draft else "")
    )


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
        self._draft_pool, self._draft_swa_pool = ctx.draft_pools
        self._window_tokens = ctx.window_tokens
        self._page_size = ctx.page_size
        self._lockstep = ctx.lockstep
        # Incarnation shared by this prefill's ranks: independent prefills and
        # restarts cannot alias push labels on one decode.
        epoch = self._lockstep.reduce([[secrets.randbits(62)]], dist.ReduceOp.MIN)[0][0]
        self._namespace = f"{epoch:x}"
        # Exact cached leaf -> (decode peer, semantic fingerprint). Weak keys
        # disappear with eviction and retain independent shared-prefix branches.
        self._routes = weakref.WeakKeyDictionary()
        self._completed_leaves = weakref.WeakSet()
        self._covered = weakref.WeakSet()
        self._pushes: Dict[int, _PushInFlight] = {}
        # Path length last pushed, or found unpushable, per session.
        self._pushed_len = weakref.WeakKeyDictionary()
        self._next_seq = 1
        self._victim_stamp = _VICTIM_STAMP_BASE
        self.stats = dict.fromkeys(("started", "stored", "declined"), 0)
        self._last_log = [0.0]

    def _mark_covered(self, node: Any) -> None:
        """Remember nodes the decode already holds so eviction remnants of a
        stored or recalled path are not re-pushed. On hybrid SWA models, keep
        completed ancestor turn-ends uncovered because an equal-TP push carries
        only the branch-end window."""
        self._covered.add(node)
        ancestors = path_nodes(self._cache, node)[1:]
        if not self._window_tokens:
            self._covered.update(ancestors)
            return
        for ancestor in ancestors:
            if ancestor not in self._completed_leaves:
                self._covered.add(ancestor)

    def _host_only_push_only(self) -> bool:
        """Under write-through, skip device-resident leaves whenever host DRAM
        exceeds device full KV: host LRU only evicts host-only leaves, so
        pushing HBM-resident turns or mid-prefill chunks churns decode DRAM."""
        if self._cache.is_write_back:
            return False
        allocator = getattr(self._cache, "token_to_kv_pool_allocator", None)
        dev_size = None
        for candidate in (
            getattr(allocator, "size_full", None),
            getattr(allocator, "_size_full", None),
            getattr(getattr(allocator, "full_attn_allocator", None), "size", None),
            getattr(allocator, "size", None),
        ):
            if isinstance(candidate, int) and candidate > 0:
                dev_size = candidate
                break
        host_size = getattr(self._host_pool, "size", None)
        return (
            dev_size is not None and isinstance(host_size, int) and host_size > dev_size
        )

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
        node = leaf_of(self._cache, node_id)
        if node is not None and peer is not None:
            tokens = path_tokens(self._cache, node)
            self._routes[node] = (
                peer,
                push_manifest(tokens, node.key.extra_key, node.key.cache_salt),
            )
            if len(tokens) >= page_align_floor(
                len(req.origin_input_ids) - 1, self._page_size
            ):
                self._completed_leaves.add(node)
            if on_decode:
                # Not pushed back at the length it was recalled at.
                self._pushed_len[node] = len(tokens)
                self._mark_covered(node)

    def advance(self, *, serving: bool, selection_agreed: bool = True) -> None:
        """Every bootstrap step, every rank; no tree decision uses a local
        clock. Pushes start only while the engine serves requests: an engine
        left alone settles the pushes in flight and goes idle, so that it can
        be flushed. ``serving`` comes from replicated scheduler queues;
        ``selection_agreed`` must be shared, never a rank-local pressure test."""
        self._advance_pending_offers()
        self.retire_settled_pushes()
        if serving and selection_agreed:
            self._start_push_if_agreed(serving=serving)
        log_offload_stats(self.stats, "push", self._last_log)

    def _under_host_pressure(self) -> bool:
        lead = (
            tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.get() or _PUSH_FULL_FREE_TOKENS
        )
        host_free = self._cache.cache_controller.mem_pool_host.available_size()
        return host_free < lead or (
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
        self._completed_leaves.clear()
        self._covered.clear()
        self._pushed_len.clear()

    def _advance_pending_offers(self) -> None:
        """Advance preflight offers awaiting decode's VictimOfferAck."""
        pending = [p for p in self._pushes.values() if p.phase == "offer"]
        if not pending:
            return
        now = time.monotonic()
        rows = []
        for push in pending:
            ack = self._channel.victim_offer_reply(push.seq)
            if ack is None:
                if push.stored is False or now - push.sent_at > OFFER_ACK_TIMEOUT_S:
                    rows.append([1, 0, 0, 0])
                else:
                    rows.append([0, 0, 0, 0])
            else:
                skip_pages = max(0, min(int(ack.skip_prefix_pages), len(push.pages)))
                rows.append([1, int(bool(ack.accepted)), skip_pages, int(ack.skip_swa)])
        agreed = self._lockstep.reduce(rows, dist.ReduceOp.MIN)
        for push, (answered, accepted, skip_prefix_pages, skip_swa) in zip(
            pending, agreed
        ):
            if not answered:
                continue
            if not accepted:
                # Retired immediately with 0 native register_host_read calls.
                self.stats["declined"] += 1
                self._finish_push(push, stored=False)
                continue
            self._on_offer_accepted(
                push,
                skip_prefix_pages=int(skip_prefix_pages),
                skip_swa=bool(skip_swa),
            )

    def _on_offer_accepted(
        self, push: _PushInFlight, *, skip_prefix_pages: int, skip_swa: bool
    ) -> None:
        """Register only the unbacked delta suffix and send VictimPush."""
        push.phase = "transfer"
        push.sent_at = time.monotonic()
        delta_pages = push.pages[skip_prefix_pages:]
        delta_swa = [] if skip_swa else push.swa_pages
        uuid = _transfer_uuid(self._namespace, push.seq)
        metadata = swa_metadata = draft_metadata = draft_swa_metadata = None
        try:
            metadata = self._channel.export_host_metadata(delta_pages)
            swa_metadata = self._channel.export_host_metadata(delta_swa, swa=True)
            draft_metadata = (
                self._channel.export_host_metadata(delta_pages, draft=True)
                if self._draft_pool is not None
                else []
            )
            draft_swa_metadata = (
                self._channel.export_host_metadata(delta_swa, swa=True, draft=True)
                if self._draft_swa_pool is not None
                else []
            )
        except Exception:  # noqa: BLE001 - all ranks decline before registering
            logger.exception("Cannot export host metadata for victim push %s", push.seq)
        if not self._lockstep.all(
            metadata is not None
            and swa_metadata is not None
            and draft_metadata is not None
            and draft_swa_metadata is not None
        ):
            push.stored = False
            return
        push.registered = self._register_leaf_pages(push, uuid, delta_pages, delta_swa)
        push_kwargs = {
            "decode": push.decode,
            "prefill": self._namespace,
            "seq": push.seq,
            "tokens": push.tokens,
            "blocks": delta_pages,
            "swa_blocks": delta_swa,
            "uuid": uuid,
            "extra_key": push.leaf.key.extra_key,
            "cache_salt": push.leaf.key.cache_salt,
            "page_metadata": metadata,
            "swa_page_metadata": swa_metadata,
            "skip_prefix_pages": skip_prefix_pages,
        }
        if draft_metadata:
            push_kwargs["draft_page_metadata"] = draft_metadata
        if draft_swa_metadata:
            push_kwargs["draft_swa_page_metadata"] = draft_swa_metadata
        if not self._lockstep.all(push.registered) or not (
            self._channel.send_victim_push(**push_kwargs)
        ):
            push.stored = False

    def retire_settled_pushes(self) -> None:
        """Retire the pushes whose outcome every rank has."""
        pushes = [p for p in self._pushes.values() if p.phase == "transfer"]
        if not pushes:
            return
        self._channel.drain_host_reads()
        now = time.monotonic()
        rows = []
        for push in pushes:
            if push.stored is None:
                push.stored = self._channel.victim_reply(push.seq)
                if push.stored is None and now - push.sent_at > _ACK_TIMEOUT_S:
                    push.stored = False
            # Accepted registrations drain even when another one was refused.
            sent = (
                self._channel.poll_host_reads(push.read_ids) if push.read_ids else True
            )
            if sent is not None and not push.registered and push.read_ids:
                sent = False
            if sent is False:
                push.stored = False
            settled = push.stored is not None and sent is not None
            rows.append([int(settled), int(settled and push.stored and sent)])
        # A rank that failed makes every rank treat the push as declined, so
        # no tree diverges.
        agreed = self._lockstep.reduce(rows, dist.ReduceOp.MIN)
        for push, (settled, ok) in zip(pushes, agreed):
            if settled:
                self.stats["stored" if ok else "declined"] += 1
                self._finish_push(push, stored=bool(ok))

    def _finish_push(self, push: _PushInFlight, *, stored: bool) -> None:
        self._channel.forget_host_reads(push.read_ids)
        del self._pushes[push.seq]
        unlock_host_path(self._cache, push.locks)
        self._channel.forget_victim_offer(push.seq)
        self._channel.forget_victim(push.seq)
        if stored:
            try:
                live = self._cache.tree_core.node_by_id(push.leaf.id) is push.leaf
            except KeyError:
                live = False
            if live:
                self._mark_covered(push.leaf)
                if tpu_envs.SGLANG_PD_OFFLOAD_EVICT_STORED_FIRST.get():
                    # Opt-in: stamp the stored branch as the next eviction victim.
                    self._victim_stamp = mark_next_victim(
                        self._cache, push.leaf.id, self._victim_stamp
                    )

    def _start_push_if_agreed(self, *, serving: bool) -> None:
        """Start a preflight offer in a step where every rank serves requests,
        is under host pressure, picked the same leaf and holds it whole in host
        RAM. Native host reads are registered only after decode accepts."""
        picked = (
            self._pick_coldest_host_leaf()
            if serving
            and len(self._pushes) < MAX_INFLIGHT
            and self._under_host_pressure()
            else None
        )
        # [picked, the leaf's fingerprint (2 values), its tokens, its host
        # pages, its window pages]
        row = [0, 0, 0, 0, 0, 0]
        if picked is not None:
            decode, leaf, path, pages, swa_pages = picked
            row = [
                1,
                *push_manifest(path, leaf.key.extra_key, leaf.key.cache_salt),
                len(path),
                len(pages),
                len(swa_pages),
            ]
        low, high = self._lockstep.min_max(row)
        if not low[0] or low != high:
            return
        # Not again at this length, stored or not.
        self._pushed_len[leaf] = len(path)
        seq = self._next_seq
        self._next_seq += 1
        push = _PushInFlight(
            seq=seq,
            leaf=leaf,
            locks=lock_host_path(self._cache, leaf),
            sent_at=time.monotonic(),
            decode=decode,
            tokens=path,
            pages=pages,
            swa_pages=swa_pages,
            phase="offer",
        )
        self._pushes[seq] = push
        self.stats["started"] += 1
        sent = self._channel.send_victim_offer(
            decode=decode,
            prefill=self._namespace,
            seq=seq,
            tokens=path,
            num_blocks=len(pages),
            num_swa_blocks=len(swa_pages),
            extra_key=leaf.key.extra_key,
            cache_salt=leaf.key.cache_salt,
        )
        if not self._lockstep.all(sent):
            push.stored = False

    def _register_leaf_pages(
        self, push: _PushInFlight, uuid: int, pages: List[int], swa_pages: List[int]
    ) -> bool:
        """Register the leaf's host pages as the sources of the decode's reads:
        the full pages, on a hybrid model the window pages, and any bound draft
        sidecar pools under the same UUID. An accepted registration stays in
        ``read_ids`` when a later one is refused: it drains before the push
        settles."""
        kinds = [(False, False, pages), (True, False, swa_pages)]
        if self._draft_pool is not None:
            kinds.append((False, True, pages))
        if self._draft_swa_pool is not None:
            kinds.append((True, True, swa_pages))
        for swa, draft, part in kinds:
            if not part:
                continue
            read_id = victim_transfer_id(
                self._namespace, push.seq, swa=swa, draft=draft
            )
            kwargs = {"swa": swa, **({"draft": True} if draft else {})}
            if not self._channel.register_host_read(read_id, uuid, part, **kwargs):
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
        host_only = self._host_only_push_only()
        candidates = []
        for node, (peer, fingerprint) in list(self._routes.items()):
            pushable = is_live_host_backed_leaf(self._cache, node)
            if pushable is None:
                self._routes.pop(node, None)
            if not pushable or node in busy or node in self._covered:
                continue
            if host_only and node.component_data[ComponentType.FULL].value is not None:
                continue
            pushed_tokens = self._pushed_len.get(node)
            # Revisited routes commonly have no new tokens to push. Check
            # current ancestor metadata before copying their whole token path.
            if pushed_tokens is not None and pushed_tokens == path_token_count(
                self._cache, node
            ):
                continue
            path = path_tokens(self._cache, node)
            if pushed_tokens == len(path):
                continue
            pages = host_pages(self._cache, self._host_pool, node)
            if pages is None:
                continue
            swa_pages = window_host_pages(
                self._cache,
                self._swa_host_pool,
                node,
                tokens=len(path),
                window_tokens=self._window_tokens,
            )
            if swa_pages is None:
                continue
            candidates.append(
                (
                    node not in self._completed_leaves,
                    node.last_access_time,
                    fingerprint,
                    peer,
                    node,
                    path,
                    pages,
                    swa_pages,
                )
            )
        if not candidates:
            return None
        _, _, _, peer, node, path, pages, swa_pages = min(
            candidates, key=lambda x: x[:3]
        )
        return peer, node, path, pages, swa_pages
