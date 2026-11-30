"""Per-request memo of the pure token comparisons in a radix-tree match.

A waiting request is matched against the tree every scheduling round (the
cache-aware policies rank by match length), and each match re-compares the
request's tokens with every edge on its path: about 0.4 ms of slice compares
plus 0.2 ms of child-key tuples for a 180K-token prefix. Between rounds the
request's tokens do not change and most edges do not either, so both results
repeat.

The memo keeps only those two pure results; the match itself still runs in
full (walk, component validators, splits, LRU and time-counter touches,
finalizers), so match results, tree state and eviction order are unchanged.

- Edge compare: keyed by (node id, offset) and checked against the node's key
  object; a split or a new key replaces the node's key object, so an entry is
  used only while ``child.key`` is the very object it was computed against. The entry stores the first
  divergence found within the compared window; a later call reuses it when
  that window still decides the answer and recompares otherwise.
- Child key: keyed by offset, a function of the request's tokens and namespace.

The memo is valid while the request's token sequences are the same objects
with the same lengths and the same namespace; any change resets it.
Invariant: a waiting request's token ids are never rewritten in place at the
same length (output growth, retraction and replacement all change the object
or the length). Multimodal requests, whose ids can change in place, are
excluded; SGLANG_OPT_RADIX_MATCH_MEMO_VERIFY checks every hit against a fresh
compare.

Each priority pass is one round: entries not used in the previous round are
dropped, so the memo never holds more than about two walks' edges (and the
keys of nodes evicted since go with them).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.radix_cache import RadixKey


class MatchMemo:
    __slots__ = ("sig", "edges", "child_keys", "verify", "hits", "misses", "round")

    def __init__(self, sig: tuple, verify: bool):
        self.sig = sig
        # (node id, offset, is_bigram) ->
        #     [node key object, first divergence, window, last round used]
        self.edges: dict[tuple[int, int, bool], list] = {}
        # (offset, page_size, is_bigram) -> child key
        self.child_keys: dict[tuple[int, int, bool], Any] = {}
        self.verify = verify
        # Edge compares served from / added to the memo (diagnostics, tests).
        self.hits = 0
        self.misses = 0
        self.round = 0

    def begin_round(self) -> None:
        """Start a priority pass; drop edge entries the last pass did not use."""
        self.round += 1
        stale = self.round - 2
        if any(entry[3] <= stale for entry in self.edges.values()):
            self.edges = {
                slot: entry for slot, entry in self.edges.items() if entry[3] > stale
            }

    def child_key_at(self, key: RadixKey, offset: int, page_size: int):
        if (
            offset < 0
            or offset + page_size > len(key)
            or key.extra_key != self.sig[4]
            or key.cache_salt != self.sig[5]
        ):
            # Out of range (RadixKey raises) or not this request's namespace.
            return key.child_key_at(offset, page_size)
        slot = (offset, page_size, key.is_bigram)
        child_key = self.child_keys.get(slot)
        if child_key is None:
            child_key = key.child_key_at(offset, page_size)
            self.child_keys[slot] = child_key
        elif self.verify:
            assert child_key == key.child_key_at(offset, page_size), (offset,)
        return child_key

    def match_at(
        self, node_id: int, edge: RadixKey, key: RadixKey, offset: int, page_size: int
    ) -> int:
        n = edge._match_window(key, offset)
        slot = (node_id, offset, key.is_bigram)
        entry = self.edges.get(slot)
        matched_tokens = None
        if entry is not None and entry[0] is edge:
            _, divergence, window, _ = entry
            if divergence < window:
                # A mismatch inside the old window: the first divergence is fixed.
                matched_tokens = min(divergence, n)
            elif n <= window:
                # The old window agreed throughout and covers this one.
                matched_tokens = n
        if matched_tokens is None:
            matched_tokens = edge._first_divergence(key, offset, n)
            self.edges[slot] = [edge, matched_tokens, n, self.round]
            self.misses += 1
        else:
            entry[3] = self.round
            self.hits += 1
            if self.verify:
                assert matched_tokens == edge._first_divergence(key, offset, n), (
                    node_id,
                    offset,
                )
        return edge._finish_match(matched_tokens, key, offset, page_size)


def _token_sig(req: Req) -> Optional[tuple]:
    if req.multimodal_inputs is not None:
        return None
    origin, output = req.origin_input_ids, req.output_ids
    # The objects themselves (not their ids) keep an entry from outliving them.
    return (
        origin,
        len(origin),
        output,
        len(output),
        req.extra_key,
        req.cache_salt or None,  # as RadixKey normalizes it
    )


def _same_sig(a: tuple, b: tuple) -> bool:
    return (
        a[0] is b[0]
        and a[1] == b[1]
        and a[2] is b[2]
        and a[3] == b[3]
        and a[4] == b[4]
        and a[5] == b[5]
    )


def get_match_memo(req: Optional[Req]) -> Optional[MatchMemo]:
    """The request's memo, reset when its tokens or namespace changed; None when
    the memo is off or the request is not eligible."""
    if req is None or not envs.SGLANG_OPT_RADIX_MATCH_MEMO.get():
        return None
    sig = _token_sig(req)
    if sig is None:
        return None
    memo = getattr(req, "_radix_match_memo", None)
    if memo is None or not _same_sig(memo.sig, sig):
        memo = MatchMemo(sig, envs.SGLANG_OPT_RADIX_MATCH_MEMO_VERIFY.get())
        req._radix_match_memo = memo
    memo.begin_round()
    return memo


def invalidate_match_memo(req: Req) -> None:
    """Drop the request's memo and held radix match (always safe: the next
    match recomputes)."""
    if getattr(req, "_radix_match_memo", None) is not None:
        req._radix_match_memo = None
    if getattr(req, "_tree_match_reuse", None) is not None:
        req._tree_match_reuse = None
