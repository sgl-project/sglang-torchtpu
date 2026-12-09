"""Which cold runs the prefill spills: only those likely to come back.

Most spilled bytes are never read back, and every spill competes with P/D
transfers on the same NICs, so the prefill spills selectively:

- ``all``: every cold leaf.
- ``static``: a leaf of a conversation that has already returned at least
  once (a request names its conversation by ``session_id``, else by
  ``routing_key``).
- ``adaptive`` (default): ``static``, plus every leaf of a class of runs that
  came back after being evicted unspilled. Each such eviction leaves a ghost
  (its end hash) for ``GHOST_TTL_S``; a prompt that reaches a ghost marks the
  ghost's class as returning for ``GHOST_TTL_S``. A class is (has a
  conversation id, earlier returns capped at 2, path length in powers of 4
  pages).

Everything here changes only in steps every rank takes, from replicated
inputs (bootstrap queue, tree, agreed clock), so the ranks always agree on
which leaves are eligible.
"""

from __future__ import annotations

import collections
import enum
from typing import Any, Dict, Optional, Sequence, Tuple

import msgspec

# Arbitrary: an hour covers the 300-900 s and most of the > 900 s returns
# measured in serving.
GHOST_TTL_S = 3600
# Arbitrary bounds on the replicated tables.
_MAX_CONVERSATIONS = 1 << 18
_MAX_GHOSTS = 1 << 18
_MAX_TAGS = 1 << 18


class SpillPolicy(str, enum.Enum):
    ALL = "all"
    STATIC = "static"
    ADAPTIVE = "adaptive"


class SessionTag(msgspec.Struct, frozen=True):
    """What the prefill knew of a leaf's request when it cached it."""

    has_conversation: bool
    # Earlier requests of the same conversation this prefill bootstrapped.
    returns: int


_UNTAGGED = SessionTag(has_conversation=False, returns=0)


def conversation_of(req: Any) -> Optional[str]:
    return req.session_id or req.routing_key


class SpillFilter:
    def __init__(self, *, policy: SpillPolicy, page_size: int) -> None:
        self.policy = policy
        self._page_size = page_size
        self._conversations: collections.OrderedDict[str, int] = (
            collections.OrderedDict()
        )
        # Node id -> its tag, dropped as the node is evicted.
        self._tags: Dict[int, SessionTag] = {}
        # End hash of an evicted unspilled run -> (its class, when evicted).
        self._ghosts: collections.OrderedDict[int, Tuple[tuple, int]] = (
            collections.OrderedDict()
        )
        # Class -> when a ghost of it was last reached.
        self._returning: dict = {}
        self.stats = dict.fromkeys(("ghosts", "ghost_hits", "ghost_hit_tokens"), 0)

    def note_request(self, req: Any) -> SessionTag:
        """Called once per request as it leaves bootstrap, on every rank."""
        conversation = conversation_of(req)
        if conversation is None:
            return _UNTAGGED
        returns = self._conversations.pop(conversation, -1) + 1
        self._conversations[conversation] = returns
        if len(self._conversations) > _MAX_CONVERSATIONS:
            self._conversations.popitem(last=False)
        return SessionTag(has_conversation=True, returns=returns)

    def tag(self, node_id: int, tag: SessionTag) -> None:
        self._tags.pop(node_id, None)
        self._tags[node_id] = tag
        # Nodes deleted without a host eviction keep their tag: drop the
        # oldest past the cap.
        if len(self._tags) > _MAX_TAGS:
            del self._tags[next(iter(self._tags))]

    def tag_of(self, node_id: int) -> SessionTag:
        return self._tags.get(node_id, _UNTAGGED)

    def inherit(self, node_id: int, parent_id: int) -> None:
        """An evicted leaf hands its tag to its parent, the next leaf of the
        same run."""
        tag = self._tags.pop(node_id, None)
        if tag is not None and parent_id not in self._tags:
            self.tag(parent_id, tag)

    def _class(self, tag: SessionTag, path_tokens: int) -> tuple:
        pages = max(1, path_tokens // self._page_size)
        return (tag.has_conversation, min(tag.returns, 2), pages.bit_length() // 2)

    def eligible(self, node_id: int, *, path_tokens: int, now: int) -> bool:
        if self.policy is SpillPolicy.ALL:
            return True
        tag = self.tag_of(node_id)
        if tag.has_conversation and tag.returns >= 1:
            return True
        if self.policy is SpillPolicy.STATIC:
            return False
        seen = self._returning.get(self._class(tag, path_tokens))
        return seen is not None and now - seen <= GHOST_TTL_S

    def on_evicted_unspilled(
        self, node_id: int, *, end_hash: int, path_tokens: int, now: int
    ) -> None:
        self._ghosts[end_hash] = (self._class(self.tag_of(node_id), path_tokens), now)
        self._ghosts.move_to_end(end_hash)
        if len(self._ghosts) > _MAX_GHOSTS:
            self._ghosts.popitem(last=False)
        self.stats["ghosts"] += 1

    def reach_ghosts(self, hashes: Sequence[int], *, first_page: int, now: int) -> int:
        """A prompt's pages past what is local reached ghosts: mark their
        classes returning; returns the tokens up to the deepest ghost reached,
        the KV that came back but was not kept."""
        deepest = 0
        for page in range(first_page, len(hashes)):
            ghost = self._ghosts.pop(hashes[page], None)
            if ghost is None:
                continue
            klass, evicted_at = ghost
            if now - evicted_at <= GHOST_TTL_S:
                self._returning[klass] = now
                deepest = page + 1
        if deepest:
            tokens = (deepest - first_page) * self._page_size
            self.stats["ghost_hits"] += 1
            self.stats["ghost_hit_tokens"] += tokens
            return tokens
        return 0

    def clear(self) -> None:
        self._tags.clear()
        self._ghosts.clear()
