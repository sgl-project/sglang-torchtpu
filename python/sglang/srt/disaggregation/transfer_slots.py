"""Slots for the requests a decode has pre-allocated and whose KV is still in transfer."""

from __future__ import annotations

import os
import zlib
from collections import OrderedDict
from typing import Iterable, List, Optional, Sequence, Tuple

# A request the prefill computes at most this many tokens for is a short transfer
# unless the environment says otherwise: two 8,192-token prefill passes.
DEFAULT_SHORT_TRANSFER_TOKENS = 16384

# Prompts remembered as served, in tokens, unless the environment says otherwise.
# Several times what a prefill's device and host caches hold: a record that is too
# short calls a turn the prefill has cached a long transfer, and one that outlives
# the prefill's cache only lets a recomputed prompt into a short slot.
DEFAULT_SERVED_PREFIX_TOKENS = 1 << 26

# A served prefix is known to a whole block: this fraction of the short bound, so
# the rounding stays small against the bound it is compared with.
_BLOCKS_PER_SHORT_TRANSFER = 8

# And at least this many tokens however small the bound is set, so a prompt of a
# million tokens is still hashed in few blocks.
_MIN_BLOCK_TOKENS = 64


class TransferSlots:
    """Limit on a decode's requests in transfer, counted per kind of transfer.

    A request holds its slot from pre-allocation until its KV has arrived, which
    includes its whole prefill. A short transfer (a turn of a conversation the
    prefill has cached, or a short prompt) needs a prefill pass or two. A long one
    needs a pass per chunk and waits behind the other long prompts. Counted
    together, a burst of long uncached prompts takes every slot and the short
    transfers queue behind it while the decode runs out of requests. So each
    kind has slots of its own: `limit` short ones and `long_limit` long ones
    (`limit` again unless given), so up to their sum is in transfer at once; 0
    for `limit` means no limit at all.

    A kind is a guess made before the prefill has run. A request taken for a
    short transfer that the prefill finds long (its cache dropped the prompt,
    or the new part is too long to share a pass) would hold a short slot the
    way a long one does. It shows: the transfers its prefill was sent later
    arrive before it. Once as many have as there are short slots it has
    outlasted its slot (`outlasted`): the slot is free again, and it takes
    none of the long ones, which stay with the requests known to be long
    before they were admitted. So the short transfers keep going beside a
    prefill's backlog of long work, and more is in transfer than both kinds
    have slots: by as many as the larger kind has slots at most. A transfer
    passed beyond that keeps its slot, which bounds what the decode holds
    for a prefill that serves nothing.

    With `kinds` off every request is a long transfer and `limit` is one count.
    """

    def __init__(
        self,
        *,
        limit: int,
        short_transfer_tokens: int,
        long_limit: Optional[int] = None,
        kinds: bool = True,
    ):
        self.limit = max(0, limit)
        self.short_transfer_tokens = max(0, short_transfer_tokens)
        self.kinds = kinds
        if not kinds or long_limit is None or long_limit <= 0:
            long_limit = self.limit
        self._limits = {True: self.limit, False: long_limit}
        # As many as the larger kind has slots, so that with more long slots
        # than short ones no fewer transfers are admitted than both limits allow.
        self._most_outlasted = max(self.limit, long_limit)
        self._taken = {True: 0, False: 0}
        self._outlasted = 0

    @classmethod
    def from_env(cls, *, kinds: bool = True) -> TransferSlots:
        return cls(
            limit=_env_int("SGLANG_DECODE_MAX_TRANSFER_REQS", 0),
            long_limit=_env_int("SGLANG_DECODE_MAX_LONG_TRANSFER_REQS", 0),
            short_transfer_tokens=_short_transfer_tokens_from_env(),
            kinds=kinds,
        )

    @property
    def limited(self) -> bool:
        return self.limit > 0

    def is_short(self, prefill_tokens: int) -> bool:
        """Whether a request is a short transfer, given how many tokens the
        prefill computes before it can send."""
        return prefill_tokens <= self.short_transfer_tokens

    def count(self, in_transfer: Iterable[Tuple[Optional[bool], int]]) -> None:
        """Start from the requests already in transfer, each given as its kind
        (True: short; one that was never classified counts as long) and how
        many transfers have passed it. Only the numbers of each matter, so the
        order they come in does not."""
        self._taken = {True: 0, False: 0}
        self._outlasted = 0
        for short, passed_by in in_transfer:
            if (
                self._kind(short)
                and self.outlasted(passed_by)
                and self._outlasted < self._most_outlasted
            ):
                self._outlasted += 1
            else:
                self.take(short)

    def has_room(self, short: Optional[bool]) -> bool:
        if not self.limited:
            return True
        kind = self._kind(short)
        return self._taken[kind] < self._limits[kind]

    def outlasted(self, passed_by: int) -> bool:
        """Whether a transfer taken for a short one has shown itself a long one:
        its prefill was sent `passed_by` transfers after it that arrived before
        it."""
        return self.kinds and self.limited and passed_by >= self.limit

    @property
    def in_transfer(self) -> int:
        """Every request counted, with or without a slot."""
        return self._taken[True] + self._taken[False] + self._outlasted

    @property
    def outlasting(self) -> int:
        """The requests in transfer that outlasted their short slots."""
        return self._outlasted

    @property
    def none_left(self) -> bool:
        return (
            self.limited
            and not self.has_room(False)
            and not (self.kinds and self.has_room(True))
        )

    def take(self, short: Optional[bool]) -> None:
        self._taken[self._kind(short)] += 1

    def taken(self, short: bool) -> int:
        return self._taken[short]

    def _kind(self, short: Optional[bool]) -> bool:
        return self.kinds and bool(short)


class ServedPrefixes:
    """How much of a prompt the prefill has most likely computed before.

    A decode does not see the prefill's cache. But every prompt whose KV it
    received is one the prefill computed, and keeps while its cache holds it.
    So the longest prefix a new prompt shares with those is what the prefill
    need not compute again, whether or not the decode itself still holds it: a
    decode short of memory evicts the conversations that wait for their next
    turn, and their turns stay one prefill pass long.

    Prompts are remembered per cache they were served from, as chained hashes
    of whole `block_tokens`-token blocks, the most recently used `max_tokens`
    worth of them.
    """

    def __init__(self, *, block_tokens: int, max_tokens: int):
        self.block_tokens = max(1, block_tokens)
        self._max_blocks = max(1, max_tokens // self.block_tokens)
        # Chain links of the remembered blocks, least recently used first.
        self._blocks: OrderedDict[int, None] = OrderedDict()

    @classmethod
    def from_env(cls) -> ServedPrefixes:
        return cls(
            block_tokens=max(
                _MIN_BLOCK_TOKENS,
                _short_transfer_tokens_from_env() // _BLOCKS_PER_SHORT_TRANSFER,
            ),
            max_tokens=_env_int(
                "SGLANG_DECODE_SERVED_PREFIX_TOKENS", DEFAULT_SERVED_PREFIX_TOKENS
            ),
        )

    def __len__(self) -> int:
        return len(self._blocks)

    def chain(
        self, token_ids: Sequence[int], cache: Sequence[object] = ()
    ) -> List[int]:
        """One link per whole block of a prompt, each standing for the prompt up
        to the end of its block in one cache. `cache` names where a prefix is
        served from (which prefill, which namespace of its cache): the same
        tokens computed elsewhere are not served here.

        The ranks of an engine classify the same requests and must agree: the
        hash of a tuple of integers does not depend on the process, and the
        cache's name is hashed as text, which a string's own hash is not."""
        chain: List[int] = []
        link = zlib.crc32(repr(tuple(cache)).encode())
        step = self.block_tokens
        for end in range(step, len(token_ids) + 1, step):
            link = hash((link, tuple(token_ids[end - step : end])))
            chain.append(link)
        return chain

    def served_tokens(self, chain: Sequence[int]) -> int:
        """Length of the longest prefix of a prompt, given as its chain, that
        was served before."""
        served = 0
        for link in chain:
            if link not in self._blocks:
                break
            served += 1
        self._touch(chain[:served])
        return served * self.block_tokens

    def remember(self, chain: Sequence[int]) -> None:
        """Record a prompt, given as its chain, as served."""
        self._touch(chain)
        while len(self._blocks) > self._max_blocks:
            self._blocks.popitem(last=False)

    def clear(self) -> None:
        """Forget every prompt: the caches they were served from were emptied."""
        self._blocks.clear()

    def _touch(self, chain: Sequence[int]) -> None:
        # Last block first, so a prompt is forgotten from its end: a block is of
        # no use without the ones before it.
        for link in reversed(chain):
            self._blocks[link] = None
            self._blocks.move_to_end(link)


def _short_transfer_tokens_from_env() -> int:
    return _env_int(
        "SGLANG_DECODE_SHORT_TRANSFER_TOKENS", DEFAULT_SHORT_TRANSFER_TOKENS
    )


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    return int(raw) if raw.strip() else default
