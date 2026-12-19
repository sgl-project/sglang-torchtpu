"""Slots for the requests a decode has pre-allocated and whose KV is still in transfer."""

from __future__ import annotations

import os
from typing import Iterable, Optional

# A transfer of at most this many tokens is short unless the environment says otherwise:
# two 8,192-token prefill passes.
DEFAULT_SHORT_TRANSFER_TOKENS = 16384


class TransferSlots:
    """Limit on a decode's requests in transfer, counted per kind of transfer.

    A request holds its slot from pre-allocation until its KV has arrived, which
    includes its whole prefill. A short transfer (a turn whose prefix this decode
    already holds, or a short prompt) needs a prefill pass or two. A long one
    needs a pass per chunk and waits behind the other long prompts. Counted
    together, a burst of long uncached prompts takes every slot and the short
    transfers queue behind it while the decode runs out of requests. So each
    kind has `limit` slots of its own; 0 means no limit.
    """

    def __init__(self, *, limit: int, short_transfer_tokens: int):
        self.limit = max(0, limit)
        self.short_transfer_tokens = max(0, short_transfer_tokens)
        self._taken = {True: 0, False: 0}

    @classmethod
    def from_env(cls) -> "TransferSlots":
        return cls(
            limit=_env_int("SGLANG_DECODE_MAX_TRANSFER_REQS", 0),
            short_transfer_tokens=_env_int(
                "SGLANG_DECODE_SHORT_TRANSFER_TOKENS", DEFAULT_SHORT_TRANSFER_TOKENS
            ),
        )

    @property
    def limited(self) -> bool:
        return self.limit > 0

    def is_short(self, missing_tokens: int) -> bool:
        """Whether a request is a short transfer, given how many tokens of the
        prefix it could reuse the decode does not hold."""
        return missing_tokens <= self.short_transfer_tokens

    def count(self, in_transfer: Iterable[Optional[bool]]) -> None:
        """Start from the requests already in transfer, each given as its kind
        (True: short). One that was never classified counts as long."""
        self._taken = {True: 0, False: 0}
        for short in in_transfer:
            self._taken[bool(short)] += 1

    def has_room(self, short: bool) -> bool:
        return not self.limited or self._taken[bool(short)] < self.limit

    @property
    def none_left(self) -> bool:
        return self.limited and not (self.has_room(True) or self.has_room(False))

    def take(self, short: bool) -> None:
        self._taken[bool(short)] += 1

    def taken(self, short: bool) -> int:
        return self._taken[bool(short)]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    return int(raw) if raw.strip() else default
