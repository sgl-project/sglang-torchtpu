"""What landed on a decode behind a pipeline prefill, as one log line a minute.

copy_bound cuts a request's pipeline transfer and the restore of a host-cached
prefix into bounded copies. These counters say, in a live log, that it did:

    [raiden-landing] rooms=.. transfers=.. pages=.. largest=.. multi=.. | restores=.. pieces=.. pages=.. largest=..

on the decode's rank 0, and on the first prefill stage's rank 0

    [raiden-cut] closings=.. cut=.. parts=..

Every number counts since the line before; no line is written while there is
nothing to count. Pages are prefill pages for a transfer and the pool's own
pages for a restore.

- rooms: requests whose KV landed; multi: those that took more than one
  transfer; transfers: native transfers landed (the parts of a room and its
  closing transfer); pages: the pages they moved; largest: the most pages in
  one transfer.
- restores: host-to-device loads issued (a draft sidecar's load counts as its
  own); pieces: the copies they were issued as; pages: the pages they moved;
  largest: the most pages in one copy.
- closings: closing transfers completed; cut: those cut into parts; parts: the
  parts cut from them.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

_INTERVAL_S = 60.0

_DECODE_LINE = (
    "[raiden-landing] rooms=%d transfers=%d pages=%d largest=%d multi=%d | "
    "restores=%d pieces=%d pages=%d largest=%d"
)
_DECODE_COUNTS = (
    "rooms",
    "transfers",
    "pages",
    "largest",
    "multi",
    "restores",
    "pieces",
    "restore_pages",
    "largest_piece",
)
_PREFILL_LINE = "[raiden-cut] closings=%d cut=%d parts=%d"
_PREFILL_COUNTS = ("closings", "cut", "parts")


class LandingCounters:
    def __init__(self):
        # A restore is counted where it is issued, which need not be the
        # thread that polls the pipeline transfer.
        self._lock = threading.Lock()
        self._last = time.monotonic()
        for name in (*_DECODE_COUNTS, *_PREFILL_COUNTS):
            setattr(self, name, 0)

    def transfer(self, pages: int) -> None:
        """A native transfer of ``pages`` pages landed on the decode."""
        with self._lock:
            self.transfers += 1
            self.pages += pages
            self.largest = max(self.largest, pages)

    def room(self, transfers: int) -> None:
        """A request's KV landed, having taken ``transfers`` transfers."""
        with self._lock:
            self.rooms += 1
            self.multi += transfers > 1

    def restore(self, pages: int, piece: int) -> None:
        """A host-to-device load of ``pages`` pages was issued, in copies of
        at most ``piece`` pages."""
        with self._lock:
            self.restores += 1
            self.pieces += -(-pages // piece)
            self.restore_pages += pages
            self.largest_piece = max(self.largest_piece, min(pages, piece))

    def closing(self, parts: int) -> None:
        """A prefill's closing transfer completed, with ``parts`` cut from it."""
        with self._lock:
            self.closings += 1
            self.cut += parts > 0
            self.parts += parts

    def log(self, *, producer: bool) -> None:
        """Write this role's line if one is due and there is something to
        say. Cheap enough to call from every poll."""
        if time.monotonic() - self._last < _INTERVAL_S:
            return
        line, names = (
            (_PREFILL_LINE, _PREFILL_COUNTS)
            if producer
            else (_DECODE_LINE, _DECODE_COUNTS)
        )
        with self._lock:
            counts = [getattr(self, name) for name in names]
            if not any(counts):
                return
            self._last = time.monotonic()
            for name in names:
                setattr(self, name, 0)
        logger.info(line, *counts)


# One per process, so one per rank.
COUNTERS = LandingCounters()
