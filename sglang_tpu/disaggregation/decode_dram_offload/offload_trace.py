"""Per-event trace of the offload to decode DRAM (SGLANG_PD_OFFLOAD_TRACE=1).

Why: the periodic ``[dram-offload]`` counters say how many pushes and recalls
     ran, not why a returning session was neither in the prefill's own tiers
     nor recalled. That needs each session's history: when it was pushed and
     stored, when host eviction took it, what the decode offered.
How: one greppable line per event, ``[dram-offload-trace] ev=<event> k=v ...``,
     on one rank of an engine only (stage zero of a pipeline prefill, rank
     zero otherwise). A session is named by ``sid``, a digest of its first
     ``SID_TOKENS`` token ids, so it is the same on the prefill and on the
     decode, at every length, and a client can compute it from the prompt it
     sent; ``len`` is the tokens of the branch the event is about, ``room``
     the bootstrap room of a request.

``bootstrap`` is what the prefill's tiers hold of a request's prompt when it
leaves bootstrap (after a recall was inserted); ``admit`` is what the request
was served from, at its first checkpoint: the two differ when the prefix
arrived or left in between, and a request aborted in between has no ``admit``.

A worker holds a ``Tracer`` or None and emits only with one, so the offload
does nothing more with the trace off. No torch and no transport here.
"""

from __future__ import annotations

import hashlib
import logging
import time
from array import array
from typing import Any, Dict, Optional, Sequence

logger = logging.getLogger(__name__)

PREFIX = "[dram-offload-trace]"
# Arbitrary: enough tokens to tell sessions apart, few enough to hash per event.
SID_TOKENS = 1024


def sid(tokens: Sequence[int]) -> str:
    """The name of the session ``tokens`` begins."""
    head = array("q", tokens[:SID_TOKENS]).tobytes()
    return hashlib.blake2b(head, digest_size=6).hexdigest()


class Tracer:
    """One rank's trace."""

    def __init__(self) -> None:
        # Last state emitted per slot (emit_on_change).
        self._states: Dict[str, Any] = {}
        # sid -> the longest length the decode stored of it, as far as this
        # rank's pushes know.
        self.stored: Dict[str, int] = {}
        # Host evictions of one session in a row, emitted as one line.
        self._evicting: Optional[Dict[str, Any]] = None

    def emit(self, event: str, /, **fields: Any) -> None:
        self.flush()
        self._write(event, fields)

    def emit_on_change(
        self, slot: str, state: Any, event: str, /, **fields: Any
    ) -> None:
        """Emit unless ``state`` is what the slot last emitted: for a
        condition polled every step."""
        if self._states.get(slot) == state:
            return
        self._states[slot] = state
        self.emit(event, **fields)

    def host_evicted(self, *, sid: str, before: int, after: int, **fields: Any) -> None:
        """A host eviction took the end of a session's path: joined with the
        evictions of the same session right before it."""
        pending = self._evicting
        if pending is not None and pending["sid"] == sid:
            pending["after"] = after
            pending["nodes"] += 1
            return
        self.flush()
        # The line is written with the next event: ``at`` is when the first
        # of these evictions happened (epoch seconds).
        self._evicting = dict(
            sid=sid,
            before=before,
            after=after,
            nodes=1,
            at=round(time.time(), 3),
            **fields,
        )

    def flush(self) -> None:
        pending, self._evicting = self._evicting, None
        if pending is not None:
            self._write("host_evict", pending)

    def reset(self) -> None:
        """The cache was reset: nothing is stored anywhere."""
        self.flush()
        self._states.clear()
        self.stored.clear()
        self._write("reset", {})

    @staticmethod
    def _write(event: str, fields: Dict[str, Any]) -> None:
        logger.info(
            "%s ev=%s %s",
            PREFIX,
            event,
            " ".join(f"{key}={_text(value)}" for key, value in fields.items()),
        )


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return str(int(value))
    return str(value).replace(" ", "_") or "-"
