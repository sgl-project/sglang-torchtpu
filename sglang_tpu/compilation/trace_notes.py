"""Facts a direct_compile trace learns that code after the warmup relies on.

Python that runs while ``direct_compile`` traces a graph can note a fact about
it (``record``), e.g. which kernel path a forward hook took. ``direct_compile``
keeps each traced graph's notes in its ``ExecutableInterface``, so they travel
with the executable: the lowered-graph store saves them with the entry, and
shared (SPMD) compilation hands the owner's notes to every consumer. Where a
graph is bound without tracing it (a store hit, a shared-compile consumer),
``replay`` applies the notes through the handler registered for each kind
(``register_replay``), as the trace would have.

A note's payload must be JSON: the store writes it as JSON, and replay hands
the decoded value (lists for tuples) to the handler.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

# One note: (kind, JSON payload).
Note = tuple[str, str]

_ACTIVE: ContextVar[list[Note] | None] = ContextVar(
    "tpu_direct_compile_trace_notes", default=None
)
_REPLAY: dict[str, Callable[[Any], None]] = {}


@contextmanager
def collect() -> Iterator[list[Note]]:
    """Collect the notes ``record`` takes while the block runs (one trace)."""
    notes: list[Note] = []
    token = _ACTIVE.set(notes)
    try:
        yield notes
    finally:
        _ACTIVE.reset(token)


def record(kind: str, payload: Any) -> bool:
    """Note ``payload`` for the graph being traced. Returns False, keeping
    nothing, when no direct_compile trace is collecting notes."""
    notes = _ACTIVE.get()
    if notes is None:
        return False
    notes.append((kind, json.dumps(payload, sort_keys=True)))
    return True


def register_replay(kind: str, handler: Callable[[Any], None]) -> None:
    """How to apply a ``kind`` note to a graph bound without tracing it. The
    module that records the kind registers it when it installs (idempotent)."""
    _REPLAY[kind] = handler


def missing_handlers(notes: Iterable[Note]) -> list[str]:
    """The kinds in ``notes`` that no handler replays."""
    return sorted({kind for kind, _ in notes if kind not in _REPLAY})


def replay(notes: Iterable[Note]) -> None:
    """Apply a graph's notes as its trace would have. Raises, applying
    nothing, if a kind has no handler: the check or state that needs the fact
    would silently go without it."""
    notes = tuple(notes)
    missing = missing_handlers(notes)
    if missing:
        raise RuntimeError(
            f"no trace-note handler for {', '.join(missing)}: a graph bound "
            "without tracing would skip what its trace noted"
        )
    for kind, payload in notes:
        _REPLAY[kind](json.loads(payload))
