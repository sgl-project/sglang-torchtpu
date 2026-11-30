# SPDX-License-Identifier: Apache-2.0
"""Per-request host stage timestamps (SGLANG_TPU_STAGE_TIMER).

Each process keeps the wall-clock ns (``time.time_ns()``, comparable across
the processes of a host and with the container runtime's log timestamps) at
which a request passed each stage, keyed by request id. The HTTP process's
stages ride to the scheduler on the request's ``time_stats`` (its pickled
state carries them); TP0's scheduler logs one line per request when the
prefill program dispatches the request's first window, then forgets it.

Stages, in order: ``http_body`` (the last body chunk arrived), ``parsed``
(the endpoint has the validated request), ``rendered`` (chat rendered and
tokenized), ``sent`` (dispatched to the scheduler), ``sched_recv``,
``prefix_match``, ``admitted`` (into a prefill batch), ``r2t`` (the batch's
req_to_token rows written), ``page_starts`` (the K3 worker read them),
``dispatch`` (the first window queued on the device).

Off (the default), hooks/stage_timer.py installs no hooks and the two direct
calls from the K3 worker and prefill program cost one attribute read.
"""

from __future__ import annotations

import collections
import contextvars
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

STAGES = (
    "http_body",
    "parsed",
    "rendered",
    "sent",
    "sched_recv",
    "prefix_match",
    "admitted",
    "r2t",
    "page_starts",
    "dispatch",
)
# Requests that never reach a prefill window (aborted, errors) must not
# accumulate: the oldest go first past this many.
MAX_TRACKED = 4096
# The attribute of a request's time_stats that carries the HTTP stages.
CARRY_ATTR = "_k3_stage_ns"


def _env_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_STAGE_TIMER.get())


# Read once per process; tests flip it with set_enabled.
ON = _env_enabled()

# The HTTP request being handled (set by the ASGI middleware): its stamps.
_CURRENT: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "k3_stage_ns", default=None
)
_by_rid: collections.OrderedDict[str, dict[str, int]] = collections.OrderedDict()


def set_enabled(value: bool) -> None:
    global ON
    ON = bool(value)


def now() -> int:
    return time.time_ns()


def stamps(rid: Any) -> dict[str, int]:
    """The request's stamps (created on first use)."""
    rid = str(rid)
    found = _by_rid.get(rid)
    if found is None:
        found = _by_rid[rid] = {}
        while len(_by_rid) > MAX_TRACKED:
            _by_rid.popitem(last=False)
    return found


def mark(rid: Any, stage: str, ns: int | None = None) -> None:
    """Record ``stage`` for request ``rid`` once (the first time wins: a
    chunked prompt passes the scheduler stages once per chunk)."""
    if rid is None:
        return
    found = stamps(rid)
    if stage not in found:
        found[stage] = now() if ns is None else ns


def adopt(rid: Any, carried: dict | None) -> None:
    """Merge stages recorded in another process (the first record wins)."""
    if rid is None or not carried:
        return
    found = stamps(rid)
    for stage, ns in carried.items():
        found.setdefault(stage, int(ns))


def current() -> dict | None:
    """The stamps of the HTTP request being handled in this task, if any."""
    return _CURRENT.get()


def format_line(rid: str, found: dict[str, int]) -> str:
    fields = " ".join(f"{stage}={found.get(stage, '-')}" for stage in STAGES)
    return f"K3 stage ns: {rid} {fields}"


def dispatched(rids, rank: int = 0) -> None:
    """The first window of each of ``rids`` is queued: record it, and on rank
    0 log each request's line once."""
    stamp = now()
    for rid in rids:
        rid = str(rid)
        found = _by_rid.get(rid)
        if found is None or "dispatch" in found:
            continue
        found["dispatch"] = stamp
        if rank == 0:
            logger.info(format_line(rid, found))
        del _by_rid[rid]


class StageTimerMiddleware:
    """ASGI middleware: the time the request body's last chunk arrived, and
    the request's stamps for the handler (a context variable)."""

    PATHS = ("/v1/chat/completions", "/v1/completions", "/generate")

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("path") not in self.PATHS:
            await self.app(scope, receive, send)
            return
        found: dict[str, int] = {}

        async def timed_receive():
            message = await receive()
            if message.get("type") == "http.request" and not message.get(
                "more_body", False
            ):
                found.setdefault("http_body", now())
            return message

        token = _CURRENT.set(found)
        try:
            await self.app(scope, timed_receive, send)
        finally:
            _CURRENT.reset(token)
