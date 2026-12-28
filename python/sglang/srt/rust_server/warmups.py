"""Rust-mode ``--warmups``, which the Python HTTP server runs in its lifespan.

Without a Python HTTP server, the listener-hosting scheduler runs the
``--warmups`` registry through its own listener (each listener warms its own
DP rank) once its scheduler loop serves requests, and holds health at 503 until
they finish; the Rust startup warmup runs after them, as Python's does. A
failed warmup takes the server down, as a failed lifespan startup does in
Python mode; a drain that begins meanwhile (SIGTERM) only stops them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import math
import threading
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Dict, List, Optional

import aiohttp
import requests

from sglang.srt.entrypoints.warmup import _rust_server_warmups, _warmup_registry
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.utils import compute_num_reserved_tokens

if TYPE_CHECKING:
    from sglang.srt.rust_extensions._server import Server

logger = logging.getLogger(__name__)

# The GenerateReqInput fields a registered warmup may set; anything else would
# reach the listener as a field it might refuse or ignore.
_FORWARDED_FIELDS = (
    "text",
    "input_ids",
    "sampling_params",
    "image_data",
    "audio_data",
    "modalities",
    "bootstrap_host",
    "bootstrap_room",
    "rid",
    "stream",
    "return_logprob",
    "top_logprobs_num",
)


def rust_server_warmup_names(warmups: Optional[str]) -> List[str]:
    """``--warmups`` as Rust mode runs it: the comma-separated names, less the
    blank ones an empty value or a trailing comma leaves (Python warns about
    those and runs nothing for them)."""
    if warmups is None:
        return []
    return [name for name in warmups.split(",") if name.strip()]


def check_rust_server_warmups(names: List[str]) -> None:
    """Refuse a warmup Rust mode cannot run: one not marked Rust-capable, or
    one not registered at all (Python mode only warns about that).

    The launcher checks before it spawns the schedulers (``Engine``) and the
    scheduler that runs them checks again. The scheduler cannot tell a
    misspelled name from a warmup an entry point registered only in the
    launcher process, and skipping such a warmup would leave it silently
    unrun, so both refuse it."""
    unknown = sorted(name for name in names if name not in _warmup_registry)
    unsupported = sorted(
        name
        for name in names
        if name in _warmup_registry and name not in _rust_server_warmups
    )
    errors = []
    if unsupported:
        errors.append(
            f"{', '.join(unsupported)}: Rust mode runs only warmups registered "
            "with warmup(name, rust_server=True), which use only the "
            "TokenizerManager slice the listener serves"
        )
    if unknown:
        errors.append(
            f"{', '.join(unknown)}: not registered in this process (Rust-capable "
            "warmups must register when their module is imported)"
        )
    if errors:
        raise ValueError(
            "Rust-server mode (SGLANG_RUST_SERVER=1) cannot run --warmups "
            + "; ".join(errors)
            + ". Remove them or unset SGLANG_RUST_SERVER."
        )


def _warmup_timeout(disaggregation_mode: str) -> float:
    # The Rust startup warmup's bound (`warmup_timeout` in http/app.rs).
    timeout = envs.SGLANG_WARMUP_TIMEOUT.get()
    if timeout > 0 and math.isfinite(timeout):
        return timeout
    return 1800 if disaggregation_mode != "null" else 600


class _WarmupsStopped(Exception):
    """The server began draining: the warmups stop without failing."""


class _ListenerClient:
    """The slice of ``TokenizerManager`` a Rust-capable warmup uses, served by
    the listener: ``generate_request`` (one ``/generate`` per request, streamed
    when the request asks), ``abort_request`` (``/abort_request``),
    ``get_internal_state`` (``/server_info``), and the model facts
    ``is_generation``, ``context_len`` and ``num_reserved_tokens``.

    With ``--api-key`` the listener requires it on ``/generate`` and
    ``/server_info`` (``NORMAL`` routes, which ``--admin-api-key`` does not
    unlock), and ``/abort_request`` needs the admin key when there is one, so
    the client sends them; Python's warmups run in process and never cross
    that check."""

    # The Rust server serves generation models only (`RustServer.launch`).
    is_generation = True

    def __init__(
        self,
        base_url: str,
        timeout: float,
        api_key: Optional[str],
        is_draining: Callable[[], bool],
        *,
        context_len: int,
        admin_api_key: Optional[str] = None,
    ):
        self._base_url = base_url
        self._url = f"{base_url}/generate"
        # Checked before each request: a warmup may send hundreds, and a
        # draining listener still admits them.
        self._is_draining = is_draining
        # Each request's bound: `/generate` sends nothing until it finishes, so
        # a request the listener never answers fails after this long. A
        # streamed request fails when no chunk arrives for this long.
        self._timeout = timeout
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # `/abort_request` is an `admin_optional` route.
        admin_key = admin_api_key or api_key
        self._admin_headers = (
            {"Authorization": f"Bearer {admin_key}"} if admin_key else {}
        )
        # As `TokenizerManager` sets them.
        self.context_len = context_len
        self.num_reserved_tokens = compute_num_reserved_tokens()
        # The listener is this process's own; a proxy from the environment
        # (CI's http_proxy, whose no_proxy may not list the bind address) would
        # refuse or misroute it. aiohttp ignores the environment by default.
        self._session = requests.Session()
        self._session.trust_env = False

    @staticmethod
    def _payload(req: GenerateReqInput) -> Dict[str, Any]:
        # The listener answers a batch 200 even when an item fails.
        if isinstance(req.text, list) or (
            req.input_ids and isinstance(req.input_ids[0], list)
        ):
            raise ValueError("a Rust-mode warmup sent a batch request")
        payload = {}
        for field in dataclasses.fields(req):
            value = getattr(req, field.name)
            default = (
                field.default_factory()
                if field.default_factory is not dataclasses.MISSING
                else field.default
            )
            if value == default:
                continue
            if field.name not in _FORWARDED_FIELDS:
                raise ValueError(
                    f"a Rust-mode warmup set GenerateReqInput.{field.name}, "
                    "which it does not forward"
                )
            payload[field.name] = value
        return payload

    async def generate_request(
        self, req: GenerateReqInput, request: Optional[Any] = None
    ) -> AsyncIterator[Dict[str, Any]]:
        if self._is_draining():
            raise _WarmupsStopped()
        payload = self._payload(req)
        if req.stream:
            async for chunk in self._stream(payload):
                yield chunk
            return
        response = await asyncio.to_thread(
            self._session.post,
            self._url,
            json=payload,
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"warmup request failed: {response.status_code} {response.text[:500]}"
            )
        yield response.json()

    async def _stream(self, payload: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
        """Each server-sent event of a streamed ``/generate`` until ``[DONE]``.

        aiohttp rather than ``requests`` in a thread: a warmup may hold
        hundreds of streams open at once, more than the default executor has
        threads. A session per stream, since each stream holds its own
        connection, and so no connection pool limit queues a stream behind
        open ones."""
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=self._timeout, sock_read=self._timeout
        )
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                self._url, json=payload, headers=self._headers
            ) as response:
                if response.status != 200:
                    text = await response.text()
                    raise RuntimeError(
                        f"warmup request failed: {response.status} {text[:500]}"
                    )
                # Split on the event separator rather than read lines: a
                # non-incremental chunk carries the whole output so far, which
                # can outgrow aiohttp's line limit.
                buffer = b""
                async for data in response.content.iter_any():
                    buffer += data
                    *events, buffer = buffer.split(b"\n\n")
                    for event in events:
                        if not event.startswith(b"data:"):
                            continue
                        body = event[len(b"data:") :].strip()
                        if body == b"[DONE]":
                            return
                        chunk = json.loads(body)
                        if "error" in chunk:
                            raise RuntimeError(
                                f"warmup request failed: {str(chunk['error'])[:500]}"
                            )
                        yield chunk
        raise RuntimeError("warmup request failed: the stream ended without [DONE]")

    def abort_request(self, rid: str = "", abort_all: bool = False) -> None:
        """``/abort_request``. Synchronous, as ``TokenizerManager``'s is: the
        listener answers once it has queued the abort, so this holds the
        event loop for one local round trip."""
        response = self._session.post(
            f"{self._base_url}/abort_request",
            json={"rid": rid, "abort_all": abort_all},
            headers=self._admin_headers,
            timeout=self._timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"warmup abort failed: {response.status_code} {response.text[:500]}"
            )

    async def get_internal_state(self) -> List[Dict[str, Any]]:
        """Each DP rank's internal state, in rank order, from ``/server_info``.

        Python's internal state is the resolved server arguments plus the
        scheduler's runtime fields. ``/server_info`` reports the server
        arguments once, at its top level, and an allowlist of the runtime
        fields per rank, so each rank's state here is the top level overlaid
        with that rank's fields."""
        response = await asyncio.to_thread(
            self._session.get,
            f"{self._base_url}/server_info",
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"warmup server_info failed: {response.status_code} "
                f"{response.text[:500]}"
            )
        info = response.json()
        states = info.pop("internal_states")
        return [{**info, **state} for state in states]


def _run_warmups(
    server: Server,
    base_url: str,
    disaggregation_mode: str,
    warmup_names: List[str],
    api_key: Optional[str],
    admin_api_key: Optional[str],
    context_len: int,
    scheduler_loop_started: threading.Event,
    is_draining: Callable[[], bool],
    on_failure: Callable[[str], None],
) -> None:
    # What a failure names.
    stage = "startup"
    try:
        client = _ListenerClient(
            base_url,
            _warmup_timeout(disaggregation_mode),
            api_key,
            is_draining,
            context_len=context_len,
            admin_api_key=admin_api_key,
        )
        # Python runs them once the schedulers are up; each request's timeout
        # must not count the rest of scheduler initialization.
        while not scheduler_loop_started.wait(timeout=1.0):
            if is_draining():
                raise _WarmupsStopped()
        for name in warmup_names:
            stage = name
            logger.info(f"Running warmup {name}")
            asyncio.run(_warmup_registry[name](disaggregation_mode, client))
        stage = "health release"
        # A drain that began during the last request: releasing would start
        # the Rust startup warmup under the drain.
        if is_draining():
            raise _WarmupsStopped()
        server.finish_custom_warmups()
        logger.info("Warmup ended")
    except BaseException as e:
        if is_draining():
            # Stopped by the drain, or the drain closed the listener under it;
            # health stays 503 through the drain.
            logger.info(f"Warmup stopped: the server is draining ({e!r})")
            return
        logger.exception(f"Custom warmup {stage} failed")
        on_failure(f"custom warmup {stage} failed: {e!r}")


def start_rust_server_warmups(
    server: Server,
    base_url: str,
    disaggregation_mode: str,
    warmup_names: List[str],
    api_key: Optional[str],
    admin_api_key: Optional[str],
    context_len: int,
    scheduler_loop_started: threading.Event,
    is_draining: Callable[[], bool],
    on_failure: Callable[[str], None],
) -> Optional[threading.Thread]:
    """Run the warmups off the scheduler thread, once ``scheduler_loop_started``
    is set; release health once they all finish, and call ``on_failure`` with
    the error if one fails. Once ``is_draining``, the rest are skipped and a
    failure is not one."""
    if not warmup_names:
        return None
    thread = threading.Thread(
        target=_run_warmups,
        args=(
            server,
            base_url,
            disaggregation_mode,
            warmup_names,
            api_key,
            admin_api_key,
            context_len,
            scheduler_loop_started,
            is_draining,
            on_failure,
        ),
        name="rust-server-warmups",
        daemon=True,
    )
    thread.start()
    return thread
