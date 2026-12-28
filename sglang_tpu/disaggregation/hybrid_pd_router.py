#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone Adaptive Hybrid PD Router.

Zero-torch / zero-sglang (stdlib + ``aiohttp``) async HTTP router implementing
Adaptive Hybrid PD (Stateful-Helper P0 + Decode Local Small-Prefill) by calling
the exact same ``decide_hybrid_prefill_route(inputs, cfg)`` function as Decode
from ``sglang_tpu.hybrid_pd_policy`` (or a sibling ``hybrid_pd_policy.py`` when
run standalone).

Flow per request:
1. Map the session (from routing/session headers, body fields, or prompt
   prefix) to its sticky Decode worker ``D_i`` (new sessions pick the least
   loaded Decode worker).
2. Build ``HybridRouteInputs`` and call ``decide_hybrid_prefill_route``.
3. If ``decision.run_local`` is True (warm small-delta continuation OR cold
   Turn-0 spill onto an idle Decode while P0 is busy), forward directly to
   ``D_i`` with ``X-Sglang-P0-Inflight`` (stripping ``bootstrap_*``).
4. Decode re-evaluates ``decide_hybrid_prefill_route`` using its exact
   ``tree_cache`` prefix match and live Decode load. If Decode rejects at
   intake with HTTP 409 + ``X-Sglang-Offload-Prefill: 1`` (zero TPU forward),
   the router transparently falls back to ``P0 -> Raiden -> D_i`` preserving
   full streaming (SSE) and non-streaming fidelity.

Example CLI:
    python3 -m sglang_tpu.disaggregation.hybrid_pd_router \\
        --prefill http://10.0.0.1:30000 8998 \\
        --decode http://10.0.0.2:30000 \\
        --decode http://10.0.0.3:30000 \\
        --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import ipaddress
import json
import logging
import random
import sys
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import aiohttp
from aiohttp import web

try:
    from sglang_tpu.hybrid_pd_policy import (
        REASON_COLD_IDLE_SPILL,
        HybridPolicyConfig,
        HybridRouteDecision,
        HybridRouteInputs,
        decide_hybrid_prefill_route,
    )
except ImportError:
    # Allow running standalone (e.g., scratch/1p2d_v13/hybrid_pd_router.py)
    # alongside a sibling hybrid_pd_policy.py without PYTHONPATH.
    _HERE = str(Path(__file__).resolve().parent)
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from hybrid_pd_policy import (  # type: ignore[no-redef]
        REASON_COLD_IDLE_SPILL,
        HybridPolicyConfig,
        HybridRouteDecision,
        HybridRouteInputs,
        decide_hybrid_prefill_route,
    )

logger = logging.getLogger("hybrid_pd_router")

# Wire protocol constants shared with sglang_tpu.hybrid_pd_decode.
HYBRID_OFFLOAD_HEADER = "X-Sglang-Offload-Prefill"
HYBRID_OFFLOAD_MARKER = "SGLANG_HYBRID_OFFLOAD_PREFILL:"
HYBRID_P0_INFLIGHT_HEADER = "X-Sglang-P0-Inflight"

_AIOHTTP_READ_CHUNK_BYTES = 64 * 1024
_PREFILL_DRAIN_TIMEOUT_SECS = 60.0
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)
_SESSION_HEADERS = (
    "x-routing-key",
    "x-correlation-id",
    "x-session-id",
    "x-conversation-id",
)
_SESSION_BODY_FIELDS = (
    "routing_key",
    "conversation_id",
    "session_id",
    "user",
)


def parse_offload_payload(data: Any) -> Optional[Dict[str, Any]]:
    """Decode structured hybrid offload telemetry from a JSON body or string."""
    if isinstance(data, dict):
        if data.get("offload_to_prefill") is True:
            return dict(data)
        for key in ("offload", "detail", "message", "meta_info", "finish_reason"):
            if key in data:
                parsed = parse_offload_payload(data[key])
                if parsed is not None:
                    return parsed
        err = data.get("error")
        if isinstance(err, dict):
            parsed = parse_offload_payload(err.get("message"))
            if parsed is not None:
                return parsed
        return None
    if isinstance(data, (bytes, bytearray)):
        data = data.decode("utf-8", errors="ignore")
    if not isinstance(data, str):
        return None
    text = data.strip()
    if text.startswith("data:"):
        text = text[5:].strip()
    if text.startswith(HYBRID_OFFLOAD_MARKER):
        try:
            obj = json.loads(text[len(HYBRID_OFFLOAD_MARKER) :])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    if text.startswith("{"):
        try:
            obj = json.loads(text)
            return parse_offload_payload(obj)
        except json.JSONDecodeError:
            return None
    return None


def _estimate_prompt_tokens(payload: Mapping[str, Any]) -> int:
    """Fast event-loop-safe prompt token estimate without invoking a tokenizer."""
    input_ids = payload.get("input_ids")
    if isinstance(input_ids, list):
        if input_ids and isinstance(input_ids[0], list):
            return sum(len(row) for row in input_ids if isinstance(row, list))
        return len(input_ids)

    messages = payload.get("messages")
    if isinstance(messages, list):
        chars = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chars += len(part["text"])
        return max(1, chars // 4) if chars > 0 else 0

    for key in ("prompt", "text"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return max(1, len(val) // 4)
        if isinstance(val, list):
            if val and isinstance(val[0], int):
                return len(val)
            chars = sum(len(item) for item in val if isinstance(item, str))
            return max(1, chars // 4) if chars > 0 else 0
    return 0


def _extract_session_key(headers: Mapping[str, str], payload: Mapping[str, Any]) -> str:
    """Extract a sticky session key from headers, body fields, or prompt prefix."""
    lower_headers = {k.lower(): v for k, v in headers.items()}
    for hdr in _SESSION_HEADERS:
        val = lower_headers.get(hdr)
        if val and str(val).strip():
            return f"hdr:{hdr}:{str(val).strip()}"

    for field_name in _SESSION_BODY_FIELDS:
        val = payload.get(field_name)
        if isinstance(val, str) and val.strip():
            return f"body:{field_name}:{val.strip()}"

    hasher = hashlib.sha256()
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        # Hash up to the first two messages (typically system + initial user
        # prompt) so multi-turn appends map to the exact same session key.
        for msg in messages[:2]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", ""))
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "")
                    for p in content
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                )
            hasher.update(role.encode("utf-8", errors="ignore"))
            hasher.update(b":")
            hasher.update(str(content)[:2048].encode("utf-8", errors="ignore"))
            hasher.update(b"\n")
        return "pfx:" + hasher.hexdigest()[:24]

    input_ids = payload.get("input_ids")
    if isinstance(input_ids, list) and input_ids:
        head = input_ids[0][:512] if isinstance(input_ids[0], list) else input_ids[:512]
        hasher.update(json.dumps(head, separators=(",", ":")).encode("ascii"))
        return "ids:" + hasher.hexdigest()[:24]

    for key in ("prompt", "text"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            hasher.update(val[:2048].encode("utf-8", errors="ignore"))
            return "txt:" + hasher.hexdigest()[:24]
        if isinstance(val, list) and val:
            hasher.update(json.dumps(val[:256], separators=(",", ":")).encode("utf-8"))
            return "txt:" + hasher.hexdigest()[:24]

    return f"ephemeral:{random.getrandbits(64):x}"


def _bootstrap_host_from_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    try:
        ipaddress.IPv6Address(host)
        return f"[{host}]"
    except ValueError:
        return host


@dataclass(frozen=True)
class PrefillEndpoint:
    """One disaggregated Prefill backend (e.g. ``P0``) and its bootstrap port."""

    url: str
    bootstrap_port: int = 8998


@dataclass(frozen=True)
class HybridRouterConfig:
    """Configuration for ``AdaptiveHybridPDRouter``."""

    prefills: Tuple[PrefillEndpoint, ...]
    decodes: Tuple[str, ...]
    host: str = "0.0.0.0"
    port: int = 8000
    timeout_secs: float = 600.0
    session_ttl_secs: float = 3600.0
    max_sessions: int = 65536
    policy: HybridPolicyConfig = field(default_factory=HybridPolicyConfig)


@dataclass
class _PrefillState:
    endpoint: PrefillEndpoint
    inflight_reqs: int = 0
    inflight_tokens: int = 0


@dataclass
class _DecodeState:
    url: str
    active_decode_reqs: int = 0
    waiting_pd_reqs: int = 0
    inflight_local_prefills: int = 0
    inflight_local_prefill_tokens: int = 0
    inflight_tokens: int = 0
    assigned_sessions: int = 0


@dataclass
class _SessionRecord:
    decode_url: str
    turns: int = 0
    last_prompt_tokens: int = 0
    last_seen: float = field(default_factory=time.monotonic)


@dataclass
class HybridRouterTelemetry:
    """Live routing and fallback counters exposed on ``GET /hybrid_stats``."""

    total_requests: int = 0
    d_local_ok: int = 0
    d_cold_spill_ok: int = 0
    d_guard_offload: int = 0
    p0_direct: int = 0
    local_reasons: Dict[str, int] = field(default_factory=dict)
    router_offload_reasons: Dict[str, int] = field(default_factory=dict)
    decode_offload_reasons: Dict[str, int] = field(default_factory=dict)

    def snapshot(self) -> Dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "d_local_ok": self.d_local_ok,
            "d_cold_spill_ok": self.d_cold_spill_ok,
            "d_guard_offload": self.d_guard_offload,
            "p0_direct": self.p0_direct,
            "local_reasons": dict(self.local_reasons),
            "router_offload_reasons": dict(self.router_offload_reasons),
            "decode_offload_reasons": dict(self.decode_offload_reasons),
        }


class AdaptiveHybridPDRouter:
    """Async HTTP router for Adaptive Hybrid PD on SGLang TPU."""

    def __init__(self, config: HybridRouterConfig) -> None:
        if not config.prefills:
            raise ValueError("At least one --prefill endpoint is required")
        if not config.decodes:
            raise ValueError("At least one --decode endpoint is required")
        self.config = config
        self.prefills: List[_PrefillState] = [
            _PrefillState(
                endpoint=PrefillEndpoint(
                    url=ep.url.rstrip("/"), bootstrap_port=ep.bootstrap_port
                )
            )
            for ep in config.prefills
        ]
        self.decodes: Dict[str, _DecodeState] = {
            url.rstrip("/"): _DecodeState(url=url.rstrip("/")) for url in config.decodes
        }
        self._decode_order: List[str] = list(self.decodes.keys())
        self._sessions: OrderedDict[str, _SessionRecord] = OrderedDict()
        self.telemetry = HybridRouterTelemetry()
        self._client_session: Optional[aiohttp.ClientSession] = None
        self._background_tasks: set[asyncio.Task] = set()

    def _spawn_background(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    async def start(self) -> None:
        if self._client_session is None or self._client_session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_secs)
            connector = aiohttp.TCPConnector(limit=0)
            self._client_session = aiohttp.ClientSession(
                timeout=timeout, connector=connector
            )

    async def close(self) -> None:
        if self._background_tasks:
            pending = list(self._background_tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self._background_tasks.clear()
        if self._client_session is not None and not self._client_session.closed:
            await self._client_session.close()
        self._client_session = None

    def _evict_stale_sessions(self, now: float) -> None:
        cutoff = now - self.config.session_ttl_secs
        while self._sessions:
            _, rec = next(iter(self._sessions.items()))
            if (
                rec.last_seen >= cutoff
                and len(self._sessions) <= self.config.max_sessions
            ):
                break
            self._sessions.popitem(last=False)
            d_state = self.decodes.get(rec.decode_url)
            if d_state is not None and d_state.assigned_sessions > 0:
                d_state.assigned_sessions -= 1

    def _select_prefill(self) -> _PrefillState:
        return min(self.prefills, key=lambda p: (p.inflight_reqs, p.inflight_tokens))

    def _select_decode_for_new_session(self) -> _DecodeState:
        return min(
            (self.decodes[u] for u in self._decode_order),
            key=lambda d: (
                d.active_decode_reqs,
                d.inflight_local_prefills,
                d.inflight_local_prefill_tokens,
                d.waiting_pd_reqs,
                d.assigned_sessions,
            ),
        )

    def _get_or_create_session(self, session_key: str) -> _SessionRecord:
        now = time.monotonic()
        self._evict_stale_sessions(now)
        rec = self._sessions.get(session_key)
        if rec is not None and rec.decode_url in self.decodes:
            rec.last_seen = now
            self._sessions.move_to_end(session_key)
            return rec
        chosen = self._select_decode_for_new_session()
        chosen.assigned_sessions += 1
        rec = _SessionRecord(decode_url=chosen.url, turns=0, last_seen=now)
        self._sessions[session_key] = rec
        return rec

    def evaluate_route(
        self,
        *,
        session: _SessionRecord,
        decode: _DecodeState,
        prefill: _PrefillState,
        prompt_tokens: int,
    ) -> Tuple[HybridRouteInputs, HybridRouteDecision]:
        """Build ``HybridRouteInputs`` and call ``decide_hybrid_prefill_route``."""
        eff_prompt = max(1, int(prompt_tokens))
        est_prefix_hit = (
            0 if session.turns == 0 else min(eff_prompt, session.last_prompt_tokens)
        )
        est_delta = max(0, eff_prompt - est_prefix_hit)
        inputs = HybridRouteInputs(
            input_len=eff_prompt,
            prefix_hit_len=est_prefix_hit,
            delta_tokens=est_delta,
            running_decode_bs=decode.active_decode_reqs,
            local_prefill_queue_tokens=decode.inflight_local_prefill_tokens,
            p0_inflight_reqs=prefill.inflight_reqs,
        )
        return inputs, decide_hybrid_prefill_route(inputs, self.config.policy)

    def _forward_headers(self, request: web.Request) -> Dict[str, str]:
        out: Dict[str, str] = {}
        p0_hdr = HYBRID_P0_INFLIGHT_HEADER.lower()
        for key, val in request.headers.items():
            low = key.lower()
            if low in _HOP_BY_HOP_HEADERS or low == p0_hdr:
                continue
            out[key] = val
        return out

    def _is_offload_response(
        self, status: int, headers: Mapping[str, str], body: bytes
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        header_flag = headers.get(HYBRID_OFFLOAD_HEADER) == "1"
        if status == HTTPStatus.CONFLICT:
            parsed = parse_offload_payload(body)
            if header_flag or parsed is not None:
                return True, parsed
        return False, None

    def _debit_local_decode(
        self, decode: _DecodeState, *, prompt_tokens: int, delta_tokens: int
    ) -> None:
        decode.active_decode_reqs += 1
        decode.inflight_local_prefills += 1
        decode.inflight_local_prefill_tokens += delta_tokens
        decode.inflight_tokens += prompt_tokens

    def _credit_local_prefill(self, decode: _DecodeState, *, delta_tokens: int) -> None:
        decode.inflight_local_prefills = max(0, decode.inflight_local_prefills - 1)
        decode.inflight_local_prefill_tokens = max(
            0, decode.inflight_local_prefill_tokens - delta_tokens
        )

    def _credit_local_decode(
        self,
        decode: _DecodeState,
        *,
        prompt_tokens: int,
        delta_tokens: int,
        credit_prefill: bool = True,
    ) -> None:
        decode.active_decode_reqs = max(0, decode.active_decode_reqs - 1)
        if credit_prefill:
            self._credit_local_prefill(decode, delta_tokens=delta_tokens)
        decode.inflight_tokens = max(0, decode.inflight_tokens - prompt_tokens)

    async def _try_direct_decode_non_stream(
        self,
        *,
        decode: _DecodeState,
        endpoint: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        prompt_tokens: int,
        delta_tokens: int,
    ) -> Tuple[Optional[web.Response], Optional[Dict[str, Any]]]:
        """Attempt non-streaming direct local prefill on ``decode``.

        Returns ``(response, None)`` if handled, or ``(None, offload_payload)``
        if Decode rejected with HTTP 409 + ``X-Sglang-Offload-Prefill: 1``.
        """
        assert self._client_session is not None
        self._debit_local_decode(
            decode, prompt_tokens=prompt_tokens, delta_tokens=delta_tokens
        )
        try:
            async with self._client_session.post(
                f"{decode.url}/{endpoint}", json=payload, headers=headers
            ) as resp:
                body = await resp.read()
                is_offload, offload_info = self._is_offload_response(
                    resp.status, resp.headers, body
                )
                if is_offload:
                    return None, offload_info or {"reason": "offload"}
                content_type = resp.headers.get("Content-Type", "application/json")
                return (
                    web.Response(
                        status=resp.status,
                        body=body,
                        headers={"Content-Type": content_type},
                    ),
                    None,
                )
        finally:
            self._credit_local_decode(
                decode, prompt_tokens=prompt_tokens, delta_tokens=delta_tokens
            )

    async def _try_direct_decode_stream(
        self,
        *,
        request: web.Request,
        decode: _DecodeState,
        endpoint: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        prompt_tokens: int,
        delta_tokens: int,
    ) -> Tuple[Optional[web.StreamResponse], Optional[Dict[str, Any]]]:
        """Attempt streaming (SSE) direct local prefill on ``decode``.

        Waits for status headers (and peeks the first SSE chunk for raw
        ``/generate`` streaming fallback) BEFORE committing HTTP 200 to the
        client so offload fallback to ``P0 -> D_i`` is 100% transparent.
        """
        assert self._client_session is not None
        self._debit_local_decode(
            decode, prompt_tokens=prompt_tokens, delta_tokens=delta_tokens
        )
        prefill_credited = False
        try:
            async with self._client_session.post(
                f"{decode.url}/{endpoint}", json=payload, headers=headers
            ) as resp:
                if resp.status == HTTPStatus.CONFLICT:
                    body = await resp.read()
                    is_offload, offload_info = self._is_offload_response(
                        resp.status, resp.headers, body
                    )
                    if is_offload:
                        return None, offload_info or {"reason": "offload"}
                    return (
                        web.Response(
                            status=resp.status,
                            body=body,
                            headers={
                                "Content-Type": resp.headers.get(
                                    "Content-Type", "application/json"
                                )
                            },
                        ),
                        None,
                    )

                if resp.status != HTTPStatus.OK:
                    body = await resp.read()
                    return (
                        web.Response(
                            status=resp.status,
                            body=body,
                            headers={
                                "Content-Type": resp.headers.get(
                                    "Content-Type", "application/json"
                                )
                            },
                        ),
                        None,
                    )

                # Peek first chunk before committing HTTP 200 headers so raw
                # /generate streaming aborts also fall back transparently.
                chunk_iter = resp.content.iter_chunked(_AIOHTTP_READ_CHUNK_BYTES)
                first_chunk = await chunk_iter.__anext__()
                if HYBRID_OFFLOAD_MARKER.encode("ascii") in first_chunk:
                    parsed = parse_offload_payload(first_chunk)
                    if parsed is not None:
                        return None, parsed

                # First non-offload SSE chunk proves local prefill finished and
                # Decode is now generating tokens; release local-prefill queue
                # counters immediately so concurrent warm turns are not bounced
                # with offload_backlog while this request streams decode tokens.
                self._credit_local_prefill(decode, delta_tokens=delta_tokens)
                prefill_credited = True

                stream_resp = web.StreamResponse(
                    status=resp.status,
                    headers={
                        "Content-Type": resp.headers.get(
                            "Content-Type", "text/event-stream"
                        ),
                        "Cache-Control": "no-cache",
                    },
                )
                await stream_resp.prepare(request)
                if first_chunk:
                    await stream_resp.write(first_chunk)
                async for chunk in chunk_iter:
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp, None
        except StopAsyncIteration:
            if not prefill_credited:
                self._credit_local_prefill(decode, delta_tokens=delta_tokens)
                prefill_credited = True
            stream_resp = web.StreamResponse(status=HTTPStatus.OK)
            await stream_resp.prepare(request)
            await stream_resp.write_eof()
            return stream_resp, None
        finally:
            self._credit_local_decode(
                decode,
                prompt_tokens=prompt_tokens,
                delta_tokens=delta_tokens,
                credit_prefill=not prefill_credited,
            )

    async def _forward_pd_non_stream(
        self,
        *,
        prefill: _PrefillState,
        decode: _DecodeState,
        endpoint: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        prompt_tokens: int,
    ) -> web.Response:
        assert self._client_session is not None
        pd_payload = dict(payload)
        pd_payload["bootstrap_host"] = _bootstrap_host_from_url(prefill.endpoint.url)
        pd_payload["bootstrap_port"] = prefill.endpoint.bootstrap_port
        pd_payload["bootstrap_room"] = random.randint(0, 2**63 - 1)

        prefill.inflight_reqs += 1
        prefill.inflight_tokens += prompt_tokens
        decode.waiting_pd_reqs += 1
        decode.inflight_tokens += prompt_tokens
        promoted_to_decode = False
        decode_finished = False

        async def _call_prefill() -> Tuple[int, bytes]:
            nonlocal promoted_to_decode
            try:
                async with self._client_session.post(
                    f"{prefill.endpoint.url}/{endpoint}",
                    json=pd_payload,
                    headers=headers,
                ) as p_resp:
                    return p_resp.status, await p_resp.read()
            finally:
                prefill.inflight_reqs = max(0, prefill.inflight_reqs - 1)
                prefill.inflight_tokens = max(
                    0, prefill.inflight_tokens - prompt_tokens
                )
                if not decode_finished and not promoted_to_decode:
                    promoted_to_decode = True
                    decode.waiting_pd_reqs = max(0, decode.waiting_pd_reqs - 1)
                    decode.active_decode_reqs += 1

        async def _call_decode() -> Tuple[int, bytes, str]:
            nonlocal decode_finished
            try:
                async with self._client_session.post(
                    f"{decode.url}/{endpoint}",
                    json=pd_payload,
                    headers=headers,
                ) as d_resp:
                    return (
                        d_resp.status,
                        await d_resp.read(),
                        d_resp.headers.get("Content-Type", "application/json"),
                    )
            finally:
                decode_finished = True
                if promoted_to_decode:
                    decode.active_decode_reqs = max(0, decode.active_decode_reqs - 1)
                else:
                    decode.waiting_pd_reqs = max(0, decode.waiting_pd_reqs - 1)
                decode.inflight_tokens = max(0, decode.inflight_tokens - prompt_tokens)

        (_, _), (d_status, d_body, d_ctype) = await asyncio.gather(
            _call_prefill(), _call_decode()
        )
        return web.Response(
            status=d_status, body=d_body, headers={"Content-Type": d_ctype}
        )

    async def _forward_pd_stream(
        self,
        *,
        request: web.Request,
        prefill: _PrefillState,
        decode: _DecodeState,
        endpoint: str,
        payload: Dict[str, Any],
        headers: Dict[str, str],
        prompt_tokens: int,
    ) -> web.StreamResponse:
        assert self._client_session is not None
        pd_payload = dict(payload)
        pd_payload["bootstrap_host"] = _bootstrap_host_from_url(prefill.endpoint.url)
        pd_payload["bootstrap_port"] = prefill.endpoint.bootstrap_port
        pd_payload["bootstrap_room"] = random.randint(0, 2**63 - 1)

        prefill.inflight_reqs += 1
        prefill.inflight_tokens += prompt_tokens
        decode.waiting_pd_reqs += 1
        decode.inflight_tokens += prompt_tokens
        promoted_to_decode = False
        decode_done = asyncio.Event()

        async def _run_and_drain_prefill() -> None:
            drain_task: Optional[asyncio.Task] = None
            done_wait: Optional[asyncio.Task] = None
            try:
                async with self._client_session.post(
                    f"{prefill.endpoint.url}/{endpoint}",
                    json=pd_payload,
                    headers=headers,
                ) as p_resp:
                    if p_resp.status != HTTPStatus.OK:
                        logger.warning(
                            "Prefill backend %s/%s returned HTTP %d (room=%s)",
                            prefill.endpoint.url,
                            endpoint,
                            p_resp.status,
                            pd_payload["bootstrap_room"],
                        )

                    async def _drain() -> None:
                        async for _ in p_resp.content.iter_chunked(
                            _AIOHTTP_READ_CHUNK_BYTES
                        ):
                            pass

                    # SGLang streaming endpoints return HTTP 200 SSE headers
                    # immediately while requests are still queued on P0. While
                    # Decode is running, give P0 the full request timeout
                    # (ClientTimeout(total=timeout_secs)) instead of cutting it
                    # off at _PREFILL_DRAIN_TIMEOUT_SECS. Only apply the bounded
                    # drain timeout after Decode finishes.
                    drain_task = asyncio.create_task(_drain())
                    done_wait = asyncio.create_task(decode_done.wait())
                    done, _ = await asyncio.wait(
                        {drain_task, done_wait},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if drain_task in done:
                        await drain_task
                    else:
                        await asyncio.wait_for(
                            drain_task,
                            timeout=min(
                                _PREFILL_DRAIN_TIMEOUT_SECS, self.config.timeout_secs
                            ),
                        )
            except (asyncio.TimeoutError, aiohttp.ClientError, asyncio.CancelledError):
                logger.debug(
                    "Prefill stream drain ended early for %s", prefill.endpoint.url
                )
            finally:
                for task in (drain_task, done_wait):
                    if task is not None and not task.done():
                        task.cancel()
                pending = [t for t in (drain_task, done_wait) if t is not None]
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                prefill.inflight_reqs = max(0, prefill.inflight_reqs - 1)
                prefill.inflight_tokens = max(
                    0, prefill.inflight_tokens - prompt_tokens
                )

        # Spawn P0 concurrently and keep draining in background even if D
        # finishes streaming first (mirrors mini_lb's drain_prefill_then_close).
        self._spawn_background(_run_and_drain_prefill())

        try:
            async with self._client_session.post(
                f"{decode.url}/{endpoint}", json=pd_payload, headers=headers
            ) as d_resp:
                if d_resp.status != HTTPStatus.OK:
                    body = await d_resp.read()
                    return web.Response(
                        status=d_resp.status,
                        body=body,
                        headers={
                            "Content-Type": d_resp.headers.get(
                                "Content-Type", "application/json"
                            )
                        },
                    )
                stream_resp = web.StreamResponse(
                    status=d_resp.status,
                    headers={
                        "Content-Type": d_resp.headers.get(
                            "Content-Type", "text/event-stream"
                        ),
                        "Cache-Control": "no-cache",
                    },
                )
                await stream_resp.prepare(request)
                async for chunk in d_resp.content.iter_chunked(
                    _AIOHTTP_READ_CHUNK_BYTES
                ):
                    if chunk:
                        if not promoted_to_decode:
                            promoted_to_decode = True
                            decode.waiting_pd_reqs = max(0, decode.waiting_pd_reqs - 1)
                            decode.active_decode_reqs += 1
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp
        finally:
            decode_done.set()
            if promoted_to_decode:
                decode.active_decode_reqs = max(0, decode.active_decode_reqs - 1)
            else:
                decode.waiting_pd_reqs = max(0, decode.waiting_pd_reqs - 1)
            decode.inflight_tokens = max(0, decode.inflight_tokens - prompt_tokens)

    async def handle_inference(
        self, request: web.Request, endpoint: str
    ) -> web.StreamResponse:
        """Route ``/v1/chat/completions``, ``/v1/completions``, or ``/generate``."""
        self.telemetry.total_requests += 1
        try:
            payload = await request.json()
        except Exception as exc:
            return web.json_response(
                {"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST
            )
        if not isinstance(payload, dict):
            return web.json_response(
                {"error": "Request body must be a JSON object"},
                status=HTTPStatus.BAD_REQUEST,
            )

        is_stream = bool(payload.get("stream", False))
        base_headers = self._forward_headers(request)
        est_prompt_tokens = max(1, _estimate_prompt_tokens(payload))

        session_key = _extract_session_key(request.headers, payload)
        session = self._get_or_create_session(session_key)
        decode = self.decodes[session.decode_url]
        prefill = self._select_prefill()

        inputs, decision = self.evaluate_route(
            session=session,
            decode=decode,
            prefill=prefill,
            prompt_tokens=est_prompt_tokens,
        )

        if decision.run_local:
            direct_payload = {
                k: v
                for k, v in payload.items()
                if k not in ("bootstrap_host", "bootstrap_port", "bootstrap_room")
            }
            direct_headers = dict(base_headers)
            direct_headers[HYBRID_P0_INFLIGHT_HEADER] = str(inputs.p0_inflight_reqs)

            if is_stream:
                resp, offload_info = await self._try_direct_decode_stream(
                    request=request,
                    decode=decode,
                    endpoint=endpoint,
                    payload=direct_payload,
                    headers=direct_headers,
                    prompt_tokens=inputs.input_len,
                    delta_tokens=inputs.delta_tokens,
                )
            else:
                resp, offload_info = await self._try_direct_decode_non_stream(
                    decode=decode,
                    endpoint=endpoint,
                    payload=direct_payload,
                    headers=direct_headers,
                    prompt_tokens=inputs.input_len,
                    delta_tokens=inputs.delta_tokens,
                )

            if resp is not None:
                if resp.status == HTTPStatus.OK:
                    self.telemetry.d_local_ok += 1
                    if decision.reason == REASON_COLD_IDLE_SPILL:
                        self.telemetry.d_cold_spill_ok += 1
                    self.telemetry.local_reasons[decision.reason] = (
                        self.telemetry.local_reasons.get(decision.reason, 0) + 1
                    )
                    session.turns += 1
                    session.last_prompt_tokens = max(
                        session.last_prompt_tokens, est_prompt_tokens
                    )
                return resp

            # Decode rejected at intake with HTTP 409 offload -> transparently
            # fall back to P0 -> Raiden -> D_i!
            self.telemetry.d_guard_offload += 1
            offload_reason = (
                str(offload_info.get("reason", "offload"))
                if isinstance(offload_info, dict)
                else "offload"
            )
            self.telemetry.decode_offload_reasons[offload_reason] = (
                self.telemetry.decode_offload_reasons.get(offload_reason, 0) + 1
            )
        else:
            self.telemetry.p0_direct += 1
            self.telemetry.router_offload_reasons[decision.reason] = (
                self.telemetry.router_offload_reasons.get(decision.reason, 0) + 1
            )

        # Re-select least-loaded P0 right before PD dispatch.
        prefill = self._select_prefill()
        if is_stream:
            pd_resp = await self._forward_pd_stream(
                request=request,
                prefill=prefill,
                decode=decode,
                endpoint=endpoint,
                payload=payload,
                headers=base_headers,
                prompt_tokens=est_prompt_tokens,
            )
        else:
            pd_resp = await self._forward_pd_non_stream(
                prefill=prefill,
                decode=decode,
                endpoint=endpoint,
                payload=payload,
                headers=base_headers,
                prompt_tokens=est_prompt_tokens,
            )
        if pd_resp.status == HTTPStatus.OK:
            session.turns += 1
            session.last_prompt_tokens = max(
                session.last_prompt_tokens, est_prompt_tokens
            )
        return pd_resp

    async def handle_stats(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "telemetry": self.telemetry.snapshot(),
                "policy": asdict(self.config.policy),
                "active_sessions": len(self._sessions),
                "prefill_workers": [
                    {
                        "url": p.endpoint.url,
                        "bootstrap_port": p.endpoint.bootstrap_port,
                        "inflight_reqs": p.inflight_reqs,
                        "inflight_tokens": p.inflight_tokens,
                    }
                    for p in self.prefills
                ],
                "decode_workers": [
                    {
                        "url": d.url,
                        "active_decode_reqs": d.active_decode_reqs,
                        "waiting_pd_reqs": d.waiting_pd_reqs,
                        "inflight_local_prefills": d.inflight_local_prefills,
                        "inflight_local_prefill_tokens": d.inflight_local_prefill_tokens,
                        "inflight_tokens": d.inflight_tokens,
                        "assigned_sessions": d.assigned_sessions,
                    }
                    for d in self.decodes.values()
                ],
            }
        )

    async def handle_liveness(self, _request: web.Request) -> web.Response:
        return web.Response(status=HTTPStatus.OK, text="OK")

    async def _proxy_get_first(self, path: str) -> web.Response:
        assert self._client_session is not None
        target = self._decode_order[0]
        async with self._client_session.get(f"{target}{path}") as resp:
            body = await resp.read()
            return web.Response(
                status=resp.status,
                body=body,
                headers={
                    "Content-Type": resp.headers.get("Content-Type", "application/json")
                },
            )

    async def _proxy_all(self, method: str, path: str, query: str = "") -> web.Response:
        assert self._client_session is not None
        urls = [p.endpoint.url for p in self.prefills] + list(self._decode_order)
        suffix = f"{path}?{query}" if query else path

        async def _call(url: str) -> Tuple[str, int]:
            try:
                async with self._client_session.request(
                    method, f"{url}{suffix}"
                ) as resp:
                    await resp.read()
                    return url, resp.status
            except Exception:
                return url, HTTPStatus.SERVICE_UNAVAILABLE

        results = dict(await asyncio.gather(*(_call(u) for u in urls)))
        all_ok = all(code == HTTPStatus.OK for code in results.values())
        return web.json_response(
            {"ok": all_ok, "backends": results},
            status=HTTPStatus.OK if all_ok else HTTPStatus.SERVICE_UNAVAILABLE,
        )

    async def _handle_chat_completions(
        self, request: web.Request
    ) -> web.StreamResponse:
        return await self.handle_inference(request, "v1/chat/completions")

    async def _handle_completions(self, request: web.Request) -> web.StreamResponse:
        return await self.handle_inference(request, "v1/completions")

    async def _handle_generate(self, request: web.Request) -> web.StreamResponse:
        return await self.handle_inference(request, "generate")

    async def _handle_health(self, _request: web.Request) -> web.Response:
        return await self._proxy_all("GET", "/health")

    async def _handle_health_generate(self, _request: web.Request) -> web.Response:
        return await self._proxy_all("GET", "/health_generate")

    async def _handle_models(self, _request: web.Request) -> web.Response:
        return await self._proxy_get_first("/v1/models")

    async def _handle_model_info(self, _request: web.Request) -> web.Response:
        return await self._proxy_get_first("/model_info")

    async def _handle_server_info(self, _request: web.Request) -> web.Response:
        return await self._proxy_get_first("/server_info")

    async def _handle_flush_cache(self, request: web.Request) -> web.Response:
        return await self._proxy_all("POST", "/flush_cache", request.query_string)

    def build_app(self) -> web.Application:
        app = web.Application(client_max_size=128 * 1024 * 1024)

        async def _on_startup(_app: web.Application) -> None:
            await self.start()

        async def _on_cleanup(_app: web.Application) -> None:
            await self.close()

        app.on_startup.append(_on_startup)
        app.on_cleanup.append(_on_cleanup)

        app.router.add_post("/v1/chat/completions", self._handle_chat_completions)
        app.router.add_post("/v1/completions", self._handle_completions)
        app.router.add_post("/generate", self._handle_generate)
        app.router.add_get("/hybrid_stats", self.handle_stats)
        app.router.add_get("/liveness", self.handle_liveness)
        app.router.add_get("/health", self._handle_health)
        app.router.add_get("/health_generate", self._handle_health_generate)
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_get("/model_info", self._handle_model_info)
        app.router.add_get("/server_info", self._handle_server_info)
        app.router.add_post("/flush_cache", self._handle_flush_cache)
        return app


def parse_args(argv: Optional[Sequence[str]] = None) -> HybridRouterConfig:
    defaults = HybridPolicyConfig()
    ap = argparse.ArgumentParser(description="Adaptive Hybrid PD Router")
    ap.add_argument(
        "--prefill",
        nargs="+",
        action="append",
        required=True,
        metavar=("URL", "BOOTSTRAP_PORT"),
        help="Prefill endpoint URL and optional bootstrap port (default 8998).",
    )
    ap.add_argument(
        "--decode",
        action="append",
        required=True,
        metavar="URL",
        help="Decode endpoint URL (repeatable).",
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout-secs", type=float, default=600.0)
    ap.add_argument("--session-ttl-secs", type=float, default=3600.0)
    ap.add_argument("--max-sessions", type=int, default=65536)
    ap.add_argument("--t-local-max", type=int, default=defaults.t_local_max)
    ap.add_argument("--b-busy-guard", type=int, default=defaults.b_busy_guard)
    ap.add_argument("--t-busy-max", type=int, default=defaults.t_busy_max)
    ap.add_argument("--q-local-max", type=int, default=defaults.q_local_max)
    ap.add_argument("--p0-spill-inflight", type=int, default=defaults.p0_spill_inflight)
    ap.add_argument("--t-cold-max", type=int, default=defaults.t_cold_max)

    ns = ap.parse_args(argv)
    prefills: List[PrefillEndpoint] = []
    for item in ns.prefill:
        if len(item) == 1:
            prefills.append(PrefillEndpoint(url=item[0], bootstrap_port=8998))
        elif len(item) == 2:
            prefills.append(PrefillEndpoint(url=item[0], bootstrap_port=int(item[1])))
        else:
            ap.error(f"--prefill expects URL [BOOTSTRAP_PORT], got {item!r}")

    policy = HybridPolicyConfig(
        t_local_max=max(0, ns.t_local_max),
        b_busy_guard=max(0, ns.b_busy_guard),
        t_busy_max=max(0, ns.t_busy_max),
        q_local_max=max(0, ns.q_local_max),
        p0_spill_inflight=max(0, ns.p0_spill_inflight),
        t_cold_max=max(0, ns.t_cold_max),
    )
    return HybridRouterConfig(
        prefills=tuple(prefills),
        decodes=tuple(ns.decode),
        host=ns.host,
        port=ns.port,
        timeout_secs=ns.timeout_secs,
        session_ttl_secs=ns.session_ttl_secs,
        max_sessions=ns.max_sessions,
        policy=policy,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    cfg = parse_args(argv)
    router = AdaptiveHybridPDRouter(cfg)
    logger.info(
        "Starting Adaptive Hybrid PD Router on %s:%d (prefills=%s, decodes=%s, policy=%s)",
        cfg.host,
        cfg.port,
        [(p.url, p.bootstrap_port) for p in cfg.prefills],
        list(cfg.decodes),
        cfg.policy,
    )
    web.run_app(router.build_app(), host=cfg.host, port=cfg.port, access_log=None)


if __name__ == "__main__":
    main()
