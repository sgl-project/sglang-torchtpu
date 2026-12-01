"""The mini load balancer must return an upstream rejection with its own
status instead of wrapping it in a 200 event stream, and must close its
upstream session however a request ends."""

import asyncio
import contextlib
import json
import socket
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from sglang_router import mini_lb
from sglang_router.mini_lb import MiniLoadBalancer
from sglang_router.router_args import RouterArgs


async def _serve(handler):
    app = web.Application()
    app.router.add_post("/generate", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


async def _reject(request):
    return web.json_response(
        {"error": {"message": "The input is longer than the context length"}},
        status=400,
    )


async def _stream(request):
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    for i in range(3):
        await resp.write(json.dumps({"text": "x" * (i + 1)}).encode() + b"\n\n")
    await resp.write(b"data: [DONE]\n\n")
    await resp.write_eof()
    return resp


def _lb(prefill_url, decode_url):
    args = SimpleNamespace(
        host="127.0.0.1",
        port=0,
        policy="random",
        mini_lb_policy="random",
        pd_disaggregation=True,
        prefill_urls=[(prefill_url, 8998)],
        decode_urls=[decode_url],
        test_external_dp_routing=False,
        request_timeout_secs=10,
        disable_health_check=True,
        health_check_interval_secs=60,
    )
    return MiniLoadBalancer(args)


async def _run(prefill_handler, decode_handler, max_chunks=None):
    """Issue one streaming request through MiniLB and read up to
    `max_chunks` of its body; returns the response, the chunks read and the
    upstream sessions MiniLB opened."""
    sessions = []
    real_session = aiohttp.ClientSession

    def recording_session(*args, **kwargs):
        sessions.append(real_session(*args, **kwargs))
        return sessions[-1]

    prefill_runner, prefill_url = await _serve(prefill_handler)
    decode_runner, decode_url = await _serve(decode_handler)
    aiohttp.ClientSession = recording_session
    try:
        lb = _lb(prefill_url, decode_url)
        response = await lb.generate_stream(
            {"text": "hello", "stream": True}, prefill_url, decode_url
        )
        chunks = []
        if hasattr(response, "body_iterator"):
            async for chunk in response.body_iterator:
                chunks.append(chunk)
                if max_chunks is not None and len(chunks) >= max_chunks:
                    await response.body_iterator.aclose()
                    break
        # A completed stream lets the prefill finish in the background.
        await asyncio.gather(*list(mini_lb._background_tasks))
        return response, chunks, sessions
    finally:
        aiohttp.ClientSession = real_session
        await prefill_runner.cleanup()
        await decode_runner.cleanup()


def _assert_sessions_closed(sessions):
    assert len(sessions) == 1
    assert sessions[0].closed


@pytest.mark.unit
def test_rejected_request_keeps_upstream_status():
    response, chunks, sessions = asyncio.run(_run(_reject, _reject))
    assert response.status_code == 400
    assert b"longer than the context length" in response.body
    assert chunks == []
    _assert_sessions_closed(sessions)


@pytest.mark.unit
def test_prefill_rejection_is_reported_even_if_decode_streams():
    response, chunks, sessions = asyncio.run(_run(_reject, _stream))
    assert response.status_code == 400
    assert chunks == []
    _assert_sessions_closed(sessions)


@pytest.mark.unit
def test_accepted_request_streams_decode_output():
    response, chunks, sessions = asyncio.run(_run(_stream, _stream))
    assert response.status_code == 200
    body = b"".join(chunks)
    assert body.count(b'"text"') == 3
    assert body.endswith(b"data: [DONE]\n\n")
    _assert_sessions_closed(sessions)


@pytest.mark.unit
def test_abandoned_stream_closes_session():
    response, chunks, sessions = asyncio.run(_run(_stream, _stream, max_chunks=1))
    assert response.status_code == 200
    assert len(chunks) == 1
    _assert_sessions_closed(sessions)


async def _decode_dies_mid_stream(request):
    """Streams two chunks, then drops the connection without ending the
    chunked body, as a decode whose pod is preempted does."""
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    for i in range(2):
        await resp.write(json.dumps({"text": "x" * (i + 1)}).encode() + b"\n\n")
    await asyncio.sleep(0.05)
    request.transport.close()
    return resp


@pytest.mark.unit
def test_decode_dying_mid_stream_reports_an_error(caplog, monkeypatch):
    probed = []
    monkeypatch.setattr(
        MiniLoadBalancer, "request_health_probe", lambda self, url: probed.append(url)
    )
    with caplog.at_level("ERROR", logger="sglang_router.mini_lb"):
        response, chunks, sessions = asyncio.run(_run(_stream, _decode_dies_mid_stream))
    # Health routing re-checks the decode that broke, and only that one.
    assert len(probed) == 1
    assert response.status_code == 200  # already committed when it broke
    body = b"".join(chunks)
    assert body.count(b'"text"') == 2
    events = [e for e in body.split(b"\n\n") if e.startswith(b"data: {")]
    error = json.loads(events[-1][len(b"data: ") :])["error"]
    assert error["code"] == 502
    assert error["retryable"] is True
    assert "stream broke" in error["message"]
    assert body.endswith(b"data: [DONE]\n\n")
    records = [r for r in caplog.records if r.name == "sglang_router.mini_lb"]
    assert len(records) == 1 and records[0].exc_info is None  # one line
    assert probed[0] in records[0].getMessage()
    _assert_sessions_closed(sessions)


def _slow_prefill(finish_after_s, outcome):
    """A prefill that answers its first chunk at once but ends its own
    response only `finish_after_s` later (its KV transfer is still being
    wrapped up). Records whether it got to finish or saw a disconnect."""

    async def handler(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"text": "x"}\n\n')
        try:
            await asyncio.sleep(finish_after_s)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            outcome.append("finished")
        except (ConnectionResetError, asyncio.CancelledError):
            outcome.append("disconnected")
            raise
        return resp

    return handler


@pytest.mark.unit
def test_completed_stream_lets_the_prefill_finish():
    outcome = []
    response, chunks, sessions = asyncio.run(_run(_slow_prefill(0.3, outcome), _stream))
    assert response.status_code == 200
    assert b"".join(chunks).endswith(b"data: [DONE]\n\n")
    # The prefill was not cut off once the decode had answered.
    assert outcome == ["finished"]
    _assert_sessions_closed(sessions)


@pytest.mark.unit
def test_stuck_prefill_is_closed_after_the_drain_timeout(monkeypatch):
    monkeypatch.setattr(mini_lb, "PREFILL_DRAIN_TIMEOUT_SECS", 0.2)
    outcome = []
    response, chunks, sessions = asyncio.run(_run(_slow_prefill(2, outcome), _stream))
    assert response.status_code == 200
    assert b"".join(chunks).endswith(b"data: [DONE]\n\n")
    _assert_sessions_closed(sessions)


@contextlib.asynccontextmanager
async def _engine(handler=None, info_handler=None):
    async def healthy(request):
        payload = await request.json()
        if payload.get("stream"):
            return web.Response(
                body=b'data: {"text":"ok"}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )
        response = {"text": "ok"}
        if "routed_dp_rank" in payload:
            response["meta_info"] = {"dp_rank": payload["routed_dp_rank"]}
        return web.json_response(response)

    async def info(_request):
        return web.json_response({"internal_states": [{}]})

    async def loads(_request):
        return web.json_response(
            {
                "loads": [
                    {
                        "num_running_reqs": 0,
                        "num_waiting_reqs": 0,
                        "num_waiting_uncached_tokens": 0,
                    }
                ]
            }
        )

    app = web.Application()
    app.router.add_post("/generate", handler or healthy)
    app.router.add_get("/server_info", info_handler or info)
    app.router.add_get("/v1/loads", loads)
    async with TestServer(app) as server:
        yield str(server.make_url("")).rstrip("/")


def _affinity_lb(prefill, decode):
    return MiniLoadBalancer(
        RouterArgs(
            mini_lb_policy="session_affinity",
            pd_disaggregation=True,
            prefill_urls=[(prefill, 8998)],
            decode_urls=[decode],
            request_timeout_secs=1,
            # These tests check request sessions only; a failed request would
            # otherwise also open a health probe session.
            disable_health_check=True,
        )
    )


@pytest.mark.unit
@pytest.mark.parametrize("failing_role", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("stream", "external_dp"), [(False, False), (True, False), (False, True)]
)
def test_affinity_connect_timeout_bounds_engine_requests(
    monkeypatch, failing_role, stream, external_dp
):
    """A silent TCP connect must stop before the longer request deadline."""
    real_connect = aiohttp.TCPConnector._create_connection
    sessions = []
    real_session = aiohttp.ClientSession

    async def stalled_connect(connector, request, traces, timeout):
        if request.url.host == "never-connect.invalid":
            await asyncio.Event().wait()
        return await real_connect(connector, request, traces, timeout)

    def record_session(*args, **kwargs):
        session = real_session(*args, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(aiohttp.TCPConnector, "_create_connection", stalled_connect)
    monkeypatch.setattr(aiohttp, "ClientSession", record_session)
    assert mini_lb._CONNECT_TIMEOUT_SECS == 10
    monkeypatch.setattr(mini_lb, "_CONNECT_TIMEOUT_SECS", 0.02)

    async def run():
        async with _engine() as healthy:
            dead = "http://never-connect.invalid:30000"
            prefill, decode = (
                (dead, healthy) if failing_role == "prefill" else (healthy, dead)
            )
            balancer = _affinity_lb(prefill, decode)
            balancer.test_external_dp_routing = external_dp
            forward = balancer.generate_stream if stream else balancer.generate
            with pytest.raises(aiohttp.ClientConnectionError):
                await asyncio.wait_for(
                    forward(
                        {"text": "hi", "stream": stream}, prefill, decode, "generate"
                    ),
                    timeout=0.5,
                )
            assert sessions and all(session.closed for session in sessions)
            assert all(
                session.timeout.connect == session.timeout.sock_connect == 0.02
                for session in sessions
            )
            assert all(session.timeout.total == 1 for session in sessions)

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("failing_role", ["prefill", "decode"])
@pytest.mark.parametrize("stream", [False, True])
def test_affinity_refused_engine_returns_502(monkeypatch, failing_role, stream):
    """A refused connection is attributed to its engine and returned as 502."""

    async def run():
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            dead = f"http://127.0.0.1:{reserved.getsockname()[1]}"
            async with _engine() as healthy:
                prefill, decode = (
                    (dead, healthy) if failing_role == "prefill" else (healthy, dead)
                )
                balancer = _affinity_lb(prefill, decode)
                monkeypatch.setattr(mini_lb, "lb", balancer)
                response = await mini_lb._forward_to_backend(
                    {"text": "hi", "stream": stream}, "generate", "s-1"
                )
                assert response.status_code == 502
                assert json.loads(response.body)["error"]["message"].startswith(
                    f"upstream unreachable: {dead}:"
                )
                assert not balancer.affinity_policy.loads.is_reachable(dead)
                assert balancer.affinity_policy.loads.is_reachable(healthy)

    asyncio.run(run())


@pytest.mark.unit
def test_affinity_failed_dp_metadata_does_not_cache_partial_sizes(monkeypatch):
    """A failed metadata query must not leave a half-initialized DP cache."""

    async def run():
        available = False

        async def metadata(request):
            if not available:
                request.transport.close()
                return web.Response()
            return web.json_response({"internal_states": [{}]})

        async with _engine() as prefill, _engine(info_handler=metadata) as decode:
            balancer = _affinity_lb(prefill, decode)
            balancer.test_external_dp_routing = True
            monkeypatch.setattr(mini_lb, "lb", balancer)
            failed = await mini_lb._forward_to_backend({"text": "hi"}, "generate", None)
            assert failed.status_code == 502
            assert balancer.prefill_dp_size is balancer.decode_dp_size is None
            assert not balancer.affinity_policy.loads.is_reachable(decode)
            available = True
            async with aiohttp.ClientSession() as session:
                await balancer._load_poller._poll(session=session, url=decode)
            recovered = await mini_lb._forward_to_backend(
                {"text": "hi"}, "generate", None
            )
            assert recovered.status_code == 200
            assert balancer.prefill_dp_size == balancer.decode_dp_size == 1

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_affinity_disconnect_cancels_peer_without_retry(monkeypatch, stream):
    """An early disconnect must not leave its peer request waiting for headers."""

    async def run():
        peer_started = asyncio.Event()
        release = asyncio.Event()
        calls = []

        async def peer(request):
            calls.append("peer")
            peer_started.set()
            await release.wait()
            return web.json_response({"text": "late"})

        async def failing(request):
            calls.append("failing")
            await peer_started.wait()
            request.transport.close()
            return web.Response()

        async with _engine(peer) as prefill, _engine(failing) as decode:
            balancer = _affinity_lb(prefill, decode)
            monkeypatch.setattr(mini_lb, "lb", balancer)
            try:
                response = await asyncio.wait_for(
                    mini_lb._forward_to_backend({"stream": stream}, "generate", None),
                    timeout=0.5,
                )
                assert response.status_code == 502
                assert sorted(calls) == ["failing", "peer"]
                assert balancer.affinity_policy.loads.is_reachable(prefill)
                assert not balancer.affinity_policy.loads.is_reachable(decode)
                assert not [
                    task
                    for task in asyncio.all_tasks()
                    if task.get_coro().__qualname__
                    == "MiniLoadBalancer._engine_request"
                ]
            finally:
                release.set()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("failing_role", ["prefill", "decode"])
def test_affinity_truncated_body_returns_502(monkeypatch, failing_role):
    """Losing a JSON response body before client output is still a connection failure."""

    async def truncated(request):
        response = web.StreamResponse(
            headers={"Content-Type": "application/json", "Content-Length": "100"}
        )
        await response.prepare(request)
        await response.write(b'{"text":')
        request.transport.close()
        return response

    async def run():
        async with _engine() as healthy, _engine(truncated) as failing:
            prefill, decode = (
                (failing, healthy) if failing_role == "prefill" else (healthy, failing)
            )
            balancer = _affinity_lb(prefill, decode)
            monkeypatch.setattr(mini_lb, "lb", balancer)
            response = await mini_lb._forward_to_backend(
                {"text": "hi", "return_logprob": True}, "generate", None
            )
            assert response.status_code == 502
            assert not balancer.affinity_policy.loads.is_reachable(failing)
            assert balancer.affinity_policy.loads.is_reachable(healthy)

    asyncio.run(run())


@pytest.mark.unit
def test_affinity_request_deadline_does_not_mark_engine_unreachable():
    """A total request deadline does not establish a connection failure."""

    async def run():
        release = asyncio.Event()

        async def slow(_request):
            await release.wait()
            return web.json_response({"text": "late"})

        async with _engine() as prefill, _engine(slow) as decode:
            balancer = _affinity_lb(prefill, decode)
            balancer.timeout = 0.03
            try:
                with pytest.raises(asyncio.TimeoutError):
                    await balancer.generate({"text": "hi"}, prefill, decode, "generate")
                assert balancer.affinity_policy.loads.is_reachable(prefill)
                assert balancer.affinity_policy.loads.is_reachable(decode)
            finally:
                release.set()

    asyncio.run(run())


@pytest.mark.unit
def test_shared_session_reuses_keepalive_and_encodes_once_with_orjson(monkeypatch):
    """Lifespan-opened MiniLoadBalancer reuses one session across generate + stream
    and serializes shared prefill/decode request payloads once via orjson."""
    sessions_created = []
    real_session = aiohttp.ClientSession

    def record_session(*args, **kwargs):
        s = real_session(*args, **kwargs)
        sessions_created.append(s)
        return s

    monkeypatch.setattr(aiohttp, "ClientSession", record_session)

    async def run():
        received = []

        async def record_handler(request):
            data = await request.json()
            received.append((request.headers.get("Content-Type"), data))
            if data.get("stream"):
                return web.Response(
                    body=b'data: {"text":"ok"}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"text": "ok"})

        async with _engine(record_handler) as prefill, _engine(record_handler) as decode:
            balancer = _lb(prefill, decode)
            await balancer.open_http_session()
            try:
                assert len(sessions_created) == 1
                shared = sessions_created[0]
                assert not shared.closed

                resp1 = await balancer.generate(
                    {"text": "hi", "bootstrap_room": 1}, prefill, decode, "generate"
                )
                assert resp1.status_code == 200
                assert len(sessions_created) == 1
                assert not shared.closed

                resp2 = await balancer.generate_stream(
                    {"text": "hi2", "stream": True, "bootstrap_room": 2},
                    prefill,
                    decode,
                    "generate",
                )
                assert resp2.status_code == 200
                chunks = [c async for c in resp2.body_iterator]
                assert b"data: [DONE]\n\n" in b"".join(chunks)
                if mini_lb._background_tasks:
                    await asyncio.gather(*list(mini_lb._background_tasks))
                assert len(sessions_created) == 1
                assert not shared.closed
            finally:
                await balancer.close_http_session()
            assert sessions_created[0].closed
            assert len(received) == 4
            assert all(ct == "application/json" for ct, _ in received)

    asyncio.run(run())


@pytest.mark.unit
def test_orjson_route_parses_http_requests_and_caches_ipv6_host(monkeypatch):
    """_ORJSONRoute decodes HTTP bodies cleanly and _prefill_bootstrap_host wraps IPv6."""
    from fastapi.testclient import TestClient

    assert isinstance(mini_lb.app.router.route_class, type) and issubclass(
        mini_lb.app.router.route_class, mini_lb._ORJSONRoute
    )
    assert mini_lb._prefill_bootstrap_host("http://[2002:a05::1]:30001") == "[2002:a05::1]"
    assert mini_lb._prefill_bootstrap_host("http://127.0.0.1:30001") == "127.0.0.1"

    captured = []

    async def fake_generate(self, modified_request, prefill, decode, endpoint):
        captured.append((endpoint, prefill, decode, modified_request))
        return mini_lb.ORJSONResponse({"ok": True})

    fake_lb = _lb("http://[2002:a05::1]:30001", "http://[2002:a05::2]:30002")
    monkeypatch.setattr(mini_lb, "lb", fake_lb)
    monkeypatch.setattr(MiniLoadBalancer, "generate", fake_generate)

    with TestClient(mini_lb.app) as client:
        r1 = client.post("/v1/chat/completions", json={"messages": [], "stream": False})
        assert r1.status_code == 200
        assert captured[-1][0] == "v1/chat/completions"
        assert captured[-1][3]["bootstrap_host"] == "[2002:a05::1]"


@pytest.mark.unit
def test_msgspec_raw_passthrough_preserves_fields_and_skips_int_list_orjson_loads(monkeypatch):
    """HTTP routes forward 270k-style input_ids via msgspec.Raw without boxing ints in Python."""
    from fastapi.testclient import TestClient

    fake_lb = _lb("http://127.0.0.1:30001", "http://127.0.0.1:30002")
    monkeypatch.setattr(mini_lb, "lb", fake_lb)

    forwarded_bodies = []

    orig_orjson_loads = mini_lb.orjson.loads
    loaded_sizes = []

    async def fake_generate(self, modified_request, prefill, decode, endpoint):
        body_bytes = mini_lb._encode_json_body(modified_request)
        forwarded_bodies.append((endpoint, modified_request, orig_orjson_loads(body_bytes)))
        return mini_lb.ORJSONResponse({"ok": True})

    async def fake_stream(self, modified_request, prefill, decode, endpoint):
        body_bytes = mini_lb._encode_json_body(modified_request)
        forwarded_bodies.append((endpoint, modified_request, orig_orjson_loads(body_bytes)))
        return mini_lb.ORJSONResponse({"stream": True})

    monkeypatch.setattr(MiniLoadBalancer, "generate", fake_generate)
    monkeypatch.setattr(MiniLoadBalancer, "generate_stream", fake_stream)

    def spy_loads(data):
        loaded_sizes.append(len(data))
        return orig_orjson_loads(data)

    monkeypatch.setattr(mini_lb.orjson, "loads", spy_loads)

    big_ids = list(range(2048))
    with TestClient(mini_lb.app) as client:
        r1 = client.post(
            "/generate",
            json={
                "input_ids": big_ids,
                "sampling_params": {"max_new_tokens": 1},
                "stream": True,
                "extra_custom": {"k": "v"},
            },
        )
        assert r1.status_code == 200
        # orjson.loads must never touch the 2048-element input_ids array!
        assert all(sz < 64 for sz in loaded_sizes), loaded_sizes
        ep, meta, body_json = forwarded_bodies[-1]
        assert ep == "generate"
        assert body_json["input_ids"] == big_ids
        assert body_json["extra_custom"] == {"k": "v"}
        assert isinstance(body_json["bootstrap_room"], int)
        assert meta["bootstrap_host"] == "127.0.0.1"
        assert meta["bootstrap_port"] == 8998

        # Batched input_ids [[...], [...]] assigns per-item bootstrap lists.
        r2 = client.post("/generate", json={"input_ids": [[1, 2], [3, 4]], "stream": False})
        assert r2.status_code == 200
        _, _, b2 = forwarded_bodies[-1]
        assert len(b2["bootstrap_room"]) == 2

        # Invalid JSON returns HTTP 422 cleanly.
        r3 = client.post("/v1/completions", content=b"{bad", headers={"Content-Type": "application/json"})
        assert r3.status_code == 422


@pytest.mark.unit
def test_large_body_bypasses_keepalive_while_small_body_keeps_pool():
    """<64KB decode/short payloads reuse the 4s keepalive pool; >=64KB close so uvicorn balances."""

    async def run():
        seen = []

        async def handler(request):
            body = await request.read()
            conn = request.headers.get("Connection", "")
            seen.append((len(body), conn.lower()))
            if b'"stream":true' in body or b'"stream": true' in body:
                return web.Response(
                    body=b'data: {"text":"ok"}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"text": "ok"})

        async with _engine(handler) as prefill, _engine(handler) as decode:
            balancer = _lb(prefill, decode)
            await balancer.open_http_session()
            try:
                connector = balancer._shared_session.connector
                assert connector._keepalive_timeout == mini_lb._KEEPALIVE_TIMEOUT_SECS
                assert connector._keepalive_timeout == 4.0

                # 1) Small non-stream & stream (<64KB) -> keep-alive reused (no Connection: close).
                r_small = await balancer.generate(
                    {"text": "short", "bootstrap_room": 1}, prefill, decode, "generate"
                )
                assert r_small.status_code == 200
                if mini_lb._background_tasks:
                    await asyncio.gather(*list(mini_lb._background_tasks))
                assert sum(len(v) for v in connector._conns.values()) > 0

                r_small_s = await balancer.generate_stream(
                    {"text": "short", "stream": True, "bootstrap_room": 2},
                    prefill,
                    decode,
                    "generate",
                )
                assert r_small_s.status_code == 200
                _ = [c async for c in r_small_s.body_iterator]
                if mini_lb._background_tasks:
                    await asyncio.gather(*list(mini_lb._background_tasks))
                assert sum(len(v) for v in connector._conns.values()) > 0

                small_seen = seen[:]
                assert len(small_seen) == 4
                assert all(sz < mini_lb._KEEPALIVE_MAX_BODY_BYTES for sz, _ in small_seen)
                assert all(conn != "close" for _, conn in small_seen)

                # Clear idle pool so we verify >=64KB neither adds nor returns sockets.
                await balancer.close_http_session()
                await balancer.open_http_session()
                connector = balancer._shared_session.connector

                big_text = "x" * mini_lb._KEEPALIVE_MAX_BODY_BYTES
                r_big = await balancer.generate(
                    {"text": big_text, "bootstrap_room": 3}, prefill, decode, "generate"
                )
                assert r_big.status_code == 200
                if mini_lb._background_tasks:
                    await asyncio.gather(*list(mini_lb._background_tasks))
                assert sum(len(v) for v in connector._conns.values()) == 0

                r_big_s = await balancer.generate_stream(
                    {"text": big_text, "stream": True, "bootstrap_room": 4},
                    prefill,
                    decode,
                    "generate",
                )
                assert r_big_s.status_code == 200
                _ = [c async for c in r_big_s.body_iterator]
                if mini_lb._background_tasks:
                    await asyncio.gather(*list(mini_lb._background_tasks))
                assert sum(len(v) for v in connector._conns.values()) == 0

                big_seen = seen[4:]
                assert len(big_seen) == 4
                assert all(sz >= mini_lb._KEEPALIVE_MAX_BODY_BYTES for sz, _ in big_seen)
                assert all(conn == "close" for _, conn in big_seen)
            finally:
                await balancer.close_http_session()

    asyncio.run(run())
