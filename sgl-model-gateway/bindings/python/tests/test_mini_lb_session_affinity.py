"""MiniLB's session_affinity policy: sticky prefill with load-gated spillover,
sampled load-based decode and guardrail 429s."""

import asyncio
import json
import math
import random
import socket

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from sglang_router import mini_lb
from sglang_router.launch_router import parse_router_args
from sglang_router.mini_lb_policy import (
    DECODE_POOL,
    METRIC_DECODE_RESIDENT_KV,
    METRIC_KV_WEIGHTED,
    METRIC_TOTAL_REQS,
    POLICY_NO_AFFINITY,
    POLICY_OVERLOADED,
    POLICY_STICKY,
    PREFILL_POOL,
    EngineLoads,
    EngineOverloaded,
    LoadPoller,
    PoolConfig,
    SessionAffinityPolicy,
    SessionWorkingSetTracker,
    SpilloverGate,
    build_engine_loads_from_env,
    build_pools_from_env,
)
from sglang_router.router_args import RouterArgs

P1, P2 = "http://p1:30000", "http://p2:30000"
D1, D2 = "http://d1:30000", "http://d2:30000"


def _policy():
    return SessionAffinityPolicy(rng=random.Random(0))


def _set_load(policy, url, **metrics):
    base = {
        "num_waiting_reqs": 0,
        "num_running_reqs": 0,
        "num_waiting_uncached_tokens": 0,
    }
    base.update(metrics)
    policy.loads.update(url, base)


def _select(policy, routing_key, prefill_urls=(P1, P2), decode_urls=(D1, D2)):
    return policy.select(
        prefill_urls=list(prefill_urls),
        decode_urls=list(decode_urls),
        routing_key=routing_key,
    )


@pytest.mark.unit
def test_new_key_goes_to_less_loaded_prefill_and_then_sticks():
    policy = _policy()
    _set_load(policy, P1, num_waiting_reqs=4)
    _set_load(policy, P2, num_waiting_reqs=1)

    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_NO_AFFINITY)

    # Sticky while the pinned load stays within the gate, even when not least loaded.
    _set_load(policy, P1, num_waiting_reqs=4)
    _set_load(policy, P2, num_waiting_reqs=10)
    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_STICKY)


@pytest.mark.unit
def test_overloaded_pin_spills_and_repins():
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    _set_load(policy, P1, num_waiting_reqs=7)
    _set_load(policy, P2, num_waiting_reqs=2)

    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_OVERLOADED)
    assert prefill.rejection == "primary:load"

    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_STICKY)


@pytest.mark.unit
def test_gate_ignores_imbalance_below_min_load():
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    _set_load(policy, P1, num_waiting_reqs=5)

    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P1, POLICY_STICKY)


@pytest.mark.unit
def test_pinned_engine_over_guardrail_spills():
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    _set_load(policy, P1, num_waiting_uncached_tokens=2_000_001)

    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_OVERLOADED)
    assert prefill.rejection == "guardrail:num_waiting_uncached_tokens"


@pytest.mark.unit
def test_prefill_429_when_spill_target_is_also_over_guardrail():
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    _set_load(policy, P1, num_waiting_uncached_tokens=2_000_001)
    _set_load(policy, P2, num_waiting_uncached_tokens=3_000_000)

    with pytest.raises(EngineOverloaded) as raised:
        _select(policy, "s-1")
    assert str(raised.value) == (
        f"engine {P2} overloaded on num_waiting_uncached_tokens: load=3000000"
    )


@pytest.mark.unit
def test_decode_picks_fewer_running_and_rejects_over_guardrail():
    policy = _policy()
    _set_load(policy, D1, num_running_reqs=9)
    _set_load(policy, D2, num_running_reqs=3)
    _, decode = _select(policy, None)
    assert (decode.engine, decode.policy) == (D2, POLICY_NO_AFFINITY)

    _set_load(policy, D1, num_running_reqs=1, num_waiting_reqs=25)
    _set_load(policy, D2, num_running_reqs=5, num_waiting_reqs=30)
    with pytest.raises(
        EngineOverloaded, match="overloaded on num_waiting_reqs: load=25"
    ):
        _select(policy, "s-1")
    # A request rejected at decode leaves its key unpinned.
    _set_load(policy, D1)
    _set_load(policy, D2)
    _set_load(policy, P1, num_waiting_reqs=1)
    prefill, _ = _select(policy, "s-1")
    assert prefill.policy == POLICY_NO_AFFINITY


@pytest.mark.unit
def test_request_without_key_is_never_pinned():
    policy = _policy()
    for _ in range(5):
        prefill, _ = _select(policy, None)
        assert prefill.policy == POLICY_NO_AFFINITY


@pytest.mark.unit
@pytest.mark.parametrize("waiting_per_rank", [12, 13])
def test_load_poller_sums_dp_ranks_and_marks_dead_engines(waiting_per_rank, caplog):
    async def handler(request):
        assert request.query["include"] == "core,queues"
        rank = {"num_waiting_reqs": waiting_per_rank, "num_running_reqs": 5}
        return web.json_response({"loads": [rank, rank]})

    async def run():
        app = web.Application()
        app.router.add_get("/v1/loads", handler)
        with socket.socket() as reserved:
            reserved.bind(("127.0.0.1", 0))
            dead_url = f"http://127.0.0.1:{reserved.getsockname()[1]}"
            async with TestServer(app) as server:
                live_url = str(server.make_url("")).rstrip("/")
                loads = EngineLoads()
                poller = LoadPoller(
                    loads=loads,
                    metric_names=frozenset({"num_waiting_reqs", "num_running_reqs"}),
                    interval_secs=0.05,
                    timeout_secs=1,
                )
                async with aiohttp.ClientSession() as session:
                    await poller._poll(session=session, url=live_url)
                    for _ in range(2):
                        await poller._poll(session=session, url=dead_url)
                assert loads.get(live_url, "num_waiting_reqs") == 2 * waiting_per_rank
                assert loads.get(live_url, "num_running_reqs") == 10
                assert loads.is_reachable(live_url)
                assert not loads.is_reachable(dead_url)
                policy = SessionAffinityPolicy(loads=loads)
                if waiting_per_rank == 12:
                    prefill, decode = _select(
                        policy, "s-1", [dead_url, live_url], [dead_url, live_url]
                    )
                    assert prefill.engine == decode.engine == live_url
                else:
                    with pytest.raises(
                        EngineOverloaded, match="num_waiting_reqs: load=26"
                    ):
                        _select(policy, None, [live_url], [dead_url, live_url])

    asyncio.run(run())
    assert sum("is unreachable:" in record.message for record in caplog.records) == 1


def _lb(prefill_urls, decode_urls):
    args = RouterArgs(
        host="127.0.0.1",
        port=0,
        policy="random",
        mini_lb_policy="session_affinity",
        pd_disaggregation=True,
        prefill_urls=[(url, 8998) for url in prefill_urls],
        decode_urls=list(decode_urls),
        test_external_dp_routing=False,
        request_timeout_secs=10,
    )
    return mini_lb.MiniLoadBalancer(args)


@pytest.mark.unit
def test_overloaded_request_gets_429(monkeypatch):
    load_balancer = _lb([P1], [D1])
    load_balancer.affinity_policy.loads.update(
        D1, {"num_running_reqs": 0, "num_waiting_reqs": 25}
    )
    monkeypatch.setattr(mini_lb, "lb", load_balancer)

    response = asyncio.run(
        mini_lb._forward_to_backend({"text": "hello"}, "generate", "s-1")
    )
    assert response.status_code == 429
    assert json.loads(response.body) == {
        "error": {"message": f"engine {D1} overloaded on num_waiting_reqs: load=25"}
    }


@pytest.mark.unit
def test_routing_key_header_reaches_the_policy(monkeypatch):
    load_balancer = _lb([P1], [D1])
    monkeypatch.setattr(mini_lb, "lb", load_balancer)
    # Header propagation does not need background network polling.
    monkeypatch.setattr(load_balancer, "start_load_polling", lambda: None)
    seen_keys = []

    def select(*, prefill_urls, decode_urls, routing_key):
        seen_keys.append(routing_key)
        raise EngineOverloaded(engine=D1, metric="num_waiting_reqs", load=25)

    monkeypatch.setattr(load_balancer.affinity_policy, "select", select)

    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    with TestClient(mini_lb.app) as client:
        response = client.post(
            "/v1/chat/completions",
            json={"messages": []},
            headers={"x-routing-key": "s-42"},
        )
        response_corr = client.post(
            "/v1/chat/completions",
            json={"messages": []},
            headers={"X-Correlation-ID": "corr-7"},
        )
        response_both = client.post(
            "/v1/chat/completions",
            json={"messages": []},
            headers={"x-routing-key": "rk-1", "X-Correlation-ID": "corr-7"},
        )
    assert response.status_code == 429
    assert response_corr.status_code == 429
    assert response_both.status_code == 429
    assert seen_keys == ["s-42", "corr-7", "rk-1"]


@pytest.mark.unit
def test_cli_flag_selects_policy():
    args = parse_router_args(
        [
            "--mini-lb",
            "--mini-lb-policy",
            "session_affinity",
            "--pd-disaggregation",
            "--prefill",
            P1,
            "--decode",
            D1,
        ]
    )
    assert args.mini_lb_policy == "session_affinity"
    assert mini_lb.MiniLoadBalancer(args).affinity_policy is not None
    assert parse_router_args(["--mini-lb"]).mini_lb_policy == "random"
    random_args = parse_router_args(["--mini-lb", "--mini-lb-policy", "random"])
    assert random_args.mini_lb_policy == "random"


@pytest.mark.unit
def test_default_random_ignores_routing_key(monkeypatch):
    args = RouterArgs(
        pd_disaggregation=True,
        prefill_urls=[(P1, 8998), (P2, 8999)],
        decode_urls=[D1, D2],
    )
    load_balancer = mini_lb.MiniLoadBalancer(args)
    assert load_balancer.affinity_policy is None
    picks = iter((0, 0, 1, 1, 0, 0))
    monkeypatch.setattr(mini_lb.random, "randint", lambda _low, _high: next(picks))
    assert load_balancer.select_pair(routing_key="s-1") == (P1, 8998, D1)
    assert load_balancer.select_pair(routing_key="s-1") == (P2, 8999, D2)
    assert load_balancer.select_pair(routing_key="s-1") == (P1, 8998, D1)


@pytest.mark.unit
@pytest.mark.parametrize("sample_sizes", [None, (1, 1), (3, 5), (16, 12)])
def test_pool_sample_sizes_preserve_guardrails(sample_sizes):
    prefill_urls = [f"http://p{i}:30000" for i in range(10)]
    decode_urls = [f"http://d{i}:30000" for i in range(10)]
    pool_overrides = {}
    if sample_sizes is not None:
        pool_overrides = {
            "prefill_pool": PREFILL_POOL._replace(
                num_reference_engines=sample_sizes[0]
            ),
            "decode_pool": DECODE_POOL._replace(num_reference_engines=sample_sizes[1]),
        }
    policy = SessionAffinityPolicy(rng=random.Random(0), **pool_overrides)
    for i, url in enumerate(prefill_urls):
        _set_load(policy, url, num_waiting_reqs=i, num_running_reqs=20 - i)
    for i, url in enumerate(decode_urls):
        _set_load(policy, url, num_running_reqs=i, num_waiting_reqs=20 - i)
    # The lowest-load engines violate guardrails.
    _set_load(policy, prefill_urls[0], num_waiting_uncached_tokens=2_000_001)
    _set_load(policy, decode_urls[0], num_waiting_reqs=25)

    prefill, decode = _select(policy, None, prefill_urls, decode_urls)
    for decision, urls, sample_size in zip(
        (prefill, decode), (prefill_urls, decode_urls), sample_sizes or (8, 8)
    ):
        assert len(decision.sampled_references) == min(sample_size, len(urls))
        passing = {ref.url for ref in decision.sampled_references} - {urls[0]}
        assert decision.engine == min(passing, key=urls.index)


@pytest.mark.unit
@pytest.mark.parametrize("pool", ["prefill", "decode"])
@pytest.mark.parametrize("sample_size", [0, -1])
def test_nonpositive_sample_size_rejected(pool, sample_size):
    config = (PREFILL_POOL if pool == "prefill" else DECODE_POOL)._replace(
        num_reference_engines=sample_size
    )
    with pytest.raises(ValueError, match=f"{pool} sample size must be at least 1"):
        SessionAffinityPolicy(**{f"{pool}_pool": config})


@pytest.mark.unit
def test_unreachable_pin_is_replaced():
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    policy.loads.mark_unreachable(P1)
    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_NO_AFFINITY)
    prefill, _ = _select(policy, "s-1")
    assert (prefill.engine, prefill.policy) == (P2, POLICY_STICKY)


@pytest.mark.unit
def test_removed_pin_is_replaced():
    """Removing a pinned prefill must move the key to a registered engine."""
    policy = _policy()
    _select(policy, "s-1", prefill_urls=(P1,))
    prefill, _ = _select(policy, "s-1", prefill_urls=(P2,))
    assert (prefill.engine, prefill.policy) == (P2, POLICY_NO_AFFINITY)
    prefill, _ = _select(policy, "s-1", prefill_urls=(P1, P2))
    assert (prefill.engine, prefill.policy) == (P2, POLICY_STICKY)


@pytest.mark.unit
def test_affinity_pool_falls_back_when_all_engines_unreachable(caplog):
    """An entirely excluded pool falls back once per outage instead of crashing."""
    policy = _policy()
    policy.loads.mark_unreachable(P1)
    policy.loads.mark_unreachable(P2)
    for _ in range(2):
        prefill, _ = _select(policy, None)
        assert prefill.engine in (P1, P2)
    assert (
        sum("pool prefill fail-open" in record.message for record in caplog.records)
        == 1
    )
    _set_load(policy, P2)
    prefill, _ = _select(policy, None)
    assert prefill.engine == P2
    policy.loads.mark_unreachable(P2)
    _select(policy, None)
    assert (
        sum("pool prefill fail-open" in record.message for record in caplog.records)
        == 2
    )


@pytest.mark.unit
def test_poll_timeouts_exclude_engine_until_success(caplog):
    """Repeated silent polls must stop an idle-looking engine winning placement."""

    async def run():
        respond = False
        release = asyncio.Event()

        async def handler(_request):
            if not respond:
                await release.wait()
            return web.json_response({"loads": [{"num_running_reqs": 2}]})

        app = web.Application()
        app.router.add_get("/v1/loads", handler)
        async with TestServer(app) as server:
            url = str(server.make_url("")).rstrip("/")
            loads = EngineLoads()
            poller = LoadPoller(
                loads=loads,
                metric_names=frozenset({"num_running_reqs"}),
                interval_secs=0.01,
                timeout_secs=0.02,
            )
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=0.02)
            ) as session:
                try:
                    for _ in range(2):
                        await poller._poll(session=session, url=url)
                        assert loads.is_reachable(url)
                    for _ in range(2):
                        await poller._poll(session=session, url=url)
                        assert not loads.is_reachable(url)
                    respond = True
                    await poller._poll(session=session, url=url)
                    assert loads.is_reachable(url)
                    assert loads.get(url, "num_running_reqs") == 2
                    respond = False
                    for _ in range(2):
                        await poller._poll(session=session, url=url)
                        assert loads.is_reachable(url)
                finally:
                    release.set()

    caplog.set_level("INFO", logger="sglang_router.mini_lb_policy")
    asyncio.run(run())
    messages = [record.message for record in caplog.records]
    assert sum("is unreachable after" in message for message in messages) == 1
    assert sum("is reachable again" in message for message in messages) == 1


@pytest.mark.unit
@pytest.mark.parametrize("malformed", ["invalid_json", "missing_metric", "wrong_type"])
def test_malformed_loads_keep_snapshot_and_warn_once(caplog, malformed):
    """Bad load payloads retain valid counts without flooding the router log."""

    async def run():
        valid = False

        async def handler(_request):
            if valid:
                return web.json_response({"loads": [{"num_running_reqs": 7}]})
            if malformed == "invalid_json":
                return web.Response(text="{", content_type="application/json")
            if malformed == "missing_metric":
                return web.json_response({"loads": [{}]})
            return web.json_response({"loads": [{"num_running_reqs": "invalid"}]})

        app = web.Application()
        app.router.add_get("/v1/loads", handler)
        async with TestServer(app) as server:
            url = str(server.make_url("")).rstrip("/")
            loads = EngineLoads()
            loads.update(url, {"num_running_reqs": 5})
            poller = LoadPoller(
                loads=loads,
                metric_names=frozenset({"num_running_reqs"}),
                interval_secs=0.01,
                timeout_secs=1,
            )
            async with aiohttp.ClientSession() as session:
                for _ in range(2):
                    await poller._poll(session=session, url=url)
                assert loads.get(url, "num_running_reqs") == 5
                assert (
                    sum(
                        "malformed /v1/loads" in record.message
                        for record in caplog.records
                    )
                    == 1
                )
                valid = True
                await poller._poll(session=session, url=url)
                assert loads.get(url, "num_running_reqs") == 7
                valid = False
                await poller._poll(session=session, url=url)
                assert loads.get(url, "num_running_reqs") == 7
                assert (
                    sum(
                        "malformed /v1/loads" in record.message
                        for record in caplog.records
                    )
                    == 2
                )

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_empty_batch_bootstrap_arrays_stay_aligned(monkeypatch, stream):
    """An empty batch must not acquire a bootstrap room for a nonexistent item."""
    balancer = _lb([P1], [D1])
    monkeypatch.setattr(mini_lb, "lb", balancer)

    async def upstream(request, *_args, **_kwargs):
        return mini_lb.ORJSONResponse(
            {
                name: request[name]
                for name in ("bootstrap_host", "bootstrap_port", "bootstrap_room")
            }
        )

    monkeypatch.setattr(balancer, "generate_stream" if stream else "generate", upstream)
    response = asyncio.run(
        mini_lb._forward_to_backend({"text": [], "stream": stream}, "generate", "s-1")
    )
    assert json.loads(response.body) == {
        "bootstrap_host": [],
        "bootstrap_port": [],
        "bootstrap_room": [],
    }


@pytest.mark.unit
def test_decode_session_affinity_sticks_and_spills_on_total_reqs(monkeypatch):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SPILL_MIN_LOAD", "20")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER", "2.0")
    prefill_pool, decode_pool = build_pools_from_env()
    assert decode_pool.load_metric == METRIC_TOTAL_REQS
    assert decode_pool.spillover_gate is not None

    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        rng=random.Random(0),
    )
    assert {"num_running_reqs", "num_waiting_reqs"}.issubset(policy.metric_names)

    # First turn picks the less loaded decode (running + waiting).
    _set_load(policy, D1, num_running_reqs=12, num_waiting_reqs=6)
    _set_load(policy, D2, num_running_reqs=4, num_waiting_reqs=0)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D2, POLICY_NO_AFFINITY)

    # Subsequent turn sticks to D2 while below spill gate even when D1 is lighter.
    _set_load(policy, D1, num_running_reqs=2, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=12, num_waiting_reqs=6)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D2, POLICY_STICKY)

    # Spills to D1 once D2 hits min_load (20) and > 2x D1 (total 22 > 2 * 4).
    _set_load(policy, D1, num_running_reqs=4, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=12, num_waiting_reqs=10)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D1, POLICY_OVERLOADED)
    assert decode.rejection == "primary:load"


@pytest.mark.unit
def test_disable_guardrails_allows_single_prefill_cold_burst(monkeypatch):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")
    prefill_pool, decode_pool = build_pools_from_env()
    assert prefill_pool.guardrails == ()
    assert decode_pool.guardrails == ()

    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        rng=random.Random(0),
    )
    _set_load(policy, P1, num_waiting_uncached_tokens=5_000_000)
    _set_load(policy, D1, num_running_reqs=12, num_waiting_reqs=40)
    prefill, decode = _select(
        policy, "sess-cold", prefill_urls=(P1,), decode_urls=(D1,)
    )
    assert prefill.engine == P1
    assert decode.engine == D1


@pytest.mark.unit
@pytest.mark.parametrize("stream", [False, True])
def test_correlation_id_routes_and_forwards_to_prefill_and_decode(monkeypatch, stream):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")

    seen_headers = {"prefill": [], "decode": []}

    async def make_handler(role):
        async def handler(request):
            seen_headers[role].append(request.headers.get("X-Correlation-ID"))
            if stream:
                resp = web.StreamResponse(
                    status=200, headers={"Content-Type": "text/event-stream"}
                )
                await resp.prepare(request)
                await resp.write(b'data: {"ok": true}\n\ndata: [DONE]\n\n')
                await resp.write_eof()
                return resp
            return web.json_response({"ok": True})

        return handler

    async def run():
        p_app = web.Application()
        p_app.router.add_post("/v1/chat/completions", await make_handler("prefill"))
        d1_app = web.Application()
        d1_app.router.add_post("/v1/chat/completions", await make_handler("decode"))
        d2_app = web.Application()
        d2_app.router.add_post("/v1/chat/completions", await make_handler("decode"))

        async with (
            TestServer(p_app) as p_srv,
            TestServer(d1_app) as d1_srv,
            TestServer(d2_app) as d2_srv,
        ):
            p_url = str(p_srv.make_url("")).rstrip("/")
            d1_url = str(d1_srv.make_url("")).rstrip("/")
            d2_url = str(d2_srv.make_url("")).rstrip("/")
            load_balancer = _lb([p_url], [d1_url, d2_url])
            load_balancer.affinity_policy.loads.update(
                d1_url, {"num_running_reqs": 10, "num_waiting_reqs": 0}
            )
            load_balancer.affinity_policy.loads.update(
                d2_url, {"num_running_reqs": 1, "num_waiting_reqs": 0}
            )
            monkeypatch.setattr(mini_lb, "lb", load_balancer)
            monkeypatch.setattr(load_balancer, "start_load_polling", lambda: None)
            monkeypatch.setattr(load_balancer, "start_health_polling", lambda: None)

            # Call _forward_to_backend directly via FastAPI endpoint helper to stay in loop.
            resp1 = await mini_lb.handle_chat_completion_request(
                {"messages": [], "stream": stream},
                x_routing_key=None,
                x_correlation_id="corr-sess-99",
            )
            if stream:
                chunks = [chunk async for chunk in resp1.body_iterator]
                assert b"[DONE]" in b"".join(chunks)
            else:
                assert resp1.status_code == 200

            # Flip loads: d2 is now busier (below spill gate) and corr-sess-99 must stick to d2.
            load_balancer.affinity_policy.loads.update(
                d1_url, {"num_running_reqs": 0, "num_waiting_reqs": 0}
            )
            load_balancer.affinity_policy.loads.update(
                d2_url, {"num_running_reqs": 8, "num_waiting_reqs": 0}
            )
            _, _, picked_d = load_balancer.select_pair(routing_key="corr-sess-99")
            assert picked_d == d2_url

    asyncio.run(run())
    assert seen_headers["prefill"] == ["corr-sess-99"]
    assert seen_headers["decode"] == ["corr-sess-99"]


@pytest.mark.unit
def test_burst_dispatches_balance_across_engines_between_polls(monkeypatch):
    """Simultaneous cold-session bursts before /v1/loads refreshes must split 50/50."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")
    prefill_pool, decode_pool = build_pools_from_env()
    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        rng=random.Random(42),
    )
    _set_load(policy, D1, num_running_reqs=0, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=0, num_waiting_reqs=0)

    counts = {D1: 0, D2: 0}
    for i in range(128):
        _, decode = _select(
            policy, f"burst-sess-{i}", prefill_urls=(P1,), decode_urls=(D1, D2)
        )
        counts[decode.engine] += 1
    assert counts == {D1: 64, D2: 64}
    assert policy.loads.get_effective(D1, METRIC_TOTAL_REQS) == 64
    assert policy.loads.get_effective(D2, METRIC_TOTAL_REQS) == 64

    # A fresh poll snapshot replaces the pending counts.
    _set_load(policy, D1, num_running_reqs=12, num_waiting_reqs=52)
    _set_load(policy, D2, num_running_reqs=12, num_waiting_reqs=52)
    assert policy.loads.get_effective(D1, METRIC_TOTAL_REQS) == 64
    assert policy.loads.get_effective(D2, METRIC_TOTAL_REQS) == 64


@pytest.mark.unit
def test_rejected_selection_does_not_increment_pending():
    policy = _policy()
    _set_load(policy, P1, num_waiting_reqs=0)
    _set_load(policy, D1, num_running_reqs=1, num_waiting_reqs=25)
    with pytest.raises(EngineOverloaded):
        _select(policy, "s-reject", prefill_urls=(P1,), decode_urls=(D1,))
    assert policy.loads.get_effective(P1, "num_waiting_reqs") == 0
    assert policy.loads.get_effective(D1, "num_running_reqs") == 1


@pytest.mark.unit
def test_decode_keep_pin_on_spill_preserves_home_decode_for_dram_offload(monkeypatch):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SPILL_MIN_LOAD", "20")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER", "2.0")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL", "1")
    prefill_pool, decode_pool = build_pools_from_env()
    assert decode_pool.keep_pin_on_spill is True

    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        rng=random.Random(0),
    )
    # Initial turn pins sess-1 to D2.
    _set_load(policy, D1, num_running_reqs=12, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=2, num_waiting_reqs=0)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D2, POLICY_NO_AFFINITY)

    # Transient overload spills this one turn to D1, without overwriting D2 pin.
    _set_load(policy, D1, num_running_reqs=4, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=12, num_waiting_reqs=12)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D1, POLICY_OVERLOADED)

    # Once D2 cools down, the next turn returns to home D2 instead of staying on D1.
    _set_load(policy, D1, num_running_reqs=4, num_waiting_reqs=0)
    _set_load(policy, D2, num_running_reqs=10, num_waiting_reqs=0)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D2, POLICY_STICKY)

    # Unreachable home decode still re-pins to the healthy peer.
    policy.loads.mark_unreachable(D2)
    _, decode = _select(policy, "sess-1", prefill_urls=(P1,), decode_urls=(D1, D2))
    assert (decode.engine, decode.policy) == (D1, POLICY_NO_AFFINITY)


class _ManualClock:
    def __init__(self, start: float = 1000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += float(delta)
        return self.now


@pytest.mark.unit
@pytest.mark.parametrize("metric", [None, METRIC_TOTAL_REQS, METRIC_KV_WEIGHTED])
def test_default_and_legacy_metrics_unchanged_by_resident_kv(monkeypatch, metric):
    """Non-resident metrics must keep byte-for-byte legacy scoring and dispatch."""
    monkeypatch.delenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", raising=False)
    monkeypatch.delenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", raising=False)
    monkeypatch.delenv("SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL", raising=False)
    monkeypatch.delenv("SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS", raising=False)
    if metric is not None:
        monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
        monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", metric)

    prefill_pool, decode_pool = build_pools_from_env()
    if metric is None:
        assert prefill_pool == PREFILL_POOL
        assert decode_pool == DECODE_POOL
    else:
        assert decode_pool.load_metric == metric
        assert decode_pool.spillover_gate == SpilloverGate(
            multiplier=2.5, min_load=24.0, min_delta=0.0
        )
        assert decode_pool.rehome_cooldown_secs == 0.0

    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        loads=build_engine_loads_from_env(),
        rng=random.Random(0),
    )
    assert not policy.decode_uses_resident_kv

    _set_load(
        policy,
        D1,
        num_running_reqs=2,
        num_waiting_reqs=0,
        num_unreceived_reqs=0,
        num_active_tokens=100_000,
        num_total_tokens=100_000,
        num_unreceived_uncached_tokens=0,
    )
    _set_load(
        policy,
        D2,
        num_running_reqs=2,
        num_waiting_reqs=0,
        num_unreceived_reqs=0,
        num_active_tokens=100_000,
        num_total_tokens=100_000,
        num_unreceived_uncached_tokens=0,
    )
    # Passing est_tokens / req_count to a non-resident policy must not alter
    # pending tokens or working-set state.
    _, decode = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="legacy-sess",
        est_tokens=250_000.0,
        req_count=3.0,
    )
    assert policy.loads.get_engine_working_set(decode.engine) == 0.0
    if metric == METRIC_KV_WEIGHTED:
        # Pending tokens stayed 0.0 (only req_count=1.0 added by legacy path).
        expected = 100_000.0 + 16384.0 * 3.0
        assert policy.loads.get_effective(decode.engine, METRIC_KV_WEIGHTED) == expected


@pytest.mark.unit
def test_decode_resident_kv_env_defaults_and_validation(monkeypatch):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_DECODE_RESIDENT_KV)
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_WS_WEIGHT", "0.5")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_WS_HALF_LIFE_SECS", "180")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS", "180")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL", "0")

    _, decode_pool = build_pools_from_env()
    assert decode_pool.load_metric == METRIC_DECODE_RESIDENT_KV
    assert decode_pool.spillover_gate == SpilloverGate(
        multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
    )
    assert decode_pool.keep_pin_on_spill is False
    assert decode_pool.rehome_cooldown_secs == 180.0

    policy = SessionAffinityPolicy(
        decode_pool=decode_pool, loads=build_engine_loads_from_env()
    )
    assert policy.decode_uses_resident_kv
    assert {"num_used_tokens", "num_running_reqs"}.issubset(policy.metric_names)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_env",
    [
        {
            "SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL": "1",
            "SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS": "60",
        },
        {"SGLANG_MINI_LB_DECODE_REHOME_COOLDOWN_SECS": "-1"},
        {"SGLANG_MINI_LB_DECODE_WS_WEIGHT": "-0.5"},
        {"SGLANG_MINI_LB_DECODE_WS_HALF_LIFE_SECS": "nan"},
    ],
)
def test_decode_resident_kv_rejects_invalid_env_knobs(monkeypatch, bad_env):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_DECODE_RESIDENT_KV)
    for k, v in bad_env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError):
        build_pools_from_env()
        build_engine_loads_from_env()


@pytest.mark.unit
def test_decode_resident_kv_ignores_p0_queue_http_leases():
    """HTTP leases waiting in Prefill must not create a common-mode pedestal."""
    clock = _ManualClock(1000.0)
    decode_pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=8,
        guardrails=(),
        spillover_gate=SpilloverGate(
            multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
        ),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=180.0,
    )
    loads = EngineLoads(
        req_token_weight=32768.0,
        ws_weight=0.5,
        ws_half_life_secs=180.0,
        clock=clock,
    )
    policy = SessionAffinityPolicy(
        prefill_pool=PREFILL_POOL._replace(guardrails=()),
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(0),
    )

    # Pin heavy session on D1 initially.
    loads.update(D1, {"num_used_tokens": 0.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 500_000.0, "num_running_reqs": 1.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="sess-heavy",
        est_tokens=200_000.0,
    )
    assert (dec.engine, dec.policy) == (D1, POLICY_NO_AFFINITY)

    # Add huge common-mode P0-queued HTTP leases (+6M tokens on BOTH engines).
    # Under kv_weighted_load, this compresses 3.7M vs 2.0M into 9.7M vs 8.0M
    # (1.21x < 1.25x). Under decode_resident_kv, leases are ignored so D1's
    # 3.7M vs D2's 2.0M cleanly exceeds 1.25x and re-homes to D2.
    loads.acquire_inflight(D1, req_count=40.0, est_tokens=6_000_000.0)
    loads.acquire_inflight(D2, req_count=40.0, est_tokens=6_000_000.0)
    loads.update(D1, {"num_used_tokens": 3_700_000.0, "num_running_reqs": 8.0})
    loads.update(D2, {"num_used_tokens": 2_000_000.0, "num_running_reqs": 6.0})

    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="sess-heavy",
        est_tokens=220_000.0,
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_OVERLOADED)
    assert dec.rejection == "primary:load"
    # Session is now re-pinned to D2 and stays sticky on next turn.
    loads.update(D1, {"num_used_tokens": 2_500_000.0, "num_running_reqs": 6.0})
    loads.update(D2, {"num_used_tokens": 2_500_000.0, "num_running_reqs": 6.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="sess-heavy",
        est_tokens=230_000.0,
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_STICKY)


@pytest.mark.unit
def test_decode_resident_kv_warmup_burst_balances_by_token_footprint():
    """Cold warmup bursts must spread ~50/50 by token footprint across 0-load polls."""
    clock = _ManualClock(1000.0)
    decode_pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=8,
        guardrails=(),
        spillover_gate=SpilloverGate(
            multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
        ),
        keep_pin_on_spill=False,
    )
    loads = EngineLoads(
        req_token_weight=0.0,
        ws_weight=0.5,
        ws_half_life_secs=180.0,
        clock=clock,
    )
    policy = SessionAffinityPolicy(
        prefill_pool=PREFILL_POOL._replace(guardrails=()),
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(7),
    )

    rng = random.Random(123)
    totals = {D1: 0.0, D2: 0.0}
    for i in range(60):
        # Poll returns 0 every 4 requests while P0 is still prefilling warmup.
        if i % 4 == 0:
            loads.update(D1, {"num_used_tokens": 0.0, "num_running_reqs": 0.0})
            loads.update(D2, {"num_used_tokens": 0.0, "num_running_reqs": 0.0})
        tok = float(rng.choice([40_000, 80_000, 150_000, 280_000]))
        _, dec = policy.select(
            prefill_urls=[P1],
            decode_urls=[D1, D2],
            routing_key=f"warmup-{i}",
            est_tokens=tok,
        )
        totals[dec.engine] += tok
        clock.advance(0.1)

    total_sum = totals[D1] + totals[D2]
    share_d1 = totals[D1] / total_sum
    assert 0.45 <= share_d1 <= 0.55
    assert abs(totals[D1] - totals[D2]) <= 300_000.0


@pytest.mark.unit
def test_working_set_tracker_inplace_decay_zero_est_and_exact_o1_parity():
    """O(1) tracker must match exact brute-force exponential decay and handle edge cases."""
    tracker = SessionWorkingSetTracker(
        half_life_secs=180.0, credit_half_life_secs=15.0, max_keys=20
    )

    # In-place multi-turn growth does not double-count shared prefix.
    tracker.record_session("k1", D1, 80_000.0, 100.0)
    tracker.record_session("k1", D1, 150_000.0, 100.0)
    tracker.record_session("k1", D1, 250_000.0, 100.0)
    assert tracker.get_engine_working_set(D1, 100.0) == pytest.approx(250_000.0)

    # Context compaction reduces footprint cleanly.
    tracker.record_session("k1", D1, 120_000.0, 100.0)
    assert tracker.get_engine_working_set(D1, 100.0) == pytest.approx(120_000.0)

    # Continuation turn with est_tokens == 0 preserves prior un-decayed footprint.
    tracker.record_session("k1", D1, 0.0, 160.0)
    assert tracker.get_engine_working_set(D1, 160.0) == pytest.approx(120_000.0)

    # Exact half-life decay after +180s.
    assert tracker.get_engine_working_set(D1, 340.0) == pytest.approx(
        60_000.0, rel=1e-12
    )

    # Stale head pruning (> 10 * half_life) snaps empty engine back to exact 0.0.
    tracker.record_session("k2", D2, 50_000.0, 160.0 + 11.0 * 180.0)
    assert tracker.get_engine_working_set(D1, 160.0 + 11.0 * 180.0) == 0.0

    # Random stress parity check against brute-force exponential decay with LRU eviction.
    o1 = SessionWorkingSetTracker(half_life_secs=120.0, max_keys=15)
    exact = {}  # key -> (engine, tok, ts)
    lru_order = []
    rng = random.Random(99)
    now = 0.0
    decay_rate = math.log(2.0) / 120.0
    for step in range(400):
        now += rng.uniform(0.1, 8.0)
        key = f"s-{rng.randint(0, 29)}"
        eng = rng.choice([D1, D2, "http://d3:30000"])
        tok = float(rng.randint(10_000, 300_000))
        o1.record_session(key, eng, tok, now)
        exact[key] = (eng, tok, now)
        if key in lru_order:
            lru_order.remove(key)
        lru_order.append(key)
        if len(lru_order) > 15:
            evicted = lru_order.pop(0)
            exact.pop(evicted, None)
        # Mirror stale head pruning > 10 * half_life (up to 2).
        for _ in range(2):
            if lru_order and (now - exact[lru_order[0]][2]) > 10.0 * 120.0:
                evicted = lru_order.pop(0)
                exact.pop(evicted, None)
        for u in (D1, D2, "http://d3:30000"):
            got = o1.get_engine_working_set(u, now)
            want = sum(
                t * math.exp(-decay_rate * (now - ts))
                for eu, t, ts in exact.values()
                if eu == u
            )
            assert got == pytest.approx(want, rel=1e-11, abs=1e-6)


@pytest.mark.unit
def test_rehome_transfers_ws_adds_credit_delta_pending_and_enforces_cooldown():
    """Re-homing transfers WS, dampens bursts via credit, and blocks ping-pong."""
    clock = _ManualClock(2000.0)
    decode_pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=8,
        guardrails=(),
        spillover_gate=SpilloverGate(
            multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
        ),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=180.0,
    )
    loads = EngineLoads(
        req_token_weight=0.0,
        ws_weight=0.5,
        ws_half_life_secs=180.0,
        rehome_credit_half_life_secs=15.0,
        clock=clock,
    )
    policy = SessionAffinityPolicy(
        prefill_pool=PREFILL_POOL._replace(guardrails=()),
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(0),
    )

    # Pin s0 and s1 on D1.
    loads.update(D1, {"num_used_tokens": 0.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 2_000_000.0, "num_running_reqs": 0.0})
    for key in ("s0", "s1"):
        _, dec = policy.select(
            prefill_urls=[P1],
            decode_urls=[D1, D2],
            routing_key=key,
            est_tokens=200_000.0,
        )
        assert dec.engine == D1
    assert loads.get_engine_working_set(D1) == pytest.approx(400_000.0)
    assert loads.get_engine_working_set(D2) == 0.0

    # Verify delta-pending on sticky turn (200k -> 240k adds only +40k pending).
    loads.update(D1, {"num_used_tokens": 1_000_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 1_000_000.0, "num_running_reqs": 0.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="s0",
        est_tokens=240_000.0,
    )
    assert (dec.engine, dec.policy) == (D1, POLICY_STICKY)
    # Effective = used(1M) + 0.5*ws(440k) + delta_pending(40k) = 1.26M.
    assert loads.get_effective(D1, METRIC_DECODE_RESIDENT_KV) == pytest.approx(
        1_260_000.0
    )

    # Now overload D1 so s0 re-homes D1 -> D2.
    loads.update(D1, {"num_used_tokens": 3_000_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 1_800_000.0, "num_running_reqs": 0.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="s0",
        est_tokens=250_000.0,
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_OVERLOADED)
    # Footprint immediately moved D1 -> D2 (s1=200k remains on D1, s0=250k on D2).
    assert loads.get_engine_working_set(D1) == pytest.approx(200_000.0)
    assert loads.get_engine_working_set(D2) == pytest.approx(250_000.0)
    # Even after a poll clears pending, D2 still holds the 250k re-home credit
    # to prevent immediate thundering-herd re-homing of s1.
    loads.update(D1, {"num_used_tokens": 3_000_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 1_800_000.0, "num_running_reqs": 0.0})
    # D2 effective = 1.8M + 0.5*250k + 250k credit = 2.175M; D1 = 3.1M (1.42x).
    assert loads.get_effective(D2, METRIC_DECODE_RESIDENT_KV) == pytest.approx(
        2_175_000.0
    )

    # Flip loads immediately: D2 looks 3x heavier than D1, but s0 is in cooldown
    # (10s < 180s) so it must stay sticky on D2 instead of ping-ponging back!
    clock.advance(10.0)
    loads.update(D1, {"num_used_tokens": 1_000_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 3_500_000.0, "num_running_reqs": 0.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="s0",
        est_tokens=260_000.0,
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_STICKY)

    # After cooldown expires (+180s), s0 may spill back to D1 if D2 is overloaded.
    clock.advance(180.0)
    loads.update(D1, {"num_used_tokens": 1_000_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 3_500_000.0, "num_running_reqs": 0.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key="s0",
        est_tokens=270_000.0,
    )
    assert (dec.engine, dec.policy) == (D1, POLICY_OVERLOADED)


@pytest.mark.unit
@pytest.mark.parametrize("failure_mode", ["guardrail", "unreachable"])
def test_cooldown_never_blocks_guardrail_or_unreachable_failover(failure_mode):
    """Hard guardrails and unreachable failover must bypass re-home cooldown."""
    clock = _ManualClock(5000.0)
    decode_pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=8,
        guardrails=(("num_waiting_reqs", 10.0),),
        spillover_gate=SpilloverGate(
            multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
        ),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=180.0,
    )
    loads = EngineLoads(
        req_token_weight=0.0, ws_weight=0.5, ws_half_life_secs=180.0, clock=clock
    )
    policy = SessionAffinityPolicy(
        prefill_pool=PREFILL_POOL._replace(guardrails=()),
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(0),
    )

    # Pin s0 on D1 then re-home D1 -> D2 (entering 180s cooldown).
    loads.update(
        D1, {"num_used_tokens": 0.0, "num_running_reqs": 0.0, "num_waiting_reqs": 0.0}
    )
    loads.update(
        D2,
        {
            "num_used_tokens": 2_000_000.0,
            "num_running_reqs": 0.0,
            "num_waiting_reqs": 0.0,
        },
    )
    policy.select(
        prefill_urls=[P1], decode_urls=[D1, D2], routing_key="s0", est_tokens=200_000.0
    )
    loads.update(
        D1,
        {
            "num_used_tokens": 3_000_000.0,
            "num_running_reqs": 0.0,
            "num_waiting_reqs": 0.0,
        },
    )
    loads.update(
        D2,
        {
            "num_used_tokens": 1_000_000.0,
            "num_running_reqs": 0.0,
            "num_waiting_reqs": 0.0,
        },
    )
    _, dec = policy.select(
        prefill_urls=[P1], decode_urls=[D1, D2], routing_key="s0", est_tokens=200_000.0
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_OVERLOADED)

    clock.advance(5.0)
    if failure_mode == "guardrail":
        loads.update(
            D1,
            {
                "num_used_tokens": 1_000_000.0,
                "num_running_reqs": 0.0,
                "num_waiting_reqs": 0.0,
            },
        )
        loads.update(
            D2,
            {
                "num_used_tokens": 1_000_000.0,
                "num_running_reqs": 0.0,
                "num_waiting_reqs": 11.0,
            },
        )
        _, dec = policy.select(
            prefill_urls=[P1],
            decode_urls=[D1, D2],
            routing_key="s0",
            est_tokens=210_000.0,
        )
        assert (dec.engine, dec.policy) == (D1, POLICY_OVERLOADED)
        assert dec.rejection == "guardrail:num_waiting_reqs"
    else:
        loads.mark_unreachable(D2)
        _, dec = policy.select(
            prefill_urls=[P1],
            decode_urls=[D1, D2],
            routing_key="s0",
            est_tokens=210_000.0,
        )
        assert (dec.engine, dec.policy) == (D1, POLICY_NO_AFFINITY)

    # Footprint cleanly transferred off D2 to D1 in both failure modes.
    assert loads.get_engine_working_set(D2) == 0.0
    assert loads.get_engine_working_set(D1) == pytest.approx(210_000.0)


@pytest.mark.unit
def test_rejected_429_does_not_mutate_working_set_or_credit():
    """A 429 from either pool must leave WS, credits, pins, and cooldowns intact."""
    clock = _ManualClock(3000.0)
    decode_pool = PoolConfig(
        name="decode",
        load_metric=METRIC_DECODE_RESIDENT_KV,
        num_reference_engines=8,
        guardrails=(("num_waiting_reqs", 5.0),),
        spillover_gate=SpilloverGate(
            multiplier=1.25, min_load=1_000_000.0, min_delta=500_000.0
        ),
        keep_pin_on_spill=False,
        rehome_cooldown_secs=180.0,
    )
    loads = EngineLoads(req_token_weight=0.0, ws_weight=0.5, clock=clock)
    policy = SessionAffinityPolicy(decode_pool=decode_pool, loads=loads)
    loads.update(
        D1,
        {"num_used_tokens": 0.0, "num_running_reqs": 0.0, "num_waiting_reqs": 10.0},
    )
    with pytest.raises(EngineOverloaded):
        policy.select(
            prefill_urls=[P1],
            decode_urls=[D1],
            routing_key="s-429",
            est_tokens=300_000.0,
        )
    assert loads.get_engine_working_set(D1) == 0.0
    assert loads.get_effective(D1, METRIC_DECODE_RESIDENT_KV) == 0.0


@pytest.mark.unit
def test_decode_resident_kv_without_affinity_and_unkeyed_requests(monkeypatch):
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "0")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_DECODE_RESIDENT_KV)
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")
    prefill_pool, decode_pool = build_pools_from_env()
    assert decode_pool.spillover_gate is None

    clock = _ManualClock(4000.0)
    loads = EngineLoads(req_token_weight=0.0, ws_weight=0.5, clock=clock)
    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(0),
    )
    loads.update(D1, {"num_used_tokens": 100_000.0, "num_running_reqs": 0.0})
    loads.update(D2, {"num_used_tokens": 0.0, "num_running_reqs": 0.0})
    _, dec = policy.select(
        prefill_urls=[P1],
        decode_urls=[D1, D2],
        routing_key=None,
        est_tokens=150_000.0,
    )
    assert (dec.engine, dec.policy) == (D2, POLICY_NO_AFFINITY)
    assert loads.get_engine_working_set(D2) == 0.0
    # Unkeyed pending tokens still lift D2 above D1 until next poll.
    assert loads.get_effective(D2, METRIC_DECODE_RESIDENT_KV) == pytest.approx(
        150_000.0
    )


@pytest.mark.unit
def test_forward_to_backend_wires_est_tokens_into_decode_resident_kv(monkeypatch):
    """End-to-end MiniLB wiring must pass _estimate_request_tokens to resident KV."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_DECODE_RESIDENT_KV)
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")
    balancer = _lb([P1], [D1, D2])
    balancer.affinity_policy.loads._clock = _ManualClock(5000.0)
    monkeypatch.setattr(mini_lb, "lb", balancer)

    async def fake_generate(_req, _p, _d, **_kwargs):
        return mini_lb.ORJSONResponse({"ok": True})

    monkeypatch.setattr(balancer, "generate", fake_generate)
    balancer.affinity_policy.loads.update(
        D1, {"num_used_tokens": 0.0, "num_running_reqs": 0.0}
    )
    balancer.affinity_policy.loads.update(
        D2, {"num_used_tokens": 1_000_000.0, "num_running_reqs": 0.0}
    )

    payload = {"messages": [{"role": "user", "content": "a" * 400_000}]}
    resp = asyncio.run(
        mini_lb._forward_to_backend(payload, "v1/chat/completions", "e2e-sess")
    )
    assert resp.status_code == 200
    # 400_000 chars // 4 == 100_000 estimated tokens recorded in D1 working set.
    assert balancer.affinity_policy.loads.get_engine_working_set(D1) == pytest.approx(
        100_000.0
    )
