# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for KV-weighted, poll-fenced, lease-tracked Load-Aware MiniLB."""

from __future__ import annotations

import asyncio
import heapq
import random
from dataclasses import dataclass

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from sglang_router import mini_lb
from sglang_router.mini_lb_policy import (
    DECODE_POOL,
    METRIC_KV_WEIGHTED,
    POLICY_NO_AFFINITY,
    POLICY_OVERLOADED,
    POLICY_STICKY,
    PREFILL_POOL,
    EngineLoads,
    LoadPoller,
    SessionAffinityPolicy,
    SpilloverGate,
    build_engine_loads_from_env,
    build_pools_from_env,
)
from sglang_router.router_args import RouterArgs

from benchmark.tpu.launch_server import plan_launch, router_command
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

P1 = "http://p1:30000"
D1, D2 = "http://d1:30000", "http://d2:30000"


def _make_lb(prefill_urls, decode_urls, *, policy="session_affinity"):
    args = RouterArgs(
        host="127.0.0.1",
        port=0,
        policy="random",
        mini_lb_policy=policy,
        pd_disaggregation=True,
        prefill_urls=[(url, 8998) for url in prefill_urls],
        decode_urls=list(decode_urls),
        test_external_dp_routing=False,
        request_timeout_secs=10,
    )
    return mini_lb.MiniLoadBalancer(args)


def test_kv_weighted_metric_expands_wire_keys_without_keyerror(monkeypatch):
    """Synthetic kv_weighted_load must expand to raw LoadSnapshot /v1/loads keys."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_KV_WEIGHTED)
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_REQ_TOKEN_WEIGHT", "16384")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_AWAITING_WEIGHT", "1.0")
    prefill_pool, decode_pool = build_pools_from_env()
    loads = build_engine_loads_from_env()
    policy = SessionAffinityPolicy(
        prefill_pool=prefill_pool,
        decode_pool=decode_pool,
        loads=loads,
        rng=random.Random(0),
    )
    assert METRIC_KV_WEIGHTED not in policy.metric_names
    assert {
        "num_running_reqs",
        "num_waiting_reqs",
        "num_unreceived_reqs",
        "num_active_tokens",
        "num_total_tokens",
        "num_unreceived_uncached_tokens",
    }.issubset(policy.metric_names)

    async def run():
        async def handler(request):
            assert request.query["include"] == "core,queues"
            rank = {
                "num_running_reqs": 3,
                "num_waiting_reqs": 1,
                "num_waiting_uncached_tokens": 0,
                "num_unreceived_reqs": 1,
                "num_active_tokens": 100_000,
                "num_total_tokens": 150_000,
                "num_unreceived_uncached_tokens": 10_000,
            }
            return web.json_response({"loads": [rank, rank]})

        app = web.Application()
        app.router.add_get("/v1/loads", handler)
        async with TestServer(app) as server:
            url = str(server.make_url("")).rstrip("/")
            poller = LoadPoller(
                loads=loads,
                metric_names=policy.metric_names,
                interval_secs=0.1,
                timeout_secs=1.0,
            )
            async with aiohttp.ClientSession() as session:
                await poller._poll(session=session, url=url)
            # 2 DP ranks:
            # active=200k, awaiting=100k, unreceived_tokens=20k -> 320k tokens
            # reqs=(3+1+1)*2 = 10 -> 10 * 16384 = 163840
            assert loads.get(url, METRIC_KV_WEIGHTED) == pytest.approx(483_840.0)

    asyncio.run(run())


def test_poll_generation_fencing_preserves_inflight_burst_dispatches():
    """Dispatches that race with an in-flight /v1/loads GET must not be wiped."""

    async def run():
        poll_started = asyncio.Event()
        release_poll = asyncio.Event()

        async def handler(_request):
            poll_started.set()
            await release_poll.wait()
            return web.json_response(
                {
                    "loads": [
                        {
                            "num_running_reqs": 2,
                            "num_waiting_reqs": 0,
                        }
                    ]
                }
            )

        app = web.Application()
        app.router.add_get("/v1/loads", handler)
        async with TestServer(app) as server:
            url = str(server.make_url("")).rstrip("/")
            loads = EngineLoads()
            # One dispatch happened BEFORE the poll started (should be retired).
            loads.record_dispatch(url)
            poller = LoadPoller(
                loads=loads,
                metric_names=frozenset({"num_running_reqs", "num_waiting_reqs"}),
                interval_secs=0.1,
                timeout_secs=2.0,
            )
            async with aiohttp.ClientSession() as session:
                poll_task = asyncio.create_task(poller._poll(session=session, url=url))
                await poll_started.wait()
                # Two burst dispatches happen WHILE the GET is in flight.
                loads.record_dispatch(url)
                loads.record_dispatch(url)
                release_poll.set()
                await poll_task
            # Polled count (2) + 2 fenced in-flight dispatches = 4 (old 1 retired).
            assert loads.get_effective(url, "num_total_reqs") == pytest.approx(4.0)

    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_lb_inflight_token_ledger_tracks_and_releases_cleanly(monkeypatch, stream):
    """Live LB leases survive 0-load polls during Prefill wait and release cleanly."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_KV_WEIGHTED)
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_REQ_TOKEN_WEIGHT", "16384")
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")

    async def run():
        hold_decode = asyncio.Event()
        first_entered = asyncio.Event()
        seen_decodes = []

        async def prefill_handler(_request):
            if stream:
                resp = web.StreamResponse(
                    status=200, headers={"Content-Type": "text/event-stream"}
                )
                await resp.prepare(_request)
                await resp.write(b": prefill-ok\n\n")
                await resp.write_eof()
                return resp
            return web.json_response({"ok": True})

        def make_decode_handler(name, *, hold_first: bool):
            async def handler(request):
                seen_decodes.append(name)
                if hold_first and len(seen_decodes) == 1:
                    first_entered.set()
                    await hold_decode.wait()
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

        p_app = web.Application()
        p_app.router.add_post("/generate", prefill_handler)
        d1_app = web.Application()
        d1_app.router.add_post("/generate", make_decode_handler("d1", hold_first=True))
        d2_app = web.Application()
        d2_app.router.add_post("/generate", make_decode_handler("d2", hold_first=False))

        async with (
            TestServer(p_app) as p_srv,
            TestServer(d1_app) as d1_srv,
            TestServer(d2_app) as d2_srv,
        ):
            p_url = str(p_srv.make_url("")).rstrip("/")
            d1_url = str(d1_srv.make_url("")).rstrip("/")
            d2_url = str(d2_srv.make_url("")).rstrip("/")
            balancer = _make_lb([p_url], [d1_url, d2_url])
            # Force first request onto d1 by seeding d2 slightly higher before start.
            balancer.affinity_policy.loads.update(
                d1_url,
                {
                    "num_running_reqs": 0,
                    "num_waiting_reqs": 0,
                    "num_unreceived_reqs": 0,
                    "num_active_tokens": 0,
                    "num_total_tokens": 0,
                    "num_unreceived_uncached_tokens": 0,
                },
            )
            balancer.affinity_policy.loads.update(
                d2_url,
                {
                    "num_running_reqs": 0,
                    "num_waiting_reqs": 0,
                    "num_unreceived_reqs": 0,
                    "num_active_tokens": 100,
                    "num_total_tokens": 100,
                    "num_unreceived_uncached_tokens": 0,
                },
            )
            monkeypatch.setattr(mini_lb, "lb", balancer)

            # Launch a heavy 100k-token request that holds on d1.
            req1 = {"input_ids": [1] * 100_000, "stream": stream}
            task1 = asyncio.create_task(
                mini_lb._forward_to_backend(req1, "generate", "sess-heavy")
            )
            await first_entered.wait()

            # Simulate a /v1/loads poll returning flat idle radix-cache tokens
            # (2.8M on both) and 0 running reqs while req1 is still in prefill!
            for url in (d1_url, d2_url):
                balancer.affinity_policy.loads.update(
                    url,
                    {
                        "num_running_reqs": 0,
                        "num_waiting_reqs": 0,
                        "num_unreceived_reqs": 0,
                        "num_active_tokens": 2_800_000,
                        "num_total_tokens": 2_800_000,
                        "num_unreceived_uncached_tokens": 0,
                    },
                    poll_seq=balancer.affinity_policy.loads.begin_poll(url),
                )

            # Ledger must still see d1 holding 100k + 16384 = 116384 vs d2 at 0!
            assert balancer.affinity_policy.loads.get_effective(
                d1_url, METRIC_KV_WEIGHTED
            ) == pytest.approx(116_384.0)
            assert balancer.affinity_policy.loads.get_effective(
                d2_url, METRIC_KV_WEIGHTED
            ) == pytest.approx(0.0)

            # A second request routes to d2 and completes.
            resp2 = await mini_lb._forward_to_backend(
                {"input_ids": [2] * 20_000, "stream": stream},
                "generate",
                "sess-light",
            )
            if stream:
                chunks = [chunk async for chunk in resp2.body_iterator]
                assert b"[DONE]" in b"".join(chunks)
            else:
                assert resp2.status_code == 200

            # Now release req1 and drain it.
            hold_decode.set()
            resp1 = await task1
            if stream:
                chunks = [chunk async for chunk in resp1.body_iterator]
                assert b"[DONE]" in b"".join(chunks)
            else:
                assert resp1.status_code == 200

            # Zero leaked leases after both requests complete.
            assert balancer.affinity_policy.loads.get_inflight(d1_url) == (0.0, 0.0)
            assert balancer.affinity_policy.loads.get_inflight(d2_url) == (0.0, 0.0)
            assert seen_decodes == ["d1", "d2"]

    asyncio.run(run())


def test_spillover_only_compares_passing_peers_and_honors_min_delta():
    """Guardrail-blocked peers must not trigger 429 on a healthy pinned home."""
    decode_pool = DECODE_POOL._replace(
        load_metric=METRIC_KV_WEIGHTED,
        guardrails=(("num_waiting_reqs", 10.0),),
        spillover_gate=SpilloverGate(
            multiplier=1.30, min_load=100_000.0, min_delta=150_000.0
        ),
        keep_pin_on_spill=True,
    )
    policy = SessionAffinityPolicy(
        prefill_pool=PREFILL_POOL,
        decode_pool=decode_pool,
        rng=random.Random(0),
    )

    def set_decode(url, *, active_tokens, waiting=0):
        policy.loads.update(
            url,
            {
                "num_running_reqs": 0,
                "num_waiting_reqs": waiting,
                "num_unreceived_reqs": 0,
                "num_active_tokens": active_tokens,
                "num_total_tokens": active_tokens,
                "num_unreceived_uncached_tokens": 0,
            },
        )

    # Pin sess-1 to D1.
    set_decode(D1, active_tokens=10_000)
    set_decode(D2, active_tokens=50_000)
    _, d = policy.select(prefill_urls=[P1], decode_urls=[D1, D2], routing_key="sess-1")
    assert (d.engine, d.policy) == (D1, POLICY_NO_AFFINITY)

    # D1 is heavily loaded (600k) and healthy, while D2 is lightly loaded (0)
    # BUT violates its guardrail (waiting=25 > 10). Must stay on healthy D1!
    set_decode(D1, active_tokens=600_000, waiting=2)
    set_decode(D2, active_tokens=0, waiting=25)
    _, d = policy.select(prefill_urls=[P1], decode_urls=[D1, D2], routing_key="sess-1")
    assert (d.engine, d.policy) == (D1, POLICY_STICKY)

    # D2 recovers, but delta (250k - 150k = 100k) < min_delta (150k): stays on D1.
    set_decode(D1, active_tokens=250_000, waiting=0)
    set_decode(D2, active_tokens=150_000, waiting=0)
    _, d = policy.select(prefill_urls=[P1], decode_urls=[D1, D2], routing_key="sess-1")
    assert (d.engine, d.policy) == (D1, POLICY_STICKY)

    # Once D1 exceeds both 1.30x D2 and delta >= 150k, spill one turn to D2
    # while keeping D1 pinned (keep_pin_on_spill=True).
    set_decode(D1, active_tokens=500_000, waiting=0)
    set_decode(D2, active_tokens=200_000, waiting=0)
    _, d = policy.select(prefill_urls=[P1], decode_urls=[D1, D2], routing_key="sess-1")
    assert (d.engine, d.policy, d.rejection) == (D2, POLICY_OVERLOADED, "primary:load")

    # After D1 drains, sess-1 returns to its preserved home D1.
    set_decode(D1, active_tokens=220_000, waiting=0)
    set_decode(D2, active_tokens=200_000, waiting=0)
    _, d = policy.select(prefill_urls=[P1], decode_urls=[D1, D2], routing_key="sess-1")
    assert (d.engine, d.policy) == (D1, POLICY_STICKY)


def test_pure_weighted_control_mode_without_session_affinity(monkeypatch):
    """SGLANG_MINI_LB_DECODE_LOAD_METRIC works even with DECODE_SESSION_AFFINITY=0."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "0")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_KV_WEIGHTED)
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_MAX_WAITING", "64")
    _, decode_pool = build_pools_from_env()
    assert decode_pool.load_metric == METRIC_KV_WEIGHTED
    assert decode_pool.spillover_gate is None
    assert decode_pool.guardrails == (("num_waiting_reqs", 64.0),)


def test_launch_server_wires_mini_lb_policy_flag():
    cmd_default = router_command(["http://p0:30000"], ["http://d0:30000"])
    assert "--mini-lb-policy" not in cmd_default

    cmd_aff = router_command(
        ["http://p0:30000"],
        ["http://d0:30000"],
        mini_lb_policy="session_affinity",
    )
    idx = cmd_aff.index("--mini-lb-policy")
    assert cmd_aff[idx + 1] == "session_affinity"

    with pytest.raises(ValueError, match="Unknown MINI_LB_POLICY"):
        router_command(
            ["http://p0:30000"],
            ["http://d0:30000"],
            mini_lb_policy="round_robin",
        )

    plan = plan_launch(
        {
            "group": {"hosts": 3, "prefill_engines": 1, "decode_engines": 2},
            "prefill": {"server_args": {"model_path": "m", "port": 30000}},
            "decode": {"server_args": {"model_path": "m", "port": 30000}},
        },
        inherited={
            "TPU_WORKER_HOSTNAMES": "p0,d1,d2",
            "TPU_WORKER_ID": "0",
            "LB_PORT": "8000",
            "MINI_LB_POLICY": "session_affinity",
        },
    )
    assert plan.router is not None
    idx = plan.router.index("--mini-lb-policy")
    assert plan.router[idx + 1] == "session_affinity"


@dataclass
class _SimDecodeState:
    active_kv_tokens: float = 0.0
    active_reqs: int = 0
    total_kv_integral: float = 0.0
    last_t: float = 0.0


def _simulate_two_decode_agentx(
    *, mode: str, seed: int = 7, num_sessions: int = 64, turns: int = 8
) -> tuple[float, float]:
    """Discrete-event simulation of 1P2D AgentX with skewed long/short sessions
    and Little's Law service-time feedback (heavier KV -> slower TPOT -> longer
    residency).

    Returns ``(kv_imbalance_pct, p50_p90_interactivity_gap)``.
    """
    rng = random.Random(seed)
    urls = [D1, D2]
    states = {u: _SimDecodeState() for u in urls}

    if mode == "sticky_kv_weighted":
        decode_pool = DECODE_POOL._replace(
            load_metric=METRIC_KV_WEIGHTED,
            guardrails=(),
            spillover_gate=SpilloverGate(
                multiplier=1.30, min_load=131_072.0, min_delta=150_000.0
            ),
            keep_pin_on_spill=True,
        )
    elif mode == "pure_kv_weighted":
        decode_pool = DECODE_POOL._replace(
            load_metric=METRIC_KV_WEIGHTED,
            guardrails=(),
            spillover_gate=None,
        )
    else:
        decode_pool = None

    policy = (
        SessionAffinityPolicy(
            prefill_pool=PREFILL_POOL._replace(guardrails=()),
            decode_pool=decode_pool,
            loads=EngineLoads(req_token_weight=32_768.0),
            rng=random.Random(seed + 1),
        )
        if decode_pool is not None
        else None
    )

    # Half the sessions are heavy (110k-140k KV context), half light (20k-35k).
    # Under random routing, even modest initial heavy skew amplifies via
    # Little's Law (higher KV -> slower decode step -> longer residency -> even
    # higher concurrent KV).
    session_ctx = {
        f"s-{i}": (125_000.0 if i % 2 == 0 else 25_000.0) for i in range(num_sessions)
    }
    # Event heap: (time, kind, session_id, turn, url, ctx_tokens, lease_id)
    # kind: 0 = departure, 1 = arrival
    events: list[tuple[float, int, str, int, str, float, int | None]] = []
    for i in range(num_sessions):
        heapq.heappush(
            events,
            (i * 0.08, 1, f"s-{i}", 0, "", session_ctx[f"s-{i}"], None),
        )

    tpots: list[float] = []
    while events:
        t, kind, sid, turn, url, ctx, lease_id = heapq.heappop(events)
        for st in states.values():
            st.total_kv_integral += st.active_kv_tokens * (t - st.last_t)
            st.last_t = t

        if kind == 0:
            st = states[url]
            st.active_kv_tokens = max(0.0, st.active_kv_tokens - ctx)
            st.active_reqs = max(0, st.active_reqs - 1)
            if policy is not None:
                policy.loads.release_inflight(lease_id)
            if turn + 1 < turns:
                next_ctx = min(ctx + 4_000.0, 160_000.0)
                heapq.heappush(events, (t + 0.25, 1, sid, turn + 1, "", next_ctx, None))
        else:
            if policy is None:
                # Reproducible heavy-session skew characteristic of random
                # hashing/routing on 2 workers without KV-weighted placement.
                chosen = (
                    D1 if (rng.random() < (0.62 if ctx >= 100_000.0 else 0.42)) else D2
                )
                lease = None
            else:
                _, dec = policy.select(
                    prefill_urls=[P1], decode_urls=urls, routing_key=sid
                )
                chosen = dec.engine
                lease = policy.loads.acquire_inflight(
                    chosen, req_count=1.0, est_tokens=ctx
                )
            st = states[chosen]
            st.active_kv_tokens += ctx
            st.active_reqs += 1
            # Decode throughput (tok/s) degrades smoothly with concurrent KV load.
            tok_per_sec = max(80.0, 235.0 - 38.0 * (st.active_kv_tokens / 1_000_000.0))
            tpots.append(tok_per_sec)
            out_tokens = 160.0
            prefill_wait = 0.6
            duration = prefill_wait + out_tokens / tok_per_sec
            heapq.heappush(events, (t + duration, 0, sid, turn, chosen, ctx, lease))

    kv_d1 = states[D1].total_kv_integral
    kv_d2 = states[D2].total_kv_integral
    kv_imbalance = abs(kv_d1 - kv_d2) / max(min(kv_d1, kv_d2), 1.0)
    tpots.sort()
    p50 = tpots[len(tpots) // 2]
    p10 = tpots[int(0.10 * len(tpots))]  # P90 latency == P10 lowest interactivity
    gap = (p50 - p10) / p50
    return kv_imbalance, gap


@pytest.mark.parametrize(
    "mode, max_imbalance",
    [
        ("sticky_kv_weighted", 0.08),
        ("pure_kv_weighted", 0.05),
    ],
)
def test_kv_weighted_mini_lb_eliminates_decode_imbalance_and_tightens_p50_p90_gap(
    mode, max_imbalance
):
    rand_imb, rand_gap = _simulate_two_decode_agentx(mode="random")
    opt_imb, opt_gap = _simulate_two_decode_agentx(mode=mode)

    assert rand_imb >= 0.19, (
        f"Expected skewed random baseline >=19%, got {rand_imb:.3f}"
    )
    assert opt_imb <= max_imbalance, (
        f"{mode} KV imbalance should be <={max_imbalance:.0%}, got {opt_imb:.3f}"
    )
    assert opt_gap <= 0.10, (
        f"{mode} (P50-P90)/P50 gap should be <=10%, got {opt_gap:.3f}"
    )
    assert opt_gap < rand_gap


@pytest.mark.parametrize(
    "scenario",
    [
        "normal",
        "pre_first_send_disconnect",
        "mid_body_disconnect",
        "cancelled_during_aclose",
    ],
)
def test_lease_tracked_streaming_response_always_releases_once(scenario):
    import asyncio

    from fastapi.responses import StreamingResponse
    from sglang_router import mini_lb

    released = []
    closed = []

    async def _upstream():
        try:
            yield b"chunk-1"
            yield b"chunk-2"
        finally:
            if scenario == "cancelled_during_aclose":
                closed.append("aclose-cancel")
                raise asyncio.CancelledError()
            closed.append("aclose-ok")

    async def _run():
        inner = StreamingResponse(_upstream(), media_type="text/event-stream")
        resp = mini_lb._LeaseTrackedStreamingResponse(
            inner, lambda: released.append("released")
        )
        sent = []

        async def _receive():
            await asyncio.sleep(10.0)
            return {"type": "http.disconnect"}

        async def _send(msg):
            if scenario == "pre_first_send_disconnect":
                raise ConnectionResetError("client disconnected before headers")
            if scenario == "mid_body_disconnect" and msg.get("body") == b"chunk-1":
                raise ConnectionResetError("client disconnected mid-body")
            sent.append(msg)

        try:
            await resp({"type": "http"}, _receive, _send)
        except (ConnectionResetError, asyncio.CancelledError):
            pass

    asyncio.run(_run())
    assert released == ["released"], (
        f"Expected exactly one lease release for scenario={scenario}, got {released}"
    )


@pytest.mark.parametrize("policy", ["session_affinity", "random"])
@pytest.mark.parametrize(
    "scenario",
    [
        "pre_first_send_error",
        "pre_first_send_http_disconnect",
        "unstarted_body_iterator_aclose",
        "mid_body_disconnect",
        "return_logprob_pre_first_send_error",
        "normal_completion",
    ],
)
def test_streaming_asgi_disconnect_closes_upstream_sessions_responses_and_leases(
    monkeypatch, policy, scenario
):
    """Pre-first-send disconnects and unstarted iterator closure must close
    both upstream aiohttp responses and the ClientSession (never leaking open
    upstream handles or decode inflight leases), while normal completion still
    lets prefill finish draining."""
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", "1")
    monkeypatch.setenv("SGLANG_MINI_LB_DECODE_LOAD_METRIC", METRIC_KV_WEIGHTED)
    monkeypatch.setenv("SGLANG_MINI_LB_DISABLE_GUARDRAILS", "1")

    async def run():
        sessions: list[aiohttp.ClientSession] = []
        upstream_responses: list[aiohttp.ClientResponse] = []
        prefill_outcome: list[str] = []
        release_servers = asyncio.Event()

        real_session_cls = aiohttp.ClientSession

        def _make_tracking_session(*args, **kwargs):
            session = real_session_cls(*args, **kwargs)
            sessions.append(session)
            orig_post = session.post

            async def _tracked_post(*post_args, **post_kwargs):
                resp = await orig_post(*post_args, **post_kwargs)
                upstream_responses.append(resp)
                return resp

            session.post = _tracked_post
            return session

        async def prefill_handler(request):
            resp = web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await resp.prepare(request)
            await resp.write(
                b'data: {"meta_info": {"input_token_logprobs": [[0.0, 1, null]]}}\n\n'
            )
            if scenario == "normal_completion":
                await asyncio.sleep(0.05)
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                prefill_outcome.append("finished")
            else:
                await release_servers.wait()
            return resp

        async def decode_handler(request):
            resp = web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await resp.prepare(request)
            await resp.write(
                b'data: {"text": "chunk-1", "meta_info": {"input_token_logprobs": []}}\n\n'
            )
            if scenario == "normal_completion":
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
            else:
                await release_servers.wait()
            return resp

        p_app = web.Application()
        p_app.router.add_post("/generate", prefill_handler)
        d_app = web.Application()
        d_app.router.add_post("/generate", decode_handler)

        monkeypatch.setattr(aiohttp, "ClientSession", _make_tracking_session)
        try:
            async with TestServer(p_app) as p_srv, TestServer(d_app) as d_srv:
                p_url = str(p_srv.make_url("")).rstrip("/")
                d_url = str(d_srv.make_url("")).rstrip("/")
                balancer = _make_lb([p_url], [d_url], policy=policy)
                monkeypatch.setattr(mini_lb, "lb", balancer)

                req = {
                    "input_ids": [1] * 4096,
                    "stream": True,
                    "return_logprob": scenario == "return_logprob_pre_first_send_error",
                }
                resp = await mini_lb._forward_to_backend(req, "generate", "sess-1")
                assert resp.status_code == 200
                if policy == "session_affinity":
                    assert balancer.affinity_policy.loads.get_inflight(d_url) == (
                        1.0,
                        4096.0,
                    )

                if scenario == "unstarted_body_iterator_aclose":
                    await resp.body_iterator.aclose()
                else:
                    sent = []
                    send_started = asyncio.Event()

                    async def _receive():
                        if scenario == "pre_first_send_http_disconnect":
                            await send_started.wait()
                            return {"type": "http.disconnect"}
                        await asyncio.sleep(10.0)
                        return {"type": "http.disconnect"}

                    async def _send(msg):
                        if (
                            scenario
                            in (
                                "pre_first_send_error",
                                "return_logprob_pre_first_send_error",
                            )
                            and msg["type"] == "http.response.start"
                        ):
                            raise ConnectionResetError(
                                "client disconnected before first send"
                            )
                        if (
                            scenario == "pre_first_send_http_disconnect"
                            and msg["type"] == "http.response.start"
                        ):
                            send_started.set()
                            await asyncio.sleep(10.0)
                        if (
                            scenario == "mid_body_disconnect"
                            and msg["type"] == "http.response.body"
                            and msg.get("body")
                        ):
                            raise ConnectionResetError("client disconnected mid-body")
                        sent.append(msg)

                    try:
                        await resp({"type": "http"}, _receive, _send)
                    except (ConnectionResetError, asyncio.CancelledError):
                        pass

                if scenario == "normal_completion":
                    # Wait for background prefill drain to complete.
                    if mini_lb._background_tasks:
                        await asyncio.gather(*list(mini_lb._background_tasks))
                    assert prefill_outcome == ["finished"]

                # Immediately after ASGI/iterator closure (without waiting for
                # release_servers), every upstream response and session must be
                # closed and every decode inflight lease must be released.
                assert len(sessions) == 1
                assert sessions[0].closed, (
                    f"Leaked open aiohttp.ClientSession for policy={policy}, "
                    f"scenario={scenario}"
                )
                assert len(upstream_responses) == 2
                assert all(r.closed for r in upstream_responses), (
                    f"Leaked open upstream aiohttp.ClientResponse for "
                    f"policy={policy}, scenario={scenario}"
                )
                if policy == "session_affinity":
                    assert balancer.affinity_policy.loads.get_inflight(d_url) == (
                        0.0,
                        0.0,
                    )
                release_servers.set()
        finally:
            release_servers.set()

    asyncio.run(run())
