"""CPU tests for serving Prometheus separately from the inference API."""

import argparse
import asyncio
import socket
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from fastapi import FastAPI

from sglang.srt.entrypoints import engine, http_server, server_utils
from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.rust_server import config as rust_config
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.network import get_free_port, is_free_ipv4_port, try_bind_socket
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

HOST = "127.0.0.1"


@pytest.fixture(autouse=True)
def isolated_metrics(tmp_path, monkeypatch):
    # PortArgs creates temporary IPC paths in addition to the metrics files.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    monkeypatch.delenv("SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE", raising=False)
    monkeypatch.delenv("SGLANG_GRPC_PORT", raising=False)
    with envs.SGLANG_RUST_SERVER.override(False):
        try:
            yield
        finally:
            reset_context()


def test_exact_scrape_route_and_multiprocess_samples():
    # Each writer imports prometheus_client after the directory is configured.
    writer = (
        "from prometheus_client import Counter; "
        "Counter('test_requests', 'Test requests').inc(2)"
    )
    subprocess.run([sys.executable, "-c", writer], check=True)
    subprocess.run([sys.executable, "-c", writer], check=True)
    with server_utils.dedicated_metrics_server(HOST, 0) as handle:
        assert handle.thread.is_alive()
        with httpx.Client(
            base_url=f"http://{HOST}:{handle.port}", trust_env=False
        ) as client:
            response = client.get("/metrics")
            assert response.status_code == 200
            assert "test_requests_total 4.0" in response.text
            head = client.head("/metrics")
            assert head.status_code == 200 and head.content == b""
            assert head.headers["content-type"] == response.headers["content-type"]
            post = client.post("/metrics")
            assert post.status_code == 405 and post.headers["allow"] == "GET, HEAD"
    assert not handle.thread.is_alive()
    try_bind_socket(HOST, handle.port).close()


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/metrics/",
        "/metrics/sub",
        "/metricsfoo",
        "/docs",
        "/openapi.json",
        "/health",
        "/health_generate",
        "/generate",
        "/v1/completions",
    ],
)
def test_no_other_routes_or_redirects(path):
    async def request():
        transport = httpx.ASGITransport(app=server_utils.make_metrics_only_asgi_app())
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.get(path)

    assert asyncio.run(request()).status_code == 404


def test_reservation_does_not_listen_or_leak_on_setup_error(monkeypatch):
    sock = server_utils.reserve_metrics_socket(HOST, 0)
    port = sock.getsockname()[1]
    assert not sock.get_inheritable()
    assert not is_free_ipv4_port(port)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection((HOST, port), timeout=2)
    monkeypatch.setattr(
        server_utils,
        "make_metrics_only_asgi_app",
        Mock(side_effect=RuntimeError("setup failed")),
    )
    with pytest.raises(RuntimeError, match="setup failed"):
        with server_utils.dedicated_metrics_server(HOST, port, reserved_socket=sock):
            pytest.fail("unexpected startup")
    assert sock.fileno() == -1
    assert is_free_ipv4_port(port)


def test_hostname_reservation():
    with server_utils.reserve_metrics_socket("localhost", 0) as sock:
        assert sock.getsockname()[1] > 0
        assert not sock.get_inheritable()


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="no dual-stack IPv6")
def test_ipv6_wildcard_accepts_both_scraper_families():
    with server_utils.reserve_metrics_socket("::", 0) as sock:
        with server_utils.dedicated_metrics_server(
            "::", 0, reserved_socket=sock
        ) as handle:
            with httpx.Client(trust_env=False) as client:
                for host in ("[::1]", "127.0.0.1"):
                    response = client.get(f"http://{host}:{handle.port}/metrics")
                    assert response.status_code == 200, host


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="no dual-stack IPv6")
def test_ipv6_wildcard_rejects_an_occupied_ipv4_port():
    with try_bind_socket(HOST, listen=True) as listener:
        port = listener.getsockname()[1]
        with pytest.raises(OSError, match="--metrics-server-port"):
            with server_utils.reserve_metrics_socket("::", port):
                pytest.fail(
                    "the wildcard must not fall back to IPv6 on a bind conflict"
                )


@pytest.mark.skipif(not socket.has_dualstack_ipv6(), reason="no dual-stack IPv6")
def test_ipv6_wildcard_warns_if_dual_stack_is_unavailable(caplog):
    class IPv6OnlySocket(socket.socket):
        def setsockopt(self, level, option, value):
            if (level, option, value) == (socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0):
                super().setsockopt(level, option, 1)
                raise OSError("dual stack unavailable")
            return super().setsockopt(level, option, value)

    with patch.object(socket, "socket", IPv6OnlySocket):
        with server_utils.reserve_metrics_socket("::", 0) as sock:
            assert sock.getsockname()[1] > 0
            assert sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY) == 1
    assert "IPv4 scrapers may not reach it" in caplog.text


@pytest.mark.parametrize("mount", [True, False])
def test_dummy_health_routes_and_timers(mount):
    with (
        patch.object(server_utils.uvicorn, "Config") as config,
        patch.object(server_utils.uvicorn, "Server"),
        patch.object(server_utils, "threading"),
        patch.object(server_utils, "enable_func_timer") as timer,
    ):
        server_utils.launch_dummy_health_check_server(
            HOST, 0, True, mount_metrics=mount
        )
    routes = {route.path for route in config.call_args.args[0].routes}
    assert ("/metrics" in routes) == mount
    assert {"/health", "/health_generate", "/ping"} <= routes
    timer.assert_called_once()


@pytest.fixture(scope="module")
def parser():
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    return parser


def _resolve(parser, *options):
    parsed = parser.parse_args(["--model", "dummy", *options])
    args = ServerArgs.from_cli_args(parsed)
    args.resolve_once()
    return args


@pytest.mark.parametrize("port", [None, 9090])
def test_cli_and_frontend_mounts(parser, port):
    options = ["--metrics-server-port", str(port)] if port else []
    args = _resolve(parser, "--enable-metrics", *options)
    assert args.metrics_server_port == port
    publish(args, role="http_server")
    app = FastAPI()
    app.is_single_tokenizer_mode = True
    app.server_args = args
    app.warmup_thread_kwargs = {}

    async def lifespan():
        async with http_server.lifespan(app):
            pass

    with (
        # Skip optional response handlers that may download a vocabulary.
        patch.dict(
            sys.modules, {"sglang.srt.entrypoints.openai.serving_responses": Mock()}
        ),
        patch.object(http_server, "app", app),
        patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=None)
        ),
        patch.object(http_server, "enable_func_timer") as timer,
        patch.object(http_server, "init_http_request_metrics") as requests,
        patch.object(http_server, "_wait_and_warmup"),
    ):
        asyncio.run(lifespan())
        assert any(route.path == "/metrics" for route in app.routes) == (port is None)
        timer.assert_called_once()
        requests.assert_called_once()

    # The default must work with older extensions without the new keyword.
    ext = Mock()
    rust_config._build_metrics_config(ext)
    kwargs = ext.MetricsConfig.call_args.kwargs
    if port is None:
        assert "mount_metrics_route" not in kwargs
    else:
        assert kwargs["mount_metrics_route"] is False


@pytest.mark.parametrize(
    "options, reason",
    [
        ([], "requires --enable-metrics"),
        (["--enable-metrics", "--port", "9090"], "differ from --port"),
        (["--enable-metrics", "--grpc-port", "9090"], "differ from --grpc-port"),
        (
            ["--enable-metrics", "--gated-launch-port", "9090"],
            "differ from --gated-launch-port",
        ),
        (["--enable-metrics", "--nccl-port", "9090"], "differ from --nccl-port"),
        (
            ["--enable-metrics", "--dist-init-addr", "127.0.0.1:9090"],
            "differ from --dist-init-addr",
        ),
        (
            [
                "--enable-metrics",
                "--disaggregation-mode",
                "prefill",
                "--disaggregation-bootstrap-port",
                "9090",
            ],
            "differ from --disaggregation-bootstrap-port",
        ),
        (
            [
                "--enable-metrics",
                "--remote-instance-weight-loader-start-seed-via-transfer-engine",
                "--engine-info-bootstrap-port",
                "9090",
            ],
            "differ from --engine-info-bootstrap-port",
        ),
        (["--enable-metrics", "--encoder-only"], "not supported with --encoder-only"),
        (["--enable-metrics", "--grpc-mode"], "not supported with --grpc-mode"),
        (["--enable-metrics", "--use-ray"], "not supported with --use-ray"),
    ],
)
def test_invalid_combinations(parser, options, reason):
    with pytest.raises(ValueError, match=reason):
        _resolve(parser, "--metrics-server-port", "9090", *options)


@pytest.mark.parametrize("port", [0, 65536])
def test_port_range(parser, port):
    with pytest.raises(ValueError, match="between 1 and 65535"):
        _resolve(parser, "--enable-metrics", "--metrics-server-port", str(port))


def test_grpc_environment_default(parser):
    with (
        envs.SGLANG_GRPC_PORT.override(9090),
        pytest.raises(ValueError, match="--grpc-port"),
    ):
        _resolve(parser, "--enable-metrics", "--metrics-server-port", "9090")


@pytest.mark.parametrize("port", range(29500, 29509))
def test_internal_tcp_ports_including_rust_worker_offsets(port):
    args = ServerArgs(
        model_path="dummy",
        dp_size=2,
        nnodes=2,
        dist_init_addr="127.0.0.1:29500",
        enable_metrics=True,
        metrics_server_port=port,
    )
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        patch("sglang.srt.server_args.wait_port_available") as wait,
        pytest.raises(ValueError, match="collides with internal"),
    ):
        PortArgs.init_new(args)
    wait.assert_not_called()


@pytest.mark.parametrize("dist_init_addr", ["127.0.0.1:24555", None])
def test_metrics_port_cannot_take_worker_handshake_port(dist_init_addr):
    args = ServerArgs(
        model_path="dummy",
        tp_size=2,
        attn_dp_size=2,
        elastic_ep_backend="mooncake",
        port=30000,
        dist_init_addr=dist_init_addr,
        enable_metrics=True,
        metrics_server_port=24568 if dist_init_addr else 30013,
    )
    with (
        patch("sglang.srt.server_args.wait_port_available") as wait,
        pytest.raises(ValueError, match="collides with internal worker_handshake_port"),
    ):
        PortArgs.init_new(args)
    wait.assert_not_called()


def test_single_node_zmq_load_collector_port():
    args = ServerArgs(
        model_path="dummy",
        tp_size=2,
        attn_dp_size=2,
        dist_init_addr="127.0.0.1:29500",
        enable_metrics=True,
        metrics_server_port=29506,
    )
    with (
        envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.override(True),
        patch("sglang.srt.server_args.wait_port_available") as wait,
        pytest.raises(ValueError, match="collides with internal load_collector_port"),
    ):
        PortArgs.init_new(args)
    wait.assert_not_called()


def test_reselect_default_nccl_port():
    args = ServerArgs(model_path="dummy", enable_metrics=True, metrics_server_port=9090)
    with (
        patch("sglang.srt.server_args.default_nccl_port", return_value=9090),
        patch(
            "sglang.srt.server_args.get_free_port_below_ephemeral",
            side_effect=[9090, 9091],
        ),
    ):
        assert PortArgs.init_new(args).nccl_port == 9091


@pytest.fixture
def launch(monkeypatch):
    # Run the real port allocation and listener selection, but never load a model.
    for name in (
        "configure_logger",
        "_set_envs_and_config",
        "load_plugins",
        "resolve_auto_parsers",
        "_check_rust_server_warmups",
        "SubprocessWatchdog",
        "start_follower_grpc_server",
        "_block_until_follower_schedulers_exit",
        "start_disagg_service_for_rust_server",
        "_rust_server_startup_time_sink",
    ):
        monkeypatch.setattr(engine, name, Mock())
    monkeypatch.setattr(ServerArgs, "check_server_args", Mock())
    monkeypatch.setattr(engine.Engine, "_wait_for_rust_crash_dumps_on_sigquit", Mock())
    monkeypatch.setattr(engine.Engine, "_set_startup_time", Mock())
    monkeypatch.setattr(
        engine.Engine, "_launch_detokenizer_subprocesses", Mock(return_value=([], []))
    )
    init = engine.SchedulerInitResult(scheduler_infos=[{"max_req_input_len": 128}])
    monkeypatch.setattr(
        engine.Engine, "_launch_scheduler_processes", Mock(return_value=(init, []))
    )
    monkeypatch.setattr(engine.signal, "signal", Mock())

    def run(port, *, port_args=None, **kwargs):
        args = ServerArgs(
            model_path="dummy",
            host=HOST,
            enable_metrics=True,
            metrics_server_port=port,
            **kwargs,
        )
        return engine.Engine._launch_subprocesses(
            args, lambda *_: (MagicMock(), None), Mock(), Mock(), port_args=port_args
        )[3]

    return run


@pytest.mark.parametrize("port, kind", [(30001, "HTTP"), (50052, "gRPC")])
def test_rust_offset_conflict_precedes_allocation(launch, port, kind):
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        patch.object(engine, "reserve_metrics_socket") as reserve,
        pytest.raises(ValueError, match=f"Rust {kind} listener"),
    ):
        launch(port, grpc_port=50051, tp_size=2, attn_dp_size=2)
    reserve.assert_not_called()
    engine.Engine._launch_scheduler_processes.assert_not_called()


def test_busy_before_allocation(launch):
    with (
        try_bind_socket(HOST, 0, listen=True) as busy,
        patch.object(PortArgs, "init_new") as allocate,
        pytest.raises(OSError, match="--metrics-server-port"),
    ):
        launch(busy.getsockname()[1])
    allocate.assert_not_called()
    engine.Engine._launch_scheduler_processes.assert_not_called()


@pytest.mark.parametrize("failure", ["allocation", "scheduler", "follower"])
def test_startup_failure_releases_socket(launch, failure):
    port = get_free_port()
    with pytest.raises((ValueError, RuntimeError), match="nccl_port|failed"):
        if failure == "allocation":
            launch(port, port_args=SimpleNamespace(nccl_port=port))
        elif failure == "scheduler":
            engine.Engine._launch_scheduler_processes.side_effect = RuntimeError(
                "failed"
            )
            launch(port)
        else:
            engine.start_follower_grpc_server.side_effect = RuntimeError("failed")
            launch(
                port, nnodes=2, node_rank=1, tp_size=2, dist_init_addr="127.0.0.1:29500"
            )
    assert is_free_ipv4_port(port)


def test_external_rendezvous_does_not_use_allocated_nccl_port(launch):
    port = get_free_port()
    with envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.override("env://"):
        init = launch(port, port_args=SimpleNamespace(nccl_port=port))
    with init.reserved_metrics_socket as sock:
        assert sock.getsockname()[1] == port


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize("dedicated", [False, True])
def test_leader_handoff_and_shutdown(launch, rust, dedicated):
    port = get_free_port() if dedicated else None
    with envs.SGLANG_RUST_SERVER.override(rust):
        init = launch(port)
        sock = init.reserved_metrics_socket
        if dedicated:
            assert sock.getsockname()[1] == port
        else:
            assert sock is None
        # Simulate a worker promoted to rank zero by launch-time normalization.
        args = ServerArgs(model_path="dummy", node_rank=1, nnodes=2)
        result = MagicMock(), None, MagicMock(), init, None, []
        with (
            patch.object(engine.Engine, "_launch_subprocesses", return_value=result),
            patch.object(http_server, "app", FastAPI()),
            patch.object(http_server, "_global_state", None),
            patch.object(http_server, "set_uvicorn_logging_configs"),
            patch.object(http_server, "write_data_for_multi_tokenizer"),
            patch.object(http_server, "unlink_pushed_counts"),
            patch.object(http_server, "_run_uvicorn_workers") as workers,
            patch.object(
                http_server,
                "get_serving",
                return_value=ServerArgs(
                    model_path="dummy", host=HOST, tokenizer_worker_num=2
                ),
            ),
            patch.object(
                http_server, "rust_server_sidecar", return_value=nullcontext()
            ),
            patch.object(http_server, "node_hosts_rust_server", return_value=rust),
            patch.object(
                http_server,
                "dedicated_metrics_server",
                wraps=server_utils.dedicated_metrics_server,
            ) as serve,
        ):
            http_server.launch_server(args)
            assert workers.called == (not rust)
            if dedicated:
                serve.assert_called_once_with(HOST, port, reserved_socket=sock)
                assert sock.fileno() == -1
            else:
                serve.assert_not_called()


@pytest.mark.parametrize("block", [False, True])
def test_follower_handoff(launch, block):
    port = get_free_port()
    with (
        envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.override(block),
        patch.object(engine, "launch_dummy_health_check_server") as dummy,
        patch.object(
            engine,
            "dedicated_metrics_server",
            wraps=server_utils.dedicated_metrics_server,
        ) as serve,
    ):
        init = launch(
            port, nnodes=2, node_rank=1, tp_size=2, dist_init_addr="127.0.0.1:29500"
        )
    assert init.reserved_metrics_socket is None
    if block:
        dummy.assert_called_once_with(HOST, 30000, True, mount_metrics=False)
        assert serve.call_args.kwargs["reserved_socket"].fileno() == -1
    else:
        serve.assert_not_called()
    assert is_free_ipv4_port(port)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
