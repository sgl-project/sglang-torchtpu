"""CPU tests for serving Prometheus separately from the inference API."""

import argparse
import asyncio
import socket
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from fastapi import FastAPI

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.disaggregation.base.conn import BaseKVBootstrapServer
from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer
from sglang.srt.entrypoints import engine, http_server, server_utils
from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.rust_server import config as rust_config
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils.network import is_free_ipv4_port, try_bind_socket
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
        "import sys; from prometheus_client import Counter; "
        "Counter('test_requests', 'Test requests').inc(2); "
        "Counter(sys.argv[1], 'Worker ticks').inc(float(sys.argv[2]))"
    )
    subprocess.run([sys.executable, "-c", writer, "worker_a", "2"], check=True)
    subprocess.run([sys.executable, "-c", writer, "worker_b", "5"], check=True)
    with server_utils.dedicated_metrics_server(HOST, 0) as handle:
        assert handle.thread.is_alive()
        with httpx.Client(
            base_url=f"http://{HOST}:{handle.port}", trust_env=False
        ) as client:
            response = client.get("/metrics")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/plain")
            assert "test_requests_total 4.0" in response.text
            assert "worker_a_total 2.0" in response.text
            assert "worker_b_total 5.0" in response.text
            head = client.head("/metrics")
            assert head.status_code == 200 and head.content == b""
            assert head.headers["content-type"] == response.headers["content-type"]
            post = client.post("/metrics")
            assert post.status_code == 405 and post.headers["allow"] == "GET, HEAD"
    assert not handle.thread.is_alive()
    try_bind_socket(HOST, handle.port).close()


@pytest.fixture(scope="module")
def scrape_client(tmp_path_factory):
    # Share one live listener across the negative route cases.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path_factory.mktemp("scrapes")))
        with (
            server_utils.dedicated_metrics_server(HOST, 0) as handle,
            httpx.Client(
                base_url=f"http://{HOST}:{handle.port}", trust_env=False
            ) as client,
        ):
            yield client


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/metrics/",
        "/metrics/sub",
        "/metricsfoo",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/server_info",
        "/health",
        "/health_generate",
        "/generate",
        "/v1/completions",
    ],
)
def test_no_other_routes_or_redirects(scrape_client, path):
    assert scrape_client.get(path).status_code == 404


def test_busy_listener_fails_on_context_entry():
    with (
        try_bind_socket(HOST, 0, reuse_addr=False, listen=True) as busy,
        pytest.raises(OSError, match="--metrics-server-port"),
        server_utils.dedicated_metrics_server(HOST, busy.getsockname()[1]),
    ):
        pytest.fail("another server owns this port")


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
        patch.object(server_utils, "threading") as threading,
        patch.object(server_utils, "enable_func_timer") as timer,
    ):
        server_utils.launch_dummy_health_check_server(
            HOST, 0, True, mount_metrics=mount
        )
    routes = {route.path for route in config.call_args.args[0].routes}
    assert ("/metrics" in routes) == mount
    assert {"/health", "/health_generate", "/ping"} <= routes
    timer.assert_called_once()
    threading.Thread.return_value.start.assert_called_once()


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

    # The default must still match the keyword-only signature of older extensions.
    ext = Mock()
    rust_config._build_metrics_config(ext)
    ext.MetricsConfig.assert_called_once()
    assert not ext.MetricsConfig.call_args.args
    kwargs = ext.MetricsConfig.call_args.kwargs
    if port is None:
        assert kwargs.keys() == {
            "multiproc_dir",
            "labels",
            "priority_label",
            "bucket_time_to_first_token",
            "bucket_inter_token_latency",
            "bucket_e2e_request_latency",
            "bucket_prompt_tokens",
            "bucket_generation_tokens",
        }
    else:
        assert kwargs["mount_metrics_route"] is False


@pytest.mark.parametrize("rust, port", [(False, 8998), (True, 9090)])
def test_valid_dedicated_port(parser, rust, port):
    # The default bootstrap port is free when disaggregation is disabled.
    with envs.SGLANG_RUST_SERVER.override(rust):
        args = _resolve(parser, "--enable-metrics", "--metrics-server-port", str(port))
    assert args.metrics_server_port == port


@pytest.mark.parametrize("backend", ["mooncake", "mooncake_tcp"])
@pytest.mark.parametrize(
    "server_class", [CommonKVBootstrapServer, BaseKVBootstrapServer]
)
def test_rust_prefill_uses_only_the_local_bootstrap_port(parser, backend, server_class):
    options = [
        "--enable-metrics",
        "--metrics-server-port",
        "8998",
        "--port",
        "31000",
        "--disaggregation-mode",
        "prefill",
        "--disaggregation-transfer-backend",
        backend,
    ]
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        patch(
            "sglang.srt.managers.disagg_service.get_kv_class", return_value=server_class
        ),
    ):
        if server_class is CommonKVBootstrapServer:
            assert _resolve(parser, *options).metrics_server_port == 8998
        else:
            with pytest.raises(
                ValueError, match="differ from --disaggregation-bootstrap-port"
            ):
                _resolve(parser, *options)


def test_decode_can_reuse_remote_bootstrap_port(parser):
    options = [
        "--enable-metrics",
        "--metrics-server-port",
        "8998",
        "--disaggregation-mode",
        "decode",
    ]
    args = _resolve(parser, *options)
    assert args.metrics_server_port == args.disaggregation_bootstrap_port == 8998
    with pytest.raises(ValueError, match="differ from --disaggregation-bootstrap-port"):
        _resolve(parser, *options, "--enable-pd-role-switch")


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
            ["--enable-metrics", "--nnodes", "2", "--dist-init-addr", "127.0.0.1:9090"],
            "differ from --dist-init-addr port",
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


@pytest.mark.parametrize("rust", [False, True])
@pytest.mark.parametrize(
    "port, name",
    [
        (29500, "dist_init_port"),
        (29501, "port_base"),
        (29502, "detokenizer_port"),
        (29503, "rpc_port"),
        (29504, "metrics_port"),
        (29505, "scheduler_input_port"),
        (29506, "load_collector_port"),
        (29507, "scheduler_input_port[0]"),
        (29508, "scheduler_input_port[1]"),
    ],
)
def test_internal_tcp_ports_including_rust_worker_offsets(rust, port, name):
    args = ServerArgs(
        model_path="dummy",
        dp_size=2,
        nnodes=2,
        dist_init_addr="127.0.0.1:29500",
        enable_metrics=True,
        metrics_server_port=port,
    )
    with (
        envs.SGLANG_RUST_SERVER.override(rust),
        patch("sglang.srt.server_args.wait_port_available") as wait,
    ):
        if not rust and port in (29507, 29508):
            # Only the Rust frontend reserves fixed per-rank scheduler ports.
            PortArgs.init_new(args)
            return
        with pytest.raises(ValueError, match="collides with internal") as error:
            PortArgs.init_new(args)
        assert f"internal {name} ({port})" in str(error.value)
        wait.assert_not_called()


def test_ipc_allocator_rejects_explicit_nccl_collision():
    args = ServerArgs(
        model_path="dummy",
        enable_metrics=True,
        nccl_port=29510,
        metrics_server_port=29510,
    )
    with pytest.raises(ValueError, match="collides with nccl_port"):
        PortArgs.init_new(args)


def test_unset_port_preserves_ipc_and_dp_addresses():
    ipc = PortArgs.init_new(
        ServerArgs(model_path="dummy", enable_metrics=True, nccl_port=29510)
    )
    assert ipc.nccl_port == 29510
    assert ipc.metrics_ipc_name.startswith("ipc://")

    args = ServerArgs(
        model_path="dummy",
        enable_metrics=True,
        dp_size=2,
        nnodes=2,
        dist_init_addr="127.0.0.1:29500",
    )
    with patch("sglang.srt.server_args.wait_port_available"):
        dp = PortArgs.init_new(args)
    assert dp.metrics_ipc_name == "tcp://127.0.0.1:29504"
    assert dp.scheduler_input_ipc_name == "tcp://127.0.0.1:29505"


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
def scheduler(monkeypatch):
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
    return init


def _free_ipv4_port():
    # Probe the same address family as the listener, even on IPv6-first hosts.
    with try_bind_socket(HOST, 0, reuse_addr=False) as sock:
        return sock.getsockname()[1]


@pytest.fixture
def reservations(monkeypatch):
    # Hold a reference so dropping the last reference cannot mask a missed close.
    sockets = []

    def reserve(host, port):
        sock = server_utils.reserve_metrics_socket(host, port)
        sockets.append(sock)
        return sock

    monkeypatch.setattr(engine, "reserve_metrics_socket", reserve)
    yield sockets
    for sock in sockets:
        sock.close()


@pytest.fixture
def launch(scheduler):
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


@pytest.mark.parametrize(
    "port, grpc_port, kind",
    [(30001, None, "HTTP"), (30001, 50051, "HTTP"), (50052, 50051, "gRPC")],
)
def test_rust_offset_conflict_precedes_allocation(launch, port, grpc_port, kind):
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        patch.object(engine, "reserve_metrics_socket") as reserve,
        patch.object(PortArgs, "init_new") as allocate,
        pytest.raises(ValueError, match=f"Rust {kind} listener"),
    ):
        launch(port, grpc_port=grpc_port, tp_size=2, attn_dp_size=2)
    reserve.assert_not_called()
    allocate.assert_not_called()
    engine.Engine._launch_scheduler_processes.assert_not_called()


def test_unset_port_on_rust_dp_leader(launch, reservations):
    with (
        envs.SGLANG_RUST_SERVER.override(True),
        patch("sglang.srt.server_args.wait_port_available"),
    ):
        init = launch(None, grpc_port=50051, tp_size=2, attn_dp_size=2)
    assert init.reserved_metrics_socket is None
    assert not reservations


def test_offline_engine_releases_reservation_after_allocation(scheduler, reservations):
    port = _free_ipv4_port()
    allocate = PortArgs.init_new

    def check_reservation(args):
        (sock,) = reservations
        assert sock.getsockname() == (HOST, port)
        assert not sock.get_inheritable()
        assert not is_free_ipv4_port(port)
        with pytest.raises(ConnectionRefusedError):
            socket.create_connection((HOST, port), timeout=2)
        engine.Engine._launch_scheduler_processes.assert_not_called()
        return allocate(args)

    with (
        patch.object(PortArgs, "init_new", side_effect=check_reservation) as ports,
        patch.object(engine.atexit, "register"),
        patch.object(
            engine.Engine,
            "init_tokenizer_manager_func",
            return_value=(MagicMock(), None),
        ),
        patch.object(engine.Engine, "_ensure_event_loop"),
        patch.object(engine.zmq, "Context"),
        patch.object(engine, "get_zmq_socket"),
    ):
        api = engine.Engine(
            model_path="dummy", host=HOST, enable_metrics=True, metrics_server_port=port
        )
    ports.assert_called_once()
    engine.Engine._launch_scheduler_processes.assert_called_once()
    assert api._scheduler_init_result is scheduler
    assert scheduler.reserved_metrics_socket is None
    assert reservations[0].fileno() == -1
    try_bind_socket(HOST, port, reuse_addr=False).close()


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
def test_startup_failure_releases_socket(launch, failure, reservations):
    port = _free_ipv4_port()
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
    (sock,) = reservations
    assert sock.fileno() == -1
    try_bind_socket(HOST, port, reuse_addr=False).close()


def test_explicit_dist_address_supersedes_nccl_port(launch, parser):
    port = _free_ipv4_port()
    address = f"{HOST}:{29500 if port != 29500 else 29501}"
    options = [
        "--enable-metrics",
        "--metrics-server-port",
        str(port),
        "--nccl-port",
        str(port),
        "--dist-init-addr",
        address,
    ]
    args = _resolve(parser, *options)
    init = launch(
        port, dist_init_addr=address, nccl_port=port, port_args=PortArgs.init_new(args)
    )
    with init.reserved_metrics_socket as sock:
        assert sock.getsockname()[1] == port
    # The local DP controller still reserves one NCCL port per replica.
    with pytest.raises(ValueError, match="differ from --nccl-port"):
        _resolve(parser, *options, "--dp-size", "2")


def test_external_rendezvous_does_not_use_allocated_nccl_port(launch, parser):
    port = _free_ipv4_port()
    with envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.override("env://"):
        args = _resolve(
            parser,
            "--enable-metrics",
            "--metrics-server-port",
            str(port),
            "--nccl-port",
            str(port),
        )
        init = launch(port, port_args=PortArgs.init_new(args))
    with init.reserved_metrics_socket as sock:
        assert sock.getsockname()[1] == port


@pytest.mark.parametrize(
    "frontend, expected",
    [
        ("single", ["api"]),
        ("workers", ["workers", "unlink", "clear"]),
        ("rust", ["sidecar start", "wait", "sidecar stop"]),
    ],
)
@pytest.mark.parametrize("dedicated", [False, True])
def test_leader_handoff_and_shutdown(
    scheduler, reservations, frontend, expected, dedicated
):
    port = _free_ipv4_port() if dedicated else None
    args = ServerArgs(
        model_path="dummy",
        host=HOST,
        node_rank=1,
        nnodes=2,
        tp_size=2,
        dist_init_addr="127.0.0.1:29500",
        enable_metrics=True,
        metrics_server_port=port,
        tokenizer_worker_num=2 if frontend == "workers" else 1,
    )
    events = []

    def record(event):
        if dedicated:
            (sock,) = reservations
            assert sock is scheduler.reserved_metrics_socket
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        events.append(event)

    @contextmanager
    def listen(host, port, *, reserved_socket):
        with server_utils.dedicated_metrics_server(
            host, port, reserved_socket=reserved_socket
        ) as handle:
            record("metrics start")
            yield handle
        assert not handle.thread.is_alive()
        events.append("metrics stop")

    @contextmanager
    def sidecar(hosts_listener):
        assert hosts_listener
        record("sidecar start")
        yield
        record("sidecar stop")

    def promote(server_args):
        declare_resolution(server_args, "normalize", node_rank=0)

    tokenizer = MagicMock()
    tokenizer.socket_mapping.clear_all_sockets.side_effect = lambda: record("clear")
    scheduler.block_until_scheduler_exits = lambda: record("wait")
    with (
        envs.SGLANG_RUST_SERVER.override(frontend == "rust"),
        patch.object(engine, "current_platform") as platform,
        patch.object(engine, "MultiTokenizerRouter", return_value=tokenizer),
        patch.object(http_server, "app", FastAPI()),
        patch.object(http_server, "_global_state", None),
        patch.object(http_server, "set_uvicorn_logging_configs"),
        patch.dict(http_server.uvicorn.config.LOGGING_CONFIG["loggers"]),
        patch.object(http_server, "write_data_for_multi_tokenizer") as shm,
        patch.object(http_server, "unlink_pushed_counts"),
        patch.object(
            http_server.uvicorn.Server, "run", side_effect=lambda **kw: record("api")
        ),
        patch.object(
            http_server,
            "_run_uvicorn_workers",
            side_effect=lambda *a, **kw: record("workers"),
        ),
        patch.object(http_server, "rust_server_sidecar", sidecar),
        patch.object(http_server, "dedicated_metrics_server", wraps=listen) as serve,
    ):
        platform.prepare_launch.side_effect = promote
        shm.return_value.unlink.side_effect = lambda: record("unlink")
        http_server.launch_server(
            args, init_tokenizer_manager_func=lambda *_: (tokenizer, None)
        )
    if dedicated:
        assert events == ["metrics start", *expected, "metrics stop"]
        (sock,) = reservations
        serve.assert_called_once_with(HOST, port, reserved_socket=sock)
        assert sock.fileno() == -1
        try_bind_socket(HOST, port, reuse_addr=False).close()
    else:
        assert events == expected
        assert not reservations
        assert scheduler.reserved_metrics_socket is None
        serve.assert_not_called()


def test_promoted_leader_binds_when_custom_engine_returns_no_reservation():
    port = _free_ipv4_port()
    args = ServerArgs(
        model_path="dummy",
        host=HOST,
        node_rank=1,
        nnodes=2,
        tp_size=2,
        enable_metrics=True,
        metrics_server_port=port,
    )
    args.resolve_once()
    declare_resolution(args, "normalize", node_rank=0)
    publish(args, role="tokenizer")
    init = engine.SchedulerInitResult(scheduler_infos=[{}])
    custom = Mock()
    custom._launch_subprocesses.return_value = (Mock(), None, None, init, None, [])

    def scrape(**kwargs):
        response = httpx.get(f"http://{HOST}:{port}/metrics", trust_env=False)
        assert response.status_code == 200

    with (
        patch.object(http_server, "app", FastAPI()),
        patch.object(http_server, "_global_state", None),
        patch.object(http_server, "set_uvicorn_logging_configs"),
        patch.object(http_server.uvicorn.Server, "run", side_effect=scrape) as run,
    ):
        http_server.launch_server(args, engine_class=custom)
    run.assert_called_once()
    try_bind_socket(HOST, port, listen=True).close()


@pytest.mark.parametrize(
    "block, rust, dedicated",
    [
        (False, False, True),
        (True, False, True),
        (True, True, True),
        (True, True, False),
    ],
)
def test_follower_handoff(launch, reservations, block, rust, dedicated):
    port = _free_ipv4_port() if dedicated else None

    def wait_for_exit(init, procs, instance_id, hosts_listener):
        assert hosts_listener == rust
        if dedicated:
            (sock,) = reservations
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)

    wait = engine._block_until_follower_schedulers_exit
    wait.side_effect = wait_for_exit
    with (
        envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.override(block),
        envs.SGLANG_RUST_SERVER.override(rust),
        patch("sglang.srt.server_args.wait_port_available"),
        patch.object(engine, "launch_dummy_health_check_server") as dummy,
        patch.object(
            engine,
            "dedicated_metrics_server",
            wraps=server_utils.dedicated_metrics_server,
        ) as serve,
    ):
        init = launch(
            port,
            nnodes=2,
            node_rank=1,
            tp_size=2,
            attn_dp_size=2 if rust else 1,
            dist_init_addr="127.0.0.1:29500",
        )
    assert init.reserved_metrics_socket is None
    assert wait.call_count == int(block)
    if block and not rust:
        dummy.assert_called_once_with(HOST, 30000, True, mount_metrics=False)
    else:
        dummy.assert_not_called()
    if block and dedicated:
        serve.assert_called_once_with(HOST, port, reserved_socket=reservations[0])
    else:
        serve.assert_not_called()
    if dedicated:
        (sock,) = reservations
        assert sock.fileno() == -1
        try_bind_socket(HOST, port, reuse_addr=False).close()
    else:
        assert not reservations


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
