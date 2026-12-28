import asyncio
import errno
import os
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import anyio
import httpx
from parameterized import parameterized

from sglang.srt.entrypoints import engine, server_utils
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.network import get_free_port_below_ephemeral, try_bind_socket
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import leader_forwarding
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class StreamingTarget(socketserver.BaseRequestHandler):
    def handle(self):
        request = b""
        while data := self.request.recv(4096):
            request += data
        self.request.sendall(b"port-%d:" % self.server.server_address[1])
        for index in range(3):
            self.request.sendall(b"chunk-%d:" % index + request)


class TestLeaderForwarding(unittest.TestCase):
    def test_serving_failure_signals_worker_before_context_exit(self):
        signalled = threading.Event()

        async def fail_serve(listener, handler):
            await anyio.sleep(0)
            raise OSError(errno.EMFILE, "Too many open files")

        with (
            patch.object(leader_forwarding.SocketListener, "serve", fail_serve),
            patch.object(
                leader_forwarding.os, "kill", side_effect=lambda *_: signalled.set()
            ) as kill,
            self.assertLogs(leader_forwarding.logger, level="ERROR") as logs,
            self.assertRaisesRegex(Exception, "unhandled errors in a TaskGroup"),
        ):
            with leader_forwarding._forward_ports("127.0.0.1", "127.0.0.2", [0]):
                self.assertTrue(signalled.wait(5))
                kill.assert_called_once_with(os.getpid(), signal.SIGQUIT)
        self.assertIn("Too many open files", "\n".join(logs.output))

    def test_streaming_half_close_and_listener_cleanup(self):
        with ExitStack() as stack:
            ports = []
            for _ in range(2):
                target = stack.enter_context(
                    socketserver.ThreadingTCPServer(("127.0.0.2", 0), StreamingTarget)
                )
                thread = threading.Thread(target=target.serve_forever, daemon=True)
                thread.start()
                stack.callback(thread.join)
                stack.callback(target.shutdown)
                ports.append(target.server_address[1])
            with (
                patch.object(leader_forwarding.os, "kill") as kill,
                leader_forwarding._forward_ports("127.0.0.1", "127.0.0.2", ports),
            ):
                for port in ports:
                    with socket.create_connection(
                        ("127.0.0.1", port), timeout=5
                    ) as client:
                        client.sendall(b"request")
                        client.shutdown(socket.SHUT_WR)
                        response = b""
                        while data := client.recv(4096):
                            response += data
                    self.assertEqual(
                        response,
                        b"port-%d:" % port
                        + b"".join(b"chunk-%d:request" % index for index in range(3)),
                    )
            kill.assert_not_called()
            for port in ports:
                with self.assertRaises(ConnectionRefusedError):
                    socket.create_connection(("127.0.0.1", port), timeout=5)

    def test_failed_connection_keeps_listener_serving(self):
        """An unexpected per-connection error is logged and does not stop serving."""
        forward = leader_forwarding._forward_connection_inner
        calls = []

        async def fail_first(target_host, port, client):
            calls.append(port)
            if len(calls) == 1:
                async with client:
                    raise RuntimeError("handler is closed")
            await forward(target_host, port, client)

        with socketserver.ThreadingTCPServer(
            ("127.0.0.2", 0), StreamingTarget
        ) as target:
            thread = threading.Thread(target=target.serve_forever, daemon=True)
            thread.start()
            port = target.server_address[1]
            try:
                with (
                    patch.object(
                        leader_forwarding, "_forward_connection_inner", fail_first
                    ),
                    patch.object(leader_forwarding.os, "kill") as kill,
                    self.assertLogs(leader_forwarding.logger, "WARNING") as logs,
                    leader_forwarding._forward_ports("127.0.0.1", "127.0.0.2", [port]),
                ):
                    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                        self.assertEqual(c.recv(4096), b"")
                    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                        c.sendall(b"request")
                        c.shutdown(socket.SHUT_WR)
                        response = b""
                        while data := c.recv(4096):
                            response += data
                    self.assertTrue(response.startswith(b"port-%d:" % port))
                kill.assert_not_called()
                self.assertIn("RuntimeError: handler is closed", "\n".join(logs.output))
            finally:
                target.shutdown()
                thread.join()

    def test_client_reset_keeps_listener_serving(self):
        """A client that resets its connection must not shut the worker down."""
        for loop in ("asyncio", "uvloop"):
            with self.subTest(loop=loop):
                if loop == "uvloop":
                    try:
                        import uvloop
                    except ImportError:
                        self.skipTest("uvloop is not installed")
                    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
                    self.addCleanup(asyncio.set_event_loop_policy, None)
                self._reset_then_serve()

    def _reset_then_serve(self):
        client_reset = threading.Event()

        class RespondAfterReset(socketserver.BaseRequestHandler):
            def handle(self):
                request = b""
                while data := self.request.recv(4096):
                    request += data
                if request == b"reset":
                    # Answer only after the client is gone, so the leader forwarder
                    # writes and half-closes toward a reset socket.
                    client_reset.wait(5)
                self.request.sendall(b"response:" + request)

        with socketserver.ThreadingTCPServer(
            ("127.0.0.2", 0), RespondAfterReset
        ) as target:
            thread = threading.Thread(target=target.serve_forever, daemon=True)
            thread.start()
            port = target.server_address[1]
            try:
                with (
                    patch.object(leader_forwarding.os, "kill") as kill,
                    leader_forwarding._forward_ports("127.0.0.1", "127.0.0.2", [port]),
                ):
                    client = socket.create_connection(("127.0.0.1", port), timeout=5)
                    client.sendall(b"reset")
                    client.shutdown(socket.SHUT_WR)
                    client.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                    client.close()
                    client_reset.set()
                    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                        c.sendall(b"healthy")
                        c.shutdown(socket.SHUT_WR)
                        response = b""
                        while data := c.recv(4096):
                            response += data
                    self.assertEqual(response, b"response:healthy")
                kill.assert_not_called()
            finally:
                target.shutdown()
                thread.join()

    def test_unready_target_rejects_connection_then_accepts_retry(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.2", 0))
            probe.settimeout(5)
            port = probe.getsockname()[1]
            with leader_forwarding._forward_ports("127.0.0.1", "127.0.0.2", [port]):
                with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
                    self.assertEqual(client.recv(4096), b"")
                probe.listen()
                with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
                    upstream, _ = probe.accept()
                    with upstream:
                        upstream.sendall(b"ready")
                        self.assertEqual(client.recv(4096), b"ready")

    def test_shutdown_closes_an_active_connection(self):
        accepted = threading.Event()

        class IdleTarget(socketserver.BaseRequestHandler):
            def handle(self):
                accepted.set()
                while self.request.recv(4096):
                    pass

        with socketserver.ThreadingTCPServer(("127.0.0.2", 0), IdleTarget) as target:
            thread = threading.Thread(target=target.serve_forever, daemon=True)
            thread.start()
            port = target.server_address[1]
            try:
                with self.assertRaisesRegex(RuntimeError, "scheduler failed"):
                    with leader_forwarding._forward_ports(
                        "127.0.0.1", "127.0.0.2", [port]
                    ):
                        client = socket.create_connection(
                            ("127.0.0.1", port), timeout=5
                        )
                        self.addCleanup(client.close)
                        self.assertTrue(accepted.wait(5))
                        raise RuntimeError("scheduler failed")
                self.assertEqual(client.recv(4096), b"")
            finally:
                target.shutdown()
                thread.join()

    def test_bind_failure_releases_already_started_listeners(self):
        with socket.socket() as occupied, socket.socket() as probe:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            probe.bind(("127.0.0.1", 0))
            first_port = probe.getsockname()[1]
            probe.close()
            with self.assertRaisesRegex(
                OSError, f"Could not bind port {occupied.getsockname()[1]}"
            ):
                with leader_forwarding._forward_ports(
                    "127.0.0.1", "127.0.0.2", [first_port, occupied.getsockname()[1]]
                ):
                    self.fail("bind failure must propagate")
            with socket.socket() as reusable:
                reusable.bind(("127.0.0.1", first_port))

    def test_only_moved_input_leader_forwards_role_ports(self):
        for initial, final, mode, switch, enabled, expected in (
            (0, 1, "null", False, True, [30000]),
            (0, 1, "prefill", False, True, [30000, 8998]),
            (0, 1, "decode", False, True, [30000]),
            (0, 1, "decode", True, True, [30000, 8998]),
            (0, 0, "prefill", False, True, []),
            (1, 0, "prefill", False, True, []),
            (1, 1, "prefill", False, True, []),
            (0, 1, "prefill", False, False, []),
        ):
            with self.subTest(
                initial=initial, final=final, mode=mode, switch=switch, enabled=enabled
            ):
                args = SimpleNamespace(node_rank=initial)
                cfg = SimpleNamespace(
                    node_rank=final,
                    nnodes=2,
                    tpu_node_normalization=enabled,
                    host="0.0.0.0",
                    port=30000,
                    dist_init_addr="normalized:29500",
                    disaggregation_mode=mode,
                    enable_pd_role_switch=switch,
                    disaggregation_bootstrap_port=8998,
                    enable_metrics=True,
                    metrics_server_port=None,
                )
                with (
                    patch.object(leader_forwarding, "resolving_view", return_value=cfg),
                    patch.object(leader_forwarding, "_forward_ports") as forward,
                ):
                    with leader_forwarding.forward_normalized_leader(args) as active:
                        self.assertEqual(active, bool(expected))
                    if expected:
                        forward.assert_called_once_with(
                            "0.0.0.0", "normalized", expected
                        )
                        forward.return_value.__exit__.assert_called_once()
                    else:
                        forward.assert_not_called()

    def _metrics_follower(self, port, metrics_port):
        return SimpleNamespace(
            node_rank=1,
            nnodes=2,
            tpu_node_normalization=True,
            host="127.0.0.2",
            port=port,
            dist_init_addr="127.0.0.1:29500",
            disaggregation_mode="null",
            enable_pd_role_switch=False,
            enable_metrics=True,
            metrics_server_port=metrics_port,
        )

    @parameterized.expand([(True, [30000, 9090]), (False, [30000])])
    def test_decode_forwards_only_enabled_ports(self, enabled, expected):
        with (
            get_context().override_server_args(
                node_rank=1,
                nnodes=2,
                tpu_node_normalization=True,
                host="127.0.0.2",
                dist_init_addr="127.0.0.1:29500",
                disaggregation_mode="decode",
                enable_metrics=enabled,
                metrics_server_port=9090,
            ) as args,
            patch.object(leader_forwarding, "_forward_ports") as forward,
            leader_forwarding.forward_normalized_leader(args) as active,
        ):
            self.assertTrue(active)
            forward.assert_called_once_with("127.0.0.2", "127.0.0.1", expected)

    @parameterized.expand([("decode", False), ("decode", True), ("null", True)])
    def test_moved_leader_forwards_scrapes(self, mode, reserved):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": directory}),
            server_utils.dedicated_metrics_server("127.0.0.1", 0) as leader,
            server_utils.reserve_metrics_socket("127.0.0.2", leader.port)
            if reserved
            else nullcontext() as sock,
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from prometheus_client import Counter; Counter('leader_requests', 'Requests').inc(7)",
                ],
                check=True,
            )
            fd = sock.fileno() if reserved else None
            with (
                get_context().override_server_args(
                    device="tpu",
                    node_rank=1,
                    nnodes=2,
                    tpu_node_normalization=True,
                    host="127.0.0.2",
                    # The API bind must not take the unreserved scrape port.
                    port=get_free_port_below_ephemeral(),
                    dist_init_addr="127.0.0.1:29500",
                    disaggregation_mode=mode,
                    enable_metrics=True,
                    metrics_server_port=leader.port,
                ) as args,
                patch.object(engine, "current_platform", TpuSRTPlatform()),
                patch.object(engine.envs.SGLANG_RUST_SERVER, "get", return_value=False),
                patch.object(engine, "dedicated_metrics_server") as local,
                engine.Engine._worker_serving_listener(
                    args, reserved_metrics_socket=sock
                ),
                httpx.Client(
                    base_url=f"http://127.0.0.2:{leader.port}", trust_env=False
                ) as client,
            ):
                if reserved:
                    self.assertEqual(sock.fileno(), fd)
                    self.assertEqual(
                        sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN), 1
                    )
                response = client.get("/metrics")
                self.assertEqual(response.status_code, 200)
                self.assertIn("leader_requests_total 7.0", response.text)
                self.assertEqual(client.get("/generate").status_code, 404)
                self.assertEqual(client.get("/metrics/").status_code, 404)
                local.assert_not_called()
            if reserved:
                self.assertEqual(sock.fileno(), -1)
            try_bind_socket("127.0.0.2", leader.port, listen=True).close()

    def test_metrics_socket_ownership_on_decline_and_bind_failure(self):
        with (
            try_bind_socket("127.0.0.2", 0, listen=True) as busy,
            server_utils.reserve_metrics_socket("127.0.0.2", 0) as sock,
        ):
            cfg = self._metrics_follower(busy.getsockname()[1], sock.getsockname()[1])
            with patch.object(leader_forwarding, "resolving_view", return_value=cfg):
                with leader_forwarding.forward_normalized_leader(
                    SimpleNamespace(node_rank=1), reserved_metrics_socket=sock
                ) as active:
                    self.assertFalse(active)
                self.assertNotEqual(sock.fileno(), -1)
                with self.assertRaises(OSError):
                    with leader_forwarding.forward_normalized_leader(
                        SimpleNamespace(node_rank=0), reserved_metrics_socket=sock
                    ):
                        self.fail("expected a busy API port")
                self.assertEqual(sock.fileno(), -1)
                try_bind_socket(
                    cfg.host, cfg.metrics_server_port, reuse_addr=False
                ).close()

    @parameterized.expand([(False,), (True,)])
    def test_engine_listener_ownership_and_failure_cleanup(self, dedicated):
        for device, moved, rust in (
            ("tpu", True, False),
            ("tpu", False, False),
            ("cuda", False, False),
            ("tpu", True, True),
        ):
            for fail in (False, True):
                with self.subTest(device=device, moved=moved, rust=rust, fail=fail):
                    forward = Mock()

                    @contextmanager
                    def forwarding(args, *, reserved_metrics_socket=None):
                        forward("start")
                        try:
                            yield moved
                        finally:
                            forward("stop")

                    with (
                        get_context().override_server_args(
                            device=device,
                            host="127.0.0.1",
                            enable_metrics=dedicated,
                            metrics_server_port=9090 if dedicated else None,
                        ),
                        patch.object(engine, "current_platform", TpuSRTPlatform()),
                        patch.object(engine, "dedicated_metrics_server") as metrics,
                        patch.object(
                            engine.envs.SGLANG_RUST_SERVER, "get", return_value=rust
                        ),
                        patch.object(
                            engine, "node_hosts_rust_server", return_value=rust
                        ),
                        patch.object(
                            leader_forwarding, "forward_normalized_leader", forwarding
                        ),
                        patch.object(
                            engine, "launch_dummy_health_check_server"
                        ) as dummy,
                    ):
                        with ExitStack() as stack:
                            if fail:
                                stack.enter_context(
                                    self.assertRaisesRegex(
                                        RuntimeError, "scheduler failed"
                                    )
                                )
                            stack.enter_context(
                                engine.Engine._worker_serving_listener(object())
                            )
                            if dedicated and (rust or not moved):
                                metrics.return_value.__enter__.assert_called_once()
                                metrics.return_value.__exit__.assert_not_called()
                            if fail:
                                raise RuntimeError("scheduler failed")
                        if rust or moved:
                            dummy.assert_not_called()
                        else:
                            dummy.assert_called_once_with(
                                "127.0.0.1",
                                30000,
                                dedicated,
                                mount_metrics=not dedicated,
                            )
                        if dedicated and (rust or not moved):
                            metrics.assert_called_once_with(
                                "127.0.0.1", 9090, reserved_socket=None
                            )
                            metrics.return_value.__exit__.assert_called_once()
                        else:
                            metrics.assert_not_called()
                        self.assertEqual(
                            forward.call_count, 2 if device == "tpu" and not rust else 0
                        )


if __name__ == "__main__":
    unittest.main()
