"""CPU tests for the SRTPlatform launch hooks, driven through the Engine and
RayEngine launch paths with a fake (non-GPU) platform."""

import importlib
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from parameterized import parameterized

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.entrypoints import engine, http_server
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakePlatform(SRTPlatform):
    """Answers every launch hook the way a non-GPU vendor plugin would."""

    def __init__(self, *, owns_follower_port=False):
        self.events = []
        self.owns_follower_port = owns_follower_port
        self.actor_args = SimpleNamespace(tag="replaced")

    def prepare_launch(self, server_args):
        self.events.append("prepare_launch")
        declare_resolution(
            server_args, "fake.normalize", node_rank=1, dist_init_addr="b:29500"
        )

    @contextmanager
    def _serve_follower_port(self):
        self.events.append("enter")
        try:
            yield self.owns_follower_port
        finally:
            self.events.append("exit")

    def get_follower_serving_context(
        self, server_args, *, reserved_metrics_socket=None
    ):
        self.metrics_socket = reserved_metrics_socket
        return self._serve_follower_port()

    def get_ray_device_key(self):
        return "NPU"

    def get_ray_actor_options(self, server_args):
        return {"runtime_env": {"env_vars": {"FAKE_TAG": server_args.tag}}}

    def prepare_ray_launch(self, server_args, *, nnodes):
        self.events.append(("prepare_ray_launch", server_args.tag, nnodes))
        return self.actor_args, 2

    def get_ray_bundle_order(self, placement_group, nnodes):
        return [1, 0], "10.0.0.2"


def _publish(test, **fields):
    override = get_context().override_server_args(**fields)
    override.install()
    test.addCleanup(override.restore)


class TestDefaults(CustomTestCase):
    def test_defaults_keep_the_in_tree_launch(self):
        platform = SRTPlatform()
        args = SimpleNamespace()
        self.assertIsNone(platform.prepare_launch(args))
        with platform.get_follower_serving_context(args) as owns_port:
            self.assertFalse(owns_port)
        self.assertEqual(platform.get_ray_device_key(), "GPU")
        self.assertEqual(platform.get_ray_actor_options(args), {})
        self.assertEqual(platform.prepare_ray_launch(args, nnodes=3), (args, 3))
        self.assertIsNone(platform.get_ray_bundle_order(object(), 3))


class TestEngineLaunchHooks(CustomTestCase):
    def setUp(self):
        _publish(self, device="cpu", nnodes=2, node_rank=1)
        enter_scope(self, patch.object(engine.envs.SGLANG_RUST_SERVER, "get"))
        self.rust = enter_scope(
            self, patch.object(engine, "node_hosts_rust_server", return_value=False)
        )
        self.dummy = enter_scope(
            self, patch.object(engine, "launch_dummy_health_check_server")
        )

    def _listen(self, platform, *, fail=False):
        with patch.object(engine, "current_platform", platform):
            try:
                with engine.Engine._worker_serving_listener(object()):
                    if fail:
                        raise RuntimeError("scheduler failed")
            except RuntimeError:
                self.assertTrue(fail)

    def test_follower_port_owned_by_the_platform_skips_the_dummy_server(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                platform = _FakePlatform(owns_follower_port=True)
                self._listen(platform, fail=fail)
                self.assertEqual(platform.events, ["enter", "exit"])
                self.dummy.assert_not_called()

    def test_platform_receives_metrics_socket_instead_of_starting_a_second_listener(
        self,
    ):
        platform = _FakePlatform(owns_follower_port=True)
        sock = object()
        with (
            get_context().override_server_args(
                enable_metrics=True, metrics_server_port=9090
            ),
            patch.object(engine, "current_platform", platform),
            patch.object(engine, "dedicated_metrics_server") as metrics,
            engine.Engine._worker_serving_listener(
                object(), reserved_metrics_socket=sock
            ),
        ):
            self.assertIs(platform.metrics_socket, sock)
            self.dummy.assert_not_called()
            metrics.assert_not_called()
        self.assertEqual(platform.events, ["enter", "exit"])

    def test_rust_follower_keeps_local_metrics(self):
        self.rust.return_value = True
        platform = _FakePlatform(owns_follower_port=True)
        with (
            get_context().override_server_args(
                enable_metrics=True, metrics_server_port=9090
            ),
            patch.object(engine, "dedicated_metrics_server") as metrics,
        ):
            self._listen(platform, fail=True)
            metrics.assert_called_once()
            metrics.return_value.__exit__.assert_called_once()
        self.assertEqual(platform.events, [])
        self.dummy.assert_not_called()

    def test_follower_port_left_to_core_binds_the_dummy_server(self):
        for platform in (SRTPlatform(), _FakePlatform(owns_follower_port=False)):
            with self.subTest(platform=type(platform).__name__):
                self.dummy.reset_mock()
                self._listen(platform)
                self.dummy.assert_called_once()

    def test_rust_listener_keeps_the_port_from_the_platform(self):
        platform = _FakePlatform(owns_follower_port=True)
        with patch.object(engine.envs.SGLANG_RUST_SERVER, "get", return_value=True):
            self.rust.return_value = True
            self._listen(platform)
        self.assertEqual(platform.events, [])
        self.dummy.assert_not_called()

    def test_prepare_launch_declarations_reach_the_published_config(self):
        class ReachedSchedulerLaunch(Exception):
            pass

        def launch(*_args, **_kwargs):
            self.assertEqual(engine.get_parallel().node_rank, 1)
            self.assertEqual(engine.get_parallel().dist_init_addr, "b:29500")
            raise ReachedSchedulerLaunch

        args = ServerArgs(
            model_path="dummy", device="cpu", nnodes=2, dist_init_addr="a:29500"
        )
        platform = _FakePlatform()
        with (
            patch.object(engine, "current_platform", platform),
            patch.object(ServerArgs, "resolve_once"),
            patch.object(ServerArgs, "check_server_args"),
            patch.object(engine, "configure_logger"),
            patch.object(engine, "_set_envs_and_config"),
            patch.object(engine, "load_plugins"),
            patch.object(engine.PortArgs, "init_new"),
            patch.object(
                engine.Engine, "_launch_scheduler_processes", side_effect=launch
            ),
            self.assertRaises(ReachedSchedulerLaunch),
        ):
            engine.Engine._launch_subprocesses(args, None, None, None)
        self.assertEqual(platform.events, ["prepare_launch"])


def _stub_ray_modules():
    ray = ModuleType("ray")
    ray.remote = lambda obj: obj
    ray.get = lambda refs: refs
    ray.util = ModuleType("ray.util")
    ray.util.get_current_placement_group = lambda: None
    placement = ModuleType("ray.util.placement_group")
    placement.PlacementGroup = object
    placement.placement_group = None
    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.PlacementGroupSchedulingStrategy = object
    return {
        "ray": ray,
        "ray.util": ray.util,
        "ray.util.placement_group": placement,
        "ray.util.scheduling_strategies": strategies,
    }


class TestRayLaunchHooks(CustomTestCase):
    def setUp(self):
        # CPU CI has no ray; import the Ray engine against stubs for this test.
        srt_package = importlib.import_module("sglang.srt")
        enter_scope(self, patch.dict("sys.modules", _stub_ray_modules()))
        enter_scope(self, patch.dict(vars(srt_package)))
        self.ray_engine = importlib.import_module("sglang.srt.ray.engine")
        _publish(self, device="cpu", use_ray=True, tp_size=4, nnodes=2)

    @parameterized.expand([(False,), (True,)])
    def test_ray_launcher_closes_metrics_reservation(self, fail):
        # Cover injected engine results without enabling this option for Ray.
        ray_http = importlib.import_module("sglang.srt.ray.http_server")
        sock = engine.reserve_metrics_socket("127.0.0.1", 0)
        self.addCleanup(sock.close)
        init = engine.SchedulerInitResult(
            scheduler_infos=[{}], reserved_metrics_socket=sock
        )
        with (
            patch.object(http_server, "_reserve_http_socket", return_value=None),
            patch.object(
                self.ray_engine.RayEngine,
                "_launch_subprocesses",
                return_value=(None, None, None, init, None, []),
            ),
            patch.object(
                http_server,
                "_setup_and_run_http_server",
                side_effect=RuntimeError("setup failed") if fail else None,
            ) as setup,
            self.assertRaisesRegex(RuntimeError, "setup failed")
            if fail
            else nullcontext(),
        ):
            ray_http.launch_server(SimpleNamespace())
        self.assertIs(setup.call_args.kwargs["reserved_metrics_socket"], sock)
        self.assertEqual(sock.fileno(), -1)

    def test_actor_options_reserve_the_device_key(self):
        cases = (
            (SRTPlatform(), {"num_cpus": 0, "num_gpus": 1}),
            (
                _FakePlatform(),
                {
                    "num_cpus": 0,
                    "num_gpus": 0,
                    "resources": {"NPU": 1},
                    "runtime_env": {"env_vars": {"FAKE_TAG": "x"}},
                },
            ),
        )
        for platform, expected in cases:
            with self.subTest(platform=type(platform).__name__):
                with patch.object(self.ray_engine, "current_platform", platform):
                    options = self.ray_engine._actor_options(SimpleNamespace(tag="x"))
                self.assertEqual(options, expected)

    def _launch(self, platform, server_args):
        actor = SimpleNamespace(
            get_info=SimpleNamespace(remote=lambda: {"max_req_input_len": 1}),
            run_event_loop=SimpleNamespace(remote=lambda: None),
        )
        pg = SimpleNamespace(ready=lambda: None)
        module = self.ray_engine
        with (
            patch.object(module, "current_platform", platform),
            patch.object(module, "create_placement_group", return_value=pg) as pg_new,
            patch.object(
                module, "_find_engine_bundle", return_value=(1, "10.0.0.9")
            ) as find_engine,
            patch.object(
                module, "_create_scheduler_actor", return_value=actor
            ) as create_actor,
            patch.object(module, "merge_scheduler_info_layouts"),
        ):
            module.RayEngine._launch_scheduler_processes(
                server_args, SimpleNamespace(nccl_port=1234), None
            )
        return pg_new, find_engine, create_actor

    def test_platform_plan_reaches_the_actors(self):
        platform = _FakePlatform()
        pg_new, find_engine, create_actor = self._launch(
            platform, SimpleNamespace(tag="input")
        )
        self.assertEqual(platform.events, [("prepare_ray_launch", "input", 2)])
        pg_new.assert_called_once_with([{"CPU": 1, "NPU": 2}] * 2, strategy="SPREAD")
        find_engine.assert_not_called()
        self.assertEqual(
            [
                (call.kwargs["bundle_idx"], call.kwargs["tp_rank"])
                for call in create_actor.call_args_list
            ],
            [(1, 0), (1, 1), (0, 2), (0, 3)],
        )
        for call in create_actor.call_args_list:
            self.assertIs(call.kwargs["server_args"], platform.actor_args)
            self.assertEqual(call.kwargs["rank0_node_ip"], "10.0.0.2")
            self.assertEqual(call.kwargs["dist_init_addr"], "10.0.0.2:1234")

    def test_default_platform_places_rank0_with_the_engine(self):
        server_args = SimpleNamespace(tag="input")
        pg_new, find_engine, create_actor = self._launch(SRTPlatform(), server_args)
        pg_new.assert_called_once_with([{"CPU": 1, "GPU": 2}] * 2, strategy="SPREAD")
        find_engine.assert_called_once()
        self.assertEqual(
            [call.kwargs["bundle_idx"] for call in create_actor.call_args_list],
            [1, 1, 0, 0],
        )
        for call in create_actor.call_args_list:
            self.assertIs(call.kwargs["server_args"], server_args)
            self.assertEqual(call.kwargs["rank0_node_ip"], "10.0.0.9")

    def test_autodetected_nnodes_drives_rank_layout(self):
        # Driver's published parallel leaf stays at nnodes=0 while
        # prepare_ray_launch resolves it to 2; rank layout must use the
        # resolved local instead of dividing by the stale leaf.
        _publish(self, device="cpu", use_ray=True, tp_size=4, nnodes=0)
        platform = _FakePlatform()
        pg_new, _, create_actor = self._launch(platform, SimpleNamespace(tag="auto"))
        self.assertEqual(platform.events, [("prepare_ray_launch", "auto", 0)])
        pg_new.assert_called_once_with([{"CPU": 1, "NPU": 2}] * 2, strategy="SPREAD")
        self.assertEqual(
            [
                (call.kwargs["bundle_idx"], call.kwargs["tp_rank"])
                for call in create_actor.call_args_list
            ],
            [(1, 0), (1, 1), (0, 2), (0, 3)],
        )


if __name__ == "__main__":
    import unittest

    unittest.main()
