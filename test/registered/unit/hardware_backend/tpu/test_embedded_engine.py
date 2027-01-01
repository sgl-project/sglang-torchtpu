# SPDX-License-Identifier: Apache-2.0
"""CPU checks for a TPU engine embedded in a process that owns TorchTPU."""

import os
import subprocess
import sys
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state
from sglang.srt.plugins import oot_classes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import publish_build_topology
from sglang_tpu import (
    dp_replicas,
    embedded_engine,
    patches,
    replica_group,
    shared_slice,
)
from sglang_tpu.compilation import recompilation_checker
from sglang_tpu.embedded_engine import EmbeddedEngine
from sglang_tpu.env_override import apply_tpu_env_overrides, missing_tpu_env_overrides
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.replica_group import ReplicaGroupCoordinator
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# What a caller's launcher (e.g. torchrun) set before it started TorchTPU.
_CALLER_ENV = {
    "RANK": "2",
    "LOCAL_RANK": "2",
    "WORLD_SIZE": "4",
    "LOCAL_WORLD_SIZE": "4",
    "TORCH_TPU_SLICEBUILDER_ADDRESSES": "127.0.0.1:1,127.0.0.1:2,127.0.0.1:3,127.0.0.1:4",
    "TORCH_TPU_TOPOLOGY": "2,2,1,1",
}

# One of the libtpu flags apply_tpu_env_overrides() appends.
_SGLANG_FLAG = "--xla_tpu_use_associative_scan_emitter=false"

# What a worker's TPU setup reads or writes. Third-party imports can set unrelated variables
# (in CI, a first import sets CUTE_DSL_CACHE_DIR); the caller's runtime never reads them.
_LAUNCH_ENV = frozenset(_CALLER_ENV) | frozenset(patches._IMPORTANT_TPU_ENV_VARS)


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(shared_slice, "_state", shared_slice._State())
    monkeypatch.setattr(replica_group, "_slice_subgroup_collective_op", Mock())
    monkeypatch.setattr(parallel_state, "_WORLD", None)
    monkeypatch.setenv("SGLANG_USE_MESSAGE_QUEUE_BROADCASTER", "0")
    for name in (
        "LIBTPU_INIT_ARGS",
        "TORCH_TPU_ALLOW_LEGACY_DEVICE_APIS",
        "SGLANG_TPU_CACHE_DP_SCOPE",
        shared_slice.ENV_VAR,
        "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE",
        "VERIFY_SPMD_SAFE",
        "SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST",
        "SGLANG_ENABLE_RANK_CONSENSUS_CHECKER",
    ):
        monkeypatch.delenv(name, raising=False)
    # Backend setup writes process environment variables; undo them all.
    with patch.dict(os.environ):
        yield


@pytest.fixture
def pallas(monkeypatch):
    """A Pallas module whose original mesh lookup records its arguments."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    original = Mock()
    module = SimpleNamespace(get_pallas_mesh=original)
    monkeypatch.setattr(torch, "tpu", SimpleNamespace(pallas=module), raising=False)
    return SimpleNamespace(module=module, original=original)


@pytest.fixture
def platform(monkeypatch):
    """The platform launch() resolves and initializes with."""
    platform = TpuSRTPlatform()
    monkeypatch.setattr(parallel_state.platforms, "current_platform", platform)
    return platform


def _cfg(**overrides):
    fields = dict(
        device="tpu",
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        attn_dp_size=1,
        attn_cp_size=1,
        moe_dp_size=1,
        nnodes=1,
        use_ray=False,
        disaggregation_mode="null",
        speculative_algorithm=None,
        hicache_storage_backend=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _resolution(platform, *, effect=lambda: None, **overrides):
    """Unresolved server args whose resolve_once runs the TPU defaults step, as the
    pipeline does, then ``effect``."""

    def resolve_once():
        platform._embedded_defaults_applied = platform._embedded_launch
        effect()

    return SimpleNamespace(resolve_once=resolve_once, **vars(_cfg(**overrides)))


# ---------------------------------------------------------------------------
# libtpu flags and backend initialization in a process whose runtime runs
# ---------------------------------------------------------------------------


def test_prepare_process_env_imports_no_torch():
    """`import torch` can load torch_tpu, so this entry point must not import it."""
    code = (
        "import sys\n"
        "from sglang_tpu.embedded_engine import prepare_process_env\n"
        "prepare_process_env()\n"
        "loaded = sorted(m for m in ('torch', 'torch_tpu') if m in sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_prepare_process_env_must_precede_torch_tpu(monkeypatch):
    """libtpu reads its flags once, when torch_tpu loads it."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    with pytest.raises(RuntimeError, match="before the process imports torch_tpu"):
        embedded_engine.prepare_process_env()
    assert "LIBTPU_INIT_ARGS" not in os.environ

    monkeypatch.delitem(sys.modules, "torch_tpu")
    embedded_engine.prepare_process_env()
    assert missing_tpu_env_overrides() == []


@pytest.fixture
def backend_steps(monkeypatch):
    """Run the real init_backend with native setup stubbed; record what ran."""
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    steps = Mock()
    with ExitStack() as stack:
        # init_backend registers class replacements process-wide.
        for registry in (oot_classes._OOT_REPLACEMENTS, oot_classes._OOT_BASES):
            stack.enter_context(patch.dict(registry, clear=True))
        for target, name in (
            ("sglang_tpu.patches._prepare_tpu_env", "prepare_tpu_env"),
            (
                "sglang_tpu.compile_cache.add_tpu_kernel_inputs_to_compile_cache_key",
                "cache_key",
            ),
            ("sglang_tpu.patches.apply_tpu_patches", "tpu_patches"),
            ("sglang_tpu.tpu_platform.rank_slice._load", "rank_slice"),
            ("sglang_tpu.tpu_platform.traced_rank._load", "traced_rank"),
            ("sglang_tpu.tpu_platform._register_models", "models"),
            (
                "sglang_tpu.quantization.moe.register_moe_quantization_methods",
                "moe_methods",
            ),
        ):
            stack.enter_context(patch(target, getattr(steps, name)))
        yield steps


@pytest.mark.parametrize("platform_cls", [TpuSRTPlatform, TpuOOTPlatform])
def test_embedded_backend_keeps_the_callers_launch_environment(
    monkeypatch, backend_steps, platform_cls
):
    """The caller's runtime already read its environment; a worker's setup rewrites it."""
    for name, value in _CALLER_ENV.items():
        monkeypatch.setenv(name, value)
    # The flags prepare_process_env() sets before the caller's runtime starts.
    apply_tpu_env_overrides()
    environment = {name: os.environ.get(name) for name in _LAUNCH_ENV}

    platform = platform_cls()
    platform.init_embedded_backend()

    backend_steps.prepare_tpu_env.assert_not_called()
    # The OOT identity defers init_backend outside a scheduler worker; not here.
    backend_steps.tpu_patches.assert_called_once_with()
    backend_steps.models.assert_called_once_with()
    assert {name: os.environ.get(name) for name in _LAUNCH_ENV} == environment
    # model_runner's import-time call must not initialize a second time.
    platform.init_backend()
    backend_steps.models.assert_called_once_with()


def test_embedded_backend_needs_no_worker_world_size(monkeypatch, backend_steps):
    """Red if init_backend's worker WORLD_SIZE check stops exempting an embedded
    engine, whose launcher need not export it."""
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    apply_tpu_env_overrides()
    TpuSRTPlatform().init_embedded_backend()
    backend_steps.models.assert_called_once_with()


def test_embedded_backend_refuses_a_runtime_started_without_sglang_flags(
    monkeypatch, backend_steps
):
    """libtpu reads its flags once, so they must precede the caller's runtime."""
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--xla_user_flag=1")
    platform = TpuSRTPlatform()
    with pytest.raises(RuntimeError, match="prepare_process_env"):
        platform.init_embedded_backend()
    backend_steps.tpu_patches.assert_not_called()
    assert not platform._embedded

    apply_tpu_env_overrides()
    assert missing_tpu_env_overrides() == []
    assert os.environ["LIBTPU_INIT_ARGS"].startswith("--xla_user_flag=1 ")


@pytest.mark.parametrize(
    "setup,error",
    [
        pytest.param(
            lambda p, mp: mp.setenv(shared_slice.ENV_VAR, "0,4,h:1"),
            "shared slice",
            id="shared-slice",
        ),
        pytest.param(
            lambda p, mp: mp.setenv("SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE", "1"),
            "shared slice",
            id="multi-engine",
        ),
        pytest.param(
            lambda p, mp: setattr(p, "_dp_replica_session", Mock()),
            "DP replicas",
            id="dp-replicas",
        ),
        pytest.param(
            lambda p, mp: setattr(p, "_backend_initialized", True),
            "already initialized",
            id="initialized",
        ),
    ],
)
def test_embedded_backend_refuses_other_runtime_owners(
    monkeypatch, backend_steps, setup, error
):
    """Red if init_embedded_backend stops refusing a shared slice, multi-engine mode,
    a DP replica session or a second initialization before it patches anything."""
    apply_tpu_env_overrides()
    platform = TpuSRTPlatform()
    setup(platform, monkeypatch)
    with pytest.raises(RuntimeError, match=error):
        platform.init_embedded_backend()
    backend_steps.tpu_patches.assert_not_called()
    backend_steps.models.assert_not_called()


# ---------------------------------------------------------------------------
# Server-args resolution inside launch()
# ---------------------------------------------------------------------------


def _add_flags_then_fail():
    apply_tpu_env_overrides()
    raise ValueError("unresolvable arguments")


@pytest.mark.parametrize(
    "start,effect,error,match",
    [
        pytest.param(
            None, apply_tpu_env_overrides, RuntimeError, _SGLANG_FLAG, id="resolved"
        ),
        pytest.param(
            "--xla_user_flag=1",
            _add_flags_then_fail,
            ValueError,
            "unresolvable",
            id="failed",
        ),
    ],
)
def test_launch_refuses_libtpu_flags_its_resolution_adds(
    monkeypatch, platform, start, effect, error, match
):
    """Resolution's TPU defaults append the flags a configuration needs, but libtpu
    read its flags when the caller's runtime started: such a flag would never apply.
    Red if launch() also leaves the flags set, returned or raised, so that a retry
    with fresh server args no longer sees them as added."""
    if start is not None:
        monkeypatch.setenv("LIBTPU_INIT_ARGS", start)
    with pytest.raises(error, match=match):
        EmbeddedEngine.launch(_resolution(platform, effect=effect))
    # The variable still says what libtpu read, so a retry is refused too.
    assert os.environ.get("LIBTPU_INIT_ARGS") == start
    with pytest.raises(RuntimeError, match=_SGLANG_FLAG):
        EmbeddedEngine.launch(_resolution(platform, effect=apply_tpu_env_overrides))


def test_launch_names_a_refused_configuration_before_its_libtpu_flags(platform):
    """Red if launch() reports the libtpu flags that resolution added for a
    configuration it refuses anyway, such as attention CP, instead of that
    configuration."""
    server_args = _resolution(platform, effect=apply_tpu_env_overrides, attn_cp_size=2)
    with pytest.raises(ValueError, match="attention DP/CP"):
        EmbeddedEngine.launch(server_args)
    assert "LIBTPU_INIT_ARGS" not in os.environ


def test_launch_refuses_resolved_server_args(platform):
    """An earlier resolution ran the worker defaults, unseen: they may rebuild the
    TorchTPU environment and add libtpu flags. Resolving such args again returns
    before the TPU defaults step."""
    with pytest.raises(ValueError, match="unresolved"):
        EmbeddedEngine.launch(SimpleNamespace(resolve_once=Mock()))
    assert not platform._embedded_launch
    assert "LIBTPU_INIT_ARGS" not in os.environ


@pytest.mark.parametrize("fails", [False, True], ids=["resolved", "failed"])
def test_embedded_resolution_scope_ends_with_resolution(platform, fails):
    """Red if the embedded resolution scope outlives resolve_once, returned or
    raised: later resolutions would skip the slicebuilder setup."""
    apply_tpu_env_overrides()
    scoped = []

    def record_scope():
        scoped.append(platform._embedded_launch)
        if fails:
            raise ValueError("unresolvable arguments")

    # Once resolved, launch goes on to look for the caller's default group.
    error, match = (
        (ValueError, "unresolvable") if fails else (RuntimeError, "default process")
    )
    with pytest.raises(error, match=match):
        EmbeddedEngine.launch(_resolution(platform, effect=record_scope))
    assert scoped == [True]
    assert not platform._embedded_launch


def test_embedded_resolution_keeps_the_callers_tpu_world(monkeypatch):
    """The caller already built its slice-builder endpoints, topology and world, so
    an embedded launch's TPU defaults apply only the libtpu overrides."""

    class _OverridesApplied(Exception):
        pass

    prepare_tpu_env = Mock(side_effect=_OverridesApplied)
    host_session = Mock()
    monkeypatch.setattr("sglang_tpu.patches._prepare_tpu_env", prepare_tpu_env)
    monkeypatch.setattr(dp_replicas, "prepare_host_session", host_session)
    args = SimpleNamespace(
        enable_page_major_kv_layout=False,
        tp_size=1,
        pp_size=1,
        dp_size=2,
        nnodes=1,
        dist_init_addr=None,
        use_ray=False,
        disaggregation_mode="null",
        disaggregation_transfer_backend="mooncake",
        optimistic_prefill_attempts=0,
        max_queued_requests=None,
        disaggregation_enable_kv_checksum=False,
    )
    platform = TpuSRTPlatform()
    # The scope exits without error only if the defaults step marked itself as run.
    with platform.embedded_launch(), pytest.raises(_OverridesApplied):
        platform.apply_server_args_defaults(args)
    assert platform._embedded_defaults_applied
    assert prepare_tpu_env.call_args.kwargs == {"setup_slicebuilder": False}
    host_session.assert_not_called()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides,env,error",
    [
        ({"tp_size": 2}, {}, "one device"),
        ({"pp_size": 2}, {}, "one device"),
        ({"dp_size": 2}, {}, "one device"),
        ({"ep_size": 2}, {}, "one device"),
        ({"attn_dp_size": 2}, {}, "attention DP"),
        ({"attn_cp_size": 2}, {}, "attention DP/CP"),
        ({"moe_dp_size": 2}, {}, "MoE DP"),
        ({"nnodes": 2}, {}, "one node"),
        ({"use_ray": True}, {}, "Ray"),
        ({"disaggregation_mode": "prefill"}, {}, "disaggregation"),
        ({"speculative_algorithm": "EAGLE"}, {}, "speculative"),
        ({"hicache_storage_backend": "file"}, {}, "HiCache"),
        # Each builds Gloo groups over the default world: the caller's.
        ({}, {"VERIFY_SPMD_SAFE": "1"}, "VERIFY_SPMD_SAFE"),
        (
            {},
            {"SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST": "1"},
            "NODE_LEADER_REQUEST_BROADCAST",
        ),
        ({}, {"SGLANG_ENABLE_RANK_CONSENSUS_CHECKER": "1"}, "RANK_CONSENSUS_CHECKER"),
    ],
)
def test_launch_refuses_what_a_one_device_engine_cannot_serve(
    monkeypatch, overrides, env, error
):
    """Red if _validate_server_args drops a refusal; each case enables one feature
    an embedded engine cannot serve."""
    embedded_engine._validate_server_args(_cfg())
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=error):
        embedded_engine._validate_server_args(_cfg(**overrides))


# ---------------------------------------------------------------------------
# Engine session over the caller's world, and its teardown
# ---------------------------------------------------------------------------


def test_engine_groups_stay_inside_the_callers_world(monkeypatch, pallas):
    """Red if _open_engine_session stops creating every rank's device group in rank
    order, or the coordinators stop mapping engine ranks to the caller's world
    ranks."""
    created = []

    def new_group(ranks, **kwargs):
        created.append((tuple(ranks), kwargs))
        # Teardown releases symmetric workspaces by group name.
        return SimpleNamespace(group_name=f"group{len(created)}")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    monkeypatch.setattr(dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(dist, "new_group", new_group)
    monkeypatch.setattr(dist, "destroy_process_group", Mock())

    session = embedded_engine._open_engine_session("tpu_dist")

    # TorchTPU's group creation is collective: every rank's device group, in order.
    assert created == [((rank,), {"backend": "tpu_dist"}) for rank in range(4)]
    own = session.device_groups[(2,)]
    assert (session.rank_base, session.engine_size) == (2, 1)
    assert list(session.device_groups) == [(2,)]
    assert shared_slice.get_engine_session() is session
    pallas.module.get_pallas_mesh(("tp",))
    pallas.original.assert_called_once_with(("tp",), None, own)

    created.clear()
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    publish_build_topology(tp_size=1, pp_size=1)
    try:
        # As a TP1 TPU model runner initializes its groups (gloo for one device).
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="gloo"
        )
        parallel_state.initialize_model_parallel(backend="gloo")
        world = parallel_state.get_world_group()
        assert isinstance(world, ReplicaGroupCoordinator)
        assert (world.ranks, world.world_size, world.rank_in_group) == ([2], 1, 0)
        assert parallel_state.get_tp_group().ranks == [2]
        assert created
        for ranks, kwargs in created:
            assert ranks == (2,)
            assert kwargs["use_local_synchronization"] is True
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()


def test_shutdown_keeps_the_callers_default_group(monkeypatch, pallas):
    """SGLang's own teardown aborts or destroys every group, the caller's included."""
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    abort, destroy_world = Mock(), Mock()
    monkeypatch.setattr(parallel_state, "abort_distributed_environment", abort)
    monkeypatch.setattr(
        parallel_state, "destroy_distributed_environment", destroy_world
    )
    destroyed = []
    destroy_group = dist.destroy_process_group

    def record_destroy(group=None):
        destroyed.append(group)
        destroy_group(group)

    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    caller_world = dist.group.WORLD
    try:
        session = embedded_engine._open_engine_session("gloo")
        publish_build_topology(tp_size=1, pp_size=1)
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="gloo"
        )
        parallel_state.initialize_model_parallel(backend="gloo")
        scheduler = Mock(async_d2h_worker=None, recompile_stance_set=False)
        engine = EmbeddedEngine(scheduler=scheduler, port_args=None, session=session)
        monkeypatch.setattr(dist, "destroy_process_group", record_destroy)

        engine.shutdown()

        abort.assert_not_called()
        destroy_world.assert_not_called()
        assert all(
            group is not None and group is not caller_world for group in destroyed
        )
        assert dist.is_initialized() and dist.group.WORLD is caller_world
        value = torch.tensor([3])
        dist.all_reduce(value)
        assert value.item() == 3
        scheduler.release_host_resources.assert_called_once_with()
        assert shared_slice.get_engine_session() is None
        assert pallas.module.get_pallas_mesh is pallas.original
        with pytest.raises(RuntimeError, match="shut down"):
            engine.scheduler
    finally:
        parallel_state.destroy_model_parallel()
        destroy_group()


# ---------------------------------------------------------------------------
# A scheduler double for the install, training and teardown contracts
# ---------------------------------------------------------------------------


class _Scheduler:
    """The scheduler calls an embedded engine makes, recorded in order."""

    def __init__(self, *, load_ok=True, flush_ok=True, rejection=None):
        self.trace = []
        self.idle = True
        self.async_d2h_worker = None
        self.metrics_reporter = Mock()
        self.recompile_stance_set = False
        # What the scheduler watchdogs read.
        self.is_initializing = False
        self.cur_batch_for_debug = None
        self.forward_ct = 0
        self.watchdog_heartbeats = 0
        trace = self.trace

        class _Updater:
            def load_rejection(self, op):
                return rejection

            def begin_weight_update(self):
                trace.append("begin")

            def load_weights_from_distributed(self, named_tensors):
                trace.append(("load", [name for name, _ in named_tensors]))
                return load_ok, "loader refused"

            def end_weight_update(self, *, run_post_load):
                trace.append(("end", run_post_load))

        runner = SimpleNamespace(weight_updater=_Updater())
        self.tp_worker = SimpleNamespace(
            weight_update_runners=lambda: [("target", runner)]
        )
        self._flush_ok = flush_ok

    def is_fully_idle(self):
        return self.idle

    def wait_for_launched_forward(self):
        self.trace.append("wait")

    def flush_cache(self, *, empty_cache):
        self.trace.append(("flush", empty_cache))
        return self._flush_ok

    def record_weight_version_change(self, *, new_version):
        self.trace.append(("version", new_version))

    def release_host_resources(self):
        self.trace.append("release")

    def dump_requests_before_crash(self):
        self.trace.append("dump")


def _engine(scheduler):
    session = shared_slice.EngineSession(rank_base=0, engine_size=1, device_groups={})
    return EmbeddedEngine(scheduler=scheduler, port_args=None, session=session)


@pytest.fixture
def no_groups(monkeypatch):
    """Teardown with SGLang's group layer stubbed out."""
    monkeypatch.setattr(parallel_state, "get_world_group", Mock())
    monkeypatch.setattr(parallel_state, "destroy_model_parallel", Mock())


def test_shutdown_disarms_the_watchdogs(no_groups):
    """Their threads outlive the engine in the caller's process: with a batch left
    mid-step, the hard one would signal that process after its timeout."""
    from sglang.srt.managers.scheduler_components.invariant_checker import (
        create_scheduler_watchdog,
    )

    scheduler = _Scheduler()
    scheduler.cur_batch_for_debug = object()
    scheduler.watchdog = create_scheduler_watchdog(
        scheduler=scheduler, watchdog_timeout=3600
    )
    # A regression must not signal a real process.
    scheduler.watchdog.parent_process = Mock()
    scheduler.soft_watchdog = create_scheduler_watchdog(
        scheduler=scheduler, watchdog_timeout=3600, soft=True
    )
    assert scheduler.watchdog.is_active() and scheduler.soft_watchdog.is_active()

    _engine(scheduler).shutdown()

    assert not scheduler.watchdog.is_active()
    assert not scheduler.soft_watchdog.is_active()


def test_shutdown_lifts_the_serving_compile_stance(no_groups):
    """on_warmup_complete froze torch.compile process-wide; the caller compiles on."""
    scheduler = _Scheduler()
    compiled = torch.compile(lambda x: x * 2, backend="eager", dynamic=False)
    compiled(torch.ones(1))
    scheduler.recompile_stance_set = True
    torch.compiler.set_stance("fail_on_recompile")
    try:
        _engine(scheduler).shutdown()
        compiled(torch.ones(2))
        fresh = torch.compile(lambda x: x - 1, backend="eager")
        assert fresh(torch.ones(3)).sum().item() == 0
    finally:
        torch.compiler.set_stance("default")
        torch._dynamo.reset()


def test_shutdown_refuses_inside_training(monkeypatch, no_groups):
    """The block's exit would reinstall what the shutdown released."""
    monkeypatch.setattr(
        recompilation_checker, "snapshot_recompilation_baseline", Mock()
    )
    scheduler = _Scheduler()
    engine = _engine(scheduler)
    with engine.training():
        with pytest.raises(RuntimeError, match="inside training"):
            engine.shutdown()
    assert "release" not in scheduler.trace
    engine.shutdown()
    assert "release" in scheduler.trace
    scheduler.metrics_reporter._shutdown_fpm.assert_called_once_with()


def test_shutdown_returns_the_callers_settings_when_teardown_fails(no_groups, pallas):
    """Red if a failing teardown step skips the rest: the caller's process would keep
    the engine session, its Pallas mesh and the serving compile stance, and a second
    shutdown returns at once."""
    shared_slice.default_pallas_mesh_to_engine(tp_group=object(), tp_size=1)
    session = shared_slice.EngineSession(rank_base=0, engine_size=1, device_groups={})
    shared_slice.set_engine_session(session)
    scheduler = Mock(async_d2h_worker=None, recompile_stance_set=True)
    scheduler.release_host_resources.side_effect = RuntimeError("release failed")
    engine = EmbeddedEngine(scheduler=scheduler, port_args=None, session=session)
    compiled = torch.compile(lambda x: x * 3, backend="eager", dynamic=False)
    compiled(torch.ones(1))
    torch.compiler.set_stance("fail_on_recompile")
    try:
        with pytest.raises(RuntimeError, match="release failed"):
            engine.shutdown()
        assert shared_slice.get_engine_session() is None
        assert pallas.module.get_pallas_mesh is pallas.original
        compiled(torch.ones(2))
    finally:
        torch.compiler.set_stance("default")
        torch._dynamo.reset()


# ---------------------------------------------------------------------------
# In-process weight install and the training phase
# ---------------------------------------------------------------------------


def test_install_serves_the_new_version_after_every_bucket_loads():
    """Red if install_weights reorders begin/load/end, the cache flush and the
    version record, for example recording the version before the flush."""
    scheduler = _Scheduler()
    engine = _engine(scheduler)
    weight = torch.zeros(1)
    engine.install_weights(
        [[("a", weight), ("b", weight)], [("c", weight)]], weight_version="7"
    )
    assert scheduler.trace == [
        "wait",
        "begin",
        ("load", ["a", "b"]),
        ("load", ["c"]),
        ("end", False),
        ("flush", False),
        ("version", "7"),
    ]


def test_install_loads_buckets_given_as_generators():
    """Red if install_weights reads a bucket twice: a bucket passed as a generator
    would then load nothing while the install still records the new version."""
    scheduler = _Scheduler()
    weight = torch.zeros(1)
    _engine(scheduler).install_weights(
        (iter([(name, weight)]) for name in ("a", "b")), weight_version="7"
    )
    assert scheduler.trace == [
        "wait",
        "begin",
        ("load", ["a"]),
        ("load", ["b"]),
        ("end", False),
        ("flush", False),
        ("version", "7"),
    ]


def test_install_skips_empty_buckets_before_the_first_weights():
    """Red if install_weights refuses an install whose first bucket is empty while a
    later one holds weights."""
    scheduler = _Scheduler()
    _engine(scheduler).install_weights(
        [[], [("a", torch.zeros(1))]], weight_version="7"
    )
    assert scheduler.trace == [
        "wait",
        "begin",
        ("load", ["a"]),
        ("end", False),
        ("flush", False),
        ("version", "7"),
    ]


_USES_AFTER_FAILURE = {
    "scheduler": lambda engine: engine.scheduler,
    "install": lambda engine: engine.install_weights(
        [[("a", None)]], weight_version="8"
    ),
    "training": lambda engine: engine.training().__enter__(),
}


@pytest.mark.parametrize(
    "scheduler_options,buckets,error",
    [
        pytest.param(
            {}, [[("a", None)], [("a", None)]], "twice", id="repeated-across-buckets"
        ),
        pytest.param(
            {}, [[("a", None), ("a", None)]], "twice", id="repeated-in-bucket"
        ),
        pytest.param({"load_ok": False}, [[("a", None)]], "loader", id="load-failed"),
        pytest.param({"flush_ok": False}, [[("a", None)]], "cache", id="flush-refused"),
    ],
)
def test_failed_install_marks_the_engine_failed(scheduler_options, buckets, error):
    """Red if a failure after begin_weight_update leaves the engine usable or
    records the new version."""
    scheduler = _Scheduler(**scheduler_options)
    engine = _engine(scheduler)
    with pytest.raises((RuntimeError, ValueError), match=error):
        engine.install_weights(buckets, weight_version="7")
    assert not any(
        isinstance(step, tuple) and step[0] == "version" for step in scheduler.trace
    )
    with pytest.raises(RuntimeError, match="partly new"):
        engine.scheduler


@pytest.mark.parametrize("use", sorted(_USES_AFTER_FAILURE))
def test_failed_engine_refuses_every_use_but_shutdown(no_groups, use):
    """Red if one entry point (scheduler, install_weights, training) skips the
    failed check, or shutdown refuses a failed engine."""
    scheduler = _Scheduler(load_ok=False)
    engine = _engine(scheduler)
    with pytest.raises(RuntimeError, match="loader"):
        engine.install_weights([[("a", None)]], weight_version="7")
    with pytest.raises(RuntimeError, match="partly new"):
        _USES_AFTER_FAILURE[use](engine)
    engine.shutdown()
    assert "release" in scheduler.trace


@pytest.mark.parametrize(
    "idle,rejection,buckets,error,match",
    [
        pytest.param(
            False, None, [[("a", None)]], RuntimeError, "queued", id="requests"
        ),
        pytest.param(
            True,
            "derived weight cache",
            [[("a", None)]],
            RuntimeError,
            "derived weight cache",
            id="rejected",
        ),
        pytest.param(True, None, [[], []], ValueError, "no weights", id="empty"),
    ],
)
def test_refused_install_changes_nothing(idle, rejection, buckets, error, match):
    """Red if a refusal that precedes begin_weight_update (busy engine, load
    rejection, empty install) touches the weights or marks the engine failed."""
    scheduler = _Scheduler(rejection=rejection)
    scheduler.idle = idle
    engine = _engine(scheduler)
    with pytest.raises(error, match=match):
        engine.install_weights(buckets, weight_version="7")
    assert "begin" not in scheduler.trace
    # Nothing was written, so the engine stays usable.
    assert engine.scheduler is scheduler


def test_training_runs_outside_the_serving_stance_and_mesh(monkeypatch, pallas):
    """Red if training() keeps fail_on_recompile or the engine's Pallas mesh inside
    the block, fails to restore them after it, or skips the recompilation baseline
    on either exit."""
    shared_slice.default_pallas_mesh_to_engine(tp_group=object(), tp_size=1)
    engine_mesh = pallas.module.get_pallas_mesh
    snapshot = Mock()
    monkeypatch.setattr(
        recompilation_checker, "snapshot_recompilation_baseline", snapshot
    )
    scheduler = _Scheduler()
    engine = _engine(scheduler)
    compiled = torch.compile(lambda x: x + 1, backend="eager", dynamic=False)
    compiled(torch.ones(1))
    # What on_warmup_complete arms for serving.
    torch.compiler.set_stance("fail_on_recompile")
    try:
        with pytest.raises(RuntimeError, match="recompile"):
            compiled(torch.ones(2))
        with engine.training():
            compiled(torch.ones(3))
            assert pallas.module.get_pallas_mesh is pallas.original
            snapshot.assert_not_called()
            with pytest.raises(RuntimeError, match="inside training"):
                engine.install_weights([[("a", None)]], weight_version="7")
        assert pallas.module.get_pallas_mesh is engine_mesh
        snapshot.assert_called_once_with()
        with pytest.raises(RuntimeError, match="recompile"):
            compiled(torch.ones(4))
        # A failed step's compiles are not serving-time recompiles either.
        with pytest.raises(RuntimeError, match="step failed"):
            with engine.training():
                raise RuntimeError("step failed")
        assert snapshot.call_count == 2
    finally:
        torch.compiler.set_stance("default")
        torch._dynamo.reset()

    scheduler.idle = False
    with pytest.raises(RuntimeError, match="queued or running"):
        with engine.training():
            pass


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
