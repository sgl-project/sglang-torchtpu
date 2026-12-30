# SPDX-License-Identifier: Apache-2.0
"""CPU checks for replica isolation and failed-startup rank restoration."""

import os
import subprocess
import sys
import textwrap
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state
from sglang.srt.runtime_context import restore_context, snapshot_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import publish_build_topology
from sglang_tpu import dp_replicas, replica_group, shared_slice
from sglang_tpu.attention_pallas_rpa_dcp import gather_heads
from sglang_tpu.compilation.compiled_forward_shim import in_model_forward
from sglang_tpu.replica_group import ReplicaGroupCoordinator
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def reset_session(monkeypatch):
    monkeypatch.setattr(shared_slice, "_state", shared_slice._State())
    # CPU workers have neither a TPU mesh nor a JAX export backend.
    monkeypatch.setattr(replica_group, "_slice_subgroup_collective_op", Mock())
    monkeypatch.setenv("SGLANG_USE_MESSAGE_QUEUE_BROADCASTER", "0")
    monkeypatch.delenv("TPU_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("TPU_WORKER_HOSTNAMES", raising=False)
    # publish_build_topology publishes a topology and stamps the WORLD group
    # process-wide; put the runtime context back after each test.
    state = snapshot_context()
    # The parallel stamp and overrides dicts are updated in place: keep copies.
    state["__parallel__"] = {
        k: dict(v) if isinstance(v, dict) else v
        for k, v in state["__parallel__"].items()
    }
    yield
    restore_context(state)


# dp_replicas first: its own sglang import discovers the platform, which imports
# it back half-initialized unless the platform reads its names at call time.
@pytest.mark.parametrize(
    "first_module",
    [
        "sglang_tpu.envs",
        "sglang.srt.platforms",
        "sglang_tpu.dp_replicas",
        "sglang_tpu.shared_slice",
    ],
)
def test_platform_discovery_without_portpicker(first_module):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import importlib
                import importlib.metadata
                import sys
                from types import SimpleNamespace
                from unittest.mock import patch

                import torch

                sys.modules["portpicker"] = None
                entry_points = importlib.metadata.entry_points
                plugin = SimpleNamespace(
                    name="replica_test",
                    load=lambda: lambda: "sglang_tpu.tpu_platform:TpuSRTPlatform",
                )

                def discover(*args, **kwargs):
                    if kwargs.get("group") == "sglang.srt.platforms":
                        return [plugin]
                    return entry_points(*args, **kwargs)

                with patch("importlib.metadata.entry_points", discover):
                    importlib.import_module(sys.argv[1])
                    from sglang.srt.platforms import current_platform
                    from sglang_tpu.dp_replicas import get_free_port
                    from sglang_tpu.envs import envs

                    assert current_platform.is_tpu()
                    assert get_free_port() > 0
                    assert envs.SGLANG_TPU_DP_SESSION_PORT.get() == 12349
                """
            ),
            first_module,
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "SGLANG_PLATFORM": "replica_test",
            "SGLANG_TPU_DP_SESSION_PORT": "12349",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_tp4_ep4_groups_never_cross_engines():
    groups = dp_replicas.device_group_ranks(2, 4, 4)
    assert [group for group in groups if len(group) > 1] == [(0, 1, 2, 3), (4, 5, 6, 7)]
    assert {group[0] for group in groups if len(group) == 1} == set(range(8))


def test_ep_and_expert_tp_groups_stay_inside_engine():
    groups = dp_replicas.device_group_ranks(2, 4, 2)
    assert {(0, 2), (1, 3), (4, 6), (5, 7)} <= set(groups)
    assert {(0, 1), (2, 3), (4, 5), (6, 7)} <= set(groups)
    assert all(len({rank // 4 for rank in group}) == 1 for group in groups)
    assert len(groups) == len(set(groups))


def test_pipeline_engines_add_stage_and_world_groups():
    # DP2 x PP2 x TP2/EP2: engine k is ranks 4k..4k+3, stage-major.
    groups = dp_replicas.device_group_ranks(2, 2, 2, pp_size=2)
    assert {(0, 1), (2, 3), (4, 5), (6, 7)} <= set(groups)
    assert {(0, 2), (1, 3), (4, 6), (5, 7)} <= set(groups)
    assert {(0, 1, 2, 3), (4, 5, 6, 7)} <= set(groups)
    assert all(len({rank // 4 for rank in group}) == 1 for group in groups)
    assert len(groups) == len(set(groups))
    assert dp_replicas.device_group_ranks(4, 2, 2, pp_size=1) == (
        dp_replicas.device_group_ranks(4, 2, 2)
    )


@pytest.fixture
def single_host_groups(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DP_SESSION_PORT", "12341")
    monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)
    monkeypatch.setattr(
        dp_replicas, "_resolve_single_host_tpu_topology", lambda size: "2,2,1,2"
    )
    monkeypatch.setattr(torch, "ones", Mock())
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    initialize = Mock()
    create_group = Mock(side_effect=lambda ranks, **kwargs: tuple(ranks))
    monkeypatch.setattr(dist, "init_process_group", initialize)
    monkeypatch.setattr(dist, "new_group", create_group)
    return initialize, create_group


@pytest.mark.parametrize(
    "rank,pp_size,group_name,use_engine_world",
    [
        (0, 2, "tp", False),
        (6, 2, "tp", False),
        (6, 1, "moe_tp", True),
    ],
)
def test_forward_collective_mesh(
    monkeypatch, single_host_groups, rank, pp_size, group_name, use_engine_world
):
    # A two-rank group is a whole stage in PP2, but only a subgroup in PP1.
    replica = dp_replicas.ReplicaSession(
        rank // 4, 2, 4 // pp_size, 2, device=rank, pp_size=pp_size
    )
    monkeypatch.setenv("RANK", str(rank % 4))
    with replica.initialize():
        assert os.environ["RANK"] == str(rank)
    assert not shared_slice.joined()
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "new_group", Mock())
    group = parallel_state.init_model_parallel_group(
        [[0, 1], [2, 3]], local_rank=rank, backend="tpu_dist", group_name=group_name
    )
    assert group.device_group == (rank, rank + 1)
    with in_model_forward():
        op = group._forward_collective("all_reduce", "tpu")
        assert (op is not None) is use_engine_world
        assert group._forward_collective("all_reduce", "cpu") is None


def test_dcp_subgroup_fullgraph(monkeypatch):
    # DP2 x TP4 with DCP2. Only emulate device selection and the two transports:
    # the real coordinator, Dynamo route and batched RPA gather all run here.
    groups = {
        ranks: object()
        for ranks in dp_replicas.device_group_ranks(2, 4, 1, dcp_size=2)
        if 0 in ranks
    }
    shared_slice.set_engine_session(shared_slice.EngineSession(0, 4, groups))
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(dist, "new_group", Mock())

    def build(kind, outer, sub, strided, pg):
        assert not torch.compiler.is_compiling()
        assert (outer, sub, strided) == (2, 2, False)
        assert pg is groups[(0, 1, 2, 3)]
        if kind == "all_reduce":
            return lambda x: x + 10
        return None

    monkeypatch.setattr(replica_group, "_slice_subgroup_collective_op", build)
    group = parallel_state.init_model_parallel_group(
        [[0, 1], [2, 3]], local_rank=0, backend="tpu_dist", group_name="dcp"
    )
    route = group._forward_collective
    monkeypatch.setattr(
        group, "_forward_collective", lambda kind, _: route(kind, "tpu")
    )
    monkeypatch.setattr(
        parallel_state.GroupCoordinator, "all_reduce", lambda self, x: x - 1
    )

    @torch.compile(backend="eager", fullgraph=True)
    def gather(x, rank):
        return gather_heads(x, group, 2, rank)

    x, rank = torch.tensor([[[2.0]]]), torch.tensor(0)
    padded = torch.tensor([[[2.0], [0.0]]])
    with in_model_forward():
        torch.testing.assert_close(gather(x, rank), padded + 10)
    # The same compiled callable must not retain the forward mesh outside it.
    torch.testing.assert_close(gather(x, rank), padded - 1)


def test_replica_boxes_tile_a_4x4x4(monkeypatch):
    order = list(range(16))
    # Host rank r sits at host (x, y, z) = (r % 2, r // 2 % 2, r // 4).
    tile = lambda: dp_replicas.order_hosts_by_replica(order, (4, 4, 4, 2), (2, 2, 1), 4)
    monkeypatch.setenv("SGLANG_TPU_DP_REPLICA_SHAPE", "2x2x4")
    assert tile() == [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]
    monkeypatch.setenv("SGLANG_TPU_DP_REPLICA_SHAPE", "4x4x1")
    assert tile() == order
    monkeypatch.setenv("SGLANG_TPU_DP_REPLICA_SHAPE", "2x2x2")
    with pytest.raises(ValueError, match="must tile"):
        tile()


def test_dcp_pairs_stay_inside_engine():
    groups = dp_replicas.device_group_ranks(2, 4, 4, dcp_size=2)
    assert {(0, 1), (2, 3), (4, 5), (6, 7)} <= set(groups)
    assert all(len({rank // 4 for rank in group}) == 1 for group in groups)


def test_session_restores_engine_rank_even_when_backend_fails(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    session = dp_replicas.ReplicaSession(1, 2, 4, 4, device=6)
    with pytest.raises(RuntimeError, match="backend failed"):
        with session.initialize():
            assert os.environ["RANK"] == os.environ["LOCAL_RANK"] == "6"
            assert os.environ["WORLD_SIZE"] == os.environ["LOCAL_WORLD_SIZE"] == "8"
            raise RuntimeError("backend failed")
    assert os.environ["RANK"] == "2" and os.environ["WORLD_SIZE"] == "4"
    assert "LOCAL_RANK" not in os.environ and "LOCAL_WORLD_SIZE" not in os.environ


@pytest.mark.parametrize("tp_size", [1, 4])
def test_parent_preserves_ports_and_libtpu_args(monkeypatch, tp_size):
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    monkeypatch.delenv("TORCH_TPU_INTERNAL_HANDSHAKE_PORT", raising=False)
    monkeypatch.delenv("SGLANG_TPU_DP_SESSION_PORT", raising=False)
    monkeypatch.setenv("LIBTPU_INIT_ARGS", "--unrelated=false")
    slicebuilder = Mock(
        return_value={
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                f"localhost:{port}" for port in range(12340, 12348)
            )
        }
    )
    monkeypatch.setattr(dp_replicas, "compute_single_host_tpu_env", slicebuilder)
    # Free ports can repeat a slicebuilder port (not bound yet) or each other.
    pick = Mock(side_effect=[12343, 12348, 12340, 12348, 12349])
    monkeypatch.setattr(dp_replicas, "get_free_port", pick)
    dp_replicas.prepare_host_session(8 // tp_size, tp_size)
    dp_replicas.prepare_host_session(8 // tp_size, tp_size)
    slicebuilder.assert_called_once_with(8)
    assert pick.call_count == 5
    assert len(os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")) == 8
    assert os.environ["TORCH_TPU_INTERNAL_HANDSHAKE_PORT"] == "12348"
    assert os.environ["SGLANG_TPU_DP_SESSION_PORT"] == "12349"
    assert os.environ["LIBTPU_INIT_ARGS"] == "--unrelated=false"


def test_parent_picks_handshake_port_off_an_inherited_session_port(monkeypatch):
    monkeypatch.setenv(
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        ",".join(f"localhost:{port}" for port in range(12340, 12348)),
    )
    monkeypatch.delenv("TORCH_TPU_INTERNAL_HANDSHAKE_PORT", raising=False)
    monkeypatch.setenv("SGLANG_TPU_DP_SESSION_PORT", "12348")
    monkeypatch.setattr(dp_replicas, "get_free_port", Mock(side_effect=[12348, 12349]))
    dp_replicas.prepare_host_session(2, 4)
    assert os.environ["TORCH_TPU_INTERNAL_HANDSHAKE_PORT"] == "12349"
    assert os.environ["SGLANG_TPU_DP_SESSION_PORT"] == "12348"


def test_multi_host_parent_derives_session_port_and_disables_tier2_cache(monkeypatch):
    for name in (
        "SGLANG_TPU_DP_SESSION_PORT",
        "TORCH_TPU_SLICEBUILDER_ADDRESSES",
        "TORCH_TPU_TIER2_COMPILATION_CACHE",
    ):
        monkeypatch.delenv(name, raising=False)
    dp_replicas.prepare_host_session(4, 32, "h0:29500")
    # Every host computes the same port from --dist-init-addr's.
    assert os.environ["SGLANG_TPU_DP_SESSION_PORT"] == "29520"
    assert os.environ["TORCH_TPU_TIER2_COMPILATION_CACHE"] == "disabled"
    assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ


def test_multi_host_session_binds_local_devices_and_meets_on_first_host(monkeypatch):
    # DP2 x TP4 on four two-device hosts: engine 1 owns hosts h2 and h3.
    monkeypatch.setenv("TPU_WORKER_HOSTNAMES", "h0,h1,h2,h3")
    monkeypatch.setenv("TORCH_TPU_DEVICES_PER_HOST", "2")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("SGLANG_TPU_DP_SESSION_PORT", "29520")
    monkeypatch.setattr(
        dp_replicas,
        "_resolve_single_host_tpu_topology",
        Mock(side_effect=AssertionError("multi-host topology comes from the launcher")),
    )
    monkeypatch.setattr(dp_replicas.torch, "ones", Mock())
    monkeypatch.setattr(dp_replicas.dist, "is_initialized", lambda: False)
    initialize = Mock()
    monkeypatch.setattr(dp_replicas.dist, "init_process_group", initialize)
    monkeypatch.setattr(
        dp_replicas.dist,
        "new_group",
        Mock(side_effect=lambda ranks, **kw: tuple(ranks)),
    )
    default_mesh = Mock()
    monkeypatch.setattr(shared_slice, "default_pallas_mesh_to_engine", default_mesh)

    session = dp_replicas.ReplicaSession(1, 2, 4, 4, device=7)
    with session.initialize():
        assert os.environ["RANK"] == "7"
        assert os.environ["LOCAL_RANK"] == "1"
        assert os.environ["LOCAL_WORLD_SIZE"] == "2"
    assert initialize.call_args.kwargs["init_method"] == "tcp://h0:29520"
    default_mesh.assert_called_once_with((4, 5, 6, 7), 4)


def test_session_applies_timeout_to_borrowed_groups(monkeypatch, single_host_groups):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    initialize, create_group = single_host_groups

    session = dp_replicas.ReplicaSession(1, 2, 4, 4, 6, timeout_seconds=17)
    with session.initialize():
        assert os.environ["RANK"] == "6"
    assert os.environ["RANK"] == "2" and os.environ["WORLD_SIZE"] == "4"
    assert initialize.call_args.kwargs["timeout"] == timedelta(seconds=17)
    assert all(
        call.kwargs["timeout"] == timedelta(seconds=17)
        for call in create_group.call_args_list
    )
    engine = shared_slice.get_engine_session()
    assert (engine.rank_base, engine.engine_size) == (4, 4)
    assert engine.device_groups == {(4, 5, 6, 7): (4, 5, 6, 7), (6,): (6,)}


def test_stale_teardown_cannot_clear_next_engine():
    old = shared_slice.EngineSession(0, 2, {})
    new = shared_slice.EngineSession(0, 2, {})
    shared_slice.set_engine_session(old)
    with pytest.raises(RuntimeError, match="already active"):
        shared_slice.set_engine_session(new)
    shared_slice.clear_engine_session(old)
    shared_slice.set_engine_session(new)
    shared_slice.clear_engine_session(old)
    assert shared_slice.get_engine_session() is new


@pytest.mark.parametrize("rank", range(8))
def test_tp4_ep2_initialization_stays_inside_replica(monkeypatch, rank):
    groups = {
        ranks: object()
        for ranks in dp_replicas.device_group_ranks(2, 4, 2)
        if rank in ranks
    }
    session = shared_slice.EngineSession(rank // 4 * 4, 4, groups)
    shared_slice.set_engine_session(session)
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    # CPU groups: teardown releases symmetric workspaces by group name.
    create_group = Mock(
        side_effect=lambda ranks, **kwargs: SimpleNamespace(group_name=f"cpu{ranks}")
    )
    destroy_group = Mock()
    monkeypatch.setattr(dist, "new_group", create_group)
    monkeypatch.setattr(dist, "destroy_process_group", destroy_group)
    publish_build_topology(tp_size=4, ep_size=2, dp_size=2, world_rank=rank % 4)
    try:
        parallel_state.init_distributed_environment(
            world_size=4, rank=rank % 4, local_rank=rank, backend="tpu_dist"
        )
        parallel_state.initialize_model_parallel(backend="tpu_dist")
        world = parallel_state.get_world_group()
        assert world.world_size == 4
        assert world.rank_in_group == rank % 4
        for group in (
            world,
            parallel_state.get_tp_group(),
            parallel_state.get_moe_ep_group(),
            parallel_state.get_moe_tp_group(),
        ):
            assert group.device_group is session.device_groups[tuple(group.ranks)]
        assert parallel_state.get_moe_ep_group().world_size == 2
        assert parallel_state.get_moe_tp_group().world_size == 2
        for call in create_group.call_args_list:
            assert call.kwargs["backend"] == "gloo"
            assert call.kwargs["use_local_synchronization"] is True
            assert all(member // 4 == rank // 4 for member in call.args[0])
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
    assert shared_slice.get_engine_session() is None
    assert all(
        call.args[0] not in session.device_groups.values()
        for call in destroy_group.call_args_list
        if call.args
    )


def test_borrowed_group_survives_cleanup_and_next_world_is_ordinary(monkeypatch):
    monkeypatch.setattr(parallel_state.platforms, "current_platform", TpuSRTPlatform())
    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        borrowed = dist.new_group([0], backend="gloo")
        session = shared_slice.EngineSession(0, 1, {(0,): borrowed})
        # Exercise the real mesh override without initializing TPU hardware.
        monkeypatch.setitem(sys.modules, "torch_tpu", SimpleNamespace())
        original = Mock()
        pallas = SimpleNamespace(get_pallas_mesh=original)
        monkeypatch.setattr(torch, "tpu", SimpleNamespace(pallas=pallas), raising=False)
        shared_slice.default_pallas_mesh_to_engine(borrowed, 1)
        shared_slice.set_engine_session(session)
        pallas.get_pallas_mesh(("tp",))
        original.assert_called_once_with(("tp",), None, borrowed)
        publish_build_topology(tp_size=1, pp_size=1)
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="tpu_dist"
        )
        world = parallel_state.get_world_group()
        assert isinstance(world, ReplicaGroupCoordinator)
        parallel_state.initialize_model_parallel(backend="tpu_dist")
        parallel_state.destroy_model_parallel()
        assert shared_slice.get_engine_session() is session
        value = torch.tensor([7])
        dist.all_reduce(value, group=borrowed)
        assert value.item() == 7
    finally:
        parallel_state.destroy_model_parallel()
        parallel_state.destroy_distributed_environment()
    assert shared_slice.get_engine_session() is None

    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="gloo"
        )
        world = parallel_state.get_world_group()
        assert type(world) is parallel_state.GroupCoordinator
        assert world.device_group is not borrowed
        assert pallas.get_pallas_mesh is original
    finally:
        parallel_state.destroy_distributed_environment()


@pytest.mark.parametrize("tp_size", [1, 4])
def test_parent_rejects_inherited_addresses_for_another_session(monkeypatch, tp_size):
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:1,localhost:2")
    with pytest.raises(ValueError, match="session of 8 workers"):
        dp_replicas.prepare_host_session(8 // tp_size, tp_size)


def test_single_engine_needs_no_replica_session(monkeypatch):
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    pick = Mock()
    monkeypatch.setattr(dp_replicas, "get_free_port", pick)
    dp_replicas.prepare_host_session(1, 1)
    pick.assert_not_called()
    assert "TORCH_TPU_SLICEBUILDER_ADDRESSES" not in os.environ


def test_tp1_session_keeps_distributed_initialization_engine_local(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.delenv("TORCH_TPU_TOPOLOGY", raising=False)
    monkeypatch.setattr(
        dp_replicas, "_resolve_single_host_tpu_topology", lambda size: "2,2,1,2"
    )
    seen = []
    tensor = Mock()
    tensor.item.side_effect = lambda: seen.append(dict(os.environ))
    monkeypatch.setattr(dp_replicas.torch, "ones", lambda *args, **kwargs: tensor)
    initialize = Mock()
    create_group = Mock()
    monkeypatch.setattr(dp_replicas.dist, "init_process_group", initialize)
    monkeypatch.setattr(dp_replicas.dist, "new_group", create_group)
    session = dp_replicas.ReplicaSession(3, 8, 1, 1, device=3)
    with session.initialize():
        assert os.environ["RANK"] == "3" and os.environ["WORLD_SIZE"] == "8"
    assert seen[0]["TPU_VISIBLE_DEVICES"] == "3"
    assert seen[0]["RANK"] == "3" and seen[0]["WORLD_SIZE"] == "8"
    assert os.environ["RANK"] == "0" and os.environ["WORLD_SIZE"] == "1"
    initialize.assert_not_called()
    create_group.assert_not_called()
    assert shared_slice.get_engine_session() is None


@pytest.mark.parametrize("tp_size", [1, 4])
def test_bad_session_topology_is_rejected_before_device_work(monkeypatch, tp_size):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", str(tp_size))
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "1,1,1,2")
    monkeypatch.setattr(
        dp_replicas, "_resolve_single_host_tpu_topology", lambda size: "2,2,1,2"
    )
    materialize = Mock()
    monkeypatch.setattr(dp_replicas.torch, "ones", materialize)
    session = dp_replicas.ReplicaSession(0, 8 // tp_size, tp_size, 1, device=0)
    with pytest.raises(ValueError, match="is not the topology"):
        with session.initialize():
            pass
    materialize.assert_not_called()
    assert os.environ["WORLD_SIZE"] == str(tp_size)


@pytest.mark.parametrize("tp_size", [1, 4])
@pytest.mark.parametrize("disaggregation_mode", ["null", "prefill", "decode"])
@pytest.mark.parametrize("speculative_algorithm", [None, "EAGLE"])
def test_worker_prepares_replicas_at_every_tp_size(
    monkeypatch, tp_size, disaggregation_mode, speculative_algorithm
):
    cfg = SimpleNamespace(
        device="tpu",
        dp_size=8 // tp_size,
        tp_size=tp_size,
        ep_size=tp_size,
        pp_size=1,
        nnodes=1,
        use_ray=False,
        base_gpu_id=0,
        gpu_id_step=1,
        attn_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        moe_dp_size=1,
        shared_experts_tp_size=None,
        # A draft worker builds its groups on the engine's precreated device groups.
        speculative_algorithm=speculative_algorithm,
        disaggregation_mode=disaggregation_mode,
        dist_timeout=17,
    )
    monkeypatch.delenv("SGLANG_PLATFORM", raising=False)
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("SGLANG_TPU_PD_COLOCATED", "1")
    monkeypatch.setattr("sglang_tpu.tpu_platform._resolving_view", lambda args: cfg)
    # The worker environment and the backend come after the session, whose
    # device choice they must not undo.
    bootstrap = []
    monkeypatch.setattr(
        "sglang_tpu.worker_env.monkey_patch_torch_tpu_env",
        lambda *args, **kwargs: bootstrap.append(
            ("env", "TPU_VISIBLE_DEVICES" in os.environ)
        ),
    )
    monkeypatch.setattr(
        TpuSRTPlatform, "init_backend", lambda self: bootstrap.append("backend")
    )
    monkeypatch.setattr(
        "sglang_tpu.worker_env.scope_aot_cache_by_dp_rank",
        lambda: bootstrap.append("aot cache"),
    )
    platform = TpuSRTPlatform()
    platform.prepare_worker(cfg, tp_rank=0, pp_rank=0, dp_rank=1)
    assert bootstrap == [("env", False), "backend", "aot cache"]
    session = platform._dp_replica_session
    assert (session.dp_rank, session.tp_size, session.device) == (1, tp_size, tp_size)
    assert (session.pp_size, session.engine_size) == (1, tp_size)
    assert session.timeout_seconds == 17
    assert "TPU_VISIBLE_DEVICES" not in os.environ
    assert "SGLANG_TPU_PD_COLOCATED" not in os.environ


def _pp2_replicas_cfg():
    return SimpleNamespace(
        device="tpu",
        dp_size=2,
        tp_size=2,
        ep_size=2,
        pp_size=2,
        nnodes=1,
        use_ray=False,
        base_gpu_id=0,
        gpu_id_step=1,
        attn_dp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        moe_dp_size=1,
        shared_experts_tp_size=None,
        dist_timeout=17,
    )


def test_pipeline_replicas_need_the_buffered_hand_off(monkeypatch):
    """The lockstep wave routes by session rank over one engine's mesh, which
    the second replica's ranks lie outside."""
    monkeypatch.delenv("SGLANG_PLATFORM", raising=False)
    monkeypatch.delenv("SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF", raising=False)
    with pytest.raises(ValueError, match="SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF"):
        dp_replicas.validate_dp_replicas(_pp2_replicas_cfg())
    monkeypatch.setenv("SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF", "1")
    dp_replicas.validate_dp_replicas(_pp2_replicas_cfg())


def test_worker_binds_pipeline_stage_devices_engine_by_engine(monkeypatch):
    cfg = _pp2_replicas_cfg()
    monkeypatch.delenv("SGLANG_PLATFORM", raising=False)
    monkeypatch.setenv("SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF", "1")
    monkeypatch.setattr("sglang_tpu.tpu_platform._resolving_view", lambda args: cfg)
    # Only the session is under test; skip the bootstrap that follows it.
    monkeypatch.setattr(
        "sglang_tpu.worker_env.monkey_patch_torch_tpu_env", lambda *a, **k: None
    )
    monkeypatch.setattr(TpuSRTPlatform, "init_backend", lambda self: None)
    monkeypatch.setattr(
        "sglang_tpu.worker_env.scope_aot_cache_by_dp_rank", lambda: None
    )
    platform = TpuSRTPlatform()
    platform.prepare_worker(cfg, tp_rank=1, pp_rank=1, dp_rank=1)
    session = platform._dp_replica_session
    # Engine 1 is devices 4..7; stage 1, TP rank 1 is its last.
    assert (session.device, session.engine_size) == (7, 4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
