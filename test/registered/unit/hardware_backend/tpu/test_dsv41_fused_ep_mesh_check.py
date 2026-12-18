# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the fused-EP push mesh check (fused_ep_mesh_check.py): device-id
order and whole-chip placement on fake 2x2x1 and 2x2x2 topologies, the runtime
placement adapter, and the env modes.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import logging
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _topology(chips):
    """Device id -> ((slice, coords), core): two cores per chip, ids in chip order."""
    out = {}
    for n, coords in enumerate(chips):
        for core in range(2):
            out[2 * n + core] = ((0, coords), core)
    return out


CHIPS_2X2X1 = [(x, y, 0) for y in range(2) for x in range(2)]
CHIPS_2X2X2 = [(x, y, z) for z in range(2) for y in range(2) for x in range(2)]


def _problems(ids, locations, devices_per_chip=2, **kw):
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import (
        fused_ep_mesh_problems,
    )

    return fused_ep_mesh_problems(
        ids, locations, devices_per_chip=devices_per_chip, **kw
    )


@pytest.mark.parametrize("chips, n", [(CHIPS_2X2X1, 8), (CHIPS_2X2X2, 16)])
def test_ordered_whole_chip_mesh_is_clean(chips, n):
    assert _problems(list(range(n)), _topology(chips)) == []


@pytest.mark.parametrize(
    "placed",
    [
        list(range(8, 16)) + list(range(8)),  # head host owns global devices 8..15
        [0, 1, 4, 5, 6, 7, 2, 3] + list(range(8, 16)),  # a 2x2x1 host's rank -> device
    ],
)
def test_rank_aligned_non_ascending_mesh_is_clean(placed):
    """A Mosaic MESH id names a rank, so a mesh that follows the runtime's rank -> device
    map is valid in any device order; it must not be reported."""
    assert _problems(placed, _topology(CHIPS_2X2X2), rank_to_device=placed) == []


def test_partial_chips_and_duplicates_are_reported():
    topo = _topology(CHIPS_2X2X1)
    assert _problems([0, 1, 2], topo) == [
        "chip (0, (1, 0, 0)) holds cores [0] of the mesh, not all 2"
    ]
    assert "lists a device twice" in _problems([0, 1, 1, 2], topo)[0]
    dup_core = {0: ((0, (0, 0, 0)), 0), 1: ((0, (0, 0, 0)), 0)}
    assert _problems([0, 1], dup_core) == [
        "chip (0, (0, 0, 0)) lists core(s) twice: [0, 0]"
    ]


def test_mesh_must_follow_the_rank_to_device_map():
    topo, ids = _topology(CHIPS_2X2X1), list(range(8))
    swapped = [0, 1, 4, 5, 6, 7, 2, 3]
    bad = _problems(ids, topo, rank_to_device=swapped)
    assert bad == [
        "mesh positions [2, 3, 4, 5, 6, 7] differ from the runtime's rank -> device "
        "map [0, 1, 4, 5, 6, 7, 2, 3] (mesh [0, 1, 2, 3, 4, 5, 6, 7])"
    ]
    assert _problems(ids[:4], topo, rank_to_device=ids) == [
        "4 mesh devices for a world of 8"
    ]


def test_whole_chips_not_required_without_peers_or_cores():
    topo = _topology(CHIPS_2X2X1)
    assert _problems([0], topo) == []  # ep 1
    assert _problems([0, 1, 2], topo, devices_per_chip=1) == []  # one device per chip
    assert _problems([0, 1, 2], topo, devices_per_chip=None) == []  # unknown TPU
    assert (
        _problems([0, 1, 2], topo, whole_chips=False) == []
    )  # site without chip groups


def test_unknown_placement_checks_ids_only():
    assert _problems([2, 0, 1], None) == []
    assert "lists a device twice" in _problems([1, 1], None)[0]
    partial = {i: loc for i, loc in _topology(CHIPS_2X2X1).items() if i != 2}
    assert _problems([0, 1, 2, 3], partial) == [
        "no runtime placement for mesh devices [2]"
    ]


def _fake_dist_package(monkeypatch):
    """One fake torch_tpu._internal.distributed shared by both readers' fakes."""
    name = "torch_tpu._internal.distributed"
    dist = sys.modules.get(name)
    if not getattr(dist, "_mk_fake", False):
        dist = types.ModuleType(name)
        dist._mk_fake = True
        for parent in ("torch_tpu", "torch_tpu._internal"):
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        monkeypatch.setitem(sys.modules, name, dist)
    return dist


def _fake_runtime(monkeypatch, attrs):
    dist = _fake_dist_package(monkeypatch)
    dist.tpu_distributed = SimpleNamespace(global_device_attributes=attrs)


def test_runtime_adapter(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import fused_ep_mesh_check as mc

    dev = lambda i, coords, core, sl=None: SimpleNamespace(  # noqa: E731
        id=i, coords=coords, core_on_chip=core, slice_index=sl
    )
    _fake_runtime(
        monkeypatch,
        lambda: [
            dev(0, (0, 0, 0), 0),  # zero coords and core 0 are valid placement
            dev(1, (0, 0, 0), 1, sl=1),  # another slice, same coords: another chip
            dev(2, None, 0),  # unplaced device: dropped, the rest kept
        ],
    )
    assert mc._runtime_locations() == {0: ((0, (0, 0, 0)), 0), 1: ((1, (0, 0, 0)), 1)}
    _fake_runtime(monkeypatch, lambda: [])
    assert mc._runtime_locations() is None

    def broken():
        raise RuntimeError("runtime not initialized")

    _fake_runtime(monkeypatch, broken)
    assert mc._runtime_locations() is None


def _fake_assignment(monkeypatch, assigned):
    dist = _fake_dist_package(monkeypatch)
    mod = types.ModuleType("torch_tpu._internal.distributed.device_mesh")

    def get_device_assignment():
        if isinstance(assigned, Exception):
            raise assigned
        return assigned

    mod.get_device_assignment = get_device_assignment
    dist.device_mesh = mod
    monkeypatch.setitem(sys.modules, mod.__name__, mod)


def test_rank_map_reader_keeps_what_the_runtime_reports(monkeypatch):
    """Empty stays empty (the check decides what it means); unassigned slots stay None
    instead of crashing the reader; no map at all is unknown."""
    from sglang_tpu.models.deepseek_v41 import fused_ep_mesh_check as mc

    for assigned, want in (
        ([], []),
        ([0, 1, 3, 2], [0, 1, 3, 2]),
        ([0, 1, None, None], [0, 1, None, None]),
        (None, None),
        (RuntimeError("runtime not initialized"), None),
    ):
        _fake_assignment(monkeypatch, assigned)
        assert mc._rank_to_device() == want


def _placed(ids):
    """Runtime device attributes for a 2x2x2 topology, as global_device_attributes reports."""
    topo = _topology(CHIPS_2X2X2)
    return [
        SimpleNamespace(
            id=i, coords=topo[i][0][1], core_on_chip=topo[i][1], slice_index=None
        )
        for i in ids
    ]


def test_empty_rank_map_is_unknown_only_in_a_bare_process(monkeypatch, caplog):
    """On a 2-host slice a bare JAX process (no placement, no multi-rank torch.distributed)
    reports an empty rank map: unknown, so MESH_CHECK=2 must not refuse a good mesh. Once
    the runtime is active (it places devices, or torch.distributed is multi-rank), an
    empty map means the mesh was built before devices were assigned: refused, even for
    the 0..n-1 fallback mesh. Both readers run through their fake torch_tpu modules."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import fused_ep_mesh_check as mc

    monkeypatch.setattr(mc, "_devices_per_chip", lambda: 2)
    good, swapped = _mesh(list(range(16))), _mesh(list(range(8, 16)) + list(range(8)))
    _fake_assignment(monkeypatch, [])
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.override(2):
        _fake_runtime(monkeypatch, lambda: [])
        monkeypatch.setattr(mc, "_torch_distributed_multi_rank", lambda: False)
        with caplog.at_level(logging.INFO):
            mc.check_pallas_mesh(good, site="fused_ep", whole_chips=True)
        assert "placement=unknown rank_map=unknown" in caplog.text
        for placement, multi_rank in ((list(range(16)), False), ([], True)):
            _fake_runtime(monkeypatch, lambda p=placement: _placed(p))
            monkeypatch.setattr(
                mc, "_torch_distributed_multi_rank", lambda m=multi_rank: m
            )
            for mesh in (good, swapped):
                with pytest.raises(RuntimeError, match="rank -> device map is empty"):
                    mc.check_pallas_mesh(mesh, site="fused_ep", whole_chips=True)


def test_partial_rank_map_is_logged_not_raised_in_log_mode(monkeypatch, caplog):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import fused_ep_mesh_check as mc

    monkeypatch.setattr(mc, "_devices_per_chip", lambda: 2)
    _fake_runtime(monkeypatch, lambda: [])
    _fake_assignment(monkeypatch, list(range(8)) + [None] * 8)
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.override(1):
        with caplog.at_level(logging.WARNING):
            mc.check_pallas_mesh(
                _mesh(list(range(16))), site="fused_ep", whole_chips=True
            )
    assert "ok=False" in caplog.text and "rank_map=known" in caplog.text


def _mesh(ids):
    devices = np.empty(len(ids), dtype=object)
    devices[:] = [SimpleNamespace(id=i) for i in ids]
    return SimpleNamespace(devices=devices)


def test_env_modes(monkeypatch, caplog):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import fused_ep_mesh_check as mc

    calls = []

    def fake_locations():
        calls.append(1)
        return _topology(CHIPS_2X2X2)

    monkeypatch.setattr(mc, "_runtime_locations", fake_locations)
    monkeypatch.setattr(mc, "_devices_per_chip", lambda: 2)
    monkeypatch.setattr(mc, "_rank_to_device", lambda: list(range(16)))
    bad = _mesh(list(range(8, 16)) + list(range(8)))  # not the runtime's rank order
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.override(0):
        mc.check_pallas_mesh(
            bad, site="fused_ep", whole_chips=True
        )  # off: nothing read
    assert calls == []
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.override(1):
        with caplog.at_level(logging.WARNING):
            mc.check_pallas_mesh(bad, site="fused_ep", whole_chips=True)  # log only
    assert (
        "site=fused_ep_mesh_check mesh=fused_ep ok=False placement=known rank_map=known"
        in caplog.text
    )
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.override(2):
        with pytest.raises(
            RuntimeError, match="oproj_pair mesh validation failed: .*differ"
        ):
            mc.check_pallas_mesh(bad, site="oproj_pair", whole_chips=True)
        good = _mesh(list(range(16)))
        mc.check_pallas_mesh(good, site="fused_ep", whole_chips=True)  # passes
    assert len(calls) == 3


def _call_names(tree):
    """Names of the functions called anywhere in an AST (attribute or bare name)."""
    import ast

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            yield f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)


def test_every_pallas_mesh_builder_runs_the_check():
    """Each get_pallas_mesh call in DSV4.1 is matched by a check_pallas_mesh call in the
    same file: a new builder, or a removed check, would run unguarded on a 2-host mesh."""
    import ast
    import pathlib

    import sglang_tpu.models.deepseek_v41 as pkg

    counts = {}
    for path in sorted(pathlib.Path(pkg.__path__[0]).rglob("*.py")):
        names = list(_call_names(ast.parse(path.read_bytes())))
        built, checked = (
            names.count("get_pallas_mesh"),
            names.count("check_pallas_mesh"),
        )
        if built or checked:
            counts[path.name] = (built, checked)
    # The two-shot TP all-reduce (MESH-addressed remote DMA, TP layout 2) is outside the package.
    import sglang_tpu

    path = pathlib.Path(sglang_tpu.__path__[0]) / "twoshot_all_reduce.py"
    names = list(_call_names(ast.parse(path.read_bytes())))
    counts[path.name] = (
        names.count("get_pallas_mesh"),
        names.count("check_pallas_mesh"),
    )
    assert sum(b for b, _ in counts.values()) >= 9, counts
    assert {n: c for n, c in counts.items() if c[0] != c[1]} == {}, counts


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
