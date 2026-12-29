"""Compiler groups on the same pipeline stage must trace the same logical graphs."""

import json
import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.testing.spmd_safe import verify_startup, wait_for_verification

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


_WRITE_WORKERS = """
import json, os, sys
from pathlib import Path

directory = Path(os.environ["VERIFY_SPMD_SAFE_DUMP_DIR"])
for item in json.loads(sys.argv[1]):
    path = directory / f"worker-{item['rank']}.json"
    marker = path.with_suffix(".tmp")
    marker.write_text(json.dumps(item))
    marker.replace(path)
"""


def _worker(
    rank, group_ranks, keys, *, world_size=8, pp_size=1, tp_size=2, attn_dp_size=1
):
    return {
        "rank": rank,
        "topology": {
            "pp_size": pp_size,
            "tp_size": tp_size,
            "attn_dp_size": attn_dp_size,
        },
        "world_size": world_size,
        "group_ranks": None if group_ranks is None else list(group_ranks),
        "keys": list(keys),
        "passed": True,
        "errors": [],
    }


def _verify_host(directory, workers, *, world_size=8):
    verify_startup(
        [sys.executable, "-c", _WRITE_WORKERS, json.dumps(workers)],
        world_size=world_size,
        local_world_size=len(workers),
        timeout=30,
        dump_dir=directory,
    )
    return next(directory.glob("*/result.json"))


def _pp_workers():
    return [
        _worker(
            rank,
            [rank - rank % 2, rank - rank % 2 + 1],
            ["decoder", "vision"] if rank in (0, 1, 4, 5) else ["decoder"],
            pp_size=2,
        )
        for rank in range(8)
    ]


def test_pp2_tp2_dp2_accepts_stage_specific_groups(tmp_path):
    result = _verify_host(tmp_path, _pp_workers())
    wait_for_verification(lambda: [result], timeout=30)
    payload = json.loads(result.read_text())
    assert payload["keys"] == ["decoder", "vision"]
    assert sorted(payload["group_keys"]) == ["0,1", "2,3", "4,5", "6,7"]


@pytest.mark.parametrize("missing", [(1,), (4, 5)], ids=["peer", "whole-replica"])
def test_stage_missing_a_graph_fails(tmp_path, missing):
    workers = _pp_workers()
    for rank in missing:
        workers[rank]["keys"].remove("vision")
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers)


@pytest.mark.parametrize(
    "groups",
    [
        ([0, 2], [1, 3], [4, 6], [5, 7]),
        ([0, 4], [1, 5], [2, 6], [3, 7]),
    ],
    ids=["cross-stage", "cross-replica"],
)
def test_compiler_group_cannot_span_stages_or_replicas(tmp_path, groups):
    workers = [
        _worker(rank, group, ["decoder"], pp_size=2)
        for group in groups
        for rank in group
    ]
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers)


def test_stage_keys_must_agree_across_hosts(tmp_path):
    workers = _pp_workers()
    first = _verify_host(tmp_path / "a", workers[:4])
    # Keep the same union on both hosts, but move a graph to the wrong stage.
    for rank in (4, 5, 6, 7):
        workers[rank]["keys"] = ["decoder"] if rank < 6 else ["decoder", "vision"]
    second = _verify_host(tmp_path / "b", workers[4:])
    with pytest.raises(RuntimeError, match="inconsistent graph keys"):
        wait_for_verification(lambda: [first, second], timeout=30)


def _decode_workers():
    return [
        _worker(
            rank,
            [rank - rank % 2, rank - rank % 2 + 1],
            ["decoder", f'op_dp8_g{rank // 2}:[[64],"tpu:0"]'],
            world_size=16,
            tp_size=16,
            attn_dp_size=8,
        )
        for rank in range(16)
    ]


def test_two_host_attn_dp8_tp2_accepts_per_group_keys(tmp_path):
    workers = _decode_workers()
    first = _verify_host(tmp_path / "h0", workers[:8], world_size=16)
    second = _verify_host(tmp_path / "h1", workers[8:], world_size=16)
    wait_for_verification(lambda: [first, second], timeout=30)
    assert json.loads(second.read_text())["group_keys"]["8,9"] == workers[8]["keys"]


@pytest.mark.parametrize(
    "replacement",
    [
        None,
        'op_dp8_g0:[[64],"tpu:0"]',
        'op_dp4_g1:[[64],"tpu:0"]',
        'op_dp8_g1:[[32],"tpu:0"]',
    ],
    ids=["missing", "wrong-group", "wrong-mesh", "wrong-shape"],
)
def test_entire_attention_group_mismatch_fails(tmp_path, replacement):
    workers = _decode_workers()
    for rank in (2, 3):
        workers[rank]["keys"] = (
            ["decoder"] if replacement is None else ["decoder", replacement]
        )
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers[:8], world_size=16)


@pytest.mark.parametrize("key", ["op_g{}:[1]", 'op:["arg_dp8_g{}:1"]'])
def test_non_mesh_differences_are_not_normalized(tmp_path, key):
    workers = _decode_workers()
    for rank, worker in enumerate(workers):
        worker["keys"].append(key.format(rank // 2))
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers, world_size=16)


def test_multi_host_group_keys_must_agree_across_hosts(tmp_path):
    # A single TP8 group spans both hosts.
    host0 = [_worker(r, range(8), ["decoder"], tp_size=8) for r in range(4)]
    host1 = [
        _worker(r, range(8), ["decoder", "vision"], tp_size=8) for r in range(4, 8)
    ]
    first = _verify_host(tmp_path / "a", host0)
    second = _verify_host(tmp_path / "b", host1)
    with pytest.raises(RuntimeError, match="inconsistent graph keys"):
        wait_for_verification(lambda: [first, second], timeout=30)


def test_hosts_must_agree_on_topology(tmp_path):
    workers = _pp_workers()
    first = _verify_host(tmp_path / "a", workers[:4])
    for worker in workers[4:]:
        worker["topology"]["pp_size"] = 4
    second = _verify_host(tmp_path / "b", workers[4:])
    with pytest.raises(RuntimeError, match="inconsistent graph keys"):
        wait_for_verification(lambda: [first, second], timeout=30)


@pytest.mark.parametrize(
    ("rank0_group", "rank1_group"),
    [
        ([0, 1], [0, 2]),
        ([0, 1, 2, 3], [0, 1, 2, 3]),
        (None, [0, 1]),
        ([0, 0], [0, 1]),
        ([0, 4], [0, 1]),
    ],
    ids=[
        "rank-not-in-group",
        "overlapping-groups",
        "missing-group-ranks",
        "duplicate-rank",
        "out-of-range-rank",
    ],
)
def test_invalid_local_group_ranks_fail(tmp_path, rank0_group, rank1_group):
    workers = [
        _worker(0, rank0_group, ["decoder"], world_size=4),
        _worker(1, rank1_group, ["decoder"], world_size=4),
        _worker(2, [2, 3], ["decoder"], world_size=4),
        _worker(3, [2, 3], ["decoder"], world_size=4),
    ]
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers, world_size=4)


@pytest.mark.parametrize(
    "bad_keys",
    [[], [""], [None], [{"k": 1}]],
    ids=["empty-list", "empty-string", "none-key", "unhashable-key"],
)
def test_invalid_worker_keys_fail(tmp_path, bad_keys):
    workers = [
        _worker(0, [0, 1], bad_keys, world_size=2),
        _worker(1, [0, 1], bad_keys, world_size=2),
    ]
    with pytest.raises(RuntimeError, match="inconsistent results"):
        _verify_host(tmp_path, workers, world_size=2)
    payload = json.loads(next(tmp_path.glob("*/result.json")).read_text())
    assert payload["passed"] is False


def test_overlapping_groups_across_hosts_fail(tmp_path):
    host0 = [_worker(r, range(6), ["decoder"], tp_size=8) for r in range(4)]
    host1 = [_worker(r, range(4, 8), ["decoder"], tp_size=8) for r in range(4, 8)]
    first = _verify_host(tmp_path / "a", host0)
    second = _verify_host(tmp_path / "b", host1)
    with pytest.raises(RuntimeError, match="inconsistent graph keys"):
        wait_for_verification(lambda: [first, second], timeout=30)


@pytest.mark.parametrize(
    ("host0_payload", "host1_payload"),
    [
        (
            {
                "passed": True,
                "world_size": 4,
                "ranks": [0, 1],
                "keys": ["decoder"],
                "errors": [],
            },
            {
                "passed": True,
                "world_size": 4,
                "ranks": [2, 3],
                "keys": ["decoder"],
                "group_keys": {"2,3": ["decoder"]},
                "errors": [],
            },
        ),
        (
            {
                "passed": True,
                "world_size": 4,
                "ranks": [0, 1],
                "keys": ["decoder"],
                "group_keys": {"0,1": ["decoder"], "2,3": ["decoder"]},
                "errors": [],
            },
            {
                "passed": True,
                "world_size": 4,
                "ranks": [2, 3],
                "keys": ["decoder"],
                "group_keys": {"2,3": ["decoder"]},
                "errors": [],
            },
        ),
        (
            {
                "passed": True,
                "world_size": 4,
                "ranks": [0, 2],
                "keys": ["decoder"],
                "group_keys": {"0,1": ["decoder"]},
                "errors": [],
            },
            {
                "passed": True,
                "world_size": 4,
                "ranks": [1, 3],
                "keys": ["decoder"],
                "group_keys": {"0,1": ["decoder"], "2,3": ["decoder"]},
                "errors": [],
            },
        ),
        (
            {
                "passed": True,
                "world_size": 4,
                "ranks": [0, 1],
                "keys": ["decoder"],
                "group_keys": {"0,1": ["decoder"]},
                "errors": [],
            },
            {
                "passed": True,
                "world_size": 8,
                "ranks": [2, 3],
                "keys": ["decoder"],
                "group_keys": {"2,3": ["decoder"]},
                "errors": [],
            },
        ),
    ],
    ids=[
        "missing-group-keys",
        "foreign-group",
        "uncovered-host-rank",
        "world-size-mismatch",
    ],
)
def test_malformed_host_group_keys_fail(tmp_path, host0_payload, host1_payload):
    first = tmp_path / "h0.json"
    second = tmp_path / "h1.json"
    topology = {"pp_size": 1, "tp_size": 2, "attn_dp_size": 1}
    first.write_text(json.dumps(dict(host0_payload, topology=topology)))
    second.write_text(json.dumps(dict(host1_payload, topology=topology)))
    with pytest.raises(RuntimeError, match="inconsistent graph keys"):
        wait_for_verification(lambda: [first, second], timeout=30)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
