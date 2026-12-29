"""Deployment-independent runner for SPMD-safe recipe verification."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path


def _parse_group(raw: object, world_size: int) -> tuple[int, ...] | None:
    if isinstance(raw, str):
        if not raw:
            return None
        try:
            ranks = [int(part) for part in raw.split(",")]
        except ValueError:
            return None
        if ",".join(map(str, ranks)) != raw:
            return None
    elif isinstance(raw, list):
        if not raw or any(isinstance(r, bool) or not isinstance(r, int) for r in raw):
            return None
        ranks = raw
    else:
        return None
    group = tuple(ranks)
    if len(set(group)) != len(group) or any(
        not 0 <= rank < world_size for rank in group
    ):
        return None
    return group


def _group_id(group: tuple[int, ...]) -> str:
    return ",".join(map(str, group))


def _valid_keys(keys: object) -> bool:
    return (
        isinstance(keys, list)
        and bool(keys)
        and all(isinstance(key, str) and bool(key) for key in keys)
    )


def _disjoint_groups(groups: Mapping[tuple[int, ...], list[str]]) -> set[int] | None:
    seen: set[int] = set()
    for group in groups:
        if seen.intersection(group):
            return None
        seen.update(group)
    return seen


def _stage_keys_agree(
    groups: Mapping[tuple[int, ...], list[str]],
    records: Sequence[Mapping[str, object]],
    world_size: int,
) -> bool:
    """Compare logical graph sets across compiler groups, never across PP stages."""
    topologies = set()
    for record in records:
        topology = record.get("topology")
        if not isinstance(topology, Mapping):
            return False
        sizes = tuple(topology.get(k) for k in ("pp_size", "tp_size", "attn_dp_size"))
        if any(type(size) is not int or size < 1 for size in sizes):
            return False
        topologies.add(sizes)
    if len(topologies) != 1:
        return False
    pp, tp, attn_dp = topologies.pop()
    if world_size % (pp * tp) or tp % attn_dp:
        return False

    attn_tp = tp // attn_dp
    stages: dict[int, set[str]] = {}
    for group, keys in groups.items():
        # WORLD is ordered by engine replica, PP stage, then TP rank. Attention
        # DP splits each stage's TP ranks into contiguous executable groups.
        coordinates = {(r // (pp * tp), r // tp % pp, r % tp // attn_tp) for r in group}
        if len(coordinates) != 1:
            return False
        _, stage, group_rank = coordinates.pop()
        logical = set()
        for key in keys:
            # Only the group index at the end of the op name is cache-local.
            # Keep the mesh width and the entire specialization after ':'.
            match = re.match(r"[^:]+_dp([0-9]+)_g([0-9]+):", key)
            if match:
                if attn_dp == 1 or match.groups() != (str(attn_dp), str(group_rank)):
                    return False
                key = key[: match.start(2)] + "0" + key[match.end(2) :]
            logical.add(key)
        if stages.setdefault(stage, logical) != logical:
            return False
    return True


def _worker_group_keys(
    workers: Sequence[Mapping[str, object]], world_size: int
) -> dict[str, list[str]]:
    """Check exact keys inside each compiler group and logical keys per stage."""
    if not workers:
        return {}
    groups: dict[tuple[int, ...], list[str]] = {}
    for item in workers:
        rank = item.get("rank")
        group = _parse_group(item.get("group_ranks"), world_size)
        keys = item.get("keys")
        if (
            group is None
            or isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank not in group
            or not _valid_keys(keys)
            or groups.setdefault(group, keys) != keys
        ):
            return {}
    if _disjoint_groups(groups) is None or not _stage_keys_agree(
        groups, workers, world_size
    ):
        return {}
    return {_group_id(group): keys for group, keys in groups.items()}


def _host_group_keys(
    results: Sequence[Mapping[str, object]], world_size: int
) -> dict[str, list[str]]:
    """Merge host group records, requiring agreement across multi-host groups
    and an exact disjoint partition of all ``world_size`` ranks."""
    groups: dict[tuple[int, ...], list[str]] = {}
    for result in results:
        raw_groups = result.get("group_keys")
        if not isinstance(raw_groups, Mapping) or not raw_groups:
            return {}
        host_ranks = set(result["ranks"])
        host_covered: set[int] = set()
        for raw_group, keys in raw_groups.items():
            group = _parse_group(raw_group, world_size)
            if (
                group is None
                or not host_ranks.intersection(group)
                or not _valid_keys(keys)
                or groups.setdefault(group, keys) != keys
            ):
                return {}
            host_covered.update(group)
        if not host_ranks.issubset(host_covered):
            return {}
    if _disjoint_groups(groups) != set(range(world_size)) or not _stage_keys_agree(
        groups, results, world_size
    ):
        return {}
    return {_group_id(group): keys for group, keys in groups.items()}


def verify_startup(
    command: Sequence[str],
    *,
    world_size: int,
    local_world_size: int,
    timeout: int,
    dump_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Launch one host's server in verification mode and check its worker results."""
    if not command or not 0 < local_world_size <= world_size or timeout <= 0:
        raise ValueError(
            "Verification requires a command, valid rank counts and timeout"
        )
    environment = {**os.environ, **(env or {})}
    root = (
        dump_dir
        if dump_dir is not None
        else Path(environment.get("VERIFY_SPMD_SAFE_DUMP_DIR", "/tmp/sglang-spmd-safe"))
    )
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="spmd-", dir=root))
    errors = []
    terminated_after_verification = False
    with subprocess.Popen(
        command,
        env={
            **environment,
            "VERIFY_SPMD_SAFE": "1",
            "VERIFY_SPMD_SAFE_DUMP_DIR": str(directory.resolve()),
        },
        start_new_session=True,
    ) as process:
        try:
            deadline = time.monotonic() + timeout
            while len(list(directory.glob("worker-*.json"))) < local_world_size:
                if process.poll() is not None:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(f"Verification startup exceeded {timeout}s")
                    break
                try:
                    process.wait(timeout=min(0.1, remaining))
                except subprocess.TimeoutExpired:
                    continue

            results = [
                json.loads(path.read_text()) for path in directory.glob("worker-*.json")
            ]
            errors.extend(
                dict.fromkeys(error for item in results for error in item["errors"])
            )
            ranks = sorted(item["rank"] for item in results)
            if not len(ranks) == len(set(ranks)) == local_world_size or any(
                not 0 <= rank < world_size for rank in ranks
            ):
                errors.append(
                    f"Expected {local_world_size} distinct local ranks, got {ranks}"
                )
            groups = _worker_group_keys(results, world_size)
            if not groups or any(
                not item["passed"] or item["world_size"] != world_size
                for item in results
            ):
                errors.append(
                    "SPMD verification failed or reported inconsistent results"
                )
            terminated_after_verification = (
                len(results) == local_world_size and process.poll() is None
            )
        finally:
            # Include descendants when a recipe uses a shell or launcher process.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    # A normal serving launcher may exit 1 on EOF when verification workers stop
    # before readiness. Only complete successful worker records admit that exit.
    if not terminated_after_verification and process.returncode not in (0, 1):
        errors.append(f"Server launcher exited with code {process.returncode}")
    result = {
        "passed": not errors,
        "ranks": ranks,
        "world_size": world_size,
        "keys": sorted({key for keys in groups.values() for key in keys}),
        "group_keys": groups,
        "topology": results[0]["topology"] if groups else None,
        "artifacts": str(directory),
        "errors": errors,
        "launcher_exit_code": process.returncode,
        "terminated_after_verification": terminated_after_verification,
    }
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"))
    # Publish the completion marker only after all its contents are visible.
    marker = directory / "result.json.tmp"
    marker.write_text(payload + "\n")
    marker.replace(directory / "result.json")
    print("SPMD_VERIFICATION_RESULT " + payload, flush=True)
    if errors:
        raise RuntimeError(f"SPMD verification failed: {directory}: {errors}")


def wait_for_verification(
    collect: Callable[[], Sequence[Path] | None], *, timeout: int
) -> None:
    """Collect one result per host; the adapter returns None until all hosts exit.

    The adapter raises on failed or restarted hosts and collects their artifacts.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result_files = collect()
        if result_files is not None:
            break
        time.sleep(5)
    else:
        raise TimeoutError(f"SPMD verification did not finish within {timeout}s")

    if not result_files:
        raise RuntimeError("No SPMD verification results")
    results = []
    for path in result_files:
        result = json.loads(path.read_text())
        if not result["passed"]:
            raise RuntimeError(f"{path}: {result['errors']}")
        results.append(result)
    reference = results[0]
    ranks = sorted(rank for result in results for rank in result["ranks"])
    if ranks != list(range(reference["world_size"])):
        raise RuntimeError(f"Incomplete or duplicate verification ranks: {ranks}")
    world_size = reference["world_size"]
    groups = _host_group_keys(results, world_size)
    if not groups or any(result["world_size"] != world_size for result in results):
        raise RuntimeError("Verification hosts reported inconsistent graph keys")
    unique_keys = {key for keys in groups.values() for key in keys}
    group_label = "group" if len(groups) == 1 else "groups"
    print(
        f"SPMD verification passed: {len(unique_keys)} graphs, "
        f"{len(groups)} {group_label}, {len(ranks)} ranks",
        flush=True,
    )


def run_recipes(
    recipes: Sequence[str],
    launch_recipe: Callable[[str, Path], None],
    *,
    output: Path | None = None,
) -> int:
    """Run recipes with an adapter receiving each recipe and artifact directory.

    The adapter invokes ``verify_startup`` per host, waits for completion, and
    cleans up even on failure. Remote adapters collect artifacts locally and use
    ``wait_for_verification`` to check completion across hosts.
    """
    if not recipes:
        raise ValueError("At least one SPMD-safe recipe is required")
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="tpu-spmd-safe-"))
    failed = []
    for index, recipe in enumerate(recipes):
        directory = output / f"{index}-{Path(recipe).stem}"
        directory.mkdir(parents=True)
        try:
            launch_recipe(recipe, directory)
        except Exception as error:
            failed.append(recipe)
            print(
                f"SPMD verification failed for {recipe}: {error}",
                file=sys.stderr,
                flush=True,
            )
    if failed:
        print(f"Failed recipes: {failed}; artifacts: {output}", file=sys.stderr)
    return int(bool(failed))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify one host's SPMD-safe startup")
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--local-world-size", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--dump-dir", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    verify_startup(
        command,
        world_size=args.world_size,
        local_world_size=args.local_world_size,
        timeout=args.timeout,
        dump_dir=args.dump_dir,
    )


if __name__ == "__main__":
    main()
