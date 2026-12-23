# SPDX-License-Identifier: Apache-2.0
"""Check a DSV4.1 Pallas mesh before a multi-host (2x2x2) run misroutes on it.

Every get_pallas_mesh builder calls check_pallas_mesh (fused-EP push, o-proj / qb_rope
chip pairs, Engram, Markov, vocab head). TorchTPU meshes are rank-aligned: mesh position
i is rank i and holds the device the runtime placed rank i on, and a Mosaic
DeviceIdType.MESH id names a rank, so a non-ascending placement is valid (one 2x2x1 host
maps rank -> device [0, 1, 4, 5, 6, 7, 2, 3]; a launcher may put the head host on 8..15).
The invariants are therefore rank alignment (distinct ids, position i == the runtime's
device for rank i, a world-sized mesh) and, where a site groups ranks by chip (pair
kernels), whole chips. Ascending order is only logged.

The mesh devices torch_tpu hands back are mocks carrying only an id, so chip and core
come from the runtime by id (as sglang_tpu/pp_stage_chips.py does). Passing this check
does not prove the executable's partition-to-device assignment matches; that needs the
multi-process hardware probe.

SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK: 0 off (default), 1 log the problems, 2 raise.
Read once per op build (the op is cached), so set it at startup.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

# (slice index, chip coords) -> core on chip, per device id.
DeviceLocation = tuple[tuple[int, tuple[int, ...]], int]


def fused_ep_mesh_problems(
    mesh_device_ids: Sequence[int],
    locations: Mapping[int, DeviceLocation] | None,
    *,
    devices_per_chip: int | None,
    rank_to_device: Sequence[int | None] | None = None,
    whole_chips: bool = True,
    runtime_active: bool = False,
) -> list[str]:
    """Problems that would break rank-aligned peer addressing or a site's chip groups.

    mesh_device_ids: the mesh's devices in mesh order. locations: device id ->
    ((slice, coords), core) for the devices the runtime places, or None when it
    reports no placement (then only the ids are checked). rank_to_device: the
    runtime's rank -> device map; the op feeds rank r the shard at mesh position r.
    An empty map is unknown in a bare JAX process, and a problem once the runtime is
    active (it places devices, or ``runtime_active``: multi-rank torch.distributed),
    since the mesh was then built before devices were assigned.
    Whole chips are required only when ``whole_chips`` (the site groups ranks by chip),
    for a multi-device mesh on a TPU with more than one device per chip."""
    ids = list(mesh_device_ids)
    problems = []
    if len(set(ids)) != len(ids):
        problems.append(f"mesh lists a device twice: {ids}")
    placed = None if rank_to_device is None else list(rank_to_device)
    if placed == [] and (locations is not None or runtime_active):
        problems.append(
            "the runtime is active but its rank -> device map is empty "
            "(mesh built before device assignment)"
        )
    elif placed:
        if len(placed) != len(ids):
            problems.append(f"{len(ids)} mesh devices for a world of {len(placed)}")
        elif placed != ids:
            off = [r for r in range(len(ids)) if ids[r] != placed[r]]
            problems.append(
                f"mesh positions {off} differ from the runtime's rank -> device map "
                f"{placed} (mesh {ids})"
            )
    if locations is None:
        return problems
    missing = [i for i in ids if i not in locations]
    if missing:
        problems.append(f"no runtime placement for mesh devices {missing}")
        return problems
    if (
        not whole_chips
        or len(ids) <= 1
        or devices_per_chip is None
        or devices_per_chip <= 1
    ):
        return problems
    cores_by_chip: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i in ids:
        chip, core = locations[i]
        cores_by_chip.setdefault(chip, []).append(core)
    for chip, cores in sorted(cores_by_chip.items()):
        if len(set(cores)) != len(cores):
            problems.append(f"chip {chip} lists core(s) twice: {sorted(cores)}")
        elif len(cores) != devices_per_chip:
            problems.append(
                f"chip {chip} holds cores {sorted(cores)} of the mesh, not all "
                f"{devices_per_chip}"
            )
    return problems


def _runtime_locations() -> dict[int, DeviceLocation] | None:
    """Device id -> ((slice, coords), core) for every device the TPU runtime places,
    or None when it places none."""
    try:
        from torch_tpu._internal.distributed import tpu_distributed

        attrs = tpu_distributed.global_device_attributes()
    except (ImportError, AttributeError, RuntimeError):
        return None
    out = {}
    for d in attrs or ():
        if not d.coords or d.core_on_chip is None:
            continue
        out[int(d.id)] = (
            # The runtime reports a slice only on multi-slice jobs.
            (int(d.slice_index or 0), tuple(int(c) for c in d.coords)),
            int(d.core_on_chip),
        )
    return out or None


def _rank_to_device() -> list[int | None] | None:
    """The runtime's rank -> device map as reported; may be empty before assignment."""
    try:
        from torch_tpu._internal.distributed.device_mesh import get_device_assignment

        raw = get_device_assignment()
    except (ImportError, AttributeError, RuntimeError):
        return None
    if raw is None:
        return None
    # Unassigned slots stay None, so a partial map is reported as a mismatch, not a crash.
    return [None if d is None else int(d) for d in raw]


def _torch_distributed_multi_rank() -> bool:
    """Multi-rank torch.distributed: a served worker, whatever placement reports."""
    try:
        import torch.distributed as dist

        return dist.is_initialized() and dist.get_world_size() > 1
    except (ImportError, AttributeError, RuntimeError):
        return False


def _devices_per_chip() -> int | None:
    try:
        import torch

        return torch.tpu.get_device_properties().devices_per_chip
    except (ImportError, AttributeError, RuntimeError):
        return None


def check_pallas_mesh(mesh, *, site: str, whole_chips: bool) -> None:
    """Run fused_ep_mesh_problems on a built mesh per SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK;
    ``site`` names the builder in the log and the error; ``whole_chips`` says whether it
    groups ranks by chip."""
    from sglang_tpu.envs import envs as tpu_envs

    mode = int(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK.get())
    if mode <= 0:
        return
    ids = [int(d.id) for d in mesh.devices.reshape(-1)]
    locations = _runtime_locations()
    rank_map = _rank_to_device()
    problems = fused_ep_mesh_problems(
        ids,
        locations,
        devices_per_chip=_devices_per_chip(),
        rank_to_device=rank_map,
        whole_chips=whole_chips,
        runtime_active=_torch_distributed_multi_rank(),
    )
    (logger.warning if problems else logger.info)(
        "[dsv41] site=fused_ep_mesh_check mesh=%s ok=%s placement=%s rank_map=%s "
        "ascending=%s devices=%s problems=%s",
        site,
        not problems,
        "known" if locations is not None else "unknown",
        "known" if rank_map else "unknown",
        ids == sorted(ids),
        ids,
        problems,
    )
    if problems and mode >= 2:
        raise RuntimeError(f"{site} mesh validation failed: " + "; ".join(problems))
