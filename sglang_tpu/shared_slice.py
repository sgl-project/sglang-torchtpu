# SPDX-License-Identifier: Apache-2.0
"""Engine-local device groups for DP replicas and independently launched engines.

The shared-slice launch path also supports an RL trainer sending weights over ICI.

Enabled by SGLANG_TPU_SHARED_SLICE="<slice rank offset>,<slice size>,<store host>:<store port>".
The trainer and this engine are two jobs of one slice: libtpu builds the slice from the slice-wide
RANK / WORLD_SIZE, while each job's torch.distributed world keeps its own ranks. Needs a torch_tpu
build with job-local worlds (TORCH_TPU_JOB_DEVICE_IDS), so neither job waits on the other's
programs, and a libtpu without the 0.0.49 SparseCore regression (0.0.48 works).
"""

import functools
import json
import logging
import math
import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, Optional

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import PrefixStore

from sglang.srt.environ import envs as core_envs
from sglang.srt.platforms.interface import WeightUpdateReceiver
from sglang_tpu.envs import envs
from sglang_tpu.patches import validate_shared_slice_topology

logger = logging.getLogger(__name__)

ENV_VAR = "SGLANG_TPU_SHARED_SLICE"
BACKEND_NAME = "tpu_shared_slice"
TRANSFER_ALIGN_BYTES = 4096
_TIMEOUT = timedelta(minutes=30)


@dataclass(frozen=True)
class SharedSlice:
    rank_offset: int
    size: int
    store_host: str
    store_port: int


@dataclass(frozen=True)
class JobRank:
    rank: int
    size: int


def spec() -> Optional[SharedSlice]:
    value = os.environ.get(ENV_VAR)
    if not value:
        return None
    offset, size, address = value.split(",")
    host, port = address.rsplit(":", 1)
    return SharedSlice(int(offset), int(size), host, int(port))


def check_world_groups(context: str = "multi-engine shared slices") -> None:
    """Refuse features that build groups over the default world, which other
    engines or the caller share."""
    # Verification creates a slice-wide Gloo group before exiting. Other
    # engines may be serving rather than verifying and will never join it.
    if os.environ.get("VERIFY_SPMD_SAFE") == "1":
        raise ValueError(f"Disable VERIFY_SPMD_SAFE for {context}")
    # Node fan-out creates Gloo groups over the default world. Independent
    # engines would reuse group names in the same slice-wide store.
    if core_envs.SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST.get():
        raise ValueError(
            f"Disable SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST for {context}"
        )
    # The checker discovers its Gloo groups with a default-world gather.
    if core_envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.get():
        raise ValueError(f"Disable SGLANG_ENABLE_RANK_CONSENSUS_CHECKER for {context}")


class SharedSliceStorageGuard:
    """HiCache storage creates world-wide sync groups, even on runtime attach."""

    def attach_storage_backend(self, *args, **kwargs):
        if envs.SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE.get():
            raise ValueError("HiCache storage cannot span independent TPU engines")
        return super().attach_storage_backend(*args, **kwargs)


def _host_width(shared: SharedSlice) -> int:
    hosts = [h for h in os.environ.get("TPU_WORKER_HOSTNAMES", "").split(",") if h]
    width = int(os.environ.get("TORCH_TPU_DEVICES_PER_HOST", 8))
    if len(hosts) > 1:
        if (
            width <= 0
            or len(hosts) * width != shared.size
            or len(set(hosts)) != len(hosts)
        ):
            raise ValueError("TPU_WORKER_HOSTNAMES must describe the full shared slice")
        return width
    if shared.size <= 0 or shared.size > width:
        raise ValueError("Single-host slice must fit TORCH_TPU_DEVICES_PER_HOST")
    return shared.size


def validate_multi_engine_launch(cfg) -> None:
    """Check the shared rendezvous before parents can pick engine-local ports."""
    if not envs.SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE.get():
        return
    shared = spec()
    if shared is None:
        raise ValueError(f"Multi-engine serving requires {ENV_VAR}")
    check_world_groups()
    # Ray builds fresh engine-local endpoints instead of inheriting the slice's.
    if cfg.use_ray:
        raise ValueError("Disable --use-ray for multi-engine shared slices")
    # The encoder creates a cache sync group via a default-world gather.
    if cfg.encoder_only and cfg.tp_size > 1 and cfg.enable_mm_global_cache:
        raise ValueError(
            "Disable --enable-mm-global-cache for shared-slice TP encoders"
        )
    if cfg.hicache_storage_backend is not None:
        raise ValueError(
            "Disable --hicache-storage-backend for multi-engine shared slices"
        )
    pp_size, tp_size = cfg.pp_size, cfg.tp_size
    # The lockstep wave passes slice ranks to an engine-sized permutation.
    if pp_size > 1 and not envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get():
        raise ValueError(
            "Shared-slice PP requires SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF=1"
        )
    # Buffered stages run independently. A TP collective on the full engine
    # mesh would wait for stages that are still waiting for their input.
    if pp_size > 1 and tp_size > 1:
        raise ValueError("Shared-slice pipeline stages require TP1")
    width = _host_width(shared)
    size = pp_size * tp_size
    start = shared.rank_offset
    # Engine ranks are contiguous and split evenly by the launcher. A partial
    # host must stay on one node; a spanning engine must own whole hosts.
    if (
        start < 0
        or size <= 0
        or start + size > shared.size
        or not 0 <= cfg.node_rank < cfg.nnodes
        or (cfg.nnodes == 1 and start % width + size > width)
        or (cfg.nnodes > 1 and (start % width or size != width * cfg.nnodes))
    ):
        raise ValueError(
            f"Engine ranks [{start}, {start + size}) do not fit --nnodes={cfg.nnodes} "
            f"with {width} devices per host"
        )
    if width < shared.size:
        # _prepare_tpu_env rebuilds the endpoints from the ordered host list.
        validate_shared_slice_topology(shared.size)
        expected_host = start // width + cfg.node_rank
        if os.environ.get("TPU_WORKER_ID") != str(expected_host):
            raise ValueError(
                f"Engine node {cfg.node_rank} must run on TPU_WORKER_ID={expected_host}"
            )
    else:
        addresses = os.environ.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", "").split(",")
        if (
            not all(addresses)
            or len(addresses) != shared.size
            or len(set(addresses)) != shared.size
        ):
            raise ValueError(
                "All engines must inherit the same TORCH_TPU_SLICEBUILDER_ADDRESSES "
                f"with {shared.size} distinct endpoints"
            )


def enter_slice_env(shared: SharedSlice) -> JobRank:
    """Use slice-wide ranks for startup, but select devices within the physical host."""
    job = JobRank(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
    slice_rank = shared.rank_offset + job.rank
    local_world = shared.size
    multi_engine = envs.SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE.get()
    if multi_engine:
        # The worker's LOCAL_WORLD_SIZE is engine-local: two engines on the
        # same host would otherwise both start binding devices at zero.
        check_world_groups()
        local_world = _host_width(shared)
        os.environ["TORCH_TPU_TIER2_COMPILATION_CACHE"] = "disabled"
    os.environ["RANK"] = str(slice_rank)
    os.environ["WORLD_SIZE"] = str(shared.size)
    os.environ["LOCAL_RANK"] = str(slice_rank % local_world)
    os.environ["LOCAL_WORLD_SIZE"] = str(local_world)
    if multi_engine:
        # A single visible device overrides LOCAL_RANK in TorchTPU. Replace
        # engine-local pins (notably TP1's default of zero) before discovery.
        os.environ["TPU_VISIBLE_DEVICES"] = os.environ["LOCAL_RANK"]
        os.environ["TPU_VISIBLE_CHIPS"] = os.environ["LOCAL_RANK"]
    return job


class SharedSliceBucket(list[tuple[str, torch.Tensor]]):
    """One rank's partial update. Disk checkpoint iterators never carry this marker."""


class SharedSliceReceiver(WeightUpdateReceiver):
    """Receives each update bucket from one trainer rank: the one the trainer posted for this slice rank."""

    def __init__(
        self,
        backend: dist.ProcessGroup,
        store: dist.Store,
        src_slice_rank: int,
        slice_rank: int,
    ):
        self._backend = backend
        self._store = store
        self._src_slice_rank = src_slice_rank
        self._slice_rank = slice_rank
        self._next_tag = 0

    def receive(
        self,
        names: list[str],
        dtypes: list[str | torch.dtype],
        shapes: list[list[int]],
        device: torch.device | str,
    ) -> list[tuple[str, torch.Tensor]]:
        """Ignores names (trainer rank 0's): the paired rank posts its own, as its experts differ."""
        dtypes = [_dtype(dtype) for dtype in dtypes]
        numels = [math.prod(shape) for shape in shapes]
        regions = packed_regions(numels, dtypes)
        offset, size = regions[-1]
        # the trainer packs a bucket into one int16 buffer: many small sends crash libtpu's
        # CopyToRemoteDevice, single large ones are fine
        packed = torch.empty((offset + size) // 2, dtype=torch.int16, device=device)
        # the tag also keys the names the paired trainer rank posts for this bucket
        self._next_tag += 1
        self._backend.recv([packed], self._src_slice_rank, self._next_tag).wait()
        # wait() returns once the buffer is announced, not once the data lands; a read waits for it,
        # and freeing the buffer before that crashes the sender
        packed[:1].cpu()
        key = bucket_names_key(self._src_slice_rank, self._slice_rank, self._next_tag)
        own_names = json.loads(self._store.get(key))
        self._store.delete_key(key)
        assert len(own_names) == len(shapes), (len(own_names), len(shapes))
        return SharedSliceBucket(
            (
                name,
                packed[offset // 2 : (offset + numel * dtype.itemsize) // 2]
                .view(dtype)
                .view(shape),
            )
            for name, dtype, shape, numel, (offset, _) in zip(
                own_names, dtypes, shapes, numels, regions
            )
        )


def packed_regions(
    numels: list[int], dtypes: list[torch.dtype]
) -> list[tuple[int, int]]:
    """(byte offset, padded byte size) of each tensor in a packed bucket: whole 4 KiB regions.

    The trainer lays its buffer out the same way.
    """
    regions, offset = [], 0
    for numel, dtype in zip(numels, dtypes):
        blocks = max(1, math.ceil(numel * dtype.itemsize / TRANSFER_ALIGN_BYTES))
        size = blocks * TRANSFER_ALIGN_BYTES
        regions.append((offset, size))
        offset += size
    return regions


def _dtype(dtype: str | torch.dtype) -> torch.dtype:
    return dtype if isinstance(dtype, torch.dtype) else getattr(torch, dtype)


@dataclass(frozen=True)
class EngineSession:
    """The slice ranks and borrowed groups visible to one serving engine."""

    rank_base: int
    engine_size: int
    device_groups: dict[tuple[int, ...], dist.ProcessGroup]
    # Pipeline replicas compile each stage on its own TP mesh.
    stage_local_mesh: bool = False


@dataclass
class _State:
    backend: Optional[dist.ProcessGroup] = None
    store: Optional[dist.Store] = None
    slice_rank: int = -1
    session: Optional[EngineSession] = None
    original_pallas_mesh: Optional[Callable] = None


# a worker process joins the slice once, at backend init, before any weight-update group exists
_state = _State()


def get_engine_session() -> Optional[EngineSession]:
    return _state.session


def check_no_engine_session() -> None:
    if _state.session is not None:
        raise RuntimeError("A TPU engine session is already active")


def set_engine_session(session: EngineSession) -> None:
    check_no_engine_session()
    _state.session = session


def clear_engine_session(session: EngineSession) -> None:
    if _state.session is not session:
        return
    if _state.original_pallas_mesh is not None:
        torch.tpu.pallas.get_pallas_mesh = _state.original_pallas_mesh
        _state.original_pallas_mesh = None
    _state.session = None


def default_pallas_mesh_to_engine(tp_group, tp_size: int) -> None:
    """Default unqualified Pallas meshes to the engine's TP group, not the slice."""
    # Only workers may load torch_tpu, which initializes the TPU runtime.
    import torch_tpu  # noqa: F401

    original = torch.tpu.pallas.get_pallas_mesh

    @functools.wraps(original)
    def get_pallas_mesh(axis_names, mesh_shape=None, process_group=None):
        if process_group is None and (
            mesh_shape is None or math.prod(mesh_shape) == tp_size
        ):
            process_group = tp_group
        return original(axis_names, mesh_shape, process_group)

    _state.original_pallas_mesh = original
    torch.tpu.pallas.get_pallas_mesh = get_pallas_mesh


@contextmanager
def process_pallas_mesh() -> Iterator[None]:
    """Give code outside the engine the process's own Pallas mesh default."""
    original = _state.original_pallas_mesh
    if original is None:
        yield
        return
    engine_mesh = torch.tpu.pallas.get_pallas_mesh
    torch.tpu.pallas.get_pallas_mesh = original
    try:
        yield
    finally:
        torch.tpu.pallas.get_pallas_mesh = engine_mesh


def _validate_engine_placements(
    slice_size: int, engine_specs: list[tuple[int, int]]
) -> None:
    covered: set[int] = set()
    for offset, size in engine_specs:
        if (
            size <= 0
            or (size & (size - 1)) != 0
            or slice_size % size != 0
            or offset < 0
            or offset + size > slice_size
            or offset % size != 0
        ):
            raise ValueError(
                f"Invalid shared-slice engine placement (offset={offset}, size={size}) "
                f"for slice_size={slice_size}: size must be a power of 2 dividing slice_size "
                f"and offset must be aligned to size"
            )
        ranks = range(offset, offset + size)
        if any(r in covered for r in ranks):
            raise ValueError(
                f"Overlapping shared-slice engine placement (offset={offset}, size={size})"
            )
        covered.update(ranks)
    if len(covered) != slice_size:
        raise ValueError(
            f"Shared-slice engine placements cover {len(covered)} of {slice_size} ranks"
        )


def _distributed_backend():
    # Only workers may import torch_tpu, which initializes the TPU runtime.
    from torch_tpu._internal.distributed import tpu_distributed

    return tpu_distributed


def join(shared: SharedSlice, job: JobRank) -> None:
    """Join the slice and open the slice-wide backend; restores the job's RANK / WORLD_SIZE.

    When `SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE=1`, builds uniform per-engine `dist.new_group`
    device subgroups for independent multi-engine serving and publishes a unique per-slice UUID
    to `SGLANG_TPU_ICI_SLICE_ID`. Otherwise preserves the RL-trainer `PrefixStore(BACKEND_NAME)`
    contract unchanged.
    """
    check_no_engine_session()
    tpu_distributed = _distributed_backend()
    slice_rank = shared.rank_offset + job.rank
    # starts the runtime, which joins the slice
    device_id = tpu_distributed.global_device_id()
    store = dist.TCPStore(
        shared.store_host, shared.store_port, shared.size, slice_rank == 0, _TIMEOUT
    )
    store.set(f"device:{slice_rank}", str(device_id))
    job_device_ids = ",".join(
        store.get(f"device:{shared.rank_offset + rank}").decode()
        for rank in range(job.size)
    )

    if not envs.SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE.get():
        os.environ["TORCH_TPU_JOB_DEVICE_IDS"] = job_device_ids
        _state.backend = tpu_distributed.create_process_group(
            PrefixStore(BACKEND_NAME, store), slice_rank, shared.size, _TIMEOUT
        )
        _state.store, _state.slice_rank = store, slice_rank
        os.environ["RANK"] = os.environ["LOCAL_RANK"] = str(job.rank)
        os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = str(job.size)
        logger.info(
            "Joined the shared TPU slice as rank %d of %d (job devices %s)",
            slice_rank,
            shared.size,
            os.environ["TORCH_TPU_JOB_DEVICE_IDS"],
        )
        return

    if slice_rank == 0:
        slice_uuid = envs.SGLANG_TPU_ICI_SLICE_ID.get() or f"tpu-slice-{uuid.uuid4()}"
        store.set("ici_slice_id", slice_uuid)
    os.environ["SGLANG_TPU_ICI_SLICE_ID"] = store.get("ici_slice_id").decode()

    store.set(f"engine_spec:{slice_rank}", json.dumps([shared.rank_offset, job.size]))
    engine_specs: list[tuple[int, int]] = sorted(
        {
            tuple(json.loads(store.get(f"engine_spec:{r}").decode()))
            for r in range(shared.size)
        }
    )
    _validate_engine_placements(shared.size, engine_specs)

    if not dist.is_initialized():
        dist.init_process_group(
            "tpu_dist",
            store=PrefixStore("shared_slice_pg", store),
            rank=slice_rank,
            world_size=shared.size,
            timeout=_TIMEOUT,
        )
    _state.backend = dist.group.WORLD
    device_groups: dict[tuple[int, ...], dist.ProcessGroup] = {}

    # TorchTPU's create_process_group() runs a slice-wide SPMD gather across all
    # world ranks and requires every subgroup in a round to share the same size
    # while cleanly partitioning [0, shared.size).
    rounds: list[list[tuple[int, ...]]] = []
    max_sz = max(sz for _, sz in engine_specs)
    sub = 1
    while sub <= max_sz:
        if shared.size % sub == 0:
            rounds.append(
                [
                    tuple(range(start, start + sub))
                    for start in range(0, shared.size, sub)
                ]
            )
            if sub > 1:
                stride_round: list[tuple[int, ...]] = []
                covered: set[int] = set()
                has_strided = False
                for off, sz in engine_specs:
                    if sz > sub and sz % sub == 0:
                        has_strided = True
                        stride = sz // sub
                        for start in range(stride):
                            grp = tuple(off + start + i * stride for i in range(sub))
                            stride_round.append(grp)
                            covered.update(grp)
                if has_strided:
                    rem = [r for r in range(shared.size) if r not in covered]
                    for i in range(0, len(rem), sub):
                        stride_round.append(tuple(rem[i : i + sub]))
                    rounds.append(stride_round)
        sub *= 2

    my_lo, my_hi = shared.rank_offset, shared.rank_offset + job.size
    for round_groups in rounds:
        for ranks in round_groups:
            group = dist.new_group(list(ranks), backend="tpu_dist", timeout=_TIMEOUT)
            if (
                slice_rank in ranks
                and all(my_lo <= r < my_hi for r in ranks)
                and ranks not in device_groups
            ):
                device_groups[ranks] = group

    os.environ["TORCH_TPU_JOB_DEVICE_IDS"] = job_device_ids
    my_world = tuple(range(shared.rank_offset, shared.rank_offset + job.size))
    default_pallas_mesh_to_engine(device_groups[my_world], job.size)
    set_engine_session(EngineSession(shared.rank_offset, job.size, device_groups))
    _state.store, _state.slice_rank = store, slice_rank
    os.environ["RANK"] = str(job.rank)
    os.environ["WORLD_SIZE"] = str(job.size)
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", str(job.size)))
    if job.size <= local_world:
        os.environ["LOCAL_RANK"] = str(job.rank)
        os.environ["LOCAL_WORLD_SIZE"] = str(job.size)
    logger.info(
        "Joined the shared TPU slice %s as rank %d of %d (engines=%s, job devices=%s)",
        os.environ["SGLANG_TPU_ICI_SLICE_ID"],
        slice_rank,
        shared.size,
        engine_specs,
        os.environ["TORCH_TPU_JOB_DEVICE_IDS"],
    )


def joined() -> bool:
    return _state.backend is not None


def receiver(tp_rank: int) -> SharedSliceReceiver:
    """Receives from the slice rank the trainer posted for this rank, else from slice rank tp_rank.

    The trainer picks each engine rank's sender, so trainer and engine sizes need not match; it
    posts them before it opens the weight-update group.
    """
    assert _state.backend is not None, f"{ENV_VAR} is unset or the slice was not joined"
    key = source_rank_key(_state.slice_rank)
    src_slice_rank = (
        int(_state.store.get(key)) if _state.store.check([key]) else tp_rank
    )
    return SharedSliceReceiver(
        _state.backend,
        _state.store,
        src_slice_rank=src_slice_rank,
        slice_rank=_state.slice_rank,
    )


def bucket_names_key(src_slice_rank: int, dst_slice_rank: int, tag: int) -> str:
    """Store key under which the trainer posts a bucket's names."""
    return f"bucket_names:{src_slice_rank}:{dst_slice_rank}:{tag}"


def source_rank_key(dst_slice_rank: int) -> str:
    """Store key under which the trainer posts the slice rank that sends to dst_slice_rank."""
    return f"source_rank:{dst_slice_rank}"
