# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm-project/vllm-torchtpu
# src/vllm_torchtpu/kernels/kimi_k3/collectives.py (PR #883, commit 589f394):
# the ring all-gather / reduce-scatter and the fused projection + reduce-scatter,
# generalized from a fixed 32-core 2x2x4 slice to any host-major TP mesh, row-tiled,
# with an f32 reduce-scatter wire and fp8 all-gather payloads.
"""Sequence-parallel (SP) prefill collectives over physical rings.

Each rank owns ``T / n`` consecutive rows of a prefill chunk (rank ``r`` owns rows
``[r * T / n, (r + 1) * T / n)``). Between layers the activations move with:

- ``all_gather_rows``: [T / n, H] per rank -> [T, H] on every rank;
- ``reduce_scatter_rows``: [T, H] partial sums per rank -> [T / n, H], the sum of
  every rank's partials for this rank's rows;
- ``project_reduce_scatter``: ([T, K] @ [K, H]) then ``reduce_scatter_rows``,
  the matmul overlapped with the ring.

A ring step moves one row block one hop. Several Hamiltonian cycles over the
slice's chips (each visiting both cores of a chip back to back), each driven in
both directions on its own column slice, keep several ICI links busy at once.
Every step is one grid iteration, so the ring has ``n - 1`` hops per tile.
"""

import functools
import logging
import math
import os

import numpy as np

logger = logging.getLogger(__name__)

# Pallas barrier id; distinct from every other Pallas collective's id (0-14 in use).
SP_COLLECTIVE_ID = 15

# Chip-level Hamiltonian cycles of each supported slice shape (chip index
# ((x * Y + y) * Z + z) over the slice's normalized chip coordinates).
# 2x2x4: the three cycles of vllm-torchtpu's K3 rings. 2x2x1 (one tpu7x host):
# its one square, driven twice so the column families stay balanced.
_CYCLES = {
    (2, 2, 4): (
        (0, 4, 12, 13, 14, 15, 7, 3, 11, 10, 2, 6, 5, 1, 9, 8),
        (0, 1, 9, 13, 14, 10, 2, 3, 11, 15, 7, 6, 5, 4, 12, 8),
        (0, 1, 2, 3, 7, 6, 14, 15, 11, 10, 9, 8, 12, 13, 5, 4),
    ),
    (2, 2, 1): ((0, 1, 3, 2), (0, 2, 3, 1)),
}

# Largest rows of one ring tile; each tile is one full ring pass. Bounded by VMEM:
# the reduce-scatter keeps 4 tile buffers (one input, one f32 sum, two in flight).
MAX_TILE_ROWS = 256


def ring_tables(devices) -> np.ndarray:
    """int32 [families, 3, n]: per cycle family, [0] mesh index -> ring position,
    [1] ring position -> mesh index, [2] mesh index -> row owner (identity: mesh
    index i owns rows block i). ``devices`` is the mesh's device list in order."""
    n = len(devices)
    coords = [sorted({d.coords[a] for d in devices}) for a in range(3)]
    shape = tuple(len(c) for c in coords)
    cycles = _CYCLES.get(shape)
    cores = {d.core_on_chip for d in devices}
    if cycles is None or cores != {0, 1} or n != 2 * len(cycles[0]):
        raise ValueError(
            f"SP rings support chip grids {sorted(_CYCLES)} with two cores per chip; "
            f"got {shape} with cores {sorted(cores)} over {n} devices"
        )
    physical_to_mesh = {}
    for i, d in enumerate(devices):
        x, y, z = (coords[a].index(d.coords[a]) for a in range(3))
        chip = (x * shape[1] + y) * shape[2] + z
        physical_to_mesh[chip * 2 + d.core_on_chip] = i
    if len(physical_to_mesh) != n:
        raise ValueError("duplicate physical cores in the mesh")
    tables = []
    for cycle in cycles:
        peers = tuple(physical_to_mesh[c * 2 + core] for c in cycle for core in (0, 1))
        positions = tuple(peers.index(i) for i in range(n))
        tables.append((positions, peers, tuple(range(n))))
    return np.asarray(tables, np.int32)


def _parse_dims(value: str | None) -> tuple[int, ...] | None:
    if not value:
        return None
    parts = tuple(int(p) for p in value.lower().replace("x", ",").split(",") if p.strip())
    if not parts or any(p <= 0 for p in parts):
        return None
    return parts


def _infer_chip_topology(
    world: int,
    topology: tuple[int, ...] | str | None = None,
    chips_per_host: tuple[int, int, int] | str | None = None,
    cores_per_chip: int = 2,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Resolve physical (X, Y, Z) chip grid and per-host chip bounds for a
    normalized host-major TPU mesh."""
    cph = (
        _parse_dims(chips_per_host)
        if isinstance(chips_per_host, str)
        else tuple(chips_per_host) if chips_per_host is not None else None
    )
    if cph is None:
        cph = _parse_dims(os.environ.get("TPU_CHIPS_PER_HOST_BOUNDS")) or (2, 2, 1)
    if len(cph) != 3:
        raise ValueError(f"Expected 3-D chips_per_host bounds, got {cph}")

    topo = (
        _parse_dims(topology)
        if isinstance(topology, str)
        else tuple(topology) if topology is not None else None
    )
    if topo is None:
        for env_name in ("TORCH_TPU_TOPOLOGY", "TPU_TOPOLOGY"):
            cand = _parse_dims(os.environ.get(env_name))
            if cand is not None and len(cand) >= 3:
                cand3 = cand[:3]
                if math.prod(cand3) * cores_per_chip == world:
                    topo = cand3
                    break
    if topo is None:
        # Standard tpu7x single-host (2x2x1 = 8 cores) and 4-host (2x2x4 = 32 cores).
        for shape in _CYCLES:
            if math.prod(shape) * cores_per_chip == world:
                topo = shape
                break
    if topo is None or len(topo) < 3:
        raise ValueError(f"Cannot infer chip topology for world={world}")
    chip_shape = (topo[0], topo[1], topo[2])
    if math.prod(chip_shape) * cores_per_chip != world:
        raise ValueError(
            f"Topology {chip_shape} x {cores_per_chip} cores != world {world}"
        )
    if any(s % c for s, c in zip(chip_shape, cph)):
        raise ValueError(
            f"Topology {chip_shape} not evenly tiled by chips_per_host {cph}"
        )
    return chip_shape, (cph[0], cph[1], cph[2])


class _SyntheticDevice:
    __slots__ = ("coords", "core_on_chip")

    def __init__(self, coords: tuple[int, int, int], core_on_chip: int):
        self.coords = coords
        self.core_on_chip = core_on_chip


def ring_tables_for_topology(
    world: int,
    *,
    topology: tuple[int, ...] | str | None = None,
    chips_per_host: tuple[int, int, int] | str | None = None,
    cores_per_chip: int = 2,
) -> np.ndarray:
    """Build physical ring tables for a normalized host-major TP mesh without
    querying live JAX device handles (used by TorchTPU's CPU export mesh whose
    ``_PallasDevice`` entries carry no ``.coords``).

    Matches ``sglang_tpu.node_normalization`` and TorchTPU's
    ``_calculate_topological_node_rank``: hosts ordered in (z, y, x) order,
    chips within each host in (lz, ly, lx) order, cores within each chip 0..1.
    """
    chip_shape, cph = _infer_chip_topology(
        world, topology=topology, chips_per_host=chips_per_host, cores_per_chip=cores_per_chip
    )
    hx_n, hy_n, hz_n = (s // c for s, c in zip(chip_shape, cph))
    cx, cy, cz = cph
    devices = [
        _SyntheticDevice((hx * cx + lx, hy * cy + ly, hz * cz + lz), core)
        for hz in range(hz_n)
        for hy in range(hy_n)
        for hx in range(hx_n)
        for lz in range(cz)
        for ly in range(cy)
        for lx in range(cx)
        for core in range(cores_per_chip)
    ]
    return ring_tables(devices)


def ring_tables_for_torch_world(world: int) -> np.ndarray:
    """Build physical ring tables aligned to torch_tpu's live rank-to-device map.

    Queries ``get_device_assignment()`` and ``global_device_attributes()`` so
    every ring hop is 1-hop in physical ICI space even when torch ranks follow a
    Z-order / snake permutation (e.g. ``[0, 1, 4, 5, 6, 7, 2, 3]`` on 2x2x1).
    Falls back to :func:`ring_tables_for_topology` when no live TPU runtime is
    attached (unit tests / offline compilation).
    """
    try:
        from torch_tpu._internal.distributed import tpu_distributed
        from torch_tpu._internal.distributed.device_mesh import (
            get_device_assignment,
        )

        rank_to_device = get_device_assignment()
        if len(rank_to_device) == world:
            devices_by_id = {
                d.id: d for d in tpu_distributed.global_device_attributes()
            }
            ordered = []
            for rank in range(world):
                dev = devices_by_id.get(rank_to_device[rank])
                if dev is None or not dev.coords or dev.core_on_chip is None:
                    ordered = []
                    break
                ordered.append(
                    _SyntheticDevice(
                        tuple(int(c) for c in dev.coords),
                        int(dev.core_on_chip),
                    )
                )
            if len(ordered) == world:
                return ring_tables(ordered)
    except Exception:
        pass
    return ring_tables_for_topology(world)


def _regions(rows: int, width: int, families: int):
    """(row begin, rows, column begin, columns) of each stream: 2 row groups x
    ``families`` column slices x 2 directions; stream s drives family (s // 2) %
    families in direction -1 (even s) or +1 (odd s)."""
    if rows % 64 or width % 128 or width < 128 * families:
        raise ValueError("SP rings need 64-row tiles and 128-column alignment")
    blocks = width // 128
    widths = [128 * (blocks // families + (i < blocks % families)) for i in range(families)]
    cols = [sum(widths[:i]) for i in range(families)]
    return tuple(
        ((2 * group + direction) * (rows // 4), rows // 4, cols[f], widths[f])
        for group in range(2)
        for f in range(families)
        for direction in range(2)
    )


def _enter(tables, positions, families: int, n: int):
    """Barrier with both ring neighbours of every family, then a second
    handshake so no peer writes before every neighbour's scratch exists."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    peers = [
        (tables[f, 1, (positions[f] + d) % n],)
        for f in range(families)
        for d in (-1, 1)
    ]
    barrier = pltpu.get_barrier_semaphore()
    for p in peers:
        pl.semaphore_signal(barrier, 1, device_id=p, device_id_type=pl.DeviceIdType.MESH)
    pl.semaphore_wait(barrier, len(peers))

    @functools.partial(pl.run_scoped, ready=pltpu.SemaphoreType.REGULAR)
    def _initialized(ready):
        for p in peers:
            pl.semaphore_signal(ready, 1, device_id=p, device_id_type=pl.DeviceIdType.MESH)
        pl.semaphore_wait(ready, len(peers))


def _all_gather_kernel(
    tables, x, out, load_sems, send_sems, recv_sems, credits, store_sems, payload,
    received, *, regions, families, n, buffers,
):
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tile = pl.program_id(0)
    step = pl.program_id(1)
    rank = lax.axis_index("model")
    positions = [tables[f, 0, rank] for f in range(families)]
    tile_rows = payload.shape[0]

    @pl.when(step == 0)
    def _start():
        _enter(tables, positions, families, n)
        for s, (begin, size, col, width) in enumerate(regions):
            pltpu.make_async_copy(
                x.at[pl.ds(tile * tile_rows + begin, size), pl.ds(col, width)],
                payload.at[pl.ds(begin, size), pl.ds(col, width)],
                load_sems.at[s],
            ).start()

    for s, (begin, size, col, width) in enumerate(regions):
        family = (s // 2) % families
        direction = -1 if s % 2 == 0 else 1
        pos = positions[family]
        target = (tables[family, 1, (pos + direction) % n],)
        source = (tables[family, 1, (pos - direction) % n],)
        rows, cols = pl.ds(begin, size), pl.ds(col, width)

        def remote(index, rows=rows, cols=cols, s=s, target=target):
            return pltpu.make_async_remote_copy(
                payload.at[rows, cols],
                received.at[index % buffers, rows, cols],
                send_sems.at[s],
                recv_sems.at[index % buffers, s],
                device_id=target,
                device_id_type=pl.DeviceIdType.MESH,
            )

        def store(index, rows=rows, cols=cols, s=s, family=family, direction=direction, pos=pos, begin=begin, size=size):
            owner_mesh = tables[family, 1, (pos - direction * index) % n]
            dest = tables[family, 2, owner_mesh]
            return pltpu.make_async_copy(
                payload.at[rows, cols],
                out.at[pl.ds(dest * x.shape[0] + tile * tile_rows + begin, size), cols],
                store_sems.at[s],
            )

        @pl.when(step == 0)
        def _seed(begin=begin, size=size, rows=rows, cols=cols, s=s):
            pltpu.make_async_copy(
                x.at[pl.ds(tile * tile_rows + begin, size), cols],
                payload.at[rows, cols],
                load_sems.at[s],
            ).wait()

        @pl.when(step > 0)
        def _receive(rows=rows, cols=cols, s=s, source=source, remote=remote, store=store):
            remote(step - 1).wait()
            store(step - 1).wait()
            payload.at[rows, cols][...] = received.at[(step - 1) % buffers, rows, cols][...]
            pl.semaphore_signal(credits.at[s], 1, device_id=source, device_id_type=pl.DeviceIdType.MESH)

        store(step).start()

        @pl.when(step < n - 1)
        def _forward(s=s, remote=remote):
            @pl.when(step >= buffers)
            def _acquire():
                pl.semaphore_wait(credits.at[s], 1)

            remote(step).start()

        @pl.when(step == n - 1)
        def _finish(s=s, store=store):
            store(step).wait()
            pl.semaphore_wait(credits.at[s], buffers)


def _reduce_scatter_kernel(
    tables, x_ref, o_ref, local_sems, send_sems, recv_sems, credits, store_sems,
    local_buf, payload, received, *, regions, families, n, buffers,
):
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tile = pl.program_id(0)
    step = pl.program_id(1)
    rank = lax.axis_index("model")
    positions = [tables[f, 0, rank] for f in range(families)]
    tile_rows = payload.shape[0]
    local_rows = o_ref.shape[0]
    same_dtype = payload.dtype == local_buf.dtype

    @pl.when(step == 0)
    def _start():
        _enter(tables, positions, families, n)

    descriptors, reads = [], []
    for s, (begin, size, col, width) in enumerate(regions):
        family = (s // 2) % families
        direction = -1 if s % 2 == 0 else 1
        pos = positions[family]
        target = (tables[family, 1, (pos + direction) % n],)
        source = (tables[family, 1, (pos - direction) % n],)
        # At step k this rank adds its partial of the rows owned by the rank
        # k + 1 hops upstream; after n - 1 hops the sum reaches the owner.
        owner_mesh = tables[family, 1, (pos - direction * (step + 1)) % n]
        owner = tables[family, 2, owner_mesh]
        rows, cols = pl.ds(begin, size), pl.ds(col, width)
        read = pltpu.make_async_copy(
            x_ref.at[pl.ds(owner * local_rows + tile * tile_rows + begin, size), cols],
            local_buf.at[rows, cols],
            local_sems.at[s],
        )
        read.start()
        reads.append(read)
        descriptors.append((target, source, rows, cols))

    for s, (target, source, rows, cols) in enumerate(descriptors):

        def remote(index, rows=rows, cols=cols, s=s, target=target):
            return pltpu.make_async_remote_copy(
                payload.at[rows, cols],
                received.at[index % buffers, rows, cols],
                send_sems.at[s],
                recv_sems.at[index % buffers, s],
                device_id=target,
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step > 0)
        def _wait(remote=remote):
            remote(step - 1).wait()

        reads[s].wait()

        @pl.when(step == 0)
        def _seed(rows=rows, cols=cols):
            payload.at[rows, cols][...] = local_buf.at[rows, cols][...].astype(payload.dtype)

        @pl.when(step > 0)
        def _add(rows=rows, cols=cols, s=s, source=source):
            payload.at[rows, cols][...] = (
                local_buf.at[rows, cols][...].astype(payload.dtype)
                + received.at[(step - 1) % buffers, rows, cols][...]
            )
            pl.semaphore_signal(credits.at[s], 1, device_id=source, device_id_type=pl.DeviceIdType.MESH)

        @pl.when(step < n - 1)
        def _forward(s=s, remote=remote):
            @pl.when(step >= buffers)
            def _acquire():
                pl.semaphore_wait(credits.at[s], 1)

            remote(step).start()

        @pl.when(step == n - 1)
        def _start_store(rows=rows, cols=cols, s=s):
            pl.semaphore_wait(credits.at[s], buffers)
            if same_dtype:
                src_vmem = payload.at[rows, cols]
            else:
                local_buf.at[rows, cols][...] = payload.at[rows, cols][...].astype(local_buf.dtype)
                src_vmem = local_buf.at[rows, cols]
            pltpu.make_async_copy(
                src_vmem,
                o_ref.at[pl.ds(tile * tile_rows + rows.start, rows.size), cols],
                store_sems.at[s],
            ).start()

    @pl.when(step == n - 1)
    def _wait_stores():
        for s, (_target, _source, rows, cols) in enumerate(descriptors):
            src_vmem = payload.at[rows, cols] if same_dtype else local_buf.at[rows, cols]
            pltpu.make_async_copy(
                src_vmem,
                o_ref.at[pl.ds(tile * tile_rows + rows.start, rows.size), cols],
                store_sems.at[s],
            ).wait()


def _reduce_scatter_pair_kernel(
    tables, xa_ref, xb_ref, oa_ref, ob_ref, local_sems, send_sems, recv_sems,
    credits, store_sems, local_buf, payload, received, *, regions, families, n, buffers,
):
    """Dual-input ring reduce-scatter reading non-straddling column regions from
    ``xa_ref`` and ``xb_ref`` and storing directly into ``oa_ref`` and ``ob_ref``
    without materializing ``concat([xa, xb], axis=-1)`` in HBM."""
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tile = pl.program_id(0)
    step = pl.program_id(1)
    rank = lax.axis_index("model")
    positions = [tables[f, 0, rank] for f in range(families)]
    tile_rows = payload.shape[0]
    local_rows = oa_ref.shape[0]
    same_dtype = payload.dtype == local_buf.dtype

    @pl.when(step == 0)
    def _start():
        _enter(tables, positions, families, n)

    descriptors, reads = [], []
    for s, (begin, size, col, width, src_id, src_col, family, direction) in enumerate(regions):
        pos = positions[family]
        target = (tables[family, 1, (pos + direction) % n],)
        source = (tables[family, 1, (pos - direction) % n],)
        owner_mesh = tables[family, 1, (pos - direction * (step + 1)) % n]
        owner = tables[family, 2, owner_mesh]
        rows, cols = pl.ds(begin, size), pl.ds(col, width)
        src_ref = xa_ref if src_id == 0 else xb_ref
        out_ref = oa_ref if src_id == 0 else ob_ref
        src_cols = pl.ds(src_col, width)
        read = pltpu.make_async_copy(
            src_ref.at[pl.ds(owner * local_rows + tile * tile_rows + begin, size), src_cols],
            local_buf.at[rows, cols],
            local_sems.at[s],
        )
        read.start()
        reads.append(read)
        descriptors.append((target, source, rows, cols, out_ref, src_cols))

    for s, (target, source, rows, cols, out_ref, src_cols) in enumerate(descriptors):

        def remote(index, rows=rows, cols=cols, s=s, target=target):
            return pltpu.make_async_remote_copy(
                payload.at[rows, cols],
                received.at[index % buffers, rows, cols],
                send_sems.at[s],
                recv_sems.at[index % buffers, s],
                device_id=target,
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step > 0)
        def _wait(remote=remote):
            remote(step - 1).wait()

        reads[s].wait()

        @pl.when(step == 0)
        def _seed(rows=rows, cols=cols):
            payload.at[rows, cols][...] = local_buf.at[rows, cols][...].astype(payload.dtype)

        @pl.when(step > 0)
        def _add(rows=rows, cols=cols, s=s, source=source):
            payload.at[rows, cols][...] = (
                local_buf.at[rows, cols][...].astype(payload.dtype)
                + received.at[(step - 1) % buffers, rows, cols][...]
            )
            pl.semaphore_signal(credits.at[s], 1, device_id=source, device_id_type=pl.DeviceIdType.MESH)

        @pl.when(step < n - 1)
        def _forward(s=s, remote=remote):
            @pl.when(step >= buffers)
            def _acquire():
                pl.semaphore_wait(credits.at[s], 1)

            remote(step).start()

        @pl.when(step == n - 1)
        def _start_store(rows=rows, cols=cols, s=s, out_ref=out_ref, src_cols=src_cols):
            pl.semaphore_wait(credits.at[s], buffers)
            if same_dtype:
                src_vmem = payload.at[rows, cols]
            else:
                local_buf.at[rows, cols][...] = payload.at[rows, cols][...].astype(local_buf.dtype)
                src_vmem = local_buf.at[rows, cols]
            pltpu.make_async_copy(
                src_vmem,
                out_ref.at[pl.ds(tile * tile_rows + rows.start, rows.size), src_cols],
                store_sems.at[s],
            ).start()

    @pl.when(step == n - 1)
    def _wait_stores():
        for s, (_target, _source, rows, cols, out_ref, src_cols) in enumerate(descriptors):
            src_vmem = payload.at[rows, cols] if same_dtype else local_buf.at[rows, cols]
            pltpu.make_async_copy(
                src_vmem,
                out_ref.at[pl.ds(tile * tile_rows + rows.start, rows.size), src_cols],
                store_sems.at[s],
            ).wait()


def _tile_rows(rows: int, *, step: int = 64, max_tile: int = MAX_TILE_ROWS) -> int:
    """Largest multiple of ``step`` dividing ``rows`` and at most ``max_tile``; 0 if none."""
    for t in range(min(rows, max_tile) // step * step, 0, -step):
        if rows % t == 0:
            return t
    return 0


def all_gather_rows_local(x, *, tables, families: int, n: int, collective_id: int = SP_COLLECTIVE_ID):
    """Per-rank body (inside shard_map over axis "model"): x [R, H] -> [n * R, H]
    by owner. Supports 2-byte payloads (bf16, uint16; 64-row tiles) and 1-byte
    payloads (fp8, uint8; 128-row tiles so each quarter-tile is 32 rows, matching
    TPU 8-bit VMEM sublane alignment)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    wire = x
    rows, width = wire.shape
    eb = x.dtype.itemsize
    if eb not in (1, 2):
        return jax.lax.all_gather(x, "model", axis=0, tiled=True)
    tile_step = 128 if eb == 1 else 64
    max_tile = 512 if (3 * 512 * width * eb <= 24 * 1024**2) else MAX_TILE_ROWS
    tile = _tile_rows(rows, step=tile_step, max_tile=max_tile)
    if not tile or width % 128 or width < 128 * families:
        return jax.lax.all_gather(x, "model", axis=0, tiled=True)
    regions = _regions(tile, width, families)
    streams, buffers = len(regions), 2
    out = pl.pallas_call(
        functools.partial(_all_gather_kernel, regions=regions, families=families, n=n, buffers=buffers),
        out_shape=jax.ShapeDtypeStruct((n * rows, width), wire.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // tile, n),
            in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((buffers, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.VMEM((tile, width), wire.dtype),
                pltpu.VMEM((buffers, tile, width), wire.dtype),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=3 * tile * width * eb + 8 * 1024**2,
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        name=f"sp_ring_all_gather_n{n}",
    )(jnp.asarray(tables, jnp.int32), wire)
    return out


def all_gather_topk_local(
    topk_weights,
    topk_ids,
    *,
    tables,
    families: int,
    n: int,
    collective_id: int = SP_COLLECTIVE_ID,
):
    """Per-rank body: gather local ``(topk_weights [R, K] f32, topk_ids [R, K] i32)``
    bit-exact across the physical ring by bitcasting both to ``uint16``."""
    import jax
    import jax.numpy as jnp

    rows, k = topk_weights.shape
    w_u16 = jax.lax.bitcast_convert_type(topk_weights, jnp.uint16).reshape(rows, 2 * k)
    i_u16 = jax.lax.bitcast_convert_type(topk_ids, jnp.uint16).reshape(rows, 2 * k)
    packed = jnp.concatenate([w_u16, i_u16], axis=-1)  # [R, 4*K] uint16
    min_width = max(128 * families, ((4 * k + 127) // 128) * 128)
    pad = min_width - packed.shape[1]
    if pad:
        packed = jnp.pad(packed, ((0, 0), (0, pad)))
    gathered = all_gather_rows_local(
        packed, tables=tables, families=families, n=n, collective_id=collective_id
    )
    total = n * rows
    w_out = jax.lax.bitcast_convert_type(
        gathered[:, : 2 * k].reshape(total, k, 2), topk_weights.dtype
    )
    i_out = jax.lax.bitcast_convert_type(
        gathered[:, 2 * k : 4 * k].reshape(total, k, 2), topk_ids.dtype
    )
    return w_out, i_out


def reduce_scatter_rows_local(
    x, *, tables, families: int, n: int, wire_dtype=None, collective_id: int = SP_COLLECTIVE_ID
):
    """Per-rank body: x [n * R, H] partial sums -> [R, H], this rank's rows summed
    over every rank. ``wire_dtype`` (default float32) is the running sum's dtype
    on the wire; the output keeps x's dtype."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    wire_dtype = jnp.dtype(wire_dtype or jnp.float32)
    total, width = x.shape
    rows = total // n
    tile = _tile_rows(rows)
    if total % n or not tile or width % 128 or width < 128 * families:
        return jax.lax.psum_scatter(x, "model", scatter_dimension=0, tiled=True)
    regions = _regions(tile, width, families)
    streams, buffers = len(regions), 2
    wb = wire_dtype.itemsize
    return pl.pallas_call(
        functools.partial(_reduce_scatter_kernel, regions=regions, families=families, n=n, buffers=buffers),
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // tile, n),
            in_specs=(pl.BlockSpec(memory_space=pltpu.HBM),),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((buffers, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.VMEM((tile, width), x.dtype),
                pltpu.VMEM((tile, width), wire_dtype),
                pltpu.VMEM((buffers, tile, width), wire_dtype),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=tile * width * (x.dtype.itemsize + 3 * wb) + 8 * 1024**2,
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        name=f"sp_ring_reduce_scatter_n{n}",
    )(jnp.asarray(tables, jnp.int32), x)


def reduce_scatter_pair_local(
    xa,
    xb,
    *,
    tables,
    families: int,
    n: int,
    wire_dtype=None,
    collective_id: int = SP_COLLECTIVE_ID,
):
    """Per-rank body: reduce-scatter ``(xa [n*R, wa], xb [n*R, wb]) -> ([R, wa], [R, wb])``.
    When every ring family slice falls cleanly inside ``xa`` or ``xb`` (e.g.
    ``(3584, 7168)`` with ``families=3`` on 2x2x4), reads both tensors directly
    without an HBM ``concat``; otherwise concatenates and calls
    :func:`reduce_scatter_rows_local`."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    wire_dtype = jnp.dtype(wire_dtype or jnp.float32)
    total, wa = xa.shape
    wb_dim = xb.shape[1]
    width = wa + wb_dim
    rows = total // n
    tile = _tile_rows(rows)
    pair_regions = None
    if (
        xa.dtype == xb.dtype
        and total % n == 0
        and tile
        and wa % 128 == 0
        and wb_dim % 128 == 0
        and width >= 128 * families
    ):
        base = _regions(tile, width, families)
        candidate = []
        clean = True
        for s, (begin, size, col, w) in enumerate(base):
            family = (s // 2) % families
            direction = -1 if s % 2 == 0 else 1
            if col + w <= wa:
                candidate.append((begin, size, col, w, 0, col, family, direction))
            elif col >= wa:
                candidate.append((begin, size, col, w, 1, col - wa, family, direction))
            else:
                clean = False
                break
        if clean:
            pair_regions = tuple(candidate)

    if pair_regions is None:
        packed = jnp.concatenate([xa, xb.astype(xa.dtype)], axis=-1)
        reduced = reduce_scatter_rows_local(
            packed,
            tables=tables,
            families=families,
            n=n,
            wire_dtype=wire_dtype,
            collective_id=collective_id,
        )
        return reduced[:, :wa], reduced[:, wa:]

    streams, buffers = len(pair_regions), 2
    wb_bytes = wire_dtype.itemsize
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(
            _reduce_scatter_pair_kernel,
            regions=pair_regions,
            families=families,
            n=n,
            buffers=buffers,
        ),
        out_shape=(
            jax.ShapeDtypeStruct((rows, wa), xa.dtype),
            jax.ShapeDtypeStruct((rows, wb_dim), xb.dtype),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // tile, n),
            in_specs=(hbm, hbm),
            out_specs=(hbm, hbm),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((buffers, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.VMEM((tile, width), xa.dtype),
                pltpu.VMEM((tile, width), wire_dtype),
                pltpu.VMEM((buffers, tile, width), wire_dtype),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=tile * width * (xa.dtype.itemsize + 3 * wb_bytes) + 8 * 1024**2,
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        name=f"sp_ring_reduce_scatter_pair_n{n}",
    )(jnp.asarray(tables, jnp.int32), xa, xb)


# VMEM budget of one fused ring call (tpu7x: 64 MiB per core).
_FUSED_VMEM_BYTES = 56 * 1024**2


def _project_rs_kernel(
    tables, x_ref, w_ref, o_ref, local_sems, send_sems, recv_sems, credits, store_sem,
    local_buf, payload, received, weights, inputs, weight_sem, *, regions, families, n, buffers,
):
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    tile = pl.program_id(0)
    step = pl.program_id(1)
    rank = lax.axis_index("model")
    positions = [tables[f, 0, rank] for f in range(families)]
    tile_rows = payload.shape[0]
    local_rows = o_ref.shape[0]

    @pl.when(step == 0)
    def _start():
        _enter(tables, positions, families, n)

    @pl.when((step == 0) & (tile == 0))
    def _load_weight():
        pltpu.async_copy(w_ref, weights, weight_sem).wait()

    descriptors, reads = [], []
    for s, (begin, size, col, width) in enumerate(regions):
        family = (s // 2) % families
        direction = -1 if s % 2 == 0 else 1
        pos = positions[family]
        target = (tables[family, 1, (pos + direction) % n],)
        source = (tables[family, 1, (pos - direction) % n],)
        owner = tables[family, 2, tables[family, 1, (pos - direction * (step + 1)) % n]]
        read = pltpu.make_async_copy(
            x_ref.at[pl.ds(owner * local_rows + tile * tile_rows + begin, size), :],
            inputs.at[s],
            local_sems.at[s],
        )
        read.start()
        reads.append(read)
        descriptors.append((target, source, pl.ds(begin, size), pl.ds(col, width)))

    for s, (target, source, rows, cols) in enumerate(descriptors):

        def remote(index, rows=rows, cols=cols, s=s, target=target):
            return pltpu.make_async_remote_copy(
                payload.at[rows, cols],
                received.at[index % buffers, rows, cols],
                send_sems.at[s],
                recv_sems.at[index % buffers, s],
                device_id=target,
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step > 0)
        def _wait(remote=remote):
            remote(step - 1).wait()

        reads[s].wait()
        # This step's partial for the owner's rows, overlapping the hop in flight.
        local_buf.at[rows, cols][...] = jnp.dot(
            inputs[s], weights[:, cols], preferred_element_type=jnp.float32
        ).astype(local_buf.dtype)

        @pl.when(step == 0)
        def _seed(rows=rows, cols=cols):
            payload.at[rows, cols][...] = local_buf.at[rows, cols][...].astype(payload.dtype)

        @pl.when(step > 0)
        def _add(rows=rows, cols=cols, s=s, source=source):
            payload.at[rows, cols][...] = (
                local_buf.at[rows, cols][...].astype(payload.dtype)
                + received.at[(step - 1) % buffers, rows, cols][...]
            )
            pl.semaphore_signal(credits.at[s], 1, device_id=source, device_id_type=pl.DeviceIdType.MESH)

        @pl.when(step < n - 1)
        def _forward(s=s, remote=remote):
            @pl.when(step >= buffers)
            def _acquire():
                pl.semaphore_wait(credits.at[s], 1)

            remote(step).start()

        @pl.when(step == n - 1)
        def _finish(rows=rows, cols=cols, s=s):
            pl.semaphore_wait(credits.at[s], buffers)
            local_buf.at[rows, cols][...] = payload.at[rows, cols][...].astype(local_buf.dtype)
            out = pltpu.make_async_copy(
                local_buf.at[rows, cols],
                o_ref.at[pl.ds(tile * tile_rows + rows.start, rows.size), cols],
                store_sem,
            )
            out.start()
            out.wait()


def project_reduce_scatter_local(
    x, w, *, tables, families: int, n: int, wire_dtype=None, collective_id: int = SP_COLLECTIVE_ID
):
    """Per-rank body: (x [n * R, K] @ w [K, H]) reduce-scattered over rows ->
    [R, H] in x's dtype, the matmul of each ring step's owner block overlapping
    the hop in flight. Falls back to XLA (matmul, then psum_scatter) where the
    ring tiling or VMEM does not fit."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    wire_dtype = jnp.dtype(wire_dtype or jnp.float32)
    total, k = x.shape
    width = w.shape[1]
    rows = total // n
    wb, xb = wire_dtype.itemsize, x.dtype.itemsize

    def vmem(tile):
        return (
            k * width * w.dtype.itemsize
            + tile * width * (xb + 3 * wb)
            + families * tile * k * xb
        )

    tile = 0
    for t in range(min(rows, MAX_TILE_ROWS) // 64 * 64, 0, -64):
        if rows % t == 0 and vmem(t) <= _FUSED_VMEM_BYTES:
            tile = t
            break
    if total % n or not tile or width % 128 or width < 128 * families or k % 128:
        partial = jnp.dot(x, w, preferred_element_type=jnp.float32).astype(x.dtype)
        return jax.lax.psum_scatter(partial, "model", scatter_dimension=0, tiled=True)
    regions = _regions(tile, width, families)
    streams, buffers = len(regions), 2
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_project_rs_kernel, regions=regions, families=families, n=n, buffers=buffers),
        out_shape=jax.ShapeDtypeStruct((rows, width), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(rows // tile, n),
            in_specs=(hbm, hbm),
            out_specs=hbm,
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((buffers, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.SemaphoreType.DMA,
                pltpu.VMEM((tile, width), x.dtype),
                pltpu.VMEM((tile, width), wire_dtype),
                pltpu.VMEM((buffers, tile, width), wire_dtype),
                pltpu.VMEM((k, width), w.dtype),
                pltpu.VMEM((streams, tile // 4, k), x.dtype),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem(tile) + 8 * 1024**2,
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        name=f"sp_ring_project_reduce_scatter_n{n}",
    )(jnp.asarray(tables, jnp.int32), x, w)


# Rows of one gather_project ring tile: two 64-row halves, one per direction.
_GP_TILE = 128


def _gather_project_kernel(
    tables, x, w, out, load_sems, send_sems, recv_sems, credits, payload, received,
    weights, acc, output_buffers, wsem, output_sems, *, regions, families, n,
):
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    step = pl.program_id(1)
    tile = pl.program_id(0)
    rank = lax.axis_index("model")
    positions = [tables[f, 0, rank] for f in range(families)]

    def owner(pos, f):
        return tables[f, 2, tables[f, 1, pos % n]]

    def peer(pos, f):
        return (tables[f, 1, pos % n],)

    @pl.when(step == 0)
    def _start():
        _enter(tables, positions, families, n)

        @pl.when(tile == 0)
        def _load_weight():
            pltpu.make_async_copy(w, weights, wsem).start()

        acc[...] = jnp.zeros(acc.shape, jnp.float32)
        for s, (begin, size, col, width) in enumerate(regions):
            pltpu.make_async_copy(
                x.at[pl.ds(tile * _GP_TILE + begin, size), pl.ds(col, width)],
                payload.at[pl.ds(begin, size), pl.ds(col, width)],
                load_sems.at[s],
            ).start()

    def remote(s, index):
        begin, size, col, width = regions[s]
        f = s // 2
        direction = -1 if s % 2 == 0 else 1
        return pltpu.make_async_remote_copy(
            payload.at[pl.ds(begin, size), pl.ds(col, width)],
            received.at[index % 2, pl.ds(begin, size), pl.ds(col, width)],
            send_sems.at[s],
            recv_sems.at[index % 2, s],
            device_id=peer(positions[f] + direction, f),
            device_id_type=pl.DeviceIdType.MESH,
        )

    for s, (begin, size, col, width) in enumerate(regions):
        rows, cols = pl.ds(begin, size), pl.ds(col, width)

        @pl.when(step == 0)
        def _seed(begin=begin, size=size, rows=rows, cols=cols, s=s):
            pltpu.make_async_copy(
                x.at[pl.ds(tile * _GP_TILE + begin, size), cols], payload.at[rows, cols], load_sems.at[s]
            ).wait()

        @pl.when(step > 0)
        def _receive(rows=rows, cols=cols, s=s):
            remote(s, step - 1).wait()
            payload.at[rows, cols][...] = received.at[(step - 1) % 2, rows, cols][...]
            f = s // 2
            direction = -1 if s % 2 == 0 else 1
            pl.semaphore_signal(
                credits.at[s], 1, device_id=peer(positions[f] - direction, f),
                device_id_type=pl.DeviceIdType.MESH,
            )

        @pl.when(step < n - 1)
        def _forward(s=s):
            @pl.when(step >= 2)
            def _acquire():
                pl.semaphore_wait(credits.at[s], 1)

            remote(s, step).start()

    @pl.when((step == 0) & (tile == 0))
    def _weights_ready():
        pltpu.make_async_copy(w, weights, wsem).wait()

    # Each family's column slice of both directions' rows times that slice of
    # the weight: partial products accumulated into the owners' rows (f32).
    for f in range(families):
        s = 2 * f
        begin, size, col, width = regions[s]
        lhs = jnp.concatenate(
            (payload[pl.ds(begin, size), pl.ds(col, width)],
             payload[pl.ds(regions[s + 1][0], size), pl.ds(col, width)]),
            axis=0,
        )
        value = jnp.dot(lhs, weights[pl.ds(col, width), :], preferred_element_type=jnp.float32)
        for offset in range(2):
            direction = -1 if offset == 0 else 1
            dest = owner(positions[f] - direction * step, f)
            dest_rows = pl.ds(dest * _GP_TILE + regions[s + offset][0], size)
            acc[dest_rows, :] = acc[dest_rows, :] + value[offset * size:(offset + 1) * size, :]

    @pl.when(step == n - 1)
    def _finish():
        for s in range(len(regions)):
            pl.semaphore_wait(credits.at[s], 2)

        def copy(owner_id):
            return pltpu.make_async_copy(
                output_buffers.at[owner_id % 2],
                out.at[pl.ds(owner_id * x.shape[0] + tile * _GP_TILE, _GP_TILE), :],
                output_sems.at[owner_id % 2],
            )

        for owner_id in range(n):
            if owner_id >= 2:
                copy(owner_id - 2).wait()
            output_buffers[owner_id % 2, ...] = acc[pl.ds(owner_id * _GP_TILE, _GP_TILE), :].astype(
                output_buffers.dtype
            )
            copy(owner_id).start()
        copy(n - 2).wait()
        copy(n - 1).wait()


def gather_project_local(x, w, *, tables, families: int, n: int, collective_id: int = SP_COLLECTIVE_ID):
    """Per-rank body: all_gather_rows(x [R, H]) @ w [H, N] -> [n * R, N] (x's
    dtype, f32 accumulation), each arriving row block multiplied while the next
    hop is in flight. Falls back to XLA (all-gather, then matmul) where the tiling
    or VMEM (the f32 [n * 128, N] accumulator plus the weight) does not fit."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, h = x.shape
    nn = w.shape[1]
    xb = x.dtype.itemsize
    vmem = h * nn * w.dtype.itemsize + n * _GP_TILE * nn * 4 + 3 * _GP_TILE * h * xb + 2 * _GP_TILE * nn * xb
    if (
        x.dtype.itemsize != 2
        or rows % _GP_TILE
        or h % 128
        or h < 128 * families
        or nn % 128
        or vmem > _FUSED_VMEM_BYTES
    ):
        gathered = jax.lax.all_gather(x, "model", axis=0, tiled=True)
        return jnp.dot(gathered, w, preferred_element_type=jnp.float32).astype(x.dtype)
    blocks = h // 128
    widths = [128 * (blocks // families + (i < blocks % families)) for i in range(families)]
    cols = [sum(widths[:i]) for i in range(families)]
    regions = tuple((d * 64, 64, cols[f], widths[f]) for f in range(families) for d in range(2))
    streams = len(regions)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        functools.partial(_gather_project_kernel, regions=regions, families=families, n=n),
        out_shape=jax.ShapeDtypeStruct((n * rows, nn), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=(hbm, hbm),
            out_specs=hbm,
            grid=(rows // _GP_TILE, n),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((streams,)),
                pltpu.SemaphoreType.DMA((2, streams)),
                pltpu.SemaphoreType.REGULAR((streams,)),
                pltpu.VMEM((_GP_TILE, h), x.dtype),
                pltpu.VMEM((2, _GP_TILE, h), x.dtype),
                pltpu.VMEM((h, nn), w.dtype),
                pltpu.VMEM((n * _GP_TILE, nn), jnp.float32),
                pltpu.VMEM((2, _GP_TILE, nn), x.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id,
            vmem_limit_bytes=vmem + 8 * 1024**2,
            dimension_semantics=("arbitrary", "arbitrary"),
        ),
        name=f"sp_ring_gather_project_n{n}",
    )(jnp.asarray(tables, jnp.int32), x, w)


def all_reduce_rows_local(
    x, *, tables, families: int, n: int, wire_dtype=None, collective_id: int = SP_COLLECTIVE_ID
):
    """Per-rank body: large-message ring all-reduce implemented as physical-ring
    reduce-scatter followed by physical-ring all-gather."""
    scattered = reduce_scatter_rows_local(
        x,
        tables=tables,
        families=families,
        n=n,
        wire_dtype=wire_dtype,
        collective_id=collective_id,
    )
    return all_gather_rows_local(
        scattered,
        tables=tables,
        families=families,
        n=n,
        collective_id=collective_id,
    )


# ===== Torch custom ops =====
# Built once per (world, op, options) outside traced code; the mesh is torch_tpu's
# rank-aligned Pallas mesh, so mesh index i is TP rank i, which owns row block i.

_TORCH_OPS: dict = {}


def _mesh_and_tables(world: int):
    import torch

    mesh = torch.tpu.pallas.get_pallas_mesh(("model",), (world,))
    devs = list(mesh.devices.flat)
    if devs and hasattr(devs[0], "coords") and hasattr(devs[0], "core_on_chip"):
        try:
            tables = ring_tables(devs)
            logger.info(
                "sp_collectives: using live device ring tables (world=%d, families=%d)",
                world,
                tables.shape[0],
            )
            return mesh, tables
        except ValueError:
            pass
    try:
        tables = ring_tables_for_torch_world(world)
        logger.info(
            "sp_collectives: using torch-world physical ring tables (world=%d, families=%d)",
            world,
            tables.shape[0],
        )
    except ValueError as err:
        logger.warning(
            "sp_collectives: unsupported topology for world=%d (%s); falling back to XLA",
            world,
            err,
        )
        tables = None
    return mesh, tables


def _build_torch_op(world: int, kind: str, wire_dtype):
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh, tables = _mesh_and_tables(world)
    ring = tables is not None
    common = dict(tables=tables, families=tables.shape[0] if ring else 0, n=world)
    rows = P("model")
    if kind == "all_gather":
        body = functools.partial(all_gather_rows_local, **common) if ring else (
            lambda x: jax.lax.all_gather(x, "model", axis=0, tiled=True)
        )
        in_specs, out_specs = (rows,), (P(),)
    elif kind == "all_gather_topk":
        body = functools.partial(all_gather_topk_local, **common) if ring else (
            lambda w, i: (
                jax.lax.all_gather(w, "model", axis=0, tiled=True),
                jax.lax.all_gather(i, "model", axis=0, tiled=True),
            )
        )
        in_specs, out_specs = (rows, rows), (P(), P())
    elif kind == "reduce_scatter":
        body = functools.partial(reduce_scatter_rows_local, wire_dtype=wire_dtype, **common) if ring else (
            lambda x: jax.lax.psum_scatter(x, "model", scatter_dimension=0, tiled=True)
        )
        in_specs, out_specs = (rows,), (rows,)
    elif kind == "reduce_scatter_pair":
        body = functools.partial(reduce_scatter_pair_local, wire_dtype=wire_dtype, **common) if ring else (
            lambda a, b: (
                jax.lax.psum_scatter(a, "model", scatter_dimension=0, tiled=True),
                jax.lax.psum_scatter(b, "model", scatter_dimension=0, tiled=True),
            )
        )
        in_specs, out_specs = (rows, rows), (rows, rows)
    elif kind == "all_reduce":
        body = functools.partial(all_reduce_rows_local, wire_dtype=wire_dtype, **common) if ring else (
            lambda x: jax.lax.psum(x, "model")
        )
        in_specs, out_specs = (rows,), (P(),)
    elif kind == "project_reduce_scatter":
        body = functools.partial(project_reduce_scatter_local, wire_dtype=wire_dtype, **common) if ring else (
            lambda x, w: jax.lax.psum_scatter(
                jnp.dot(x, w, preferred_element_type=jnp.float32).astype(x.dtype), "model",
                scatter_dimension=0, tiled=True,
            )
        )
        in_specs, out_specs = (rows, rows), (rows,)
    elif kind == "gather_project":
        body = functools.partial(gather_project_local, **common) if ring else (
            lambda x, w: jnp.dot(
                jax.lax.all_gather(x, "model", axis=0, tiled=True), w, preferred_element_type=jnp.float32
            ).astype(x.dtype)
        )
        in_specs, out_specs = (rows, P(None, "model")), (P(None, "model"),)
    else:
        raise ValueError(kind)
    shard_out_specs = out_specs[0] if len(out_specs) == 1 else out_specs
    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=in_specs, out_specs=shard_out_specs, check_vma=False
    )
    if len(in_specs) == 1:

        def _wrapped(x: jax.Array) -> jax.Array:
            return sharded(x)

    elif len(out_specs) == 2:

        def _wrapped(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
            return sharded(x, y)

    else:

        def _wrapped(x: jax.Array, w: jax.Array) -> jax.Array:
            return sharded(x, w)

    wire = jnp.dtype(wire_dtype).name if wire_dtype is not None else "f32"
    return cpu_export_jax_op(
        f"sglang_tpu_pallas::sp_{kind}_tp{world}_{wire}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )


def get_sp_op(world: int, kind: str, wire_dtype=None):
    """Torch op for ``kind`` in {"all_gather", "reduce_scatter", "all_reduce",
    "project_reduce_scatter", "gather_project"} over a TP group spanning the
    whole world (``world`` ranks, rank-aligned). Build before torch.compile traces.

    Per-rank torch shapes:
      all_gather(x [R, H]) -> [world * R, H]
      reduce_scatter(x [world * R, H]) -> [R, H]
      all_reduce(x [world * R, H]) -> [world * R, H]
      project_reduce_scatter(x [world * R, K], w [K, H]) -> [R, H]
      gather_project(x [R, H], w [H, N]) -> [world * R, N]
    ``wire_dtype`` (reduce-scatter / all-reduce kinds): the running sum's dtype
    on the wire; None = float32 (exact to f32 accumulation), "bfloat16" = half
    the bytes.
    """
    from threading import Lock

    key = (world, kind, None if wire_dtype is None else str(wire_dtype))
    op = _TORCH_OPS.get(key)
    if op is None:
        lock = _TORCH_OPS.setdefault("_lock", Lock())
        with lock:
            op = _TORCH_OPS.get(key)
            if op is None:
                op = _build_torch_op(world, kind, wire_dtype)
                _TORCH_OPS[key] = op
    return op
