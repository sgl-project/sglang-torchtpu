# SPDX-License-Identifier: Apache-2.0
"""Exchanges between the two TensorCores of a tpu7x chip, for column-split
projections (each core streams half of a weight's columns for both cores' rows).

A column split, as the output-projection chip-pair kernel does
(dsv41_output_projection_pair.py, all in one kernel), in three calls:

1. ``pair_gather_rows``: each core gets both cores' rows, its own at rows
   ``half * T`` and its chip-mate's at the other half (the same layout on both
   cores);
2. the projection over those ``2T`` rows for this core's column half, with no
   new math: every output column is the same full-K dot as in the whole
   projection, so the split is bitwise;
3. ``pair_swap_columns``: each core keeps its own rows of its columns and sends
   the mate the mate's rows of them.

Contract, for every call:

- ``ids`` is this rank's ``[2]`` int32 ``(chip-mate's rank, half)``, an input
  (``pair_ids``). A Mosaic ``DeviceIdType.MESH`` id names a torch rank under
  ``get_pallas_mesh``; never derive ids from ``jax.lax.axis_index``, which lowers
  to partition-id, refused by the serving SPMD compile.
- Both cores of a chip make the same calls, with the same shapes, in the same
  order (a barrier, then remote DMAs sized by ``T``): every rank takes the same
  branch, as attention DP's equal row buckets guarantee.
- ``T`` is a multiple of 16 rows (``PAIR_ROW_STEP``) so every DMA moves whole
  tiles; ``pad_rows`` pads.
- The functions are plain JAX: call them inside the ``shard_map`` body of an op
  over a rank-aligned mesh (one standalone op, or an existing op's region).
  They hold a barrier between chip-mates, so never call them where the two cores
  of a chip could be at different points of the program (e.g. between two
  halves of an exchange the mate has not reached).
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Barrier semaphore id of the exchange kernels: one per-process namespace shared
# by every collective kernel (table in k3_megakernel/config.py).
CHIP_PAIR_COLLECTIVE_ID = 14
PAIR_ROW_STEP = 16


def pair_ids(groups: Sequence[Sequence[int]], rank: int) -> tuple[int, int]:
    """(chip-mate's rank, this rank's half) from chip groups of two ranks each
    (``engram_columns.chip_groups``: ranks per chip in core order)."""
    # Every rank checks every group, so all reach the same verdict.
    if any(len(group) != 2 for group in groups):
        raise ValueError(f"chip pairs needed, got {groups}")
    for group in groups:
        if rank in group:
            half = list(group).index(rank)
            return int(group[1 - half]), half
    raise ValueError(f"rank {rank} is on no chip of {groups}")


def pad_rows(x: jax.Array, rows: int) -> jax.Array:
    if x.shape[0] == rows:
        return x
    return jnp.pad(x, ((0, rows - x.shape[0]),) + ((0, 0),) * (x.ndim - 1))


def _peer(mate):
    return dict(device_id=(mate,), device_id_type=pl.DeviceIdType.MESH)


def _gather_kernel(ids_ref, *refs):
    n = (len(refs) - 3) // 2
    srcs, outs = refs[:n], refs[n : 2 * n]
    local, send, recv = refs[2 * n :]
    mate, half = ids_ref[0], ids_ref[1]
    tokens = srcs[0].shape[0]
    mine = pl.ds(pl.multiple_of(half * tokens, PAIR_ROW_STEP), tokens)
    barrier = pltpu.get_barrier_semaphore()
    # Signal first; write into the mate's output only once it is in this call.
    pl.semaphore_signal(barrier, 1, **_peer(mate))
    copies = [
        pltpu.make_async_copy(src, out.at[mine], local.at[i])
        for i, (src, out) in enumerate(zip(srcs, outs))
    ]
    for c in copies:
        c.start()
    pl.semaphore_wait(barrier, 1)
    # This core's rows land at the same rows of the mate's output; the mate's
    # sends of the same size retire recv.at[i] here.
    sends = [
        pltpu.make_async_remote_copy(
            src, out.at[mine], send.at[i], recv.at[i], **_peer(mate)
        )
        for i, (src, out) in enumerate(zip(srcs, outs))
    ]
    for s in sends:
        s.start()
    for c in copies:
        c.wait()
    for s in sends:
        s.wait_recv()
    for s in sends:
        s.wait_send()


def pair_gather_rows(xs: Sequence[jax.Array], ids: jax.Array) -> tuple[jax.Array, ...]:
    """Each ``[T, ...]`` array -> ``[2T, ...]`` holding both cores' rows, this
    core's at rows ``half * T``. ``T`` must be a multiple of ``PAIR_ROW_STEP``."""
    xs = tuple(xs)
    tokens = xs[0].shape[0]
    if tokens % PAIR_ROW_STEP or any(x.shape[0] != tokens for x in xs):
        raise ValueError(f"rows must be one multiple of {PAIR_ROW_STEP}: {xs}")
    hbm = pltpu.HBM
    n = len(xs)
    dma = pltpu.SemaphoreType.DMA
    return tuple(
        pl.pallas_call(
            _gather_kernel,
            out_shape=[
                jax.ShapeDtypeStruct((2 * tokens,) + x.shape[1:], x.dtype) for x in xs
            ],
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                in_specs=[pl.BlockSpec(memory_space=hbm)] * n,
                out_specs=[pl.BlockSpec(memory_space=hbm)] * n,
                scratch_shapes=(dma((n,)), dma((n,)), dma((n,))),
                grid=(),
            ),
            compiler_params=pltpu.CompilerParams(collective_id=CHIP_PAIR_COLLECTIVE_ID),
            name="chip_pair_gather_rows",
        )(ids.astype(jnp.int32).reshape(2), *xs)
    )


def _swap_kernel(ids_ref, y_ref, out_ref, local, send, recv):
    mate, half = ids_ref[0], ids_ref[1]
    tokens = out_ref.shape[0]
    width = y_ref.shape[1]
    mine = pl.ds(pl.multiple_of(half * tokens, PAIR_ROW_STEP), tokens)
    theirs = pl.ds(pl.multiple_of(tokens - half * tokens, PAIR_ROW_STEP), tokens)
    cols = pl.ds(pl.multiple_of(half * width, width), width)
    barrier = pltpu.get_barrier_semaphore()
    pl.semaphore_signal(barrier, 1, **_peer(mate))
    copy = pltpu.make_async_copy(y_ref.at[mine], out_ref.at[:, cols], local)
    copy.start()
    pl.semaphore_wait(barrier, 1)
    # The mate's rows of this core's columns, to the same columns of its output.
    swap = pltpu.make_async_remote_copy(
        y_ref.at[theirs], out_ref.at[:, cols], send, recv, **_peer(mate)
    )
    swap.start()
    copy.wait()
    swap.wait_recv()
    swap.wait_send()


def pair_swap_columns(y: jax.Array, ids: jax.Array) -> jax.Array:
    """``[2T, W, ...]`` (this core's column block ``half`` of width ``W`` for
    both cores' rows, laid out as by ``pair_gather_rows``) -> ``[T, 2W, ...]``:
    this core's rows of both column blocks."""
    rows = y.shape[0]
    if rows % (2 * PAIR_ROW_STEP) or y.ndim < 2:
        raise ValueError(f"rows must be twice a multiple of {PAIR_ROW_STEP}: {y.shape}")
    tokens = rows // 2
    hbm = pltpu.HBM
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        _swap_kernel,
        out_shape=jax.ShapeDtypeStruct((tokens, 2 * y.shape[1]) + y.shape[2:], y.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[pl.BlockSpec(memory_space=hbm)],
            out_specs=pl.BlockSpec(memory_space=hbm),
            scratch_shapes=(dma, dma, dma),
            grid=(),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=CHIP_PAIR_COLLECTIVE_ID),
        name="chip_pair_swap_columns",
    )(ids.astype(jnp.int32).reshape(2), y)
