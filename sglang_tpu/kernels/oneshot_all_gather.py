# SPDX-License-Identifier: Apache-2.0
"""One-shot all-gather for small, latency-bound payloads on TPU.

Every device DMA-writes its whole shard straight into every peer's output
(one hop, all peers at once) instead of XLA's multi-step collective, whose
fixed latency dominates even for a single token row.
"""

import functools

# Right-sized scoped VMEM budgets for small/medium shards so XLA MSA keeps
# surrounding weight prefetches resident instead of reserving the default 32 MiB.
_SMALL_SHARD_MAX_BYTES = 128 * 1024
_MEDIUM_SHARD_MAX_BYTES = 256 * 1024
_SMALL_VMEM_LIMIT_BYTES = 4 << 20
_MEDIUM_VMEM_LIMIT_BYTES = 8 << 20


def _oneshot_vmem_limit_bytes(rows: int, cols: int, itemsize: int) -> int | None:
    """Scoped VMEM budget for small/medium shards, accounting for tile padding."""
    shard_bytes = rows * cols * itemsize
    if shard_bytes > _MEDIUM_SHARD_MAX_BYTES:
        return None
    # Mosaic packs sub-32-bit types vertically in sublanes (8 rows for 32-bit,
    # 16 for 16-bit, 32 for 8-bit) and pads the minor dim to 128 lanes.
    row_tile = 8 * max(1, 4 // max(itemsize, 1))
    padded_rows = ((rows + row_tile - 1) // row_tile) * row_tile
    padded_cols = ((cols + 127) // 128) * 128
    padded_vmem = padded_rows * padded_cols * itemsize
    if (
        shard_bytes <= _SMALL_SHARD_MAX_BYTES
        and 2 * padded_vmem <= _SMALL_VMEM_LIMIT_BYTES // 2
    ):
        return _SMALL_VMEM_LIMIT_BYTES
    if 2 * padded_vmem <= _MEDIUM_VMEM_LIMIT_BYTES // 2:
        return _MEDIUM_VMEM_LIMIT_BYTES
    return None


def _oneshot_all_gather_kernel(
    rank_ref,
    x_ref,
    out_ref,
    send_semaphores,
    receive_semaphores,
    *,
    world_size: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    mesh_rank = lax.axis_index("model").astype(jnp.int32)
    # Entry barrier: no peer writes into this device's output before it has entered
    # the kernel, so XLA's buffer reuse around the call cannot race the DMAs.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, world_size):
        pl.semaphore_signal(
            barrier,
            device_id=(jnp.mod(mesh_rank + offset, world_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, world_size - 1)
    # Output slot follows the TP rank, which need not match the mesh order.
    slot = rank_ref[0].astype(jnp.int32)
    copies = []
    for offset in range(world_size):
        # Symmetric pairing: the copy this device receives from
        # (mesh_rank - offset) uses the same semaphore index `offset` as the
        # copy it sends to (mesh_rank + offset).
        peer = jnp.mod(mesh_rank + offset, world_size)
        copies.append(
            pltpu.make_async_remote_copy(
                x_ref,
                out_ref.at[slot],
                send_semaphores.at[offset],
                receive_semaphores.at[offset],
                device_id=(peer,),
                device_id_type=pl.DeviceIdType.MESH,
            )
        )
    for copy in copies:
        copy.start()
    for copy in copies:
        copy.wait()


def oneshot_all_gather(x, rank_input, *, world_size: int, collective_id: int = 5):
    """Gather ``x`` [m, n] from every TP rank into [world_size, m, n] (by TP rank)."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, cols = x.shape
    kernel = functools.partial(_oneshot_all_gather_kernel, world_size=world_size)
    # The whole shard sits in VMEM and output sits in HBM; right-sizing scoped
    # VMEM leaves headroom for XLA MSA prefetches around the call. The output
    # slot (the rank) is always in [0, world_size).
    params = {"collective_id": collective_id, "disable_bounds_checks": True}
    vmem_limit = _oneshot_vmem_limit_bytes(rows, cols, x.dtype.itemsize)
    if vmem_limit is not None:
        params["vmem_limit_bytes"] = vmem_limit
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((world_size, rows, cols), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((world_size,)),
                pltpu.SemaphoreType.DMA((world_size,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(**params),
        name=f"oneshot_all_gather_tp{world_size}",
    )(rank_input, x)
