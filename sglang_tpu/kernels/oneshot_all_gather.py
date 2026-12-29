# SPDX-License-Identifier: Apache-2.0
"""One-shot all-gather for small, latency-bound payloads on TPU.

Supports both whole-mesh (group_size == world_size) and consecutive-rank
subgroups (e.g. intra-host group_size=8 on 2x2x2 TP16) over the 1-D "model" mesh.
Uses VMEM output + local VMEM copy for small decode payloads (<= 2 MiB).
"""

import functools

_VMEM_MAX_BYTES = 2 * 1024 * 1024


def _oneshot_all_gather_kernel(
    rank_ref,
    x_ref,
    out_ref,
    send_semaphores,
    receive_semaphores,
    *,
    group_size: int,
    use_vmem: bool = False,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    mesh_rank = lax.axis_index("model").astype(jnp.int32)
    loc = jnp.mod(mesh_rank, group_size)
    base = mesh_rank - loc
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, group_size):
        pl.semaphore_signal(
            barrier,
            device_id=(base + jnp.mod(loc + offset, group_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, group_size - 1)
    slot = jnp.mod(rank_ref[0].astype(jnp.int32), group_size)
    copies = []
    for offset in range(1, group_size):
        peer = base + jnp.mod(loc + offset, group_size)
        c = pltpu.make_async_remote_copy(
            x_ref,
            out_ref.at[slot],
            send_semaphores.at[offset - 1],
            receive_semaphores.at[offset - 1],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        c.start()
        copies.append(c)
    if use_vmem:
        out_ref[slot] = x_ref[...]
    else:
        c0 = pltpu.make_async_copy(
            x_ref, out_ref.at[slot], send_semaphores.at[group_size - 1]
        )
        c0.start()
        c0.wait()
    for copy in copies:
        copy.wait_send()
    for copy in copies:
        copy.wait_recv()


def oneshot_all_gather(
    x,
    rank_input,
    *,
    world_size: int,
    group_size: int | None = None,
    collective_id: int = 5,
):
    """Gather ``x`` [m, n] from every rank in the subgroup into [group_size, m, n]."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    gs = world_size if group_size is None else group_size
    if world_size % gs != 0:
        raise ValueError(f"world_size {world_size} not divisible by group_size {gs}")
    rows, cols = x.shape
    out_bytes = gs * rows * cols * x.dtype.itemsize
    use_vmem = out_bytes <= _VMEM_MAX_BYTES
    out_ms = pltpu.VMEM if use_vmem else pltpu.HBM
    kernel = functools.partial(
        _oneshot_all_gather_kernel, group_size=gs, use_vmem=use_vmem
    )
    name = (
        f"oneshot_all_gather_tp{world_size}"
        if gs == world_size
        else f"oneshot_all_gather_tp{world_size}_g{gs}"
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((gs, rows, cols), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pltpu.VMEM),),
            out_specs=pl.BlockSpec(memory_space=out_ms),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((gs,)),
                pltpu.SemaphoreType.DMA((gs,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=name,
    )(rank_input, x)
