# SPDX-License-Identifier: Apache-2.0
"""One-shot all-to-all on TPU: block ``j`` of every device goes to device ``j``.

Supports both whole-mesh (group_size == world_size) and consecutive-rank
subgroups (e.g. intra-host group_size=8 on 2x2x2 TP16) over the 1-D "model" mesh.
Uses VMEM-to-VMEM remote DMAs + local VMEM copy for small decode payloads (<= 2 MiB).
"""

import functools

ALL_TO_ALL_COLLECTIVE_ID = 3
_VMEM_MAX_BYTES = 2 * 1024 * 1024


def _oneshot_all_to_all_kernel(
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

    me = lax.axis_index("model").astype(jnp.int32)
    loc = jnp.mod(me, group_size)
    base = me - loc
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, group_size):
        pl.semaphore_signal(
            barrier,
            device_id=(base + jnp.mod(loc + offset, group_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, group_size - 1)
    copies = []
    for offset in range(1, group_size):
        peer_loc = jnp.mod(loc + offset, group_size)
        peer = base + peer_loc
        c = pltpu.make_async_remote_copy(
            x_ref.at[peer_loc],
            out_ref.at[loc],
            send_semaphores.at[offset - 1],
            receive_semaphores.at[offset - 1],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )
        c.start()
        copies.append(c)
    if use_vmem:
        out_ref[loc] = x_ref[loc]
    else:
        c0 = pltpu.make_async_copy(
            x_ref.at[loc], out_ref.at[loc], send_semaphores.at[group_size - 1]
        )
        c0.start()
        c0.wait()
    for copy in copies:
        copy.wait_send()
    for copy in copies:
        copy.wait_recv()


def oneshot_all_to_all(
    x,
    *,
    world_size: int,
    group_size: int | None = None,
    collective_id: int = ALL_TO_ALL_COLLECTIVE_ID,
):
    """All-to-all of ``x`` [group_size, rows, 128] over consecutive subgroups of
    the ``model`` mesh axis."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    gs = world_size if group_size is None else group_size
    if world_size % gs != 0:
        raise ValueError(f"world_size {world_size} not divisible by group_size {gs}")
    if x.ndim != 3 or x.shape[0] != gs or x.shape[2] != 128:
        raise ValueError(f"expected [{gs}, rows, 128], got {x.shape}")
    nbytes = x.size * x.dtype.itemsize
    use_vmem = nbytes <= _VMEM_MAX_BYTES
    ms = pltpu.VMEM if use_vmem else pl.ANY
    kernel = functools.partial(
        _oneshot_all_to_all_kernel, group_size=gs, use_vmem=use_vmem
    )
    name = (
        f"oneshot_all_to_all_tp{world_size}"
        if gs == world_size
        else f"oneshot_all_to_all_tp{world_size}_g{gs}"
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=ms),),
            out_specs=pl.BlockSpec(memory_space=ms),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((gs,)),
                pltpu.SemaphoreType.DMA((gs,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=name,
    )(x)
