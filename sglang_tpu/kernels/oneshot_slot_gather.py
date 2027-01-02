# SPDX-License-Identifier: Apache-2.0
"""One-shot gather of rank-owned slot ranges for small, latency-bound payloads
on TPU.

Rank ``r`` holds slots ``[start_r, start_r + count_r)`` of ``x`` [num_slots,
...], and the ranks' ranges do not overlap. Every rank DMA-writes its
range straight into the same slots of every peer's HBM output, all peers at
once, so every rank ends up holding every range: what an all-reduce of
zero-padded buffers computes, in one hop and without its reduction steps.
Slots outside every range are left unwritten.
"""

import functools

# Pallas barrier id; see the list in k3_megakernel/config.py.
SLOT_GATHER_COLLECTIVE_ID = 14


def _oneshot_slot_gather_kernel(
    ranges_ref,  # SMEM i32[2 * world_size]: every TP rank's start, then its count
    rank_ref,  # SMEM i32[1]: this device's TP rank
    x_ref,  # HBM [num_slots, ...]: this rank's range is final
    out_ref,  # HBM [num_slots, ...]
    send_semaphore,
    receive_semaphore,
    *,
    world_size: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    me = lax.axis_index("model").astype(jnp.int32)
    # Entry barrier: no peer writes into this device's output before it has
    # entered the kernel, so XLA's buffer reuse around the call cannot race
    # the DMAs.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, world_size):
        pl.semaphore_signal(
            barrier,
            device_id=(jnp.mod(me + offset, world_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    pl.semaphore_wait(barrier, world_size - 1)

    # A range goes out as one copy per set bit of its count, largest first, so
    # a rank sends at most log2(num_slots) + 1 copies to each peer however many
    # slots it holds, and a receiver waits for the same sizes.
    num_slots = x_ref.shape[0]
    sizes = [1 << k for k in reversed(range(num_slots.bit_length()))]

    def copy(start, size, offset):
        part = pl.ds(start, size)
        return pltpu.make_async_remote_copy(
            x_ref.at[part],
            out_ref.at[part],
            send_semaphore,
            receive_semaphore,
            device_id=(jnp.mod(me + offset, world_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    rank = rank_ref[0]
    start, count = ranges_ref[rank], ranges_ref[world_size + rank]

    def own_range(action):
        for size in sizes:

            @pl.when((count & size) != 0)
            def _():
                first = start + (count & -(2 * size))  # past the larger parts
                for offset in range(world_size):  # this device included
                    action(copy(first, size, offset))

    own_range(lambda c: c.start())
    own_range(lambda c: c.wait_send())
    # Every copy of one size signals the receive semaphore alike, so any
    # descriptor of that size waits for it.
    for peer in range(world_size):
        peer_count = ranges_ref[world_size + peer]
        for size in sizes:

            @pl.when((peer_count & size) != 0)
            def _():
                copy(0, size, 0).wait_recv()


def oneshot_slot_gather(
    x,
    ranges,
    rank_input,
    *,
    world_size: int,
    collective_id: int = SLOT_GATHER_COLLECTIVE_ID,
):
    """Every rank's slot range of ``x`` [num_slots, ...] on every rank: the
    copies slice only the slot axis, so a slot may have any shape and layout.

    ``ranges`` i32[2, world_size] is the same on every rank: each TP rank's
    first slot, then its slot count (0 for none); the ranges must not overlap.
    ``rank_input`` is this rank's TP rank, i32[1].
    """
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    kernel = functools.partial(_oneshot_slot_gather_kernel, world_size=world_size)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pl.ANY),),
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=(pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=f"oneshot_slot_gather_tp{world_size}",
    )(ranges.reshape(-1), rank_input, x)
