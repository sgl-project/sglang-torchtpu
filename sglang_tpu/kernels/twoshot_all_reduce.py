# SPDX-License-Identifier: Apache-2.0
"""Two-shot all-reduce for small, latency-bound payloads on TPU.

A column reduce-scatter then an all-gather, both as direct remote DMAs between
VMEM buffers; faster than XLA's all-reduce for decode-sized payloads.
"""

import functools

# Largest per-rank payload worth sending to this kernel instead of XLA's
# all-reduce. Measured on tpu7x 2x2x1 TP8, bf16, with the serving LIBTPU flags
# (SparseCore all-reduce offload off): two-shot 17-25 us vs XLA 19-28 us from
# 64 to 512 KiB, break-even near 768 KiB, XLA faster from 1 MiB. The cost tracks
# bytes, not columns ([64, 4096] and [32, 8192] time the same).
TWOSHOT_ALL_REDUCE_MAX_BYTES = 512 * 1024


def _twoshot_all_reduce_kernel(
    *refs,
    world_size: int,
    chunk: int,
    rank_input: bool = False,
    per_peer_ready: bool = False,
) -> None:
    """``rank_input``: the first ref is a scalar-prefetched [1] int32 holding this
    device's rank (its mesh position) instead of ``lax.axis_index``."""
    import jax.numpy as jnp
    from jax import lax

    if rank_input:
        rank_ref, *refs = refs
        me = rank_ref[0]
    else:
        me = lax.axis_index("model").astype(jnp.int32)
    _twoshot_body(
        me, *refs, world_size=world_size, chunk=chunk, per_peer_ready=per_peer_ready
    )


def _twoshot_body(
    me,
    x_ref,
    out_ref,
    scatter_ref,
    own_ref,
    scatter_send,
    scatter_receive,
    gather_send,
    gather_receive,
    *,
    world_size: int,
    chunk: int,
    per_peer_ready: bool = False,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if not per_peer_ready:
        # Peers write into this kernel's VMEM, so every device must be resident
        # before any send.
        barrier = pltpu.get_barrier_semaphore()
        for offset in range(1, world_size):
            pl.semaphore_signal(
                barrier,
                1,
                device_id=(jnp.mod(me + offset, world_size),),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(barrier, world_size - 1)

    def columns(rank):
        return pl.ds(pl.multiple_of(rank * chunk, 128), chunk)

    def remote_copy(source, slot_of_offset, send, receive, offset):
        # Symmetric pairing: what this device receives from (me - offset) lands in the slot
        # it sends to (me + offset) under, with the same semaphore index.
        peer = jnp.mod(me + offset, world_size)
        return pltpu.make_async_remote_copy(
            source(peer),
            slot_of_offset(offset),
            send.at[offset - 1],
            receive.at[offset - 1],
            device_id=(peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def exchange(source, slot_of_offset, send, receive):
        copies = []
        for offset in range(1, world_size):
            copy = remote_copy(source, slot_of_offset, send, receive, offset)
            copy.start()
            copies.append(copy)
        for copy in copies:
            copy.wait()

    def scatter_copy(offset):
        # Reduce-scatter: column chunk `peer` of this partial goes to `peer`, summed there in f32.
        return remote_copy(
            lambda peer: x_ref.at[:, columns(peer)],
            lambda offset: scatter_ref.at[offset - 1],
            scatter_send,
            scatter_receive,
            offset,
        )

    if not per_peer_ready:
        exchange(
            lambda peer: x_ref.at[:, columns(peer)],
            lambda offset: scatter_ref.at[offset - 1],
            scatter_send,
            scatter_receive,
        )
        _reduce_and_gather(
            me, x_ref, out_ref, scatter_ref, own_ref, columns, exchange,
            gather_send, gather_receive, world_size,
        )  # fmt: skip
        return
    # TWOSHOT_PER_PEER_READY: peers write into this kernel's VMEM, so a peer must be
    # resident before it is sent to. Per-peer readiness on the one barrier semaphore:
    # each sender adds a distinct bit, so the count read here says which peers are
    # resident; bit (offset - 1) is the peer at me + offset. Each peer's
    # reduce-scatter DMA starts as soon as its bit shows up.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, world_size):
        pl.semaphore_signal(
            barrier,
            1 << (world_size - offset - 1),
            device_id=(jnp.mod(me + offset, world_size),),
            device_id_type=pl.DeviceIdType.MESH,
        )
    everyone = (1 << (world_size - 1)) - 1

    def not_all_sent(sent):
        return sent != everyone

    def send_ready(sent):
        ready = pl.semaphore_read(barrier)
        for offset in range(1, world_size):
            bit = 1 << (offset - 1)

            @pl.when(((ready & bit) != 0) & ((sent & bit) == 0))
            def _():
                scatter_copy(offset).start()

        return sent | ready

    lax.while_loop(not_all_sent, send_ready, jnp.int32(0))
    # Every bit is set: consume them all so the semaphore is zero for the next call.
    pl.semaphore_wait(barrier, everyone)
    for offset in range(1, world_size):
        scatter_copy(offset).wait()
    _reduce_and_gather(
        me, x_ref, out_ref, scatter_ref, own_ref, columns, exchange,
        gather_send, gather_receive, world_size,
    )  # fmt: skip


def _reduce_and_gather(
    me,
    x_ref,
    out_ref,
    scatter_ref,
    own_ref,
    columns,
    exchange,
    gather_send,
    gather_receive,
    world_size,
):
    import jax.numpy as jnp

    total = x_ref[:, columns(me)].astype(jnp.float32)
    for slot in range(world_size - 1):
        total = total + scatter_ref[slot].astype(jnp.float32)
    own_ref[...] = total.astype(own_ref.dtype)
    out_ref[:, columns(me)] = own_ref[...]
    # All-gather: this device's reduced chunk goes to the same columns of every peer's output.
    exchange(
        lambda peer: own_ref,
        lambda offset: out_ref.at[:, columns(me)],
        gather_send,
        gather_receive,
    )


def _per_peer_ready() -> bool:
    """SGLANG_TPU_TWOSHOT_PER_PEER_READY, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_TWOSHOT_PER_PEER_READY.get())


def twoshot_all_reduce(x, *, world_size: int, collective_id: int = 7, rank=None):
    """Sum ``x`` [m, n] over the ``model`` mesh axis, accumulating in f32.

    Every device gets the same rounded total (each column chunk is summed on its
    owner, then copied to every rank). ``n`` must be a multiple of
    ``128 * world_size``. ``rank`` ([1] int32, this device's mesh position):
    take the rank as an input instead of ``lax.axis_index`` (whose partition id
    an SPMD-partitioned serving export can refuse); same exchange, same sums.
    """
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    rows, cols = x.shape
    chunk = cols // world_size
    kernel = functools.partial(
        _twoshot_all_reduce_kernel,
        world_size=world_size,
        chunk=chunk,
        rank_input=rank is not None,
        per_peer_ready=_per_peer_ready(),
    )
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    scratch = [
        pltpu.VMEM((world_size - 1, rows, chunk), x.dtype),
        pltpu.VMEM((rows, chunk), x.dtype),
        pltpu.SemaphoreType.DMA((world_size - 1,)),
        pltpu.SemaphoreType.DMA((world_size - 1,)),
        pltpu.SemaphoreType.DMA((world_size - 1,)),
        pltpu.SemaphoreType.DMA((world_size - 1,)),
    ]
    specs = dict(in_specs=[vmem], out_specs=vmem, scratch_shapes=scratch)
    if rank is None:
        call, args, tag = specs, (x,), ""
    else:
        import jax.numpy as jnp

        call = dict(
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(), **specs
            )
        )
        args, tag = (jnp.asarray(rank, jnp.int32).reshape(1), x), "_ri"
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((rows, cols), x.dtype),
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=f"twoshot_all_reduce{tag}_tp{world_size}",
        **call,
    )(*args)
