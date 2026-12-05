# SPDX-License-Identifier: Apache-2.0
"""All-gather inside each decode-context-parallel group on TPU.

Mesh positions ``[g * group_size, (g + 1) * group_size)`` of the ``model``
axis form DCP group ``g``. Each device sends its HBM input to every group peer
and every device writes what it received into slot ``dcp rank`` of its HBM
output: one hop, no XLA collective, and only the group's own data on the wire.
It replaces the zero-padded all-reduce gather, which sends ``group_size``
times the payload. The slot follows the DCP rank the caller passes, which need
not match the position in the mesh.

Remote copies land in this kernel's VMEM scratch, never in the peer's HBM
output. A remote copy writes at the address of the sender's own destination
buffer, and torch_tpu compiles one program per rank: TP rank 0 (the io rank)
places its HBM buffers elsewhere than its peers, so a remote write into an
XLA-allocated output lands at the wrong address on one side. Kernel scratch is
laid out the same on every device.
"""

import functools

# Pallas barrier id; ids in use are listed next to each kernel's COLLECTIVE_ID.
DCP_GROUP_ALL_GATHER_COLLECTIVE_ID = 16

# Bytes of one chunk per peer: the receive scratch holds two chunks from each
# group member (16 MiB at DCP8), within tpu7x's 64 MiB of VMEM.
CHUNK_BYTES = 1 << 20


def chunk_rows(dtype_bytes: int) -> int:
    """Rows of [*, 128] one chunk moves (a multiple of the 32-row 8-bit tile)."""
    return max(32, CHUNK_BYTES // (128 * dtype_bytes) // 32 * 32)


def _dcp_group_all_gather_kernel(
    rank_ref,  # i32[1]: this device's DCP rank, the output slot it fills
    x_ref,  # [rows, 128] in HBM
    out_ref,  # [group_size, rows, 128] in HBM: slot r came from DCP rank r
    recv_buf,  # VMEM [2, group_size, chunk, 128]: buffer b, sender's DCP rank
    send_sems,  # DMA [group_size]: remote copies this device sends, by offset
    recv_sems,  # DMA [group_size]: remote copies it receives, by offset
    local_sem,  # DMA: local copies into out_ref
    credit,  # REGULAR [2]: peers that drained their receive buffer b
    *,
    group_size: int,
    rows: int,
    chunk: int,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    me = lax.axis_index("model").astype(jnp.int32)
    member = jnp.mod(me, group_size)
    base = me - member
    mesh = pl.DeviceIdType.MESH

    def peer(offset: int):
        return base + jnp.mod(member + offset, group_size)

    # Entry barrier: a peer writes into this device's VMEM scratch only once
    # this device is inside the kernel.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, group_size):
        pl.semaphore_signal(barrier, device_id=(peer(offset),), device_id_type=mesh)
    pl.semaphore_wait(barrier, group_size - 1)

    slot = rank_ref[0].astype(jnp.int32)
    num_chunks = -(-rows // chunk)
    for i in range(num_chunks):
        start = i * chunk
        size = min(chunk, rows - start)
        b = i % 2
        if i >= 2:
            # Every peer drained its buffer b (chunk i - 2) before it is refilled.
            pl.semaphore_wait(credit.at[b], group_size - 1)
        sends = [
            # Received from member (member - offset) on the same semaphore
            # index as sent to member (member + offset).
            pltpu.make_async_remote_copy(
                x_ref.at[pl.ds(start, size)],
                recv_buf.at[b, slot, pl.ds(0, size)],
                send_sems.at[offset],
                recv_sems.at[offset],
                device_id=(peer(offset),),
                device_id_type=mesh,
            )
            for offset in range(1, group_size)
        ]
        for copy in sends:
            copy.start()
        own = pltpu.make_async_copy(
            x_ref.at[pl.ds(start, size)],
            out_ref.at[slot, pl.ds(start, size)],
            local_sem,
        )
        own.start()
        for copy in sends:
            copy.wait()
        own.wait()
        # Every peer's chunk is now in buffer b, at the peer's DCP rank.
        for r in range(group_size):

            @pl.when(r != slot)
            def _drain():
                copy = pltpu.make_async_copy(
                    recv_buf.at[b, r, pl.ds(0, size)],
                    out_ref.at[r, pl.ds(start, size)],
                    local_sem,
                )
                copy.start()
                copy.wait()

        # Only credits a later chunk waits for, so none outlive the call.
        if i + 2 < num_chunks:
            for offset in range(1, group_size):
                pl.semaphore_signal(
                    credit.at[b], device_id=(peer(offset),), device_id_type=mesh
                )


def dcp_group_all_gather(
    x,
    rank_input,
    *,
    group_size: int,
    collective_id: int = DCP_GROUP_ALL_GATHER_COLLECTIVE_ID,
):
    """``x`` [rows, 128] of every member of this device's DCP group as
    [group_size, rows, 128], by DCP rank (``rank_input``: i32[1])."""
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    if x.ndim != 2 or x.shape[1] != 128:
        raise ValueError(f"expected [rows, 128], got {x.shape}")
    rows = x.shape[0]
    chunk = min(chunk_rows(x.dtype.itemsize), -(-rows // 32) * 32)
    kernel = functools.partial(
        _dcp_group_all_gather_kernel, group_size=group_size, rows=rows, chunk=chunk
    )
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((group_size, *x.shape), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=(pl.BlockSpec(memory_space=pl.ANY),),
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=(
                pltpu.VMEM((2, group_size, chunk, 128), x.dtype),
                pltpu.SemaphoreType.DMA((group_size,)),
                pltpu.SemaphoreType.DMA((group_size,)),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.REGULAR((2,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            collective_id=collective_id, vmem_limit_bytes=48 * 1024 * 1024
        ),
        name=f"dcp_group_all_gather_g{group_size}",
    )(rank_input, x)
