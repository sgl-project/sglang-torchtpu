# SPDX-License-Identifier: Apache-2.0
"""Gather a batch's live pages of a page-sharded MLA latent cache on every rank.

Page id ``g`` of a cache sharded over a group of ``shards`` ranks lives on role
``g % shards`` at local page ``g // shards`` (attention/pallas/mla_sparse/kv_shard.py).
Each rank DMA-writes its live pages of the batch into slot ``role`` of every
group peer's scratch, so every rank ends up with an unsharded view: scratch page
``(g % shards) * local_pages + g // shards`` is page ``g``. Only live pages move;
the rest of the scratch is never read. A batch's live pages are scattered over
the pool (a radix-cached prefix sits where its first request put it, new tokens'
pages wherever the allocator has free ones), so the copies follow the page list,
one page per copy, not one page range.

Follows ``kernels/oneshot_all_to_all.py`` (entry barrier, symmetric semaphore
pairing), with per-sender copy counts every rank derives from the same
replicated page table.
"""

import functools

# Pallas barrier id; ids in use are listed in k3_megakernel/config.py.
MLA_SHARD_GATHER_COLLECTIVE_ID = 10
# Copies of 2 MiB and more arrived corrupted on tpu7x
# (kernels/oneshot_all_gather.py's measurement); 1 MiB is safe.
_MAX_COPY_BYTES = 1 << 20
# Copies each rank keeps in flight per peer and buffer. At TP16 the gather is
# bandwidth-bound from 4 on (4 / 8 / 16 in flight: same time within 1%).
_IN_FLIGHT = 8


def live_shard_pages(
    page_indices,  # i32[max_num_seqs * pages_per_seq]; allocator page ids
    kv_lens,  # i32[max_num_seqs]; counts this step's tokens
    cu_q_lens,  # i32[max_num_seqs + 1]
    distribution,  # i32[3]; [2] is the number of real requests
    role,  # i32[1]: this rank's role
    *,
    shards: int,
    page_size: int,
    local_pages: int,
    window: int = 0,
):
    """The copy list of this role, ``(pages i32[local_pages], counts i32[shards])``:
    this role's live local pages of the batch in ascending order (0 past them) and
    every role's number of them. Each live page is listed once, also when requests
    share it. ``window`` > 0 keeps only pages a ``window``-token look-back from the
    step's tokens reaches."""
    import jax.numpy as jnp

    max_seqs = kv_lens.shape[0]
    pages_per_seq = page_indices.shape[0] // max_seqs
    pages = page_indices.reshape(max_seqs, pages_per_seq)
    col = jnp.arange(pages_per_seq, dtype=jnp.int32)[None, :]
    real = jnp.arange(max_seqs) < distribution[2]
    end = (kv_lens + page_size - 1) // page_size
    first = jnp.zeros_like(kv_lens)
    if window:
        q_lens = cu_q_lens[1:] - cu_q_lens[:-1]
        first = jnp.maximum(kv_lens - q_lens - (window - 1), 0) // page_size
    live = real[:, None] & (col < end[:, None]) & (col >= first[:, None])
    size = shards * local_pages
    slot = scratch_page_indices(pages, shards=shards, local_pages=local_pages)
    # A bitmap over the pool: a page several requests hold is copied once.
    held = (
        jnp.zeros((size,), jnp.bool_)
        .at[jnp.where(live, slot, size).reshape(-1)]
        .set(True, mode="drop")
        .reshape(shards, local_pages)
    )
    counts = held.sum(axis=1, dtype=jnp.int32)
    own = held[role[0]]
    rank = jnp.cumsum(own, dtype=jnp.int32) - 1
    own_pages = (
        jnp.zeros((local_pages,), jnp.int32)
        .at[jnp.where(own, rank, local_pages)]
        .set(jnp.arange(local_pages, dtype=jnp.int32), mode="drop")
    )
    return own_pages, counts


def _gather_kernel(
    pages_ref,  # i32[L] (SMEM): this rank's live local pages, ascending
    counts_ref,  # i32[shards] (SMEM): live pages of each role
    role_ref,  # i32[1] (SMEM): this rank's role, the output slot it fills
    *refs,  # n inputs [L, ...] in HBM (this rank's pages), n_order unread
    # ordering operands, n outputs [shards, L, ...] in HBM (slot r came from
    # role r), then DMA semaphores send [n, shards], recv [n, shards], local [n]
    shards: int,
    n: int,
    in_flight: int,
    n_order: int = 0,
) -> None:
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    me = lax.axis_index("model").astype(jnp.int32)
    member = jnp.mod(me, shards)
    base = me - member

    def peer(offset: int):
        return base + jnp.mod(member + offset, shards)

    # Entry barrier: no peer writes into this rank's scratch before it entered the
    # kernel, so XLA's buffer reuse around the call cannot race the DMAs.
    barrier = pltpu.get_barrier_semaphore()
    for offset in range(1, shards):
        pl.semaphore_signal(
            barrier, device_id=(peer(offset),), device_id_type=pl.DeviceIdType.MESH
        )
    pl.semaphore_wait(barrier, shards - 1)
    role = role_ref[0]
    srcs, dsts = refs[:n], refs[n + n_order : 2 * n + n_order]
    send_sems, recv_sems, local_sems = refs[2 * n + n_order :]

    def remote(kind, off, page):
        return pltpu.make_async_remote_copy(
            srcs[kind].at[pl.ds(page, 1)],
            dsts[kind].at[role, pl.ds(page, 1)],
            send_sems.at[kind, off],
            recv_sems.at[kind, off],
            device_id=(peer(off),),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def local(kind, page):
        return pltpu.make_async_copy(
            srcs[kind].at[pl.ds(page, 1)],
            dsts[kind].at[role, pl.ds(page, 1)],
            local_sems.at[kind],
        )

    my_count = counts_ref[role]
    steps = my_count
    for r in range(shards):
        steps = jnp.maximum(steps, counts_ref[r])

    # Step j sends own page j and retires the copies of step j - in_flight; every
    # copy is one page, so each wait retires exactly one copy.
    def step(j, carry):
        @pl.when(j < my_count)
        def _send():
            page = pages_ref[j]
            for kind in range(n):
                for off in range(1, shards):
                    remote(kind, off, page).start()
                local(kind, page).start()

        done = j - in_flight

        @pl.when((done >= 0) & (done < my_count))
        def _sent():
            for kind in range(n):
                for off in range(1, shards):
                    remote(kind, off, 0).wait_send()
                local(kind, 0).wait()

        # The copy received from role (role - off) signals recv_sems[off], as
        # the one sent to role (role + off) does on that peer.
        for off in range(1, shards):
            src_role = jnp.mod(role - off, shards)

            @pl.when((done >= 0) & (done < counts_ref[src_role]))
            def _received(off=off):
                for kind in range(n):
                    remote(kind, off, 0).wait_recv()

        return carry

    lax.fori_loop(0, steps + in_flight, step, 0)


def shard_page_gather(
    buffers,  # tuple of [L, ...] page buffers sharded alike: this rank's pages
    pages,  # i32[L] (live_shard_pages)
    counts,  # i32[shards]
    role,  # i32[1]
    *,
    shards: int,
    collective_id: int = MLA_SHARD_GATHER_COLLECTIVE_ID,
    name: str = "shard_page_gather",
    order=None,
):
    """The group's live pages of each buffer as an unsharded scratch, per
    device: ``[shards * L, ...]`` each (scratch_page_indices). The copies keep
    each buffer's own shape: reshaping a page to other tiles would copy the
    pool-sized scratch around the call.

    ``order`` (any small array, never read) becomes an operand of the call: a
    data dependency XLA keeps. An optimization barrier around the inputs does
    not survive to CSE, so two calls on the same pages that differ only in
    their barrier are merged into one."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    n = len(buffers)
    for b in buffers:
        page_bytes = b.size // b.shape[0] * b.dtype.itemsize
        if page_bytes > _MAX_COPY_BYTES:
            raise ValueError(f"a page of {page_bytes} B exceeds one safe copy")
    extra = () if order is None else (order,)
    outs = pl.pallas_call(
        functools.partial(
            _gather_kernel,
            shards=shards,
            n=n,
            in_flight=_IN_FLIGHT,
            n_order=len(extra),
        ),
        out_shape=tuple(
            jax.ShapeDtypeStruct((shards, *b.shape), b.dtype) for b in buffers
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=tuple(
                pl.BlockSpec(memory_space=pl.ANY) for _ in (*buffers, *extra)
            ),
            out_specs=tuple(pl.BlockSpec(memory_space=pl.ANY) for _ in buffers),
            scratch_shapes=(
                pltpu.SemaphoreType.DMA((n, shards)),
                pltpu.SemaphoreType.DMA((n, shards)),
                pltpu.SemaphoreType.DMA((n,)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(collective_id=collective_id),
        name=f"{name}_s{shards}",
    )(
        pages.astype(jnp.int32),
        counts.astype(jnp.int32),
        role.astype(jnp.int32),
        *buffers,
        *extra,
    )
    return tuple(
        out.reshape(shards * b.shape[0], *b.shape[1:]) for out, b in zip(outs, buffers)
    )


def mla_shard_gather(
    nope,  # u8[L, page_size, 4, 128]: this rank's NoPE pages
    rope,  # u8[L, page_size // 4, 4, 128]
    pages,  # i32[L] (live_shard_pages)
    counts,  # i32[shards]
    role,  # i32[1]
    *,
    shards: int,
    collective_id: int = MLA_SHARD_GATHER_COLLECTIVE_ID,
    order=None,
):
    """The group's live pages as unsharded scratch caches, per device:
    (nope u8[shards * L, page_size, 4, 128], rope u8[shards * L, page_size // 4, 4, 128]).
    ``order``: see shard_page_gather."""
    return shard_page_gather(
        (nope, rope), pages, counts, role, shards=shards, collective_id=collective_id,
        name="mla_shard_gather", order=order,
    )  # fmt: skip


def scratch_page_indices(page_indices, *, shards: int, local_pages: int):
    """Allocator page ids -> pages of mla_shard_gather's scratch."""
    shift = shards.bit_length() - 1
    return (page_indices & (shards - 1)) * local_pages + (page_indices >> shift)
