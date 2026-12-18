# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""DEV (V3DEV=a2a): routed, expert-chunked dispatch in place of the all-gather.

Each shard sorts its own (token, slot) pairs by expert (srclist), gathers the
sorted pairs' e4m3 rows into one buffer, and copies every (destination,
expert) segment straight into the destination's routed rows: the run of
(expert, this shard) in the layer's routed-row layout (8-row aligned runs,
expert-major, then source shard). Local experts form chunks, each with its own
receive semaphore, sent in chunk order, so the FFN kernel starts on chunk 0's
experts while later chunks are still landing. Only routed rows travel.
"""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import layout
from .layout import COLLECTIVE_ID_TRANSPORT, ROW_BLOCK, device_coords

SORT_BLOCK = 512  # sorted rows per grid step of the gather


def chunk_bounds(experts_per_shard, sizes):
    """Chunk bounds over the local experts from chunk sizes summing to them."""
    if sum(sizes) != experts_per_shard:
        raise ValueError(f"chunks {sizes} do not cover {experts_per_shard} experts")
    out = [0]
    for size in sizes:
        out.append(out[-1] + size)
    return tuple(out)


def sort_rows(x, tokens_sorted):
    """x [Ts, sub, LANES] (the shard's rows) -> [P, sub, LANES], row k =
    x[tokens_sorted[k]] (P a multiple of SORT_BLOCK; padding pairs take row
    tokens_sorted[k] too, which the caller keeps in range)."""
    ts, sub, lanes = x.shape
    p = tokens_sorted.shape[0]
    assert p % SORT_BLOCK == 0, p

    def kernel(tok_ref, x_ref, o_ref):
        base = pl.program_id(0) * SORT_BLOCK

        def one(t, carry):
            o_ref[t] = x_ref[tok_ref[base + t]]
            return carry

        lax.fori_loop(0, SORT_BLOCK, one, 0, unroll=8)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((p, sub, lanes), x.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(p // SORT_BLOCK,),
            in_specs=[pl.BlockSpec((ts, sub, lanes), lambda i, t: (0, 0, 0))],
            out_specs=pl.BlockSpec((SORT_BLOCK, sub, lanes), lambda i, t: (i, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        name="fused_ep_a2a_sort_rows",
    )(jnp.clip(tokens_sorted, 0, ts - 1).astype(jnp.int32), x)


def send_segments(offsets_all, me, *, num_shards, experts_per_shard):
    """([S, El, 3] int32 (sorted row, destination routed row, rows) of every
    (destination, local expert) segment this shard sends; rows this shard
    sends to other shards).

    offsets_all [S, >= E + 1]: every shard's sorted-list offsets (offset e =
    its pairs routed to experts below e). The destination row follows the
    shard tables' layout: runs aligned to ROW_BLOCK, a run's start the
    exclusive sum of the earlier sources' aligned runs, an expert's base the
    exclusive sum of the earlier local experts' aligned rows."""
    e_all = num_shards * experts_per_shard
    off = offsets_all[:, : e_all + 1].astype(jnp.int32)
    counts = off[:, 1:] - off[:, :-1]  # [S, E]
    aligned = (counts + (ROW_BLOCK - 1)) & jnp.int32(-ROW_BLOCK)
    run_start = jnp.cumsum(aligned, axis=0) - aligned  # [S, E] by source
    expert_rows = aligned.sum(axis=0).reshape(num_shards, experts_per_shard)
    base = (jnp.cumsum(expert_rows, axis=1) - expert_rows).reshape(-1)  # [E]
    mine = lambda a: lax.dynamic_index_in_dim(a, me, axis=0, keepdims=False)
    src = mine(off)[:-1]
    dst = base + mine(run_start)
    n = mine(counts)
    if "a2a8" in __import__("os").environ.get("V3DEV", "").split(","):
        # DEV: whole 8-row DMAs (the run's padding rows travel too)
        n = (n + (ROW_BLOCK - 1)) & jnp.int32(-ROW_BLOCK)
    seg = jnp.stack([src, dst, n], axis=-1).reshape(num_shards, experts_per_shard, 3)
    peers = jnp.arange(num_shards, dtype=jnp.int32)
    sent = jnp.sum(
        jnp.where(peers[:, None] != me, n.reshape(num_shards, experts_per_shard), 0)
    )
    return seg, sent


def _seg_copy(src_hbm, dst_hbm, s0, d0, n, bits, local, peer, recv, sent, mesh_axes):
    """Rows [s0, s0 + n) of src into the peer's dst from row d0, one DMA per
    set bit of n (DMA shapes are static)."""
    for bit in reversed(range(bits)):
        size = 1 << bit
        off = (n >> (bit + 1)) << (bit + 1)

        @pl.when((n & size) != 0)
        def _(size=size, off=off):
            src = src_hbm.at[pl.ds(s0 + off, size)]
            dst = dst_hbm.at[pl.ds(d0 + off, size)]
            if local:
                pltpu.make_async_copy(src, dst, recv).start()
            else:
                pltpu.make_async_remote_copy(
                    src_ref=src,
                    dst_ref=dst,
                    send_sem=sent,
                    recv_sem=recv,
                    device_id=device_coords(peer, mesh_axes),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()


def dispatch(
    segments, shard, rows_sorted, *, landing_rows, bounds, max_rows, mesh_axes
):
    """Starts every segment into its destination's landing buffer, chunk by
    chunk, peers staggered by shard. Returns (landing [landing_rows, ...],
    rows_sorted (the buffer the DMAs read: keep it to the send wait), receive
    semaphores [chunks], send semaphore) without waiting."""
    num_shards = segments.shape[0]
    nc = len(bounds) - 1
    bits = max(int(max_rows), 1).bit_length()

    def kernel(seg_ref, me_ref, x_hbm, out_hbm, x_alias, recv_sems, sent):
        del x_alias
        me = me_ref[0]
        bar = pltpu.get_barrier_semaphore()
        for p in range(num_shards):
            pl.semaphore_signal(
                bar,
                device_id=device_coords(jnp.int32(p), mesh_axes),
                device_id_type=pl.DeviceIdType.MESH,
            )
        pl.semaphore_wait(bar, num_shards)
        for c in range(nc):
            for dd in range(num_shards):
                peer = lax.rem(me + dd, num_shards)

                def seg(e, carry, c=c, dd=dd, peer=peer):
                    s0, d0, n = (seg_ref[peer, e, f] for f in range(3))
                    _seg_copy(
                        x_hbm,
                        out_hbm,
                        s0,
                        d0,
                        n,
                        bits,
                        dd == 0,
                        peer,
                        recv_sems.at[c],
                        sent,
                        mesh_axes,
                    )
                    return carry

                lax.fori_loop(bounds[c], bounds[c + 1], seg, 0)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        kernel,
        out_shape=(
            pltpu.HBM((landing_rows,) + rows_sorted.shape[1:], rows_sorted.dtype),
            pltpu.HBM(rows_sorted.shape, rows_sorted.dtype),
            pltpu.SemaphoreType.DMA((nc,)),
            pltpu.SemaphoreType.DMA(()),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2, in_specs=[hbm], out_specs=(hbm, hbm, sem, sem)
        ),
        input_output_aliases={2: 1},
        compiler_params=pltpu.CompilerParams(
            collective_id=COLLECTIVE_ID_TRANSPORT, has_side_effects=layout.SIDE_EFFECTS
        ),
        name="fused_ep_a2a_dispatch",
    )(segments.astype(jnp.int32), shard.reshape(1).astype(jnp.int32), rows_sorted)


def wait_sent(out, sent_sem, n_rows, rows_sorted):
    """out (aliased) once this shard's n_rows remote sends, counted on
    sent_sem, have left rows_sorted (the buffer they read, kept alive here).
    The caller consumes the returned out, so the wait cannot be dropped."""

    def kernel(n_ref, out_hbm, sem_ref, x_hbm, o_ref):
        del out_hbm, o_ref
        n = n_ref[0]
        eight = pltpu.make_async_copy(
            x_hbm.at[pl.ds(0, 8)], x_hbm.at[pl.ds(0, 8)], sem_ref
        )
        one = pltpu.make_async_copy(
            x_hbm.at[pl.ds(0, 1)], x_hbm.at[pl.ds(0, 1)], sem_ref
        )
        lax.fori_loop(0, n // 8, lambda _, c: (eight.wait(), c)[1], 0)
        lax.fori_loop(0, n % 8, lambda _, c: (one.wait(), c)[1], 0)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        kernel,
        out_shape=pltpu.HBM(out.shape, out.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[hbm, sem, hbm], out_specs=hbm
        ),
        input_output_aliases={1: 0},
        name="fused_ep_a2a_wait_sent",
    )(
        n_rows.reshape(1).astype(jnp.int32),
        out,
        sent_sem,
        pltpu.with_memory_space_constraint(rows_sorted, pltpu.MemorySpace.HBM),
    )


def wait_chunks(landing, recv_sems, counts):
    """DEV (V3DEV=a2axla): landing once every chunk's semaphore saw its
    counts[c] rows, as its own program before the FFN kernel."""
    nc = counts.shape[0]

    def kernel(n_ref, x_hbm, sem_ref, out_hbm):
        del out_hbm
        for c in range(nc):
            n = n_ref[c]
            eight = pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, 8)], x_hbm.at[pl.ds(0, 8)], sem_ref.at[c]
            )
            one = pltpu.make_async_copy(
                x_hbm.at[pl.ds(0, 1)], x_hbm.at[pl.ds(0, 1)], sem_ref.at[c]
            )
            lax.fori_loop(0, n // 8, lambda _, k: (eight.wait(), k)[1], 0)
            lax.fori_loop(0, n % 8, lambda _, k: (one.wait(), k)[1], 0)

    hbm = pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)
    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        kernel,
        out_shape=pltpu.HBM(landing.shape, landing.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, in_specs=[hbm, sem], out_specs=hbm
        ),
        input_output_aliases={1: 0},
        name="fused_ep_a2a_wait_chunks",
    )(counts.astype(jnp.int32), landing, recv_sems)


def probe_sems(recv_sems, sent_sem, after):
    """DEV: the semaphores' current values, [nc + 1] int32 (after: ordering)."""
    nc = recv_sems.shape[0] if hasattr(recv_sems, "shape") else 0

    def kernel(r_ref, s_ref, a_ref, o_ref):
        del a_ref
        for c in range(o_ref.shape[0] - 1):
            o_ref[c] = pl.semaphore_read(r_ref.at[c])
        o_ref[o_ref.shape[0] - 1] = pl.semaphore_read(s_ref)

    sem = pl.BlockSpec(memory_space=pltpu.SEMAPHORE)
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((nc + 1,), jnp.int32),
        in_specs=[sem, sem, pl.BlockSpec(memory_space=pltpu.MemorySpace.HBM)],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
        name="fused_ep_a2a_probe",
    )(recv_sems, sent_sem, after)
