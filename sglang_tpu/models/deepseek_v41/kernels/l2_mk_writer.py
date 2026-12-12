# SPDX-License-Identifier: Apache-2.0
"""Local writer of a Layout-2 verify segment's new SWA rows (l2_mk_program).

The segment kernel reads every layer's SWA pages and returns this step's rows;
this writer then puts them into the pages, in the same program, aliasing the
donated pools. It does no remote DMA: XLA copies an operand a remote-DMA kernel
aliases (F-0134), but updates a plain local scatter in place.

Same pool update as the unfused path's ``ops/csa2.publish_swa``
(``paged_swa.write_swa_pages``): row ``r`` of ``rows`` goes to token slot
``records[r]`` of the ``[pages, 64, 512]`` BF16 pages; slots on the null page
(< 64), past the pages and negative ones (padding rows, -1) are dropped; valid
slots are unique. Every layer of a segment writes the same ``records``.

``impl="pallas_rmw"`` (Perf Lab A-738) does the same update in one local Pallas
call per segment: a [P, 64, 512] BF16 pool is (8,128)(2,1)-tiled in HBM, so one
token slot is no DMA target and the aligned unit is a 16-slot tile (16 KiB). It
reads every touched tile of every layer HBM -> VMEM, merges the rows into them
with a sublane select and writes the tiles back.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.pallas_hbm_pin import with_hbm_pins


def write_swa_rows(pages: jax.Array, records: jax.Array, rows: jax.Array) -> jax.Array:
    """``pages`` [P, S, 512] bf16 with ``rows`` [T, 512] at ``records`` [T] i32."""
    num_pages, page_size = pages.shape[0], pages.shape[1]
    valid = (records >= page_size) & (records < num_pages * page_size)
    # Index the page-shaped pool as is: reshaping the whole pool can break
    # its aliasing (paged_swa.write_swa_pages keeps the same owner).
    # Dropped rows get distinct out-of-range pages, so every index is unique.
    dropped = num_pages + jnp.arange(records.shape[0], dtype=records.dtype)
    page = jnp.where(valid, records // page_size, dropped)
    slot = jnp.where(valid, records % page_size, 0)
    return pages.at[page, slot].set(
        rows.astype(pages.dtype), mode="drop", unique_indices=True
    )


# pallas_rmw: BF16 slots per (8,128)(2,1) HBM tile of a [P, 64, 512] pool.
RMW_TILE = 16


def _rmw_kernel(n_layers, rows, page_size, capacity, recs_ref, rows_hbm, *refs):
    # refs: the aliased pool inputs (unused: the outputs are the same buffers),
    # the pool outputs, then the scratch.
    outs = refs[n_layers : 2 * n_layers]
    rows_vmem, buf, rsem, rdsem, wrsem = refs[2 * n_layers :]

    rec = [recs_ref[t] for t in range(rows)]
    valid = [(r >= page_size) & (r < capacity) for r in rec]
    # A valid record's tile key; a dropped one gets a key no other record has.
    key = [jnp.where(v, r // RMW_TILE, -1 - t) for t, (r, v) in enumerate(zip(rec, valid))]
    # leader[t]: the first valid record in t's tile (t itself when none comes
    # before it); only leaders read and write their tile.
    leader = []
    for t in range(rows):
        lead = jnp.int32(t)
        for u in range(t - 1, -1, -1):
            lead = jnp.where(valid[u] & (key[u] == key[t]), jnp.int32(u), lead)
        leader.append(lead)
    is_lead = [valid[t] & (leader[t] == t) for t in range(rows)]

    def tile_copy(layer, t, read):
        page = rec[t] // page_size
        start = pl.multiple_of(rec[t] % page_size - rec[t] % RMW_TILE, RMW_TILE)
        hbm = outs[layer].at[page, pl.ds(start, RMW_TILE)]
        if read:
            return pltpu.make_async_copy(hbm, buf.at[layer, t], rdsem.at[layer, t])
        return pltpu.make_async_copy(buf.at[layer, t], hbm, wrsem.at[layer, t])

    def each_lead(fn):
        for t in range(rows):

            @pl.when(is_lead[t])
            def _():
                for layer in range(n_layers):
                    fn(layer, t)

    # Every read in flight at once, then merge, then every write.
    rows_copy = pltpu.make_async_copy(rows_hbm, rows_vmem, rsem.at[0])
    rows_copy.start()
    each_lead(lambda layer, t: tile_copy(layer, t, True).start())
    rows_copy.wait()
    each_lead(lambda layer, t: tile_copy(layer, t, True).wait())

    width = buf.shape[-1]
    sub = jax.lax.broadcasted_iota(jnp.int32, (RMW_TILE, width), 0)
    for t in range(rows):

        @pl.when(valid[t])
        def _():
            mask = sub == rec[t] % RMW_TILE
            for layer in range(n_layers):
                row = jnp.broadcast_to(rows_vmem[layer, pl.ds(t, 1), :], (RMW_TILE, width))
                buf[layer, leader[t]] = jnp.where(mask, row, buf[layer, leader[t]])

    each_lead(lambda layer, t: tile_copy(layer, t, False).start())
    each_lead(lambda layer, t: tile_copy(layer, t, False).wait())


def _write_pallas_rmw(pools, records, rows, *, interpret=False):
    """The tile read-modify-write writer: one pallas_call that aliases only the
    pools (inputs 2.. -> outputs) and pins them and the rows to HBM."""
    n_layers, t, width = rows.shape
    num_pages, page_size = pools[0].shape[0], pools[0].shape[1]
    dtype = pools[0].dtype
    if page_size % RMW_TILE or dtype != jnp.bfloat16:
        raise ValueError(f"pallas_rmw writes [P, 16k, W] bf16 pages, not {pools[0].shape} {dtype}")
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    pinned = jax.ShapeDtypeStruct if interpret else pltpu.HBM
    call = pl.pallas_call(
        functools.partial(_rmw_kernel, n_layers, t, page_size, num_pages * page_size),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[hbm] * (1 + n_layers),
            out_specs=[hbm] * n_layers,
            scratch_shapes=[
                pltpu.VMEM((n_layers, t, width), dtype),
                pltpu.VMEM((n_layers, t, RMW_TILE, width), dtype),
                pltpu.SemaphoreType.DMA((1,)),
                pltpu.SemaphoreType.DMA((n_layers, t)),
                pltpu.SemaphoreType.DMA((n_layers, t)),
            ],
        ),
        out_shape=[pinned(p.shape, p.dtype) for p in pools],
        input_output_aliases={2 + i: i for i in range(n_layers)},
        name=f"dsv41_l2_mk_swa_rmw_writer_L{n_layers}_t{t}",
        **({"interpret": True} if interpret else {}),
    )
    if not interpret:  # interpret mode has no memory spaces to pin
        # Pinned or XLA may place a pool in VMEM around the call (LF-0022).
        call = with_hbm_pins(call, range(1, 2 + n_layers))
    return list(call(records.astype(jnp.int32), rows.astype(dtype), *pools))


def _write_sparsecore(pools, records, rows):
    """The unfused path's SparseCore writer, one publish plan for the segment
    (every layer writes the same records into same-shaped pages)."""
    from sglang_tpu.models.deepseek_v41.kernels import paged_swa

    plan = paged_swa.swa_publish_plan(pools[0], records)
    return [
        paged_swa.write_swa_pages(pool, records, rows[i], plan=plan)
        for i, pool in enumerate(pools)
    ]


def write_segment_rows(
    pools, records: jax.Array, rows: jax.Array, *, impl: str, interpret: bool = False
):
    """New ``pools`` (one [P, 64, 512] page buffer per layer) with ``rows``
    [L, T, 512] written at ``records`` [T]. ``interpret``: pallas_rmw in Pallas
    interpret mode (CPU tests)."""
    if len(pools) != rows.shape[0]:
        raise ValueError(f"{len(pools)} pools for {rows.shape[0]} layers of rows")
    # Every read of the old pages (the segment kernel's) finishes before the
    # write; otherwise XLA keeps the old pool alive and copies it.
    pools, rows = jax.lax.optimization_barrier((list(pools), rows))
    if impl == "sparsecore":
        return _write_sparsecore(pools, records, rows)
    if impl == "pallas_rmw":
        return _write_pallas_rmw(pools, records, rows, interpret=interpret)
    if impl != "xla":
        raise ValueError(f"unknown SWA row writer {impl!r}")
    return [write_swa_rows(pool, records, rows[i]) for i, pool in enumerate(pools)]
