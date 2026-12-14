# SPDX-License-Identifier: Apache-2.0
"""Native BF16 page production for direct-DMA sliding-window attention."""

import functools
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc


@functools.partial(jax.jit, donate_argnums=(0,))
def write_swa_pages(
    pages: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    values: jax.Array,
    *,
    prepared: tuple | None = None,
    plan: tuple | None = None,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Write physical token records, preserving adjacent BF16 rows and null page.

    Records address concatenated banks. Negative and out-of-range records are
    dropped; page zero is reserved. Valid records must be unique within a call.
    Each physical word row has one writer, preserving both halves of packed
    words. The aliased output preserves untouched rows without copying the pool.
    """
    banks = pages if isinstance(pages, tuple) else (pages,)
    if (isinstance(pages, tuple) and len(banks) != 2) or any(
        bank.ndim != 3
        or bank.shape[0] < 1
        or bank.shape[-1] != 512
        or bank.dtype != jnp.bfloat16
        for bank in banks
    ):
        raise ValueError("SWA owners must be BF16 [pages,page_size,512]")
    page_size = banks[0].shape[1]
    if (
        page_size not in (8, 16, 32, 64) and (page_size < 128 or page_size % 128)
    ) or any(bank.shape[1] != page_size for bank in banks):
        raise ValueError("SWA banks need matching page sizes: 8,16,32,64 or 128*n")
    if values.ndim != 2 or values.shape[1] != 512 or values.dtype != jnp.bfloat16:
        raise ValueError("SWA values must be BF16 [N,512]")
    if records.shape != values.shape[:1] or records.dtype != jnp.int32:
        raise ValueError("SWA records must be INT32 [N]")
    if not records.size:
        return pages
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None, "SWA publication requires SparseCore"
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    if prepared is None and plan is None:
        from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

        if prep.admit(
            "swa_pack",
            None if page_size == 64 else f"SWA page size {page_size}, kernel 64",
            tokens=records.shape[0],
            buckets=prep.swa_pack_tokens(),
        ):
            prepared = prep.swa_pack(banks, records, values)
    sc_pack = prepared is None and plan is not None and _sc_pack(records.shape[0])
    # SC pack: the TensorCore only widens each BF16 to one 32-bit word; the
    # SparseCore writer gathers each pair's two token rows and packs them.
    wide = None
    if sc_pack:
        wide = jax.lax.bitcast_convert_type(values, jnp.uint16).astype(jnp.int32)
        # Whole (8, 128) tiles for the SC gather source; row indices are < T.
        wide = jnp.pad(wide, ((0, -wide.shape[0] % 8), (0, 0)))
    result, base = [], 0
    for bank in banks:
        capacity = bank.shape[0] * page_size
        if sc_pack:
            result.append(
                _write_planned_sc(bank, plan[len(result)], wide, mesh, lanes, cores)
            )
            base += capacity
            continue
        if prepared is not None:
            destinations, masks, words = prepared[len(result)]
        elif plan is not None:
            destinations, masks, words = _planned_prepare(
                plan[len(result)], values, lanes_cores=lanes * cores
            )
        else:
            destinations, masks, words = _native_prepare(
                records,
                values,
                base=base,
                capacity=capacity,
                page_size=page_size,
                lanes_cores=lanes * cores,
            )
        # Keep the page-shaped owner: reshaping the whole pool can break aliasing.
        owner = jax.new_ref(bank)

        def kernel(dst_ref, mask_ref, words_ref, owner_ref, old_ref, sem):
            core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
            cache = owner_ref.bitcast(jnp.int32)
            old_ref[...] = jnp.zeros(old_ref.shape, jnp.int32)

            def body(destinations_ref, masks_ref, updates_ref):
                destinations = destinations_ref[...]
                masks = masks_ref[...]
                reads, writes = [], []
                for i in range(lanes):
                    pair = jnp.maximum(destinations[i], 0)
                    cache_row = cache.at[
                        pair // cache.shape[1], pl.ds(pair % cache.shape[1], 1), :
                    ]
                    partial = (destinations[i] >= 0) & (masks[i, 0] != -1)
                    read = pltpu.make_async_copy(
                        cache_row, old_ref.at[pl.ds(i, 1), :], sem.at[i]
                    )
                    reads.append((partial, read))
                    writes.append(
                        (
                            destinations[i] >= 0,
                            pltpu.make_async_copy(
                                old_ref.at[pl.ds(i, 1), :], cache_row, sem.at[i]
                            ),
                        )
                    )

                    @pl.when(partial)
                    def start_read(read=read):
                        read.start()

                for partial, read in reads:

                    @pl.when(partial)
                    def wait_read(read=read):
                        read.wait()

                old_ref[...] = (old_ref[...] & ~masks) | updates_ref[...]
                for valid, write in writes:

                    @pl.when(valid)
                    def start_write(write=write):
                        write.start()

                for valid, write in writes:

                    @pl.when(valid)
                    def wait_write(write=write):
                        write.wait()

            pltpu.emit_pipeline(
                body,
                grid=(destinations.shape[0] // (lanes * cores),),
                tiling=pltpu.Tiling.SPARSE_CORE,
                in_specs=(
                    pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                    pl.BlockSpec((lanes, 512), lambda b: (b * cores + core, 0)),
                    pl.BlockSpec((lanes, 512), lambda b: (b * cores + core, 0)),
                ),
            )(dst_ref, mask_ref, words_ref)

        cast(
            Callable[..., tuple[()]],
            pl.kernel(
                kernel,
                mesh=mesh,
                out_type=(),
                scratch_types=(
                    pltpu.VMEM((lanes, 512), jnp.int32),
                    pltpu.SemaphoreType.DMA((lanes,)),
                ),
                compiler_params=pltpu.CompilerParams(
                    use_tc_tiling_on_sc=True,
                    needs_layout_passes=True,
                    disable_bounds_checks=True,
                ),
                name="write_swa_owned_pages",
            ),
        )(destinations, masks, words, owner)
        result.append(jax.freeze(owner))
        base += capacity
    return (result[0], result[1]) if isinstance(pages, tuple) else result[0]


_SC_PACK_LOGGED: set = set()


# Decode-sized publishes only: there one writer block of lanes slots holds the
# records. An extend publish (thousands of consecutive tokens) activates every
# block and is unmeasured, so it keeps the TensorCore pack.
SC_PACK_MAX_ROWS = 128
# SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND: extend-sized planned publishes up to this many
# rows take the SC pack too, in the rolled body at any grid (bitwise).
SC_PACK_EXTEND_MAX_ROWS = 4096


def _sc_pack_extend() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND.get())


def _sc_pack(tokens: int) -> bool:
    """SGLANG_TPU_DSV41_SWA_SC_PACK (planned publishes of <= SC_PACK_MAX_ROWS
    rows only); logs once per rows."""
    from sglang_tpu.envs import envs as tpu_envs

    limit = SC_PACK_EXTEND_MAX_ROWS if _sc_pack_extend() else SC_PACK_MAX_ROWS
    used = bool(tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK.get()) and tokens <= limit
    if (tokens, used) not in _SC_PACK_LOGGED:
        _SC_PACK_LOGGED.add((tokens, used))
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=swa_sc_pack used=%s rows=%d", used, tokens
        )
    return used


_SC_PACK_ROLLED_LOGGED: set = set()


def _sc_pack_rolled(slots: int) -> bool:
    """SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED; logs once per padded slot count."""
    from sglang_tpu.envs import envs as tpu_envs

    used = bool(tpu_envs.SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED.get())
    if (slots, used) not in _SC_PACK_ROLLED_LOGGED:
        _SC_PACK_ROLLED_LOGGED.add((slots, used))
        import logging

        logging.getLogger(__name__).info(
            "[dsv41] site=swa_sc_pack_rolled used=%s slots=%d", used, slots
        )
    return used


def _sc_pack_rows(bank_plan, lanes, cores):
    """Per sorted slot: (destination pair or -1, BF16-half mask, low and high
    value rows), padded to whole writer blocks.

    The rows reproduce `_planned_prepare`'s words: an even slot packs its own
    token low and its partner (the next slot) high when the pair has one; an
    odd slot packs itself high. A half the mask drops reads the slot's own row,
    and padding slots read real rows too (an ignored gather lane is not relied
    on), so every gathered row is in range.
    """
    order, even, has_odd, destinations, masks = bank_plan
    n = order.shape[0]
    padding = -n % (lanes * cores)
    next_order = jnp.concatenate((order[1:], order[:1]))
    low = order
    high = jnp.where(even & has_odd, next_order, order)
    spare = jnp.arange(padding, dtype=jnp.int32) % n
    destinations = jnp.pad(destinations, (0, padding), constant_values=-1)
    # A writer block (one lane vector) that writes no pair gathers nothing: its
    # rows are -1 and the kernel skips it. Most blocks are padding at decode
    # (lanes x cores slots for a handful of records), and gathering their spare
    # rows would compete for HBM with the TensorCore. Blocks that write keep a
    # real row in every lane.
    written = jnp.repeat(jnp.max(destinations.reshape(-1, lanes), axis=1) >= 0, lanes)
    return (
        destinations,
        jnp.pad(masks, (0, padding)),
        jnp.where(written, jnp.concatenate((low, spare)), -1),
        jnp.where(written, jnp.concatenate((high, spare)), -1),
    )


def _write_planned_sc(bank, bank_plan, wide, mesh, lanes, cores):
    """`write_swa_pages`' planned publish of one bank, packing on SparseCore.

    ``wide`` is [T,512] INT32, each BF16 value's bits in the low half. Per
    writer block the SparseCore gathers the low and high token rows by index,
    packs ``low | high << 16`` and applies each slot's BF16-half mask while it
    read-modify-writes the pair's word row, so the TensorCore no longer gathers,
    packs, pads or broadcasts masks per layer. Bitwise equal to the
    `_planned_prepare` path: the same word reaches the same row.
    """
    destinations, masks, low_rows, high_rows = _sc_pack_rows(bank_plan, lanes, cores)
    owner = jax.new_ref(bank)
    # One writer block per subcore (grid 1), the only shape the SC pack serves
    # (<= SC_PACK_MAX_ROWS records); a multi-step pipeline keeps the unrolled body.
    # SGLANG_TPU_DSV41_SWA_SC_PACK_EXTEND lifts the grid-1 condition: the rolled body
    # serves every block of a multi-step pipeline (bitwise).
    rolled = (
        destinations.shape[0] == lanes * cores or _sc_pack_extend()
    ) and _sc_pack_rolled(destinations.shape[0])

    def kernel(dst_ref, mask_ref, low_ref, high_ref, wide_ref, owner_ref, *scratch):
        old_ref, low_buf, high_buf, sem = scratch
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        cache = owner_ref.bitcast(jnp.int32)

        def rolled_body(destinations_ref, masks_ref, lows_ref, highs_ref):
            """SGLANG_TPU_DSV41_SWA_SC_PACK_ROLLED: the same gathers, reads, masked
            word update and writes as `body`, with the per-lane work in rolled loops
            (a lane's scalars read by a broadcast-index gather), so the SparseCore
            program is a fraction of the 16x unrolled one and launches faster.

            Lane i's write starts right after its own read-modify-write instead of
            after every lane's read. Results are unchanged because no two slots
            write one row: _plan_bank gives a pair row only to the first slot of
            that pair after the sort (``boundary``), every other slot -1, so the
            non-negative destinations of a call are unique."""
            gathers = [
                pltpu.make_async_copy(
                    wide_ref.at[plsc.Indices(rows_ref[...])], buf, sem.at[lanes + k]
                )
                for k, (rows_ref, buf) in enumerate(
                    ((lows_ref, low_buf), (highs_ref, high_buf))
                )
            ]
            active = lows_ref[...][0] >= 0

            def pick(ref, i):
                return plsc.load_gather(ref, [jnp.full((lanes,), i, jnp.int32)])[0]

            def cache_row(dst):
                pair = jnp.maximum(dst, 0)
                return cache.at[
                    pair // cache.shape[1], pl.ds(pair % cache.shape[1], 1), :
                ]

            @pl.when(active)
            def start_gathers():
                for gather in gathers:
                    gather.start()

            def start_read(i):
                dst = pick(destinations_ref, i)

                @pl.when((dst >= 0) & (pick(masks_ref, i) != -1))
                def start():
                    pltpu.make_async_copy(
                        cache_row(dst), old_ref.at[pl.ds(i, 1), :], sem.at[i]
                    ).start()

            def update_and_write(i):
                dst, mask = pick(destinations_ref, i), pick(masks_ref, i)

                @pl.when((dst >= 0) & (mask != -1))
                def wait_read():
                    pltpu.make_async_copy(
                        cache_row(dst), old_ref.at[pl.ds(i, 1), :], sem.at[i]
                    ).wait()

                @pl.when(dst >= 0)
                def write():
                    rows = pl.ds(i, 1)
                    word = low_buf[rows, :] | (high_buf[rows, :] << 16)
                    old_ref[rows, :] = (old_ref[rows, :] & ~mask) | (word & mask)
                    pltpu.make_async_copy(
                        old_ref.at[rows, :], cache_row(dst), sem.at[i]
                    ).start()

            def wait_write(i):
                dst = pick(destinations_ref, i)

                @pl.when(dst >= 0)
                def wait():
                    pltpu.make_async_copy(
                        old_ref.at[pl.ds(i, 1), :], cache_row(dst), sem.at[i]
                    ).wait()

            # A block that writes nothing (every block past the records at decode)
            # skips the lane loops and their scalar gathers.
            @pl.when(active)
            def writing_block():
                pl.loop(0, lanes)(start_read)
                for gather in gathers:
                    gather.wait()
                pl.loop(0, lanes)(update_and_write)
                pl.loop(0, lanes)(wait_write)

        def body(destinations_ref, masks_ref, lows_ref, highs_ref):
            destinations = destinations_ref[...]
            masks = masks_ref[...]
            gathers = [
                pltpu.make_async_copy(
                    wide_ref.at[plsc.Indices(rows_ref[...])], buf, sem.at[lanes + k]
                )
                for k, (rows_ref, buf) in enumerate(
                    ((lows_ref, low_buf), (highs_ref, high_buf))
                )
            ]
            active = (
                lows_ref[...][0] >= 0
            )  # -1 rows mark a block that writes nothing (_sc_pack_rows)

            @pl.when(active)
            def start_gathers():
                for gather in gathers:
                    gather.start()

            reads, writes = [], []
            for i in range(lanes):
                pair = jnp.maximum(destinations[i], 0)
                cache_row = cache.at[
                    pair // cache.shape[1], pl.ds(pair % cache.shape[1], 1), :
                ]
                partial = (destinations[i] >= 0) & (masks[i] != -1)
                read = pltpu.make_async_copy(
                    cache_row, old_ref.at[pl.ds(i, 1), :], sem.at[i]
                )
                reads.append((partial, read))
                writes.append(
                    (
                        destinations[i] >= 0,
                        pltpu.make_async_copy(
                            old_ref.at[pl.ds(i, 1), :], cache_row, sem.at[i]
                        ),
                    )
                )

                @pl.when(partial)
                def start_read(read=read):
                    read.start()

            @pl.when(active)
            def wait_gathers():
                for gather in gathers:
                    gather.wait()

            words = low_buf[...] | (high_buf[...] << 16)
            for i, (partial, read) in enumerate(reads):

                @pl.when(partial)
                def wait_read(read=read):
                    read.wait()

                mask = masks[i]
                rows = pl.ds(i, 1)
                old_ref[rows, :] = (old_ref[rows, :] & ~mask) | (
                    words[i : i + 1] & mask
                )
            for valid, write in writes:

                @pl.when(valid)
                def start_write(write=write):
                    write.start()

            for valid, write in writes:

                @pl.when(valid)
                def wait_write(write=write):
                    write.wait()

        pltpu.emit_pipeline(
            rolled_body if rolled else body,
            grid=(destinations.shape[0] // (lanes * cores),),
            tiling=pltpu.Tiling.SPARSE_CORE,
            in_specs=tuple(
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)) for _ in range(4)
            ),
        )(dst_ref, mask_ref, low_ref, high_ref)

    cast(
        Callable[..., tuple[()]],
        pl.kernel(
            kernel,
            mesh=mesh,
            out_type=(),
            scratch_types=(
                pltpu.VMEM((lanes, 512), jnp.int32),
                pltpu.VMEM((lanes, 512), jnp.int32),
                pltpu.VMEM((lanes, 512), jnp.int32),
                pltpu.SemaphoreType.DMA((lanes + 2,)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=True,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            name="write_swa_owned_pages_sc_pack" + ("_rolled" if rolled else ""),
        ),
    )(destinations, masks, low_rows, high_rows, wide, owner)
    return jax.freeze(owner)


def _native_prepare(records, values, *, base, capacity, page_size, lanes_cores):
    """One bank's (destinations, masks, words) for the SparseCore writer."""
    plan = _plan_bank(records, base=base, capacity=capacity, page_size=page_size)
    return _planned_prepare(plan, values, lanes_cores=lanes_cores)


def _plan_bank(records, *, base, capacity, page_size):
    """The value-independent part of one bank's publish: sort, pairs, row masks."""
    valid = (records >= max(base, page_size)) & (records < base + capacity)
    local = jnp.where(valid, records - base, capacity)
    order = jnp.argsort(local, stable=True)
    ids = local[order]
    next_ids = jnp.concatenate((ids[1:], jnp.array([capacity], jnp.int32)))
    # TC BF16 tiles pack adjacent token rows into one physical word row.
    pairs = ids // 2
    boundary = (ids < capacity) & jnp.concatenate(
        (jnp.ones(1, jnp.bool_), pairs[1:] != pairs[:-1])
    )
    even = ids % 2 == 0
    has_odd = (~even) | (next_ids // 2 == pairs)
    masks = jnp.where(even, jnp.int32(65535), jnp.int32(0)) | jnp.where(
        has_odd, jnp.int32(-65536), jnp.int32(0)
    )
    return order, even, has_odd, jnp.where(boundary, pairs, -1), masks


def _planned_prepare(bank_plan, values, *, lanes_cores):
    """(destinations, masks, words) of one bank from its plan and this call's values."""
    order, even, has_odd, destinations, masks = bank_plan
    padding = -order.shape[0] % lanes_cores
    destinations = jnp.pad(destinations, (0, padding), constant_values=-1)
    masks = jnp.pad(masks, (0, padding))
    bits = jax.lax.bitcast_convert_type(values[order], jnp.uint16).astype(jnp.uint32)
    next_bits = jnp.concatenate((bits[1:], jnp.zeros((1, 512), jnp.uint32)))
    low = jnp.where(even[:, None], bits, jnp.uint32(0))
    high = jnp.where(even[:, None], next_bits, bits)
    high = jnp.where(has_odd[:, None], high, jnp.uint32(0))
    words = jax.lax.bitcast_convert_type(low | (high << 16), jnp.int32)
    # SC cannot reshape a lane vector for a column broadcast in the kernel.
    masks = jnp.broadcast_to(masks[:, None], (destinations.shape[0], 512))
    return destinations, masks, jnp.pad(words, ((0, padding), (0, 0)))


def swa_publish_plan(pages, records):
    """Per bank, the value-independent publish plan of ``records`` into ``pages``.

    Every layer of a forward writes the same records into its own same-shaped
    pages, so the plan is built once and ``write_swa_pages(plan=...)`` packs
    each layer's values against it; the writer's inputs are unchanged."""
    banks = pages if isinstance(pages, tuple) else (pages,)
    page_size = banks[0].shape[1]
    plan, base = [], 0
    for bank in banks:
        capacity = bank.shape[0] * page_size
        plan.append(
            _plan_bank(records, base=base, capacity=capacity, page_size=page_size)
        )
        base += capacity
    return tuple(plan)
