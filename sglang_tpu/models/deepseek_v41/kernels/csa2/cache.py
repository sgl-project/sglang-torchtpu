# SPDX-License-Identifier: Apache-2.0
"""CSA2 cache encoding, publication, gathering and address preparation.

This is a distinct quantization policy from the epic NoPE/FP32-scale-periodic
plus BF16 RoPE cache. Callers must opt into that policy, not reinterpret an
existing native cache as these words.
"""

import functools
from typing import cast

import jax
import jax.numpy as jnp

MIN_KV_AMAX = 1e-4

# Dual-SC gather row cap: only split when rows <= 16 (row_split > 1 on 32-subcore
# TPU7x), leaving r24+ on the unchanged baseline gather path with zero IR change.
DUAL_SC_GATHER_MAX_ROWS = 16


@jax.jit
def encode_csa2_kv(latent: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Post-RoPE BF16 [N,512] -> INT32 [N,128], FP32 [N] scales.

    Byte g of word lane encodes feature g*128+lane. Quantize the unique
    compressed records once, before publishing them, not after query gather.
    """
    if latent.ndim != 2 or latent.shape[1] != 512 or latent.dtype != jnp.bfloat16:
        raise ValueError("CSA2 latents must be BF16 [N,512]")
    values = latent.astype(jnp.float32)
    fp8_max = float(jnp.finfo(jnp.float8_e4m3fn).max)
    scales = jnp.maximum(jnp.abs(values).max(axis=1), MIN_KV_AMAX) / fp8_max
    quantized = (values / scales[:, None]).astype(jnp.float8_e4m3fn)
    planes = jax.lax.bitcast_convert_type(quantized, jnp.uint8).reshape(-1, 4, 128)
    planes = planes.astype(jnp.uint32)
    words = (
        planes[:, 0] | (planes[:, 1] << 8) | (planes[:, 2] << 16) | (planes[:, 3] << 24)
    )
    return jax.lax.bitcast_convert_type(words, jnp.int32), scales


@functools.partial(
    jax.jit, static_argnames=("deep", "exact_rows", "live_rows", "dual_sc")
)
def gather_csa2_kv_sc(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    *,
    deep: bool = False,
    exact_rows: bool = False,
    live_rows: bool = False,
    dual_sc: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """SparseCore producer; invalid rows are zeroed once before any reuse.

    ``deep`` keeps three staging slots in flight and zeroes invalid rows with
    a masked DMA instead of clearing every slot with vector stores.
    ``exact_rows`` (SGLANG_TPU_DSV41_CSA2_GATHER_EXACT_ROWS): the work is one
    unit per vector subcore, padded to a whole wave of subcores;
    subcores past the last real unit skip their gathers and writes, and the
    outputs are exactly ``records.size`` rows. The real rows are unchanged.
    ``live_rows`` (deep only; csa2_pipeline's deep gather sets it): a unit
    whose ids are all negative skips its gathers and writes zeroed staging
    rows instead of gathered zero rows; the output bits are the same.
    ``dual_sc`` (SGLANG_TPU_DSV41_CSA2_GATHER_DUAL_SC): gated to
    ``rows <= DUAL_SC_GATHER_MAX_ROWS`` (16 on TPU7x, ``row_split > 1``);
    splits each 512-id query row across 2 or 4 subcores, interleaves logical
    workers across both SparseCores (SC0 + SC1), and elides index padding when
    ``exact_rows`` is set. For ``rows > 16`` (r24+), falls back to the exact
    unchanged baseline path with zero IR change. Bitwise identical to
    ``dual_sc=False``.
    """
    banks = words if isinstance(words, tuple) else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("CSA2 requires matching one or two word/scale banks")
    for bank, scale in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("CSA2 word banks must be INT32 [records,128]")
        if (
            not bank.shape[0]
            or scale.shape != bank.shape[:1]
            or scale.dtype != jnp.float32
        ):
            raise ValueError("CSA2 scale banks must be nonempty FP32 [records]")
    if records.ndim != 2 or records.shape[1] != 512 or records.dtype != jnp.int32:
        raise ValueError("CSA2 selection IDs must be INT32 [T,512]")
    if live_rows and not deep:
        raise ValueError("live_rows requires the deep CSA2 gather")
    if not records.size:
        return jnp.zeros((*records.shape, 128), jnp.int32), jnp.zeros(
            records.shape, jnp.float32
        )
    if exact_rows and records.size % 16384:
        # 16,384 ids = a v7x subcore wave; an unpadded T runs the served program.
        _log_exact_rows(int(records.shape[0]))
    if live_rows:
        _log_live_rows(int(records.shape[0]))
    if deep:
        return _gather_sc_banked_deep(
            banks, scale_banks, records, exact_rows, live_rows, dual_sc
        )
    return _gather_sc_banked(banks, scale_banks, records, exact_rows, dual_sc)


def _sc_gather_split(rows: int, cores: int) -> int:
    """Sub-units per 512-id query row (1, 2, or 4) to utilize both SparseCores.

    Keeps steps = (512 // split) // (lanes * streams) >= 2 on TPU7x
    (lanes=16, streams<=4), preserving the deep three-slot gather prologue
    while balancing small verify batches symmetrically across SC0 and SC1.
    """
    if rows * 4 <= cores:
        return 4
    if rows * 2 <= cores:
        return 2
    return 1


@functools.cache
def _log_dual_sc(rows: int, split: int) -> None:
    import logging

    logging.getLogger(__name__).info(
        "[csa2] SC gather dual-SC engaged: %d query rows (split=%d, units=%d)",
        rows,
        split,
        rows * split,
    )


@functools.cache
def _log_live_rows(rows: int) -> None:
    # Engagement, once per traced row count.
    import logging

    logging.getLogger(__name__).info(
        "[csa2] SC gather live rows engaged: %d query rows", rows
    )


@functools.cache
def _log_exact_rows(rows: int) -> None:
    # Engagement, once per traced row count.
    import logging

    logging.getLogger(__name__).info(
        "[csa2] SC gather exact rows engaged: %d query rows (%d ids)", rows, rows * 512
    )


def _gather_sc_banked(words, scales, records, exact_rows=False, dual_sc=False):
    """Masked DMA into shared VMEM; no concatenated HBM cache.

    Two streams follow the latest epic banked gather's v7x DMA concurrency
    bound. Complementary bank masks fill disjoint rows of each staging slot.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    row_split = (
        _sc_gather_split(records.shape[0], cores)
        if (dual_sc and records.shape[0] <= DUAL_SC_GATHER_MAX_ROWS)
        else 1
    )
    use_dual_sc = dual_sc and row_split > 1
    if use_dual_sc:
        _log_dual_sc(int(records.shape[0]), row_split)
    streams, subchunks = (4 if len(words) == 1 else 2), (512 // row_split) // lanes
    block = cores * lanes * subchunks
    count = records.size
    padding = -count % block
    # One unit = one subcore's lanes * subchunks ids (512 // row_split).
    assert count % (lanes * subchunks) == 0, "ids must be whole query-row units"
    units = count // (lanes * subchunks)
    # Without padding every subcore has a real unit: the served program as is.
    exact_rows = exact_rows and padding > 0
    rows_out = count if exact_rows else count + padding
    if use_dual_sc and (exact_rows or padding == 0):
        indices = records.reshape(-1)
    else:
        indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        scale_buf,
        read_sem,
        write_sem,
    ):
        if use_dual_sc:
            sc = jax.lax.axis_index(mesh.core_axis_name)
            subcore = jax.lax.axis_index(mesh.subcore_axis_name)
            core = subcore * info.num_cores + sc
        else:
            core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            unit = pl.program_id(0) * cores + core
            base = unit * subchunks * lanes
            if exact_rows:
                pl.when(unit < units)(functools.partial(body, ids, base))
            else:
                body(ids, base)

        def body(ids, base):

            def gather(step, wait=False):
                slot = step % 2
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    if not wait:
                        word_buf[slot, stream] = jnp.zeros((lanes, 128), jnp.int32)
                        scale_buf[slot, stream] = jnp.zeros((lanes,), jnp.float32)
                    for bank in range(len(words)):
                        local = selected - split if bank else selected
                        own = (local >= 0) & (local < word_refs[bank].shape[0])
                        indexed = plsc.Indices(
                            jnp.where(own, local, -1), ignored_value=-1
                        )
                        for kind, (src, dst) in enumerate(
                            ((word_refs[bank], word_buf), (scale_refs[bank], scale_buf))
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, bank, stream, kind],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def step(index, _):
                slot = index % 2
                gather(index, wait=True)

                @pl.when(index + 1 < steps)
                def prefetch():
                    gather(index + 1)

                copies = []
                for stream in range(streams):
                    offset = base + (index * streams + stream) * lanes
                    for kind, (src, dst) in enumerate(
                        ((word_buf, word_out), (scale_buf, scale_out))
                    ):
                        copy = pltpu.make_async_copy(
                            src.at[slot, stream],
                            dst.at[pl.ds(offset, lanes)],
                            write_sem.at[stream, kind],
                        )
                        copy.start()
                        copies.append(copy)
                for copy in copies:
                    copy.wait()

            gather(jnp.int32(0))
            jax.lax.fori_loop(0, steps, step, None)

        if use_dual_sc and exact_rows:
            in_spec = pl.BlockSpec(
                (lanes * subchunks,),
                lambda b: (jnp.minimum(b * cores + core, units - 1),),
            )
        else:
            in_spec = pl.BlockSpec(
                (lanes * subchunks,),
                lambda b: (b * cores + core,),
            )
        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(in_spec,),
        )(ids_ref)

    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        pl.kernel(
            kernel,
            out_type=(
                jax.ShapeDtypeStruct((rows_out, 128), jnp.int32),
                jax.ShapeDtypeStruct((rows_out,), jnp.float32),
            ),
            scratch_types=(
                pltpu.VMEM((2, streams, lanes, 128), jnp.int32),
                pltpu.VMEM((2, streams, lanes), jnp.float32),
                pltpu.SemaphoreType.DMA((2, len(words), streams, 2)),
                pltpu.SemaphoreType.DMA((streams, 2)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="csa2_banked_word_scale_gather",
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            indices,
        ),
    )
    return out[:count].reshape(*records.shape, 128), scale_out[:count].reshape(
        records.shape
    )


def _gather_sc_banked_deep(
    words, scales, records, exact_rows=False, live_rows=False, dual_sc=False
):
    """``_gather_sc_banked`` with three slots and DMA-zeroed invalid rows.

    The gather for step i + 2 is issued while step i's rows are written, so
    two gathers are in flight instead of one. Each 16-id stream is filled by
    one masked gather per bank plus a masked gather of a zero row for negative
    ids, so every staged row has exactly one writer and no slot is cleared.
    Copies of one slot and stream share a semaphore; with one semaphore per
    source, kind and slot, three- and four-slot versions hung on v7x.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes = info.num_lanes
    cores = info.num_cores * info.num_subcores
    row_split = (
        _sc_gather_split(records.shape[0], cores)
        if (dual_sc and records.shape[0] <= DUAL_SC_GATHER_MAX_ROWS)
        else 1
    )
    use_dual_sc = dual_sc and row_split > 1
    if use_dual_sc:
        _log_dual_sc(int(records.shape[0]), row_split)
    streams, subchunks, slots = (
        (4 if len(words) == 1 else 2),
        (512 // row_split) // lanes,
        3,
    )
    block = cores * lanes * subchunks
    count = records.size
    padding = -count % block
    # One unit = one subcore's lanes * subchunks ids (512 // row_split).
    assert count % (lanes * subchunks) == 0, "ids must be whole query-row units"
    units = count // (lanes * subchunks)
    # Without padding every subcore has a real unit: the served program as is.
    exact_rows = exact_rows and padding > 0
    rows_out = count if exact_rows else count + padding
    if use_dual_sc and (exact_rows or padding == 0):
        indices = records.reshape(-1)
    else:
        indices = jnp.pad(records.reshape(-1), (0, padding), constant_values=-1)
    # One zero row per (subcore, stream, lane): concurrent invalid lanes read
    # distinct rows. When every lane gathered row 0, each negative id cost
    # ~40 ns (v7x); one row per lane shared by all subcores still cost ~5 ns.
    zero_rows = cores * streams * lanes
    zero_words = jnp.zeros((zero_rows, 128), jnp.int32)
    zero_scales = jnp.zeros((zero_rows,), jnp.float32)
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )

    def kernel(
        word_refs,
        scale_refs,
        zero_word_ref,
        zero_scale_ref,
        ids_ref,
        word_out,
        scale_out,
        word_buf,
        scale_buf,
        read_sem,
        write_sem,
    ):
        if use_dual_sc:
            sc = jax.lax.axis_index(mesh.core_axis_name)
            subcore = jax.lax.axis_index(mesh.subcore_axis_name)
            core = subcore * info.num_cores + sc
        else:
            core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))
        split = word_refs[0].shape[0]
        steps = subchunks // streams

        def outer(ids):
            unit = pl.program_id(0) * cores + core
            base = unit * subchunks * lanes
            run = functools.partial(live_body if live_rows else body, ids, base)
            if exact_rows:
                pl.when(unit < units)(run)
            else:
                run()

        def live_body(ids, base):
            # A dead row (every id negative) would gather one zero row per id;
            # it writes zeroed staging rows instead. The row maximum is an
            # elementwise max then lane extraction: this kernel keeps the SC
            # layout passes, which reject tpu.all_reduce.
            def lane_max(i, acc):
                return jnp.maximum(acc, ids[pl.ds(i * lanes, lanes)])

            acc = jax.lax.fori_loop(
                0, subchunks, lane_max, jnp.full((lanes,), -1, jnp.int32)
            )
            top = acc[0]
            for lane in range(1, lanes):
                top = jnp.maximum(top, acc[lane])
            live = top >= 0
            pl.when(live)(functools.partial(body, ids, base))

            @pl.when(jnp.logical_not(live))
            def _():
                # Zeros through the body's own VMEM -> HBM writes, all issued
                # before any wait (a contiguous HBM -> HBM copy from the zero
                # source is slower than gathering on v7x).
                # A later live unit's gathers rewrite every staged row.
                word_buf[0] = jnp.zeros(word_buf.shape[1:], word_buf.dtype)
                scale_buf[0] = jnp.zeros(scale_buf.shape[1:], scale_buf.dtype)

                def zeros(step, wait):
                    # body()'s write(step), sourcing every step from zeroed slot 0.
                    slot = step % slots
                    for stream in range(streams):
                        offset = base + (step * streams + stream) * lanes
                        for src, dst in ((word_buf, word_out), (scale_buf, scale_out)):
                            copy = pltpu.make_async_copy(
                                src.at[0, stream],
                                dst.at[pl.ds(offset, lanes)],
                                write_sem.at[slot, stream],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

                jax.lax.fori_loop(0, steps, lambda i, _: zeros(i, False), None)
                jax.lax.fori_loop(0, steps, lambda i, _: zeros(i, True), None)

        def body(ids, base):

            def gather(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    selected = ids[pl.ds((step * streams + stream) * lanes, lanes)]
                    targets = []
                    any_own = jnp.zeros(selected.shape, jnp.bool_)
                    for bank in range(len(words)):
                        local = selected - split if bank else selected
                        own = (local >= 0) & (local < word_refs[bank].shape[0])
                        any_own = any_own | own
                        targets.append(
                            (
                                word_refs[bank],
                                scale_refs[bank],
                                jnp.where(own, local, -1),
                            )
                        )
                    lane_rows = (
                        core * streams + stream
                    ) * lanes + jax.lax.broadcasted_iota(jnp.int32, selected.shape, 0)
                    targets.append(
                        (
                            zero_word_ref,
                            zero_scale_ref,
                            jnp.where(~any_own, lane_rows, -1),
                        )
                    )
                    for word_src, scale_src, rows in targets:
                        indexed = plsc.Indices(rows, ignored_value=-1)
                        for kind, (src, dst) in enumerate(
                            ((word_src, word_buf), (scale_src, scale_buf))
                        ):
                            copy = pltpu.make_async_copy(
                                src.at[indexed],
                                dst.at[slot, stream],
                                read_sem.at[slot, stream],
                            )
                            if wait:
                                copy.wait()
                            else:
                                copy.start()

            def write(step, wait=False):
                slot = step % slots
                for stream in range(streams):
                    offset = base + (step * streams + stream) * lanes
                    for kind, (src, dst) in enumerate(
                        ((word_buf, word_out), (scale_buf, scale_out))
                    ):
                        copy = pltpu.make_async_copy(
                            src.at[slot, stream],
                            dst.at[pl.ds(offset, lanes)],
                            write_sem.at[slot, stream],
                        )
                        if wait:
                            copy.wait()
                        else:
                            copy.start()

            gather(jnp.int32(0))
            gather(jnp.int32(1))

            def step(index, _):
                gather(index, wait=True)

                # Slot (index + 2) % 3 last held step index - 1, whose writes
                # were waited at the end of that step.
                @pl.when(index + 2 < steps)
                def prefetch():
                    gather(index + 2)

                write(index)
                write(index, wait=True)

            jax.lax.fori_loop(0, steps, step, None)

        if use_dual_sc and exact_rows:
            in_spec = pl.BlockSpec(
                (lanes * subchunks,),
                lambda b: (jnp.minimum(b * cores + core, units - 1),),
            )
        else:
            in_spec = pl.BlockSpec(
                (lanes * subchunks,),
                lambda b: (b * cores + core,),
            )
        pltpu.emit_pipeline(
            outer,
            grid=((count + padding) // block,),
            in_specs=(in_spec,),
        )(ids_ref)

    out, scale_out = cast(
        tuple[jax.Array, jax.Array],
        pl.kernel(
            kernel,
            out_type=(
                jax.ShapeDtypeStruct((rows_out, 128), jnp.int32),
                jax.ShapeDtypeStruct((rows_out,), jnp.float32),
            ),
            scratch_types=(
                pltpu.VMEM((slots, streams, lanes, 128), jnp.int32),
                pltpu.VMEM((slots, streams, lanes), jnp.float32),
                pltpu.SemaphoreType.DMA((slots, streams)),
                pltpu.SemaphoreType.DMA((slots, streams)),
            ),
            compiler_params=pltpu.CompilerParams(
                use_tc_tiling_on_sc=False,
                needs_layout_passes=True,
                disable_bounds_checks=True,
            ),
            mesh=mesh,
            name="csa2_banked_word_scale_gather",
        )(
            words,
            # pyrefly: ignore[bad-argument-count]
            scales,
            zero_words,
            zero_scales,
            indices,
        ),
    )
    return out[:count].reshape(*records.shape, 128), scale_out[:count].reshape(
        records.shape
    )


# TensorCore tile-RMW publish constants (TPU7x: (8, 128) 2D word tile,
# 1024-element 1D scale tile; main KV pools are multiples of 128 records).
TC_PUBLISH_WORD_TILE = 8
TC_PUBLISH_SCALE_TILE = 1024
TC_PUBLISH_MIN_BANK_ALIGN = 128
TC_PUBLISH_DEFAULT_MAX_ROWS = 64


@functools.cache
def _log_publish_tc_dma(
    rows: int, bank_rows: tuple[int, ...], used: bool, why: str
) -> None:
    import logging

    logging.getLogger(__name__).info(
        "[csa2] TC DMA publish: rows=%d bank_rows=%s used=%s why=%s",
        rows,
        bank_rows,
        used,
        why,
    )


def _publish_bank_tc_dma(
    words: jax.Array,
    scales: jax.Array,
    records: jax.Array,
    encoded_words: jax.Array,
    encoded_scales: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Publish ``records`` [N] into one donated ``(words [R,128], scales [R])`` bank
    via a single TensorCore tile-RMW Pallas DMA kernel.

    Deduplicates touched 8-row word tiles and 1024-element scale tiles (plus
    the optional 128-aligned tail tile when ``R % 1024 != 0``), issues all HBM
    reads concurrently, merges in VMEM, and writes all modified tiles back in
    one burst while aliasing both pool operands in place.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.pallas_hbm_pin import with_hbm_pins

    num_records = words.shape[0]
    count = records.shape[0]
    word_tile = TC_PUBLISH_WORD_TILE
    scale_tile = TC_PUBLISH_SCALE_TILE
    full_end = (num_records // scale_tile) * scale_tile
    tail = num_records - full_end
    has_full = full_end > 0
    has_tail = tail > 0

    def kernel(
        rec_ref,
        es_ref,
        ew_ref,
        _w_in,
        _s_in,
        w_out,
        s_out,
        w_buf,
        wsem,
        *scale_refs,
    ):
        idx = 0
        if has_full:
            s_buf, ssem = scale_refs[idx], scale_refs[idx + 1]
            idx += 2
        if has_tail:
            s_tail_buf, s_tail_sem = scale_refs[idx], scale_refs[idx + 1]

        recs = [rec_ref[t] for t in range(count)]
        valid = [(r >= 0) & (r < num_records) for r in recs]

        # Word tile deduplication (8-row tiles along [R, 128]).
        wkey = [
            jnp.where(v, r // word_tile, -1 - t)
            for t, (r, v) in enumerate(zip(recs, valid))
        ]
        wlead = []
        for t in range(count):
            lead = jnp.int32(t)
            for u in range(t - 1, -1, -1):
                lead = jnp.where(valid[u] & (wkey[u] == wkey[t]), jnp.int32(u), lead)
            wlead.append(lead)
        is_wlead = [valid[t] & (wlead[t] == t) for t in range(count)]

        if has_full:
            svalid_full = [v & (r < full_end) for r, v in zip(recs, valid)]
            skey = [
                jnp.where(v, r // scale_tile, -1 - t)
                for t, (r, v) in enumerate(zip(recs, svalid_full))
            ]
            slead = []
            for t in range(count):
                lead = jnp.int32(t)
                for u in range(t - 1, -1, -1):
                    lead = jnp.where(
                        svalid_full[u] & (skey[u] == skey[t]), jnp.int32(u), lead
                    )
                slead.append(lead)
            is_slead = [svalid_full[t] & (slead[t] == t) for t in range(count)]

        if has_tail:
            svalid_tail = [v & (r >= full_end) for r, v in zip(recs, valid)]
            any_tail = jnp.bool_(False)
            for vt in svalid_tail:
                any_tail = any_tail | vt

        def wcopy(t, read):
            start = pl.multiple_of(recs[t] - recs[t] % word_tile, word_tile)
            hbm = w_out.at[pl.ds(start, word_tile), :]
            if read:
                return pltpu.make_async_copy(hbm, w_buf.at[t], wsem.at[t])
            return pltpu.make_async_copy(w_buf.at[t], hbm, wsem.at[t])

        def scopy(t, read):
            start = pl.multiple_of(recs[t] - recs[t] % scale_tile, scale_tile)
            hbm = s_out.at[pl.ds(start, scale_tile)]
            vmem = s_buf.at[pl.ds(t * scale_tile, scale_tile)]
            if read:
                return pltpu.make_async_copy(hbm, vmem, ssem.at[t])
            return pltpu.make_async_copy(vmem, hbm, ssem.at[t])

        # Issue all HBM -> VMEM reads concurrently.
        for t in range(count):

            @pl.when(is_wlead[t])
            def _():
                wcopy(t, True).start()

            if has_full:

                @pl.when(is_slead[t])
                def _():
                    scopy(t, True).start()

        if has_tail:

            @pl.when(any_tail)
            def _():
                pltpu.make_async_copy(
                    s_out.at[pl.ds(full_end, tail)], s_tail_buf, s_tail_sem.at[0]
                ).start()

        # Wait for all reads before VMEM merge.
        for t in range(count):

            @pl.when(is_wlead[t])
            def _():
                wcopy(t, True).wait()

            if has_full:

                @pl.when(is_slead[t])
                def _():
                    scopy(t, True).wait()

        if has_tail:

            @pl.when(any_tail)
            def _():
                pltpu.make_async_copy(
                    s_out.at[pl.ds(full_end, tail)], s_tail_buf, s_tail_sem.at[0]
                ).wait()

        # Merge new words into their leader 8-row tiles.
        wsub = jax.lax.broadcasted_iota(jnp.int32, (word_tile, 128), 0)
        for t in range(count):

            @pl.when(valid[t])
            def _():
                mask = wsub == (recs[t] % word_tile)
                row = jnp.broadcast_to(ew_ref[pl.ds(t, 1), :], (word_tile, 128))
                w_buf[wlead[t]] = jnp.where(mask, row, w_buf[wlead[t]])

        # Merge new scales into their leader 1024-element tiles.
        if has_full:
            ssub = jax.lax.broadcasted_iota(jnp.int32, (scale_tile,), 0)
            for t in range(count):

                @pl.when(svalid_full[t])
                def _():
                    mask = ssub == (recs[t] % scale_tile)
                    val = jnp.full((scale_tile,), es_ref[t], jnp.float32)
                    slot_off = pl.multiple_of(slead[t] * scale_tile, scale_tile)
                    tile_ref = s_buf.at[pl.ds(slot_off, scale_tile)]
                    tile_ref[...] = jnp.where(mask, val, tile_ref[...])

        if has_tail:
            tsub = jax.lax.broadcasted_iota(jnp.int32, (tail,), 0)
            for t in range(count):

                @pl.when(svalid_tail[t])
                def _():
                    mask = tsub == (recs[t] - full_end)
                    val = jnp.full((tail,), es_ref[t], jnp.float32)
                    s_tail_buf[...] = jnp.where(mask, val, s_tail_buf[...])

        # Issue all VMEM -> HBM writes concurrently.
        for t in range(count):

            @pl.when(is_wlead[t])
            def _():
                wcopy(t, False).start()

            if has_full:

                @pl.when(is_slead[t])
                def _():
                    scopy(t, False).start()

        if has_tail:

            @pl.when(any_tail)
            def _():
                pltpu.make_async_copy(
                    s_tail_buf, s_out.at[pl.ds(full_end, tail)], s_tail_sem.at[0]
                ).start()

        # Wait for all writes to complete.
        for t in range(count):

            @pl.when(is_wlead[t])
            def _():
                wcopy(t, False).wait()

            if has_full:

                @pl.when(is_slead[t])
                def _():
                    scopy(t, False).wait()

        if has_tail:

            @pl.when(any_tail)
            def _():
                pltpu.make_async_copy(
                    s_tail_buf, s_out.at[pl.ds(full_end, tail)], s_tail_sem.at[0]
                ).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    pinned = jax.ShapeDtypeStruct if interpret else pltpu.HBM
    scratch = [
        pltpu.VMEM((count, word_tile, 128), jnp.int32),
        pltpu.SemaphoreType.DMA((count,)),
    ]
    if has_full:
        scratch.extend(
            [
                pltpu.VMEM((count * scale_tile,), jnp.float32),
                pltpu.SemaphoreType.DMA((count,)),
            ]
        )
    if has_tail:
        scratch.extend(
            [
                pltpu.VMEM((tail,), jnp.float32),
                pltpu.SemaphoreType.DMA((1,)),
            ]
        )
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), hbm, hbm],
            out_specs=[hbm, hbm],
            scratch_shapes=scratch,
        ),
        out_shape=[
            pinned(words.shape, words.dtype),
            pinned(scales.shape, scales.dtype),
        ],
        input_output_aliases={3: 0, 4: 1},
        compiler_params=pltpu.CompilerParams(disable_bounds_checks=True),
        name=f"csa2_publish_words_scales_tc_dma_n{count}",
        **(
            {"interpret": pltpu.InterpretParams(detect_races=True)}
            if interpret
            else {}
        ),
    )
    if not interpret:
        call = with_hbm_pins(call, (3, 4))
    return call(
        records,
        encoded_scales.reshape(-1),
        encoded_words,
        words,
        scales,
    )


def _publish_csa2_kv_tc_dma(
    banks: tuple[jax.Array, ...],
    scale_banks: tuple[jax.Array, ...],
    records: jax.Array,
    encoded_words: jax.Array,
    encoded_scales: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]]:
    if len(banks) == 1:
        w, s = _publish_bank_tc_dma(
            banks[0],
            scale_banks[0],
            records,
            encoded_words,
            encoded_scales,
            interpret=interpret,
        )
        return (w,), (s,)
    out_words, out_scales = [], []
    base = 0
    for bank, scale_bank in zip(banks, scale_banks, strict=True):
        size = bank.shape[0]
        local = jnp.where((records >= base) & (records < base + size), records - base, -1)
        w, s = _publish_bank_tc_dma(
            bank,
            scale_bank,
            local,
            encoded_words,
            encoded_scales,
            interpret=interpret,
        )
        out_words.append(w)
        out_scales.append(s)
        base += size
    return tuple(out_words), tuple(out_scales)


@functools.partial(
    jax.jit,
    donate_argnums=(0, 1),
    static_argnames=("tc_dma", "tc_dma_max_rows", "interpret"),
)
def publish_csa2_kv(
    words: jax.Array | tuple[jax.Array, jax.Array],
    scales: jax.Array | tuple[jax.Array, jax.Array],
    records: jax.Array,
    encoded_words: jax.Array,
    encoded_scales: jax.Array,
    *,
    tc_dma: bool = False,
    tc_dma_max_rows: int = TC_PUBLISH_DEFAULT_MAX_ROWS,
    interpret: bool = False,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array], jax.Array | tuple[jax.Array, jax.Array]
]:
    """Publish ``encode_csa2_kv``-format words plus scalar scales per record.

    The fused compressor encodes each new record once, in its kernel. A pair
    of banks has concatenated record addressing. Negative records skip both
    stores. Valid record IDs must be unique and in range. Arrays retain their
    shared owner's physical row geometry; no full-cache concatenation or
    intermediate expanded KV is produced.

    ``tc_dma`` (SGLANG_TPU_DSV41_CSA2_PUBLISH_TC_DMA): for decode/verify
    batches up to ``tc_dma_max_rows`` rows on 128-aligned banks, replaces the
    SparseCore scatter with a TensorCore tile-RMW DMA kernel (bitwise
    identical, zero SparseCore contention); larger prefill/extend batches stay
    on the SparseCore path.
    """
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas import tpu_sc as plsc

    banked = isinstance(words, tuple)
    banks = words if banked else (words,)
    scale_banks = scales if isinstance(scales, tuple) else (scales,)
    if len(banks) not in (1, 2) or len(banks) != len(scale_banks):
        raise ValueError("Publication requires matching one or two banks")
    for bank, scale_bank in zip(banks, scale_banks, strict=True):
        if bank.ndim != 2 or bank.shape[1] != 128 or bank.dtype != jnp.int32:
            raise ValueError("Publication words must be INT32 [records,128]")
        if scale_bank.shape != bank.shape[:1] or scale_bank.dtype != jnp.float32:
            raise ValueError("Publication scales must be FP32 [records]")
    if (
        records.ndim != 1
        or records.dtype != jnp.int32
        or encoded_words.ndim != 2
        or encoded_words.shape != (records.shape[0], 128)
        or encoded_words.dtype != jnp.int32
        or encoded_scales.shape not in ((records.shape[0],), (records.shape[0], 1))
        or encoded_scales.dtype != jnp.float32
    ):
        raise ValueError("Encoded publication has incompatible shapes")
    if not records.size:
        return words, scales
    if tc_dma:
        bank_rows = tuple(int(b.shape[0]) for b in banks)
        if records.shape[0] > tc_dma_max_rows:
            _log_publish_tc_dma(
                int(records.shape[0]), bank_rows, False, "rows_above_cap"
            )
        elif any(r % TC_PUBLISH_MIN_BANK_ALIGN != 0 for r in bank_rows):
            _log_publish_tc_dma(
                int(records.shape[0]), bank_rows, False, "bank_alignment"
            )
        else:
            _log_publish_tc_dma(int(records.shape[0]), bank_rows, True, "on")
            out_words, out_scales = _publish_csa2_kv_tc_dma(
                banks,
                scale_banks,
                records,
                encoded_words,
                encoded_scales,
                interpret=interpret,
            )
            return (out_words, out_scales) if banked else (out_words[0], out_scales[0])
    info = pltpu.get_tpu_info().sparse_core
    assert info is not None
    lanes, cores = info.num_lanes, info.num_cores * info.num_subcores
    padding = -records.size % (lanes * cores)
    ids = jnp.pad(records, (0, padding), constant_values=-1)
    values = jnp.pad(encoded_words, ((0, padding), (0, 0)))
    value_scales = jnp.pad(encoded_scales.reshape(-1), (0, padding))
    mesh = plsc.VectorSubcoreMesh(
        num_cores=info.num_cores,
        num_subcores=info.num_subcores,
        core_axis_name="core",
        subcore_axis_name="subcore",
    )
    word_refs = tuple(jax.new_ref(b) for b in banks)
    scale_refs = tuple(jax.new_ref(b) for b in scale_banks)

    def kernel(ids_ref, values_ref, scales_ref, out_words, out_scales, sem):
        core = jax.lax.axis_index((mesh.core_axis_name, mesh.subcore_axis_name))

        def store(selected, word, scale):
            copies = []
            base = 0
            for bank in range(len(banks)):
                valid = (selected[...] >= base) & (
                    selected[...] < base + banks[bank].shape[0]
                )
                indices = plsc.Indices(
                    jnp.where(valid, selected[...] - base, -1), ignored_value=-1
                )
                for kind, (src, dst) in enumerate(
                    ((word, out_words[bank]), (scale, out_scales[bank]))
                ):
                    copy = pltpu.make_async_copy(
                        src, dst.at[indices], sem.at[bank, kind]
                    )
                    copy.start()
                    copies.append(copy)
                base += banks[bank].shape[0]
            for copy in copies:
                copy.wait()

        pltpu.emit_pipeline(
            store,
            grid=(ids.size // (lanes * cores),),
            in_specs=(
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
                pl.BlockSpec((lanes, 128), lambda b: (b * cores + core, 0)),
                pl.BlockSpec((lanes,), lambda b: (b * cores + core,)),
            ),
        )(ids_ref, values_ref, scales_ref)

    pl.kernel(
        kernel,
        mesh=mesh,
        scratch_types=(pltpu.SemaphoreType.DMA((len(banks), 2)),),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=False,
            needs_layout_passes=True,
            disable_bounds_checks=True,
        ),
        name="csa2_publish_words_scales",
    )(
        ids,
        values,
        value_scales,
        word_refs,
        scale_refs,
    )
    out_words, out_scales = (
        tuple(r[...] for r in word_refs),
        tuple(r[...] for r in scale_refs),
    )
    return (out_words, out_scales) if banked else (out_words[0], out_scales[0])


def _requests(starts: jax.Array, tokens: int, *, onehot: bool) -> jax.Array:
    """Request of each of ``tokens`` rows under contiguous ``starts`` [R + 1],
    padded with the last request past ``starts[-1]`` as ``jnp.repeat`` pads.

    ``onehot`` compares every row against all request ends in one vector op;
    the repeat lowers to a gather from a short table, which XLA:TPU expands
    into a select chain over scalar operands.
    """
    requests = starts.shape[0] - 1
    if not onehot:
        return jnp.repeat(
            jnp.arange(requests, dtype=jnp.int32),
            starts[1:] - starts[:-1],
            total_repeat_length=tokens,
        )
    ends = starts[1:] - starts[0]
    rows = jnp.arange(tokens, dtype=ends.dtype)
    count = jnp.sum(ends[None, :] <= rows[:, None], axis=1, dtype=jnp.int32)
    return jnp.minimum(count, requests - 1)


def _int32_bytes(x: jax.Array) -> jax.Array:
    """``[..., 4]`` bytes (0..255, little end first) of int32 ``x``."""
    u = jax.lax.bitcast_convert_type(x.astype(jnp.int32), jnp.uint32)
    return jnp.stack([(u >> (8 * k)) & 0xFF for k in range(4)], axis=-1)


def _int32_from_bytes(b: jax.Array) -> jax.Array:
    u = sum(b[..., k].astype(jnp.uint32) << (8 * k) for k in range(4))
    return jax.lax.bitcast_convert_type(u, jnp.int32)


_LOGGED: set = set()


def _log_site(site: str, used: bool, rows: int, width: int) -> None:
    """One engagement line per (site, used, rows, width), at trace time."""
    key = (site, bool(used), int(rows), int(width))
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    import logging

    logging.getLogger(__name__).info(
        "[dsv41] site=%s used=%s rows=%d width=%d", site, bool(used), rows, width
    )


def _onehot_current_blocks(
    blocks: jax.Array,  # [R, C]: block_table[r, min(first_page[r] + c, W - 1)]
    first_page: jax.Array,  # [R]
    req: jax.Array,  # [T]
    positions: jax.Array,  # [T]
    page_size: int,
) -> jax.Array:
    """``block_table[req, min(positions // page_size, W - 1)]`` from ``blocks``
    without a per-token gather (XLA:TPU runs that gather latency-bound).

    Under csa2's contract a request's tokens are contiguous with contiguous
    positions, so token t's page is ``first_page[req] + j`` with ``0 <= j < C``
    and ``blocks[req, j]`` is its block (``min`` included). The request row is
    a one-hot [T, R] bf16 matmul over the rows' bytes (each output has a single
    nonzero 0..255 term, exact in the f32 accumulator), the column a one-hot
    select. Tokens past ``starts[-1]`` get 0 (their records are -1 anyway)."""
    requests, columns = blocks.shape
    tokens = positions.shape[0]
    onehot = req[:, None] == jnp.arange(requests, dtype=req.dtype)[None, :]
    table = jnp.concatenate(
        (
            _int32_bytes(blocks).reshape(requests, columns * 4),
            _int32_bytes(first_page),
        ),
        axis=1,
    )
    rows = jnp.dot(
        onehot.astype(jnp.bfloat16),
        table.astype(jnp.bfloat16),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    column = positions // page_size - _int32_from_bytes(rows[:, columns * 4 :])
    hit = column[:, None] == jnp.arange(columns, dtype=jnp.int32)[None, :]
    picked = jnp.sum(
        jnp.where(
            hit[:, :, None], rows[:, : columns * 4].reshape(tokens, columns, 4), 0
        ),
        axis=1,
    )
    return _int32_from_bytes(picked)


def _window_lanes(columns: int) -> int:
    """Lanes of one 128-aligned DMA covering ``columns`` words at any offset."""
    return -(-(columns + 127) // 128) * 128


def _window_blocks_dma(
    block_table: jax.Array, first_page: jax.Array, columns: int
) -> jax.Array:
    """``block_table[r, min(first_page[r] + c, W - 1)]`` for ``c < columns``.

    XLA:TPU runs that [R, columns] gather element by element from HBM when the
    table stays there (served: [64, 16384]). Here every row is one DMA of
    ``L = _window_lanes(columns)`` words from the 128-aligned column
    ``start = min(first_page // 128 * 128, W - L)`` (Mosaic DMAs whole lane
    tiles), rotated left by ``first_page - start`` in VMEM. A window past the
    table end has ``start = W - L``, so its clamped columns read the row's last
    word, lane ``L - 1``. Needs ``W % 128 == 0`` and ``W >= L``."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    requests, width = block_table.shape
    lanes = _window_lanes(columns)

    def kernel(first_ref, table_ref, out_ref, rows_ref, sem):
        starts = [
            pl.multiple_of(jnp.minimum(first_ref[r] // 128 * 128, width - lanes), 128)
            for r in range(requests)
        ]
        copies = [
            pltpu.make_async_copy(
                table_ref.at[pl.ds(r, 1), pl.ds(starts[r], lanes)],
                rows_ref.at[pl.ds(r, 1)],
                sem.at[0],
            )
            for r in range(requests)
        ]
        for copy in copies:
            copy.start()
        for copy in copies:
            copy.wait()
        lane = jax.lax.broadcasted_iota(jnp.int32, (1, lanes), 1)
        for r in range(requests):
            row = rows_ref[pl.ds(r, 1), :]
            shift = (lanes - (first_ref[r] - starts[r])) % lanes
            rotated = pltpu.roll(row, shift, 1)
            clamped = lane + first_ref[r] > width - 1
            out_ref[pl.ds(r, 1), :] = jnp.where(
                clamped, jnp.broadcast_to(row[:, lanes - 1 :], row.shape), rotated
            )

    rows = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((requests, lanes), block_table.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((requests, lanes), lambda i, f: (0, 0)),
            scratch_shapes=[
                pltpu.VMEM((requests, lanes), block_table.dtype),
                pltpu.SemaphoreType.DMA((1,)),
            ],
        ),
        name="csa2_swa_window_blocks",
    )(first_page, block_table)
    return rows[:, :columns]


@functools.partial(
    jax.jit,
    static_argnames=(
        "page_size",
        "page_stride",
        "row_offset",
        "non_causal",
        "onehot_requests",
        "onehot_current",
        "dma_blocks",
    ),
)
def prepare_swa_metadata(
    block_table: jax.Array,
    starts: jax.Array,
    positions: jax.Array,
    minimum_visible: jax.Array,
    *,
    page_size: int,
    page_stride: int,
    row_offset: int,
    non_causal: bool = False,
    onehot_requests: bool = False,
    onehot_current: bool = False,
    dma_blocks: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return request page metadata, explicit bounds, and physical write records.

    Block table entries are allocator block IDs. Stride/offset are in BF16
    512-feature record units and must preserve whole BF16 pages. Starts and
    positions obey csa2's contiguous-request contract; noncausal requests have
    at most 64 queries. Minimum visibility carries replay/window-start state.
    Bounds are passed to csa2 ONLY for noncausal calls; causal visibility stays
    query-dependent. Padding records are -1. Empty requests have empty bounds.
    ``onehot_current`` (SGLANG_TPU_DSV41_CSA2_ONEHOT_SWA_RECORDS) takes each
    record's block from the request's window ``blocks`` without the per-token
    block-table gather (bitwise; ``_onehot_current_blocks``).
    ``dma_blocks`` (SGLANG_TPU_DSV41_CSA2_DMA_SWA_BLOCKS) reads each request's
    window of block-table columns with one DMA per request instead of the
    [R, columns] gather (bitwise; ``_window_blocks_dma``; a table width that
    is not whole lane tiles or narrower than the DMA keeps the gather).
    """
    tokens = positions.shape[0]
    requests = block_table.shape[0]
    if (
        block_table.ndim != 2
        or block_table.shape[1] < 1
        or starts.shape != (requests + 1,)
        or minimum_visible.shape != (requests,)
        or not tokens
        or page_size not in (8, 16, 32, 64)
        and (page_size < 128 or page_size % 128)
        or page_stride % page_size
        or row_offset % page_size
    ):
        raise ValueError("CSA2 requires nonempty, whole-page aligned SWA metadata")
    first = positions[jnp.minimum(starts[:-1], tokens - 1)]
    count = starts[1:] - starts[:-1]
    left = jnp.maximum(first - (128 if non_causal else 127), 0)
    right = first + count
    left = jnp.where(count > 0, left, 0)
    right = jnp.where(count > 0, right, 0)
    first_page = left // page_size
    # An unaligned first page can add one page to ceil((queries+history)/S).
    columns = (tokens + 128 + page_size - 1) // page_size + 1
    logical_pages = first_page[:, None] + jnp.arange(columns, dtype=jnp.int32)
    width = block_table.shape[1]
    use_dma = dma_blocks and width % 128 == 0 and width >= _window_lanes(columns)
    if dma_blocks:
        _log_site("csa2_dma_swa_blocks", use_dma, tokens, width)
    if onehot_current:
        _log_site("csa2_onehot_swa_records", True, tokens, width)
    if use_dma:
        blocks = _window_blocks_dma(block_table, first_page, columns)
    else:
        blocks = jnp.take_along_axis(
            block_table, jnp.minimum(logical_pages, block_table.shape[1] - 1), axis=1
        )
    physical = blocks * (page_stride // page_size) + row_offset // page_size
    visible = (
        (count[:, None] > 0)
        & (logical_pages < block_table.shape[1])
        & (logical_pages * page_size < right[:, None])
    )
    metadata = jnp.concatenate(
        (
            (first_page * page_size)[:, None],
            minimum_visible[:, None],
            jnp.where(visible, physical, 0),
        ),
        axis=1,
    ).astype(jnp.int32)
    req = _requests(starts, tokens, onehot=onehot_requests)
    if onehot_current:
        current_blocks = _onehot_current_blocks(
            blocks, first_page, req, positions, page_size
        )
    else:
        current_blocks = block_table[
            req, jnp.minimum(positions // page_size, block_table.shape[1] - 1)
        ]
    records = row_offset + current_blocks * page_stride + positions % page_size
    records = jnp.where(jnp.arange(tokens) < starts[-1], records, -1)
    return metadata, jnp.stack((left, right), axis=1), records.astype(jnp.int32)


def _main_records_wide() -> bool:
    """SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_WIDE.get())


def _gather_page_ids_bounded(tokens: int | None = None) -> bool:
    """SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED, read at trace time; with
    SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS set, only for calls of at
    least that many ``tokens``."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED.get():
        return False
    min_rows = tpu_envs.SGLANG_TPU_DSV41_GATHER_PAGE_IDS_BOUNDED_MIN_ROWS.get()
    return min_rows is None or tokens is None or tokens >= min_rows


@functools.partial(jax.jit, static_argnames=("page_size", "onehot_requests"))
def prepare_main_records(
    selected: jax.Array,
    physical_pages: jax.Array,
    starts: jax.Array,
    *,
    page_size: int,
    onehot_requests: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Resolve already-compacted logical selections; preserve stage gather reuse.

    Page IDs address contiguous records in concatenated physical banks. Caller
    guarantees all nonnegative selections are in range and form a valid prefix.
    Returns fixed [T,512] physical IDs and authoritative [T] valid-prefix counts.
    This operation belongs to the first gather for a source/index group only.
    """
    if selected.ndim != 2 or selected.shape[1] > 512 or page_size < 1:
        raise ValueError("CSA2 main selection width must be at most 512")
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

    if _main_records_wide() and selected.shape[0] <= prep.MAIN_RECORD_WIDE_MAX_TOKENS:
        admits, why = prep.main_records_wide_admits(
            selected.shape[0], physical_pages.shape, selected.shape[1]
        )
        used = prep.admit("main_records_wide", None if admits else why)
        prep.note_main_records_wide(selected.shape[0], physical_pages.shape, used)
        if used:
            inputs = (selected, physical_pages, starts)
            return prep.main_records_wide_call(inputs, page_size=page_size)(*inputs)
    elif prep.admit(
        "main_records",
        prep.first_problem(
            (selected.shape[1] == 512, f"selection width {selected.shape[1]}"),
            (
                physical_pages.ndim == 2
                and physical_pages.shape[1] <= prep.MAIN_RECORD_MAX_COLUMNS,
                f"page table {list(physical_pages.shape)} exceeds "
                f"{prep.MAIN_RECORD_MAX_COLUMNS} columns",
            ),
        ),
        tokens=(selected.shape[0], physical_pages.shape[0]),
        buckets=prep.main_record_batches(),
    ):
        inputs = (selected, physical_pages, starts)
        return prep.main_records_call(inputs, page_size=page_size)(*inputs)
    tokens, width = selected.shape
    req = _requests(starts, tokens, onehot=onehot_requests)
    valid = (selected >= 0) & (jnp.arange(tokens)[:, None] < starts[-1])
    logical = jnp.maximum(selected, 0)
    if jax.default_backend() == "tpu":
        from sglang_tpu.dsv4.core_attention import sparse_mla

        # Preserve the epic optimized page lookup. Ordinary JAX indexing is
        # especially expensive for single-request, long-context prefill.
        padded = jnp.pad(logical, ((0, 0), (0, 512 - width)))
        pages = sparse_mla.gather_page_ids(
            physical_pages.reshape(-1),
            padded // page_size,
            req,
            physical_pages.shape[0],
            bounded=_gather_page_ids_bounded(tokens),
        )[:, :width]
    else:
        pages = physical_pages[req[:, None], logical // page_size]
    records = jnp.where(valid, pages * page_size + logical % page_size, -1)
    records = jnp.pad(records, ((0, 0), (0, 512 - width)), constant_values=-1)
    return records.astype(jnp.int32), jnp.sum(valid, axis=1, dtype=jnp.int32)
