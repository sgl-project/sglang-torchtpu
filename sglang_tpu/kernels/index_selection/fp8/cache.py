# Adapted from vllm-project/vllm-torchtpu (Apache-2.0).
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Write packed FP8 index keys with an in-page FP32 scale per key."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.index_selection.fp8.pages import (
    TOKENS_PER_ROW,
    WORD_BYTES,
    cache_layout,
)
from sglang_tpu.pallas_export import get_tpu_info_or_none

# Stage up to 128 touched pages, stopping at the sorted invalid-record tail.
PACKED_FP8_WRITE_BATCH = 128


def quantize_index_rows(values: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return E4M3 values, FP32 scales and E8M0 scale bytes per vector."""
    # One power-of-two scale covers each post-RoPE vector, independent of layout.
    values = values.astype(jnp.float32)
    amax = jnp.maximum(jnp.abs(values).max(axis=-1), 1e-4)
    exponent = jnp.ceil(jnp.log2(amax / 448.0)).astype(jnp.int32)
    scale_bytes = (exponent + 127).astype(jnp.uint8)
    scales = jax.lax.bitcast_convert_type(
        scale_bytes.astype(jnp.uint32) << 23, jnp.float32
    )
    quantized = (values / scales[..., None]).astype(jnp.float8_e4m3fn)
    return quantized, scales, scale_bytes


def write_index_keys(
    cache: jax.Array,
    records: jax.Array,
    keys: jax.Array,
    *,
    page_stride: int | None = None,
) -> jax.Array:
    """Quantize only new keys and update their slots; valid slots are unique."""
    head_dim = keys.shape[-1] if keys.ndim >= 2 else TOKENS_PER_ROW
    _, fields, page_size, _, _ = cache_layout(
        cache.shape, cache.dtype, page_stride=page_stride, head_dim=head_dim
    )
    keys = keys.reshape(records.size, (fields - 1) * WORD_BYTES)
    quantized, scales, _ = quantize_index_rows(keys)
    bits = jax.lax.bitcast_convert_type(quantized, jnp.uint8).astype(jnp.uint32)
    bits = bits.reshape(records.size, fields - 1, WORD_BYTES)
    words = bits[:, :, 0] | (bits[:, :, 1] << 8)
    words |= (bits[:, :, 2] << 16) | (bits[:, :, 3] << 24)
    values = jnp.concatenate(
        (
            words.astype(jnp.int32),
            jax.lax.bitcast_convert_type(scales, jnp.int32)[:, None],
        ),
        axis=1,
    )
    if get_tpu_info_or_none() is None:
        return _write_packed_pages_cpu(
            cache,
            records // page_size,
            records % page_size,
            values,
            page_stride=page_stride,
        )
    return write_packed_pages(
        cache,
        records // page_size,
        records % page_size,
        values,
        page_stride=page_stride,
    )


def _write_packed_pages_cpu(
    cache: jax.Array,
    pages: jax.Array,
    columns: jax.Array,
    values: jax.Array,
    *,
    page_stride: int | None = None,
) -> jax.Array:
    """Reference scatter for untargeted CPU execution (tests without a TPU target)."""
    if not values.shape[0]:
        return cache
    num_pages, fields, page_size, _, row_stride = cache_layout(
        cache.shape,
        cache.dtype,
        page_stride=page_stride,
        head_dim=(values.shape[1] - 1) * WORD_BYTES,
    )
    valid = (pages >= 0) & (pages < num_pages) & (columns >= 0) & (columns < page_size)
    if cache.dtype == jnp.int32:
        flat = cache.reshape(num_pages * row_stride, TOKENS_PER_ROW)
        parts = page_size // TOKENS_PER_ROW
        word_addrs = (
            pages[:, None] * (row_stride * TOKENS_PER_ROW)
            + jnp.arange(fields, dtype=jnp.int32)[None, :] * page_size
            + columns[:, None]
        )
        del parts
        row_idx = jnp.where(valid[:, None], word_addrs // TOKENS_PER_ROW, flat.shape[0])
        col_idx = word_addrs % TOKENS_PER_ROW
        updated = flat.at[row_idx, col_idx].set(values, mode="drop")
        return updated.reshape(cache.shape)
    val_u32 = values.astype(jnp.uint32)
    val_bytes = jnp.stack(
        [(val_u32 >> (8 * b)) & jnp.uint32(0xFF) for b in range(WORD_BYTES)],
        axis=-1,
    ).astype(jnp.uint8)
    page_idx = jnp.where(valid, pages, num_pages)
    col_idx = jnp.where(valid, columns, 0)
    return cache.at[page_idx, :, :, col_idx].set(val_bytes, mode="drop")


def write_packed_pages(
    cache: jax.Array,
    pages: jax.Array,
    columns: jax.Array,
    values: jax.Array,
    *,
    page_stride: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """Write int32 `values` [N, fields] at unique (page, column) slots; -1 skips."""
    count = values.shape[0]
    if not count:
        return cache
    num_pages, _, _, _, _ = cache_layout(
        cache.shape,
        cache.dtype,
        page_stride=page_stride,
        head_dim=(values.shape[1] - 1) * WORD_BYTES,
    )
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    valid = (pages >= 0) & (pages < num_pages)
    pages, order = jax.lax.sort_key_val(
        jnp.where(valid, pages, num_pages), jnp.arange(count, dtype=jnp.int32)
    )
    columns, values = columns[order], values[order]
    # The final sentinel terminates the last page's merge without an end scan.
    pages = jnp.pad(pages, (0, -count % batch + 1), constant_values=num_pages)
    columns = jnp.pad(columns, (0, -count % batch))
    values = jnp.pad(values.T, ((0, 0), (0, -count % TOKENS_PER_ROW)))

    return _write_sorted_packed_pages(
        cache,
        pages,
        columns,
        values,
        count=count,
        page_stride=page_stride,
        interpret=interpret,
    )


def _write_sorted_packed_pages(
    cache, pages, columns, values, *, count, page_stride=None, interpret=False
):
    num_pages, fields, page_size, rows, row_stride = cache_layout(
        cache.shape,
        cache.dtype,
        page_stride=page_stride,
        head_dim=(values.shape[0] - 1) * WORD_BYTES,
    )
    parts = page_size // TOKENS_PER_ROW
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    value_chunks = values.shape[1] // TOKENS_PER_ROW
    target_shape = (num_pages * row_stride, TOKENS_PER_ROW)

    # Mosaic CPU interpret rejects BitcastTransform/ReshapeTransform on HBM DMAs;
    # materialize the 2-D int32 view around the call only when interpret=True.
    orig_shape, orig_dtype = cache.shape, cache.dtype
    if interpret and (cache.dtype != jnp.int32 or cache.shape != target_shape):
        if cache.dtype == jnp.uint8:
            cache_in = jax.lax.bitcast_convert_type(
                jnp.transpose(cache, (0, 1, 3, 2)), jnp.int32
            ).reshape(target_shape)
        else:
            cache_in = cache.reshape(target_shape)
    else:
        cache_in = cache

    def kernel(page_ref, column_ref, value_ref, _, output, staged, firsts, sem):
        raw = output if output.dtype == jnp.int32 else output.bitcast(jnp.int32)
        words = raw if raw.shape == target_shape else raw.reshape(target_shape)
        offset = pl.program_id(0) * batch

        def first(record):
            page = page_ref[record]
            return (page < num_pages) & (
                (record == 0) | (page != page_ref[jnp.maximum(record - 1, 0)])
            )

        # Index the pages whose first record falls in this batch. Sorting puts
        # invalid records last; decode writes only compressed token boundaries,
        # so most input rows need no page work.
        def find(carry):
            slot, found = carry
            record = offset + slot
            is_first = first(record)

            @pl.when(is_first)
            def _():
                firsts[found] = record

            return slot + 1, found + is_first.astype(jnp.int32)

        _, page_count = jax.lax.while_loop(
            lambda carry: (
                (carry[0] < batch) & (page_ref[offset + carry[0]] < num_pages)
            ),
            find,
            (jnp.int32(0), jnp.int32(0)),
        )

        def copies(*, write, wait):
            @pl.loop(0, page_count)
            def _(page):
                hbm = words.at[pl.ds(page_ref[firsts[page]] * row_stride, rows), :]
                vmem = staged.at[page]
                src, dst = (vmem, hbm) if write else (hbm, vmem)
                copy = pltpu.make_async_copy(src, dst, sem)
                if wait:
                    copy.wait()
                else:
                    copy.start()

        copies(write=False, wait=False)
        copies(write=False, wait=True)

        positions = jnp.arange(rows * TOKENS_PER_ROW).reshape(rows, TOKENS_PER_ROW)

        def merge_record(page, record):
            word = jnp.take_along_axis(
                value_ref[
                    :,
                    pl.ds(
                        record // TOKENS_PER_ROW * TOKENS_PER_ROW,
                        TOKENS_PER_ROW,
                    ),
                ],
                jnp.full((fields, TOKENS_PER_ROW), record % TOKENS_PER_ROW),
                axis=1,
                mode="fill",
            )
            # Row f * parts + h holds field f of part h.
            if parts > 1:
                word = jnp.tile(word, (1, parts)).reshape(rows, TOKENS_PER_ROW)
            staged[page] = jnp.where(
                positions % page_size == column_ref[record],
                word,
                staged[page],
            )

        def merge_run(page, start, size, column):
            """Records [start, start + size) fill columns [column, column + size)."""
            lane = jax.lax.broadcasted_iota(jnp.int32, (fields, TOKENS_PER_ROW), 1)
            chunk = start // TOKENS_PER_ROW
            gathered = []
            for out in range(parts):
                source = start + out * TOKENS_PER_ROW + lane - column
                source = jnp.clip(source, start, start + size - 1)
                word = jnp.zeros((fields, TOKENS_PER_ROW), jnp.int32)
                for step in range(parts + 1):
                    lanes = jnp.minimum(chunk + step, value_chunks - 1) * TOKENS_PER_ROW
                    part = jnp.take_along_axis(
                        value_ref[:, pl.ds(lanes, TOKENS_PER_ROW)],
                        source % TOKENS_PER_ROW,
                        axis=1,
                        mode="fill",
                    )
                    word = jnp.where(
                        source // TOKENS_PER_ROW == chunk + step, part, word
                    )
                gathered.append(word)
            merged = jnp.concatenate(gathered, axis=1).reshape(rows, TOKENS_PER_ROW)
            page_column = positions % page_size
            staged[page] = jnp.where(
                (page_column >= column) & (page_column < column + size),
                merged,
                staged[page],
            )

        @pl.loop(0, page_count)
        def _(page):
            start = firsts[page]
            target_page, column = page_ref[start], column_ref[start]

            def scan(carry):
                record, contiguous = carry
                step = (column_ref[record] - column == record - start).astype(jnp.int32)
                return record + 1, contiguous * step

            # The final sentinel terminates the last page's scan.
            end, contiguous = jax.lax.while_loop(
                lambda carry: page_ref[carry[0]] == target_page,
                scan,
                (start, jnp.int32(1)),
            )

            @pl.when(contiguous == 1)
            def _():
                merge_run(page, start, end - start, column)

            @pl.when(contiguous == 0)
            def _():
                @pl.loop(start, end)
                def _(record):
                    merge_record(page, record)

        copies(write=True, wait=False)
        copies(write=True, wait=True)

    out = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(cache_in.shape, cache_in.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(pl.cdiv(count, batch),),
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.VMEM((batch, rows, TOKENS_PER_ROW), jnp.int32),
                pltpu.SMEM((batch,), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={3: 0},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(pages, columns, values, cache_in)
    if interpret and (orig_dtype != jnp.int32 or orig_shape != target_shape):
        if orig_dtype == jnp.uint8:
            return jnp.transpose(
                jax.lax.bitcast_convert_type(
                    out.reshape(num_pages, fields, page_size), jnp.uint8
                ),
                (0, 1, 3, 2),
            )
        return out.reshape(orig_shape)
    return out
