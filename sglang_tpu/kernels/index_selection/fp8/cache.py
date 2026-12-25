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


def pack_index_key_words(quantized: jax.Array, scales: jax.Array) -> jax.Array:
    bits = jax.lax.bitcast_convert_type(quantized, jnp.uint8).astype(jnp.uint32)
    bits = bits.reshape(
        quantized.shape[0], quantized.shape[1] // WORD_BYTES, WORD_BYTES
    )
    words = (
        bits[:, :, 0]
        | (bits[:, :, 1] << 8)
        | (bits[:, :, 2] << 16)
        | (bits[:, :, 3] << 24)
    )
    return jnp.concatenate(
        (
            words.astype(jnp.int32),
            jax.lax.bitcast_convert_type(scales, jnp.int32).reshape(-1, 1),
        ),
        axis=1,
    )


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
    return write_packed_pages(
        cache,
        records // page_size,
        records % page_size,
        pack_index_key_words(quantized, scales),
        page_stride=page_stride,
    )


def _extract_runs(
    pages: jax.Array,
    columns: jax.Array,
    num_pages: int,
    steps: int,
    batch: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compact sorted per-token writes into page IDs, page-to-run ranges, and run starts.

    Args:
        pages: Int32 array ``[count]`` sorted by ``(page, column)``; invalid pages
            are clamped to ``num_pages`` at the tail.
        columns: Int32 array ``[count]`` of in-page column offsets paired with ``pages``.
        num_pages: Total physical pages in the cache (also used as sentinel page ID).
        steps: Number of kernel grid steps (batches).
        batch: Maximum unique pages processed per kernel grid step.

    Returns:
        ``(page_ids, page_runs, run_starts)`` padded with ``num_pages`` / ``used``
        sentinels to length ``steps * batch + 1``.
    """
    count = pages.shape[0]
    out_len = steps * batch + 1
    if not count:
        return (
            jnp.full((out_len,), num_pages, dtype=jnp.int32),
            jnp.zeros((out_len,), dtype=jnp.int32),
            jnp.zeros((out_len,), dtype=jnp.int32),
        )
    pages = pages.astype(jnp.int32)
    columns = columns.astype(jnp.int32)
    valid = (pages >= 0) & (pages < num_pages)
    page_first = valid & (pages != jnp.pad(pages[:-1], (1, 0), constant_values=-1))
    run_first = page_first | (
        valid & (columns != jnp.pad(columns[:-1], (1, 0), constant_values=-2) + 1)
    )
    run_ends = jnp.cumsum(run_first, dtype=jnp.int32)
    page_ends = jnp.cumsum(page_first, dtype=jnp.int32)
    used = valid.sum(dtype=jnp.int32)

    def compact(first, ends, values, end):
        dst = jnp.where(first, ends - 1, out_len)
        return (
            jnp.full((out_len,), end, dtype=jnp.int32).at[dst].set(values, mode="drop")
        )

    run_starts = compact(run_first, run_ends, jnp.arange(count, dtype=jnp.int32), used)
    page_ids = compact(page_first, page_ends, pages, num_pages)
    page_runs = compact(page_first, page_ends, run_ends - 1, run_ends[-1])
    return page_ids, page_runs, run_starts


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
    steps = pl.cdiv(count, batch)
    pages = pages.astype(jnp.int32)
    valid = (pages >= 0) & (pages < num_pages)
    pages, columns, order = jax.lax.sort(
        (
            jnp.where(valid, pages, num_pages),
            columns.astype(jnp.int32),
            jnp.arange(count, dtype=jnp.int32),
        ),
        num_keys=2,
    )
    values = values[order]
    page_ids, page_runs, run_starts = _extract_runs(
        pages, columns, num_pages, steps, batch
    )
    values = jnp.pad(values.T, ((0, 0), (0, -count % TOKENS_PER_ROW)))

    return _write_sorted_packed_pages(
        cache,
        page_ids,
        page_runs,
        run_starts,
        columns,
        values,
        count=count,
        page_stride=page_stride,
        interpret=interpret,
    )


def _write_sorted_packed_pages(
    cache,
    page_ids,
    page_runs,
    run_starts,
    columns,
    values,
    *,
    count,
    page_stride=None,
    interpret=False,
):
    num_pages, fields, page_size, rows, row_stride = cache_layout(
        cache.shape,
        cache.dtype,
        page_stride=page_stride,
        head_dim=(values.shape[0] - 1) * WORD_BYTES,
    )
    parts = page_size // TOKENS_PER_ROW
    batch = min(count, PACKED_FP8_WRITE_BATCH)
    value_lanes = values.shape[1]
    stride = None if parts == 1 else parts

    def kernel(
        page_id_ref,
        page_run_ref,
        run_ref,
        column_ref,
        value_ref,
        _,
        output,
        staged,
        sem,
    ):
        raw = output if output.dtype == jnp.int32 else output.bitcast(jnp.int32)
        words = raw.reshape(num_pages * row_stride, TOKENS_PER_ROW)
        pid = pl.program_id(0)
        lanes = jnp.arange(TOKENS_PER_ROW)

        def each_page(action):
            def body(slot):
                action(slot, pid * batch + slot)
                return slot + 1

            # Sorting puts invalid records last; decode writes only compressed
            # token boundaries, so most input rows need no page work.
            jax.lax.while_loop(
                lambda slot: (
                    (slot < batch) & (page_id_ref[pid * batch + slot] < num_pages)
                ),
                body,
                jnp.int32(0),
            )

        def copies(*, write, wait):
            def body(slot, page):
                hbm = words.at[pl.ds(page_id_ref[page] * row_stride, rows), :]
                vmem = staged.at[slot]
                src, dst = (vmem, hbm) if write else (hbm, vmem)
                copy = pltpu.make_async_copy(src, dst, sem)
                if wait:
                    copy.wait()
                else:
                    copy.start()

            each_page(body)

        def load_block(offset):
            in_bounds = (0 <= offset) & (offset < value_lanes)
            safe = jnp.where(in_bounds, offset, 0)
            data = value_ref[
                :, pl.ds(pl.multiple_of(safe, TOKENS_PER_ROW), TOKENS_PER_ROW)
            ]
            return jnp.where(in_bounds, data, 0)

        def window(slot, start, run_len):
            column = column_ref[start]
            # Offset by page_size so source >= 0 before computing modulo/floor.
            source = start - column + page_size
            skew = source % TOKENS_PER_ROW
            origin = source - skew - page_size
            shift = (TOKENS_PER_ROW - skew) % TOKENS_PER_ROW

            def lane_block(index):
                # Splice two adjacent TOKENS_PER_ROW-aligned blocks at skew and
                # roll by shift so contiguous run values align to target page lanes.
                base = origin + index * TOKENS_PER_ROW
                merged = jnp.where(
                    lanes[None, :] >= skew,
                    load_block(base),
                    load_block(base + TOKENS_PER_ROW),
                )
                return pltpu.roll(merged, shift, 1)

            def update_part(index):
                low = index * TOKENS_PER_ROW

                @pl.when((column < low + TOKENS_PER_ROW) & (column + run_len > low))
                def _():
                    row_slice = pl.ds(index, fields, stride)
                    offset = low + lanes - column
                    staged[slot, row_slice, :] = jnp.where(
                        (offset[None, :] >= 0) & (offset[None, :] < run_len),
                        lane_block(index),
                        staged[slot, row_slice, :],
                    )

            for index in range(parts):
                update_part(index)

        def merge(slot, page):
            def run(index, carry):
                start = run_ref[index]
                window(slot, start, run_ref[index + 1] - start)
                return carry

            jax.lax.fori_loop(page_run_ref[page], page_run_ref[page + 1], run, 0)

        copies(write=False, wait=False)
        copies(write=False, wait=True)
        each_page(merge)
        copies(write=True, wait=False)
        copies(write=True, wait=True)

    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(cache.shape, cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(pl.cdiv(count, batch),),
            in_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=(
                pltpu.VMEM((batch, rows, TOKENS_PER_ROW), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ),
        ),
        input_output_aliases={5: 0},
        interpret=pltpu.InterpretParams() if interpret else False,
        name="write_packed_fp8_pages",
    )(page_ids, page_runs, run_starts, columns, values, cache)
