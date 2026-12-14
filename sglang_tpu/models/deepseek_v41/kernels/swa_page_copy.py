# SPDX-License-Identifier: Apache-2.0
"""Whole-page copies inside one SWA pages buffer (request-window page moves)."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


@functools.partial(jax.jit, donate_argnums=(0,))
def copy_swa_pages(pages: jax.Array, src: jax.Array, dst: jax.Array) -> jax.Array:
    """``pages[dst[i]] = pages[src[i]]`` for every ``src[i] >= 0``.

    ``pages`` is ``[P, page, D]``; ``src`` and ``dst`` are INT32 ``[K]`` page ids.
    The copies run concurrently, so the valid sources and destinations must be
    disjoint page sets and the destinations unique. Each copy is one HBM-to-HBM
    DMA of a whole page, which keeps the tiled layout (a page is a whole number
    of tiles). The aliased output leaves every other page untouched.
    """
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("page moves need matching 1-D source and destination ids")
    count = src.shape[0]
    if not count:
        return pages

    def kernel(src_ref, dst_ref, pages_in, pages_out, sem):
        def start(i, carry):
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    pages_in.at[pl.ds(src_ref[i], 1)],
                    pages_out.at[pl.ds(dst_ref[i], 1)],
                    sem,
                ).start()

            return carry

        jax.lax.fori_loop(0, count, start, 0)

        def wait(i, carry):
            # Every copy is one page, so any one-page descriptor waits for one.
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    pages_in.at[pl.ds(0, 1)], pages_out.at[pl.ds(0, 1)], sem
                ).wait()

            return carry

        jax.lax.fori_loop(0, count, wait, 0)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[pltpu.SemaphoreType.DMA],
        ),
        out_shape=jax.ShapeDtypeStruct(pages.shape, pages.dtype),
        input_output_aliases={2: 0},
        name="copy_swa_pages",
    )(src, dst, pages)


# Pages per VMEM staging block of copy_swa_pages_vmem; two blocks are resident
# (2 * 16 bf16 [64, 512] pages = 2 MiB).
VMEM_BLOCK_PAGES = 16


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=("interpret",))
def copy_swa_pages_vmem(
    pages: jax.Array, src: jax.Array, dst: jax.Array, *, interpret=False
) -> jax.Array:
    """``copy_swa_pages`` bounced through VMEM (SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM).

    A TensorCore HBM-to-HBM DMA runs far below HBM bandwidth, while HBM-to-VMEM
    and VMEM-to-HBM DMAs run near it. The valid
    moves are compacted into SMEM, then copied in blocks of VMEM_BLOCK_PAGES pages
    through two VMEM buffers: block b+1 is read while block b is written back.
    Same contract and the same bytes as ``copy_swa_pages`` (a pure copy)."""
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("page moves need matching 1-D source and destination ids")
    count = src.shape[0]
    if not count:
        return pages
    block = VMEM_BLOCK_PAGES
    max_blocks = -(-count // block)

    def kernel(src_ref, dst_ref, pages_in, pages_out, buf, csrc, cdst, rsem, wsem):
        def compact(i, n):
            valid = src_ref[i] >= 0

            @pl.when(valid)
            def _():
                csrc[n] = src_ref[i]
                cdst[n] = dst_ref[i]

            return n + valid.astype(jnp.int32)

        n = jax.lax.fori_loop(0, count, compact, jnp.int32(0))
        blocks = (n + block - 1) // block

        def size(b):
            return jnp.minimum(block, n - b * block)

        def each(b, fn):
            def body(j, carry):
                @pl.when(j < size(b))
                def _():
                    fn(b % 2, b * block + j, (b % 2) * block + j)

                return carry

            jax.lax.fori_loop(0, block, body, 0)

        def read(half, k, slot):
            pltpu.make_async_copy(
                pages_in.at[pl.ds(csrc[k], 1)], buf.at[pl.ds(slot, 1)], rsem.at[half]
            ).start()

        def write(half, k, slot):
            pltpu.make_async_copy(
                buf.at[pl.ds(slot, 1)], pages_out.at[pl.ds(cdst[k], 1)], wsem.at[half]
            ).start()

        def wait_read(half, k, slot):
            # Every copy is one page, so any one-page descriptor waits for one.
            pltpu.make_async_copy(
                pages_in.at[pl.ds(0, 1)], buf.at[pl.ds(0, 1)], rsem.at[half]
            ).wait()

        def wait_write(half, k, slot):
            pltpu.make_async_copy(
                buf.at[pl.ds(0, 1)], pages_out.at[pl.ds(0, 1)], wsem.at[half]
            ).wait()

        @pl.when(blocks > 0)
        def _():
            each(0, read)

        def step(b, carry):
            @pl.when(b < blocks)
            def _():
                each(b, wait_read)
                each(b, write)

                @pl.when(b + 1 < blocks)
                def _():
                    # Block b + 1 reuses block b - 1's buffer.
                    @pl.when(b >= 1)
                    def _():
                        each(b - 1, wait_write)

                    each(b + 1, read)

            return carry

        jax.lax.fori_loop(0, max_blocks, step, 0)

        # The last block's writes, and the one before it (its wait is skipped
        # above because no block follows the last).
        @pl.when(blocks >= 2)
        def _():
            each(blocks - 2, wait_write)

        @pl.when(blocks >= 1)
        def _():
            each(blocks - 1, wait_write)

    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
            scratch_shapes=[
                pltpu.VMEM((2 * block,) + tuple(pages.shape[1:]), pages.dtype),
                pltpu.SMEM((count,), jnp.int32),
                pltpu.SMEM((count,), jnp.int32),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(pages.shape, pages.dtype),
        input_output_aliases={2: 0},
        name="copy_swa_pages_vmem",
        interpret=pltpu.InterpretParams() if interpret else False,
    )(src, dst, pages)


def reference_copy_swa_pages(pages, src, dst):
    """The same moves with plain array ops (tests)."""
    valid = src >= 0
    moved = pages[jax.numpy.where(valid, src, 0)]
    target = jax.numpy.where(valid, dst, pages.shape[0])
    return pages.at[target].set(moved, mode="drop")
