# SPDX-License-Identifier: Apache-2.0
"""Whole-page copies inside one SWA pages buffer (request-window page moves)."""

import functools

import jax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows of one request-window page; a root page holds a whole number of them.
PAGE_TOKENS = 64


@functools.partial(jax.jit, donate_argnums=(0,))
def copy_swa_pages(pages: jax.Array, src: jax.Array, dst: jax.Array) -> jax.Array:
    """``pages[dst[i]] = pages[src[i]]`` for every ``src[i] >= 0``, in 64-token pages.

    ``pages`` is ``[P, page, D]`` with ``page`` a multiple of 64 (the 64-token
    view ``[P, 64, D]`` or the pool's 256-token root ``[P, 256, D]``); ``src`` and
    ``dst`` are INT32 ``[K]`` ids of 64-token pages (page ``s`` is rows
    ``(s % sub) * 64 ...`` of root page ``s // sub``, ``sub = page // 64``). The
    root is aliased as passed, never reshaped, so a donated root keeps its buffer.
    The copies run concurrently, so the valid sources and destinations must be
    disjoint page sets and the destinations unique. Each copy is one HBM-to-HBM
    DMA of 64 rows, which keeps the tiled layout (64 rows are whole tiles). The
    aliased output leaves every other row untouched.
    """
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("page moves need matching 1-D source and destination ids")
    if pages.ndim != 3 or pages.shape[1] % PAGE_TOKENS:
        raise ValueError(
            f"page moves need [P, page, D] pages with page a multiple of "
            f"{PAGE_TOKENS}, got {pages.shape}"
        )
    count = src.shape[0]
    if not count:
        return pages
    sub = pages.shape[1] // PAGE_TOKENS

    def page_ref(ref, page):
        if sub == 1:
            return ref.at[pl.ds(page, 1)]
        row = pl.multiple_of((page % sub) * PAGE_TOKENS, PAGE_TOKENS)
        return ref.at[page // sub, pl.ds(row, PAGE_TOKENS), :]

    def kernel(src_ref, dst_ref, pages_in, pages_out, sem):
        def start(i, carry):
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    page_ref(pages_in, src_ref[i]),
                    page_ref(pages_out, dst_ref[i]),
                    sem,
                ).start()

            return carry

        jax.lax.fori_loop(0, count, start, 0)

        def wait(i, carry):
            # Every copy is one page, so any one-page descriptor waits for one.
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    page_ref(pages_in, 0), page_ref(pages_out, 0), sem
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


def reference_copy_swa_pages(pages, src, dst):
    """The same moves with plain array ops (tests)."""
    shape = pages.shape
    pages = pages.reshape(-1, PAGE_TOKENS, shape[-1])
    valid = src >= 0
    moved = pages[jax.numpy.where(valid, src, 0)]
    target = jax.numpy.where(valid, dst, pages.shape[0])
    return pages.at[target].set(moved, mode="drop").reshape(shape)
