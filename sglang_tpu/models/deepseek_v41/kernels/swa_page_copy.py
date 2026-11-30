# SPDX-License-Identifier: Apache-2.0
"""Whole-page copies inside one SWA pages buffer (request-window page moves)."""

import functools

import jax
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


def reference_copy_swa_pages(pages, src, dst):
    """The same moves with plain array ops (tests)."""
    valid = src >= 0
    moved = pages[jax.numpy.where(valid, src, 0)]
    target = jax.numpy.where(valid, dst, pages.shape[0])
    return pages.at[target].set(moved, mode="drop")
