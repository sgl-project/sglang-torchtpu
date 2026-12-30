# SPDX-License-Identifier: Apache-2.0
"""Whole-page copies inside one SWA pages buffer (request-window page moves)."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

# Rows of one request-window page; a root page holds a whole number of them.
PAGE_TOKENS = 64
# Pages per VMEM staging block of copy_swa_pages_vmem; two blocks are resident
# (2 * 16 bf16 [64, 512] pages = 2 MiB).
VMEM_BLOCK_PAGES = 16


def _validate_page_copy_args(pages: jax.Array, src: jax.Array, dst: jax.Array) -> int:
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("page moves need matching 1-D source and destination ids")
    if pages.ndim != 3 or pages.shape[1] % PAGE_TOKENS:
        raise ValueError(
            f"page moves need [P, page, D] pages with page a multiple of "
            f"{PAGE_TOKENS}, got {pages.shape}"
        )
    return pages.shape[1] // PAGE_TOKENS


def _page_ref(ref, page, sub: int):
    if sub == 1:
        return ref.at[pl.ds(page, 1)]
    row = pl.multiple_of((page % sub) * PAGE_TOKENS, PAGE_TOKENS)
    return ref.at[page // sub, pl.ds(row, PAGE_TOKENS), :]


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
    sub = _validate_page_copy_args(pages, src, dst)
    count = src.shape[0]
    if not count:
        return pages

    def kernel(src_ref, dst_ref, pages_in, pages_out, sem):
        def start(i, carry):
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    _page_ref(pages_in, src_ref[i], sub),
                    _page_ref(pages_out, dst_ref[i], sub),
                    sem,
                ).start()

            return carry

        jax.lax.fori_loop(0, count, start, 0)

        def wait(i, carry):
            # Every copy is one page, so any one-page descriptor waits for one.
            @pl.when(src_ref[i] >= 0)
            def _():
                pltpu.make_async_copy(
                    _page_ref(pages_in, 0, sub), _page_ref(pages_out, 0, sub), sem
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


@functools.partial(jax.jit, donate_argnums=(0,), static_argnames=("interpret",))
def copy_swa_pages_vmem(
    pages: jax.Array, src: jax.Array, dst: jax.Array, *, interpret=False
) -> jax.Array:
    """``copy_swa_pages`` bounced through VMEM (SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM).

    A TensorCore HBM-to-HBM DMA runs far below HBM bandwidth, while HBM-to-VMEM
    and VMEM-to-HBM DMAs run near it. The valid moves are compacted into SMEM,
    then copied in blocks of ``VMEM_BLOCK_PAGES`` 64-token pages through two VMEM
    buffers: block ``b + 1`` is read while block ``b`` is written back. Supports
    both ``[P, 64, D]`` views and donated ``[P, 256, D]`` roots (``page`` a
    multiple of 64) with the same contract and bytes as ``copy_swa_pages``."""
    sub = _validate_page_copy_args(pages, src, dst)
    count = src.shape[0]
    if not count:
        return pages
    block = VMEM_BLOCK_PAGES
    max_blocks = -(-count // block)

    def kernel(src_ref, dst_ref, pages_in, pages_out, buf, csrc, cdst, rsem, wsem):
        def buf_ref(slot):
            if sub == 1:
                return buf.at[pl.ds(slot, 1)]
            return buf.at[slot]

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
                _page_ref(pages_in, csrc[k], sub), buf_ref(slot), rsem.at[half]
            ).start()

        def write(half, k, slot):
            pltpu.make_async_copy(
                buf_ref(slot), _page_ref(pages_out, cdst[k], sub), wsem.at[half]
            ).start()

        def wait_read(half, k, slot):
            # Every copy is one page, so any one-page descriptor waits for one.
            pltpu.make_async_copy(
                _page_ref(pages_in, 0, sub), buf_ref(0), rsem.at[half]
            ).wait()

        def wait_write(half, k, slot):
            pltpu.make_async_copy(
                buf_ref(0), _page_ref(pages_out, 0, sub), wsem.at[half]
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
                pltpu.VMEM((2 * block, PAGE_TOKENS, pages.shape[2]), pages.dtype),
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


def select_copy_swa_pages():
    """Return the active SWA page-copy kernel per SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM.get():
        return copy_swa_pages_vmem
    return copy_swa_pages


def reference_copy_swa_pages(pages, src, dst):
    """The same moves with plain array ops (tests)."""
    shape = pages.shape
    pages = pages.reshape(-1, PAGE_TOKENS, shape[-1])
    valid = src >= 0
    moved = pages[jax.numpy.where(valid, src, 0)]
    target = jax.numpy.where(valid, dst, pages.shape[0])
    return pages.at[target].set(moved, mode="drop").reshape(shape)
