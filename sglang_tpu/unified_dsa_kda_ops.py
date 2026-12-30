# SPDX-License-Identifier: Apache-2.0
"""Page-row DMA between a DSA page buffer and a dense tensor, for the unified
DSA + KDA pool.

The DSA page buffers are uint8 arrays whose layout the sparse MLA kernels fix.
An XLA gather or scatter on them makes the compiler copy each whole buffer
(several GB) into its own layout; these kernels move only the addressed rows,
HBM to HBM, and update the buffer in place.
"""

import functools

import torch


@functools.cache
def _ops():
    # Keep TPU/JAX imports out of CPU layout tests.
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    def _copy_rows(pages_ref, src, dst, sem, *, to_dense: bool):
        n = pages_ref.shape[0]

        def copy(i):
            page = pages_ref[i]
            if to_dense:
                return pltpu.make_async_copy(
                    src.at[pl.ds(page, 1)], dst.at[pl.ds(i, 1)], sem
                )
            return pltpu.make_async_copy(
                src.at[pl.ds(i, 1)], dst.at[pl.ds(page, 1)], sem
            )

        # Negative pages are holes: no copy, the dense row stays undefined.
        def start(i, carry):
            @pl.when(pages_ref[i] >= 0)
            def _():
                copy(i).start()

            return carry

        def wait(i, carry):
            @pl.when(pages_ref[i] >= 0)
            def _():
                copy(i).wait()

            return carry

        jax.lax.fori_loop(0, n, start, 0)
        jax.lax.fori_loop(0, n, wait, 0)

    def gather_rows(buf: jax.Array, pages: jax.Array) -> jax.Array:
        def kernel(pages_ref, buf_ref, out_ref, sem):
            _copy_rows(pages_ref, buf_ref, out_ref, sem, to_dense=True)

        with tpu_info_for_cpu_export():
            return pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                    out_specs=pl.BlockSpec(memory_space=pl.ANY),
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(
                    (pages.shape[0], *buf.shape[1:]), buf.dtype
                ),
            )(pages, buf)

    def scatter_rows(
        buf: jax.Array, pages: jax.Array, rows: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def kernel(pages_ref, rows_ref, buf_in, buf_out, sem):
            del buf_in  # aliased to buf_out
            _copy_rows(pages_ref, rows_ref, buf_out, sem, to_dense=False)

        with tpu_info_for_cpu_export():
            out = pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[
                        pl.BlockSpec(memory_space=pl.ANY),
                        pl.BlockSpec(memory_space=pl.ANY),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pl.ANY),
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(buf.shape, buf.dtype),
                input_output_aliases={2: 0},
            )(pages, rows.astype(buf.dtype), buf)
        return out, jnp.zeros((), jnp.int32)

    def _word_view(ref):
        # A (4, C) uint8 tile of the page row is C little-endian int32 words,
        # byte j from tile row j; Mosaic's bitcast packs rows the same way.
        p, a, four, c = ref.shape
        return ref.reshape(p, a * four, c).bitcast(jnp.int32)

    def gather_words(buf: jax.Array, pages: jax.Array) -> jax.Array:
        def kernel(pages_ref, buf_ref, out_ref, sem):
            _copy_rows(pages_ref, _word_view(buf_ref), out_ref, sem, to_dense=True)

        rows, _, cols = buf.shape[1:]
        with tpu_info_for_cpu_export():
            return pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                    out_specs=pl.BlockSpec(memory_space=pl.ANY),
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct((pages.shape[0], rows, cols), jnp.int32),
            )(pages, buf)

    def scatter_words(
        buf: jax.Array, pages: jax.Array, words: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def kernel(pages_ref, words_ref, buf_in, buf_out, sem):
            del buf_in  # aliased to buf_out
            _copy_rows(pages_ref, words_ref, _word_view(buf_out), sem, to_dense=False)

        with tpu_info_for_cpu_export():
            out = pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[
                        pl.BlockSpec(memory_space=pl.ANY),
                        pl.BlockSpec(memory_space=pl.ANY),
                    ],
                    out_specs=pl.BlockSpec(memory_space=pl.ANY),
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=jax.ShapeDtypeStruct(buf.shape, buf.dtype),
                input_output_aliases={2: 0},
            )(pages, words, buf)
        return out, jnp.zeros((), jnp.int32)

    gather = torch.tpu.pallas.jax_op("sglang::tpu_dsa_page_gather", gather_rows)

    @gather.register_fake
    def _gather_fake(buf, pages):
        return buf.new_empty((pages.shape[0], *buf.shape[1:]))

    scatter = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_scatter", scatter_rows, donate_argnums=(0,)
    )

    @scatter.register_fake
    def _scatter_fake(buf, pages, rows):
        return torch.empty_like(buf), pages.new_empty((), dtype=torch.int32)

    word_gather = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_word_gather", gather_words
    )

    @word_gather.register_fake
    def _word_gather_fake(buf, pages):
        rows, _, cols = buf.shape[1:]
        return buf.new_empty((pages.shape[0], rows, cols), dtype=torch.int32)

    word_scatter = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_word_scatter", scatter_words, donate_argnums=(0,)
    )

    @word_scatter.register_fake
    def _word_scatter_fake(buf, pages, words):
        return torch.empty_like(buf), pages.new_empty((), dtype=torch.int32)

    return gather, scatter, word_gather, word_scatter


def gather_page_rows(buf: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """``buf[pages]`` ([n, *buf.shape[1:]]); ``pages`` int32 [n]."""
    if buf.device.type == "cpu":
        return buf.index_select(0, pages.long())
    gather, _, _, _ = _ops()
    return gather(buf, pages.to(torch.int32))


def scatter_page_rows(
    buf: torch.Tensor, pages: torch.Tensor, rows: torch.Tensor
) -> None:
    """``buf[pages] = rows`` in place. Repeated pages (the sink) take any row."""
    if buf.device.type == "cpu":
        buf.index_copy_(0, pages.long(), rows)
        return
    _, scatter, _, _ = _ops()
    out, _ = scatter(buf, pages.to(torch.int32), rows)
    buf.copy_(out)


def _words_from_rows(rows: torch.Tensor) -> torch.Tensor:
    r = rows.to(torch.int32)
    return r[:, :, 0] | (r[:, :, 1] << 8) | (r[:, :, 2] << 16) | (r[:, :, 3] << 24)


def _rows_from_words(words: torch.Tensor) -> torch.Tensor:
    planes = [((words >> (8 * j)) & 255).to(torch.uint8) for j in range(4)]
    return torch.stack(planes, dim=2)


def gather_page_words(buf: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """Rows ``buf[pages]`` of a uint8 [P, A, 4, C] page buffer as int32 words
    [n, A, C]; byte j of word (a, c) is row element (a, j, c). Rows of
    negative pages are undefined."""
    if buf.device.type == "cpu":
        return _words_from_rows(buf.index_select(0, pages.clamp(min=0).long()))
    _, _, word_gather, _ = _ops()
    return word_gather(buf, pages.to(torch.int32))


def scatter_page_words(
    buf: torch.Tensor, pages: torch.Tensor, words: torch.Tensor
) -> None:
    """``buf[pages] = words`` (int32 [n, A, C]) in place; inverse of
    :func:`gather_page_words`. Rows of negative pages are dropped."""
    if buf.device.type == "cpu":
        keep = pages >= 0
        buf.index_copy_(0, pages[keep].long(), _rows_from_words(words[keep]))
        return
    _, _, _, word_scatter = _ops()
    out, _ = word_scatter(buf, pages.to(torch.int32), words)
    buf.copy_(out)
