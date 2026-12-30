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
        # A (4, C) uint8 tile of the page row is C little-endian 32-bit words,
        # byte j from tile row j; Mosaic's bitcast packs rows the same way.
        # The words come out as float32 (the KDA state's type) so no XLA
        # bitcast, which copies, runs on either side.
        p, a, four, c = ref.shape
        return ref.reshape(p, a * four, c).bitcast(jnp.float32)

    def _copy_state(pages_ref, srcs, dsts, sem, *, to_dense: bool):
        # One loop moves a slot page's row from every buffer (nope and index).
        n = pages_ref.shape[0]

        def copies(i):
            page = pages_ref[i]
            for src, dst in zip(srcs, dsts):
                if to_dense:
                    yield pltpu.make_async_copy(
                        src.at[pl.ds(page, 1)], dst.at[pl.ds(i, 1)], sem
                    )
                else:
                    yield pltpu.make_async_copy(
                        src.at[pl.ds(i, 1)], dst.at[pl.ds(page, 1)], sem
                    )

        def start(i, carry):
            @pl.when(pages_ref[i] >= 0)
            def _():
                for c in copies(i):
                    c.start()

            return carry

        def wait(i, carry):
            @pl.when(pages_ref[i] >= 0)
            def _():
                for c in copies(i):
                    c.wait()

            return carry

        jax.lax.fori_loop(0, n, start, 0)
        jax.lax.fori_loop(0, n, wait, 0)

    def _word_shape(n, buf):
        rows, _, cols = buf.shape[1:]
        return jax.ShapeDtypeStruct((n, rows, cols), jnp.float32)

    def gather_state(
        nope: jax.Array, index: jax.Array, pages: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def kernel(pages_ref, nope_ref, index_ref, rec_ref, conv_ref, sem):
            _copy_state(
                pages_ref,
                (_word_view(nope_ref), _word_view(index_ref)),
                (rec_ref, conv_ref),
                sem,
                to_dense=True,
            )

        n = pages.shape[0]
        with tpu_info_for_cpu_export():
            return pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
                    out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=(_word_shape(n, nope), _word_shape(n, index)),
            )(pages, nope, index)

    def scatter_state(
        nope: jax.Array,
        index: jax.Array,
        pages: jax.Array,
        rec: jax.Array,
        conv: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def kernel(
            pages_ref, rec_ref, conv_ref, nope_in, index_in, nope_out, index_out, sem
        ):
            del nope_in, index_in  # aliased to the outputs
            _copy_state(
                pages_ref,
                (rec_ref, conv_ref),
                (_word_view(nope_out), _word_view(index_out)),
                sem,
                to_dense=False,
            )

        with tpu_info_for_cpu_export():
            nope_out, index_out = pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 4,
                    out_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
                    scratch_shapes=[pltpu.SemaphoreType.DMA],
                ),
                out_shape=(
                    jax.ShapeDtypeStruct(nope.shape, nope.dtype),
                    jax.ShapeDtypeStruct(index.shape, index.dtype),
                ),
                input_output_aliases={3: 0, 4: 1},
            )(pages, rec, conv, nope, index)
        return nope_out, index_out, jnp.zeros((), jnp.int32)

    def gather_words(buf: jax.Array, pages: jax.Array) -> jax.Array:
        def kernel(pages_ref, buf_ref, out_ref, sem):
            _copy_state(
                pages_ref, (_word_view(buf_ref),), (out_ref,), sem, to_dense=True
            )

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
                out_shape=_word_shape(pages.shape[0], buf),
            )(pages, buf)

    def scatter_words(
        buf: jax.Array, pages: jax.Array, words: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def kernel(pages_ref, words_ref, buf_in, buf_out, sem):
            del buf_in  # aliased to buf_out
            _copy_state(
                pages_ref, (words_ref,), (_word_view(buf_out),), sem, to_dense=False
            )

        with tpu_info_for_cpu_export():
            out = pl.pallas_call(
                kernel,
                grid_spec=pltpu.PrefetchScalarGridSpec(
                    num_scalar_prefetch=1,
                    grid=(1,),
                    in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2,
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

    state_gather = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_state_gather", gather_state
    )

    @state_gather.register_fake
    def _state_gather_fake(nope, index, pages):
        n = pages.shape[0]
        rec = nope.new_empty((n, nope.shape[1], nope.shape[3]), dtype=torch.float32)
        conv = index.new_empty((n, index.shape[1], index.shape[3]), dtype=torch.float32)
        return rec, conv

    state_scatter = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_state_scatter", scatter_state, donate_argnums=(0, 1)
    )

    @state_scatter.register_fake
    def _state_scatter_fake(nope, index, pages, rec, conv):
        return (
            torch.empty_like(nope),
            torch.empty_like(index),
            pages.new_empty((), dtype=torch.int32),
        )

    word_gather = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_word_gather", gather_words
    )

    @word_gather.register_fake
    def _word_gather_fake(buf, pages):
        n = pages.shape[0]
        return buf.new_empty((n, buf.shape[1], buf.shape[3]), dtype=torch.float32)

    word_scatter = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_word_scatter", scatter_words, donate_argnums=(0,)
    )

    @word_scatter.register_fake
    def _word_scatter_fake(buf, pages, words):
        return torch.empty_like(buf), pages.new_empty((), dtype=torch.int32)

    return gather, scatter, state_gather, state_scatter, word_gather, word_scatter


def gather_page_rows(buf: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """``buf[pages]`` ([n, *buf.shape[1:]]); ``pages`` int32 [n]."""
    if buf.device.type == "cpu":
        return buf.index_select(0, pages.long())
    gather = _ops()[0]
    return gather(buf, pages.to(torch.int32))


def scatter_page_rows(
    buf: torch.Tensor, pages: torch.Tensor, rows: torch.Tensor
) -> None:
    """``buf[pages] = rows`` in place. Repeated pages (the sink) take any row."""
    if buf.device.type == "cpu":
        buf.index_copy_(0, pages.long(), rows)
        return
    scatter = _ops()[1]
    out, _ = scatter(buf, pages.to(torch.int32), rows)
    buf.copy_(out)


def _words_from_rows(rows: torch.Tensor) -> torch.Tensor:
    r = rows.to(torch.int32)
    w = r[:, :, 0] | (r[:, :, 1] << 8) | (r[:, :, 2] << 16) | (r[:, :, 3] << 24)
    return w.view(torch.float32)


def _rows_from_words(words: torch.Tensor) -> torch.Tensor:
    w = words.contiguous().view(torch.int32)
    planes = [((w >> (8 * j)) & 255).to(torch.uint8) for j in range(4)]
    return torch.stack(planes, dim=2)


def gather_page_state(
    nope: torch.Tensor, index: torch.Tensor, pages: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows ``nope[pages]`` and ``index[pages]`` of uint8 [P, A, 4, C] page
    buffers as float32 words [n, A, C]; byte j of word (a, c) is row element
    (a, j, c). Rows of negative pages are undefined."""
    if nope.device.type == "cpu":
        rows = pages.clamp(min=0).long()
        return (
            _words_from_rows(nope.index_select(0, rows)),
            _words_from_rows(index.index_select(0, rows)),
        )
    state_gather = _ops()[2]
    return state_gather(nope, index, pages.to(torch.int32))


def scatter_page_state(
    nope: torch.Tensor,
    index: torch.Tensor,
    pages: torch.Tensor,
    rec: torch.Tensor,
    conv: torch.Tensor,
) -> None:
    """``nope[pages] = rec`` and ``index[pages] = conv`` (float32 words) in
    place; inverse of :func:`gather_page_state`. Rows of negative pages are
    dropped."""
    if nope.device.type == "cpu":
        keep = pages >= 0
        rows = pages[keep].long()
        nope.index_copy_(0, rows, _rows_from_words(rec[keep]))
        index.index_copy_(0, rows, _rows_from_words(conv[keep]))
        return
    state_scatter = _ops()[3]
    nope_out, index_out, _ = state_scatter(
        nope, index, pages.to(torch.int32), rec, conv
    )
    nope.copy_(nope_out)
    index.copy_(index_out)


def gather_page_words(buf: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """One buffer's half of :func:`gather_page_state`."""
    if buf.device.type == "cpu":
        return _words_from_rows(buf.index_select(0, pages.clamp(min=0).long()))
    return _ops()[4](buf, pages.to(torch.int32))


def scatter_page_words(
    buf: torch.Tensor, pages: torch.Tensor, words: torch.Tensor
) -> None:
    """One buffer's half of :func:`scatter_page_state`."""
    if buf.device.type == "cpu":
        keep = pages >= 0
        buf.index_copy_(0, pages[keep].long(), _rows_from_words(words[keep]))
        return
    out, _ = _ops()[5](buf, pages.to(torch.int32), words)
    buf.copy_(out)
