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

        def start(i, carry):
            copy(i).start()
            return carry

        def wait(i, carry):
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

    def _copy_planes(pages_ref, src, dst, sem, *, to_planes: bool):
        n = pages_ref.shape[0]

        def copies(i):
            page = pages_ref[i]
            for j in range(4):
                if to_planes:
                    yield pltpu.make_async_copy(src.at[page, :, j], dst.at[i, j], sem)
                else:
                    yield pltpu.make_async_copy(src.at[i, j], dst.at[page, :, j], sem)

        def start(i, carry):
            for c in copies(i):
                c.start()
            return carry

        def wait(i, carry):
            for c in copies(i):
                c.wait()
            return carry

        jax.lax.fori_loop(0, n, start, 0)
        jax.lax.fori_loop(0, n, wait, 0)

    def gather_planes(buf: jax.Array, pages: jax.Array) -> jax.Array:
        def kernel(pages_ref, buf_ref, out_ref, sem):
            _copy_planes(pages_ref, buf_ref, out_ref, sem, to_planes=True)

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
                out_shape=jax.ShapeDtypeStruct(
                    (pages.shape[0], 4, rows, cols), buf.dtype
                ),
            )(pages, buf)

    def scatter_planes(
        buf: jax.Array, pages: jax.Array, planes: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        def kernel(pages_ref, planes_ref, buf_in, buf_out, sem):
            del buf_in  # aliased to buf_out
            _copy_planes(pages_ref, planes_ref, buf_out, sem, to_planes=False)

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
            )(pages, planes.astype(buf.dtype), buf)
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

    plane_gather = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_plane_gather", gather_planes
    )

    @plane_gather.register_fake
    def _plane_gather_fake(buf, pages):
        rows, _, cols = buf.shape[1:]
        return buf.new_empty((pages.shape[0], 4, rows, cols))

    plane_scatter = torch.tpu.pallas.jax_op(
        "sglang::tpu_dsa_page_plane_scatter", scatter_planes, donate_argnums=(0,)
    )

    @plane_scatter.register_fake
    def _plane_scatter_fake(buf, pages, planes):
        return torch.empty_like(buf), pages.new_empty((), dtype=torch.int32)

    return gather, scatter, plane_gather, plane_scatter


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


def gather_page_planes(buf: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    """The byte planes of rows ``buf[pages]``: [n, 4, A, C] from ``buf``
    [P, A, 4, C]. Each plane is dense, so XLA keeps a plain tiled layout."""
    if buf.device.type == "cpu":
        return buf.index_select(0, pages.long()).transpose(1, 2).contiguous()
    _, _, plane_gather, _ = _ops()
    return plane_gather(buf, pages.to(torch.int32))


def scatter_page_planes(
    buf: torch.Tensor, pages: torch.Tensor, planes: torch.Tensor
) -> None:
    """``buf[pages] = planes`` with ``planes`` [n, 4, A, C], in place."""
    if buf.device.type == "cpu":
        buf.index_copy_(0, pages.long(), planes.transpose(1, 2).contiguous())
        return
    _, _, _, plane_scatter = _ops()
    out, _ = plane_scatter(buf, pages.to(torch.int32), planes)
    buf.copy_(out)
